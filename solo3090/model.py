"""Gemma 4 31B 본 모델: 가중치 (Marlin W4A8 형식), KV 캐시 풀, 출력층.

순전파 자체는 vLLM 이 생성한 코드 (vllm_glue) + 빌린 어텐션 커널로 forward.py 가 수행한다.
이 파일은 그 코드가 읽는 텐서를 vLLM 과 똑같은 형식·배치로 준비하는 일만 한다.

KV 캐시 (vLLM 과 같은 배치, docs/README 의 "KV 캐시" 참고)
- uint8 풀 하나 = n_blocks × 675,840 B (기본 4,734 블록 = 3.2e9 B, vLLM --kv-cache-memory 3.2e9 와 같음).
- 6 그룹 × 10 층: sliding 50 층 → layers[k::5] 5 그룹 (그룹 0~4), full 10 층 → 그룹 5. 모든 그룹이 같은 바이트를 겹쳐 씀.
  블록 번호 하나는 한 번에 한 그룹에만 배정된다 (kvcache.py). 0 번 = null 블록.
- 층 바깥쪽 배치 (LBNHC): 그룹 안 j 번째 층의 블록 b = 풀[j × n_blocks × 67,584 + b × 67,584 :].
  page 67,584 B (full 층은 33,280 B 만 쓰고 나머지는 패딩).
- page 안 = (토큰, 헤드) 마다 [K int4 | K scale f32 | V int4 | V scale f32] — 토큰 바깥, 헤드 안.
  그룹들이 바이트를 겹쳐 쓰고 int4 어텐션 커널은 마스크된 칸 값에도 결과 비트가 흔들리므로
  (tests/exp_masked_kv.py), page 안 배치까지 vLLM 과 같아야 출력이 비트 단위로 같다.

packed 배치 (SOLO_KV_LAYOUT=packed, config.KV_LAYOUT): 위 배치는 full 그룹 블록의 page 10 개가 저마다 절반 (34,304 B) 을 비워 둠
(풀 전체의 약 8.5%). 풀 바이트는 그대로 두고 블록을 절반 크기로:
- 블록 = 5 page = 337,920 B, 블록 수 = 2 × n_blocks (n_blocks 인자·KV_BLOCKS 는 계속 675,840 B 단위의 풀 크기).
- 11 그룹: sliding 50 층 → layers[k::10] 10 그룹 × 5 층 (그룹 0~9, page 하나에 한 층), full 10 층 → 그룹 10 (page 하나에 2 층).
- 층의 블록 b = 풀[p × 블록 수 × 67,584 + b × 67,584 + o :]. sliding: p = 그룹 안 순서 (0~4), o = 0.
  full k 번째 층 (층 5 + 6k): p = k // 2, o = (k % 2) × 33,792 (33,280 B 를 쓰고 512 B 는 빈 칸; 레코드 시작이 1,024 B 정렬).
- page 안 레코드 배치와 블록 간격 (67,584 B) 은 같음 → 커널은 그대로 (층별 시작 주소 + 간격만 받음).
- 16 토큰당 요청이 쓰는 바이트: 6 × 675,840 → 11 × 337,920 (8.3% 적음). 창 (1,024 토큰) 을 넘긴 뒤 늘어나는 양은 절반.
"""
import json
import os

import torch
from safetensors import safe_open

from . import borrowed as B
from . import w4a8 as W
from .config import KV_LAYOUT

PFX = "model.language_model."


class Config:
    def __init__(self, path):
        c = json.load(open(os.path.join(path, "config.json")))
        t = c.get("text_config", c)
        self.H = t["hidden_size"]                       # 5376
        self.L = t["num_hidden_layers"]                 # 60
        self.V = t["vocab_size"]                        # 262144
        self.eps = t["rms_norm_eps"]
        self.nq = t["num_attention_heads"]              # 32
        self.nkv = t["num_key_value_heads"]             # 16 (sliding)
        self.nkv_g = t["num_global_key_value_heads"]    # 4 (full)
        self.hd = t["head_dim"]                         # 256 (sliding)
        self.hd_g = t["global_head_dim"]                # 512 (full)
        self.window = t["sliding_window"]               # 1024
        self.softcap = t["final_logit_softcapping"]     # 30
        self.is_global = [x != "sliding_attention" for x in t["layer_types"]]
        rp = t["rope_parameters"]
        self.theta_s = rp["sliding_attention"]["rope_theta"]
        self.theta_g = rp["full_attention"]["rope_theta"]
        self.partial_g = rp["full_attention"].get("partial_rotary_factor", 1.0)


class Model:
    def __init__(self, path, device="cuda", n_blocks=4734, block_size=16, defer_kv=False):
        """defer_kv: KV 풀을 나중에 (alloc_kv) — 추측 모델까지 올리고 일시적 메모리를 돌려준 뒤에 잡으면 더 크게 잡을 수 있음."""
        self.cfg = cfg = Config(path)
        self.dev = device
        self._load_weights(path)
        if not defer_kv:
            self._alloc_kv(n_blocks, block_size)

    def alloc_kv(self, n_blocks, block_size=16):
        torch.cuda.empty_cache()
        self._alloc_kv(n_blocks, block_size)

    # ------------------------------------------------------------------
    def _load_weights(self, path):
        cfg, device = self.cfg, self.dev
        idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        files = {}

        def get(name):
            fn = idx[name]
            if fn not in files:
                files[fn] = safe_open(os.path.join(path, fn), "pt", device=device)
            return files[fn].get_tensor(name)

        # 임베딩 = 출력층 (묶임): 행별 int8 (int32 하나에 4 개, 바이트 = q + 128) + 행별 bf16 scale
        self.emb_packed = get(PFX + "embed_tokens.weight_packed")          # (V, H/4) int32
        self.emb_scale = get(PFX + "embed_tokens.weight_scale")             # (V, 1) bf16
        self.final_norm = get(PFX + "norm.weight")
        # 선형층 가중치·스케일은 전부 버퍼 하나 (self.wbuf) 에 차례로 넣음. 텐서마다 따로 두면 변환 중 임시 텐서가 남긴
        # 빈 조각 사이에 흩어져, 예약만 되고 못 쓰는 메모리가 약 0.67 GiB 생김 (그만큼 KV 풀이 줄어듦).
        # 크기는 체크포인트의 모양에서 미리 계산: 가중치 N·K/2 바이트, 정수 스케일 (K/32)·N·2 바이트 (256 바이트 정렬).
        def shape(name):
            fn = idx[name]
            if fn not in files:
                files[fn] = safe_open(os.path.join(path, fn), "pt", device=device)
            return files[fn].get_slice(name).get_shape()

        al = lambda n: (n + 255) // 256 * 256
        total = 0
        for i in range(cfg.L):
            p = f"{PFX}layers.{i}."
            for names in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.k_proj" if cfg.is_global[i] else "self_attn.v_proj"),
                          ("self_attn.o_proj",), ("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",)):
                shp = [shape(p + n + ".weight_packed") for n in names]
                N, K = sum(x[0] for x in shp), shp[0][1] * 8
                total += al(N * K // 2) + al((K // 32) * N * 2)
        self.wbuf = torch.empty(total, dtype=torch.uint8, device=device)
        off = 0
        self.layers = []
        for i in range(cfg.L):
            p = f"{PFX}layers.{i}."
            ly = {"global": cfg.is_global[i]}
            for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                      "post_feedforward_layernorm"):
                ly[n] = get(p + n + ".weight")
            ly["q_norm"] = get(p + "self_attn.q_norm.weight")
            ly["k_norm"] = get(p + "self_attn.k_norm.weight")
            ly["scalar"] = get(p + "layer_scalar")
            # 선형층: int4 g32 대칭 → 우리 W4A8 커널 형식 (solo3090/w4a8.py, 값은 Marlin act-int8 과 같음). qkv·gate_up 은 vLLM 처럼 이어 붙임.
            qw, qs = get(p + "self_attn.q_proj.weight_packed"), get(p + "self_attn.q_proj.weight_scale")
            kw, ks = get(p + "self_attn.k_proj.weight_packed"), get(p + "self_attn.k_proj.weight_scale")
            if ly["global"]:        # k_eq_v: full 층은 V 칸에도 K 가중치 (vLLM gemma4.py 와 같음)
                vw, vs = kw, ks
            else:
                vw, vs = get(p + "self_attn.v_proj.weight_packed"), get(p + "self_attn.v_proj.weight_scale")
            ly["qkv"] = W.prepare(torch.cat([qw, kw, vw]), torch.cat([qs, ks, vs]))
            ly["o"] = W.prepare(get(p + "self_attn.o_proj.weight_packed"), get(p + "self_attn.o_proj.weight_scale"))
            gw, gs = get(p + "mlp.gate_proj.weight_packed"), get(p + "mlp.gate_proj.weight_scale")
            uw, us = get(p + "mlp.up_proj.weight_packed"), get(p + "mlp.up_proj.weight_scale")
            ly["gate_up"] = W.prepare(torch.cat([gw, uw]), torch.cat([gs, us]))
            # down_proj: 입력에 블록 Hadamard(1024) 를 온라인 적용 (가중치에 미리 반영됨, 생성 코드가 hadacore 호출)
            ly["down"] = W.prepare(get(p + "mlp.down_proj.weight_packed"), get(p + "mlp.down_proj.weight_scale"))
            off = self._compact(ly, self.wbuf, off)
            self.layers.append(ly)
        assert off == total
        files.clear()
        torch.cuda.empty_cache()

    @staticmethod
    def _compact(ly, buf, off):
        """층 하나의 선형층 가중치·스케일 8 개를 buf 의 off 부터 차례로 옮김 (값·모양은 그대로, 뷰만 바뀜). 반환: 다음 off."""
        al = lambda n: (n + 255) // 256 * 256
        for n in ("qkv", "o", "gate_up", "down"):
            w, sc, *rest = ly[n]
            new = []
            for t in (w, sc):
                nb = t.numel() * t.element_size()
                v = buf[off:off + nb].view(t.dtype).view(t.shape)
                v.copy_(t)
                new.append(v)
                off += al(nb)
            ly[n] = (new[0], new[1], *rest)
        return off

    # ------------------------------------------------------------------
    def _alloc_kv(self, n_blocks, block_size, layout=None):
        """n_blocks = 풀 크기 (old 배치의 블록 = 675,840 B 단위). packed 배치는 같은 바이트를 절반 크기 블록으로 나누므로
        블록 수 (self.n_blocks = KV 관리자의 블록 번호 수) 가 그 2 배가 된다."""
        cfg = self.cfg
        self.bs = block_size
        # 그룹 나누기 (vLLM _get_kv_cache_groups_uniform_page_size): 종류별로 모델 순서대로 모은 뒤 (먼저 나온 종류 먼저),
        # 그룹 크기 = 가장 적은 종류의 층 수 (10), 종류마다 layers[k::그룹 수]
        kinds = list(dict.fromkeys(cfg.is_global))
        buckets = [[i for i in range(cfg.L) if cfg.is_global[i] == kd] for kd in kinds]
        gsize = min(len(b) for b in buckets)
        content = lambda g: 2 * ((cfg.hd_g if g else cfg.hd) // 2 + 4)       # K int4 + scale, V int4 + scale
        nheads = lambda g: cfg.nkv_g if g else cfg.nkv
        lbytes = lambda g: nheads(g) * block_size * content(g)               # 층 하나의 블록 하나: sliding 67,584 / full 33,280
        self.page = max(lbytes(g) for g in (False, True))                    # 67,584
        pool_bytes = n_blocks * gsize * self.page
        sl = [i for i in range(cfg.L) if not cfg.is_global[i]]
        gl = [i for i in range(cfg.L) if cfg.is_global[i]]
        per_page = self.page // lbytes(True)                                 # page 하나에 들어가는 full 층 수 (2)
        layout = layout or KV_LAYOUT
        if layout == "packed" and sl and gl and not cfg.is_global[0] and lbytes(False) == self.page and per_page >= 2:
            # packed: 블록 = gp page (5). full 층은 page 하나에 per_page 층씩 (page 안 sub 바이트 간격), sliding 은 page 하나에 한 층.
            # 그룹 순서는 old 와 같이 sliding 그룹들 먼저, full 그룹이 마지막 (kvcache.py 의 num_sliding_groups 와 맞음).
            gp = -(-len(gl) // per_page)
            ng = -(-len(sl) // gp)
            self.groups = [sl[k::ng] for k in range(ng)] + [gl]
            sub = self.page // per_page // 64 * 64                           # 33,792 (full 층 33,280 B + 빈 칸 512 B)
            assert sub >= lbytes(True) and sub % 16 == 0
            place = {i: (j, 0) for g in self.groups[:-1] for j, i in enumerate(g)}      # 층 → (page 번호, page 안 바이트)
            place.update({i: (k // per_page, (k % per_page) * sub) for k, i in enumerate(gl)})
        else:
            layout, gp = "old", gsize
            self.groups = []
            for b in buckets:
                ng = len(b) // gsize
                self.groups += [b[k::ng] for k in range(ng)]
            place = {i: (j, 0) for g in self.groups for j, i in enumerate(g)}
        self.kv_layout = layout
        self.n_groups = len(self.groups)
        self.layer_group = [0] * cfg.L                       # 층 → 그룹
        self.layer_index = [0] * cfg.L                       # 층 → 블록 안 page 번호 j
        for gi, ls in enumerate(self.groups):
            for i in ls:
                self.layer_group[i], self.layer_index[i] = gi, place[i][0]
        assert all(0 <= place[i][0] < gp for i in range(cfg.L))
        self.bytes_per_block = gp * self.page                                # old 675,840 / packed 337,920
        self.n_blocks = n_blocks = pool_bytes // self.bytes_per_block        # old: 그대로, packed: 2 배
        self.kv_pool = torch.zeros(n_blocks * self.bytes_per_block, dtype=torch.uint8, device=self.dev)
        layer_stride = n_blocks * self.page
        # 층마다 (전체, K, V, K scale, V scale) 뷰. vLLM 처럼 층 0 부터 차례로 scale 칸을 1.0 으로 채움.
        # 블록 간격은 어느 배치든 page (67,584 B) — 커널에는 층별 시작 주소와 간격만 넘어가므로 배치는 여기서만 정해짐.
        self.kv = [self._views(place[i][0] * layer_stride + place[i][1], nheads(cfg.is_global[i]), content(cfg.is_global[i]))
                   for i in range(cfg.L)]

    def _views(self, base, nkv, content):
        """풀의 base 바이트에서 시작하는 층 하나의 뷰. vLLM triton_attn.py _ensure_scale_caches /
        _pth_key_value_caches 와 같은 방식: 논리 (블록, 헤드, 토큰, C), 메모리는 토큰 바깥·헤드 안 (LBNHC)."""
        nb, bs, P = self.n_blocks, self.bs, self.page
        padded = content // 2
        hs = padded - 4
        pool = self.kv_pool
        kv = torch.as_strided(pool, (nb, nkv, bs, content), (P, content, nkv * content, 1), base)
        st = kv.stride()
        f32 = torch.tensor([], dtype=torch.float32, device=pool.device).set_(pool.untyped_storage())
        kc, vc = kv.transpose(1, 2).split(padded, dim=-1)                  # (블록, 토큰, 헤드, padded)
        ks = torch.as_strided(f32, (nb, bs, nkv), (st[0] // 4, st[2] // 4, st[1] // 4), (base + hs) // 4)
        vs = torch.as_strided(f32, (nb, bs, nkv), (st[0] // 4, st[2] // 4, st[1] // 4), (base + padded + hs) // 4)
        ks.fill_(1.0)
        vs.fill_(1.0)
        return kv, kc, vc, ks, vs

    # ------------------------------------------------------------------
    def logits_from_normed(self, h):
        """최종 norm 후 hidden → logits (bf16). vLLM LogitsProcessor 와 같게 출력층 결과 dtype (bf16) 그대로
        / cap → tanh → × cap (fp32 로 계산하면 argmax 동점 처리가 vLLM 과 달라짐)."""
        z = B.lm_head_i8(h, self.emb_packed, self.emb_scale)
        c = self.cfg.softcap
        z = z / c
        z = torch.tanh(z)
        z = z * c
        return z
