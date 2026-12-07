"""합친 glue 커널 (csrc/glue.cu → build/glue.cubin) 의 파이썬 쪽.

FusedGlue 는 vllm_glue.GluePart 와 같은 run(i, args) 를 가진다 (인자 이름·순서는 index.json 그대로) — forward.py 에서
GluePart("backbone") 대신 끼우면 된다 (생성 코드·Triton 은 불러오지 않음). 본 모델 조각을 커널 5 개 + 행렬곱 4 개로:

  가운데 조각 (1..59 = 층 i-1 뒷부분 + 층 i 앞부분)
    ao ─quant─▶ [o_proj] ─pre_ff(+잔차)─▶ [gate_up] ─gelu_had─▶ [down] ─post_ff(+o_out, 잔차)─▶ [qkv] ─qkv─▶ q, k, v
                                                                          └─▶ 새 잔차
  조각 0 (임베딩 → 층 0 앞부분)      ids ─embed─▶ [qkv] ─qkv─▶ q, k, v   (embed 가 잔차도 냄)
  마지막 조각 (층 59 뒷부분 → 최종 norm)  … [down] ─post_ff_final─▶ 최종 norm 후 hidden (잔차·양자화 없음)

- 버퍼: 중간 텐서는 한 번 만든 작업 버퍼 (행 cap 개) 를 모든 조각·모든 크기가 차례로 같이 쓴다 (같은 스트림 전제, attn.py 와 같음).
  실행 중 할당이 없고 호스트 동기화가 없어 CUDA graph 에 그대로 녹화된다. 조각 출력 (k, v, q, 어텐션 출력 버퍼, 잔차) 도
  작업 버퍼의 뷰: k/v/q 는 바로 다음 KV 쓰기·어텐션까지, 잔차는 다음 조각까지만 유효 (잔차는 조각 홀짝으로 번갈아 씀).
- 가중치 포인터는 조각마다 처음 부를 때 한 번 인자에서 뽑아 둔다 (가중치는 바뀌지 않음). 그 뒤로는 실행 인자 4 개만 읽음.
- KV 쓰기까지 (선택): FusedGlue(..., kv_model=model) 로 만들고 순전파 전에 g.slots = (그룹, T) int64 슬롯 텐서를 넣어 두면,
  조각 i 의 qkv 커널이 층 i 의 K/V 를 RHT + int4 로 KV 캐시에 바로 쓴다 (borrowed.kv_write 의 커널 3 개 대신).
  이때 forward 쪽은 kv_write 를 건너뛰어야 하고, 조각 출력의 k, v (bf16) 는 kv_bf16=True 일 때만 채워진다.
"""
import ctypes
import json
import os
import re

import torch

from . import cubin, w4a8
from .config import MAX_BATCH_TOKENS, ROOT

CUBIN = os.environ.get("SOLO_GLUE_CUBIN") or os.path.join(ROOT, "build", "glue.cubin")
H = 5376                # hidden
MLP = 21504             # MLP 중간 크기 (Hadamard 블록 1024 × 21)
NQ = 32                 # 쿼리 헤드 수
HPB = int(os.environ.get("SOLO_GLUE_HPB", "8"))        # qkv 커널: 블록당 헤드 수 (8 의 배수, 전체 헤드 수의 약수)

_LAYER = re.compile(r"^l_self_modules_layers_modules_(\d+)_(?:modules|buffers)_(.+)$")
_ATTN_OUT = re.compile(r"^output_\d+$")
_mod = None
_kern = {}


def _kernel(name, *types):
    global _mod
    k = _kern.get(name)
    if k is None:
        if _mod is None:
            _mod = cubin.Module(CUBIN)
        k = _kern[name] = _mod.kernel(name).signature(*types)
    return k


def _kernels():
    vp, ci, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    return {
        "embed": _kernel("glue_embed", vp, vp, vp, vp, vp, vp, vp, vp, vp),
        "quant": {2: _kernel("glue_quant_j2", vp, vp, vp, vp), 4: _kernel("glue_quant_j4", vp, vp, vp, vp)},
        "pre_ff": _kernel("glue_pre_ff", vp, vp, vp, vp, vp, vp, vp, vp),
        "gelu_had": _kernel("glue_gelu_had", vp, vp, vp, vp),
        "post_ff": _kernel("glue_post_ff", vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp),
        "post_ff_final": _kernel("glue_post_ff_final", vp, vp, vp, vp, vp, vp, vp, vp, vp),
        "qkv": {256: _kernel("glue_qkv_d256", vp, vp, vp, vp, vp, vp, vp, vp, ci, ci),
                512: _kernel("glue_qkv_d512", vp, vp, vp, vp, vp, vp, vp, vp, ci, ci)},
        "qkv_kv": {256: _kernel("glue_qkv_kv_d256", vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, ll, ll, vp),
                   512: _kernel("glue_qkv_kv_d512", vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, ll, ll, vp)},
    }


class _Work:
    """작업 버퍼 (행 cap 개). 포인터만 꺼내 쓰고, 조각 출력용 뷰는 (T, 모양) 마다 한 번 만들어 둠."""

    def __init__(self, cap, dev):
        bf, e = torch.bfloat16, torch.empty
        self.cap = cap
        self.xq = e(cap * MLP, dtype=torch.int8, device=dev)            # 행렬곱 입력 (네 행렬곱이 차례로 같이 씀)
        self.asc = e(cap, dtype=torch.float32, device=dev)              # 토큰별 스케일
        self.ss1 = e(cap, dtype=torch.float32, device=dev)              # o_proj 출력 제곱합 (pre_ff → post_ff)
        self.o_out = e(cap * H, dtype=bf, device=dev)
        self.gu_out = e(cap * 2 * MLP, dtype=bf, device=dev)
        self.dn_out = e(cap * H, dtype=bf, device=dev)
        self.qkv_out = e(cap * (NQ + 8) * 512, dtype=bf, device=dev)    # sliding 64 × 256 = 16384, full 40 × 512 = 20480
        self.res = [e(cap * H, dtype=bf, device=dev) for _ in range(2)]
        self.q = e(cap * NQ * 512, dtype=bf, device=dev)
        self.k = e(cap * 4096, dtype=bf, device=dev)                    # 16 × 256 또는 4 × 512 (둘 다 4096 → 2048 은 앞부분만)
        self.v = e(cap * 4096, dtype=bf, device=dev)
        self.ao = e(cap * NQ * 512, dtype=bf, device=dev)               # 다음 어텐션이 쓸 출력 버퍼
        self.p = {n: getattr(self, n).data_ptr() for n in ("xq", "asc", "ss1", "o_out", "gu_out", "dn_out", "qkv_out",
                                                           "q", "k", "v")}
        self.p_res = [r.data_ptr() for r in self.res]
        self._views = {}
        self._res_views = {}

    def views(self, T, hd, nkv):
        key = (T, hd)
        v = self._views.get(key)
        if v is None:
            v = self._views[key] = (self.k[:T * nkv * hd].view(T, nkv, hd), self.v[:T * nkv * hd].view(T, nkv, hd),
                                    self.q[:T * NQ * hd].view(T, NQ, hd), self.ao[:T * NQ * hd].view(T, NQ, hd))
        return v

    def res_view(self, T, par):
        key = (T, par)
        v = self._res_views.get(key)
        if v is None:
            v = self._res_views[key] = self.res[par][:T * H].view(T, H)
        return v


class _Plan:
    """조각 하나의 고정 값: 종류 (0 = 조각 0, 1 = 가운데, 2 = 마지막), 실행 인자 자리, 가중치 포인터, 모양."""
    __slots__ = ("kind", "i_ids", "i_ao", "i_T", "i_res", "i_pos", "o", "gu", "dn", "qkv", "w_pa", "w_pf", "w_pff", "scalar",
                 "w_in", "w_q", "w_k", "cs", "nj", "hd", "nkv", "nb", "emb", "emb_scale", "normalizer", "keep")


class FusedGlue:
    """GluePart 대신 쓰는 묶음. run(i, args) = 조각 i 실행 (모두 합친 커널). base (GluePart) 를 주면 인자 이름을 거기서 받음."""

    def __init__(self, part="backbone", base=None, cap=MAX_BATCH_TOKENS, dev="cuda", kv_model=None):
        assert part == "backbone", "추측 모델 (eagle_head) 은 생성 코드 그대로 (GluePart)"
        if base is not None:
            self.pieces, self.args = base.pieces, base.args
        else:                                   # 인자 이름만 필요 (조각 번호 → 호출 순서대로의 이름)
            from . import vllm_glue
            idx = json.load(open(os.path.join(vllm_glue.HERE, part, "index.json")))
            self.pieces = {int(k): v for k, v in idx["pieces"].items()}
            self.args = {int(k): v for k, v in idx["args"].items()}
        self.dev = dev
        self.kern = _kernels()
        self.works = [_Work(cap, dev)]          # 더 큰 T 가 오면 새로 만들고 옛 것도 남겨 둠 (녹화된 graph 가 가리킴)
        self.plans = {}
        self.gemm = True                        # False: 행렬곱을 건너뜀 (bench/bench_glue.py 가 glue 만 잴 때)
        self.tap = None                         # 시험용: 행렬곱마다 tap(이름, 작업 버퍼, (N, K), T) 호출 (tests/test_glue_fused.py)
        self.kv = None                          # KV 쓰기까지 할 때: 층 → (K 캐시 포인터, 블록 간격, 토큰 간격, 그룹, 부호)
        self.slots = None                       # 〃: (그룹, T) int64 KV 슬롯 (순전파 전에 넣어 둠, -1 = 안 씀)
        self.kv_bf16 = False                    # 〃: k, v bf16 출력도 채울지 (비교 시험용)
        if kv_model is not None:
            self.bind_kv(kv_model)

    def __len__(self):
        return len(self.pieces)

    def bind_kv(self, model):
        """qkv 커널이 KV 쓰기까지 하도록 층별 KV 캐시 위치를 받아 둠 (model.kv, model.layer_group)."""
        from . import attn
        self.kv = {}
        for i, (_, kc, vc, ks, vs) in enumerate(model.kv):
            hd, _ = attn.check_layout(kc, vc, ks, vs)
            self.kv[i] = (kc.data_ptr(), kc.stride(0), kc.stride(1), model.layer_group[i], attn.signs(hd, kc.device))

    # ------------------------------------------------------------------
    def _bind(self, i, args):
        names = self.args[i]
        lay, rt, other = {}, {}, {}
        for j, n in enumerate(names):
            m = _LAYER.match(n)
            if m:
                lay[(int(m.group(1)), m.group(2))] = args[j]
            elif _ATTN_OUT.match(n):
                rt["ao"] = j
            elif n in ("s72", "s47"):
                rt["T"] = j
            elif n == "l_positions_":
                rt["pos"] = j
            elif n == "l_input_ids_":
                rt["ids"] = j
            elif n.startswith("hidden_states") or n == "output_parallel":
                rt["res"] = j
            else:
                other[n] = args[j]              # 임베딩·normalizer·최종 norm 가중치
        p = _Plan()
        p.kind = 0 if "ids" in rt else 2 if "l_self_modules_norm_parameters_weight_" in other else 1
        p.i_ids, p.i_ao, p.i_T, p.i_res, p.i_pos = rt.get("ids"), rt.get("ao"), rt["T"], rt.get("res"), rt.get("pos")
        p.keep = keep = []
        a, b = i - 1, i                         # 뒷부분의 층, 앞부분의 층

        def chk(t, dtype, numel):
            assert t.dtype == dtype and t.is_contiguous() and (numel is None or t.numel() == numel), (i, t.shape, t.dtype)
            keep.append(t)
            return t.data_ptr()

        def ptr(layer, rest, dtype=torch.bfloat16, numel=None):
            return chk(lay[(layer, rest)], dtype, numel)

        def suffix(end, dtype=torch.bfloat16, numel=None):
            (t,) = [v for n, v in other.items() if n.endswith(end)]
            return chk(t, dtype, numel)

        def linear(layer, name):
            """(가중치, 정수 스케일, 전역 스케일 포인터, N, K) — w4a8.repack 형식: w [N/8, K/128, 32, 4], s [K/32, N]."""
            pre = f"{name}_parameters_"
            w = lay[(layer, pre + "weight_packed_")]
            s = lay[(layer, pre + "weight_scale_")]
            assert w.dim() == 4 and w.dtype == torch.int32 and s.dtype == torch.int16, "W4A8 (w4a8.prepare) 형식이어야 함"
            keep.extend((w, s))
            return (w.data_ptr(), s.data_ptr(), ptr(layer, pre + "input_global_scale_", torch.float32, 1),
                    w.shape[0] * 8, w.shape[1] * 128)

        if p.kind == 0:                         # 임베딩 (V, H/4) int32 (바이트 = q + 128) + (V, 1) bf16
            p.emb = suffix("embed_tokens_parameters_weight_packed_", torch.int32)
            p.emb_scale = suffix("embed_tokens_parameters_weight_scale_")
            p.normalizer = suffix("buffers_normalizer_", numel=1)
            assert keep[0].shape[1] == H // 4 and keep[1].numel() == keep[0].shape[0]
        else:
            p.o = linear(a, "self_attn_modules_o_proj")
            p.gu = linear(a, "mlp_modules_gate_up_proj")
            p.dn = linear(a, "mlp_modules_down_proj")
            assert p.o[3] == H and p.gu[3:] == (2 * MLP, H) and p.dn[3:] == (H, MLP)
            p.nj = p.o[4] // 4096                               # 층 a 어텐션 출력 폭 8192 / 16384
            assert p.nj in (2, 4)
            p.w_pa = ptr(a, "post_attention_layernorm_parameters_weight_", numel=H)
            p.w_pf = ptr(a, "pre_feedforward_layernorm_parameters_weight_", numel=H)
            p.w_pff = ptr(a, "post_feedforward_layernorm_parameters_weight_", numel=H)
            p.scalar = ptr(a, "layer_scalar_", numel=1)
        if p.kind == 2:                         # 최종 norm 가중치를 w_in 자리에
            p.w_in = suffix("l_self_modules_norm_parameters_weight_", numel=H)
        else:
            p.qkv = linear(b, "self_attn_modules_qkv_proj")
            assert p.qkv[4] == H
            p.w_in = ptr(b, "input_layernorm_parameters_weight_", numel=H)
            p.hd = lay[(b, "self_attn_modules_q_norm_parameters_weight_")].numel()     # 층 b 헤드 크기 256 / 512
            p.nkv = (p.qkv[3] // p.hd - NQ) // 2                                        # KV 헤드 16 / 4
            assert p.hd in (256, 512) and p.qkv[3] == (NQ + 2 * p.nkv) * p.hd and (NQ + 2 * p.nkv) % HPB == 0
            p.nb = (NQ + 2 * p.nkv) // HPB
            p.w_q = ptr(b, "self_attn_modules_q_norm_parameters_weight_", numel=p.hd)
            p.w_k = ptr(b, "self_attn_modules_k_norm_parameters_weight_", numel=p.hd)
            (cs,) = [t for (ly, rest), t in lay.items() if rest == "self_attn_modules_rotary_emb_buffers_cos_sin_cache_"]
            assert cs.shape[1] == p.hd
            p.cs = chk(cs, torch.bfloat16, None)
        self.plans[i] = p
        return p

    def _work(self, T):
        w = self.works[-1]
        if T > w.cap:
            assert not torch.cuda.is_current_stream_capturing(), "graph 녹화 중에는 작업 버퍼를 키울 수 없음 (cap 을 크게)"
            w = _Work(T, self.dev)
            self.works.append(w)
        return w

    def _gemm(self, w, name, lin, pout, T):
        """xq (T, K) int8 + a_scale (T,) → pout (T, N) bf16. w4a8.glue_gemm 과 같은 나눔 (출력 버퍼만 미리 만든 것)."""
        pw, ps, _, N, K = lin
        if self.gemm:
            pxq, pas = w.p["xq"], w.p["asc"]
            step = w4a8.MAX_M * getattr(w4a8, "MAX_RT", 1)
            for r0 in range(0, T, step):
                w4a8._launch(pxq + r0 * K, pas + r0 * 4, pw, ps, pout + r0 * N * 2, min(step, T - r0), N, K)
        if self.tap is not None:
            self.tap(name, w, (N, K), T)

    # ------------------------------------------------------------------
    def run(self, i, args):
        p = self.plans.get(i)
        if p is None:
            p = self._bind(i, args)
        T = args[p.i_T]
        w = self._work(T)
        P, kn = w.p, self.kern
        xq, asc = P["xq"], P["asc"]
        if p.kind == 0:                         # 임베딩 → 잔차 + 층 0 qkv 입력
            ids, par = args[p.i_ids], 0
            assert ids.dtype == torch.int32 and ids.is_contiguous()
            kn["embed"].launch(T, 672, 0, ids.data_ptr(), p.emb, p.emb_scale, p.normalizer, p.w_in, p.qkv[2],
                               w.p_res[0], xq, asc)
        else:                                   # 층 a 뒷부분
            ao, res = args[p.i_ao], args[p.i_res]
            assert ao.dtype == torch.bfloat16 and ao.is_contiguous() and res.is_contiguous()
            o_out, gu_out, dn_out, pres = P["o_out"], P["gu_out"], P["dn_out"], res.data_ptr()
            kn["quant"][p.nj].launch(T, 512, 0, ao.data_ptr(), p.o[2], xq, asc)
            self._gemm(w, "o", p.o, o_out, T)
            kn["pre_ff"].launch(T, 672, 0, o_out, pres, p.w_pa, p.w_pf, p.gu[2], xq, asc, P["ss1"])
            self._gemm(w, "gu", p.gu, gu_out, T)
            kn["gelu_had"].launch(T, 672, 0, gu_out, p.dn[2], xq, asc)
            self._gemm(w, "dn", p.dn, dn_out, T)
            if p.kind == 2:                     # 최종 norm 후 hidden: 뒤 (출력층·추측 모델) 에서 쓰므로 생성 코드처럼 새 텐서에
                hidden = torch.empty(T, H, dtype=torch.bfloat16, device=ao.device)
                kn["post_ff_final"].launch(T, 672, 0, dn_out, o_out, pres, P["ss1"], p.w_pff, p.w_pa, p.scalar, p.w_in,
                                           hidden.data_ptr())
                return (hidden,)
            par = i & 1
            if pres == w.p_res[par]:            # 들어온 잔차가 이번에 쓸 칸이면 다른 칸에
                par ^= 1
            kn["post_ff"].launch(T, 672, 0, dn_out, o_out, pres, P["ss1"], p.w_pff, p.w_pa, p.scalar, p.w_in, p.qkv[2],
                                 w.p_res[par], xq, asc)
        # 층 b 앞부분
        pos = args[p.i_pos]
        assert pos.dtype == torch.int64 and pos.is_contiguous()
        qkv_out = P["qkv_out"]
        self._gemm(w, "qkv", p.qkv, qkv_out, T)
        sl = self.slots
        if self.kv is None or sl is None:
            kn["qkv"][p.hd].launch(T * p.nb, 256, 0, qkv_out, p.w_q, p.w_k, pos.data_ptr(), p.cs, P["q"], P["k"], P["v"],
                                   p.nkv, HPB)
        else:                                   # 층 i 의 KV 쓰기까지
            kc, st_blk, st_tok, grp, sg = self.kv[i]
            assert sl.dtype == torch.int64 and sl.stride(1) == 1 and sl.shape[1] >= T
            kn["qkv_kv"][p.hd].launch(T * p.nb, 256, 0, qkv_out, p.w_q, p.w_k, pos.data_ptr(), p.cs, P["q"],
                                      P["k"] if self.kv_bf16 else 0, P["v"] if self.kv_bf16 else 0, p.nkv, HPB,
                                      sl.data_ptr() + grp * sl.stride(0) * 8, kc, st_blk, st_tok, sg.data_ptr())
        k, v, q, ao_next = w.views(T, p.hd, p.nkv)
        return k, v, q, ao_next, w.res_view(T, par)
