"""본 모델·추측 모델 순전파: vLLM 생성 코드 조각 (vllm_glue) 사이사이에 KV 쓰기·어텐션 (borrowed) 을 끼워 실행.

vLLM 실행 방식과 같게 세 가지로 부른다 (어느 쪽이든 같은 커널·같은 패딩 크기라 수치가 같음):
  eager     forward()     프리필이 섞인 단계: 조각을 그대로 실행
  PIECEWISE forward_pw()  토큰 <= 128: 조각마다 CUDA graph (토큰 수를 capture 크기로 패딩), 어텐션·KV 쓰기는 graph 밖.
                          기본 끔 (VRAM 0.36 GiB, 쓰이는 단계가 드묾) — runner.py SOLO_PW=1
  FULL      runner 가 forward() 전체 (어텐션 포함) 를 graph 하나로 녹화

조각 인자는 vLLM computation_graph 의 submod 인자 이름 그대로 index.json 에 있고, 이름을 보고 우리 텐서를 연결한다.
고정 인자 (가중치·RoPE 표) 는 미리 만들어 두고, 실행 인자 (토큰 수·입력·위치·잔차·어텐션 출력) 만 매번 채운다.
"""
import hashlib
import os
import re

import torch

from . import attn as A
from . import borrowed as B
from .config import MAX_MODEL_LEN
from .vllm_glue import GluePart, rope_caches

_ATTN_OUT = re.compile(r"^output_\d+$")             # 어텐션 출력 버퍼 (output_parallel 은 잔차)
_RUNTIME = {"s72", "s47", "l_input_ids_", "l_positions_", "l_hidden_states_", "output_parallel"}


def _is_runtime(name):
    return name in _RUNTIME or bool(_ATTN_OUT.match(name)) or name.startswith("hidden_states")


def _fill(static, T, ids=None, hidden=None, positions=None, attn_out=None, residual=None):
    """고정 인자 목록의 실행 인자 자리 (이름 문자열) 를 채움."""
    out = []
    for a in static:
        if not isinstance(a, str):
            out.append(a)
        elif a in ("s72", "s47"):
            out.append(T)
        elif a == "l_input_ids_":
            out.append(ids)
        elif a == "l_hidden_states_":
            out.append(hidden)
        elif a == "l_positions_":
            out.append(positions)
        elif _ATTN_OUT.match(a):
            out.append(attn_out)
        else:                                           # hidden_states*, output_parallel = 잔차
            out.append(residual)
    return out


def _hash(t):
    return hashlib.sha1(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:12]


# ---------------------------------------------------------------------------
_T_LAYER = re.compile(r"^l_self_modules_layers_modules_(\d+)_(modules|buffers)_(.+)$")

_OUR_ATTN = os.environ.get("SOLO_ATTN", "ours") != "triton"       # triton = vLLM Triton 커널 (비교용)
_OUR_ATTN_PF = os.environ.get("SOLO_ATTN_PF", "ours") != "triton"  # 프리필·섞인 단계 어텐션


def _attend(q, kc, vc, ao, cu, max_q, seq_lens, max_k, window, block_table, ks, vs):
    """우리 CUDA 커널 (solo3090/attn.py, RHT 포함: 쿼리 <= 4 토큰인 요청은 생성용 커널, 긴 요청은 프리필 커널).
    프리필 커널이 쌍 단위 (블록 = (쿼리 묶음, KV 헤드)) 로 바뀐 뒤로는 작은 조각 (쿼리 5..127) 도 Triton 보다 빨라서
    (34 토큰 조각 sliding 203 → 169 µs, 128 × 4 요청 185 → 66 µs) 크기와 무관하게 우리 커널.
    vLLM Triton 커널은 요청 > 32 (커널 한도) 또는 비교 스위치 (SOLO_ATTN=triton, SOLO_ATTN_PF=triton) 일 때만."""
    pf = _OUR_ATTN_PF and q.shape[0] <= 512                       # 프리필 조각이 든 섞인 단계 (토큰 합은 스케줄러 예산 512 이하)
    if _OUR_ATTN and seq_lens.shape[0] <= A.MAXSEQ and (max_q <= 4 or pf):
        A.attention(q, kc, vc, ao, cu, max_q, seq_lens, window, block_table, ks, vs)
    else:
        B.attention(q, kc, vc, ao, cu, max_q, seq_lens, max_k, window, block_table, ks, vs)

_T_LINEAR = re.compile(r"^(self_attn_modules_qkv_proj|self_attn_modules_o_proj|mlp_modules_gate_up_proj|mlp_modules_down_proj)"
                       r"_parameters_(input_global_scale|weight_packed|weight_scale|weight_zero_point)_$")
_T_LINEAR_KEY = {"self_attn_modules_qkv_proj": "qkv", "self_attn_modules_o_proj": "o",
                 "mlp_modules_gate_up_proj": "gate_up", "mlp_modules_down_proj": "down"}
_NORMS = {"input_layernorm_parameters_weight_": "input_layernorm",
          "post_attention_layernorm_parameters_weight_": "post_attention_layernorm",
          "pre_feedforward_layernorm_parameters_weight_": "pre_feedforward_layernorm",
          "post_feedforward_layernorm_parameters_weight_": "post_feedforward_layernorm",
          "self_attn_modules_q_norm_parameters_weight_": "q_norm",
          "self_attn_modules_k_norm_parameters_weight_": "k_norm"}


class TargetForward:
    """본 모델 60층. 조각 출력 = (k, v, q, 어텐션 출력 버퍼, 잔차), 마지막 조각 = (최종 norm 후 hidden,)."""

    def __init__(self, model):
        self.m = model
        self.L = model.cfg.L
        # 작은 연산 (glue): 기본 fused_kv = 합친 CUDA 커널 (solo3090/glue.py) + KV 쓰기도 qkv 커널 안에서.
        # SOLO_GLUE=fused 면 KV 쓰기는 따로, triton 이면 vLLM 생성 코드 (비교용).
        mode = os.environ.get("SOLO_GLUE", "fused_kv")
        if mode in ("fused", "fused_kv"):
            from .glue import FusedGlue
            self.g = FusedGlue("backbone", kv_model=model if mode == "fused_kv" else None)
        else:
            self.g = GluePart("backbone")
        self.kv_in_glue = mode == "fused_kv"
        self.zero_point = torch.empty(0, dtype=torch.int32, device=model.dev)      # Marlin 대칭 양자화 (영점 없음)
        self.normalizer = torch.tensor(model.cfg.H ** 0.5, dtype=torch.bfloat16, device=model.dev)
        self.rope = rope_caches(model.cfg, model.dev, int(os.environ.get("SOLO_ROPE_POS", MAX_MODEL_LEN)))
        self.static = {i: [self._resolve(n) for n in names] for i, names in self.g.args.items()}
        self.pw = {}                    # PIECEWISE: 토큰 수 → (입력 버퍼, 위치 버퍼, 조각 graph 들, 조각 출력 (weak ref), 마지막 출력)
        self.trace = None               # 비교용 기록 (tests/cmp_traces.py): 층마다 어텐션 출력 해시

    def _resolve(self, n):
        m = self.m
        if _is_runtime(n):
            return n
        if n.endswith("embed_tokens_parameters_weight_packed_"):
            return m.emb_packed
        if n.endswith("embed_tokens_parameters_weight_scale_"):
            return m.emb_scale
        if n.endswith("buffers_normalizer_"):
            return self.normalizer
        if n == "l_self_modules_norm_parameters_weight_":
            return m.final_norm
        mm = _T_LAYER.match(n)
        assert mm, n
        ly, rest = m.layers[int(mm.group(1))], mm.group(3)
        if rest == "layer_scalar_":
            return ly["scalar"]
        if rest == "self_attn_modules_rotary_emb_buffers_cos_sin_cache_":
            return self.rope[ly["global"]]
        if rest in _NORMS:
            return ly[_NORMS[rest]]
        ml = _T_LINEAR.match(rest)
        assert ml, n
        w, s, gs, _, _ = ly[_T_LINEAR_KEY[ml.group(1)]]
        return {"weight_packed": w, "weight_scale": s, "input_global_scale": gs,
                "weight_zero_point": self.zero_point}[ml.group(2)]

    def _run(self, i, T, **kw):
        return self.g.run(i, _fill(self.static[i], T, **kw))

    def _attention(self, i, out, slots, cu, max_q, seq_lens, max_k, block_table, ntok=None):
        """층 i: KV 쓰기 (패딩 행은 슬롯 -1 이라 건너뜀) → 어텐션 (실제 토큰 ntok 행만)."""
        k, v, q, ao, _ = out
        m = self.m
        _, kc, vc, ks, vs = m.kv[i]
        grp = m.layer_group[i]
        window = (-1, -1) if m.layers[i]["global"] else (m.cfg.window - 1, 0)
        if not self.kv_in_glue:
            B.kv_write(k, v, kc, vc, slots[grp], ks, vs)
        n = ao.shape[0] if ntok is None else ntok
        _attend(q[:n], kc, vc, ao[:n], cu, max_q, seq_lens, max_k, window, block_table[grp], ks, vs)
        if self.trace is not None and not torch.cuda.is_current_stream_capturing():
            self.trace.append(("A", i, _hash(ao[:n]), n))

    def forward(self, ids, positions, slots, cu, max_q, seq_lens, max_k, block_table):
        """ids/positions (T,), slots (그룹, T), cu (요청+1,), seq_lens (요청,), block_table (그룹, 요청, 최대 블록).
        반환: 최종 norm 후 hidden (T, H)."""
        T = ids.shape[0]
        if self.kv_in_glue:
            self.g.slots = slots
        out = self._run(0, T, ids=ids.to(torch.int32), positions=positions)
        for i in range(self.L):
            self._attention(i, out, slots, cu, max_q, seq_lens, max_k, block_table)
            out = self._run(i + 1, T, positions=positions, attn_out=out[3], residual=out[4])
        return out[0]

    # --- PIECEWISE --------------------------------------------------------
    @torch.inference_mode()
    def capture_pw(self, sizes, pool, slots=None):
        """vLLM CUDAGraphWrapper 와 같게: 크기마다 (큰 것부터) forward 를 한 번 돌며 조각을 차례로 녹화, 풀 하나 공유.
        조각 출력은 다음 조각을 녹화하는 동안만 붙잡고 그 뒤로는 weak ref 만 보관 → 메모리를 다음 녹화가 재사용.
        (재생 때 한 크기의 조각들이 차례로 돌고, 조각 출력은 바로 다음 조각까지만 쓰이므로 안전)"""
        from vllm.utils.torch_utils import weak_ref_tensors
        dev = self.m.dev
        if self.kv_in_glue:
            self.g.slots = slots
        for T in sorted(sizes, reverse=True):
            ids = torch.zeros(T, dtype=torch.int32, device=dev)
            pos = torch.zeros(T, dtype=torch.long, device=dev)
            graphs, outs, prev = [], [], None
            for i in range(self.L + 1):
                if i == 0:
                    fn = lambda: self._run(0, T, ids=ids, positions=pos)
                else:
                    fn = (lambda p=prev, i=i: self._run(i, T, positions=pos, attn_out=p[3], residual=p[4]))
                fn()                                    # 워밍업 1회 (vLLM cudagraph_num_of_warmups = 1)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    o = fn()
                graphs.append(g)
                outs.append(weak_ref_tensors(o))
                prev = o
            self.pw[T] = (ids, pos, graphs, outs, prev)    # 마지막 출력 (hidden) 은 강한 참조
        torch.cuda.synchronize()

    def forward_pw(self, Tp, ids, positions, slots, cu, max_q, seq_lens, max_k, block_table, ntok):
        """입력은 Tp 로 패딩된 값 (패딩 슬롯 -1). 반환: hidden (Tp, H), 앞 ntok 행이 유효."""
        sids, spos, graphs, outs, _ = self.pw[Tp]
        sids.copy_(ids.to(torch.int32))
        spos.copy_(positions)
        graphs[0].replay()
        for i in range(self.L):
            self._attention(i, outs[i], slots, cu, max_q, seq_lens, max_k, block_table, ntok=ntok)
            graphs[i + 1].replay()
        return outs[self.L][0]


# ---------------------------------------------------------------------------
_D_LAYER = re.compile(r"^l_self_modules_model_modules_layers_modules_(\d+)_(modules|buffers)_(.+)$")
_D_WEIGHTS = {"input_layernorm_parameters_weight_": "input_layernorm",
              "post_attention_layernorm_parameters_weight_": "post_attention_layernorm",
              "pre_feedforward_layernorm_parameters_weight_": "pre_feedforward_layernorm",
              "post_feedforward_layernorm_parameters_weight_": "post_feedforward_layernorm",
              "self_attn_modules_q_norm_parameters_weight_": "q_norm",
              "self_attn_modules_q_proj_parameters_weight_": "q",
              "self_attn_modules_o_proj_parameters_weight_": "o",
              "mlp_modules_gate_up_proj_parameters_weight_": "gate_up",
              "mlp_modules_down_proj_parameters_weight_": "down",
              "layer_scalar_": "scalar"}


class DraftForward:
    """MTP 추측 모델 4층 (q 만, KV 는 본 모델 층 58/59 것을 읽음). 조각 출력 = (q, 어텐션 출력 버퍼, 잔차),
    마지막 조각 = (norm 후 hidden, post_projection hidden). 모든 행에 대해 계산 (vLLM 과 같음)."""

    def __init__(self, drafter, model, rope):
        self.d, self.m = drafter, model
        self.g = GluePart("eagle_head")
        self.n = len(drafter.layers)
        self.normalizer = torch.tensor(model.cfg.H ** 0.5, dtype=torch.bfloat16, device=model.dev)
        self.rope = rope
        self.static = {i: [self._resolve(n) for n in names] for i, names in self.g.args.items()}

    def _resolve(self, n):
        d, m = self.d, self.m
        if _is_runtime(n):
            return n
        if n.endswith("embed_tokens_parameters_weight_packed_"):     # 임베딩은 본 모델 것을 공유
            return m.emb_packed
        if n.endswith("embed_tokens_parameters_weight_scale_"):
            return m.emb_scale
        if n.endswith("buffers_normalizer_"):
            return self.normalizer
        if n == "l_self_modules_model_modules_pre_projection_parameters_weight_":
            return d.pre_proj
        if n == "l_self_modules_model_modules_post_projection_parameters_weight_":
            return d.post_proj
        if n == "l_self_modules_model_modules_norm_parameters_weight_":
            return d.norm
        mm = _D_LAYER.match(n)
        assert mm, n
        ly, rest = d.layers[int(mm.group(1))], mm.group(3)
        if rest == "self_attn_modules_rotary_emb_buffers_cos_sin_cache_":
            return self.rope[ly["global"]]
        return ly[_D_WEIGHTS[rest]]

    def forward(self, tokens, hidden, positions, cu, max_q, seq_lens, max_k, block_table):
        """tokens (T,), hidden (T, 5376) = 본 모델 최종 norm 후 hidden (또는 직전 단계 post_projection 출력).
        반환: (norm 후 hidden (T, 1024), post_projection hidden (T, 5376))."""
        T = tokens.shape[0]
        d, m = self.d, self.m
        out = self.g.run(0, _fill(self.static[0], T, ids=tokens.to(torch.int32), hidden=hidden, positions=positions))
        for i in range(self.n):
            q, ao, res = out
            src = d.kv_src[i]
            _, kc, vc, ks, vs = m.kv[src]
            window = (-1, -1) if d.layers[i]["global"] else (d.window - 1, 0)
            _attend(q, kc, vc, ao, cu, max_q, seq_lens, max_k, window, block_table[m.layer_group[src]], ks, vs)
            out = self.g.run(i + 1, _fill(self.static[i + 1], T, positions=positions, attn_out=ao, residual=res))
        return out[0], out[1]
