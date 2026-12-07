"""vLLM 0.32 (patches/vllm_0.32_windows 적용판) 에서 빌려 쓰는 커널. 2단계에서 모두 우리 CUDA 커널로 바뀌어 기본 경로에서는
쓰지 않음 — 비교·디버그 스위치 (SOLO_ATTN=triton, SOLO_GLUE=triton, SOLO_LMHEAD=old, SOLO_ATTN_CHECK=1) 와
요청 > 32 일 때의 어텐션, Marlin 비교 브랜치에서만 쓰임.

- marlin_prepare : 체크포인트 int4 가중치 → Marlin W4A8 형식 (vLLM process_weights_after_loading 과 같은 변환)
- kv_write       : K/V → int4 KV 캐시 (RHT 회전 후 토큰·헤드별 비대칭 양자화)
- attention      : int4 KV paged attention (2D / 3D split-KV, vLLM 빌더와 같은 3D 설정)
- lm_head_i8     : int8 묶인 출력층
"""
import torch

# vLLM 모듈은 처음 쓸 때 불러옴 (기본 경로에서는 이 파일의 함수를 부르지 않으므로 vLLM 커널 import 도 일어나지 않음)
_v = {}


def _vllm():
    if not _v:
        import vllm.model_executor.layers.quantization.utils.marlin_utils as mu
        import vllm.v1.attention.ops.int4_per_token_head as int4ops
        from vllm import _custom_ops as ops
        from vllm.model_executor.models.gemma4 import _Int8TiedLMHeadMethod
        # Marlin 작업 버퍼 (락 배열): vLLM 은 workspace 관리자가 한 번만 0 으로 만들어 계속 재사용한다. 관리자가 없으면 호출마다
        # 새로 만들고 0 으로 채우므로 같은 크기를 한 번 만들어 재사용하게 바꿔 둔다 (Marlin 커널은 쓴 락을 다시 0 으로 돌려놓음).
        ws = {}

        def persistent(device):
            w = ws.get(device)
            if w is None:
                w = ws[device] = mu.marlin_make_workspace_new(device, mu.MARLIN_MAX_BLOCKS_PER_SM)
            return w
        mu.get_marlin_workspace = persistent
        _v.update(mu=mu, int4ops=int4ops, ops=ops, lm=_Int8TiedLMHeadMethod())
    return _v


def marlin_prepare(wp_nk8: torch.Tensor, scale_ng: torch.Tensor):
    """체크포인트 (N, K/8) int32 + (N, K/32) bf16 → Marlin W4A8 형식 (가중치, 정수 스케일, 전역 스케일, N, K)."""
    v = _vllm()
    ops, mu = v["ops"], v["mu"]
    N = wp_nk8.shape[0]
    K = wp_nk8.shape[1] * 8
    w = ops.gptq_marlin_repack(wp_nk8.t().contiguous(), size_k=K, size_n=N, num_bits=4, is_a_8bit=True)
    s = mu.marlin_permute_scales(scale_ng.t().contiguous(), K, N, 32, is_a_8bit=True)
    s, gs = mu.marlin_act_int8_process_scales(s)
    return w, s, gs, N, K


def kv_write(k, v, kc, vc, slots, ks, vs):
    _vllm()["int4ops"].reshape_and_cache_int4(k, v, kc, vc, slots, k_scale_cache=ks, v_scale_cache=vs)


# ---------------------------------------------------------------------------
# 어텐션 3D(split-KV) 설정: vLLM TritonAttentionMetadataBuilder (v1/attention/backends/triton_attn.py:100-200) 와 같게.
# 임계값 = 128 // 모델 KV 헤드 수(16) = 8 → capture 크기 중 가장 가까운 8, 분할 16, 버퍼 (8, 32, 16, next_pow2(512)).
# 3D 는 쿼리 길이 1 이고 시퀀스 수 <= 8 일 때만 쓰인다 (추측 모델 1·2단계). 모든 층이 같은 값.
SEQ_THRESHOLD_3D = 8
NUM_PAR_SOFTMAX_SEGMENTS = 16
_segm = {}


def _segm_bufs(device):
    b = _segm.get(device)
    if b is None:
        f = torch.float32
        b = (torch.empty(SEQ_THRESHOLD_3D, 32, NUM_PAR_SOFTMAX_SEGMENTS, 512, dtype=f, device=device),
             torch.empty(SEQ_THRESHOLD_3D, 32, NUM_PAR_SOFTMAX_SEGMENTS, dtype=f, device=device),
             torch.empty(SEQ_THRESHOLD_3D, 32, NUM_PAR_SOFTMAX_SEGMENTS, dtype=f, device=device))
        _segm[device] = b
    return b


def attention(q, kc, vc, out, cu_q, max_q, seqused, max_k, window, block_table, ks, vs):
    """q (T, nq, hd) → out. cu_q/seqused/block_table 은 GPU 텐서 (graph 녹화 가능), softmax scale 1.0 (q/k norm 이 대신)."""
    so, sm, se = _segm_bufs(q.device)
    _vllm()["int4ops"].unified_attention_int4(q, kc, vc, out, cu_seqlens_q=cu_q, max_seqlen_q=max_q, seqused_k=seqused,
                                   max_seqlen_k=max_k, softmax_scale=1.0, window_size=window,
                                   block_table=block_table, softcap=0.0, sinks=None, alibi_slopes=None,
                                   use_alibi_sqrt=False, qq_bias=None, output_scale=None, mm_prefix_range=None,
                                   k_scale_cache=ks, v_scale_cache=vs,
                                   seq_threshold_3D=SEQ_THRESHOLD_3D, num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
                                   softmax_segm_output=so, softmax_segm_max=sm, softmax_segm_expsum=se)


# ---------------------------------------------------------------------------
class _Emb:
    def __init__(self, packed, scale):
        self.weight_packed, self.weight_scale = packed, scale


def lm_head_i8(x: torch.Tensor, emb_packed: torch.Tensor, emb_scale: torch.Tensor) -> torch.Tensor:
    """x (T, H) bf16 → logits (T, V) bf16 (행별 int8 가중치)."""
    class L:
        embed = _Emb(emb_packed, emb_scale)
    return _vllm()["lm"].apply(L, x)
