"""우리 W4A8 행렬곱 커널 (csrc/w4a8.cu → build/w4a8.cubin) 의 파이썬 쪽: 가중치 재배치와 호출.

같은 양자화 (vLLM / Marlin act-int8 과 같은 값):
  활성값  : 토큰별 int8 (per_token_quant_int8_gs 결과 xq, a_scale = absmax/127 × 전역 스케일)
  가중치  : 체크포인트 int4 g32 대칭 (0..15 = q+8)
  그룹스케일: round(s / smax × 4096) 정수, 전역 스케일 = smax / 4096 (a_scale 에 곱해져 들어옴)
"""
import os

import torch

from .cubin import Module, ptr
from .config import ROOT

CUBIN = os.environ.get("SOLO_W4A8_CUBIN") or os.path.join(ROOT, "build", "w4a8.cubin")
MAX_M = 128
_mod = None
_ws = {}


def _module():
    global _mod
    if _mod is None:
        _mod = Module(CUBIN)
    return _mod


def repack(wp_nk8: torch.Tensor, scale_ng: torch.Tensor, rows: int = 2048):
    """체크포인트 (N, K/8) int32 (니블 i = k 8j+i, 값 q+8) + (N, K/32) bf16 스케일
    → (w [N/8, K/128, 32, 4] int32, s [K/32, N] int16, 전역 스케일 f32 스칼라 텐서).
    w: 스레드 (lane = 4·gi + tig) 의 단어 j (= k128 안 32 묶음 j) 가 열 n8·8+gi, k = 32j + {4tig+e (슬롯 2e), 16+4tig+e (슬롯 2e+1)}.
    로드 중 메모리를 아끼려고 행 rows 개씩 나눠 변환."""
    N, K8 = wp_nk8.shape
    K = K8 * 8
    shifts = torch.arange(0, 32, 4, device=wp_nk8.device, dtype=torch.int32)
    w = torch.empty(N // 8, K // 128, 32, 4, dtype=torch.int32, device=wp_nk8.device)
    for r0 in range(0, N, rows):
        part = wp_nk8[r0:r0 + rows]
        n = part.shape[0]
        u = ((part.unsqueeze(-1) >> shifts) & 0xF).reshape(n, K)       # k = 8j + i
        # k = k128·128 + j·32 + half·16 + tig·4 + e,  n = n8·8 + gi
        u = u.reshape(n // 8, 8, K // 128, 4, 2, 4, 4)                 # (n8, gi, k128, j, half, tig, e)
        u = u.permute(0, 2, 1, 5, 3, 6, 4).reshape(n // 8, K // 128, 32, 4, 8)   # 마지막 8 = 니블 슬롯 2e+half
        v = (u << shifts).sum(-1, dtype=torch.int64)
        w[r0 // 8:(r0 + n) // 8] = torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)
        del u, v
    smax = scale_ng.max().float()
    s_int = (scale_ng.float() / smax * 4096).round().to(torch.int16).t().contiguous()   # (K/32, N)
    gs = (smax / 4096).reshape(()).to(torch.float32)
    return w, s_int, gs


def prepare(wp_nk8: torch.Tensor, scale_ng: torch.Tensor):
    """엔진용: borrowed.marlin_prepare 와 같은 모양의 묶음 (가중치, 정수 스케일, 전역 스케일, N, K)."""
    w, s, gs = repack(wp_nk8, scale_ng)
    return w, s, gs, wp_nk8.shape[0], wp_nk8.shape[1] * 8


def glue_gemm(a, w, bias, s, a_scales, global_scale, zeros, perm, type_id, m, n, k, *flags):
    """glue 코드의 torch.ops.vllm.marlin_gemm.default(...) 자리에 들어가는 호출 (인자 순서 같음).
    a: int8 활성값 (m, k), a_scales: (m, 1) f32 (전역 스케일 포함).
    m > 128 이면 커널 한 번에 행 타일 여러 개 (블록 묶음이 같은 가중치 조각을 동시에 처리 → DRAM 은 한 번만 읽음),
    그래도 넘는 행 (타일 MAX_RT 개 초과) 은 나눠 부름."""
    out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    pa, ps, po = a.data_ptr(), a_scales.data_ptr(), out.data_ptr()
    pw, pss = w.data_ptr(), s.data_ptr()
    for r0 in range(0, m, MAX_M * MAX_RT):
        _launch(pa + r0 * k, ps + r0 * 4, pw, pss, po + r0 * n * 2, min(MAX_M * MAX_RT, m - r0), n, k)
    return out


KC, STAGES, A_STRIDE, SLABS = 128, 3, 144, 4
N_SM = 82
THREADS = 256


def _block_n(mt):
    return 256 if mt <= 4 else 128


def _smem(mt):
    bn = _block_n(mt)
    return STAGES * (bn // 8 * 512 + mt * 16 * A_STRIDE + SLABS * bn * 2)


def _pmax(N, K, G, bn):
    """열 타일 하나를 나눠 맡는 블록 수의 최대 (작업 버퍼 크기)."""
    kc = K // KC
    W = N // bn * kc
    return max(((t * kc + kc) * G - 1) // W - ((t * kc + 1) * G - 1) // W + 1 for t in range(N // bn))


_plans = {}
MAX_RT = int(os.environ.get("SOLO_W4A8_MAX_RT", "4"))      # 커널 한 번에 처리하는 행 타일 (128 행) 수
WS_FLOATS = 44 << 20        # 공유 작업 버퍼 (fp32 176 MB: 가장 큰 경우 = gate_up 43008 열, 행 타일 4 개)
WS_FLAGS = 1 << 14


def _plan(M, N, K):
    """(행 블록 수, 행 타일 수, N, K) 마다 한 번: 커널·grid·작업 버퍼·깃발·공유 메모리 크기를 정해 둠."""
    import ctypes
    rt = (M + MAX_M - 1) // MAX_M
    mt = 8 if rt > 1 else (M + 15) // 16
    key = (mt, rt, N, K)
    p = _plans.get(key)
    if p is None:
        bn = _block_n(mt)
        assert K % KC == 0 and N % bn == 0 and rt <= MAX_RT
        G = N_SM // rt                                  # 묶음 수 (묶음마다 블록 rt 개)
        # 작업 버퍼 (나뉜 열 타일의 fp32 조각) 와 깃발은 모든 모양·행 타일 수가 하나를 같이 씀: 행렬곱은 한 번에 하나만 돌고,
        # 깃발은 커널이 끝날 때 0 으로 되돌아옴. (조합마다 따로 잡으면 합계 약 1 GB — 그만큼을 KV 풀에 씀)
        pm = _pmax(N, K, G, bn)
        if "shared" not in _ws:
            _ws["shared"] = (torch.empty(WS_FLOATS, dtype=torch.float32, device="cuda"),
                             torch.zeros(WS_FLAGS, dtype=torch.int32, device="cuda"))
        ws, flags = _ws["shared"]
        assert rt * (N // bn) * pm * MAX_M * bn <= WS_FLOATS and rt * (N // bn) * pm <= WS_FLAGS, (N, K, rt)
        kern = _module().kernel(f"w4a8_m{mt}")
        if not getattr(kern, "_ready", False):
            kern.set_max_smem(_smem(mt))
            vp, ci = ctypes.c_void_p, ctypes.c_int
            kern.signature(vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci)
            kern._ready = True
        p = _plans[key] = (kern, _smem(mt), ws.data_ptr(), flags.data_ptr(), pm, rt, G * rt)
    return p


def _launch(pxq, pas, pw, ps, pout, M, N, K):
    kern, smem, pws, pfl, pm, rt, grid = _plan(M, N, K)
    kern.launch(grid, THREADS, smem, pxq, pas, pw, ps, pout, pws, pfl, M, N, K, pm, rt)


def matmul(xq: torch.Tensor, a_scale: torch.Tensor, w: torch.Tensor, s: torch.Tensor, N: int, K: int,
           out: torch.Tensor = None) -> torch.Tensor:
    """xq (M, K) int8, a_scale (M,) f32 → (M, N) bf16. M <= 512."""
    M = xq.shape[0]
    if out is None:
        out = torch.empty(M, N, dtype=torch.bfloat16, device=xq.device)
    _launch(xq.data_ptr(), a_scale.data_ptr(), w.data_ptr(), s.data_ptr(), out.data_ptr(), M, N, K)
    return out
