"""추측 모델용 bf16 행렬곱 (csrc/dmm.cu → build/dmm.cubin) 의 파이썬 쪽: 행 16 개 이하, 가중치는 체크포인트 모양 (N, K) 그대로.

    out = dmm.matmul(x, W)              # x (M, K) bf16, W (N, K) bf16 → (M, N) bf16.  M <= 16, N % 128 == 0, K % 32 == 0
    dmm.glue_mm(x, W.t(), out=buf)      # 생성 코드의 extern_kernels.mm(x, 뒤집은 뷰, out=) 자리에 들어가는 꼴 (vllm_glue 가 치환)

커널 둘: dmm_stream (가중치를 블록 GRID 개가 고르게 나눠 읽으며 부분합을 작업 버퍼에) → dmm_reduce (부분합을 정해진 순서로 더해 bf16).
작업 버퍼 (블록마다 부분합 2 칸) 는 한 번 만들어 모든 층이 차례로 같이 씀 (같은 스트림 전제). 상태가 남지 않아 CUDA graph 에
그대로 녹화된다. 호스트 동기화 없음.
"""
import ctypes
import os

import torch

from . import cubin
from .config import ROOT

CUBIN = os.environ.get("SOLO_DMM_CUBIN") or os.path.join(ROOT, "build", "dmm.cubin")
GRID = int(os.environ.get("SOLO_DMM_GRID", "82"))       # 블록 수 (= SM 수): 단위를 같은 개수씩 나눔. 많으면 부분합이 늘어 느림
MAX_M, NB, KU, THREADS = 16, 128, 32, 256
# 엔진 (glue_mm) 에서 우리 커널로 보낼 모양 (N, K): 출력 1024 짜리 (o, down, pre_proj). 그 밖은 cuBLAS 가 더 빠름
# (bench/micro/drafter_mm.py). None 이면 할 수 있는 모양 전부.
SHAPES = {(1024, 8192), (1024, 10752), (1024, 16384)}
_kern = None
_bufs = {}


def _kernel():
    global _kern
    if _kern is None:
        vp, ci = ctypes.c_void_p, ctypes.c_int
        m = cubin.Module(CUBIN)
        _kern = (m.kernel("dmm_stream").signature(vp, vp, vp, ci, ci, ci), m.kernel("dmm_reduce").signature(vp, vp, ci, ci, ci, ci))
        _kern[0].set_max_smem(96 * 1024)
    return _kern


def _buffers(dev, grid):
    b = _bufs.get((dev, grid))
    if b is None:                       # part[블록][0|1][묶음 안 행 128][행 16] fp32
        part = torch.empty(grid * 2 * NB * 16, dtype=torch.float32, device=dev)
        b = _bufs[(dev, grid)] = (part, part.data_ptr())
    return b


def ok(M, N, K):
    """우리 커널로 할 수 있는 모양인가: 단위 수 >= 블록 수, 묶음 수 <= 블록 수."""
    return M <= MAX_M and N % NB == 0 and K % KU == 0 and N // NB <= GRID <= (N // NB) * (K // KU)


def launch(px, pw, pout, M, N, K, dev):
    stream, reduce = _kernel()
    _, ppart = _buffers(dev, GRID)
    units = (N // NB) * (K // KU)
    stream.launch(GRID, THREADS, (units + GRID - 1) // GRID * 1024, px, pw, ppart, M, N, K)
    reduce.launch((N * 4 + 63) // 64, 64, 0, ppart, pout, M, N, K, GRID)


def matmul(x, W, out=None):
    M, K = x.shape
    N = W.shape[0]
    assert x.dtype == torch.bfloat16 and W.dtype == torch.bfloat16 and x.is_contiguous() and W.is_contiguous()
    assert W.shape[1] == K and ok(M, N, K), (M, N, K)
    if out is None:
        out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    launch(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, x.device)
    return out


def glue_mm(a, bt, out):
    """extern_kernels.mm(a, bt, out=out) 과 같은 인자. bt 는 가중치 (N, K) 를 뒤집어 본 뷰 (K, N), 간격 (1, K)."""
    M, K = a.shape
    N = bt.shape[1]
    if not ((SHAPES is None or (N, K) in SHAPES) and ok(M, N, K) and bt.stride() == (1, K) and a.is_contiguous()
            and a.dtype == torch.bfloat16):
        return torch.mm(a, bt, out=out)
    launch(a.data_ptr(), bt.data_ptr(), out.data_ptr(), M, N, K, a.device)
    return out
