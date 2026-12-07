"""단계 경계 커널 (csrc/step.cu → build/step.cubin) 의 파이썬 쪽. runner.py 가 SOLO_STEP=fused 일 때 씀.

    k = step.kernels()
    k["prepare"].launch(grid, 256, 0, ...)      # 인자 순서는 csrc/step.cu 의 커널 선언 그대로
"""
import ctypes
import os

from . import cubin
from .config import ROOT

CUBIN = os.environ.get("SOLO_STEP_CUBIN") or os.path.join(ROOT, "build", "step.cubin")
THREADS = 256
_k = None


def kernels():
    global _k
    if _k is None:
        vp, ci = ctypes.c_void_p, ctypes.c_int
        m = cubin.Module(CUBIN)
        _k = {"prepare": m.kernel("step_prepare").signature(*([vp] * 20 + [ci] * 10)),
              "sample": m.kernel("step_sample").signature(*([vp] * 24 + [ci] * 9)),
              "store": m.kernel("step_store").signature(vp, vp, vp, vp, vp, ci, ci, ci),
              "alloc": m.kernel("step_alloc").signature(*([vp] * 12 + [ci] * 4))}
    return _k
