"""int8 묶인 출력층 + softcap + argmax 를 커널 하나로 (csrc/lmhead.cu → build/lmhead.cubin): 행마다 토큰 번호만.

기준 경로 (model.py logits_from_normed + argmax, drafter.py head + argmax) 와 같은 결과:
  z = bf16((x @ (u - 128)^T) · s),  f = bf16 softcap (c > 0 일 때),  argmax (같은 값이면 작은 번호).
활성값은 행마다 2 의 거듭제곱 배 → radix 256 자리수 nd 개 (nd=2: 행 최댓값의 2^-7 배, nd=3: 2^-15 배 이상 원소는 정확) 로 바꿔
int8 텐서코어로 계산 (가중치 바이트를 그대로 씀). 자세한 건 csrc/lmhead.cu 머리말.

사용:
  head = LMHeadArgmax(emb_packed, emb_scale, softcap=30.0)       # 한 번 (버퍼 미리 할당)
  ids = head(h)                 # h (M, K) bf16 (행 stride 자유, 열 연속) → (M,) int64. CUDA graph 녹화 가능.
  head(h, out=buf[:M])          # 출력 버퍼 지정
"""
import ctypes
import os

import torch

from .cubin import Module
from .config import ROOT

CUBIN = os.environ.get("SOLO_LMHEAD_CUBIN") or os.path.join(ROOT, "build", "lmhead.cubin")
CHUNK = 64            # 한 번에 처리하는 행 (NT = 8)
BV, KC_MIN, NTHR = 128, 64, 256


def _read_cfg():
    """csrc/lmhead_cfg.h 의 DEF(NT, ND, STAGES, KC, MT, WM, MINB) → {nd: {nt: (stages, kc, mt, wm)}}."""
    import re
    cfg = {}
    for m in re.finditer(r"^DEF\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)", open(os.path.join(ROOT, "csrc", "lmhead_cfg.h"), encoding="utf-8").read(), re.M):
        nt, nd, st, kc, mt, wm, _ = map(int, m.groups())
        cfg.setdefault(nd, {})[nt] = (st, kc, mt, wm)
    return cfg


CFG = _read_cfg()
_mod = None


def _module():
    global _mod
    if _mod is None:
        _mod = Module(CUBIN)
    return _mod


def _kernels(nd):
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    m = _module()
    prep = m.kernel(f"lmhead_prep_d{nd}")
    if not getattr(prep, "_ready", False):
        prep.signature(vp, ci, vp, vp, vp, vp, ci, ci, ci)
        prep._ready = True
    mains = {}
    for nt, (st, kc, mt, wm) in CFG[nd].items():
        k = m.kernel(f"lmhead_nt{nt}_d{nd}")
        smem = st * (BV * mt * kc + nd * nt * 8 * kc) + 128          # + 128: 커널이 128 B 정렬로 맞춤
        if not getattr(k, "_ready", False):
            k.set_max_smem(smem)              # 정적 공유 메모리와 합쳐 48 KB 를 넘을 수 있어 항상
            k.signature(vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, cf, vp, vp)
            k._ready = True
        mains[nt] = (k, smem, NTHR * wm, BV * mt)
    return prep, mains


class LMHeadArgmax:
    """packed (V, K/4) int32 (바이트 = q+128) + scale (V, 1) 또는 (V,) bf16 → 행별 argmax.

    softcap: 0 이면 없음 (drafter), 본 모델 30.
    suppress: 제외할 토큰 번호 (LongTensor) 또는 None — logits 를 -inf 로 둔 것과 같음.
    nd: 활성값 자리수. 2 = 실제 hidden 878 행에서 현재 경로와 argmax 100% 일치, softcap 전 z 오차 ≤ 6.3e-3 (bf16 출력 반올림의 1/20),
        M=64 지속 부하 1.29 배 빠름. 3 = 오차 ≤ 3.7e-6 (기본).
    """

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor, softcap: float = 0.0, suppress=None, nd: int = 3,
                 margin: bool = False):
        self.w = packed.view(torch.uint8)
        assert self.w.is_contiguous() and self.w.dim() == 2
        self.V, self.K = self.w.shape
        assert self.V % (2 * BV) == 0 and self.K % 128 == 0, (self.V, self.K)
        self.ws = scale.reshape(-1).contiguous()
        assert self.ws.dtype == torch.bfloat16 and self.ws.numel() == self.V
        self.softcap = float(softcap or 0.0)
        self.nd = nd
        dev = self.w.device
        if suppress is not None and len(suppress):
            m = torch.zeros(self.V // 32, dtype=torch.int64, device=dev)
            idx = torch.as_tensor(suppress, dtype=torch.long, device=dev)
            m.index_put_((idx // 32,), torch.ones_like(idx) << (idx % 32), accumulate=True)   # 중복 없는 번호 가정
            m = torch.where(m >= 2**31, m - 2**32, m)             # 비트 31 → int32 음수 (비트 그대로)
            self.mask = m.to(torch.int32).contiguous()
            self._pmask = self.mask.data_ptr()
        else:
            self.mask, self._pmask = None, 0
        # 작업 버퍼 (행 CHUNK 개 분량, graph 안에서도 같은 주소)
        self.xd = torch.empty(nd * CHUNK * self.K, dtype=torch.int8, device=dev)
        self.tsum = torch.empty(nd * CHUNK, dtype=torch.int32, device=dev)
        self.rs = torch.empty(CHUNK, dtype=torch.float32, device=dev)
        self.keys = torch.zeros(CHUNK, dtype=torch.int64, device=dev)
        self.counter = torch.zeros(1, dtype=torch.int32, device=dev)     # 마지막 블록이 0 으로 되돌림
        # margin=True: 행마다 1·2 위 logit 차도 냄 (__call__ 의 margin= 에 f32 텐서). 커널이 (최대, 둘째) 를 pairs 에 모음
        self.pairs = torch.zeros(CHUNK, dtype=torch.int64, device=dev) if margin else None
        self._ppairs = self.pairs.data_ptr() if margin else 0
        self.prep, self.mains = _kernels(nd)
        self._p = (self.xd.data_ptr(), self.tsum.data_ptr(), self.rs.data_ptr(), self.keys.data_ptr(),
                   self.counter.data_ptr(), self.w.data_ptr(), self.ws.data_ptr())

    def __call__(self, h: torch.Tensor, out: torch.Tensor = None, margin: torch.Tensor = None) -> torch.Tensor:
        M, K = h.shape
        assert K == self.K and h.dtype == torch.bfloat16 and h.stride(1) == 1
        assert h.data_ptr() % 16 == 0 and h.stride(0) % 8 == 0
        if out is None:
            out = torch.empty(M, dtype=torch.int64, device=h.device)
        pxd, pts, prs, pkeys, pcnt, pw, pws = self._p
        ldx = h.stride(0)
        for r0 in range(0, M, CHUNK):
            m = min(CHUNK, M - r0)
            nt = (m + 7) // 8
            kern, smem, nthr, bv = self.mains[nt]
            self.prep.launch(nt * 8, NTHR, 0, h.data_ptr() + r0 * ldx * 2, ldx, pxd, pts, prs, pkeys, m, nt * 8, K)
            if margin is not None:
                assert self._ppairs and margin.dtype == torch.float32 and margin.stride(0) == 1 and margin.numel() >= M
                kern.launch(self.V // bv, nthr, smem, pxd, pts, prs, pw, pws, self._pmask, pkeys, pcnt,
                            out.data_ptr() + r0 * 8, m, K, self.softcap, self._ppairs, margin.data_ptr() + r0 * 4)
            else:
                kern.launch(self.V // bv, nthr, smem, pxd, pts, prs, pw, pws, self._pmask, pkeys, pcnt,
                            out.data_ptr() + r0 * 8, m, K, self.softcap, 0, 0)
        return out
