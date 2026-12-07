"""어텐션 커널 결정성 스트레스: 엔진 조건 (FULL graph 재생, 패딩 요청 = 쿼리 0·길이 0·블록표 0, 요청마다 다른 문맥,
sliding window 경계를 넘는/안 넘는 요청 섞임, 추측 모델 1 토큰) 에서 같은 입력으로 N 번 재생해 출력 비트를 비교.

    tools/gpu.sh python tests/test_attn_det.py [--n 300]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solo3090 import attn          # noqa: E402
from test_attn import Pool, NQ     # noqa: E402


def stress(kind, lens, ql, pad, n, gen, qls=None, graph=True):
    pool = Pool(kind, lens, gen)
    dev = pool.kc.device
    qls = qls or [min(ql, L) for L in lens]
    ql = max(qls)
    cu = [0]
    for x in qls:
        cu.append(cu[-1] + x)
    T = cu[-1]
    cu_t = torch.tensor(cu + [T] * pad, dtype=torch.int32, device=dev)
    sl_t = torch.tensor(lens + [0] * pad, dtype=torch.int32, device=dev)
    table = torch.cat([pool.table, torch.zeros(pad, pool.max_blocks, dtype=torch.int32, device=dev)])
    q = (torch.randn(T, NQ, pool.hd, generator=gen) * 0.15).to(dev, torch.bfloat16)
    o = torch.zeros_like(q)
    fn = lambda: attn.attention(q, pool.kc, pool.vc, o, cu_t, ql, sl_t, pool.window, table, pool.ks, pool.vs)
    fn()
    torch.cuda.synchronize()
    ref = o.clone()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
    bad = 0
    maxd = 0.0
    for _ in range(n):
        o.zero_()
        g.replay() if graph else fn()
        torch.cuda.synchronize()
        if not torch.equal(o, ref):
            bad += 1
            maxd = max(maxd, (o.float() - ref.float()).abs().max().item())
    try:                                     # 진단 빌드 (DEBUG_RACE) 에만 있는 위험 순간 카운터
        race = f"  위험 순간 누적 {attn._read_global('attn_race')[0]}"
    except Exception:                        # noqa: BLE001
        race = ""
    print(f"{kind:7s} n={len(lens):2d}+{pad} q={ql} {'graph' if graph else 'eager'}: 다른 결과 {bad}/{n}  (최대 차이 {maxd:.3g}){race}", flush=True)
    del pool
    torch.cuda.empty_cache()
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--prefill", action="store_true", help="프리필·섞인 단계 모양 (eager + graph)")
    a = ap.parse_args()
    gen = torch.Generator().manual_seed(5)
    tot = 0
    if a.prefill:
        # (문맥, 쿼리): 엔진의 섞인 단계 모양 + 새 프롬프트 + 큰 배치
        specs = [[(204, 260), (204, 120)] + [(800, 4)] * 13 + [(650, 4)],
                 [(400, 371)] + [(900, 4)] * 15 + [(0, 0)],
                 [(204, 180)] + [(700, 4)] * 4,
                 [(0, 512)], [(3000, 300), (20, 9)] + [(1500, 4)] * 8]
        for kind in ("sliding", "global"):
            for sp in specs:
                lens = [c + q for c, q in sp if q > 0]
                qls = [q for c, q in sp if q > 0]
                pad = sum(1 for c, q in sp if q == 0)
                for gr in (False, True):
                    tot += stress(kind, lens, 0, pad, a.n, gen, qls=qls, graph=gr)
        print("합계 다른 결과:", tot)
        return
    for kind in ("sliding", "global"):
        mixed = [300, 900, 1023, 1024, 1025, 1500, 2600, 4000, 700, 3333, 120, 2047, 5000, 64, 1800]
        tot += stress(kind, mixed, 4, 1, a.n, gen)                       # 15 요청 + 패딩 1 (16)
        tot += stress(kind, mixed[:5], 4, 1, a.n, gen)                   # 5 + 패딩 1 (6)
        tot += stress(kind, [2000, 3000, 1100], 4, 1, a.n, gen)          # 3 + 패딩 1 (4)
        tot += stress(kind, mixed[:7], 1, 1, a.n, gen)                   # 추측 모델 1 토큰, 7 + 패딩 1 (8)
        tot += stress(kind, [1500], 1, 0, a.n, gen)
    print("합계 다른 결과:", tot)


if __name__ == "__main__":
    main()
