"""int4 KV 디코드 어텐션: 우리 CUDA 커널 (solo3090/attn.py) vs vLLM Triton (borrowed.attention), CUDA graph 안에서 잼.

graph 하나에 같은 호출을 REP 번 녹화 → 재생 시간 / REP = 호출 하나 (층 하나) 의 시간.
- triton : borrowed.attention 전체 (q RHT 3 커널 + 어텐션 [+ reduce] + 역 RHT 2 커널) — 엔진이 지금 층마다 쓰는 것
- fused  : 우리 커널 하나 (RHT 를 안에서)
- plain  : vLLM 과 같은 경계 (_rht_fwd + 우리 커널 + _rht_inv_out)

    tools/gpu.sh python bench/bench_attn.py [--only sliding|global]
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from solo3090 import attn, borrowed as B   # noqa: E402
from test_attn import Pool, NQ             # noqa: E402

REP = 20


def graph_time(fn, rep=REP, iters=10):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()                                           # 준비 (Triton 컴파일·버퍼)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(rep):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / rep)
    ts.sort()
    return ts[len(ts) // 2]


NO_TRITON = False


def bench(kind, lens, qlen, gen):
    pool = Pool(kind, lens, gen)
    dev = pool.kc.device
    cu = [0]
    for _ in lens:
        cu.append(cu[-1] + qlen)
    T = cu[-1]
    cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
    sl_t = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = (torch.randn(T, NQ, pool.hd, generator=gen) * 0.15).to(dev, torch.bfloat16)
    o = torch.empty_like(q)
    a = (pool.kc, pool.vc)
    kv_bytes = sum(min(L, (pool.window[0] + qlen) if pool.window[0] >= 0 else L) for L in lens) * pool.nkv * (pool.hd + 8)
    t_tr = float("nan") if NO_TRITON else graph_time(lambda: B.attention(q, *a, o, cu_t, qlen, sl_t, max(lens), pool.window, pool.table, pool.ks, pool.vs))
    t_fu = graph_time(lambda: attn.attention(q, *a, o, cu_t, qlen, sl_t, pool.window, pool.table, pool.ks, pool.vs))
    t_pl = graph_time(lambda: attn.attention(q, *a, o, cu_t, qlen, sl_t, pool.window, pool.table, pool.ks, pool.vs,
                                             fused=False))
    del pool
    torch.cuda.empty_cache()
    return t_tr, t_fu, t_pl, kv_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--shapes", default=None, help="쉼표로 구분한 모양 이름 일부 (예: '16x4 ctx2k,1x4 ctx8k')")
    ap.add_argument("--no-triton", action="store_true")
    args = ap.parse_args()
    global NO_TRITON
    NO_TRITON = args.no_triton
    gen = torch.Generator().manual_seed(1)
    shapes = [
        ("16x4 ctx1k", [1024] * 16, 4),
        ("16x4 ctx2k", [2048] * 16, 4),
        ("16x4 ctx4k", [4096] * 16, 4),
        ("16x4 mix1-4k", [int(x) for x in torch.randint(1000, 4096, (16,), generator=gen)], 4),
        ("8x4 ctx2k", [2048] * 8, 4),
        ("4x4 ctx2k", [2048] * 4, 4),
        ("1x4 ctx2k", [2048], 4),
        ("1x4 ctx8k", [8192], 4),
        ("16x1 ctx2k", [2048] * 16, 1),
        ("8x1 ctx2k", [2048] * 8, 1),
        ("4x1 ctx4k", [4096] * 4, 1),
        ("1x4 ctx64", [64], 4),
        ("1x1 ctx64", [64], 1),
    ]
    print(f"{'layer':8s} {'shape':14s} {'triton us':>10s} {'fused us':>9s} {'plain us':>9s} {'speedup':>8s} {'fused GB/s':>10s}")
    for kind in ("sliding", "global"):
        if args.only and kind != args.only:
            continue
        for name, lens, ql in shapes:
            if args.shapes and not any(x in name for x in args.shapes.split(",")):
                continue
            t_tr, t_fu, t_pl, by = bench(kind, lens, ql, gen)
            print(f"{kind:8s} {name:14s} {t_tr:10.1f} {t_fu:9.1f} {t_pl:9.1f} {t_tr / t_fu:7.2f}x {by / t_fu / 1e3:10.0f}",
                  flush=True)


if __name__ == "__main__":
    main()
