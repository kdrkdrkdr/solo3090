"""int4 KV 어텐션 지속 부하 벤치 (전력 상한 약 340 W 에서의 실제 속도): Triton (borrowed.attention) vs 우리 (attn.attention).

모양마다 같은 호출 REP 번을 CUDA graph 하나로 → 1.5 초 데우기 → SEC 초 반복 재생, nvidia-smi 로 SM 클럭·전력을 같이 기록.
    tools/gpu.sh python bench/bench_attn_sustained.py [--shapes P1,M1] [--only sliding|global] [--impl both|ours|triton] [--sec 3]

모양 이름: P = 프리필 (요청 1 개), M = 섞인 단계 (프리필 + 생성 요청들), D = 생성 단계
"""
import argparse
import os
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from solo3090 import attn, borrowed as B   # noqa: E402
from test_attn import Pool, NQ             # noqa: E402

# (이름, [(문맥 = 이미 캐시에 있는 토큰, 새 쿼리 토큰)...])
SHAPES = {
    "P512c0": [(0, 512)],                                   # 새 프롬프트 첫 조각
    "P512c1.5k": [(1536, 512)],                             # 프롬프트 뒤 조각 / prefix 적중
    "P512c4k": [(4096, 512)],
    "P128x4": [(0, 128)] * 4,                               # 짧은 프롬프트 4 개
    "M448+16x4": [(1024, 448)] + [(2000, 4)] * 16,          # 프리필 하나 + 생성 16 개
    "M256+128+8x4": [(512, 256), (3000, 128)] + [(1500, 4)] * 8,
    "M64x4+16x4": [(2048, 64)] * 4 + [(2048, 4)] * 16,
    "D16x4": [(2044, 4)] * 16,                              # 생성 단계 (비교용)
    # 엔진 생성 단계 (기록의 생성 요청 문맥 분포): 16 요청 × 4 토큰, 문맥 300~1300
    "E16x4": [(c, 4) for c in (1168, 1159, 1123, 1023, 992, 1062, 1035, 1275, 1125, 1084, 1039, 674, 684, 296, 691, 900)],
    "T16x4": [(28, 4)] * 16,                                # 고정 비용 확인용 (쌍마다 타일 1 개)
    "E16x1": [(c, 1) for c in (1168, 1159, 1123, 1023, 992, 1062, 1035, 1275, 1125, 1084, 1039, 674, 684, 296, 691, 900)],
}
REP = 10
# 엔진 기록 (tests/test_vs_vllm_offline.py --trace → 단계 구성) 에서 뽑은 대표 섞인 단계: 총 토큰 ~480 / 335 / 195 / 60
_RJ = os.path.join(ROOT, "bench", "out", "pf_shapes.json")
if os.path.exists(_RJ):
    import json
    for _k, _v in json.load(open(_RJ))["rep"].items():
        SHAPES[f"R{_k}"] = [tuple(x) for x in _v]


def sustained(fn, sec):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(REP):
            fn()
    g.replay()
    torch.cuda.synchronize()
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    while time.time() - t0 < 1.5:
        g.replay()
        torch.cuda.synchronize()
    n = 0
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    t0 = time.time()
    while time.time() - t0 < sec:
        for _ in range(5):
            g.replay()
        n += 5
        torch.cuda.synchronize()
    e1.record()
    torch.cuda.synchronize()
    p.terminate()
    L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[16:] if l.count(",") == 1]
    us = e0.elapsed_time(e1) * 1000 / (n * REP)
    clk = sum(float(x[0]) for x in L) / max(1, len(L))
    pw = sum(float(x[1]) for x in L) / max(1, len(L))
    del g
    return us, clk, pw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--impl", default="both")
    ap.add_argument("--sec", type=float, default=3.0)
    ap.add_argument("--fused", type=int, default=1)
    ap.add_argument("--plain", action="store_true", help="ours 를 fused 와 plain (RHT 바깥) 둘 다")
    a = ap.parse_args()
    gen = torch.Generator().manual_seed(2)
    names = a.shapes.split(",") if a.shapes else list(SHAPES)
    print(f"{'layer':8s} {'shape':14s} {'impl':7s} {'us/call':>9s} {'MHz':>6s} {'W':>5s} {'uJ/call':>8s}")
    for kind in ("sliding", "global"):
        if a.only and kind != a.only:
            continue
        for name in names:
            sp = SHAPES[name]
            lens = [c + n for c, n in sp]
            qlens = [n for _, n in sp]
            pool = Pool(kind, lens, gen)
            dev = pool.kc.device
            cu = [0]
            for x in qlens:
                cu.append(cu[-1] + x)
            cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
            sl_t = torch.tensor(lens, dtype=torch.int32, device=dev)
            q = (torch.randn(cu[-1], NQ, pool.hd, generator=gen) * 0.15).to(dev, torch.bfloat16)
            o = torch.empty_like(q)
            mq = max(qlens)
            impls = {"triton": lambda: B.attention(q, pool.kc, pool.vc, o, cu_t, mq, sl_t, max(lens), pool.window,
                                                    pool.table, pool.ks, pool.vs),
                     "ours": lambda: attn.attention(q, pool.kc, pool.vc, o, cu_t, mq, sl_t, pool.window, pool.table,
                                                    pool.ks, pool.vs, fused=bool(a.fused))}
            impls["plain"] = lambda: attn.attention(q, pool.kc, pool.vc, o, cu_t, mq, sl_t, pool.window, pool.table,
                                                    pool.ks, pool.vs, fused=False)
            lst = ["triton", "ours"] if a.impl == "both" else [a.impl]
            if a.plain:
                lst.append("plain")
            for im in lst:
                try:
                    us, clk, pw = sustained(impls[im], a.sec)
                except Exception as e:          # noqa: BLE001
                    print(f"{kind:8s} {name:14s} {im:7s} 실패: {str(e)[:80]}")
                    continue
                print(f"{kind:8s} {name:14s} {im:7s} {us:9.1f} {clk:6.0f} {pw:5.0f} {us * pw:8.0f}", flush=True)
            del pool
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
