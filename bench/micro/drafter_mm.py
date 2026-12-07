"""추측 모델 행렬곱 (bf16, 16 행) 지속 부하: cuBLAS (torch.mm, 생성 코드가 거는 꼴) 대 우리 커널 (solo3090/dmm.py).

추측 모델의 실제 가중치 18 개 (순전파 한 번이 쓰는 행렬곱 전부) 로:
  1) 모양별: 같은 모양의 층들을 번갈아 (가중치가 L2 에 남지 않게) CUDA graph 로 반복 → 호출당 µs, 가중치 읽기 GB/s
  2) 순전파 한 번 분량 (18 개를 순서대로) 을 graph 하나로: 전부 cuBLAS / 우리 커널이 되는 모양 전부 / 엔진 설정 (dmm.SHAPES 만 우리)
1.5 초 데운 뒤 --sec 초 반복, nvidia-smi 로 SM 클럭·전력을 같이 기록.
    tools/gpu.sh python bench/micro/drafter_mm.py [--m 16] [--sec 2] [--grids 82,164]
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import torch  # noqa: E402

from solo3090 import dmm  # noqa: E402
from test_dmm import drafter_weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=16)
ap.add_argument("--sec", type=float, default=2.0)
ap.add_argument("--grids", default="82")
a = ap.parse_args()
dev, bf = "cuda", torch.bfloat16
MIX = dmm.SHAPES                                            # 엔진 설정: 출력 1024 짜리 (o, down, pre_proj) 만 우리 커널


def sustained(fn, sec, calls):
    """fn 을 graph 하나로 녹화해 반복 재생. 반환: (호출당 µs, 클럭 MHz, 전력 W)."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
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
        for _ in range(20):
            g.replay()
        n += 20
        torch.cuda.synchronize()
    e1.record()
    torch.cuda.synchronize()
    p.terminate()
    L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[16:] if l.count(",") == 1]
    clk = sum(float(x[0]) for x in L) / max(1, len(L))
    pw = sum(float(x[1]) for x in L) / max(1, len(L))
    return e0.elapsed_time(e1) * 1000 / (n * calls), clk, pw


with torch.inference_mode():
    ws = drafter_weights()
    xs = {K: (torch.randn(a.m, K, device=dev) * 3).to(bf) for K in {w.shape[1] for _, w in ws}}
    outs = {N: torch.empty(a.m, N, dtype=bf, device=dev) for N in {w.shape[0] for _, w in ws}}
    cublas = lambda W: torch.mm(xs[W.shape[1]], W.t(), out=outs[W.shape[0]])
    ours = lambda W: (dmm.matmul(xs[W.shape[1]], W, out=outs[W.shape[0]]) if dmm.ok(a.m, *W.shape) else cublas(W))
    mixed = lambda W: (ours if tuple(W.shape) in MIX else cublas)(W)
    shapes = {}
    for name, W in ws:
        shapes.setdefault(tuple(W.shape), []).append(W)
    grids = [int(x) for x in a.grids.split(",")]
    print(f"M = {a.m} 행. 값 = 호출당 µs (가중치 읽기 GB/s) [클럭 MHz, 전력 W]", flush=True)
    for (N, K), Ws in sorted(shapes.items()):
        mb = N * K * 2 / 1e6
        reps = max(1, 8 // len(Ws))

        def run(f):
            def body():
                for _ in range(reps):
                    for W in Ws:
                        f(W)
            return sustained(body, a.sec, reps * len(Ws))
        us, clk, pw = run(cublas)
        line = [f"{K:5d}→{N:5d} x{len(Ws)} {mb:5.1f} MB | cuBLAS {us:6.1f} ({mb / us * 1e3:4.0f}) [{clk:4.0f}, {pw:3.0f}]"]
        for G in grids:
            dmm.GRID = G
            if not dmm.ok(a.m, N, K):
                line.append(f"ours G={G}      – (묶음 수 > 블록 수)")
                continue
            us, clk, pw = run(ours)
            line.append(f"ours G={G} {us:6.1f} ({mb / us * 1e3:4.0f}) [{clk:4.0f}, {pw:3.0f}]")
        print(" | ".join(line), flush=True)
    dmm.GRID = grids[0]
    tot_mb = sum(w.numel() * 2 for _, w in ws) / 1e6
    for label, f in (("전부 cuBLAS", cublas), ("되는 모양 전부 우리", ours), ("엔진 설정 (출력 1024 만 우리)", mixed)):
        def fwd():
            for _, W in ws:
                f(W)
        us, clk, pw = sustained(fwd, a.sec, 1)
        print(f"순전파 한 번 (행렬곱 18 개, {tot_mb:.0f} MB) {label:24s}: {us:7.1f} µs ({tot_mb / us * 1e3:4.0f} GB/s) "
              f"[{clk:4.0f} MHz, {pw:3.0f} W]", flush=True)
sys.stdout.flush()
os._exit(0)
