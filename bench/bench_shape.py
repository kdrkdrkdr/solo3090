"""모양 하나 (N, K) × 행 수 M 의 우리 행렬곱을 지속 부하로 (전력 상한 아래의 실제 속도): ms/호출, 열 타일당 µs, 클럭, 전력.
실행: python bench/bench_shape.py N,K M [N,K M ...] [--sec 6]"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from bench_w4a8 import ours_fn  # noqa: E402

args = sys.argv[1:]
sec = 6.0
if "--sec" in args:
    i = args.index("--sec")
    sec = float(args[i + 1])
    del args[i:i + 2]
with torch.inference_mode():
    for nk, m in zip(args[0::2], args[1::2]):
        N, K = map(int, nk.split(","))
        m = int(m)
        packed = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
        scale = (torch.rand(N, K // 32, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
        f = ours_fn((packed, scale))
        x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
        f(x)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(40):
                f(x)
        g.replay(); torch.cuda.synchronize()
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                             stdout=subprocess.PIPE, text=True)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            g.replay(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); t0 = time.time(); n = 0
        while time.time() - t0 < sec:
            for _ in range(5):
                g.replay()
            n += 5; torch.cuda.synchronize()
        e1.record(); torch.cuda.synchronize()
        p.terminate()
        L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[18:] if l.count(",") == 1]
        us = e0.elapsed_time(e1) / (n * 40) * 1e3
        clk = sum(float(v[0]) for v in L) / len(L); pw = sum(float(v[1]) for v in L) / len(L)
        print(f"N {N:6d} K {K:6d} M {m:4d}: {us:8.1f} us/call  {us / (N / 128):7.2f} us per 128 cols  clock {clk:5.0f} MHz  power {pw:4.0f} W", flush=True)
        del g, x, f, packed, scale
        torch.cuda.empty_cache()
