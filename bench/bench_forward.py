"""W4A8 행렬곱 '순전파 하나' (60 층 = 240 호출, 실제 모양 비율) 를 지속 부하로: ms/순전파, SM 클럭, 전력, 에너지.
엔진은 전력 상한 (약 340 W) 에 붙어 돌므로, 짧은 버스트 벤치 (bench_w4a8.py) 가 아니라 이 값이 실제 속도를 정함.
실행: python bench/bench_forward.py [--impl ours|marlin] [--ms 4,64,128] [--sec 5]
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from bench_w4a8 import SHAPES, marlin_fn, ours_fn  # noqa: E402
from solo3090 import borrowed as B  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--impl", default="ours")
ap.add_argument("--ms", default="4,64,128")
ap.add_argument("--sec", type=float, default=5.0)
a = ap.parse_args()

with torch.inference_mode():
    fns = {}
    for name, (N, K, cnt) in SHAPES.items():
        packed = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
        scale = (torch.rand(N, K // 32, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
        fns[name] = (marlin_fn(B.marlin_prepare(packed, scale)) if a.impl == "marlin" else ours_fn((packed, scale)), K, cnt)
        del packed, scale
    for m in [int(x) for x in a.ms.split(",")]:
        # SOLO_BENCH_X: 활성값 분포 (전력의 데이터 의존성 측정용). randn (기본) / pos (모두 양수) / zeros / lap (꼬리가 긴 분포)
        mk = {"randn": lambda K: torch.randn(m, K, device="cuda"), "pos": lambda K: torch.randn(m, K, device="cuda").abs(),
              "zeros": lambda K: torch.zeros(m, K, device="cuda"),
              # 값은 같고 순서만 다른 것들 (채널 순서를 바꾸는 것은 가중치도 같이 바꾸면 결과가 같음 → 전력만 봄)
              "sorted": lambda K: torch.randn(m, K, device="cuda").sort(1).values,                       # 행마다 값 순으로
              "abssorted": lambda K: (lambda x: x.gather(1, x.abs().argsort(1)))(torch.randn(m, K, device="cuda")),   # 크기 순 (부호는 섞임)
              "g32sorted": lambda K: torch.randn(m, K // 32, 32, device="cuda").sort(2).values.reshape(m, K),         # 32 묶음 안에서만
              "colsame": lambda K: torch.randn(1, K, device="cuda").expand(m, K) + 0.05 * torch.randn(m, K, device="cuda"),   # 행끼리 비슷한 값
              "sparse": lambda K: torch.randn(m, K, device="cuda") * (torch.rand(m, K, device="cuda") < 0.25),   # 75% 가 0
              "lap": lambda K: torch.distributions.Laplace(0.0, 1.0).sample((m, K)).cuda() ** 3}[os.environ.get("SOLO_BENCH_X", "randn")]
        xs = {K: mk(K).to(torch.bfloat16) for K in {v[1] for v in fns.values()}}

        def forward():
            for _ in range(10):                             # 층 종류를 섞어서 (sliding 5 : global 1)
                for name, (f, K, cnt) in fns.items():
                    for _ in range(cnt // 10):
                        f(xs[K])
        forward()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            forward()
        g.replay(); torch.cuda.synchronize()
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                             stdout=subprocess.PIPE, text=True)
        t0 = time.time(); n = 0
        while time.time() - t0 < 1.5:                       # 전력 조절이 자리 잡을 때까지
            g.replay(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); t0 = time.time()
        while time.time() - t0 < a.sec:
            for _ in range(5):
                g.replay()
            n += 5; torch.cuda.synchronize()
        e1.record(); torch.cuda.synchronize()
        p.terminate()
        L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[18:] if l.count(",") == 1]
        ms = e0.elapsed_time(e1) / n
        clk = sum(float(x[0]) for x in L) / len(L); pw = sum(float(x[1]) for x in L) / len(L)
        print(f"{a.impl:6s} M={m:4d}: {ms:7.2f} ms/forward  clock {clk:5.0f} MHz  power {pw:4.0f} W  energy {ms * pw / 1e3:5.2f} J", flush=True)
        del g, xs
        torch.cuda.empty_cache()
