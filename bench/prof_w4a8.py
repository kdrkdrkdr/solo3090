"""ncu 용: 모양 하나 × M 하나로 우리 커널을 몇 번 부름. python bench/prof_w4a8.py <shape> <M>"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "bench"))
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch
from bench_w4a8 import SHAPES, ours_fn
name, m = sys.argv[1], int(sys.argv[2])
N, K = (SHAPES[name][:2] if name in SHAPES else map(int, name.split(",")))   # 이름 또는 "N,K"
with torch.inference_mode():
    packed = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
    scale = (torch.rand(N, K // 32, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
    f = ours_fn((packed, scale))
    x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
    for _ in range(4):
        f(x)
    torch.cuda.synchronize()
