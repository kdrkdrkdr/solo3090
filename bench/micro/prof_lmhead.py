"""ncu 용: 출력층 argmax 커널을 몇 번 실행 (무작위 가중치). python bench/micro/prof_lmhead.py M [nd] [K]"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from solo3090.lmhead import LMHeadArgmax  # noqa: E402

M = int(sys.argv[1]) if len(sys.argv) > 1 else 16
nd = int(sys.argv[2]) if len(sys.argv) > 2 else 3
K = int(sys.argv[3]) if len(sys.argv) > 3 else 5376
V = 262144
packed = torch.randint(-2**31, 2**31 - 1, (V, K // 4), dtype=torch.int32, device="cuda")
scale = (torch.rand(V, 1, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
head = LMHeadArgmax(packed, scale, softcap=30.0 if K == 5376 else 0.0, nd=nd)
x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
for _ in range(3):
    head(x)
torch.cuda.synchronize()
print(head(x)[:4].tolist())
