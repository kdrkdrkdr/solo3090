"""ncu 용: 현재 경로 (vLLM Triton _i8_logits_kernel) 를 몇 번 실행. python bench/micro/prof_lmhead_cur.py M"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402

M = int(sys.argv[1]) if len(sys.argv) > 1 else 16
V, K = 262144, 5376
packed = torch.randint(-2**31, 2**31 - 1, (V, K // 4), dtype=torch.int32, device="cuda")
scale = (torch.rand(V, 1, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
for _ in range(4):
    B.lm_head_i8(x, packed, scale)
torch.cuda.synchronize()
