"""ncu 용: 한 모양에서 우리 어텐션 커널을 몇 번 부름.  인자: kind nseq ctx qlen"""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from solo3090 import attn
from test_attn import Pool, NQ
kind, n, ctx, ql = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fused = (sys.argv[5] != "0") if len(sys.argv) > 5 else True
gen = torch.Generator().manual_seed(0)
pool = Pool(kind, [ctx] * n, gen)
dev = pool.kc.device
cu = torch.arange(0, n * ql + 1, ql, dtype=torch.int32, device=dev)
sl = torch.full((n,), ctx, dtype=torch.int32, device=dev)
q = (torch.randn(n * ql, NQ, pool.hd, generator=gen) * 0.15).to(dev, torch.bfloat16)
o = torch.empty_like(q)
for _ in range(3):
    attn.attention(q, pool.kc, pool.vc, o, cu, ql, sl, pool.window, pool.table, pool.ks, pool.vs, fused=fused)
torch.cuda.synchronize()
