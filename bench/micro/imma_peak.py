import os, sys, ctypes, subprocess, threading, time
ROOT = __import__("os").path.abspath(__file__ + "/../../..")
sys.path.insert(0, ROOT)
import torch
from solo3090.cubin import Module, ptr
mod = Module(ROOT + rf"\build\imma_peak.cubin")
out = torch.empty(82 * 16 * 1024, dtype=torch.int32, device="cuda")
for name, ch in (("imma8", 8), ("imma16", 16)):
    for warps in (4, 8, 16):
        k = mod.kernel(name); iters = 20000
        args = [ptr(out), ctypes.c_int(iters)]
        k((82 * 2,), (warps * 32,), args); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(5): k((82 * 2,), (warps * 32,), args)
        e1.record(); torch.cuda.synchronize()
        t = e0.elapsed_time(e1) / 5 / 1e3
        ops = 82 * 2 * warps * iters * ch * 16 * 8 * 32 * 2
        print(f"{name} warps/blk {warps:2d} (2 blk/SM): {ops / t / 1e12:6.1f} TOPS  ({ops / t / 284e12 * 100:.0f}% of 284)")
