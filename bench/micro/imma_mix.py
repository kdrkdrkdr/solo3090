import ctypes, sys
ROOT = __import__("os").path.abspath(__file__ + "/../../..")
sys.path.insert(0, ROOT)
import torch
from solo3090.cubin import Module, ptr
mod = Module(ROOT + rf"\build\imma_mix.cubin")
out = torch.empty(82 * 4 * 1024, dtype=torch.int32, device="cuda")
names = {"mix0": "IMMA only", "mix1": "IMMA + 4 IMAD", "mix2": "IMMA + 4 IMAD + dequant", "mix3": "IMMA + 4 IADD + dequant"}
for name in names:
    for warps, bps in ((8, 1), (8, 2), (16, 1)):
        k = mod.kernel(name); iters = 4000
        args = [ptr(out), ctypes.c_int(iters)]
        try:
            k((82 * bps,), (warps * 32,), args); torch.cuda.synchronize()
        except Exception as e:
            print(name, warps, bps, "launch failed", e); continue
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(5): k((82 * bps,), (warps * 32,), args)
        e1.record(); torch.cuda.synchronize()
        t = e0.elapsed_time(e1) / 5 / 1e3
        ops = 82 * bps * warps * iters * 16 * 16 * 8 * 32 * 2
        print(f"{names[name]:26s} warps/blk {warps:2d} x {bps} blk/SM: {ops / t / 1e12:6.1f} TOPS ({ops / t / 284e12 * 100:3.0f}%)")
