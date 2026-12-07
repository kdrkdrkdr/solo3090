import ctypes, sys
ROOT = __import__("os").path.abspath(__file__ + "/../../..")
sys.path.insert(0, ROOT)
import torch
from solo3090.cubin import Module, ptr
mod = Module(ROOT + rf"\build\imma_feed.cubin")
out = torch.empty(82 * 1024, dtype=torch.int32, device="cuda")
STAGE = 8 * 4 * 512 + 4 * 16 * 144 + 4 * 256 * 2
src = torch.randint(0, 255, (82 * 4096 + 17 * STAGE,), dtype=torch.uint8, device="cuda")
names = {0: "compute only", 7: "+ smem loads + barrier", 15: "+ cp.async 27 KB (loop)", 31: "  same, no wait_group",
         47: "  cp.async 16 KB (loop)", 79: "  cp.async 24 KB unrolled", 111: "  cp.async 16 KB unrolled"}
for f, label in names.items():
    k = mod.kernel(f"feed{f}"); k.set_max_smem(3 * STAGE); units = 1000
    args = [ptr(out), ptr(src), ctypes.c_int(units)]
    k((82,), (256,), args, smem=3 * STAGE); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(5): k((82,), (256,), args, smem=3 * STAGE)
    e1.record(); torch.cuda.synchronize()
    t = e0.elapsed_time(e1) / 5 / 1e3
    ops = 82 * 8 * units * 4 * 16 * 16 * 8 * 32 * 2
    print(f"{label:36s}: {ops / t / 1e12:6.1f} TOPS ({ops / t / 284e12 * 100:3.0f}%)  {t / units / 82 * 82 * 1e9:.0f} ns/unit")
