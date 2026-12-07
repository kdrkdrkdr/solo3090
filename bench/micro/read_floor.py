import ctypes, subprocess, sys, time
ROOT = __import__("os").path.abspath(__file__ + "/../../..")
sys.path.insert(0, ROOT)
import torch
from solo3090.cubin import Module, ptr
mod = Module(ROOT + rf"\build\read_floor.cubin")
GB = 4
src = torch.empty(GB << 30, dtype=torch.uint8, device="cuda"); src.random_(0, 255)
out = torch.zeros(4096, dtype=torch.int32, device="cuda")
n16 = (GB << 30) // 16
def run(name, grid, thr, smem=0, sec=4.0):
    k = mod.kernel(name)
    if smem: k.set_max_smem(smem)
    args = [ptr(src), ptr(out), ctypes.c_longlong(n16)]
    for _ in range(5): k((grid,), (thr,), args, smem=smem)
    torch.cuda.synchronize()
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
    t0 = time.time(); n = 0
    while time.time() - t0 < 1.5:
        k((grid,), (thr,), args, smem=smem); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record(); t0 = time.time()
    while time.time() - t0 < sec:
        for _ in range(5): k((grid,), (thr,), args, smem=smem)
        n += 5; torch.cuda.synchronize()
    e1.record(); torch.cuda.synchronize(); p.terminate()
    L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[18:] if l.count(",") == 1]
    t = e0.elapsed_time(e1) / n / 1e3
    clk = sum(float(x[0]) for x in L) / len(L); pw = sum(float(x[1]) for x in L) / len(L)
    gbs = (GB << 30) / t / 1e9
    print(f"{name} grid {grid:4d} x {thr:3d} thr: {gbs:5.0f} GB/s  clock {clk:5.0f} MHz  power {pw:4.0f} W  -> 16.6 GB in {16.57e9 / gbs / 1e6:5.1f} ms, {16.57e9 / gbs / 1e9 * pw:5.2f} J", flush=True)
for grid, thr in ((82, 256), (164, 256), (328, 256), (656, 128), (1312, 64)):
    run("rd_ldg", grid, thr)
for grid, thr in ((82, 256), (82, 512), (164, 256)):
    run("rd_cpa", grid, thr, smem=3 * 16384)
