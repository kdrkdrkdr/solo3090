"""마이크로벤치 구성별 지속 부하 (각 4 초) 에서 처리량·SM 클럭·전력. 인자: feed 번호들"""
import ctypes, subprocess, sys, time
ROOT = __import__("os").path.abspath(__file__ + "/../../..")
sys.path.insert(0, ROOT)
import torch
from solo3090.cubin import Module, ptr
mod = Module(ROOT + rf"\build\imma_feed.cubin")
out = torch.empty(82 * 1024, dtype=torch.int32, device="cuda")
STAGE = 8 * 4 * 512 + 4 * 16 * 144 + 4 * 256 * 2
src = torch.randint(0, 255, (82 * 4096 + 17 * STAGE,), dtype=torch.uint8, device="cuda")
for f in [int(x) for x in sys.argv[1:]]:
    k = mod.kernel(f"feed{f}"); k.set_max_smem(3 * STAGE); units = 1000
    args = [ptr(out), ptr(src), ctypes.c_int(units)]
    for _ in range(20): k((82,), (256,), args, smem=3 * STAGE)
    torch.cuda.synchronize()
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
    t0 = time.time(); n = 0
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
    while time.time() - t0 < 4:
        for _ in range(20): k((82,), (256,), args, smem=3 * STAGE)
        n += 20; torch.cuda.synchronize()
    e1.record(); torch.cuda.synchronize()
    p.terminate(); L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[10:] if l.count(",") == 2]
    t = e0.elapsed_time(e1) / n / 1e3
    ops = 82 * 8 * units * 4 * 16 * 16 * 8 * 32 * 2
    clk = sum(float(x[0]) for x in L) / len(L); pw = sum(float(x[1]) for x in L) / len(L); tp = max(float(x[2]) for x in L)
    print(f"feed{f:<4d}: {ops / t / 1e12:6.1f} TOPS ({ops / t / 284e12 * 100:3.0f}%)  clock {clk:5.0f} MHz  power {pw:4.0f} W  temp {tp:.0f}C  -> {ops / t / 1e12 / clk * 1695:6.1f} TOPS at 1695 MHz")
