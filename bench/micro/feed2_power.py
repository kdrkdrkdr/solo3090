"""공급 방식 비교 (지속 부하): python feed2_power.py <cubin 이름> <MT> <NT>"""
import ctypes, subprocess, sys, time
ROOT = __import__("os").path.abspath(__file__ + "/../../..")
sys.path.insert(0, ROOT)
import torch
from solo3090.cubin import Module, ptr
name, MT, NT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
mod = Module(ROOT + rf"\build\{name}.cubin")
B, A, S = 8 * NT * 512, MT * 16 * 144, 4 * 8 * NT * 8 * 2
units = 400
src = torch.empty(82 * units * (B + S) + (1 << 20), dtype=torch.uint8, device="cuda"); src.random_(0, 255)
asrc = torch.randint(0, 255, (82 * 4096 + 17 * A + (1 << 16),), dtype=torch.uint8, device="cuda")
out = torch.empty(82 * 1024, dtype=torch.int32, device="cuda")
for kn, smem in (("feedA", 3 * (B + A + S)), ("feedB", 3 * A)):
    if smem > 99 * 1024:
        print(f"MT{MT} NT{NT} {kn}: smem {smem // 1024} KB too big, skipped"); continue
    k = mod.kernel(kn); k.set_max_smem(smem)
    args = [ptr(out), ptr(src), ptr(asrc), ctypes.c_int(units)]
    for _ in range(10): k((82,), (256,), args, smem=smem)
    torch.cuda.synchronize()
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
    t0 = time.time(); n = 0
    while time.time() - t0 < 1.5:
        k((82,), (256,), args, smem=smem); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record(); t0 = time.time()
    while time.time() - t0 < 4:
        for _ in range(10): k((82,), (256,), args, smem=smem)
        n += 10; torch.cuda.synchronize()
    e1.record(); torch.cuda.synchronize(); p.terminate()
    L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[18:] if l.count(",") == 1]
    t = e0.elapsed_time(e1) / n / 1e3
    ops = 82 * 8 * units * 4 * MT * NT * 16 * 8 * 32 * 2
    gbs = 82 * units * (B + S) / t / 1e9
    clk = sum(float(x[0]) for x in L) / len(L); pw = sum(float(x[1]) for x in L) / len(L)
    print(f"MT{MT} NT{NT} {kn}: {ops / t / 1e12:6.1f} TOPS  weights {gbs:4.0f} GB/s  {t / units * 1e9:5.0f} ns/unit  clock {clk:5.0f} MHz  power {pw:4.0f} W", flush=True)
