"""이 장치에서 실제로 잡을 수 있는 VRAM 한계 확인: 128 MiB 씩 잡아 가며 (값을 써서 실제로 올림) mem_get_info 여유와
쓰기 속도를 봄. WDDM 이 전용 메모리가 모자랄 때 시스템 메모리로 넘기면 (sysmem fallback) 실패하지 않고 느려지기만 하므로,
여유가 0 근처일 때 쓰기 시간이 튀는지로 구분."""
import subprocess
import time

import torch

G = 2 ** 30
bufs = []
torch.zeros(1, device="cuda")
print("start: free %.3f GiB" % (torch.cuda.mem_get_info()[0] / G))
try:
    for i in range(400):
        t = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        t.fill_(1)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        bufs.append(t)
        free = torch.cuda.mem_get_info()[0] / G
        if free < 1.2 or i % 20 == 0:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            print(f"allocated {len(bufs) * 128 / 1024:6.2f} GiB  free {free:6.3f}  fill {dt:6.2f} ms  smi {smi}", flush=True)
except torch.OutOfMemoryError as e:
    print("OOM at", len(bufs) * 128 / 1024, "GiB:", str(e)[:160])
