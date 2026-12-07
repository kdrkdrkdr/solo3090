"""VRAM 이 어디에 쓰이는지: 엔진을 만든 직후 (1) torch 할당·예약량, (2) 살아 있는 CUDA 텐서 전수 조사 (저장소 단위, 소유자 이름),
(3) 소설 요청 앞 n 개를 돌린 뒤의 최대값. 실행: tools/gpu.sh python tools/vram_report.py [--n 40]"""
import argparse
import gc
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=40)
a = ap.parse_args()
G = 2 ** 30


def smi():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,power.draw,temperature.gpu,fan.speed,clocks.sm", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    return o


def stats(tag):
    print(f"[{tag}] allocated {torch.cuda.memory_allocated() / G:.2f}  max_allocated {torch.cuda.max_memory_allocated() / G:.2f}  "
          f"reserved {torch.cuda.memory_reserved() / G:.2f}  max_reserved {torch.cuda.max_memory_reserved() / G:.2f} GiB | smi: {smi()}", flush=True)


from solo3090.engine import build  # noqa: E402
from solo3090.config import EOS, MAX_MODEL_LEN  # noqa: E402
from solo3090.scheduler import EngineLoop, Request  # noqa: E402
import solo3090.w4a8 as W  # noqa: E402
import solo3090.attn as A  # noqa: E402

stats("start")
sched, runner = build()
torch.cuda.synchronize()
stats("built")

# 소유자 이름: 객체 그래프를 따라가며 저장소 주소 → 이름
names = {}
seen = set()


def walk(o, name, depth=0):
    if id(o) in seen or depth > 6:
        return
    seen.add(id(o))
    if torch.is_tensor(o):
        if o.is_cuda:
            names.setdefault(o.untyped_storage().data_ptr(), name)
        return
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{name}[{k!r}]"[:90], depth + 1)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            walk(v, f"{name}[{i}]", depth + 1)
    elif hasattr(o, "__dict__") and not isinstance(o, type):
        for k, v in vars(o).items():
            walk(v, f"{name}.{k}", depth + 1)


walk(runner, "runner")
walk(sched, "sched")
for mod, nm in ((W, "w4a8"), (A, "attn")):
    for k, v in vars(mod).items():
        if isinstance(v, (dict, list, tuple)) or torch.is_tensor(v):
            walk(v, f"{nm}.{k}")

stor = {}
for o in gc.get_objects():
    try:
        if torch.is_tensor(o) and o.is_cuda:
            s = o.untyped_storage()
            stor[s.data_ptr()] = (s.nbytes(), tuple(o.shape), str(o.dtype).replace("torch.", ""))
    except Exception:
        pass
tot = sum(v[0] for v in stor.values())
print(f"\n살아 있는 CUDA 저장소 {len(stor)} 개, 합 {tot / G:.2f} GiB (allocated 와의 차 = 파이썬에서 안 보이는 것: graph 풀 등)")
groups = {}
for p, (nb, shp, dt) in stor.items():
    nm = names.get(p, "(이름 없음)")
    key = nm.split("[")[0] if nb < 64 << 20 else nm
    groups.setdefault(key, [0, 0, shp, dt])
    groups[key][0] += nb
    groups[key][1] += 1
for k, (nb, cnt, shp, dt) in sorted(groups.items(), key=lambda x: -x[1][0])[:45]:
    print(f"  {nb / G:7.3f} GiB  x{cnt:<5d} {k:60s} {dt} {shp if cnt == 1 else ''}")

reqs = torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))[:a.n]
loop = EngineLoop(sched, runner, on_finish=lambda r: None)
for i, r in enumerate(reqs):
    sched.add_request(Request(i, r["prompt_ids"], r["max_tokens"], EOS, MAX_MODEL_LEN))
steps = 0
with torch.inference_mode():
    while sched.has_requests() or loop.batch_queue:
        loop.step()
        steps += 1
        if steps in (30, 150, 300):
            stats(f"step {steps}")
torch.cuda.synchronize()
stats("end")
print(torch.cuda.memory_summary(abbreviated=True))
