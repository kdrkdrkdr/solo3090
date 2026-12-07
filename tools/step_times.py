"""SOLO_STEPTIME=1 로 돌린 오프라인 테스트의 .steps 파일들을 모드·토큰 구간별로 비교.
사용: python tools/step_times.py a.pt.steps b.pt.steps"""
import sys
from collections import defaultdict

import torch


def bucket(mode, T):
    if mode != "eager":
        return mode
    for hi in (256, 384, 512):
        if T <= hi:
            return f"eager<={hi}"
    return "eager>512"


res = {}
for p in sys.argv[1:]:
    agg = defaultdict(lambda: [0, 0, 0.0])
    for m, T, ms in torch.load(p):
        a = agg[bucket(m, T)]
        a[0] += 1
        a[1] += T
        a[2] += ms
    res[p] = agg
keys = sorted(set().union(*[set(a) for a in res.values()]))
hdr = "".join(f" | {p.split('/')[-1][:18]:>18s} steps   tok/st  total_s  ms/step" for p in res)
print(f"{'bucket':11s}{hdr}")
for k in keys:
    line = f"{k:11s}"
    for p, agg in res.items():
        n, t, ms = agg.get(k, [0, 0, 0.0])
        line += f" | {'':18s} {n:5d} {t / max(n, 1):8.0f} {ms / 1e3:8.2f} {ms / max(n, 1):8.2f}"
    print(line)
for p, agg in res.items():
    print(f"{p}: total GPU step time {sum(v[2] for v in agg.values()) / 1e3:.2f} s over {sum(v[0] for v in agg.values())} steps")
