"""bench/power_telemetry.sh 의 기록 요약: 부하 구간 (GPU 사용률 > 90%) 의 순간 전력 분포, 클럭, 온도, 클럭 제한 사유."""
import csv
import sys

import numpy as np

rows = list(csv.reader(open(sys.argv[1] if len(sys.argv) > 1 else "bench/out/power_telemetry.csv", encoding="utf-8")))
hdr = [h.strip() for h in rows[0]]
print("fields:", len(hdr))
data = [r for r in rows[1:] if len(r) == len(hdr)]
col = lambda name: [r[[i for i, h in enumerate(hdr) if h.startswith(name)][0]].strip() for r in data]
num = lambda name: np.array([float(x.split()[0]) if x.split() and x.split()[0].replace('.', '', 1).isdigit() else np.nan for x in col(name)])
util = num("utilization.gpu")
load = util > 90
print(f"samples {len(data)}, under load {load.sum()}")
for name in ("power.draw.instant", "power.draw.average", "enforced.power.limit", "clocks.current.sm", "clocks.current.memory", "temperature.gpu",
             "temperature.memory", "temperature.gpu.tlimit", "fan.speed", "utilization.memory"):
    try:
        v = num(name)[load]
        v = v[~np.isnan(v)]
        if len(v):
            print(f"  {name:26s} mean {v.mean():8.1f}  min {v.min():8.1f}  p5 {np.percentile(v, 5):8.1f}  p50 {np.percentile(v, 50):8.1f}  p95 {np.percentile(v, 95):8.1f}  max {v.max():8.1f}")
        else:
            print(f"  {name:26s} (값 없음: {set(col(name)[:3])})")
    except IndexError:
        print(f"  {name:26s} (필드 없음)")
for h in hdr:
    if h.startswith("clocks_event_reasons") or h.startswith("clocks_throttle"):
        vals = [r[hdr.index(h)].strip() for r, l in zip(data, load) if l]
        cnt = {}
        for v in vals:
            cnt[v] = cnt.get(v, 0) + 1
        first, last = data[0][hdr.index(h)].strip(), data[-1][hdr.index(h)].strip()
        print(f"  {h:60s} under load: {dict(sorted(cnt.items(), key=lambda x: -x[1])[:4])}" + (f"   first {first} -> last {last}" if "counters" in h else ""))
