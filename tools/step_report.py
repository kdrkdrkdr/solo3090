"""전체 실행 nsys sqlite (SOLO_NVTX=1) 를 단계별로: 커널을 띄운 CPU 호출 시각이 든 NVTX 단계 범위에 배정하고,
모드·토큰 수 구간별로 단계 수 / GPU 커널 합 / 행렬곱 합 / 단계 GPU 구간 (첫 커널 시작 ~ 마지막 커널 끝) 을 집계.
사용: python tools/step_report.py a.sqlite [b.sqlite ...]"""
import bisect
import sqlite3
import sys
from collections import defaultdict


def bucket(mode, T):
    if mode != "eager":
        return mode
    for hi in (256, 384, 512):
        if T <= hi:
            return f"eager<= {hi}"
    return "eager>512"


def report(db):
    c = sqlite3.connect(db)
    steps = c.execute('''select n.start, n.end, s.value from NVTX_EVENTS n join StringIds s on s.id = n.textId
                         where s.value like 'full T=%' or s.value like 'pw T=%' or s.value like 'eager T=%'
                         order by n.start''').fetchall()
    starts = [x[0] for x in steps]
    rows = c.execute('''select k.start, k.end, s.value, r.start from CUPTI_ACTIVITY_KIND_KERNEL k
        join StringIds s on s.id = k.shortName
        join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId''').fetchall()
    tabs = {t for (t,) in c.execute("select name from sqlite_master where type='table'")}
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tabs:          # --cuda-graph-trace=graph: graph 한 번 = 한 덩어리
        rows += c.execute('''select g.start, g.end, 'GRAPH', r.start from CUPTI_ACTIVITY_KIND_GRAPH_TRACE g
            join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = g.correlationId''').fetchall()
    per = defaultdict(lambda: [0, 0, 1 << 62, 0])       # step -> [kernel sum, matmul sum, first start, last end]
    for ks, ke, name, rs in rows:
        i = bisect.bisect_right(starts, rs) - 1
        if i < 0 or rs > steps[i][1]:
            continue
        p = per[i]
        p[0] += ke - ks
        if name.startswith("w4a8") or "Marlin" in name:
            p[1] += ke - ks
        p[2] = min(p[2], ks)
        p[3] = max(p[3], ke)
    agg = defaultdict(lambda: [0, 0, 0, 0, 0])          # bucket -> [steps, tokens, kernel, matmul, gpu span]
    for i, (s0, s1, text) in enumerate(steps):
        mode, T = text.split(" T=")
        a = agg[bucket(mode, int(T))]
        p = per.get(i)
        a[0] += 1
        a[1] += int(T)
        if p:
            a[2] += p[0]
            a[3] += p[1]
            a[4] += p[3] - p[2]
    tot = [sum(v[j] for v in agg.values()) for j in range(5)]
    print(f"{db}: steps {tot[0]}, kernel {tot[2] / 1e9:.2f} s, matmul {tot[3] / 1e9:.2f} s, step GPU span {tot[4] / 1e9:.2f} s")
    print(f"   {'bucket':12s} {'steps':>6s} {'tok/step':>8s} {'kernel s':>9s} {'matmul s':>9s} {'span s':>7s} {'span/step ms':>12s}")
    for k in sorted(agg):
        a = agg[k]
        print(f"   {k:12s} {a[0]:6d} {a[1] / a[0]:8.0f} {a[2] / 1e9:9.2f} {a[3] / 1e9:9.2f} {a[4] / 1e9:7.2f} {a[4] / a[0] / 1e6:12.1f}")


for db in sys.argv[1:]:
    report(db)
