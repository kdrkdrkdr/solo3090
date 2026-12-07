"""nsys sqlite (SOLO_NVTX=1, graph 노드 단위; bench/window_profile.sh) 에서 단계 경계를 봄: CPU 가 GPU 보다 앞서 있는지.

1) 단계마다: CPU 가 그 단계를 건 구간 (NVTX 범위), GPU 가 그 단계를 돈 구간, 앞섬 = GPU 시작 - CPU 가 다 건 시각
   (양수 = 다 걸어 둔 뒤에 GPU 가 시작), 앞 단계 GPU 끝 → 이 단계 GPU 시작 사이의 빈 틈, 그 사이 CPU 가 결과를 기다린 시간.
   기록 구간의 첫 단계는 cudaProfilerStart 앞의 synchronize 로 큐가 비워진 상태라 늦게 걸린 것처럼 보임 (측정 때문에 생긴 것).
2) 생성 단계 (full) 의 GPU 시간: graph 노드 / graph 밖 우리 커널 / graph 밖 torch 커널 / 복사 — 호출 수, 실행 시간, 커널 앞 빈 틈.
사용: python tools/step_timeline.py bench/win_k5.sqlite
"""
import bisect
import collections
import sqlite3
import sys

c = sqlite3.connect(sys.argv[1])
S = dict(c.execute("select id, value from StringIds"))
steps = c.execute("""select n.start, n.end, coalesce(n.text, s.value) from NVTX_EVENTS n left join StringIds s on s.id = n.textId
                     where coalesce(n.text, s.value) like '% T=%' order by n.start""").fetchall()
rt = c.execute("select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
rt_by_corr = {r[3]: r for r in rt}
kern = c.execute("""select k.start, k.end, s.value, k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k
                    join StringIds s on s.id = k.shortName""").fetchall()
mem = c.execute("select start, end, bytes, copyKind, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
syn = c.execute("select start, end from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION order by start").fetchall()
gpu = sorted([(k[0], k[1], k[2][:34], k[3]) for k in kern] + [(m[0], m[1], "memcpy", m[4]) for m in mem])
starts = [s[0] for s in steps]
t0 = starts[0]
ms = lambda t: (t - t0) / 1e6
per = collections.defaultdict(list)                      # 단계 → 그 단계의 CPU 호출이 건 GPU 작업 (시간순)
for g in gpu:
    r = rt_by_corr.get(g[3])
    if r is None:
        continue
    # NVTX 범위 3 ms 전까지의 호출 (블록표·배치 배열 H2D) 은 그 단계 것으로
    per[bisect.bisect_right(starts, r[0] + 3_000_000) - 1].append(g + (S[r[2]],))

print("step mode           CPU 건 구간 (ms)        GPU 실행 구간 (ms)       앞섬 ms  경계 틈 µs  결과 대기 ms")
prev_last = None
for i, (s, e, txt) in enumerate(steps):
    items = per[i]
    if not items:
        continue
    f, l = items[0][0], max(x[1] for x in items)
    gap = (f - prev_last) / 1e3 if prev_last else float("nan")
    ps = steps[i - 1][1] if i else s - 1
    wait = sum(y[1] - y[0] for y in syn if ps <= y[0] < s) / 1e6
    print(f"{i:3d} {txt:14s} [{ms(s):8.2f},{ms(e):8.2f}] {ms(e) - ms(s):6.2f}  [{ms(f):8.2f},{ms(l):8.2f}] {ms(l) - ms(f):6.2f}  "
          f"{ms(f) - ms(e):7.2f}  {gap:8.1f}  {wait:7.2f}")
    prev_last = l

want = [i for i, s in enumerate(steps) if s[2].startswith("full") and i >= 2 and per[i]]
agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
span = 0
for si in want:
    items = per[si]
    span += max(x[1] for x in items) - items[0][0]
    ce = items[0][0]
    for g in items:
        api = g[4]
        kind = ("graph 노드" if "Graph" in api else "복사 (H2D·D2H·D2D)" if g[2] == "memcpy"
                else "graph 밖 우리 커널" if api.startswith("cuLaunch") else "graph 밖 torch 커널")
        a = agg[kind]
        a[0] += 1
        a[1] += g[1] - g[0]
        a[2] += max(0, g[0] - ce)
        ce = max(ce, g[1])
n = max(len(want), 1)
busy, gaps = sum(v[1] for v in agg.values()), sum(v[2] for v in agg.values())
print(f"\n생성 단계 {len(want)} 개 (기록 구간 첫 두 단계 제외): GPU 구간 {span / n / 1e6:.2f} ms/단계 = 실행 {busy / n / 1e6:.2f} + 빈 틈 {gaps / n / 1e6:.2f}")
for k, v in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"  {k:22s} {v[0] / n:7.1f} 개/단계  실행 {v[1] / n / 1e6:6.2f} ms  앞 빈 틈 {v[2] / n / 1e6:6.3f} ms ({v[2] / max(v[0], 1) / 1e3:5.1f} µs 씩)")
