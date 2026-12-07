"""nsys sqlite 에서 GPU 유휴 분석: 전체 시간·GPU 바쁨·유휴, 그리고 유휴 중 'CPU 호출이 GPU 가 빈 뒤에야 들어온' 몫
(= CPU 가 못 따라감) 을 다음 커널별로. 사용: python tools/idle_report.py a.sqlite [b.sqlite ...]"""
import sqlite3
import sys
from collections import defaultdict


def report(db):
    c = sqlite3.connect(db)
    rows = c.execute('''select k.start, k.end, s.value, r.start from CUPTI_ACTIVITY_KIND_KERNEL k
        join StringIds s on s.id = k.shortName
        left join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId order by k.start''').fetchall()
    t0, t1 = rows[0][0], max(r[1] for r in rows)
    busy = 0
    late = defaultdict(float)
    nlate = 0
    other = 0
    cs, ce = rows[0][0], rows[0][1]
    for ks, ke, name, rs in rows[1:]:
        if ks > ce:
            busy += ce - cs
            gap = ks - ce
            if gap > 2000 and rs is not None and rs > ce:
                late[name[:28]] += gap
                nlate += 1
            elif gap > 2000:
                other += gap
            cs, ce = ks, ke
        else:
            ce = max(ce, ke)
    busy += ce - cs
    print(f"{db}: span {(t1 - t0) / 1e6:.1f} ms, GPU busy {busy / 1e6:.1f}, idle {(t1 - t0 - busy) / 1e6:.1f} "
          f"(CPU late {sum(late.values()) / 1e6:.1f} ms x{nlate}, other gaps {other / 1e6:.1f})")
    for k, v in sorted(late.items(), key=lambda x: -x[1])[:5]:
        print(f"    late launch before {k:28s} {v / 1e6:6.1f} ms")


for db in sys.argv[1:]:
    report(db)
