"""ncu 명령별 표본 (bench/ncu_attn_pf_src.sh 가 만든 <이름>.sass.txt) 요약.

    python bench/ncu_sass_summary.py <이름>.sass.txt seg            # 장벽 사이 구간별: 표본 비율 (= 워프 시간), 실행 명령 비율, 멈춤 이유
    python bench/ncu_sass_summary.py <이름>.sass.txt top [N]        # 표본이 많은 명령 N 개
    python bench/ncu_sass_summary.py <이름>.sass.txt range A B      # 명령 A..B 를 그대로
"""
import csv, sys, re
fn = sys.argv[1]
rows = list(csv.reader(open(fn, encoding='utf-8', errors='replace')))
hdr = rows[1]
col = {h: i for i, h in enumerate(hdr)}
data = []
for r in rows[2:]:
    if len(r) < len(hdr) - 2 or not r[0].startswith('0x'):
        continue
    src = r[1].strip()
    op = src.split()[0] if not src.startswith('@') else src.split()[1]
    g = lambda k: int(r[col[k]] or 0) if r[col[k]] not in ('-', '') else 0
    d = dict(i=len(data), src=src, op=op.split('.')[0], full=op, samp=g('# Samples'), ex=g('Instructions Executed'))
    for k in hdr:
        if k.startswith('stall_') and 'Not Issued' not in k:
            d[k] = g(k)
    data.append(d)
tot = sum(d['samp'] for d in data); totex = sum(d['ex'] for d in data)
print(f"instructions {len(data)}  samples {tot}  executed {totex}")
stk = [k for k in data[0] if k.startswith('stall_')]
print("stall totals:", {k[6:]: f"{sum(d[k] for d in data)*100/tot:.1f}%" for k in stk if sum(d[k] for d in data)*200 > tot})
mode = sys.argv[2] if len(sys.argv) > 2 else 'seg'
if mode == 'seg':
    # 구간: 장벽 (BAR) 과 큰 표식에서 자름
    cuts = [0]
    for d in data:
        if d['op'] in ('BAR',) or d['full'].startswith('LDGDEPBAR') or d['full'].startswith('DEPBAR'):
            cuts.append(d['i'] + 1)
    cuts.append(len(data))
    cuts = sorted(set(cuts))
    for a, b in zip(cuts, cuts[1:]):
        seg = data[a:b]
        s = sum(d['samp'] for d in seg); e = sum(d['ex'] for d in seg)
        if s * 500 < tot and e * 500 < totex:
            continue
        ops = {}
        for d in seg:
            ops[d['op']] = ops.get(d['op'], 0) + (d['ex'] > 0)
        top = sorted(ops.items(), key=lambda kv: -kv[1])[:7]
        st = {k[6:]: sum(d[k] for d in seg) for k in stk}
        st = sorted(st.items(), key=lambda kv: -kv[1])[:4]
        print(f"[{a:5d},{b:5d}) n={b-a:4d} samp {s*100/tot:5.1f}%  exec {e*100/totex:5.1f}%  cyc/inst {s/max(e,1)*totex/tot:5.2f}x  "
              + ' '.join(f"{k}:{v*100//max(s,1)}%" for k, v in st) + '  | ' + ' '.join(f"{k}{v}" for k, v in top))
elif mode == 'top':
    for d in sorted(data, key=lambda d: -d['samp'])[:int(sys.argv[3]) if len(sys.argv) > 3 else 40]:
        st = sorted(((k[6:], d[k]) for k in stk), key=lambda kv: -kv[1])[:3]
        print(f"{d['i']:5d} {d['samp']*100/tot:5.2f}% ex {d['ex']:8d}  {d['src'][:60]:60s} " + ' '.join(f"{k}:{v}" for k, v in st))
elif mode == 'range':
    a, b = int(sys.argv[3]), int(sys.argv[4])
    for d in data[a:b]:
        st = sorted(((k[6:], d[k]) for k in stk), key=lambda kv: -kv[1])[:2]
        print(f"{d['i']:5d} {d['samp']*100/tot:5.2f}% ex {d['ex']:8d}  {d['src'][:64]:64s} " + ' '.join(f"{k}:{v}" for k, v in st if v))
