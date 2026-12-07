"""nsys sqlite (SOLO_NVTX=1, graph 노드 단위) 에서 단계 종류별 커널 시간표.
커널을 띄운 CPU 호출 (graph 재생이면 그 호출) 시각이 든 NVTX 단계에 배정. 사용: python tools/step_kernels.py a.sqlite [mode=full]"""
import bisect
import sqlite3
import sys
from collections import defaultdict

GROUPS = [("w4a8", "matmul W4A8"), ("Marlin", "matmul Marlin"), ("attn_d", "attention (ours)"), ("_attn_packed", "attention (Triton)"),
          ("lmhead", "lm_head (ours)"), ("_i8_logits", "lm_head (Triton)"), ("_per_token_quant", "act int8 quant"),
          ("hadamard", "Hadamard (down_proj in)"), ("_rht_", "RHT (KV rotation)"), ("_reshape_cache_int4", "KV write"),
          ("glue_", "glue (ours)"), ("step_", "step kernels"), ("triton_", "glue (inductor Triton)"), ("gemm", "drafter matmul (cuBLAS)"), ("cutlass", "drafter matmul (cuBLAS)")]


def group(name):
    for key, g in GROUPS:
        if key in name:
            return g
    return "torch small ops"


db = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else "full"
c = sqlite3.connect(db)
steps = c.execute('''select n.start, n.end, coalesce(n.text, s.value) from NVTX_EVENTS n left join StringIds s on s.id = n.textId
                     where coalesce(n.text, s.value) like '% T=%' order by n.start''').fetchall()
starts = [x[0] for x in steps]
rows = c.execute('''select k.start, k.end, s.value, r.start from CUPTI_ACTIVITY_KIND_KERNEL k
    join StringIds s on s.id = k.shortName join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId''').fetchall()
nsteps = sum(1 for s in steps if s[2].startswith(want))
toks = sum(int(s[2].split("T=")[1]) for s in steps if s[2].startswith(want))
agg = defaultdict(lambda: [0, 0])
names = defaultdict(lambda: [0, 0])
span = defaultdict(lambda: [1 << 62, 0])
for ks, ke, name, rs in rows:
    i = bisect.bisect_right(starts, rs) - 1
    if i < 0 or rs > steps[i][1] or not steps[i][2].startswith(want):
        continue
    a = agg[group(name)]
    a[0] += 1
    a[1] += ke - ks
    b = names[name[:44]]
    b[0] += 1
    b[1] += ke - ks
    sp = span[i]
    sp[0] = min(sp[0], ks)
    sp[1] = max(sp[1], ke)
tot = sum(v[1] for v in agg.values())
sp_tot = sum(v[1] - v[0] for v in span.values())
print(f"{db}: mode {want}, steps {nsteps} (tok/step {toks / max(nsteps, 1):.0f}), kernel sum/step {tot / max(nsteps, 1) / 1e6:.2f} ms, GPU span/step {sp_tot / max(len(span), 1) / 1e6:.2f} ms")
for g, (n, t) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"  {g:28s} {t / nsteps / 1e6:7.2f} ms/step  {t / tot * 100:5.1f}%  ({n / nsteps:6.1f} calls/step, {t / n / 1e3:7.1f} us)")
print("  -- top kernels")
for g, (n, t) in sorted(names.items(), key=lambda x: -x[1][1])[:22]:
    print(f"     {g:44s} {t / nsteps / 1e6:6.2f} ms/step  ({n / nsteps:6.1f} x {t / n / 1e3:7.1f} us)")
