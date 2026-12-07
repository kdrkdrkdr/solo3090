"""vLLM 과 우리 엔진의 단계별 기록 (스케줄 / 확정 토큰) 을 나란히 비교해 처음 달라지는 곳을 찾음.
실행: python tests/cmp_traces.py bench/out/vllm_trace_24.pt bench/out/solo_trace_24.pt"""
import sys

import torch

A = torch.load(sys.argv[1])
B = torch.load(sys.argv[2])
print("vllm entries", len(A), "ours", len(B))
si = 0
for k, (a, b) in enumerate(zip(A, B)):
    if a[0] != b[0]:
        print(f"entry {k}: kind differs vllm={a[0]} ours={b[0]}")
        break
    if a[0] == "A":
        if a[1:] != b[1:]:
            print(f"entry {k} (step {si}) ATTENTION OUTPUT DIFFERS at layer {a[1]} (rows vllm {a[3]} ours {b[3] if len(b) > 3 else '?'}; ours entry {b[:2]})")
            prevI = next(A[j] for j in range(k - 1, -1, -1) if A[j][0] == "I")
            print("  step inputs:", [(r, len(t), p) for r, t, p in prevI[1]])
            break
        continue
    if a[0] == "B":
        if a[1] != b[1]:
            bad = [r for r in a[1] if a[1][r] != b[1].get(r)]
            print(f"entry {k} (step {si}) BLOCK IDS DIFFER for {bad[:8]}")
            r = bad[0]
            for g in range(6):
                if a[1][r][g] != b[1][r][g]:
                    print(f"  req {r} group {g}: vllm {a[1][r][g][-12:]} (len {len(a[1][r][g])}) ours {b[1][r][g][-12:]} (len {len(b[1][r][g])})")
            break
        continue
    if a[0] == "H":
        if a[1] != b[1]:
            bad = [r for r in a[1] if a[1][r] != b[1].get(r)]
            mode = next((B[j][2] for j in range(k - 1, -1, -1) if B[j][0] == "I" and len(B[j]) > 2), "?")
            print(f"entry {k} (step {si}, our mode {mode}) HIDDEN DIFFERS for {len(bad)}/{len(a[1])} requests: {bad[:10]}")
            prevI = next(A[j] for j in range(k - 1, -1, -1) if A[j][0] == "I")
            print("  step inputs:", [(r, len(t), p) for r, t, p in prevI[1]])
            break
        continue
    if a[0] == "I":
        if a[1] != b[1][:2][1] if False else a[1] != b[1]:
            da = {r: (t, p) for r, t, p in a[1]}; db = {r: (t, p) for r, t, p in b[1]}
            print(f"entry {k} (inputs of step {si}) DIFFER; order vllm {[r for r, _, _ in a[1]]} ours {[r for r, _, _ in b[1]]}")
            for r in da:
                if da[r] != db.get(r):
                    print(f"  req {r}: vllm ids {da[r][0][:8]} pos {da[r][1]} | ours {db.get(r, ((), None))[0][:8]} pos {db.get(r, ((), None))[1]}")
            break
        continue
    if a[0] == "S":
        si += 1
        if a[1] != b[1] or a[2] != b[2]:
            print(f"entry {k} (schedule step {si}) DIFFERS")
            print("  vllm sched:", a[1])
            print("  ours sched:", b[1])
            print("  vllm running:", a[2])
            print("  ours running:", b[2])
            for j in range(max(0, k - 4), k):
                print("  prev", j, A[j][0], str(A[j][1])[:300])
                print("       ", B[j][0], str(B[j][1])[:300])
            break
    else:
        ka = {r: t for r, t in a[1].items() if t}; kb = {r: t for r, t in b[1].items() if t}
        if ka != kb:
            diff = {r: (ka.get(r), kb.get(r)) for r in set(ka) | set(kb) if ka.get(r) != kb.get(r)}
            print(f"entry {k} (after schedule step {si}) TOKENS DIFFER: {len(diff)} requests")
            for r, (x, y) in list(diff.items())[:6]:
                print(f"  req {r}: vllm {x} ours {y}")
            prev_s = next(A[j] for j in range(k - 1, -1, -1) if A[j][0] == "S")
            print("  schedule of that step (vllm):", prev_s[1])
            break
else:
    print("ALL SAME for", min(len(A), len(B)), "entries")
