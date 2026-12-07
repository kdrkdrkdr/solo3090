"""행 배분을 CPU 가 정할 수 있는가: CPU 가 아는 것은 '그 요청의 지난 단계들 수락 수' 뿐 (확신도는 GPU 에서 직전에 나옴).
요청 N 개, 행 예산 64 에서 단계당 토큰: 고정 2 개 / 지난 수락 이력 순 (CPU 가능) / 확신도 순 (GPU 필요)."""
import collections
import numpy as np
import torch

log = torch.load("bench/out/conf.pt.conf")
latest, seq = {}, collections.defaultdict(list)       # 요청별 [(수락 수, 누적 확신도 3 개)]
for e in log:
    if e[0] == "V":
        _, slots, kind, nspec, acc, order, res = e
        for i, rid in enumerate(order):
            s = int(slots[i])
            if int(kind[i]) == 2 and int(nspec[i]) == 3 and s in latest:
                seq[rid].append((int(acc[i]), np.cumprod(latest[s])))
    else:
        for i, s in enumerate(e[1].tolist()):
            if s >= 0:
                latest[s] = e[2][i][:, 1].numpy()
items = []                                            # (수락 수, 누적 확신도, 직전 수락 수, 최근 4 단계 평균 수락 수)
for rid, sq in seq.items():
    for t in range(4, len(sq)):
        items.append((sq[t][0], sq[t][1], sq[t - 1][0], np.mean([x[0] for x in sq[t - 4:t]])))
K = np.array([x[0] for x in items]); C = np.stack([x[1] for x in items])
P1 = np.array([x[2] for x in items], dtype=float); P4 = np.array([x[3] for x in items])
print(f"검증 {len(K)} 건. 수락 수와의 상관: 직전 단계 수락 수 {np.corrcoef(K, P1)[0, 1]:.3f}, 최근 4 단계 평균 {np.corrcoef(K, P4)[0, 1]:.3f}, "
      f"확신도 (첫 추측) {np.corrcoef(K, C[:, 0])[0, 1]:.3f}")
rng = np.random.default_rng(0)


def sim(N, budget, mode, trials=4000):
    tok = 0
    for _ in range(trials):
        idx = rng.integers(0, len(K), N)
        k = K[idx]
        d = budget - N                                # 나눠 줄 추측 행 수
        if mode == "fixed":
            cut = np.full(N, d // N)
        elif mode == "conf":
            order = np.argsort(-C[idx].ravel(), kind="stable")[:d]
            cut = np.bincount(order // 3, minlength=N)
        else:                                         # 이력: 모두 1 개씩 주고, 남는 행을 이력 점수 높은 요청부터 (요청당 최대 3)
            sc = (P1 if mode == "hist1" else P4)[idx] + rng.random(N) * 1e-6
            cut = np.ones(N, dtype=int)
            left = d - N
            for r in range(2):                        # 두 번째 추측, 세 번째 추측 순으로 점수 높은 요청부터
                for i in np.argsort(-sc):
                    if left <= 0:
                        break
                    cut[i] += 1; left -= 1
        tok += (1 + np.minimum(k, cut)).sum()
    return tok / trials


for N in (21, 24):
    f = sim(N, 64 if N == 21 else 72, "fixed")
    print(f"요청 {N}: 고정 {'2 개 (63 행)' if N == 21 else '2 개 (72 행)'} {f:.2f} 토큰 | 64 행 예산: 이력 (직전) {sim(N, 64, 'hist1'):.2f}  이력 (최근 4) {sim(N, 64, 'hist4'):.2f}  확신도 {sim(N, 64, 'conf'):.2f}")
