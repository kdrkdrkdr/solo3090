"""행 배분 모의: 기록된 (확신도, 수락 수) 로 "요청 N 개, 행 예산 C" 에서 배분 방식별 단계당 토큰 수.
고정: 요청마다 추측 s 개. 동적: 모든 요청의 추측 후보 (최대 3 개, 앞에서부터) 중 누적 확신도가 높은 순으로 예산만큼.
완벽: 수락될 추측만 고름 (상한). 시간 모형은 실측 근사: 단계 ms = 18 + 0.30·행 + 0.45·요청 + 1.5·추측 단계 수."""
import sys
import numpy as np
import torch

log = torch.load(sys.argv[1] if len(sys.argv) > 1 else "bench/out/conf.pt.conf")
latest, X, K = {}, [], []
for e in log:
    if e[0] == "V":
        _, slots, kind, nspec, acc = e[:5]
        for s, kd, ns, k in zip(slots.tolist(), kind.tolist(), nspec.tolist(), acc.tolist()):
            if kd == 2 and ns == 3 and s in latest:
                X.append(latest[s]); K.append(k)
    else:
        _, slots, conf = e[:3]
        for i, s in enumerate(slots.tolist()):
            if s >= 0:
                latest[s] = conf[i][:, 1].numpy()
X, K = np.stack(X), np.array(K)
cum = np.cumprod(X, 1)                                # 누적 확신도 (추측 j 까지 다 맞을 확률의 추정)
rng = np.random.default_rng(0)
ms = lambda rows, n, s: 18 + 0.30 * rows + 0.45 * n + 1.5 * s


def sim(N, C, mode, s=2, trials=4000):
    tok = rows = 0
    for _ in range(trials):
        idx = rng.integers(0, len(K), N)
        k, c = K[idx], cum[idx]
        if mode == "fixed":
            cut = np.full(N, s)
        elif mode == "oracle":
            order = np.argsort(-(np.arange(3)[None, :] < k[:, None]).astype(float).ravel(), kind="stable")[:C - N]
            cut = np.bincount(order // 3, minlength=N)
            cut = np.minimum(cut, k)
        else:                                         # dynamic: 누적 확신도 큰 순 (누적 곱은 줄어들기만 하므로 앞에서부터 고르게 됨)
            order = np.argsort(-c.ravel(), kind="stable")[:max(C - N, 0)]
            cut = np.bincount(order // 3, minlength=N)
            if mode.startswith("dyn>"):               # 문턱보다 낮은 후보는 예산이 남아도 안 씀
                th = float(mode[4:])
                cut = np.minimum(cut, (c >= th).sum(1))
        tok += (1 + np.minimum(k, cut)).sum()
        rows += N + cut.sum()
    return tok / trials, rows / trials


base = None
print("  N   예산  방식        행    토큰/단계   ms(모형)  tok/s(생성 구간)")
for N, C, mode, s in ((16, 64, "fixed", 3), (16, 48, "fixed", 2), (21, 63, "fixed", 2), (21, 64, "dynamic", 3), (21, 64, "dyn>0.3", 3),
                      (21, 56, "dynamic", 3), (21, 64, "oracle", 3), (24, 64, "dynamic", 3), (24, 64, "dyn>0.3", 3), (24, 72, "fixed", 2),
                      (24, 48, "fixed", 1), (26, 64, "dynamic", 3), (28, 64, "dynamic", 3), (28, 56, "fixed", 1), (32, 64, "fixed", 1), (32, 64, "dynamic", 3)):
    t, r = sim(N, C, mode, s)
    nd = s if mode == "fixed" else 3
    m = ms(r, N, nd)
    print(f" {N:3d}  {C:4d}  {mode:9s} {r:6.1f}  {t:8.2f}   {m:7.1f}   {t / m * 1000:7.0f}")
