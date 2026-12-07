"""행 배분 점수 비교: 1 위 확률 (softmax, 어휘 전체 exp 필요) vs 1·2 위 logit 차 (값 두 개만 있으면 됨)."""
import numpy as np
import torch

log = torch.load("bench/out/conf.pt.conf")
latest, X, K = {}, [], []
for e in log:
    if e[0] == "V":
        _, slots, kind, nspec, acc = e[:5]
        for s, kd, ns, k in zip(slots.tolist(), kind.tolist(), nspec.tolist(), acc.tolist()):
            if kd == 2 and ns == 3 and s in latest:
                X.append(latest[s]); K.append(k)
    else:
        for i, s in enumerate(e[1].tolist()):
            if s >= 0:
                latest[s] = e[2][i].numpy()
X, K = np.stack(X), np.array(K)                       # X (n, 3, 2) = [logit 차, 1 위 확률]
sig = 1 / (1 + np.exp(-X[:, :, 0]))
scores = {"확률 누적곱": np.cumprod(X[:, :, 1], 1), "sigmoid(차) 누적곱": np.cumprod(sig, 1),
          "차의 누적 최소": np.minimum.accumulate(X[:, :, 0], 1), "무작위": None}
rng = np.random.default_rng(0)
for N in (21, 24):
    line = f"요청 {N}, 64 행: "
    for name, sc in scores.items():
        tok = 0
        for _ in range(4000):
            idx = rng.integers(0, len(K), N)
            if sc is None:
                s_ = rng.random((N, 3)); s_ = -np.sort(-s_, 1)
            else:
                s_ = sc[idx] - np.arange(3)[None, :] * 1e-9      # 같은 값이면 앞 추측 먼저
            order = np.argsort(-s_.ravel(), kind="stable")[:64 - N]
            cut = np.bincount(order // 3, minlength=N)
            # 앞에서부터 고른 것만 유효 (누적 최소·누적곱은 줄기만 하므로 자동으로 앞에서부터)
            tok += (1 + np.minimum(K[idx], cut)).sum()
        line += f"{name} {tok / 4000:.2f}  "
    print(line)
