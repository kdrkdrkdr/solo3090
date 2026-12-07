"""2 위 후보 (형제 행) 를 검증 후보에 넣으면 단계당 토큰이 늘어나는가 — 기록 (bench/out/conf.pt.conf) 으로 모의.
후보: 사슬 행 j (점수 = 1 위 확률 누적곱), 형제 행 j (추측 j 대신 2 위 토큰을 넣은 행, 점수 = 앞 사슬 누적곱 × 2 위 확률).
형제 행이 맞으면 (사슬이 j 에서 거절되고 정답이 2 위) 토큰 +1. 점수 큰 순으로 행 예산을 채움 (요청마다 확정 행 1 개는 기본)."""
import numpy as np
import torch

log = torch.load("bench/out/conf.pt.conf")
latest, ev = {}, []
for e in log:
    if e[0] == "V":
        _, slots, kind, nspec, acc, order, res = e
        for i in range(len(order)):
            s, k = int(slots[i]), int(acc[i])
            if int(kind[i]) == 2 and int(nspec[i]) == 3 and s in latest:
                conf, tid, tp = latest[s]
                r2 = False
                if k < 3:
                    r2 = int(tid[k, 1]) == int(res[i, k])          # 거절된 자리의 정답이 2 위였나
                ev.append((k, r2, tp[:, 0].numpy().copy(), tp[:, 1].numpy().copy()))
    else:
        _, slots, conf, d_out, tid, tp = e[:6]
        for i, s in enumerate(slots.tolist()):
            if s >= 0:
                latest[s] = (conf[i], tid[i], tp[i])
K = np.array([x[0] for x in ev]); R2 = np.array([x[1] for x in ev])
P1 = np.stack([x[2] for x in ev]); P2 = np.stack([x[3] for x in ev])
print(f"검증 {len(K)} 건. 거절이 있었던 {np.mean(K < 3) * 100:.1f}% 중 정답이 2 위: {R2[K < 3].mean() * 100:.1f}%")
cp = np.cumprod(P1, 1)
prev = np.concatenate([np.ones((len(K), 1)), cp[:, :2]], 1)
chain_s, sib_s = cp, prev * P2                       # (n, 3) 점수
rng = np.random.default_rng(0)


def sim(N, budget, use_sib, trials=3000):
    tok = sib_rows = 0
    for _ in range(trials):
        idx = rng.integers(0, len(K), N)
        sc = np.concatenate([chain_s[idx], sib_s[idx] if use_sib else np.full((N, 3), -1.0)], 1)      # (N, 6)
        order = np.argsort(-sc.ravel(), kind="stable")[:budget - N]
        order = order[sc.ravel()[order] >= 0]
        sel = np.zeros(N * 6, dtype=bool); sel[order] = True
        sel = sel.reshape(N, 6)
        cut = sel[:, :3].sum(1)                                   # 사슬은 점수가 줄기만 하므로 앞에서부터
        k = K[idx]
        t = 1 + np.minimum(k, cut)
        # 형제: 거절 위치 k (< 3) 에서 형제 행이 선택됐고, 사슬이 k 까지 왔고 (cut >= k), 정답이 2 위
        kk = np.minimum(k, 2)
        hit = (k < 3) & sel[np.arange(N), 3 + kk] & (cut >= k) & R2[idx]
        tok += (t + hit).sum()
        sib_rows += sel[:, 3:].sum()
    return tok / trials, sib_rows / trials


for N, B in ((21, 64), (24, 64), (24, 80), (16, 64)):
    a, _ = sim(N, B, False)
    b, sr = sim(N, B, True)
    print(f"요청 {N}, 행 {B}: 사슬만 {a:.2f} 토큰/단계 | 2 위 후보 포함 {b:.2f} ({(b / a - 1) * 100:+.1f}%), 그중 형제 행 {sr:.1f} 개")
