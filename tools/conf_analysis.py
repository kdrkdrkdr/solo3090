"""추측 토큰 확신도가 거절을 예측하는가 (SOLO_CONFLOG=1 실행의 기록 → bench/out/conf.pt.conf).
기록: ("V", 슬롯, 종류, 추측 수, 수락 수) = 그 단계의 검증 결과, ("D", 슬롯, 확신도 (요청, 3, 2)) = 그 단계 뒤에 만든 추측 토큰.
슬롯별로 가장 최근 "D" 를 다음 "V" (검증 3 토큰) 와 짝지음.
정책 모의: 추측 j 의 확신도가 문턱보다 낮으면 그 앞까지만 검증 (행 = 1 + 자른 위치, 토큰 = 1 + min(수락 수, 자른 위치)).
시간 모형 (실측에서): 생성 단계 43.5 ms (64 행), 행 하나 줄일 때마다 −c ms (행렬곱 32→64 행 0.24 ms/행, 출력층 포함 0.29)."""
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
                latest[s] = conf[i].numpy()
X, K = np.stack(X), np.array(K)                      # X (n, 3, 2): [logit 차, 1 위 확률]
n = len(K)
print(f"검증 {n} 건, 수락 수 분포: " + " ".join(f"{k}: {np.mean(K == k) * 100:.1f}%" for k in range(4)) + f"  평균 {K.mean():.3f}")
print(f"버려지는 행: 요청당 4 행 중 {(3 - K).mean():.2f} 행 ({(3 - K).mean() / 4 * 100:.0f}%)")

print("\n위치별: 앞이 다 수락된 경우에, 확신도 구간별 수락률 (1 위 확률)")
edges = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
for j in range(3):
    m = K >= j
    p, ok = X[m, j, 1], K[m] > j
    row = []
    for a, b in zip(edges[:-1], edges[1:]):
        mm = (p >= a) & (p < b)
        row.append(f"[{a:.2f},{b:.2f}) {mm.mean() * 100:4.1f}% → {ok[mm].mean() * 100 if mm.any() else float('nan'):5.1f}%")
    print(f"  추측 {j}: 수락률 {ok.mean() * 100:.1f}% | " + " | ".join(row))

BASE_MS, ROWS = 43.5, 64
def rate(rows_per_req, tok_per_req, c):
    return 16 * tok_per_req / (BASE_MS - c * (ROWS - 16 * rows_per_req))
for c in (0.24, 0.29):
    base = rate(4, 1 + K.mean(), c)
    print(f"\n시간 모형 c = {c} ms/행. 지금 (4 행, {1 + K.mean():.3f} 토큰): {base * 1000:.0f} tok/s (생성 구간)")
    print(f"  완벽한 예측 (행 = 1 + 수락 수): 행 {1 + K.mean():.2f} → {rate(1 + K.mean(), 1 + K.mean(), c) / base * 100 - 100:+.1f}%")
    for name, col, ths in (("1 위 확률", 1, (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)), ("logit 차", 0, (0.25, 0.5, 1, 1.5, 2, 3, 4))):
        for chain in (False, True):
            if chain and col != 1:
                continue
            best = None
            for th in ths:
                v = np.cumprod(X[:, :, col], 1) if chain else X[:, :, col]
                low = v < th
                cut = np.where(low.any(1), low.argmax(1), 3)            # 처음으로 문턱 아래인 위치
                rows, tok = 1 + cut, 1 + np.minimum(K, cut)
                g = rate(rows.mean(), tok.mean(), c) / base * 100 - 100
                print(f"  {name}{' (누적 곱)' if chain else ''} < {th:<4}: 행 {rows.mean():.2f} 토큰 {tok.mean():.3f} → {g:+.1f}%")
