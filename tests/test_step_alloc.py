"""step_alloc (csrc/step.cu) 검사: 임의 확신도·요청 수·행 예산에서 numpy 기준 구현과 같은 배분인지, 출력 배열이 서로 맞는지.
step_store 의 확신도 계산 (sigmoid 누적곱) 도 torch 와 비교. 실행: tools/gpu.sh python tests/test_step_alloc.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from solo3090 import step  # noqa: E402

k = step.kernels()
dev = "cuda"
rng = np.random.default_rng(0)
R, bad = 32, 0
z = lambda n: torch.zeros(n, dtype=torch.long, device=dev)
for trial in range(400):
    S = int(rng.integers(1, 5))
    nr = int(rng.integers(1, R + 1))
    Q = S + 1
    T = int(min(Q * nr, rng.choice([16, 32, 48, 64, 96])))
    T = max(T, nr)
    Tp = T + int(rng.integers(0, 9))
    slots = rng.permutation(R)[:nr].astype(np.int64)
    conf = rng.random((R, S)).astype(np.float32)
    if trial % 3 == 0:
        conf = np.round(conf * 4) / 4                    # 같은 값이 많이 나오게
    conf = np.minimum.accumulate(conf, 1)                # 누적 확신도는 줄기만 함
    g_slots, g_conf = torch.from_numpy(slots).to(dev), torch.from_numpy(conf).to(dev)
    o = {n: z(Tp) for n in ("is_verify", "row_slot", "row_j", "row_req")}
    o.update({n: z(R + 1) for n in ("cu", "n", "lstart", "n_spec", "kind", "next_tok")})
    for v in o.values():
        v.fill_(-7)
    k["alloc"].launch(1, 256, 0, g_slots.data_ptr(), g_conf.data_ptr(), *[o[n].data_ptr() for n in
                      ("is_verify", "row_slot", "row_j", "row_req", "cu", "n", "lstart", "n_spec", "kind", "next_tok")], Tp, T, nr, S)
    torch.cuda.synchronize()
    # 기준: 후보 (i, j) 를 점수 큰 순 (같으면 번호 순) 으로 T - nr 개
    sc = conf[slots].ravel()
    order = np.lexsort((np.arange(nr * S), -sc))[:T - nr]
    cnt = 1 + np.bincount(order // S, minlength=nr)
    cu = np.concatenate([[0], np.cumsum(cnt)])
    ok = cu[-1] == T
    ok &= np.array_equal(o["cu"][:nr + 1].cpu().numpy(), cu) and np.array_equal(o["n"][:nr].cpu().numpy(), cnt)
    ok &= np.array_equal(o["lstart"][:nr].cpu().numpy(), cu[:-1]) and np.array_equal(o["n_spec"][:nr].cpu().numpy(), cnt - 1)
    ok &= bool((o["kind"][:nr] == 2).all()) and bool((o["next_tok"][:nr] == 0).all())
    rr = np.full(Tp, -1); rj = np.zeros(Tp, dtype=np.int64); rs = np.zeros(Tp, dtype=np.int64)
    for i in range(nr):
        rr[cu[i]:cu[i + 1]] = i; rj[cu[i]:cu[i + 1]] = np.arange(cnt[i]); rs[cu[i]:cu[i + 1]] = slots[i]
    ok &= np.array_equal(o["row_req"].cpu().numpy(), rr) and np.array_equal(o["row_j"].cpu().numpy(), rj)
    ok &= np.array_equal(o["row_slot"].cpu().numpy(), rs) and np.array_equal(o["is_verify"].cpu().numpy(), (rr >= 0).astype(np.int64))
    # 앞에서부터 골랐는지 (요청마다 고른 추측은 0..cnt-2)
    sel = np.zeros(nr * S, dtype=bool); sel[order] = True
    ok &= all(sel.reshape(nr, S)[i, :cnt[i] - 1].all() for i in range(nr))
    bad += not ok
print(f"step_alloc: {400 - bad}/400 trials match the reference")

# step_store 확신도
S, n = 3, 21
d_out = torch.randint(0, 1000, (R, S), device=dev)
d_slots = torch.from_numpy(rng.permutation(R)[:n].astype(np.int64)).to(dev)
d_slots[5] = -1
drafts, conf = z(R * S).view(R, S), torch.full((R, S), -1.0, dtype=torch.float32, device=dev)
margin = (torch.rand(S, R, device=dev) * 12).float()
margin[1, 3] = float("inf"); margin[0, 4] = 0.0
k["store"].launch(1, 256, 0, d_out.data_ptr(), d_slots.data_ptr(), drafts.data_ptr(), margin.data_ptr(), conf.data_ptr(), n, S, R)
torch.cuda.synchronize()
ref = torch.cumprod(torch.sigmoid(margin[:, :n].t()), 1)
m = d_slots[:n] >= 0
err = (conf[d_slots[:n][m]] - ref[m]).abs().max().item()
okd = bool((drafts[d_slots[:n][m]] == d_out[:n][m]).all()) and bool((conf[[int(x) for x in set(range(R)) - set(d_slots[:n][m].tolist())]] == -1).all())
mono = bool((conf[d_slots[:n][m]].diff(dim=1) <= 0).all())
print(f"step_store: drafts ok {okd}, confidence max |diff| vs torch {err:.2e}, non-increasing {mono}")
print("PASS" if bad == 0 and okd and err < 1e-6 and mono else "FAIL")
