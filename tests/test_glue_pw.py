"""PIECEWISE graph 재생 == 같은 조각을 패딩 크기로 eager 실행 (hidden 유효 행 + KV 전체) 인가?
섞인 배치 (요청 3개: 생성 4 + 4 + 프리필 조각 75 = 83토큰 → 88 로 패딩). 실행: python tests/test_glue_pw.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090.config import MODEL_DIR  # noqa: E402
from solo3090.forward import TargetForward  # noqa: E402
from solo3090.model import Model  # noqa: E402

m = Model(MODEL_DIR, n_blocks=1000)                    # KV 풀 복사본을 만들 수 있게 작게
f = TargetForward(m)
f.capture_pw([88, 96], torch.cuda.graph_pool_handle())
dev, G = "cuda", m.n_groups
reqs = torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))
ctx_lens, new = [300, 200, 100], [4, 4, 75]
bt = torch.zeros(G, 3, 512, dtype=torch.int32, device=dev)
nxt = 1
for s in range(3):
    nb = (ctx_lens[s] + new[s] + 15) // 16
    for g in range(G):
        bt[g, s, :nb] = torch.arange(nxt + g * 150, nxt + g * 150 + nb, dtype=torch.int32)
    nxt += nb


def batch(starts, counts):
    ids, pos, cu, su = [], [], [0], []
    for s in range(3):
        ids += reqs[s]["prompt_ids"][starts[s]:starts[s] + counts[s]]
        pos += list(range(starts[s], starts[s] + counts[s]))
        cu.append(cu[-1] + counts[s])
        su.append(starts[s] + counts[s])
    ids, pos = torch.tensor(ids, device=dev), torch.tensor(pos, device=dev)
    rows = torch.repeat_interleave(torch.arange(3, device=dev), torch.tensor(counts, device=dev))
    sl = torch.stack([bt[g, rows, pos // 16].long() * 16 + pos % 16 for g in range(G)])
    return ids, pos, sl, torch.tensor(cu, dtype=torch.int32, device=dev), torch.tensor(su, dtype=torch.int32, device=dev)


with torch.inference_mode():
    ids, pos, sl, cu, su = batch([0, 0, 0], ctx_lens)               # 앞 문맥 KV 를 먼저 씀
    f.forward(ids, pos, sl, cu, max(ctx_lens), su, 8192, bt)
    snap = m.kv_pool.clone()
    ids, pos, sl, cu, su = batch(ctx_lens, new)
    T, Tp = ids.shape[0], 88
    pad = Tp - T
    idsp = torch.cat([ids, torch.zeros(pad, dtype=ids.dtype, device=dev)])
    posp = torch.cat([pos, torch.zeros(pad, dtype=pos.dtype, device=dev)])
    slp = torch.cat([sl, torch.full((G, pad), -1, dtype=sl.dtype, device=dev)], 1)
    h_eager = f.forward(idsp, posp, slp, cu, max(new), su, 8192, bt).clone()
    kv_eager = m.kv_pool.clone()
    results = []
    for _ in range(3):
        m.kv_pool.copy_(snap)
        h = f.forward_pw(Tp, idsp, posp, slp, cu, max(new), su, 8192, bt, T).clone()
        results.append((torch.equal(h[:T], h_eager[:T]), torch.equal(m.kv_pool, kv_eager)))
    print("PIECEWISE replays == eager (hidden valid rows, KV):", results)
    print("PASS" if all(a and b for a, b in results) else "FAIL")
os._exit(0)
