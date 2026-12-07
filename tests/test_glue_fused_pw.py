"""합친 glue (solo3090/glue.py) 를 TargetForward 에 끼웠을 때: PIECEWISE graph 재생 == 같은 조각을 패딩 크기로 eager 실행
(hidden 유효 행 + KV 풀 전체, 비트 동일) 인가?  tests/test_glue_pw.py 와 같은 섞인 배치 (생성 4 + 4 + 프리필 조각 75 = 83 → 88 로 패딩).

forward.py 는 고치지 않고 여기서 조각 묶음 (f.g) 만 바꿔 끼운다 — 엔진에 연결할 때 필요한 변경을 그대로 흉내 낸 것:
  fused     f.g = FusedGlue("backbone")                    (KV 쓰기는 지금처럼 borrowed.kv_write)
  fused_kv  f.g = FusedGlue("backbone", kv_model=model)    + f.g.slots 에 슬롯 텐서 + _attention 에서 kv_write 건너뜀
            PIECEWISE: 녹화 때 넣어 둔 고정 슬롯 버퍼 (runner.slots 에 해당) 에 단계마다 슬롯을 복사해 두면 graph 가 읽음
참고로 지금 조각 (GluePart) eager 결과와의 차이 (수치 잡음 수준인지) 도 같이 찍는다.
실행: tools/gpu.sh python tests/test_glue_fused_pw.py     (본 모델 전체를 올림)
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402
from solo3090.config import MODEL_DIR  # noqa: E402
from solo3090.forward import TargetForward, _attend  # noqa: E402
from solo3090.glue import FusedGlue  # noqa: E402
from solo3090.model import Model  # noqa: E402


class Forward(TargetForward):
    """forward.py 에 넣을 변경과 같음: kv_in_glue 이면 KV 쓰기를 건너뜀 (조각의 qkv 커널이 이미 씀)."""
    kv_in_glue = False

    def _attention(self, i, out, slots, cu, max_q, seq_lens, max_k, block_table, ntok=None):
        k, v, q, ao, _ = out
        m = self.m
        _, kc, vc, ks, vs = m.kv[i]
        grp = m.layer_group[i]
        window = (-1, -1) if m.layers[i]["global"] else (m.cfg.window - 1, 0)
        if not self.kv_in_glue:
            B.kv_write(k, v, kc, vc, slots[grp], ks, vs)
        n = ao.shape[0] if ntok is None else ntok
        _attend(q[:n], kc, vc, ao[:n], cu, max_q, seq_lens, max_k, window, block_table[grp], ks, vs)


m = Model(MODEL_DIR, n_blocks=300)                     # KV 풀 복사본을 여러 개 만들 수 있게 작게
dev, G = "cuda", m.n_groups
reqs = torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))
ctx_lens, new = [300, 200, 100], [4, 4, 75]
bt = torch.zeros(G, 3, 512, dtype=torch.int32, device=dev)
nxt = 1
for s in range(3):
    nb = (ctx_lens[s] + new[s] + 15) // 16
    for g in range(G):
        bt[g, s, :nb] = torch.arange(nxt + g * 45, nxt + g * 45 + nb, dtype=torch.int32)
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


def rel(x, ref):
    x, ref = x.float(), ref.float()
    return ((x - ref).abs().mean() / ref.abs().mean()).item()


ok = True
empty = m.kv_pool.clone()
f0 = Forward(m)                                         # 지금 조각 (GluePart). 합친 쪽은 조각 묶음만 바꿔 끼움
out = {}
with torch.inference_mode():
    ctx = batch([0, 0, 0], ctx_lens)
    ids, pos, sl, cu, su = batch(ctx_lens, new)
    T, Tp = ids.shape[0], 88
    pad = Tp - T
    idsp = torch.cat([ids, torch.zeros(pad, dtype=ids.dtype, device=dev)])
    posp = torch.cat([pos, torch.zeros(pad, dtype=pos.dtype, device=dev)])
    slp = torch.cat([sl, torch.full((G, pad), -1, dtype=sl.dtype, device=dev)], 1)
    for mode in ("base", "fused", "fused_kv"):
        f = copy.copy(f0)
        f.pw = {}
        kv = mode == "fused_kv"
        slots_buf = torch.full((G, 128), -1, dtype=torch.long, device=dev)     # 엔진의 runner.slots 에 해당
        if mode != "base":
            f.g = FusedGlue("backbone", kv_model=m if kv else None)
            f.kv_in_glue = kv
            if kv:
                f.g.slots = slots_buf                   # 녹화되는 qkv 커널이 이 버퍼를 읽음 (녹화 중에는 모두 -1)
            f.capture_pw([88, 96], torch.cuda.graph_pool_handle())
        m.kv_pool.copy_(empty)
        if kv:
            f.g.slots = ctx[2]
        f.forward(ctx[0], ctx[1], ctx[2], ctx[3], max(ctx_lens), ctx[4], 8192, bt)   # 앞 문맥 KV (600 토큰, eager)
        snap = m.kv_pool.clone()
        if kv:
            f.g.slots = slp
        h_eager = f.forward(idsp, posp, slp, cu, max(new), su, 8192, bt).clone()
        out[mode] = (h_eager[:T], snap, m.kv_pool.clone())
        if mode == "base":
            continue
        results = []
        for _ in range(3):
            m.kv_pool.copy_(snap)
            if kv:
                slots_buf[:, :Tp].copy_(slp)
                f.g.slots = slots_buf
            h = f.forward_pw(Tp, idsp, posp, slp, cu, max(new), su, 8192, bt, T).clone()
            results.append((torch.equal(h[:T], h_eager[:T]), torch.equal(m.kv_pool, out[mode][2])))
        print(f"{mode:8s}: PIECEWISE replays == eager (hidden valid rows, KV): {results}", flush=True)
        ok = ok and all(x and y for x, y in results)
        hb, sb, kb = out["base"]
        print(f"{mode:8s}: 지금 조각 (base) eager 대비 — hidden 평균 상대 오차 {rel(h_eager[:T], hb):.3f}, "
              f"문맥 KV 바이트 불일치 {(snap != sb).float().mean().item() * 100:.2f}%, "
              f"argmax 일치 {(m.logits_from_normed(h_eager[:T]).argmax(-1) == m.logits_from_normed(hb).argmax(-1)).float().mean().item() * 100:.1f}%",
              flush=True)
        del f
print("PASS" if ok else "FAIL")
sys.stdout.flush()
os._exit(0)
