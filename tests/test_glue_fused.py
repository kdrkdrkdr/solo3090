"""합친 glue 커널 (solo3090/glue.py, csrc/glue.cu) 정확도: 실제 가중치·실제 hidden 으로 지금 조각 (vLLM 생성 코드) 과 비교.

프롬프트 앞 T 토큰을 기준 경로 (생성 코드 조각 + 어텐션) 로 층마다 돌리면서, 조각마다 같은 입력을 합친 커널에도 넣어 본다
(조각 0 = 임베딩 → 층 0 앞부분, 조각 i = 층 i-1 뒷부분 + 층 i 앞부분, 마지막 조각 = 층 L-1 뒷부분 → 최종 norm).

  [커널]  행렬곱 출력을 기준 경로 값으로 덮어써서 (행렬곱 입력 차이가 퍼지지 않게) 커널 하나하나를 비교:
          행렬곱 입력 (o, gate_up, down, qkv) 의 int8 값이 다른 원소 비율 (최대 차이)·a_scale 상대 오차, 출력 (k, v, q, 잔차) 오차
  [dn]    down 입력은 hadacore (bf16 텐서코어, 단계마다 반올림) 대신 fp32 Hadamard 라 int8 값이 다른 원소가 생긴다 →
          float64 로 계산한 정확한 Hadamard 를 양자화한 값과 양쪽을 각각 비교
  [KV]    qkv 커널이 KV 쓰기까지 할 때 (FusedGlue(kv_model=...)): 같은 k, v 로 borrowed.kv_write 가 쓴 레코드와 비교 —
          니블 불일치율, 그리고 float64 로 계산한 정확한 RHT 값 대비 복원 오차 (기준 / 합친 커널)
  [조각]  합친 조각을 그대로 (우리 행렬곱 포함) 돌린 출력 (k, v, q, 잔차) 오차 — 엔진에서 조각 하나를 바꿨을 때의 차이
  [전체]  모든 조각을 합친 커널로 이어 돌렸을 때 층마다 잔차가 기준 경로에서 얼마나 벌어지는지 (--layers 60 이면 최종 argmax 일치율도).
          잣대: 기준 경로의 잔차에서 bf16 끝자리 1 비트를 원소 1% 만 뒤집었을 때 (한 번만 / 층마다) 벌어지는 정도
  [graph] 합친 조각 (KV 쓰기 포함) 을 CUDA graph 로 녹화해 입력을 바꿔 재생한 결과 == eager (비트 동일)

오차: max = max|a-b| / max|b|, mean = mean|a-b| / mean|b|, same = 비트가 같은 원소 비율.
실행: tools/gpu.sh python tests/test_glue_fused.py [--layers 8] [--tokens 512] [--prompt 0] [--chain-only]
      (--layers 60 = 본 모델 전체 16 GB. 기본은 앞 8 층만 올림: 조각 0..7 = 임베딩, sliding→sliding, sliding→full, full→sliding 모두 포함)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import attn as A  # noqa: E402
from solo3090 import borrowed as B  # noqa: E402
from solo3090 import w4a8  # noqa: E402
from solo3090.config import MODEL_DIR  # noqa: E402
from solo3090.forward import TargetForward, _attend  # noqa: E402
from solo3090.glue import FusedGlue  # noqa: E402
from solo3090.model import Config, Model  # noqa: E402
from solo3090.vllm_glue import GluePart, rope_caches  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--tokens", type=int, default=512)
ap.add_argument("--prompt", type=int, default=0)
ap.add_argument("--chain-only", action="store_true", help="조각별 비교를 건너뛰고 [전체]·[graph] 만")
a = ap.parse_args()
dev = "cuda"


class SmallModel(Model):
    """앞 L 층만 올린 본 모델 (가중치·KV 풀 모양은 Model 과 같음)."""

    def __init__(self, path, L, n_blocks):
        self.cfg = cfg = Config(path)
        self.full_L = cfg.L
        cfg.L, cfg.is_global = L, cfg.is_global[:L]
        self.dev = dev
        self._load_weights(path)
        self._alloc_kv(n_blocks, 16)


class SmallForward(TargetForward):
    """TargetForward 와 같되 조각 묶음을 밖에서 받고, 올린 층으로 돌릴 수 있는 조각만 준비."""

    def __init__(self, model, glue, n_pieces):
        self.m, self.L, self.g = model, model.cfg.L, glue
        self.zero_point = torch.empty(0, dtype=torch.int32, device=dev)
        self.normalizer = torch.tensor(model.cfg.H ** 0.5, dtype=torch.bfloat16, device=dev)
        self.rope = rope_caches(model.cfg, dev)
        self.static = {i: [self._resolve(n) for n in glue.args[i]] for i in range(n_pieces)}
        self.pw, self.trace = {}, None
        self.kv_in_glue = False                 # True: KV 쓰기는 조각 (qkv 커널) 이 이미 했음

    def _attention(self, i, out, slots, cu, max_q, seq_lens, max_k, block_table, ntok=None):
        k, v, q, ao, _ = out
        m = self.m
        _, kc, vc, ks, vs = m.kv[i]
        grp = m.layer_group[i]
        window = (-1, -1) if m.layers[i]["global"] else (m.cfg.window - 1, 0)
        if not self.kv_in_glue:
            B.kv_write(k, v, kc, vc, slots[grp], ks, vs)
        _attend(q, kc, vc, ao, cu, max_q, seq_lens, max_k, window, block_table[grp], ks, vs)


def err(x, ref):
    x, ref = x.float(), ref.float()
    d = (x - ref).abs()
    return d.max().item() / ref.abs().max().item(), d.mean().item() / ref.abs().mean().item(), (d == 0).float().mean().item()


def fmt(e):
    return f"{e[0]:.1e}/{e[1]:.1e}/{e[2] * 100:5.1f}%"


def hadamard64(x):
    """마지막 차원 (2 의 거듭제곱) 에 정규화 없는 Hadamard, float64."""
    n, shape = x.shape[-1], x.shape
    h = 1
    while h < n:
        x = x.reshape(*shape[:-1], -1, 2, h)
        x = torch.stack((x[..., 0, :] + x[..., 1, :], x[..., 0, :] - x[..., 1, :]), -2)
        h *= 2
    return x.reshape(shape)


def exact_dn_xq(gu_out):
    """gate_up 출력 → down 입력 int8 의 정답: GELU×up (fp32 → bf16) → float64 Hadamard(1024) ÷ 32 → bf16 → 양자화."""
    n = gu_out.shape[0]
    g, u = gu_out[:, :21504].float(), gu_out[:, 21504:].float()
    y = ((g * 0.5) * (torch.tanh((g + g * g * g * 0.044715) * 0.7978845608028654) + 1.0) * u).to(torch.bfloat16)
    x = (hadamard64(y.double().view(n, 21, 1024)).reshape(n, 21504) / 32).float().to(torch.bfloat16).float()
    v = x * (127 / x.abs().amax(1, keepdim=True).clamp_min(1e-10))
    return (torch.sign(v) * torch.floor(v.abs() + 0.5)).to(torch.int8)


def kv_records(i, slots):
    """층 i 의 KV 레코드 (T, 헤드, HD+8 바이트) 를 읽어 (K 니블 값, K scale, K zp, V 니블 값, V scale, V zp) 로."""
    r = m.kv[i][0][slots // 16, :, slots % 16, :].contiguous()      # (T, nkv, HD + 8)
    hh = (r.shape[-1] - 8) // 2
    out = []
    for o in (0, hh + 4):
        nib = r[..., o:o + hh]
        q = torch.stack((nib & 15, nib >> 4), -1).reshape(r.shape[0], r.shape[1], 2 * hh).float()
        bits = r[..., o + hh:o + hh + 4].contiguous().view(torch.int32).squeeze(-1)
        out += [q, (bits & ~15).view(torch.float32), (bits & 15).float()]
    return out


T, L = a.tokens, a.layers
nb = (T + 15) // 16
m = SmallModel(MODEL_DIR, L, n_blocks=(min(L, 7) + 2) * (nb + 8) + 8)
full = L == m.full_L
n_pieces = L + 1 if full else L                 # 조각 L 은 층 L 앞부분 가중치가 필요 (전체를 올렸을 때만 마지막 조각까지)
base = GluePart("backbone")
fused = FusedGlue("backbone", kv_model=m)       # slots 를 넣어 줄 때만 KV 쓰기까지
f_ref, f_new, f_kv = (SmallForward(m, g, n_pieces) for g in (base, fused, fused))
f_kv.kv_in_glue = True
G = m.n_groups
ids = torch.tensor(torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))[a.prompt]["prompt_ids"][:T],
                   device=dev).to(torch.int32)
assert ids.shape[0] == T, "프롬프트가 짧음"
pos = torch.arange(T, device=dev)
bt = torch.zeros(G, 1, 512, dtype=torch.int32, device=dev)
for g in range(G):
    bt[g, 0, :nb] = torch.arange(1 + g * (nb + 8), 1 + g * (nb + 8) + nb, dtype=torch.int32)
sl = torch.stack([bt[g, 0, pos // 16].long() * 16 + pos % 16 for g in range(G)])
cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
su = torch.tensor([T], dtype=torch.int32, device=dev)
ATT = (sl, cu, T, su, 8192, bt)

# 기준 경로의 행렬곱 입출력을 기록 (조각 안 호출 순서 = o, gate_up, down, qkv)
rec = []


def rec_gemm(x, w, bias, s, a_scales, *rest):
    out = w4a8.glue_gemm(x, w, bias, s, a_scales, *rest)
    rec.append((x.clone(), a_scales.reshape(-1).clone(), out.clone()))
    return out


for mod in base.mods.values():
    mod._w4a8_gemm = rec_gemm

BUF = {"o": "o_out", "gu": "gu_out", "dn": "dn_out", "qkv": "qkv_out"}
worst = {"xq": 0.0, "kern": 0.0, "piece": 0.0, "dn_h": 0.0, "dn_f": 0.0, "kv": 0.0}


def check_piece(i, label, ref_out, names, refs, run_fused):
    """ref_out = 기준 조각 출력 (이름 names 순서), refs = 기준 경로 행렬곱 기록, run_fused() = 같은 입력으로 합친 조각 실행."""
    if a.chain_only:
        return
    taps = []

    def tap(name, w, nk, Tn):                   # 행렬곱 입력을 받아 두고, 출력 자리에는 기준 값을
        N, K = nk
        taps.append((name, w.xq[:Tn * K].view(Tn, K).clone(), w.asc[:Tn].clone()))
        getattr(w, BUF[name])[:Tn * N].view(Tn, N).copy_(refs[len(taps) - 1][2])

    pick = lambda o: [o[0]] if len(o) == 1 else [o[0], o[1], o[2], o[4]]
    # [커널]
    fused.gemm, fused.tap = False, tap
    o = pick(run_fused())
    line = [f"piece {i:2d} {label} [커널]"]
    for (name, xq_n, as_n), (xq_r, as_r, _) in zip(taps, refs):
        d = (xq_n.int() - xq_r.int()).abs()
        if name != "dn":
            worst["xq"] = max(worst["xq"], d.max().item())
        line.append(f"{name} {(d != 0).float().mean().item() * 100:6.3f}% ({d.max().item()}) "
                    f"{((as_n - as_r).abs() / as_r).max().item():.0e}")
    line.append("|")
    for name, x, r in zip(names, o, ref_out):
        e = err(x, r)
        worst["kern"] = max(worst["kern"], e[1])
        line.append(f"{name} {fmt(e)}")
    print(" ".join(line), flush=True)
    tn = [t[0] for t in taps]
    if "dn" in tn:                              # [dn] 정확한 Hadamard 대비
        ex = exact_dn_xq(refs[tn.index("gu")][2])
        j = tn.index("dn")
        mh, mf = (refs[j][0] != ex).float().mean().item(), (taps[j][1] != ex).float().mean().item()
        worst["dn_h"], worst["dn_f"] = max(worst["dn_h"], mh), max(worst["dn_f"], mf)
        print(f"          [dn] 정확값 대비 int8 불일치율: hadacore (지금) {mh * 100:.3f}%  합친 커널 {mf * 100:.3f}%", flush=True)
    if "qkv" in tn:                             # [KV] 같은 k, v (행렬곱 출력이 기준 값이라 비트까지 같음) 로 쓴 레코드
        _, kc, vc, ks, vs = m.kv[i]
        grp = m.layer_group[i]
        B.kv_write(ref_out[0], ref_out[1], kc, vc, sl[grp], ks, vs)
        r_ref = kv_records(i, sl[grp])
        m.kv[i][0][sl[grp] // 16, :, sl[grp] % 16, :] = 0
        taps.clear()
        fused.slots = sl
        run_fused()
        fused.slots = None
        r_new = kv_records(i, sl[grp])
        line = ["          [KV]"]
        for nm, x, o_ in (("K", ref_out[0], 0), ("V", ref_out[1], 3)):
            y = hadamard64(x.double() * A.signs(x.shape[-1], x.device).double())
            deq = lambda r: (r[o_].double() - r[o_ + 2].double().unsqueeze(-1)) * r[o_ + 1].double().unsqueeze(-1)
            e_r = ((deq(r_ref) - y).abs().mean() / y.abs().mean()).item()
            e_n = ((deq(r_new) - y).abs().mean() / y.abs().mean()).item()
            worst["kv"] = max(worst["kv"], e_n / e_r)
            line.append(f"{nm}: 니블 불일치 {(r_ref[o_] != r_new[o_]).float().mean().item() * 100:.2f}%, "
                        f"정확한 RHT 대비 복원 오차 기준 {e_r:.4f} / 합친 {e_n:.4f}")
        print(" ".join(line), flush=True)
    # [조각] 그대로
    fused.gemm, fused.tap = True, None
    o = pick(run_fused())
    line = ["          [조각]"]
    for name, x, r in zip(names, o, ref_out):
        e = err(x, r)
        worst["piece"] = max(worst["piece"], e[1])
        line.append(f"{name} {fmt(e)}")
    print(" ".join(line), flush=True)


OUT = ("k", "v", "q", "res")
kind = lambda i: "g" if m.layers[i]["global"] else "s"
res_ref = {}

with torch.inference_mode():
    print(f"layers {L}, tokens {T}  — 오차 표기: max/mean/same,  행렬곱 입력: int8 불일치율 (최대 차이) a_scale 상대 오차")
    rec.clear()
    out = f_ref._run(0, T, ids=ids, positions=pos)
    check_piece(0, f"emb>{kind(0)}", (out[0], out[1], out[2], out[4]), OUT, list(rec),
                lambda: f_new._run(0, T, ids=ids, positions=pos))
    for i in range(1, L):
        f_ref._attention(i - 1, out, *ATT)
        ao, res = out[3].clone(), out[4].clone()
        rec.clear()
        out = f_ref._run(i, T, positions=pos, attn_out=out[3], residual=out[4])
        res_ref[i] = out[4].clone()
        last_in = (i, ao, res)
        check_piece(i, f"{kind(i - 1)}>{kind(i)}  ", (out[0], out[1], out[2], out[4]), OUT, list(rec),
                    lambda: f_new._run(i, T, positions=pos, attn_out=ao, residual=res))
    if full:                                    # 마지막 조각 (층 L-1 뒷부분 → 최종 norm)
        f_ref._attention(L - 1, out, *ATT)
        ao, res = out[3].clone(), out[4].clone()
        rec.clear()
        h_ref = f_ref._run(L, T, positions=pos, attn_out=out[3], residual=out[4])[0].clone()
        check_piece(L, f"{kind(L - 1)}>norm", (h_ref,), ("hidden",), list(rec),
                    lambda: f_new._run(L, T, positions=pos, attn_out=ao, residual=res))

    # [전체] 처음부터 이어서: 합친 커널 / 잣대 (기준 경로 + 잔차 끝자리 뒤집기)
    for mod in base.mods.values():              # 행렬곱 기록은 여기까지 (계속 쌓이면 메모리가 모자람)
        mod._w4a8_gemm = w4a8.glue_gemm
    rec.clear()
    gen = torch.Generator(device=dev).manual_seed(0)

    def flip(res):
        """잔차 (bf16) 원소 1% 의 끝자리 비트를 뒤집음 (제자리)."""
        mask = (torch.rand(res.shape, device=dev, generator=gen) < 0.01).to(torch.int16)
        res.view(torch.int16).bitwise_xor_(mask)

    def chain(f, perturb):
        out = f._run(0, T, ids=ids, positions=pos)
        if perturb:
            flip(out[4])
        errs = {}
        for i in range(1, L):
            f._attention(i - 1, out, *ATT)
            out = f._run(i, T, positions=pos, attn_out=out[3], residual=out[4])
            errs[i] = err(out[4], res_ref[i])
            if perturb == "every":
                flip(out[4])
        h = None
        if full:
            f._attention(L - 1, out, *ATT)
            h = f._run(L, T, positions=pos, attn_out=out[3], residual=out[4])[0].clone()
        return errs, h

    runs = {"합친 커널": chain(f_new, None)}
    fused.slots = sl
    runs["합친 커널 + KV 쓰기"] = chain(f_kv, None)
    fused.slots = None
    runs["잣대: 1% 끝자리 한 번"] = chain(f_ref, "once")
    runs["잣대: 1% 끝자리 층마다"] = chain(f_ref, "every")
    print("[전체] 이어 돌린 잔차의 기준 경로 대비 오차 (mean):  " + " | ".join(runs))
    for i in range(1, L):
        if i <= 8 or i % 6 == 0 or i == L - 1:
            print(f"  piece {i:2d}: " + " | ".join(f"{r[0][i][1]:.2e}" for r in runs.values()), flush=True)
    if full:
        z_ref = m.logits_from_normed(h_ref).float()
        top_r = z_ref.argmax(-1)
        t2 = z_ref.topk(2, -1).values
        for name, (_, h) in runs.items():
            z = m.logits_from_normed(h).float()
            diff = top_r != z.argmax(-1)
            print(f"  {name}: 최종 hidden {fmt(err(h, h_ref))}, argmax 일치 {(~diff).float().mean().item() * 100:.2f}% "
                  f"({int(diff.sum())} / {T} 다름), logit 평균 절대 차이 {(z_ref - z).abs().mean().item():.4f}, "
                  f"다른 자리의 기준 1·2 위 차이 최대 {(t2[:, 0] - t2[:, 1])[diff].max().item() if diff.any() else 0:.3f}")

    # [graph] 녹화·재생 == eager (KV 쓰기 포함, 입력을 바꿔서)
    i, ao, res = last_in
    grp = m.layer_group[i]
    ao2, res2 = ao.roll(7, 0), res.roll(7, 0)           # 다른 입력 (행을 돌림)
    fused.slots = sl
    e1 = [x.clone() for x in f_new._run(i, T, positions=pos, attn_out=ao2, residual=res2)]
    kv1 = m.kv_pool.clone()
    m.kv[i][0][sl[grp] // 16, :, sl[grp] % 16, :] = 0
    a_s, r_s = ao.clone(), res.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        og = f_new._run(i, T, positions=pos, attn_out=a_s, residual=r_s)
    a_s.copy_(ao2)
    r_s.copy_(res2)
    g.replay()
    fused.slots = None
    graph_ok = all(torch.equal(og[j], e1[j]) for j in (2, 4)) and torch.equal(m.kv_pool, kv1)
    print(f"[graph] piece {i}: 녹화·재생 == eager (q, 잔차, KV 풀): {graph_ok}")

print(f"worst: 행렬곱 입력 int8 최대 차이 (down 제외) {worst['xq']:.0f}, [커널] 출력 mean {worst['kern']:.1e}, "
      f"[조각] 출력 mean {worst['piece']:.1e}")
print(f"       down 입력 정확값 대비 불일치율 최대: hadacore {worst['dn_h'] * 100:.3f}%, 합친 커널 {worst['dn_f'] * 100:.3f}%")
print(f"       KV 복원 오차 (합친 / 기준) 최대 비율: {worst['kv']:.3f}")
ok = worst["xq"] <= 1 and worst["kern"] < 1e-5 and worst["dn_f"] <= worst["dn_h"] and worst["kv"] < 1.01 and graph_ok
print("PASS" if ok else "CHECK")
sys.stdout.flush()
os._exit(0)
