"""solo3090/attn.py (CUDA int4 KV 디코드 어텐션) vs borrowed.attention (vLLM Triton) vs 정확한 fp64 참조.

KV 풀은 엔진과 같은 배치 (model._views 와 같은 LBNHC 뷰, page 67,584 B) 에 진짜 쓰기 커널 (borrowed.kv_write) 로 채움.
fp64 참조 = 양자화된 캐시를 그대로 복원 (scale × (u - zp)) 해 q 의 정확한 RHT·softmax·역 RHT 로 계산 → 커널 두 개의 오차를 각각 잼.

    tools/gpu.sh python tests/test_attn.py [--quick]
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solo3090 import attn, borrowed as B          # noqa: E402

P = 67584          # page 바이트 (model._alloc_kv 와 같음)
BS = 16
NQ = 32
LAYER = {"sliding": dict(hd=256, nkv=16, window=(1023, 0)), "global": dict(hd=512, nkv=4, window=(-1, -1))}


def views(pool, base, nb, nkv, content):
    """model.Model._views 와 같은 뷰 (전체, K, V, K scale, V scale)."""
    padded = content // 2
    hs = padded - 4
    kv = torch.as_strided(pool, (nb, nkv, BS, content), (P, content, nkv * content, 1), base)
    st = kv.stride()
    f32 = torch.tensor([], dtype=torch.float32, device=pool.device).set_(pool.untyped_storage())
    kc, vc = kv.transpose(1, 2).split(padded, dim=-1)
    ks = torch.as_strided(f32, (nb, BS, nkv), (st[0] // 4, st[2] // 4, st[1] // 4), (base + hs) // 4)
    vs = torch.as_strided(f32, (nb, BS, nkv), (st[0] // 4, st[2] // 4, st[1] // 4), (base + padded + hs) // 4)
    ks.fill_(1.0)
    vs.fill_(1.0)
    return kc, vc, ks, vs


class Pool:
    """한 층 (base = 층 1 자리) 의 KV 풀. 요청마다 길이만큼 K/V 를 써 둠."""

    def __init__(self, kind, lens, gen, dev="cuda", base_layers=1):
        cfg = LAYER[kind]
        self.hd, self.nkv, self.window = cfg["hd"], cfg["nkv"], cfg["window"]
        content = self.hd + 8
        nblk = [math.ceil(L / BS) for L in lens]
        self.nb = nb = sum(nblk) + 8
        self.max_blocks = max(8192 // BS, max(nblk))
        self.pool = torch.zeros((base_layers + 1) * nb * P, dtype=torch.uint8, device=dev)
        self.kc, self.vc, self.ks, self.vs = views(self.pool, base_layers * nb * P, nb, self.nkv, content)
        perm = torch.randperm(nb, generator=gen).tolist()
        self.table = torch.zeros(len(lens), self.max_blocks, dtype=torch.int32)
        i = 0
        for s, n in enumerate(nblk):
            self.table[s, :n] = torch.tensor(perm[i:i + n], dtype=torch.int32)
            self.table[s, n:] = perm[-1]                # 쓰이지 않는 칸
            i += n
        self.table = self.table.to(dev)
        self.lens = lens
        # 채널별 평균 (k_norm 뒤 값처럼 0 이 아닌 평균) + 잡음
        kmu = torch.randn(self.nkv, self.hd, generator=gen) * 0.5
        for s, L in enumerate(lens):
            for a in range(0, L, 2048):
                e = min(L, a + 2048)
                pos = torch.arange(a, e)
                slots = (self.table[s].cpu()[pos // BS].long() * BS + pos % BS).to(dev)
                k = (torch.randn(e - a, self.nkv, self.hd, generator=gen) + kmu).to(dev, torch.bfloat16)
                v = torch.randn(e - a, self.nkv, self.hd, generator=gen).to(dev, torch.bfloat16)
                B.kv_write(k, v, self.kc, self.vc, slots, self.ks, self.vs)
        torch.cuda.synchronize()

    def dequant(self, s, L):
        """요청 s 의 키 0..L-1: 캐시 그대로 복원한 (L, nkv, hd) K, V (RHT 회전된 값, fp64)."""
        pos = torch.arange(L, device=self.kc.device)
        blk = self.table[s][pos // BS].long()
        off = pos % BS
        out = []
        for cache, sc in ((self.kc, self.ks), (self.vc, self.vs)):
            by = cache[blk, off][..., : self.hd // 2].to(torch.int64)       # (L, nkv, hd/2)
            nib = torch.stack([by & 15, by >> 4], dim=-1).reshape(L, self.nkv, self.hd).double()
            bits = sc[blk, off].contiguous().view(torch.int32)              # (L, nkv)
            zp = (bits & 15).double()
            scale = (bits & -16).view(torch.float32).double()
            out.append(scale[..., None] * (nib - zp[..., None]))
        return out


_H = {}


def hadamard(n, dev):
    if n not in _H:
        H = torch.ones(1, 1, dtype=torch.float64)
        while H.shape[0] < n:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        _H[n] = H.to(dev)
    return _H[n]


def exact(pool, q, cu, seq_lens):
    """fp64 참조: q 를 정확히 회전 → 복원 캐시로 softmax → 역회전."""
    hd, nkv = pool.hd, pool.nkv
    qpkv = NQ // nkv
    W = pool.window[0] + 1 if pool.window[0] >= 0 else 0
    H = hadamard(hd, q.device)
    sg = attn.signs(hd, q.device).double()
    out = torch.zeros(q.shape, dtype=torch.float64, device=q.device)
    for s in range(len(seq_lens)):
        a, e = int(cu[s]), int(cu[s + 1])
        if e == a:
            continue
        L = int(seq_lens[s])
        K, V = pool.dequant(s, L)
        qr = (q[a:e].double() * sg) @ H                                   # (n, NQ, hd) 회전
        kr = K.repeat_interleave(qpkv, dim=1)                            # (L, NQ, hd)
        vr = V.repeat_interleave(qpkv, dim=1)
        S = torch.einsum("qhd,khd->hqk", qr, kr) / hd
        qpos = (L - (e - a)) + torch.arange(e - a, device=q.device)
        kpos = torch.arange(L, device=q.device)
        m = kpos[None, :] <= qpos[:, None]
        if W:
            m &= (qpos[:, None] - kpos[None, :]) < W
        S = S.masked_fill(~m[None], float("-inf"))
        Pm = torch.softmax(S, dim=-1)
        o = torch.einsum("hqk,khd->qhd", Pm, vr)
        out[a:e] = (o @ H) * sg / hd
    return out


def rel(a, b):
    d = (a.double() - b.double()).abs()
    return (d.max() / b.double().abs().max()).item(), (d.mean() / b.double().abs().mean()).item()


def run_case(kind, lens, qlen, sigma, gen, fused_modes=(True, False), pad=0, verbose=True, qlens=None):
    pool = Pool(kind, lens, gen)
    dev = pool.kc.device
    n = len(lens)
    qlens = qlens or [min(qlen, L) for L in lens]
    cu = [0]
    for x in qlens:
        cu.append(cu[-1] + x)
    T = cu[-1]
    cu_t = torch.tensor(cu + [T] * pad, dtype=torch.int32, device=dev)              # FULL graph 처럼 빈 요청 (길이 0)
    sl_t = torch.tensor(lens + [0] * pad, dtype=torch.int32, device=dev)
    table = torch.cat([pool.table, torch.zeros(pad, pool.max_blocks, dtype=torch.int32, device=dev)]) if pad else pool.table
    q = (torch.randn(T, NQ, pool.hd, generator=gen) * sigma).to(dev, torch.bfloat16)
    max_q = max(qlens)
    ref = torch.empty_like(q)
    B.attention(q, pool.kc, pool.vc, ref, cu_t, max_q, sl_t, max(lens), pool.window, table, pool.ks, pool.vs)
    ex = exact(pool, q, cu_t.tolist(), sl_t.tolist())
    res = {"triton_vs_exact": rel(ref, ex)}
    for fu in fused_modes:
        o = torch.full_like(q, float("nan"))
        attn.attention(q, pool.kc, pool.vc, o, cu_t, max_q, sl_t, pool.window, table, pool.ks, pool.vs, fused=fu)
        torch.cuda.synchronize()
        assert not torch.isnan(o).any(), "NaN / 안 쓴 출력"
        tag = "fused" if fu else "plain"
        res[f"{tag}_vs_triton"] = rel(o, ref)
        res[f"{tag}_vs_exact"] = rel(o, ex)
        # 결정성: 같은 입력 두 번 → 비트 같음
        o2 = torch.empty_like(q)
        attn.attention(q, pool.kc, pool.vc, o2, cu_t, max_q, sl_t, pool.window, table, pool.ks, pool.vs, fused=fu)
        assert torch.equal(o, o2), "비결정적"
    # q 가 이미 회전된 모드 (glue 커널이 RHT 된 q 를 줄 때): 출력 쪽 역 RHT 만 커널 안에서
    import vllm.v1.attention.ops.int4_per_token_head as int4ops
    qr = int4ops._rht_fwd(q)
    o = torch.full_like(q, float("nan"))
    attn.attention(qr, pool.kc, pool.vc, o, cu_t, max_q, sl_t, pool.window, table, pool.ks, pool.vs, q_rotated=True)
    torch.cuda.synchronize()
    assert not torch.isnan(o).any(), "NaN / 안 쓴 출력 (q_rotated)"
    res["qrot_vs_exact"] = rel(o, ex)
    if verbose:
        short = lens if len(lens) <= 6 else lens[:6] + ["..."]
        print(f"{kind:7s} n={n:2d} q={qlen} sig={sigma:.2f} lens={short}")
        for k, (mx, mn) in res.items():
            print(f"    {k:18s} max {mx:.2e}  mean {mn:.2e}")
    del pool
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--kind", default=None, help="sliding / global 만")
    ap.add_argument("--prefill", action="store_true", help="프리필·섞인 단계 모양 (요청당 쿼리 5..512)")
    a = ap.parse_args()
    gen = torch.Generator().manual_seed(0)
    worst = {}
    cases = []
    for kind in ("sliding", "global"):
        if a.kind and kind != a.kind:
            continue
        cases += [
            (kind, [5], 4, 0.15, 0),
            (kind, [1], 1, 0.15, 0),
            (kind, [3, 4, 17], 4, 0.15, 0),
            (kind, [1030, 1023, 1024, 1025, 2047, 64], 4, 0.15, 2),
            (kind, [8192, 4000, 3000, 7777], 4, 0.15, 0),
            (kind, [int(x) for x in torch.randint(1, 4096, (16,), generator=gen)], 4, 0.15, 0),
            (kind, [int(x) for x in torch.randint(1, 4096, (16,), generator=gen)], 1, 0.15, 0),
            (kind, [int(x) for x in torch.randint(1, 8192, (8,), generator=gen)], 1, 0.15, 0),
            (kind, [2048] * 16, 4, 0.5, 0),            # 뾰족한 softmax
            (kind, [2048] * 4, 4, 0.03, 0),            # 평평한 softmax
            (kind, [700, 5000], 3, 0.15, 1),
            (kind, [300, 900], 2, 0.15, 0),
        ]
    if a.prefill:
        # (문맥, 쿼리) 목록
        specs = [[(0, 512)], [(0, 37)], [(1536, 512)], [(4000, 300)], [(0, 128)] * 4,
                 [(1024, 448)] + [(2000, 4)] * 16, [(512, 256), (3000, 128)] + [(1500, 4)] * 6 + [(700, 1)] * 2,
                 [(2048, 64)] * 4 + [(2048, 4)] * 16, [(10, 5), (1000, 7), (0, 33), (900, 130)], [(7000, 100), (20, 9)]]
        cases = [(kind, sp) for kind in ("sliding", "global") if not a.kind or kind == a.kind for sp in specs]
        if a.quick:
            cases = [c for i, c in enumerate(cases) if i % 3 == 0]
        for kind, sp in cases:
            lens = [cx + ql for cx, ql in sp]
            r = run_case(kind, lens, 0, 0.15, gen, qlens=[ql for _, ql in sp])
            for k, (mx, mn) in r.items():
                w = worst.setdefault(k, [0, 0])
                w[0], w[1] = max(w[0], mx), max(w[1], mn)
        cases = []
    if a.quick:
        cases = [c for i, c in enumerate(cases) if i % 4 == 0]
    for kind, lens, ql, sig, pad in cases:
        r = run_case(kind, lens, ql, sig, gen, pad=pad)
        for k, (mx, mn) in r.items():
            w = worst.setdefault(k, [0, 0])
            w[0], w[1] = max(w[0], mx), max(w[1], mn)
    print("\n최악 (max 상대 / mean 상대):")
    for k, (mx, mn) in worst.items():
        print(f"    {k:18s} {mx:.2e}  {mn:.2e}")


if __name__ == "__main__":
    main()
