"""프리필 어텐션 커널 빌드끼리 출력 비교 (같은 입력): 비트가 같은지, 다르면 얼마나 (정확한 fp64 참조 대비 오차도 같이).

    tools/gpu.sh python tests/cmp_attn_pf.py build/attn_int4.cubin build/attn_pf2.cubin build/attn_pf3.cubin [--n 20]
첫 cubin 이 기준. 모양은 test_attn.py --prefill 과 test_attn_det.py --prefill 의 것 + 엔진 단계 모양.
--n: 같은 입력을 n 번 되풀이해 (eager + CUDA graph 재생) 자기 자신과 비트가 같은지도 확인 (결정성).
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from solo3090 import attn                      # noqa: E402
from test_attn import Pool, NQ, exact, rel     # noqa: E402

SPECS = [[(0, 512)], [(0, 37)], [(1536, 512)], [(4000, 300)], [(0, 128)] * 4,
         [(1024, 448)] + [(2000, 4)] * 16, [(512, 256), (3000, 128)] + [(1500, 4)] * 6 + [(700, 1)] * 2,
         [(2048, 64)] * 4 + [(2048, 4)] * 16, [(10, 5), (1000, 7), (0, 33), (900, 130)], [(7000, 100), (20, 9)],
         [(204, 260), (204, 120)] + [(800, 4)] * 13 + [(650, 4)], [(400, 371)] + [(900, 4)] * 15,
         [(512, 239), (176, 273)], [(192, 452)] + [(1000, 4)] * 15, [(0, 1)], [(0, 5)], [(1023, 6), (1024, 31), (1025, 33)],
         [(c, 16) for c in range(0, 512, 16)]]


def use(cubin):
    attn.CUBIN = os.path.join(ROOT, cubin) if not os.path.isabs(cubin) else cubin
    attn._mod, attn._kern = None, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubins", nargs="+")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--kind", default=None)
    a = ap.parse_args()
    gen = torch.Generator().manual_seed(11)
    tot_diff = {c: 0 for c in a.cubins[1:]}
    tot_nondet = {c: 0 for c in a.cubins}
    worst = {c: 0.0 for c in a.cubins}
    for kind in ("sliding", "global"):
        if a.kind and kind != a.kind:
            continue
        for sp in SPECS:
            lens = [c + n for c, n in sp]
            qlens = [n for _, n in sp]
            pool = Pool(kind, lens, gen)
            dev = pool.kc.device
            cu = [0]
            for x in qlens:
                cu.append(cu[-1] + x)
            cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
            sl_t = torch.tensor(lens, dtype=torch.int32, device=dev)
            q = (torch.randn(cu[-1], NQ, pool.hd, generator=gen) * 0.15).to(dev, torch.bfloat16)
            ex = exact(pool, q, cu, lens)
            mq = max(qlens)
            outs = []
            line = f"{kind:7s} {str(sp[:3])[:44]:44s}"
            for cb in a.cubins:
                use(cb)
                for fused, qrot in ((True, False), (False, False), (True, True)):
                    qq = q
                    if qrot:
                        import vllm.v1.attention.ops.int4_per_token_head as int4ops
                        qq = int4ops._rht_fwd(q)
                    o = torch.full_like(q, float("nan"))
                    fn = lambda: attn.attention(qq, pool.kc, pool.vc, o, cu_t, mq, sl_t, pool.window, pool.table,   # noqa: E731
                                                pool.ks, pool.vs, fused=fused, q_rotated=qrot)
                    fn()
                    torch.cuda.synchronize()
                    assert not torch.isnan(o).any(), f"NaN / 안 쓴 출력 ({cb})"
                    ref = o.clone()
                    outs.append(ref)
                    if fused and not qrot:
                        worst[cb] = max(worst[cb], rel(ref, ex)[0])
                    if a.n:
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            fn()
                        for i in range(a.n):
                            o.fill_(float("nan"))
                            g.replay() if i & 1 else fn()
                            torch.cuda.synchronize()
                            tot_nondet[cb] += int(not torch.equal(o, ref))
                        del g
            nm = 3
            for i, cb in enumerate(a.cubins[1:], 1):
                d = sum(int((outs[i * nm + m] != outs[m]).sum()) for m in range(nm))
                mx = max(float((outs[i * nm + m].float() - outs[m].float()).abs().max()) for m in range(nm))
                tot_diff[cb] += d
                line += f"  | {os.path.basename(cb)}: 다른 원소 {d} (최대 차이 {mx:.3g})"
            print(line, flush=True)
            del pool
            torch.cuda.empty_cache()
    print("\n기준:", a.cubins[0])
    for cb in a.cubins:
        print(f"  {cb}: 정확한 참조 대비 최대 상대 오차 {worst[cb]:.3e}" + (f", 기준과 다른 원소 합 {tot_diff[cb]}" if cb in tot_diff else "")
              + (f", 되풀이에서 달라진 횟수 {tot_nondet[cb]}" if a.n else ""))


if __name__ == "__main__":
    main()
