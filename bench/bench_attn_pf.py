"""프리필 어텐션 커널 (attn_pf_d256 / attn_pf_d512) 만 따로: 엔진 모양에서의 지속 부하 시간 + 계산량 모형 (하한 비교용).

attn.attention 은 프리필 단계에서 생성용 커널 + 프리필 커널을 둘 다 올리므로, 여기서는 프리필 커널만 직접 올려서 잼.
    tools/gpu.sh python bench/bench_attn_pf.py [--shapes E0,E1] [--only sliding|global] [--sec 2] [--model] [--once N]
    SOLO_ATTN_CUBIN=build/attn_pf2.cubin 로 다른 빌드, SOLO_ATTN_MINP_PF 로 블록당 최소 타일 수.
--model: GPU 없이 계산량 (타일·쌍·mma·바이트) 만 출력.   --once N: 지속 부하 대신 N 번만 호출 (ncu 용).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

# (문맥 = 이미 캐시에 있는 토큰, 새 쿼리 토큰). 엔진 기록 (bench/out/pf_shapes.json) 의 프리필 단계 모양
SHAPES = {
    "E0": [(0, 512)],                                       # 새 프롬프트 첫 조각
    "E1": [(512, 239), (176, 273)],                         # 두 요청
    "E2": [(192, 452)] + [(1000, 4)] * 15,                  # 섞인 단계 (생성 15 개는 프리필 커널이 건너뜀)
    "E3": [(425, 193), (192, 311)] + [(700, 4)] * 2,
    "E4": [(215, 476)] + [(700, 4)] * 9,
    "E5": [(447, 367)] + [(1000, 4)] * 15,
    "E6": [(176, 120), (300, 130), (0, 128), (600, 134)],   # 4 요청
    "C1k": [(1024, 512)],                                   # window 가득 (키 1024)
    # 쌍 경계 비용만 보려는 모양 (--grid 64 와 함께: 블록마다 온전한 쌍 4 개 (sliding) / 2 개 (global), 나뉜 쌍 없음)
    "W16": [(480, 32)] * 16, "W2": [(32, 32)] * 16,         # sliding: 쌍 256 개 × 타일 16 / 2
    "V16": [(504, 8)] * 16, "V2": [(56, 8)] * 16,           # global: 쌍 128 개 × 타일 16 / 2
}
TK = 32


def model(kind, sp, grid, minp, qmin=4):
    """커널과 같은 작업 분배를 흉내: 타일 수, 쌍 수, 블록 수, 나뉜 쌍 수, mma 수, 바이트."""
    hd, nkv, W = (256, 16, 1024) if kind == "sliding" else (512, 4, 0)
    qpkv = 32 // nkv
    R = 16 * (8 // (hd // 128))
    BQ = R // qpkv
    nts, useful, uniq = [], 0, 0
    for ctx0, ql in sp:
        if ql <= qmin:
            continue
        lo_all = max(0, ctx0 - W + 1) if W else 0
        uniq += (ctx0 + ql - lo_all) * nkv * (hd + 8)
        for b in range(0, ql, BQ):
            n = min(BQ, ql - b)
            ctx = ctx0 + b
            klo = max(0, ctx - W + 1) if W else 0
            khi = ctx + n
            nts.append((khi + TK - 1) // TK - klo // TK)
            for i in range(n):
                qa = ctx + i
                useful += (qa + 1 - (max(0, qa - W + 1) if W else 0))
    T = sum(nts) * nkv
    pairs = len(nts) * nkv
    G = max(1, min(grid, max(pairs, T // max(1, minp))))
    # 나뉜 쌍 (조각 버퍼 경유)
    pref, a = [], 0
    for n in nts:
        for h in range(nkv):
            pref.append((a, a + n))
            a += n
    split = 0
    for p0, p1 in pref:
        b0 = ((p0 + 1) * G - 1) // T
        b1 = (p1 * G - 1) // T
        split += b0 != b1
    mma = T * 8 * 64                                   # 타일당 워프 8 × (S 32 + PV 32)
    return dict(hd=hd, nkv=nkv, R=R, BQ=BQ, vreq=len(nts), pairs=pairs, T=T, G=G, split=split, mma=mma, mac=mma * 4096,
                useful_mac=useful * 32 * hd * 4,        # (쿼리, 키) 쌍 × q 헤드 32 × 차원 × (QK 2 번 + PV 2 번)
                kv_uniq=uniq, kv_load=T * TK * (hd + 8), part_bytes=split * 2 * (R * hd + 2 * R) * 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--sec", type=float, default=2.0)
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--once", type=int, default=0)
    ap.add_argument("--grid", type=int, default=0, help="grid 블록 수 덮어쓰기 (0 = attn.py 기본)")
    ap.add_argument("--fused", type=int, default=1)
    ap.add_argument("--cubins", default=None, help="쉼표로 나눈 cubin 여러 개를 한 프로세스에서 차례로 (build/ 아래 이름)")
    a = ap.parse_args()
    names = a.shapes.split(",") if a.shapes else list(SHAPES)
    minp = int(os.environ.get("SOLO_ATTN_MINP_PF", "4"))
    if a.model:
        print(f"{'layer':8s} {'shape':6s} {'vreq':>5s} {'pairs':>6s} {'T':>6s} {'G':>4s} {'split':>6s} {'mma(M)':>7s} "
              f"{'MAC(G)':>7s} {'useful':>7s} {'KV MB':>6s} {'load MB':>8s} {'part MB':>8s}")
        for kind in ("sliding", "global"):
            if a.only and kind != a.only:
                continue
            for name in names:
                m = model(kind, SHAPES[name], a.grid or 82, minp)
                print(f"{kind:8s} {name:6s} {m['vreq']:5d} {m['pairs']:6d} {m['T']:6d} {m['G']:4d} {m['split']:6d} "
                      f"{m['mma'] / 1e6:7.3f} {m['mac'] / 1e9:7.2f} {m['useful_mac'] / 1e9:7.2f} {m['kv_uniq'] / 1e6:6.2f} "
                      f"{m['kv_load'] / 1e6:8.2f} {m['part_bytes'] / 1e6:8.2f}")
        return

    import torch
    from solo3090 import attn
    from test_attn import Pool, NQ
    from bench_attn_sustained import sustained

    for cb in (a.cubins.split(",") if a.cubins else [None]):
        if cb:
            attn.CUBIN = os.path.join(ROOT, "build", cb)
            attn._mod, attn._kern = None, {}
        run(a, names, minp, torch, attn, Pool, NQ, sustained)


def run(a, names, minp, torch, attn, Pool, NQ, sustained):
    gen = torch.Generator().manual_seed(2)
    print(f"cubin {os.path.basename(attn.CUBIN)} minp {minp}")
    print(f"{'layer':8s} {'shape':6s} {'us/call':>9s} {'MHz':>6s} {'W':>5s} {'T':>6s} {'G':>4s} {'us/tile/blk':>11s} {'TOPS':>6s}")
    for kind in ("sliding", "global"):
        if a.only and kind != a.only:
            continue
        for name in names:
            sp = SHAPES[name]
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
            o = torch.empty_like(q)
            hd, nkv = attn.check_layout(pool.kc, pool.vc, pool.ks, pool.vs)
            part, cnt = attn._buffers(dev)
            fn, smem, G, nt, psz, R = attn._kernel(hd, "pf")
            pair = getattr(attn, "_pf_pair", {}).get(hd, 0)
            if pair:                                # 블록 = 쌍 하나 판: attn.py 와 같은 grid
                G = (-(-q.shape[0] // (R // (NQ // nkv))) + len(lens)) * nkv
            if a.grid:
                G = a.grid
            W = pool.window[0] + 1 if pool.window[0] >= 0 else 0
            sg = attn.signs(hd, dev)
            args = (q.data_ptr(), q.stride(0), q.stride(1), o.data_ptr(), o.stride(0), o.stride(1),
                    pool.kc.data_ptr(), pool.kc.stride(0), pool.kc.stride(1), pool.kc.stride(2),
                    pool.table.data_ptr(), pool.table.stride(0), sl_t.data_ptr(), cu_t.data_ptr(),
                    len(lens), nkv, W, 1.0 / hd, sg.data_ptr(), a.fused, part.data_ptr(), cnt.data_ptr())

            def call():
                fn.launch(G, nt, smem, *args, minp, 4)

            m = model(kind, sp, G, minp)
            if a.once:
                for _ in range(a.once):
                    call()
                torch.cuda.synchronize()
                print(f"{kind:8s} {name:6s} once x{a.once}  T {m['T']} G {m['G']} grid {G} smem {smem}", flush=True)
            else:
                us, clk, pw = sustained(call, a.sec)
                print(f"{kind:8s} {name:6s} {us:9.1f} {clk:6.0f} {pw:5.0f} {m['T']:6d} {m['G']:4d} "
                      f"{us * m['G'] / m['T']:11.2f} {m['mac'] / us / 1e6:6.1f}", flush=True)
            del pool
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
