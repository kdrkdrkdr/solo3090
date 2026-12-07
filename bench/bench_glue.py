"""층 하나의 glue (조각 1 = 층 0 뒷부분 + 층 1 앞부분, 그리고 층 1 의 KV 쓰기) 지속 부하 벤치.
  base      지금: vLLM 생성 코드 조각 + borrowed.kv_write
  fused     합친 커널 (solo3090/glue.py) + borrowed.kv_write
  fused_kv  합친 커널, KV 쓰기도 qkv 커널 안에서

실제 가중치 (앞 2 층) 와 실제 hidden (프롬프트 앞 T 토큰을 조각 0 + 어텐션으로 돌린 값) 으로, 모양마다:
  glue    행렬곱을 빼고 작은 커널만 (행렬곱 출력 자리에는 미리 계산해 둔 실제 값) — CUDA graph (조각 REP 번) 반복 재생
  piece   행렬곱 포함 조각 전체 — CUDA graph. 엔진처럼 전력 상한에 붙은 상태에서의 차이
  eager   행렬곱 포함, graph 없이 조각 60 번마다 동기화 (프리필 단계처럼 CPU 호출 비용 포함)
1.5 초 데운 뒤 --sec 초 반복하며 nvidia-smi 로 SM 클럭·전력을 같이 기록.
  kern    합친 커널 하나씩, 그리고 KV 쓰기 (지금의 borrowed.kv_write vs qkv 커널에 합친 것)
    tools/gpu.sh python bench/bench_glue.py [--rows 64,512] [--modes glue,piece,eager,kern] [--sec 3] [--piece 1]
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import borrowed as B, glue as glue_mod, w4a8  # noqa: E402
from solo3090.config import MODEL_DIR  # noqa: E402
from solo3090.forward import TargetForward  # noqa: E402
from solo3090.glue import FusedGlue  # noqa: E402
from solo3090.model import Config, Model  # noqa: E402
from solo3090.vllm_glue import GluePart, rope_caches  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="64,512")
ap.add_argument("--modes", default="glue,piece,eager")
ap.add_argument("--impl", default="base,fused,fused_kv")
ap.add_argument("--sec", type=float, default=3.0)
ap.add_argument("--piece", type=int, default=1)
ap.add_argument("--kern", default=None, help="kern 모드에서 잴 커널 이름 (쉼표, 부분 일치)")
a = ap.parse_args()
dev = "cuda"
REP = 20


class SmallModel(Model):
    def __init__(self, path, L, n_blocks):
        self.cfg = cfg = Config(path)
        cfg.L, cfg.is_global = L, cfg.is_global[:L]
        self.dev = dev
        self._load_weights(path)
        self._alloc_kv(n_blocks, 16)


class SmallForward(TargetForward):
    def __init__(self, model, glue, n_pieces):
        self.m, self.L, self.g = model, model.cfg.L, glue
        self.zero_point = torch.empty(0, dtype=torch.int32, device=dev)
        self.normalizer = torch.tensor(model.cfg.H ** 0.5, dtype=torch.bfloat16, device=dev)
        self.rope = rope_caches(model.cfg, dev)
        self.static = {i: [self._resolve(n) for n in glue.args[i]] for i in range(n_pieces)}
        self.pw, self.trace = {}, None


def smi():
    return subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                            stdout=subprocess.PIPE, text=True)


def smi_end(p):
    p.terminate()
    L = [l.split(",") for l in p.communicate()[0].strip().split("\n")[16:] if l.count(",") == 1]
    return sum(float(x[0]) for x in L) / max(1, len(L)), sum(float(x[1]) for x in L) / max(1, len(L))


def sustained_graph(fn, sec):
    """fn 을 REP 번 녹화한 graph 를 반복 재생. 반환: (호출당 µs, 클럭 MHz, 전력 W)."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(REP):
            fn()
    g.replay()
    torch.cuda.synchronize()
    p = smi()
    t0 = time.time()
    while time.time() - t0 < 1.5:
        g.replay()
        torch.cuda.synchronize()
    n = 0
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    t0 = time.time()
    while time.time() - t0 < sec:
        for _ in range(5):
            g.replay()
        n += 5
        torch.cuda.synchronize()
    e1.record()
    torch.cuda.synchronize()
    clk, pw = smi_end(p)
    del g
    return e0.elapsed_time(e1) * 1000 / (n * REP), clk, pw


def sustained_eager(fn, sec):
    """graph 없이: 조각 60 번 (한 단계 분량) 마다 동기화. 벽시계 시간 기준."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    p = smi()
    t0 = time.time()
    while time.time() - t0 < 1.5:
        for _ in range(60):
            fn()
        torch.cuda.synchronize()
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < sec:
        for _ in range(60):
            fn()
        torch.cuda.synchronize()
        n += 60
    dt = time.perf_counter() - t0
    clk, pw = smi_end(p)
    return dt * 1e6 / n, clk, pw


I = a.piece
m = SmallModel(MODEL_DIR, I + 1, n_blocks=(I + 3) * 40 + 8)
base = GluePart("backbone")
fused = FusedGlue("backbone", base=base)
f_base, f_fused = SmallForward(m, base, I + 1), SmallForward(m, fused, I + 1)
G = m.n_groups
prompt = torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))[0]["prompt_ids"]
mod = base.mods[base.pieces[I]]
print(f"piece {I} ({'g' if m.layers[I - 1]['global'] else 's'}>{'g' if m.layers[I]['global'] else 's'}), "
      f"REP {REP}, 값 = 조각당 µs (SM 클럭 MHz, 전력 W)", flush=True)

with torch.inference_mode():
    for T in [int(x) for x in a.rows.split(",")]:
        ids = torch.tensor(prompt[:T], device=dev)
        pos = torch.arange(T, device=dev)
        nb = (T + 15) // 16
        bt = torch.zeros(G, 1, 512, dtype=torch.int32, device=dev)
        for g in range(G):
            bt[g, 0, :nb] = torch.arange(1 + g * 40, 1 + g * 40 + nb, dtype=torch.int32)
        sl = torch.stack([bt[g, 0, pos // 16].long() * 16 + pos % 16 for g in range(G)])
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        su = torch.tensor([T], dtype=torch.int32, device=dev)
        mod._w4a8_gemm = w4a8.glue_gemm
        out = f_base._run(0, T, ids=ids.to(torch.int32), positions=pos)
        for i in range(I):
            f_base._attention(i, out, sl, cu, T, su, 8192, bt)
            if i + 1 < I:
                out = f_base._run(i + 1, T, positions=pos, attn_out=out[3], residual=out[4])
        ao, res = out[3].clone(), out[4].clone()
        # 기준 경로의 행렬곱 출력 4 개를 받아 둠 (glue 만 잴 때 행렬곱 자리에 돌려줌)
        outs = []

        def rec_gemm(*args):
            outs.append(w4a8.glue_gemm(*args))
            return outs[-1].clone()

        mod._w4a8_gemm = rec_gemm
        f_base._run(I, T, positions=pos, attn_out=ao, residual=res)
        cnt = [0]

        def stub_gemm(*args):
            cnt[0] += 1
            return outs[(cnt[0] - 1) % 4]       # down 출력은 조각이 제자리에서 고쳐 쓰지만 (새 잔차) 크기·연산량은 같음

        _, kc, vc, ks, vs = m.kv[I]
        grp = m.layer_group[I]

        def run_base():
            o = f_base._run(I, T, positions=pos, attn_out=ao, residual=res)
            B.kv_write(o[0], o[1], kc, vc, sl[grp], ks, vs)

        def run_fused():
            fused.slots = None
            o = f_fused._run(I, T, positions=pos, attn_out=ao, residual=res)
            B.kv_write(o[0], o[1], kc, vc, sl[grp], ks, vs)

        def run_fused_kv():
            fused.slots = sl
            f_fused._run(I, T, positions=pos, attn_out=ao, residual=res)

        fused.bind_kv(m)
        fused.gemm = True
        run_fused()                             # 작업 버퍼에 실제 행렬곱 출력을 채워 둠
        torch.cuda.synchronize()
        if "kern" in a.modes.split(","):        # 합친 커널 하나씩 (작업 버퍼에 채워 둔 실제 값으로)
            p, w, kn = fused.plans[I], fused.works[-1], fused.kern
            P = w.p
            each = {
                "quant": lambda: kn["quant"][p.nj].launch(T, 512, 0, ao.data_ptr(), p.o[2], P["xq"], P["asc"]),
                "pre_ff": lambda: kn["pre_ff"].launch(T, 672, 0, P["o_out"], res.data_ptr(), p.w_pa, p.w_pf, p.gu[2],
                                                      P["xq"], P["asc"], P["ss1"]),
                "gelu_had": lambda: kn["gelu_had"].launch(T, 672, 0, P["gu_out"], p.dn[2], P["xq"], P["asc"]),
                "post_ff": lambda: kn["post_ff"].launch(T, 672, 0, P["dn_out"], P["o_out"], res.data_ptr(), P["ss1"], p.w_pff,
                                                        p.w_pa, p.scalar, p.w_in, p.qkv[2], w.p_res[0], P["xq"], P["asc"]),
                "qkv": lambda: kn["qkv"][p.hd].launch(T * p.nb, 256, 0, P["qkv_out"], p.w_q, p.w_k, pos.data_ptr(), p.cs,
                                                      P["q"], P["k"], P["v"], p.nkv, glue_mod.HPB),
            }
            # KV 쓰기: 지금 (borrowed.kv_write = 부호 커널 + hadacore + int4 커널) vs qkv 커널에 합친 것
            kk, vv = w.views(T, p.hd, p.nkv)[:2]
            kcp, st_blk, st_tok, _, sg = fused.kv[I]
            each["kv_write (지금)"] = lambda: B.kv_write(kk, vv, kc, vc, sl[grp], ks, vs)
            each["qkv+kv"] = lambda: kn["qkv_kv"][p.hd].launch(
                T * p.nb, 256, 0, P["qkv_out"], p.w_q, p.w_k, pos.data_ptr(), p.cs, P["q"], 0, 0, p.nkv, glue_mod.HPB,
                sl.data_ptr() + grp * sl.stride(0) * 8, kcp, st_blk, st_tok, sg.data_ptr())
            for name, fn in each.items():
                if a.kern and not any(x in name for x in a.kern.split(",")):
                    continue
                us, clk, pw = sustained_graph(fn, min(a.sec, 1.5))
                print(f"T={T:3d} kern  {name:16s}: {us:7.2f} µs  ({clk:4.0f} MHz, {pw:3.0f} W)", flush=True)
        for mode in a.modes.split(","):
            if mode == "kern":
                continue
            r = {}
            for impl in a.impl.split(","):
                if impl == "base":
                    mod._w4a8_gemm = stub_gemm if mode == "glue" else w4a8.glue_gemm
                    fn = run_base
                else:
                    fused.gemm = mode != "glue"
                    fn = run_fused if impl == "fused" else run_fused_kv
                r[impl] = (sustained_eager if mode == "eager" else sustained_graph)(fn, a.sec)
                print(f"T={T:3d} {mode:5s} {impl:8s}: {r[impl][0]:8.1f} µs  ({r[impl][1]:4.0f} MHz, {r[impl][2]:3.0f} W)", flush=True)
            for impl in r:
                if impl != "base" and "base" in r:
                    d = r["base"][0] - r[impl][0]
                    print(f"T={T:3d} {mode:5s} base - {impl:8s}: {d:7.1f} µs/층 → 60 층 {d * 60 / 1000:6.2f} ms", flush=True)
        mod._w4a8_gemm = w4a8.glue_gemm
        fused.gemm, fused.slots = True, None
sys.stdout.flush()
os._exit(0)
