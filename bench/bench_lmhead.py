"""출력층 argmax 단독 벤치마크: 우리 커널 (solo3090/lmhead.py) vs 현재 경로 (lm_head_i8 + softcap + argmax).

기본: 짧은 버스트 (bench_w4a8.bench, CUDA graph). GB/s = 가중치 V·K 바이트 / 시간 (3090 최대 936 GB/s).
--sustained SEC: 지속 부하 — 같은 호출 묶음을 graph 로 1.5 초 데운 뒤 SEC 초 반복, nvidia-smi 로 SM 클럭·전력 기록
  (엔진은 전력 상한 ~340 W 에서 돌아 버스트 측정과 다름; 텐서코어 전력은 데이터 값에 따라 달라짐).
--real: 실제 임베딩 + 실제 hidden (tests/golden layer59 → 최종 norm) — 전력이 데이터에 따라 달라 지속 부하는 이걸로.
실행: tools/gpu.sh python bench/bench_lmhead.py [--ms 16,32,64] [--nd 3,2] [--real] [--sustained 3] [--drafter]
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

from bench.bench_w4a8 import bench  # noqa: E402
from solo3090 import borrowed as B  # noqa: E402
from solo3090.lmhead import LMHeadArgmax  # noqa: E402

PEAK_BW = 936e9


def sustained(fn, x, sec, target_ms=40.0):
    """graph 하나에 호출 rep 번 (재생 1 번 ≈ target_ms) → 1.5 초 데우기 → sec 초 반복. (us/호출, 평균 MHz, 평균 W)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(x)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    t1 = bench(fn, x, iters=5, reps=2)
    rep = max(1, int(target_ms * 1e-3 / t1))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(rep):
            fn(x)
    g.replay()
    torch.cuda.synchronize()
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    while time.time() - t0 < 1.5:
        g.replay()
        torch.cuda.synchronize()
    n = 0
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    nskip = 0
    e0.record()
    t0 = time.time()
    while time.time() - t0 < sec:
        for _ in range(5):
            g.replay()
        n += 5
        torch.cuda.synchronize()
    e1.record()
    torch.cuda.synchronize()
    p.terminate()
    out = p.communicate()[0].strip().split("\n")
    nskip = 15                                   # 데우기 1.5 초 (100 ms 간격) 버림
    L = [l.split(",") for l in out[nskip:] if l.count(",") == 1]
    us = e0.elapsed_time(e1) * 1000 / (n * rep)
    clk = sum(float(v[0]) for v in L) / max(1, len(L))
    pw = sum(float(v[1]) for v in L) / max(1, len(L))
    del g
    return us, clk, pw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,4,16,32,48,64,128")
    ap.add_argument("--drafter", action="store_true", help="drafter 출력층 모양 (V × 1024, softcap 없음, 무작위 가중치)")
    ap.add_argument("--nd", default="3,2")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--sustained", type=float, default=0.0)
    ap.add_argument("--no-current", action="store_true")
    a = ap.parse_args()
    V = 262144
    K = 1024 if a.drafter else 5376
    cap = 0.0 if a.drafter else 30.0
    H = None
    if a.real and not a.drafter:
        from tests.test_lmhead import load_emb, real_hidden
        packed, scale, norm_w = load_emb()
        H = real_hidden(norm_w)
    else:
        packed = torch.randint(-2**31, 2**31 - 1, (V, K // 4), dtype=torch.int32, device="cuda")
        scale = (torch.rand(V, 1, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
    heads = {nd: LMHeadArgmax(packed, scale, softcap=cap, nd=nd) for nd in map(int, a.nd.split(","))}

    def cur(x):
        z = B.lm_head_i8(x, packed, scale)
        if cap:
            z = torch.tanh(z / cap) * cap
        return z.argmax(-1)

    impls = ([] if a.no_current else [("current", cur)]) + [(f"ours nd{nd}", hd) for nd, hd in heads.items()]
    wbytes = V * K
    print(f"V={V} K={K} 가중치 {wbytes / 1e9:.3f} GB, 최소 {wbytes / PEAK_BW * 1e6:.0f} us (936 GB/s), "
          f"{'실제' if H is not None else '무작위'} 가중치·입력, {'지속 ' + str(a.sustained) + ' 초' if a.sustained else '버스트'}")
    with torch.inference_mode():
        for m in map(int, a.ms.split(",")):
            if H is not None:
                x = H[torch.arange(m, device="cuda") * 7 % H.shape[0]].contiguous()
            else:
                x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
            line = f"M={m:4d}"
            base = None
            for nm, fn in impls:
                if a.sustained:
                    t, clk, pw = sustained(fn, x, a.sustained)
                    t *= 1e-6
                    extra = f" {clk:5.0f} MHz {pw:4.0f} W {pw * t * 1e3:5.2f} mJ"
                else:
                    t = bench(fn, x, iters=a.iters)
                    extra = ""
                base = base or t
                line += f" | {nm}: {t * 1e6:7.1f} us {wbytes / t / 1e9:4.0f} GB/s x{base / t:4.2f}{extra}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
