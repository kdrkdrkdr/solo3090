"""W4A8 행렬곱 단독 벤치마크 (2단계 기준선·비교용).

실제 쓰는 모양 (N, K) × 행 수 M 마다 시간 → 달성 대역폭 (가중치 int4 + 그룹 스케일 + 활성값 + 출력) 과 int8 연산량.
기준: vLLM 서빙과 같은 경로 (per_token_quant_int8_gs + marlin_gemm, glue 코드가 부르는 것과 같음).
3090 기준치: 메모리 936 GB/s, int8 텐서코어 284 TOPS (dense, 부스트 1.695 GHz).
실행: python bench/bench_w4a8.py [--ms 4,16,64,512] [--impl marlin]
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402

SHAPES = {                       # 이름: (N, K, 순전파당 개수)
    "qkv_sliding": (16384, 5376, 50),
    "qkv_global": (20480, 5376, 10),
    "o_sliding": (5376, 8192, 50),
    "o_global": (5376, 16384, 10),
    "gate_up": (43008, 5376, 60),
    "down": (5376, 21504, 60),
}
PEAK_BW, PEAK_OPS = 936e9, 284e12


def make_weight(N, K, dev="cuda"):
    """체크포인트 형식 무작위 int4 g32 대칭 가중치 → Marlin 형식."""
    packed = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32, device=dev)
    scale = (torch.rand(N, K // 32, device=dev) * 0.01 + 0.001).to(torch.bfloat16)
    return B.marlin_prepare(packed, scale)


def marlin_fn(w):
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
    from vllm.scalar_type import scalar_types
    wq, s, gs, N, K = w
    return lambda x: apply_gptq_marlin_linear(x, wq, s, None, None, scalar_types.uint4b8, N, K,
                                              input_global_scale=gs, input_dtype=torch.int8)


def ours_fn(packed_scale):
    """우리 커널: 같은 int8 활성값 양자화 (vLLM 커널) + w4a8.matmul."""
    from solo3090 import w4a8
    from vllm.model_executor.layers.quantization.utils.int8_utils import per_token_quant_int8_gs
    packed, scale = packed_scale
    w, s, gs = w4a8.repack(packed, scale)
    N, K = packed.shape[0], packed.shape[1] * 8

    def f(x):
        xq, a_s = per_token_quant_int8_gs(x, gs)
        return w4a8.glue_gemm(xq, w, None, s, a_s, None, None, None, 0, x.shape[0], N, K)
    return f


def bench(fn, x, iters=20, reps=5):
    """호출 iters 번을 CUDA graph 하나로 녹화해 재생 → GPU 시간만 (파이썬에서 하나씩 띄우면 작은 행렬은 CPU 대기가 섞임)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn(x)
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (iters * reps) / 1e3     # 초


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="4,8,16,32,48,64,128,256,384,512")
    ap.add_argument("--impl", default="marlin")
    a = ap.parse_args()
    ms = [int(x) for x in a.ms.split(",")]
    print(f"{'shape':12s} {'M':>4s} {'us':>8s} {'GB/s':>7s} {'%bw':>5s} {'TOPS':>6s} {'%int8':>6s}")
    per_forward = {m: 0.0 for m in ms}
    with torch.inference_mode():
        for name, (N, K, cnt) in SHAPES.items():
            packed = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
            scale = (torch.rand(N, K // 32, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
            w = B.marlin_prepare(packed, scale)
            fn = marlin_fn(w) if a.impl == "marlin" else ours_fn((packed, scale))
            wbytes = N * K // 2 + N * (K // 32) * 2
            for m in ms:
                x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
                t = bench(fn, x)
                byts = wbytes + m * K * 2 + m * N * 2
                ops = 2 * m * N * K
                per_forward[m] += t * cnt
                print(f"{name:12s} {m:4d} {t * 1e6:8.1f} {byts / t / 1e9:7.0f} {byts / t / PEAK_BW * 100:5.0f} "
                      f"{ops / t / 1e12:6.1f} {ops / t / PEAK_OPS * 100:6.1f}")
            del w, packed, scale, fn
            torch.cuda.empty_cache()
    print("\n순전파 하나 (60층) Marlin 합계:")
    W = sum((N * K // 2 + N * (K // 32) * 2) * c for N, K, c in SHAPES.values())
    for m in ms:
        t = per_forward[m]
        print(f"  M={m:4d}: {t * 1e3:7.2f} ms  (가중치만 936 GB/s 로 읽으면 {W / PEAK_BW * 1e3:.1f} ms, "
              f"int8 최대로 계산하면 {2 * m * W / 0.5625 / PEAK_OPS * 1e3:.1f} ms)")


if __name__ == "__main__":
    main()
