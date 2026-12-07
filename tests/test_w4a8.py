"""우리 W4A8 커널 정확도: 정수 정답 (float64) 대비 오차를 Marlin (vLLM 경로) 과 나란히.
실제 모양 6종 × M (1..300, 128 초과는 128 행씩 나눠 부르는 엔진 경로). 기대: 우리 오차 <= Marlin 오차 (같은 양자화, fp32 누적 단계가 더 적음).
실행: python tests/test_w4a8.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402
from solo3090 import w4a8  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "bench"))
from bench_w4a8 import SHAPES, marlin_fn  # noqa: E402
from vllm.model_executor.layers.quantization.utils.int8_utils import per_token_quant_int8_gs  # noqa: E402

torch.manual_seed(0)
worst = 0.0
with torch.inference_mode():
    for name, (N, K, _) in SHAPES.items():
        packed = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
        scale = (torch.rand(N, K // 32, device="cuda") * 0.01 + 0.001).to(torch.bfloat16)
        wq, s_mar, gs_mar, _, _ = B.marlin_prepare(packed, scale)
        w_ours, s_ours, gs = w4a8.repack(packed, scale)
        assert torch.allclose(gs, gs_mar.float().reshape(()))
        # 정수 정답용 가중치 (q = 니블 - 8) 와 정수 스케일
        shifts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)
        q = (((packed.unsqueeze(-1) >> shifts) & 0xF) - 8).reshape(N, K).to(torch.float64)
        # 정수 스케일을 미리 곱한 가중치 (정수 곱의 합이라 float64 에서 정확)
        w_eff = (q.reshape(N, K // 32, 32) * s_ours.t().to(torch.float64).unsqueeze(-1)).reshape(N, K)
        del q
        mfn = marlin_fn((wq, s_mar, gs_mar, N, K))
        for M in (1, 4, 16, 33, 64, 100, 128, 200, 300, 512, 600):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            xq, a_scale = per_token_quant_int8_gs(x, gs_mar)
            # 정답: a_scale · Σ_g s · Σ_k xq·q  (float64)
            ref = a_scale.to(torch.float64).reshape(M, 1) * (xq.to(torch.float64) @ w_eff.t())
            ours = w4a8.glue_gemm(xq, w_ours, None, s_ours, a_scale, None, None, None, 0, M, N, K).double()
            mar = mfn(x).double()
            denom = ref.abs().mean()
            e_ours = ((ours - ref).abs().mean() / denom).item()
            e_mar = ((mar - ref).abs().mean() / denom).item()
            mx_ours = ((ours - ref).abs().max() / ref.abs().max()).item()
            worst = max(worst, e_ours / max(e_mar, 1e-12))
            print(f"{name:12s} M={M:3d}  mean rel err: ours {e_ours:.2e}  marlin {e_mar:.2e}   max rel: ours {mx_ours:.2e}", flush=True)
        del packed, w_eff, wq, w_ours
        torch.cuda.empty_cache()
print(f"worst ours/marlin error ratio: {worst:.2f}  ->", "PASS" if worst <= 1.05 else "CHECK")
