"""추측 모델용 bf16 행렬곱 (solo3090/dmm.py, csrc/dmm.cu) 정확도: 추측 모델의 실제 가중치 18 개 전부, 행 수 1·2·4·8·16.

정답 = float64 로 계산한 x · W^T 를 bf16 으로 반올림한 값. 우리 커널과 cuBLAS (torch.mm) 를 각각 정답과 비교:
  same = bf16 비트가 정답과 같은 원소 비율, max = 최대 오차 / 정답의 rms, mean = 평균 상대 오차 (mean|차이| / mean|정답|).
  (cuBLAS 는 출력 1024 짜리 모양 (o, down, pre_proj) 에서 행이 여러 개면 bf16 끝자리 수준의 오차가 있음: same 약 63%, mean 1.5e-3)
또 같은 입력으로 다시 부르면 비트 동일 (누적 칸·카운터가 0 으로 돌아왔는지), CUDA graph 로 녹화·재생해도 같은지.
실행: tools/gpu.sh python tests/test_dmm.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from solo3090 import dmm  # noqa: E402
from solo3090.config import DRAFTER_DIR  # noqa: E402

dev, bf = "cuda", torch.bfloat16


def drafter_weights():
    """추측 순전파 한 번이 쓰는 행렬곱 가중치 18 개 (이름, (N, K) bf16), 순전파 순서."""
    f = safe_open(os.path.join(DRAFTER_DIR, "model.safetensors"), "pt", device=dev)
    g = f.get_tensor
    ws = [("pre_proj", g("pre_projection.weight"))]
    for i in range(4):
        p = f"model.layers.{i}."
        ws += [(f"L{i}.q", g(p + "self_attn.q_proj.weight")), (f"L{i}.o", g(p + "self_attn.o_proj.weight")),
               (f"L{i}.gate_up", torch.cat([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")])),
               (f"L{i}.down", g(p + "mlp.down_proj.weight"))]
    ws.append(("post_proj", g("post_projection.weight")))
    return [(n, w.contiguous()) for n, w in ws]


def stats(y, ref):
    same = (y.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
    d = (y.double() - ref.double()).abs()
    return same, (d.max() / ref.double().pow(2).mean().sqrt()).item(), (d.mean() / ref.double().abs().mean()).item()


if __name__ == "__main__":
    torch.manual_seed(0)
    ok = True
    worst = {"ours": 1.0, "cublas": 1.0}
    with torch.inference_mode():
        for name, W in drafter_weights():
            N, K = W.shape
            line = [f"{name:12s} ({K:5d}→{N:5d})"]
            if not dmm.ok(16, N, K):                            # 묶음 수 > 블록 수 (출력이 넓은 모양) → 엔진에서도 cuBLAS 로 감
                print("  ".join(line) + "  (우리 커널 대상 아님: cuBLAS)", flush=True)
                continue
            Wd = W.double()
            for M in (1, 2, 4, 8, 16):
                x = (torch.randn(M, K, device=dev) * 3).to(bf)
                ref = (x.double() @ Wd.t()).float().to(bf)
                y = dmm.matmul(x, W)
                y2 = dmm.matmul(x, W)                           # 다시 불러도 같아야 (누적 칸이 0 으로 돌아옴)
                yc = torch.mm(x, W.t())
                so, sc = stats(y, ref), stats(yc, ref)
                rep = torch.equal(y, y2)
                ok = ok and rep and so[0] > 0.995 and so[2] < 1e-5
                worst["ours"], worst["cublas"] = min(worst["ours"], so[0]), min(worst["cublas"], sc[0])
                if M in (1, 16):
                    line.append(f"M={M:2d} ours same {so[0] * 100:6.2f}% max {so[1]:.0e} mean {so[2]:.0e} | "
                                f"cuBLAS same {sc[0] * 100:6.2f}% max {sc[1]:.0e} mean {sc[2]:.0e}{'' if rep else '  REPEAT-DIFF'}")
            print("  ".join(line), flush=True)
            del Wd
        # graph 녹화·재생 (입력을 바꿔서) == eager
        name, W = drafter_weights()[2]                          # L0.o (8192 → 1024)
        x = (torch.randn(16, W.shape[1], device=dev) * 3).to(bf)
        xs = torch.zeros_like(x)
        out = torch.empty(16, W.shape[0], dtype=bf, device=dev)
        dmm.matmul(xs, W, out=out)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            dmm.matmul(xs, W, out=out)
        xs.copy_(x)
        g.replay()
        graph_ok = torch.equal(out, dmm.matmul(x, W))
        g.replay()
        graph_ok = graph_ok and torch.equal(out, dmm.matmul(x, W))
        print(f"graph replay == eager: {graph_ok}")
    print(f"정답과 비트가 같은 원소 비율 (최소): ours {worst['ours'] * 100:.2f}%, cuBLAS {worst['cublas'] * 100:.2f}%")
    print("PASS" if ok and graph_ok else "FAIL")
    sys.stdout.flush()
    os._exit(0)
