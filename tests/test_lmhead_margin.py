"""출력층 커널의 1·2 위 logit 차 (margin) 검사: 기준 경로 (B.lm_head_i8 → bf16 logits → topk 2) 와 비교.
임의 가중치 (V 16,384 × K 1,024) + 임의 hidden, 행 수 여러 가지, 제외 토큰 포함. 같은 입력 두 번 → 비트 동일.
실행: tools/gpu.sh python tests/test_lmhead_margin.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402
from solo3090.lmhead import LMHeadArgmax  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
V, K = 16384, 1024
packed = torch.randint(0, 256, (V, K), dtype=torch.uint8, device=dev).view(torch.int32)
scale = (torch.rand(V, 1, device=dev) * 0.002 + 0.0005).to(torch.bfloat16)
sup = torch.tensor([3, 77, 4096, 9999], device=dev)
ok = True
for nd in (3, 2):
    for suppress in (None, sup):
        head = LMHeadArgmax(packed, scale, softcap=0.0, suppress=suppress, nd=nd, margin=True)
        plain = LMHeadArgmax(packed, scale, softcap=0.0, suppress=suppress, nd=nd)
        for M in (1, 5, 16, 21, 24, 64, 70, 130):
            h = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            if M >= 5:
                h[2] = h[2] * 0                                   # 모든 logit 0 → 차 0
            lg = B.lm_head_i8(h, packed, scale).float()
            if suppress is not None:
                lg.index_fill_(1, suppress, -float("inf"))
            top = lg.topk(2, -1)
            ref_m, ref_a = top.values[:, 0] - top.values[:, 1], lg.argmax(-1)
            mg = torch.empty(M, dtype=torch.float32, device=dev)
            a = head(h, margin=mg)
            mg2 = torch.empty(M, dtype=torch.float32, device=dev)
            a2 = head(h, margin=mg2)
            a0 = plain(h)
            same_a = bool((a == a0).all()) and bool((a == a2).all())
            det = bool(torch.equal(mg, mg2))
            exact = (mg == ref_m).float().mean().item()
            err = (mg - ref_m).abs().max().item()
            # bf16 logit 한 칸 (값 크기의 2^-8) 이내로 다를 수 있음 (자리수 방식의 반올림 경계)
            ulp = lg.abs().amax().item() * 2 ** -7
            good = same_a and det and err <= ulp and (a == ref_a).float().mean().item() > 0.95
            ok &= good
            print(f"nd {nd} suppress {suppress is not None!s:5} M {M:3d}: argmax same as plain kernel {same_a}, deterministic {det}, "
                  f"margin exact {exact * 100:5.1f}%  max |diff| {err:.4f} (limit {ulp:.4f})  argmax vs reference {(a == ref_a).float().mean().item() * 100:5.1f}%  {'ok' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
