"""층별 비트 비교: 첫 프리필 조각 (512토큰) 을 TargetForward 로 돌려 60층의 q/k/v/어텐션 출력과 최종 hidden 이
vLLM 서빙 경로 덤프 (tools/dump_vllm_compiled.py → bench/out/vllm_compiled_layers.pt) 와 비트 동일한지.
실행: python tests/cmp_glue_layers.py   (기대: 모든 층 '=' 와 final hidden True)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090.config import MODEL_DIR  # noqa: E402
from solo3090.forward import TargetForward  # noqa: E402
from solo3090.model import Model  # noqa: E402

ref = torch.load(os.path.join(ROOT, "bench/out/vllm_compiled_layers.pt"))
R = lambda kind, i: ref[f"{kind}language_model.model.layers.{i}.self_attn.attn"]
ids = ref["ids"].cuda()
T = ids.shape[0]
m = Model(MODEL_DIR)
f = TargetForward(m)
G = m.n_groups
nb = (T + 15) // 16
bt = torch.zeros(G, 1, 512, dtype=torch.int32, device="cuda")
for g in range(G):
    bt[g, 0, :nb] = torch.arange(1 + g * 40, 1 + g * 40 + nb, dtype=torch.int32)
pos = torch.arange(T, device="cuda")
sl = torch.stack([bt[g, 0, pos // 16].long() * 16 + pos % 16 for g in range(G)])
cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
su = torch.tensor([T], dtype=torch.int32, device="cuda")

first_bad = None
with torch.inference_mode():
    out = f._run(0, T, ids=ids.to(torch.int32), positions=pos)
    for i in range(m.cfg.L):
        f._attention(i, out, sl, cu, T, su, 8192, bt)
        k, v, q, ao, _ = out
        line = []
        for name, t in (("q", q), ("k", k), ("v", v), ("o", ao)):
            a, b = t.reshape(T, -1).cpu(), R(name, i).reshape(T, -1)
            eq = torch.equal(a, b)
            line.append(f"{name}:{'=' if eq else f'{(a != b).any(1).float().mean().item() * 100:.1f}%rows'}")
            if not eq and first_bad is None:
                first_bad = (i, name)
        print(f"layer {i:2d} " + " ".join(line), flush=True)
        if first_bad and i > first_bad[0] + 2:
            break
        out = f._run(i + 1, T, positions=pos, attn_out=ao, residual=out[4])
    if first_bad is None:
        print("final hidden last row == vLLM logits input:", torch.equal(out[0][-1:].cpu(), ref["logits_in"]))
print("FIRST_BAD", first_bad)
os._exit(0)
