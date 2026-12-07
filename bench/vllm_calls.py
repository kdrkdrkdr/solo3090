"""기본 설정으로 소설 요청 앞 n 개를 돌리면서 borrowed.py (vLLM 커널) 함수가 몇 번 불리는지 셈 → 0 이어야 함."""
import collections
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402

calls = collections.Counter()
for name in ("attention", "kv_write", "lm_head_i8", "marlin_prepare"):
    f = getattr(B, name)
    setattr(B, name, (lambda f, name: lambda *a, **k: (calls.update([name]), f(*a, **k))[1])(f, name))
from solo3090.config import EOS, MAX_MODEL_LEN  # noqa: E402
from solo3090.engine import build  # noqa: E402
from solo3090.scheduler import EngineLoop, Request  # noqa: E402

sched, runner = build()
reqs = torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))[:int(sys.argv[1]) if len(sys.argv) > 1 else 60]
loop = EngineLoop(sched, runner, on_finish=lambda r: None)
for i, r in enumerate(reqs):
    sched.add_request(Request(i, r["prompt_ids"], r["max_tokens"], EOS, MAX_MODEL_LEN))
with torch.inference_mode():
    while sched.has_requests() or loop.batch_queue:
        loop.step()
print("modes", dict(runner.mode_count), "| borrowed.py calls:", dict(calls) or 0, "| vLLM kernels imported:", bool(B._v))
