"""추측 모델 행렬곱을 우리 커널 (solo3090/dmm.py) 로 바꿨을 때 추측 토큰이 cuBLAS 와 얼마나 같은가 — 실제 hidden 으로.

엔진을 SOLO_DMM=ours 로 띄워 오프라인 작업 (소설 프롬프트) 을 돌리면서, 몇 단계마다 멈추고 그 단계의 추측 모델 입력
(본 모델 hidden·다음 토큰·위치·KV) 그대로 추측 3 단계를 두 번 다시 계산: 행렬곱을 cuBLAS 로 / 우리 커널로.
추측 토큰 (요청 × 3 단계) 이 같은 비율을 단계별로 찍음. (엔진 상태는 건드리지 않게 추측 토큰 상태를 되돌려 놓음)
실행: tools/gpu.sh python tests/test_dmm_engine.py [--steps 500] [--every 8]
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
os.environ["SOLO_DMM"] = "ours"
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=500)
ap.add_argument("--every", type=int, default=8)
a = ap.parse_args()

from solo3090 import dmm  # noqa: E402
from solo3090 import runner as RN  # noqa: E402
from solo3090.config import EOS, MAX_MODEL_LEN  # noqa: E402
from solo3090.engine import build  # noqa: E402
from solo3090.scheduler import EngineLoop, Request  # noqa: E402

sched, runner = build()
assert runner.stepk is not None and RN._DRAFT0_LAST, "기본 설정 (SOLO_STEP=fused, SOLO_DRAFT0=last) 에서만"
mods = list(runner.draft.g.mods.values())
assert all(hasattr(m, "_d_mm") for m in mods)
reqs = torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))
for i, r in enumerate(reqs):
    sched.add_request(Request(i, r["prompt_ids"], r["max_tokens"], EOS, MAX_MODEL_LEN))
loop = EngineLoop(sched, runner)
cublas_mm = lambda x, wt, out: torch.mm(x, wt, out=out)


def drafts_with(fn, nr, nrd):
    for m in mods:
        m._d_mm = fn
    runner._draft_steps(nrd)
    torch.cuda.synchronize()
    return runner.d_out[:nr].clone()


same = torch.zeros(3, dtype=torch.long)
rows_same = total = samples = 0
with torch.inference_mode():
    for step in range(a.steps):
        if not (sched.has_requests() or loop.batch_queue):
            break
        loop.step()
        if step % a.every or step < 20:
            continue
        torch.cuda.synchronize()                    # 마지막으로 건 단계까지 끝남: d_* 버퍼 = 그 단계의 추측 모델 입력
        nr = int(runner.d_cu[-1])
        if nr == 0:
            continue
        nrd = RN._round_up(RN.DRAFT_REQS, nr)
        keep = runner.drafts.clone()
        d_c = drafts_with(cublas_mm, nr, nrd)
        d_o = drafts_with(dmm.glue_mm, nr, nrd)
        runner.drafts.copy_(keep)
        eq = (d_c == d_o).cpu()
        same += eq.sum(0)
        rows_same += int(eq.all(1).sum())
        total += nr
        samples += 1
print(f"표본 {samples} 단계, 요청 {total} 개: 추측 토큰 일치 — 0단계 {same[0] / total * 100:.2f}%, 1단계 {same[1] / total * 100:.2f}%, "
      f"2단계 {same[2] / total * 100:.2f}%, 세 토큰 모두 {rows_same / total * 100:.2f}%")
sys.stdout.flush()
os._exit(0)
