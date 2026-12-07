"""vLLM 과 토큰 단위 비교 (오프라인): 같은 요청을 같은 순서로 한 번에 넣고 출력 토큰을 비교.

요청을 전부 미리 넣으면 vLLM 도 우리도 스케줄이 결정적으로 정해진다. 스케줄러·KV 관리자·실행기·연산이 모두 같으면
출력 토큰도 같아야 한다 (현재 소설 177 요청 177/177 동일).

준비: python tools/make_novel_prompts.py           → bench/out/novel_prompts.pt
      python tools/vllm_ref_offline.py [--n N]      → bench/out/vllm_ref_offline.pt (vLLM 기준)
실행: python tests/test_vs_vllm_offline.py [--n N] [--ref ...] [--trace bench/out/solo_trace.pt]
      --trace: 단계별 스케줄·블록 번호·입력·hidden 해시·층별 어텐션 해시 기록 → tests/cmp_traces.py 로 vLLM 기록과 대조
환경 변수: SOLO_NSYS=1 (Nsight 아래), SOLO_PROFILE=시작,끝 (Nsight 기록 구간, 단계 번호)
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", default=os.path.join(ROOT, "bench/out/novel_prompts.pt"))
ap.add_argument("--ref", default=os.path.join(ROOT, "bench/out/vllm_ref_offline.pt"))
ap.add_argument("--n", type=int, default=0, help="앞에서 n 개만 (0 = 전부)")
ap.add_argument("--out", default=os.path.join(ROOT, "bench/out/solo_offline.pt"))
ap.add_argument("--trace", default="")
a = ap.parse_args()

from solo3090.engine import build, patch_ptxas_for_nsys  # noqa: E402
if os.environ.get("SOLO_NSYS"):
    patch_ptxas_for_nsys()
from solo3090.config import EOS, MAX_MODEL_LEN  # noqa: E402
from solo3090.scheduler import EngineLoop, Request  # noqa: E402

reqs = torch.load(a.prompts)
if a.n:
    reqs = reqs[:a.n]
t0 = time.time()
sched, runner = build()
print(f"build {time.time() - t0:.0f}s", flush=True)

done = {}
trace = [] if a.trace else None
loop = EngineLoop(sched, runner, on_finish=lambda r: done.__setitem__(r.request_id, list(r.output_token_ids)),
                  on_tokens=(lambda out, smp: trace.append(("O", {k: list(v) for k, v in smp.items()}))) if a.trace else None)
if a.trace:
    schedule = sched.schedule

    def traced_schedule():
        out = schedule()
        trace.append(("S", [(r, n, len(out.scheduled_spec_decode_tokens.get(r, ()))) for r, n in out.num_scheduled_tokens.items()],
                      sorted(r.request_id for r in sched.running)))
        trace.append(("B", {r: [list(g) for g in sched.kv.get_block_ids(r)] for r in out.num_scheduled_tokens}))
        return out
    sched.schedule = traced_schedule
    runner.trace = trace
    runner.target.trace = trace

for i, r in enumerate(reqs):
    sched.add_request(Request(i, r["prompt_ids"], r["max_tokens"], EOS, MAX_MODEL_LEN))
profile = [int(x) for x in os.environ["SOLO_PROFILE"].split(",")] if os.environ.get("SOLO_PROFILE") else None
t0 = time.time()
steps = 0
with torch.inference_mode():
    while sched.has_requests() or loop.batch_queue:
        loop.step()
        steps += 1
        if profile and steps == profile[0]:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        if profile and steps == profile[1]:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            profile = None
torch.cuda.synchronize()
el = time.time() - t0
if profile:                                         # 끝 단계 전에 끝났으면 여기서 기록 종료
    torch.cuda.cudart().cudaProfilerStop()

outs = [done[i] for i in range(len(reqs))]
ntok = sum(len(x) for x in outs)
st = sched.stats
print(f"requests {len(outs)} output tokens {ntok} in {el:.1f}s = {ntok / el:.1f} tok/s, steps {steps}, "
      f"accept/verify {st['accepted'] / max(1, st['verify_steps']):.3f}, preempted {st['preempted']}, "
      f"prefix-hit {st['prefix_hit_tokens']}, modes {dict(runner.mode_count)}", flush=True)
print(f"vram: reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB (max {torch.cuda.max_memory_reserved() / 2**30:.2f}), "
      f"device free {torch.cuda.mem_get_info()[0] / 2**30:.3f} GiB, kv blocks {runner.m.n_blocks}", flush=True)
torch.save({"outs": outs}, a.out)
if runner.step_times:                               # SOLO_STEPTIME=1: 단계별 GPU 시간 (모드, 토큰 수, ms)
    torch.save([(m, t, e0.elapsed_time(e1)) for m, t, e0, e1 in runner.step_times], a.out + ".steps")
if runner.conf_log:                                 # SOLO_CONFLOG=1: 추측 토큰 확신도 + 검증 결과
    torch.save([tuple(x.cpu() if torch.is_tensor(x) else x for x in e) for e in runner.conf_log], a.out + ".conf")
if a.trace:
    torch.save(trace, a.trace)
if os.path.exists(a.ref):
    ref = torch.load(a.ref)["outs"]
    same = 0
    for i, (x, y) in enumerate(zip(outs, ref)):
        if x == y:
            same += 1
        else:
            j = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
            print(f"  req {i}: differs at token {j} (ours {len(x)} / vllm {len(y)})")
    print(f"IDENTICAL {same}/{len(ref)}", flush=True)
os._exit(0)
