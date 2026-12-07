"""vLLM 오프라인 기준 출력: 서빙 설정 (serve31_vllm.sh) 그대로, 요청 전부를 한 번에 넣어 스케줄이 결정적으로 정해지게 함.
우리 엔진 (tests/test_vs_vllm_offline.py) 이 같은 순서로 넣었을 때 토큰이 똑같아야 함.
실행: python tools/vllm_ref_offline.py [--n 40] [--prompts bench/out/novel_prompts.pt]
"""
import argparse
import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
if os.environ.get("SOLO_NSYS"):   # Nsight 아래 ptxas 버전 확인 멈춤 → 고정값
    import triton.knobs as _K
    _o = _K.NvidiaTool.from_path
    _K.NvidiaTool.from_path = staticmethod(
        lambda p: _K.NvidiaTool(p, "12.9") if p and os.path.exists(p) and os.path.basename(p).lower().startswith("ptxas") else _o(p))
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--prompts", default=os.path.join(ROOT, "bench/out/novel_prompts.pt"))
ap.add_argument("--n", type=int, default=0, help="앞에서 n 개만 (0 = 전부)")
ap.add_argument("--out", default=os.path.join(ROOT, "bench/out/vllm_ref_offline.pt"))
ap.add_argument("--trace", default="", help="단계별 스케줄·확정 토큰 기록 파일 (비교용)")
ap.add_argument("--cudagraph", default="", help="예: PIECEWISE (FULL graph 끄고 비교)")
a = ap.parse_args()
TRACE = []
if a.trace:
    from vllm.v1.core.sched import scheduler as _S
    _sch, _upd = _S.Scheduler.schedule, _S.Scheduler.update_from_output

    def _rid(r):
        try:
            return int(str(r).split("-")[0])
        except ValueError:
            return None

    def schedule(self, *x, **k):
        out = _sch(self, *x, **k)
        TRACE.append(("S", [(_rid(r), n, len(out.scheduled_spec_decode_tokens.get(r, ()))) for r, n in out.num_scheduled_tokens.items()],
                      sorted(_rid(r.request_id) for r in self.running)))
        TRACE.append(("B", {_rid(r): [list(g) for g in self.kv_cache_manager.get_block_ids(r)] for r in out.num_scheduled_tokens}))
        return out

    def update_from_output(self, so, mo):
        if mo is not None and mo.sampled_token_ids:
            TRACE.append(("O", {_rid(r): list(mo.sampled_token_ids[i]) for i, r in enumerate(mo.req_ids)
                                if _rid(r) in {_rid(x) for x in so.num_scheduled_tokens}}))
        return _upd(self, so, mo)

    _S.Scheduler.schedule, _S.Scheduler.update_from_output = schedule, update_from_output
    from vllm.v1.worker.gpu import model_runner as _MR
    _prep = _MR.GPUModelRunner.prepare_inputs

    def prepare_inputs(self, *x, **k):
        ib = _prep(self, *x, **k)
        if any(_rid(r) is None for r in ib.req_ids):        # 워밍업 가짜 요청
            return ib
        n = ib.num_tokens
        qs = ib.query_start_loc_np.tolist()
        ids = ib.input_ids[:n].tolist()
        pos = ib.positions[:n].tolist()
        TRACE.append(("I", [(_rid(r), ids[qs[j]:qs[j + 1]], pos[qs[j]]) for j, r in enumerate(ib.req_ids)]))
        return ib
    _MR.GPUModelRunner.prepare_inputs = prepare_inputs
    import hashlib
    _samp = _MR.GPUModelRunner.sample

    def sample(self, hidden_states, input_batch, grammar_output):
        if not any(_rid(r) is None for r in input_batch.req_ids):
            h = hidden_states[input_batch.logits_indices].contiguous().view(torch.int16).cpu()
            cl = input_batch.cu_num_logits_np.tolist()
            TRACE.append(("H", {_rid(r): hashlib.sha1(h[cl[j]:cl[j + 1]].numpy().tobytes()).hexdigest()[:12]
                                for j, r in enumerate(input_batch.req_ids)}))
        return _samp(self, hidden_states, input_batch, grammar_output)
    _MR.GPUModelRunner.sample = sample
    from vllm.v1.attention.backends import triton_attn as _TA
    _afwd = _TA.TritonAttentionImpl.forward

    def afwd(self, layer, query, key, value, kv_cache, md, output, *x, **k):
        r = _afwd(self, layer, query, key, value, kv_cache, md, output, *x, **k)
        name = getattr(layer, "layer_name", "") or ""
        if TRACE and name.startswith("language_model.model.layers.") and not torch.cuda.is_current_stream_capturing():
            n = md.num_actual_tokens
            i = int(name.split("layers.")[1].split(".")[0])
            TRACE.append(("A", i, hashlib.sha1(output[:n].contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:12], n))
        return r
    _TA.TritonAttentionImpl.forward = afwd
if os.environ.get("SOLO_PROFILE"):        # 스케줄 단계 수로 Nsight 기록 구간 지정 (우리 엔진과 같은 단계)
    _p0, _p1 = map(int, os.environ["SOLO_PROFILE"].split(","))
    from vllm.v1.core.sched import scheduler as _S2
    _sch2 = _S2.Scheduler.schedule
    _cnt = [0]

    def _sched_prof(self, *x, **k):
        _cnt[0] += 1
        if _cnt[0] == _p0 + 1:
            torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStart()
        if _cnt[0] == _p1 + 1:
            torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
        return _sch2(self, *x, **k)
    _S2.Scheduler.schedule = _sched_prof
reqs = torch.load(a.prompts)
if a.n:
    reqs = reqs[:a.n]
llm = LLM(model=ROOT + "/models/gemma4-31b-w4a8", dtype="bfloat16", language_model_only=True, attention_backend="TRITON_ATTN",
          max_model_len=8192, max_num_seqs=16, max_num_batched_tokens=512, gpu_memory_utilization=0.945,
          enable_prefix_caching=True, kv_cache_dtype="int4_per_token_head", kv_cache_memory_bytes=3_200_000_000,
          speculative_config={"method": "mtp", "model": ROOT + "/models/gemma4-31b-mtp", "num_speculative_tokens": 3},
          disable_log_stats=False, **({"compilation_config": {"cudagraph_mode": a.cudagraph}} if a.cudagraph else {}))
cfg = llm.llm_engine.vllm_config
print("async_scheduling", cfg.scheduler_config.async_scheduling, "cudagraph", cfg.compilation_config.cudagraph_mode,
      "capture", cfg.compilation_config.cudagraph_capture_sizes, flush=True)
ps = [TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in reqs]
sp = [SamplingParams(temperature=0.0, max_tokens=r["max_tokens"]) for r in reqs]
t0 = time.time()
o = llm.generate(ps, sp, use_tqdm=False)
el = time.time() - t0
outs = [list(x.outputs[0].token_ids) for x in o]
ntok = sum(len(x) for x in outs)
print(f"requests {len(outs)} output tokens {ntok} in {el:.1f}s = {ntok / el:.1f} tok/s", flush=True)
m = {x.name: x for x in llm.get_metrics()}
for k in sorted(m):
    if any(s in k for s in ("spec_decode", "preempt", "prefix_cache")):
        v = m[k]
        print(k, getattr(v, "value", None) or getattr(v, "values", None))
torch.save({"outs": outs, "n": len(reqs)}, a.out)
if a.trace:
    torch.save(TRACE, a.trace)
    print("trace steps", sum(1 for t in TRACE if t[0] == "S"), flush=True)
print("REF_DONE", flush=True)
os._exit(0)
