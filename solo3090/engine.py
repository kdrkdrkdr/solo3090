"""엔진 (vLLM EngineCore 와 같은 구성): KV 관리자 + 스케줄러 + 실행기 + step_with_batch_queue 루프.

build()       모델·추측 모델 로드, KV 관리자·스케줄러·실행기 생성, CUDA graph 녹화
engine_main() 서버가 띄우는 엔진 프로세스: 요청 큐 → 스케줄러, 끝난 요청 → 결과 큐 (토큰 id 만 주고받음)
"""
import os
import queue
import time

from .config import (BLOCK_SIZE, DRAFTER_DIR, KV_BLOCKS, KV_LAYOUT, MAX_BATCH_TOKENS, MAX_MODEL_LEN, MAX_NUM_SEQS,
                     MODEL_DIR, NUM_SPEC)


def patch_ptxas_for_nsys():
    """Nsight Systems 아래에서는 자식 프로세스 출력이 비어 Triton 의 ptxas 버전 확인이 멈춤 → 버전을 고정값으로."""
    import triton.knobs as K
    orig = K.NvidiaTool.from_path
    K.NvidiaTool.from_path = staticmethod(
        lambda p: K.NvidiaTool(p, "12.9") if p and os.path.exists(p) and os.path.basename(p).lower().startswith("ptxas")
        else orig(p))


def build(n_blocks=KV_BLOCKS, stage=None):
    """반환: (scheduler, runner). 서버 시작 약 40초 (모델 로드 + graph 녹화)."""
    import torch
    from .drafter import Drafter
    from .kvcache import KVCacheManager
    from .model import Model
    from .runner import Runner
    from .scheduler import Scheduler
    # 순서: 가중치 → 추측 모델 → (임시 메모리 반환) → KV 풀. KV 를 먼저 잡으면 추측 모델 로드의 일시적 최대 (약 1 GiB) 가 KV 크기를 막음
    stage = stage or (lambda name: None)
    model = Model(MODEL_DIR, n_blocks=n_blocks, block_size=BLOCK_SIZE, defer_kv=True)
    stage("weights")
    drafter = Drafter(DRAFTER_DIR, model)
    stage("drafter")
    model.alloc_kv(n_blocks, BLOCK_SIZE)
    stage("kv pool")
    # KV 관리자의 그룹 순서 (sliding 그룹들 먼저, full 그룹이 마지막) 가 모델의 층 → 그룹 배치와 같아야 함.
    # old 배치: sliding 0..4 + full 5, 블록 수 = n_blocks. packed 배치: sliding 0..9 + full 10, 블록 수 = 2 × n_blocks (절반 크기).
    ns = model.n_groups - 1
    assert model.n_groups == (11 if model.kv_layout == "packed" else 6) and model.kv_layout == KV_LAYOUT
    assert all(model.cfg.is_global[i] for i in model.groups[ns])
    assert not any(model.cfg.is_global[i] for g in model.groups[:ns] for i in g)
    kv = KVCacheManager(num_blocks=model.n_blocks, max_model_len=MAX_MODEL_LEN, block_size=BLOCK_SIZE,
                        num_sliding_groups=ns)
    sched = Scheduler(kv, max_num_seqs=MAX_NUM_SEQS, max_num_scheduled_tokens=MAX_BATCH_TOKENS,
                      max_model_len=MAX_MODEL_LEN, num_spec_tokens=NUM_SPEC)
    runner = Runner(model, drafter, max_reqs=MAX_NUM_SEQS, max_model_len=MAX_MODEL_LEN, num_spec=NUM_SPEC)
    stage("runner init")
    runner.capture()
    torch.cuda.empty_cache()
    stage("capture")
    return sched, runner


def engine_main(req_q, res_q, ready_q, n_blocks, env):
    """엔진 프로세스. req_q: ("add", id, 프롬프트 토큰, eos, max_tokens, 진행 토큰 필요) / ("abort", id).
    res_q: ("done", id, 출력 토큰) / ("p", id, 새 토큰) (진행 토큰은 요청한 요청만, 단계마다).
    예외가 나면 traceback 을 찍고 프로세스가 끝남 → 서버가 알아채고 503."""
    os.environ.update(env)
    if os.environ.get("SOLO_NSYS"):
        patch_ptxas_for_nsys()
    import torch
    from .scheduler import EngineLoop, Request
    try:
        import psutil
        psutil.Process().cpu_affinity([0, 1, 2, 3])
    except Exception:
        pass
    t0 = time.time()
    sched, runner = build(n_blocks)
    finished = []
    loop = EngineLoop(sched, runner, on_finish=finished.append)
    ready_q.put(time.time() - t0)
    profile = [int(x) for x in os.environ["SOLO_PROFILE"].split(",")] if os.environ.get("SOLO_PROFILE") else None
    steps, last_log = 0, time.time()

    progress = {}                                       # 진행 토큰을 보낼 요청: id → 보낸 출력 토큰 수

    def take(block):
        try:
            msg = req_q.get(timeout=1.0) if block else req_q.get_nowait()
        except queue.Empty:
            return False
        if msg[0] == "abort":
            req = sched.abort(msg[1])
            progress.pop(msg[1], None)
            if req is not None:
                res_q.put(("done", msg[1], list(req.output_token_ids)))
            return True
        _, rid, ids, eos, max_tokens, want_progress = msg
        if len(ids) >= MAX_MODEL_LEN:                   # 서버가 먼저 막지만 엔진도 지킴 (끝나지 않는 요청 방지)
            res_q.put(("done", rid, []))
            return True
        sched.add_request(Request(rid, ids, max_tokens, eos, MAX_MODEL_LEN))
        if want_progress:
            progress[rid] = 0
        return True

    try:
        _engine_loop(sched, runner, loop, take, finished, progress, res_q, profile, torch)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise


def _engine_loop(sched, runner, loop, take, finished, progress, res_q, profile, torch):
    steps, last_log = 0, time.time()
    with torch.inference_mode():
        while True:
            if not sched.has_requests() and not loop.batch_queue:
                take(block=True)
            while take(block=False):
                pass
            if loop.step():
                steps += 1
            for r in finished:
                progress.pop(r.request_id, None)
                res_q.put(("done", r.request_id, list(r.output_token_ids)))
            finished.clear()
            for rid, sent in list(progress.items()):
                req = sched.requests.get(rid)
                if req is not None and req.num_output_tokens > sent:
                    out = req.output_token_ids
                    res_q.put(("p", rid, list(out[sent:])))
                    progress[rid] = len(out)
            if profile and steps == profile[0]:             # Nsight 기록 구간 (SOLO_PROFILE=시작,끝 단계)
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
            if profile and steps == profile[1]:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                profile = None
            if time.time() - last_log > 10:
                st = sched.stats
                print(f"steps {steps} accept/verify {st['accepted'] / max(1, st['verify_steps']):.2f} "
                      f"prefix-hit {st['prefix_hit_tokens']} preempted {st['preempted']} aborted {st['aborted']} "
                      f"free blocks {sched.kv.num_free_blocks} running {len(sched.running)} waiting {len(sched.waiting)} "
                      f"| modes {dict(runner.mode_count)}", flush=True)
                last_log = time.time()
