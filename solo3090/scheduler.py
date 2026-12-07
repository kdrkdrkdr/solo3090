"""vLLM 0.32 스케줄러 (v1/core/sched/scheduler.py + async_scheduler.py) 를 우리 설정에 해당하는 부분만 그대로 옮김.

우리 설정 (serve31_vllm.sh 와 같음): max_num_seqs 16, max_num_scheduled_tokens 512, max_model_len 8192, MTP 3토큰
(num_spec_tokens = num_lookahead_tokens = 3), async scheduling, prefix caching, long_prefill_token_threshold 0,
prefix_replay_tokens 0 (DSV4 전용), num_prefill_lookahead 1 (→ _reserve_prefill_lookahead 는 아무 일도 안 함),
connector·encoder·lora·structured output·PP 없음, scheduler_reserve_full_isl True.

엔진 루프는 vLLM EngineCore.step_with_batch_queue (큐 크기 2) 와 같음: `EngineLoop.step()`.
각 함수 옆에 vLLM 원본 줄 번호를 적음 (V = site-packages/vllm).
"""
import collections

from .kvcache import FINISHED, KVRequest, PREEMPTED, RUNNING, WAITING


class Request(KVRequest):
    """vLLM Request 중 스케줄러·KV 관리자가 읽는 필드만. 토큰·block hash 는 KVRequest 가 관리."""

    def __init__(self, rid, prompt_ids, max_tokens, eos, max_model_len, payload=None):
        KVRequest.__init__(self, rid, list(prompt_ids))
        self.max_tokens = max_tokens
        self.eos = set(eos)
        self.max_model_len = max_model_len
        self.num_output_placeholders = 0
        self.spec_token_ids = []
        self.num_stale_output_tokens = 0
        self.drop_stale_output = False
        self.is_prefill_chunk = False
        self.payload = payload

    @property
    def output_token_ids(self):
        return self.all_token_ids[self.num_prompt_tokens:]

    @property
    def num_output_tokens(self):
        return len(self.all_token_ids) - self.num_prompt_tokens

    @property
    def num_tokens_with_spec(self):
        return self.num_tokens + len(self.spec_token_ids)

    def is_finished(self):
        return self.status == FINISHED


class SchedulerOutput:
    def __init__(self):
        self.num_scheduled_tokens = {}        # req_id -> n (스케줄 순서 유지: dict 삽입 순서)
        self.scheduled_spec_decode_tokens = {}  # req_id -> [-1]*k
        self.new_reqs = []                    # 이번에 (재)입장한 요청 → 실행기 상태 추가
        self.finished_req_ids = set()         # 지난 단계 이후 끝난 요청 → 실행기 상태 해제
        self.preempted_req_ids = set()
        self.req_new_block_ids = {}           # req_id -> 그룹별 전체 블록 목록 (실행기가 새로 늘어난 부분만 씀)
        self.num_spec_tokens_to_schedule = 0
        self.reqs = {}                        # req_id -> (Request, 스케줄 시점 num_computed_tokens) — 실행기 입력용

    @property
    def total_num_scheduled_tokens(self):
        return sum(self.num_scheduled_tokens.values())


class Scheduler:
    def __init__(self, kv, max_num_seqs=16, max_num_scheduled_tokens=512, max_model_len=8192, num_spec_tokens=3):
        self.kv = kv
        self.max_num_running_reqs = max_num_seqs
        self.max_num_active_reqs = max_num_seqs
        self.max_num_scheduled_tokens = max_num_scheduled_tokens
        self.max_model_len = max_model_len
        self.num_spec_tokens = num_spec_tokens
        self.num_lookahead_tokens = num_spec_tokens
        self.num_sampled_tokens_per_step = 1
        self.requests = {}
        self.waiting = collections.deque()
        self.running = []
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()
        self._spec_token_placeholders = [-1] * num_spec_tokens
        self.current_step = 0
        self.stats = collections.Counter()

    # ------------------------------------------------------------------
    def add_request(self, req):
        self.requests[req.request_id] = req
        self.waiting.append(req)

    def has_requests(self):
        return bool(self.running or self.waiting)

    def abort(self, request_id):
        """요청 중단 (클라이언트 연결 끊김, stop 문자열). 끝난 요청과 똑같이 정리: 슬롯·KV 반환, 이미 걸린 단계의 결과는
        update_from_output 이 (요청이 없으므로) 버림. 반환: 중단한 요청 (없거나 이미 끝났으면 None)."""
        req = self.requests.get(request_id)
        if req is None or req.is_finished():
            return None
        self._finish(req)
        self.stats["aborted"] += 1
        return req

    # V/v1/core/sched/scheduler.py:597-1440 (우리 설정에서 켜지는 경로만)
    def schedule(self):
        self.current_step += 1
        out = SchedulerOutput()
        preempted_reqs = []
        scheduled_running = []
        token_budget = self.max_num_scheduled_tokens
        prefill_scheduled = False

        # 1) RUNNING (입장 순서)
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            # async: 이미 max_tokens 에 도달한 것이 확실하면 한 단계 더 스케줄하지 않음 (:668-683)
            if (request.num_output_placeholders > 0
                    and request.num_computed_tokens + 2 - request.num_output_placeholders
                    >= request.num_prompt_tokens + request.max_tokens):
                req_index += 1
                continue
            num_new_tokens = (request.num_tokens_with_spec + request.num_output_placeholders
                              - request.num_computed_tokens)
            num_new_tokens = min(num_new_tokens, token_budget)
            num_new_tokens = min(num_new_tokens,
                                 self.max_model_len - request.num_computed_tokens - self.num_sampled_tokens_per_step)
            if num_new_tokens <= 0:
                req_index += 1
                continue
            # 디코드 요청인데 예산이 모자라 추측 없이 1 토큰만 받게 되면 이번 단계는 건너뜀 (2026-12-06 버그 수정).
            # 실행기(runner._build_batch)는 추측 없는 행을 프리필로 보고 CPU 토큰 목록에서 toks[c:c+n] 을 꺼내는데,
            # 비동기 스케줄이라 c 는 앞 단계 추측이 다 맞았다고 가정한 값 → 앞 단계에서 거절이 있으면 c 가 목록 끝을 넘어
            # 빈 배열 → "could not broadcast input array from shape (0,)" (역번역: 긴 프리필이 예산 512 를 거의 다 쓰고, 추측 거절이 잦음).
            if (not request.is_prefill_chunk and request.spec_token_ids
                    and num_new_tokens + request.num_computed_tokens - request.num_tokens
                    - request.num_output_placeholders <= 0):
                req_index += 1
                continue
            while True:
                new_blocks = self.kv.allocate_slots(request, num_new_tokens,
                                                    num_lookahead_tokens=self.num_lookahead_tokens)
                if new_blocks is not None:
                    break
                preempted_req = self.running.pop()          # FCFS: 가장 늦게 들어온 요청 (:806-830)
                self._preempt_request(preempted_req)
                preempted_reqs.append(preempted_req)
                out.preempted_req_ids.add(preempted_req.request_id)
                if preempted_req is request:
                    break
            if new_blocks is None:
                break
            scheduled_running.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            rid = request.request_id
            out.num_scheduled_tokens[rid] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1
            if request.spec_token_ids:                       # :870-885
                n_spec = (num_new_tokens + request.num_computed_tokens - request.num_tokens
                          - request.num_output_placeholders)
                if n_spec > 0:
                    out.scheduled_spec_decode_tokens[rid] = request.spec_token_ids[:n_spec]
                request.spec_token_ids = []

        # 2) WAITING: 이번 단계에 선점이 없었을 때만 (:899)
        if not preempted_reqs:
            skipped = collections.deque()
            while token_budget > 0 and self.waiting:
                if len(self.running) >= self.max_num_active_reqs:
                    break
                request = self.waiting[0]
                # 선점 전에 걸어 둔 단계 결과가 아직 안 왔으면 건너뜀 (:935)
                if request.num_stale_output_tokens and not request.drop_stale_output:
                    skipped.appendleft(self.waiting.popleft())
                    continue
                did_lookup = request.num_computed_tokens == 0
                if did_lookup:
                    new_computed_blocks, num_local, request.shared_prefix_boundary = self.kv.get_computed_blocks(request)
                    num_computed_tokens = num_local
                else:
                    new_computed_blocks, num_local = self.kv.empty_blocks, 0
                    num_computed_tokens = request.num_computed_tokens
                num_new_tokens = request.num_tokens - num_computed_tokens
                pad_spec_decode = False
                if (num_new_tokens == 1 and not prefill_scheduled
                        and (scheduled_running or num_computed_tokens > 0)):   # :1131-1152
                    padded = 1 + self.num_spec_tokens
                    if num_computed_tokens + padded + self.num_sampled_tokens_per_step <= self.max_model_len:
                        if padded > token_budget:
                            break
                        num_new_tokens = padded
                        pad_spec_decode = True
                num_new_tokens = min(num_new_tokens, token_budget)
                assert num_new_tokens > 0
                new_blocks = self.kv.allocate_slots(
                    request, num_new_tokens, num_new_computed_tokens=num_local,
                    new_computed_blocks=new_computed_blocks, num_lookahead_tokens=self.num_lookahead_tokens,
                    full_sequence_must_fit=True, has_scheduled_reqs=bool(self.running))
                if new_blocks is None:
                    break
                self.waiting.popleft()
                self.running.append(request)
                rid = request.request_id
                out.new_reqs.append(request)
                out.num_scheduled_tokens[rid] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RUNNING
                request.num_computed_tokens = num_computed_tokens
                if pad_spec_decode:
                    out.scheduled_spec_decode_tokens[rid] = [-1] * self.num_spec_tokens
                if did_lookup:
                    self.kv.record_prefix_cache_stats(request, num_local)
                self.stats["prefix_hit_tokens"] += num_local
            if skipped:
                self.waiting.extendleft(skipped)

        assert out.total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        assert len(self.running) <= self.max_num_running_reqs
        for rid in out.num_scheduled_tokens:
            out.req_new_block_ids[rid] = self.kv.get_block_ids(rid)
            out.reqs[rid] = (self.requests[rid], self.requests[rid].num_computed_tokens)
        out.finished_req_ids = self.finished_req_ids
        out.preempted_req_ids |= self.reset_preempted_req_ids
        out.num_spec_tokens_to_schedule = self.num_spec_tokens
        self._update_after_schedule(out)
        self.stats["preempted"] += len(preempted_reqs)
        return out

    # :1571-1614
    def _preempt_request(self, request):
        assert request.status == RUNNING
        self.kv.free(request)
        request.status = PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        request.drop_stale_output = request.drop_stale_output and request.num_stale_output_tokens > 0
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_preemptions += 1
        self.waiting.appendleft(request)
        self.reset_preempted_req_ids.add(request.request_id)

    # :1616-1648 + async_scheduler.py:25-57
    def _update_after_schedule(self, out):
        for rid, n in out.num_scheduled_tokens.items():
            request = self.requests[rid]
            request.num_computed_tokens += n
            request.num_in_flight_tokens += n
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders)
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()
        # async
        self._spec_token_placeholders = [-1] * out.num_spec_tokens_to_schedule
        for rid in out.num_scheduled_tokens:
            request = self.requests[rid]
            if request.is_prefill_chunk:
                continue
            cur = len(out.scheduled_spec_decode_tokens.get(rid, ()))
            request.num_output_placeholders += self.num_sampled_tokens_per_step + cur
            request.spec_token_ids = self._spec_token_placeholders

    # :2026-2200 (+ async_scheduler.py:59-78). sampled[rid] = 이번 단계에 확정된 토큰 목록 (없으면 [])
    def update_from_output(self, out, sampled):
        finished = []
        for rid, n_sched in out.num_scheduled_tokens.items():
            request = self.requests.get(rid)
            stale = False
            if request is not None:
                request.num_in_flight_tokens -= n_sched
                if request.num_stale_output_tokens > 0:
                    stale = True
                    request.num_stale_output_tokens -= n_sched
                    assert request.num_stale_output_tokens >= 0
            if request is None or request.is_finished():
                continue
            if stale and request.drop_stale_output:
                continue
            gen = list(sampled.get(rid, []))
            spec = out.scheduled_spec_decode_tokens.get(rid)
            if spec and gen:
                num_accepted = max(len(gen) - self.num_sampled_tokens_per_step, 0)
                num_rejected = len(spec) - num_accepted
                if not stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected
                self.stats["draft_tokens"] += len(spec)
                self.stats["accepted"] += num_accepted
                self.stats["verify_steps"] += 1
            if gen:
                status_before = request.status
                stopped = False
                kept = []
                for t in gen:
                    request.append_output_token_ids(t)
                    kept.append(t)
                    if (t in request.eos or request.num_output_tokens >= request.max_tokens
                            or request.num_tokens >= self.max_model_len):
                        stopped = True
                        break
                if not stale:
                    request.num_output_placeholders -= len(kept)
                    assert request.num_output_placeholders >= 0
                if status_before == RUNNING:
                    self.kv.cache_blocks(request, request.num_computed_tokens - request.num_output_placeholders)
                if stopped:
                    self._finish(request)
                    finished.append(request)
        return finished

    def _finish(self, request):
        if request.status == RUNNING:
            self.running.remove(request)
        elif request in self.waiting:
            self.waiting.remove(request)
        request.status = FINISHED
        self.kv.free(request)
        self.finished_req_ids.add(request.request_id)
        del self.requests[request.request_id]


class EngineLoop:
    """V/v1/engine/core.py:698-790 step_with_batch_queue (큐 크기 = max_concurrent_batches = 2)."""

    def __init__(self, scheduler, runner, on_tokens=None, on_finish=None):
        self.s = scheduler
        self.r = runner
        self.batch_queue = collections.deque()
        self.size = 2
        self.on_tokens = on_tokens
        self.on_finish = on_finish

    def step(self):
        """반환: 일을 했는지."""
        ct = getattr(self.r, "cputime", None)
        if ct is not None:                              # SOLO_CPUTIME=1: 같은 순서, CPU 구간 시간을 잼 (runner.CpuTimes)
            return self._step_timed(ct)
        q = self.batch_queue
        if self.s.has_requests():
            out = self.s.schedule()
            executed = out.total_num_scheduled_tokens > 0
            fut = self.r.execute(out) if executed else None
            q.appendleft((fut, out))
            if len(q) < self.size and (executed or self.s.has_requests()):
                return True
        elif not q:
            return False
        fut, out = q.pop()
        sampled = fut.result() if fut is not None else {}
        finished = self.s.update_from_output(out, sampled)
        if self.on_tokens is not None:
            self.on_tokens(out, sampled)
        if self.on_finish is not None:
            for r in finished:
                self.on_finish(r)
        return True

    def _step_timed(self, ct):
        """step 과 같은 순서 (분석용 복사본)."""
        import time
        pc = time.perf_counter
        q = self.batch_queue
        if self.s.has_requests():
            t0 = pc()
            out = self.s.schedule()
            ct.add("schedule", pc() - t0)
            executed = out.total_num_scheduled_tokens > 0
            fut = self.r.execute(out) if executed else None
            q.appendleft((fut, out))
            if len(q) < self.size and (executed or self.s.has_requests()):
                ct.commit()
                return True
        elif not q:
            return False
        fut, out = q.pop()
        t0 = pc()
        sampled = fut.result() if fut is not None else {}
        t1 = pc()
        finished = self.s.update_from_output(out, sampled)
        if self.on_tokens is not None:
            self.on_tokens(out, sampled)
        if self.on_finish is not None:
            for r in finished:
                self.on_finish(r)
        ct.add("result_wait", t1 - t0)
        ct.add("update", pc() - t1)
        ct.commit()
        return True
