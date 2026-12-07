"""solo3090/kvcache.py 와 vLLM 0.32 진짜 KVCacheManager 를 같은 무작위 작업열로 돌려 매 호출 비교.

실행: python tests/test_kvcache_vs_vllm.py   (GPU 안 씀)
     (pytest 로도 됨: test_* 함수)
     ... tests/test_kvcache_vs_vllm.py [seed 수] --layout packed   packed 배치의 그룹 구성 (아래) 으로 같은 비교

vLLM 쪽은 진짜 그룹 구성 함수 (_get_kv_cache_groups_uniform_page_size + _annotate_eagle_groups, method="mtp")
로 6그룹 KVCacheConfig 를 만들고 KVCacheManager 를 스케줄러와 같은 인자로 만든다 (scheduler.py:328-347).
드라이버는 AsyncScheduler + step_with_batch_queue (큐 2) 의 호출 순서를 그대로 흉내낸다
(kvcache.py 맨 위 설명 참고): 512 예산 chunked prefill, decode 1+3 spec (수락 수 무작위, 한 단계 늦게 반영),
lookahead 3, 입장 full_sequence_must_fit, 선점 (running[-1], recompute), stale 출력, 종료.
비교: allocate 성공/실패와 새 block ID, get_computed_blocks (block ID·적중 수·경계), 매 단계 모든 요청의
그룹별 block table, 빈 block 수, block hash.

packed 배치 (SOLO_KV_LAYOUT=packed, solo3090/model.py): sliding 10 그룹 × 5 층 + full 1 그룹, block 은 절반 크기 (수는 2 배).
vLLM 의 그룹 구성 함수는 이 구성을 만들지 않으므로 (page 크기를 맞추는 방식이 다름), 같은 spec 으로 11 그룹
KVCacheConfig 를 손으로 만들어 진짜 vLLM KVCacheManager 에 넣고 (관리자는 그룹 목록만 봄) 우리 관리자
(num_sliding_groups=10) 와 똑같이 매 호출 비교한다. block 수는 old 설정의 2 배 (같은 풀 바이트).
"""

from __future__ import annotations

import os
import random
import sys
from collections import deque
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402  (vLLM spec 의 dtype 용)
from vllm import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core import kv_cache_utils as ku  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager as VKVCacheManager  # noqa: E402
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec,  # noqa: E402
                                        SlidingWindowSpec)
from vllm.v1.request import Request as VRequest, RequestStatus  # noqa: E402

from solo3090 import kvcache as K  # noqa: E402

MAXLEN = 8192
BS = 16
NUM_SPEC = 3
LOOKAHEAD = 3
BUDGET = 512
MAX_SEQS = 16
IN_FLIGHT = 2 * BUDGET     # max_concurrent_batches (async, V2 runner, pp 1 -> 2) × max_num_batched_tokens

ku.init_none_hash(sha256)
_hasher = ku.get_request_block_hasher(BS, sha256)


def make_vllm_manager(num_blocks: int, layout: str = "old") -> VKVCacheManager:
    spec = {}
    for i in range(60):
        name = f"language_model.model.layers.{i}.self_attn.attn"
        if i % 6 == 5:   # 전역 층 5, 11, ..., 59
            spec[name] = FullAttentionSpec(block_size=BS, num_kv_heads=8, head_size=512, dtype=torch.bfloat16)
        else:
            spec[name] = SlidingWindowSpec(block_size=BS, num_kv_heads=16, head_size=256,
                                           dtype=torch.bfloat16, sliding_window=1024)
    groups = ku._get_kv_cache_groups_uniform_page_size(spec)
    kinds = [type(g.kv_cache_spec).__name__ for g in groups]
    assert kinds == ["SlidingWindowSpec"] * 5 + ["FullAttentionSpec"], kinds
    n_sliding = 5
    if layout == "packed":      # model.py packed 배치와 같은 나눔: sliding 층 (모델 순서) [k::10] 10 그룹 + full 그룹
        sl = [n for n, sp in spec.items() if isinstance(sp, SlidingWindowSpec)]
        gl = [n for n, sp in spec.items() if isinstance(sp, FullAttentionSpec)]
        n_sliding = 10
        groups = [KVCacheGroupSpec(sl[k::n_sliding], groups[0].kv_cache_spec) for k in range(n_sliding)] +                  [KVCacheGroupSpec(gl, groups[5].kv_cache_spec)]
        assert all(len(g.layer_names) == 5 for g in groups[:-1]) and len(gl) == 10
    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp", use_eagle=lambda: True,
                                           use_eagle_block_drop=lambda: True),
        model_config=None)
    ku._annotate_eagle_groups(cfg, spec, groups,
                              use_trailing_layer_fallback=ku._uses_trailing_mtp_layers(cfg))
    kinds = [type(g.kv_cache_spec).__name__ for g in groups]
    assert kinds == ["SlidingWindowSpec"] * n_sliding + ["FullAttentionSpec"], kinds
    assert [g.is_eagle_group for g in groups] == [False] * n_sliding + [True]
    kcfg = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups,
                         prefix_cache_retention_interval=0)
    return VKVCacheManager(kcfg, max_model_len=MAXLEN, scheduler_block_size=BS, hash_block_size=BS,
                           max_in_flight_tokens=IN_FLIGHT, enable_caching=True, use_eagle=True,
                           num_prefill_lookahead=1, log_stats=False, watermark=0.0)


_VSTATUS = {K.WAITING: RequestStatus.WAITING, K.RUNNING: RequestStatus.RUNNING,
            K.PREEMPTED: RequestStatus.PREEMPTED, K.FINISHED: RequestStatus.FINISHED_STOPPED}


class Twin:
    """같은 요청의 vLLM Request + 우리 KVRequest. 스케줄러 쪽 상태는 여기 한 벌."""

    def __init__(self, rid: str, prompt: list[int], max_tokens: int):
        self.rid = rid
        self.v = VRequest(rid, list(prompt), SamplingParams(max_tokens=max_tokens), None,
                          block_hasher=_hasher)
        self.o = K.KVRequest(rid, list(prompt))
        self.max_tokens = max_tokens
        self.num_output_placeholders = 0
        self.spec_len = 0
        self.is_prefill_chunk = False
        self.num_stale = 0
        self.num_output = 0
        self._status = K.WAITING
        assert self.v.block_hashes == self.o.block_hashes

    def _both(self, name, val):
        setattr(self.v, name, val)
        setattr(self.o, name, val)

    computed = property(lambda s: s.o.num_computed_tokens, lambda s, x: s._both("num_computed_tokens", x))
    in_flight = property(lambda s: s.o.num_in_flight_tokens, lambda s, x: s._both("num_in_flight_tokens", x))

    @property
    def status(self):
        return self._status

    @status.setter
    def status(self, st):
        self._status = st
        self.o.status = st
        self.v.status = _VSTATUS[st]

    @property
    def num_tokens(self):
        assert self.v.num_tokens == self.o.num_tokens
        return self.o.num_tokens

    def set_boundary(self, b):
        self._both("shared_prefix_boundary", b)

    def preempted_once(self):
        self._both("num_preemptions", self.o.num_preemptions + 1)

    def append(self, tok):
        self.v.append_output_token_ids(tok)
        self.o.append_output_token_ids(tok)
        self.num_output += 1
        assert self.v.block_hashes == self.o.block_hashes


class Driver:
    def __init__(self, seed: int, num_blocks: int, sys_len: int, len_range: tuple[int, int],
                 max_tok_range: tuple[int, int], n_requests: int, p_arrive: float,
                 prompt_cap: int = MAXLEN - 64, layout: str = "old"):
        self.rng = random.Random(seed)
        if layout == "packed":          # 같은 풀 바이트 = 절반 크기 block 2 배
            num_blocks *= 2
        self.vm = make_vllm_manager(num_blocks, layout)
        self.om = K.KVCacheManager(num_blocks=num_blocks, max_model_len=MAXLEN, block_size=BS,
                                   max_in_flight_tokens=IN_FLIGHT,
                                   num_sliding_groups=10 if layout == "packed" else 5)
        assert len(self.om.managers) == len(self.vm.kv_cache_config.kv_cache_groups)
        self.sys_prompt = [self.rng.randrange(1, 50000) for _ in range(sys_len)]
        self.len_range, self.max_tok_range = len_range, max_tok_range
        self.n_requests, self.p_arrive = n_requests, p_arrive
        self.prompt_cap = prompt_cap
        self.running: list[Twin] = []
        self.waiting: deque[Twin] = deque()
        self.all: dict[str, Twin] = {}
        self.queue: deque = deque()
        self.prompts: list[list[int]] = []
        self.n_made = 0
        self.st = dict(steps=0, calls=0, admit_fail=0, preempt=0, hits=0, hit_tokens=0, finished=0,
                       boundary=0, null_seen=0, spec_rej=0, pad=0)

    # ---------------- 비교 ----------------
    def cmp_alloc(self, vres, ores, what):
        self.st["calls"] += 1
        if vres is None or ores is None:
            assert vres is None and ores is None, (what, vres, ores)
            return
        assert [list(x) for x in vres.get_block_ids()] == self.om.block_ids(ores), what
        assert self.vm.block_pool.get_num_free_blocks() == self.om.num_free_blocks, what

    def cmp_state(self):
        assert self.vm.block_pool.get_num_free_blocks() == self.om.num_free_blocks
        assert abs(self.vm.usage - self.om.usage) < 1e-12
        for rid in self.all:
            v = [list(x) for x in self.vm.get_block_ids(rid)]
            o = self.om.get_block_ids(rid)
            assert v == o, (rid, v, o)
            if any(0 in g for g in o[:-1]):
                self.st["null_seen"] += 1
        # 캐시된 hash 집합도 같아야 함
        vkeys = set(self.vm.block_pool.cached_block_hash_to_block._cache.keys())
        assert vkeys == set(self.om.pool.cached.keys())

    # ---------------- 요청 만들기 ----------------
    def new_request(self):
        r = self.rng
        kind = r.random()
        if self.prompts and kind < 0.12:                  # 같은 프롬프트 재전송
            prompt = list(r.choice(self.prompts))
        elif self.prompts and kind < 0.22:                # 앞 프롬프트 + 이어 붙임
            base = r.choice(self.prompts)
            prompt = base + [r.randrange(1, 50000) for _ in range(r.randint(1, 300))]
        else:
            L = r.randint(*self.len_range)
            S = len(self.sys_prompt)
            if L > S:
                prompt = self.sys_prompt + [r.randrange(1, 50000) for _ in range(L - S)]
            else:
                k = max(1, L - r.randint(1, 60))
                prompt = self.sys_prompt[:k] + [r.randrange(1, 50000) for _ in range(L - k)]
        prompt = prompt[:self.prompt_cap]
        self.prompts.append(prompt)
        t = Twin(f"r{self.n_made}", prompt, r.randint(*self.max_tok_range))
        self.n_made += 1
        self.all[t.rid] = t
        self.waiting.append(t)

    # ---------------- 스케줄러 동작 ----------------
    def free(self, t: Twin):
        self.vm.free(t.v)
        self.om.free(t.o)

    def preempt(self, t: Twin):
        # scheduler.py:1571-1614
        self.free(t)
        t.status = K.PREEMPTED
        t.computed = 0
        t.spec_len = 0
        t.num_stale = t.in_flight
        t.num_output_placeholders = 0
        t.preempted_once()
        self.waiting.appendleft(t)
        self.st["preempt"] += 1

    def schedule(self):
        token_budget = BUDGET
        scheduled = []          # [twin, n, spec_k]
        preempted_any = False
        prefill_scheduled = False
        i = 0
        while i < len(self.running) and token_budget > 0:
            t = self.running[i]
            if (t.num_output_placeholders > 0 and
                    t.computed + 2 - t.num_output_placeholders >= t.o.num_prompt_tokens + t.max_tokens):
                i += 1
                continue
            n = t.num_tokens + t.spec_len + t.num_output_placeholders - t.computed
            n = min(n, token_budget)
            n = min(n, MAXLEN - t.computed - 1)
            assert n >= 0
            if n == 0:
                i += 1
                continue
            while True:
                vres = self.vm.allocate_slots(t.v, n, num_lookahead_tokens=LOOKAHEAD)
                ores = self.om.allocate_slots(t.o, n, num_lookahead_tokens=LOOKAHEAD)
                self.cmp_alloc(vres, ores, ("running", t.rid, n))
                if vres is not None:
                    break
                victim = self.running.pop()
                self.preempt(victim)
                preempted_any = True
                if victim is t:
                    break
            if vres is None:
                break
            prefill_scheduled |= t.is_prefill_chunk
            spec_k = 0
            if t.spec_len:
                k = n + t.computed - t.num_tokens - t.num_output_placeholders
                if k > 0:
                    spec_k = min(t.spec_len, k)
                t.spec_len = 0
            scheduled.append([t, n, spec_k])
            token_budget -= n
            i += 1

        if not preempted_any:
            skipped = []
            while token_budget > 0 and self.waiting:
                if len(self.running) >= MAX_SEQS:
                    break
                t = self.waiting[0]
                if t.num_stale:
                    skipped.append(self.waiting.popleft())
                    continue
                assert t.computed == 0
                vb, vhit, vbound = self.vm.get_computed_blocks(t.v)
                ob, ohit, obound = self.om.get_computed_blocks(t.o)
                assert (vhit, vbound) == (ohit, obound), (t.rid, vhit, vbound, ohit, obound)
                assert [list(x) for x in vb.get_block_ids()] == self.om.block_ids(ob)
                assert (vb is self.vm.empty_kv_cache_blocks) == (ob is self.om.empty_blocks)
                t.set_boundary(vbound)
                hit = vhit
                n = t.num_tokens - hit
                pad = False
                if n == 1 and not prefill_scheduled and (scheduled or hit > 0):
                    if hit + 1 + NUM_SPEC + 1 <= MAXLEN:
                        if 1 + NUM_SPEC > token_budget:
                            break
                        n = 1 + NUM_SPEC
                        pad = True
                n = min(n, token_budget)
                assert n > 0
                kw = dict(num_new_computed_tokens=hit, num_lookahead_tokens=LOOKAHEAD,
                          full_sequence_must_fit=True, has_scheduled_reqs=bool(self.running))
                vres = self.vm.allocate_slots(t.v, n, new_computed_blocks=vb, **kw)
                ores = self.om.allocate_slots(t.o, n, new_computed_blocks=ob, **kw)
                self.cmp_alloc(vres, ores, ("admit", t.rid, n, hit))
                if vres is None:
                    self.st["admit_fail"] += 1
                    break
                self.om.record_prefix_cache_stats(t.o, hit)
                if hit:
                    self.st["hits"] += 1
                    self.st["hit_tokens"] += hit
                if vbound:
                    self.st["boundary"] += 1
                self.st["pad"] += pad
                self.waiting.popleft()
                self.running.append(t)
                t.status = K.RUNNING
                t.computed = hit
                scheduled.append([t, n, NUM_SPEC if pad else 0])
                token_budget -= n
            self.waiting.extendleft(reversed(skipped))

        # _update_after_schedule (+ async)
        out = []
        for t, n, k in scheduled:
            t.computed += n
            t.in_flight += n
            t.is_prefill_chunk = t.computed < t.num_tokens + t.num_output_placeholders
            gen = not t.is_prefill_chunk
            if gen:
                t.num_output_placeholders += 1 + k
                t.spec_len = NUM_SPEC
            out.append((t, n, k, gen))
        return out

    def finish(self, t: Twin):
        if t in self.running:
            self.running.remove(t)
        elif t in self.waiting:
            self.waiting.remove(t)
        t.status = K.FINISHED
        self.free(t)
        self.st["finished"] += 1

    def update_from_output(self, out):
        r = self.rng
        for t, n, k, gen in out:
            if t.status == K.FINISHED:
                continue
            t.in_flight -= n
            stale = False
            if t.num_stale > 0:
                stale = True
                t.num_stale -= n
                assert t.num_stale >= 0
            if not gen:
                continue
            acc = r.choices(range(k + 1), weights=[1, 1, 2, 4][:k + 1])[0] if k else 0
            toks = [r.randrange(1, 50000) for _ in range(1 + acc)]
            if k:
                rej = k - acc
                self.st["spec_rej"] += rej
                if not stale:
                    if t.computed > 0:
                        t.computed -= rej
                    if t.num_output_placeholders > 0:
                        t.num_output_placeholders -= rej
            status_before = t.status
            stopped = False
            appended = 0
            for tok in toks:
                t.append(tok)
                appended += 1
                if (r.random() < 0.004 or t.num_tokens >= MAXLEN or t.num_output >= t.max_tokens):
                    stopped = True
                    break
            if not stale:
                t.num_output_placeholders -= appended
                assert t.num_output_placeholders >= 0
            if status_before == K.RUNNING:
                c = t.computed - t.num_output_placeholders
                self.vm.cache_blocks(t.v, c)
                self.om.cache_blocks(t.o, c)
            if stopped:
                self.finish(t)

    def run(self, max_steps: int):
        while self.st["steps"] < max_steps:
            self.st["steps"] += 1
            if self.n_made < self.n_requests and (self.rng.random() < self.p_arrive or
                                                   not (self.running or self.waiting)):
                self.new_request()
            has_req = bool(self.running or self.waiting)
            if has_req:
                out = self.schedule()
                self.cmp_state()
                executed = bool(out)
                self.queue.appendleft(out)
                if len(self.queue) < 2 and (executed or bool(self.running or self.waiting)):
                    continue
            elif not self.queue:
                if self.n_made >= self.n_requests:
                    break
                continue
            self.update_from_output(self.queue.pop())
            self.cmp_state()
        # 남은 것 정리 후 전부 반환됐는지
        for t in list(self.running) + list(self.waiting):
            self.finish(t)
        self.cmp_state()
        assert self.om.num_free_blocks == self.om.pool.num_gpu_blocks - 1
        return self.st


CONFIGS = {
    # 실제 설정: 4734 block, 1500 토큰 공통 지시문, 프롬프트 600~4000
    "main": dict(num_blocks=4734, sys_len=1500, len_range=(600, 4000), max_tok_range=(20, 800),
                 n_requests=150, p_arrive=0.5),
    # 중간 풀: 회수·선점 압박
    "mid": dict(num_blocks=1200, sys_len=1500, len_range=(600, 2200), max_tok_range=(20, 400),
                n_requests=150, p_arrive=0.3),
    # 작은 풀 300 block
    # (프롬프트+출력이 입장 관문을 영원히 못 넘는 크기는 vLLM 도 막히므로 450 토큰 상한)
    "small": dict(num_blocks=300, sys_len=300, len_range=(60, 450), max_tok_range=(10, 150),
                  n_requests=200, p_arrive=0.3, prompt_cap=450),
}


def run_config(name, seed, max_steps=4000, layout="old"):
    d = Driver(seed, layout=layout, **CONFIGS[name])
    st = d.run(max_steps)
    st["evictions"] = d.om.pool.num_evictions
    print(name, layout, seed, st, "stats", d.om.stats, flush=True)
    return st


def test_main():
    for s in range(2):
        st = run_config("main", s)
        assert st["hits"] > 0 and st["preempt"] >= 0


def test_mid():
    for s in range(2):
        st = run_config("mid", 100 + s)
        assert st["hits"] > 0


def test_small():
    for s in range(3):
        st = run_config("small", 200 + s)
        assert st["hits"] > 0


def test_packed():
    """packed 배치의 11 그룹 구성 (손으로 만든 vLLM KVCacheConfig 와 비교)."""
    for name, base, n in (("main", 0, 2), ("mid", 100, 2), ("small", 200, 3)):
        for s in range(n):
            st = run_config(name, base + s, layout="packed")
            assert st["hits"] > 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    layout = "old"
    if "--layout" in argv:
        i = argv.index("--layout")
        layout = argv[i + 1]
        del argv[i:i + 2]
    assert layout in ("old", "packed")
    seeds = int(argv[0]) if argv else 2
    for name, base in (("main", 0), ("mid", 100), ("small", 200)):
        for s in range(seeds):
            run_config(name, base + s, layout=layout)
    print("ALL OK")
