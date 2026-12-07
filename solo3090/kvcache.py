"""vLLM 0.32 KV 캐시 block 관리의 그대로 옮긴 판 (Gemma 4 31B, 우리 설정 전용).

V = <vllm 설치 경로>/site-packages/vllm (설치된 패치판). 이 파일의 동작·block ID 는
V/v1/core/{block_pool, single_type_kv_cache_manager, kv_cache_coordinator, kv_cache_manager}.py 와
같아야 한다 (tests/test_kvcache_vs_vllm.py 가 vLLM 진짜 클래스와 매 호출 비교).
옮긴 범위: prefix caching 켬, 그룹 block 16 = hash block 16 = scheduler block 16 (fine-grained hit 없음),
Full + SlidingWindow 만, connector/외부 KV/Mamba/encoder 없음, watermark 0, retention_interval 0.

## 그룹 (vLLM 과 같은 순서)
`_get_kv_cache_groups_uniform_page_size` (V/v1/core/kv_cache_utils.py:1362-1502) 는 kv_cache_spec 의 층 순서대로
spec 별 묶음을 만든다. 0번 층이 sliding 이므로 sliding 묶음이 먼저:
  group 0..4 = sliding 50층을 `layers[i::5]` 로 나눈 것 (group i = sliding 층 목록의 i, i+5, ... 번째)
  group 5    = full 10층 (5, 11, ..., 59)
MTP(method="mtp") 는 `_annotate_eagle_groups` 의 "마지막 등록 층" 규칙 (kv_cache_utils.py:1997-2013, 2029-2084) 으로
마지막 층 59 를 가진 **full 그룹(5)만** eagle 그룹이 된다 (MTP 층 4개는 KV 공유라 spec 에 없음,
V/v1/worker/gpu/attn_utils.py:144). 그래서 eagle 마지막 block 버리기는 full 그룹만, sliding 은 안 함.
(docs/vllm_reference.md 1.6 의 "sliding 65 block (eagle +1)" 은 틀림 → sliding 은 cdiv(1023,16) = 64 연속 block.)

packed 배치 (SOLO_KV_LAYOUT=packed, model.py): vLLM 에 없는 구성 — sliding 그룹 10 개 (5 층씩) + full 그룹 1 개, block 은 절반 크기.
관리자는 그룹 수에만 의존하므로 `KVCacheManager(num_blocks=2 × KV_BLOCKS, num_sliding_groups=10)` 으로 그대로 쓴다
(group 0..9 = sliding, group 10 = full = eagle 그룹). 같은 11 그룹 KVCacheConfig 를 손으로 만들어 vLLM 관리자와 비교함
(tests/test_kvcache_vs_vllm.py --layout packed).

## 스케줄러가 부르는 방식 (V/v1/core/sched/scheduler.py + async_scheduler.py 그대로)
상수: LOOKAHEAD = 3 (vllm_config.num_lookahead_tokens = num_spec), NUM_SPEC = 3, budget 512.

1) RUNNING 요청 (입장 순서대로, scheduler.py:659-857):
     n = len(all_token_ids) + len(spec_token_ids) + num_output_placeholders - num_computed_tokens
     n = min(n, token_budget, max_model_len - num_computed_tokens - 1)
     while True:
         new = kv.allocate_slots(req, n, num_lookahead_tokens=3)
         if new is not None: break
         victim = running.pop()                     # 가장 늦게 들어온 요청
         preempt(victim)                            # 아래 5)
         if victim is req: break
     if new is None: (이 요청부터 RUNNING 루프 중단)
2) WAITING 요청 입장 (이번 단계에 선점이 없었을 때만, scheduler.py:899-1388):
     if req.num_computed_tokens == 0:
         hit_blocks, hit, req.shared_prefix_boundary = kv.get_computed_blocks(req)
     else: hit_blocks, hit = kv.empty_blocks, req.num_computed_tokens  (우리 엔진에선 안 생김)
     n = req.num_tokens - hit
     (재개 요청이 n == 1 이고 이번 단계에 prefill 없고 (이미 스케줄된 running 이 있거나 hit>0) 이면
      hit + 4 + 1 <= max_model_len 일 때 n = 4 로 채움 (spec 자리 [-1]*3), 4 > 예산이면 입장 중단)
     n = min(n, token_budget)
     new = kv.allocate_slots(req, n, num_new_computed_tokens=hit, new_computed_blocks=hit_blocks,
                             num_lookahead_tokens=3, full_sequence_must_fit=True,
                             has_scheduled_reqs=bool(running))
     if new is None: 입장 중단 (break)
     kv.record_prefix_cache_stats(req, hit); running.append(req); req.status = RUNNING
     req.num_computed_tokens = hit
3) 스케줄 직후 (_update_after_schedule, scheduler.py:1616-1648 + async_scheduler.py:25-57):
     req.num_computed_tokens += n; req.num_in_flight_tokens += n
     req.is_prefill_chunk = num_computed_tokens < num_tokens + num_output_placeholders
     prefill 아니면: num_output_placeholders += 1 + (이번에 스케줄한 spec 수); spec_token_ids = [-1]*3
4) 출력 도착 (update_from_output, 한 단계 늦게; scheduler.py:2026-2160, async_scheduler.py:59-78):
     req.num_in_flight_tokens -= n
     spec 을 스케줄했고 토큰이 나왔으면: rejected = spec 수 - (토큰 수 - 1);
         num_computed_tokens -= rejected; num_output_placeholders -= rejected   (stale 출력이면 안 함)
     토큰 붙이기 (req.append_output_token_ids — block hash 도 이때 계산), 종료 판정
     num_output_placeholders -= 붙인 토큰 수   (stale 아니면)
     출력 전 상태가 RUNNING 이면: kv.cache_blocks(req, num_computed_tokens - num_output_placeholders)
     끝났으면: kv.free(req)
5) 선점 (_preempt_request, scheduler.py:1571-1614): kv.free(req); status = PREEMPTED;
     num_computed_tokens = 0; spec_token_ids = []; num_stale_output_tokens = num_in_flight_tokens;
     num_output_placeholders = 0; waiting 맨 앞에. (stale 출력이 남아 있는 동안은 입장 건너뜀)
defer_block_free 는 connector 가 있을 때만이라 (scheduler.py:167-192) free 는 항상 즉시.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from itertools import islice


def cdiv(a: int, b: int) -> int:
    return -(a // -b)


# ---------------------------------------------------------------------------
# block hash (V/v1/core/kv_cache_utils.py:118-172, 695-726, 941-1000; V/utils/hashing.py:26-41)
# sha256(pickle((부모 hash 또는 NONE_HASH, 토큰 tuple, extra_keys=None))). vLLM 과 바이트까지 같음.
# ---------------------------------------------------------------------------
def _sha256(obj) -> bytes:
    return hashlib.sha256(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)).digest()


NONE_HASH = _sha256(os.getenv("PYTHONHASHSEED") or "vllm-none-hash")


def hash_block_tokens(parent: bytes | None, tokens) -> bytes:
    if not parent:
        parent = NONE_HASH
    return _sha256((parent, tuple(tokens), None))


def make_key(block_hash: bytes, group_id: int) -> bytes:
    # kv_cache_utils.py:74-84
    return block_hash + group_id.to_bytes(4, "big", signed=False)


# ---------------------------------------------------------------------------
# 요청 (vLLM Request 중 KV 관리자가 읽는 것만, V/v1/request.py:61-300)
# ---------------------------------------------------------------------------
WAITING, RUNNING, PREEMPTED, FINISHED = "WAITING", "RUNNING", "PREEMPTED", "FINISHED"


@dataclass(eq=False)
class KVRequest:
    request_id: str
    prompt_token_ids: list[int]
    block_size: int = 16
    all_token_ids: list[int] = field(init=False)
    num_prompt_tokens: int = field(init=False)
    block_hashes: list[bytes] = field(init=False, default_factory=list)
    num_computed_tokens: int = 0
    num_in_flight_tokens: int = 0          # 결과가 아직 안 온 스케줄 토큰 (async)
    shared_prefix_boundary: int = 0        # get_computed_blocks 의 3번째 값을 스케줄러가 저장
    status: str = WAITING                  # watermark 판단에만 씀 (watermark 0 이라 사실상 무관)
    num_preemptions: int = 0

    def __post_init__(self):
        self.all_token_ids = [int(t) for t in self.prompt_token_ids]
        self.num_prompt_tokens = len(self.all_token_ids)
        self._update_block_hashes()

    @property
    def num_tokens(self) -> int:
        return len(self.all_token_ids)

    def append_output_token_ids(self, token_ids) -> None:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        self.all_token_ids.extend(int(t) for t in token_ids)
        self._update_block_hashes()

    def _update_block_hashes(self) -> None:
        # 꽉 찬 block 만, 이어서 (kv_cache_utils.py:941-1000)
        bs = self.block_size
        start = len(self.block_hashes) * bs
        prev = self.block_hashes[-1] if self.block_hashes else None
        while start + bs <= len(self.all_token_ids):
            prev = hash_block_tokens(prev, self.all_token_ids[start:start + bs])
            self.block_hashes.append(prev)
            start += bs


# ---------------------------------------------------------------------------
# block 과 빈 block 목록 (V/v1/core/kv_cache_utils.py:176-505)
# ---------------------------------------------------------------------------
class Block:
    __slots__ = ("block_id", "ref_cnt", "block_hash", "is_null")

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_cnt = 0
        self.block_hash: bytes | None = None   # make_key(hash, group) — 캐시에 올라간 꽉 찬 block 만
        self.is_null = False

    def __repr__(self):
        return f"Block({self.block_id}, ref={self.ref_cnt})"


class FreeQueue:
    """FreeKVCacheBlockQueue 와 같은 순서 (앞 = 먼저 재사용). 이중 연결 목록 대신 OrderedDict."""

    def __init__(self, blocks: list[Block]):
        self.q: OrderedDict[int, Block] = OrderedDict((b.block_id, b) for b in blocks)

    @property
    def num_free_blocks(self) -> int:
        return len(self.q)

    def popleft(self) -> Block:
        return self.q.popitem(last=False)[1]

    def popleft_n(self, n: int) -> list[Block]:
        return [self.q.popitem(last=False)[1] for _ in range(n)]

    def remove(self, block: Block) -> None:
        del self.q[block.block_id]

    def prepend_n(self, blocks: list[Block]) -> None:
        for b in reversed(blocks):          # blocks[0] 가 맨 앞
            self.q[b.block_id] = b
            self.q.move_to_end(b.block_id, last=False)

    def append_n(self, blocks: list[Block]) -> None:
        for b in blocks:
            self.q[b.block_id] = b


# ---------------------------------------------------------------------------
# BlockPool (V/v1/core/block_pool.py)
# ---------------------------------------------------------------------------
class BlockPool:
    def __init__(self, num_blocks: int):
        self.num_gpu_blocks = num_blocks
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_block_queue = FreeQueue(self.blocks)
        # key -> {block_id: Block}; 같은 key 에 여러 block 가능, 조회는 처음 넣은 것 (block_pool.py:35-133)
        self.cached: dict[bytes, dict[int, Block]] = {}
        self.null_block = self.free_block_queue.popleft()      # block 0 (block_pool.py:187)
        self.null_block.is_null = True
        self.num_evictions = 0      # 캐시된 block 을 재사용하려고 해시를 지운 횟수 (통계용)

    def get_cached_block(self, block_hash: bytes, group_ids: list[int]) -> list[Block] | None:
        # block_pool.py:198-224: 모든 그룹에 있어야 적중
        out = []
        for g in group_ids:
            d = self.cached.get(make_key(block_hash, g))
            if not d:
                return None
            out.append(next(iter(d.values())))
        return out

    def cache_full_blocks(self, request: KVRequest, blocks: list[Block], num_cached_blocks: int,
                          num_full_blocks: int, group_id: int, block_mask: list[bool] | None) -> None:
        # block_pool.py:226-301 (이벤트·partial 경로 없음)
        if num_cached_blocks >= num_full_blocks:
            return
        new_full = blocks[num_cached_blocks:num_full_blocks]
        assert block_mask is None or len(block_mask) == len(new_full)
        for i, blk in enumerate(new_full):
            if blk.is_null or (block_mask is not None and not block_mask[i]):
                continue
            key = make_key(request.block_hashes[num_cached_blocks + i], group_id)
            assert blk.block_hash is None, "partial->full 승격은 block 16 = hash 16 에서 안 생김"
            # _insert_block_hash (block_pool.py:626-646)
            d = self.cached.get(key)
            if d is not None and blk.block_id in d:
                continue
            blk.block_hash = key
            if d is None:
                self.cached[key] = {blk.block_id: blk}
            else:
                d[blk.block_id] = blk

    def _maybe_evict_cached_block(self, block: Block) -> None:
        # block_pool.py:729-750, 590-609
        key = block.block_hash
        if key is None:
            return
        d = self.cached.get(key)
        if d is not None and block.block_id in d:
            del d[block.block_id]
            if not d:
                del self.cached[key]
            self.num_evictions += 1
        block.block_hash = None

    def get_new_blocks(self, n: int) -> list[Block]:
        # block_pool.py:666-700: 앞에서 꺼내고, 해시가 있으면 그때 캐시에서 지움
        if n > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {n} free blocks from the pool")
        ret = self.free_block_queue.popleft_n(n)
        for b in ret:
            self._maybe_evict_cached_block(b)
            assert b.ref_cnt == 0
            b.ref_cnt += 1
        return ret

    def touch(self, blocks) -> None:
        # block_pool.py:752-768
        for b in blocks:
            if b.ref_cnt == 0 and not b.is_null:
                self.free_block_queue.remove(b)
            b.ref_cnt += 1

    def free_blocks(self, ordered_blocks) -> None:
        # block_pool.py:774-805: 해시 없는 block 은 앞 (바로 재사용), 해시 있는 block 은 뒤 (LRU)
        first, last = [], []
        for b in ordered_blocks:
            b.ref_cnt -= 1
            if b.ref_cnt == 0 and not b.is_null:
                (first if b.block_hash is None else last).append(b)
        self.free_block_queue.prepend_n(first)
        self.free_block_queue.append_n(last)

    def get_num_free_blocks(self) -> int:
        return self.free_block_queue.num_free_blocks

    def get_usage(self) -> float:
        total = self.num_gpu_blocks - 1     # null block 제외 (block_pool.py:877-888)
        return 1.0 - self.get_num_free_blocks() / total if total else 0.0


# ---------------------------------------------------------------------------
# 그룹별 관리자 (V/v1/core/single_type_kv_cache_manager.py)
# ---------------------------------------------------------------------------
class _GroupManager:
    kind = ""

    def __init__(self, pool: BlockPool, group_id: int, block_size: int,
                 max_admission_blocks: int | None):
        self.pool = pool
        self.group_id = group_id
        self.block_size = block_size
        self.max_admission_blocks_per_request = max_admission_blocks
        self.cache_hit_alignment_tokens = block_size   # hybrid 가 scheduler block (16) 으로 설정
        self.req_to_blocks: defaultdict[str, list[Block]] = defaultdict(list)
        self.num_cached_block: dict[str, int] = {}
        self.use_eagle = False
        self._null = pool.null_block

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return 0

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks,
                                   total_computed_tokens, apply_admission_cap=False) -> int:
        # single_type_kv_cache_manager.py:175-265
        num_required = cdiv(num_tokens, self.block_size)
        if apply_admission_cap and self.max_admission_blocks_per_request is not None:
            num_required = min(num_required, self.max_admission_blocks_per_request)
        num_req_blocks = len(self.req_to_blocks.get(request_id, ()))
        if request_id in self.num_cached_block:
            assert len(new_computed_blocks) == 0
            return max(num_required - num_req_blocks, 0)
        num_skipped_blocks = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
        num_local_computed_blocks = len(new_computed_blocks) + num_req_blocks
        num_new = max(num_required - max(num_skipped_blocks, num_local_computed_blocks), 0)
        skip_new = max(0, num_skipped_blocks - num_req_blocks)
        num_evictable = sum(b.ref_cnt == 0 and not b.is_null for b in new_computed_blocks[skip_new:])
        return num_new + num_evictable

    def add_local_computed_blocks(self, request_id, new_computed_blocks, num_local_computed_tokens):
        # single_type_kv_cache_manager.py:267-324
        req_blocks = self.req_to_blocks[request_id]
        assert len(req_blocks) == 0
        num_skipped_blocks = self.get_num_skipped_tokens(num_local_computed_tokens) // self.block_size
        if num_skipped_blocks > 0:
            new_computed_blocks = new_computed_blocks[num_skipped_blocks:]
        self.pool.touch(new_computed_blocks)
        req_blocks.extend([self._null] * num_skipped_blocks)
        req_blocks.extend(new_computed_blocks)
        self.num_cached_block[request_id] = len(req_blocks)

    def allocate_new_blocks(self, request_id, num_tokens) -> list[Block]:
        # single_type_kv_cache_manager.py:369-409
        req_blocks = self.req_to_blocks[request_id]
        n = cdiv(num_tokens, self.block_size) - len(req_blocks)
        if n <= 0:
            return []
        new = self.pool.get_new_blocks(n)
        req_blocks.extend(new)
        return new

    def reachable_block_mask(self, start_block, end_block, retention_interval, boundaries):
        return None     # full: 모두 캐시

    def cache_blocks(self, request: KVRequest, num_tokens: int, retention_interval, replay_boundaries):
        # single_type_kv_cache_manager.py:476-533
        num_cached = self.num_cached_block.get(request.request_id, 0)
        num_full = num_tokens // self.block_size
        if num_cached >= num_full:
            return
        boundaries = list(replay_boundaries)
        if request.shared_prefix_boundary:
            boundaries.append(request.shared_prefix_boundary)
        mask = self.reachable_block_mask(num_cached, num_full, retention_interval, boundaries)
        self.pool.cache_full_blocks(request, self.req_to_blocks[request.request_id],
                                    num_cached, num_full, self.group_id, mask)
        self.num_cached_block[request.request_id] = num_full

    def free(self, request_id) -> None:
        # single_type_kv_cache_manager.py:562-589: 뒤에서부터 반환
        blocks = self.req_to_blocks.pop(request_id, [])
        self.num_cached_block.pop(request_id, None)
        self.pool.free_blocks(reversed(blocks))

    def remove_skipped_blocks(self, request_id, processed_computed_tokens) -> None:
        # single_type_kv_cache_manager.py:645-710
        num_skipped_tokens = self.get_num_skipped_tokens(processed_computed_tokens)
        if num_skipped_tokens <= 0:
            return
        blocks = self.req_to_blocks[request_id]     # defaultdict: vLLM 과 같이 빈 항목이 생김
        last = min(num_skipped_tokens // self.block_size, len(blocks))
        freed = []
        for i in range(last - 1, -1, -1):           # 뒤에서부터, null 을 만나면 멈춤
            if blocks[i] is self._null:
                break
            freed.append(blocks[i])
            blocks[i] = self._null
        if freed:
            self.pool.free_blocks(freed)


class FullAttentionManager(_GroupManager):
    kind = "full"

    @staticmethod
    def find_longest_cache_hit(block_hashes, max_length, group_ids, pool: BlockPool,
                               block_size, drop_eagle_block, alignment_tokens):
        # single_type_kv_cache_manager.py:733-828 (fine-grained 아님)
        computed = tuple([] for _ in group_ids)
        for h in islice(block_hashes, max_length // block_size):
            cached = pool.get_cached_block(h, group_ids)
            if not cached:
                break
            for c, b in zip(computed, cached):
                c.append(b)
        hit = len(computed[0]) * block_size
        if drop_eagle_block and hit > 0:
            hit -= min(alignment_tokens, block_size)
        hit -= hit % alignment_tokens
        n = cdiv(hit, block_size)
        for c in computed:
            del c[n:]
        return computed, hit


class SlidingWindowManager(_GroupManager):
    kind = "sliding"

    def __init__(self, *args, sliding_window: int, extra_retained_tokens: int = 0, **kw):
        super().__init__(*args, **kw)
        self.sliding_window = sliding_window
        self.extra_retained_tokens = extra_retained_tokens

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        # single_type_kv_cache_manager.py:1135-1170
        return max(0, num_computed_tokens - self.sliding_window + 1 - self.extra_retained_tokens)

    @staticmethod
    def contiguous_blocks_for_hit(window, block_size, use_eagle) -> int:
        return cdiv(window - 1, block_size) + (1 if use_eagle else 0)   # :942-953

    @staticmethod
    def find_longest_cache_hit(block_hashes, max_length, group_ids, pool: BlockPool, block_size,
                               drop_eagle_block, alignment_tokens, sliding_window):
        # single_type_kv_cache_manager.py:956-1051: 오른쪽에서 왼쪽으로, 연속 need 개면 적중
        assert block_size == alignment_tokens
        need = SlidingWindowManager.contiguous_blocks_for_hit(sliding_window, block_size, drop_eagle_block)
        max_num_blocks = max_length // block_size
        computed = tuple([pool.null_block] * max_num_blocks for _ in group_ids)
        run = 0
        found = False
        for i in range(max_num_blocks - 1, -1, -1):
            cached = pool.get_cached_block(block_hashes[i], group_ids)
            if cached:
                for c, b in zip(computed, cached):
                    c[i] = b
                run += 1
                if run >= need:
                    for c in computed:
                        del c[i + run:]
                    found = True
                    break
            else:
                run = 0
        if not found:
            for c in computed:          # 0번부터 이어진 run 만 적중
                del c[run:]
        if drop_eagle_block and computed[0]:
            for c in computed:
                c.pop()
        return computed, len(computed[0]) * block_size

    def reachable_block_mask(self, start_block, end_block, retention_interval, boundaries):
        # single_type_kv_cache_manager.py:1054-1133 (alignment = block = 16, dcp 1)
        alignment = self.cache_hit_alignment_tokens
        bs = self.block_size
        if alignment % bs != 0:
            return None
        need = self.contiguous_blocks_for_hit(self.sliding_window, bs, self.use_eagle)
        shift = 1 if self.use_eagle else 0
        mask = [False] * (end_block - start_block)
        segment = alignment if retention_interval is None else (
            None if retention_interval == 0 else retention_interval)
        if segment is not None:
            per_segment = segment // bs
            if need >= per_segment:
                return None
            for i in range(start_block, end_block):
                if i >= shift and (i - shift) % per_segment >= per_segment - need:
                    mask[i - start_block] = True
        if retention_interval is not None:
            for b in boundaries:
                end = (b // alignment * alignment) // bs + shift
                for j in range(max(start_block, end - need), min(end_block, end)):
                    mask[j - start_block] = True
        return mask


# ---------------------------------------------------------------------------
# KVCacheManager + HybridKVCacheCoordinator (V/v1/core/kv_cache_manager.py, kv_cache_coordinator.py)
# ---------------------------------------------------------------------------
class KVCacheManager:
    # num_blocks 기본값 4734 는 vLLM 재현용 (엔진은 engine.build 가 넘김)
    def __init__(self, num_blocks: int = 4734, max_model_len: int = 8192, block_size: int = 16,
                 sliding_window: int = 1024, num_sliding_groups: int = 5,
                 max_in_flight_tokens: int = 1024, use_eagle: bool = True,
                 eagle_group_ids: tuple[int, ...] | None = None,
                 retention_interval: int | None = 0, num_prefill_lookahead: int = 1,
                 watermark: float = 0.0):
        """기본값 = 우리 설정 (serve31_vllm.sh). max_in_flight_tokens = max_concurrent_batches(2) × 512."""
        self.max_model_len = max_model_len
        self.block_size = block_size                 # = scheduler_block_size = hash_block_size
        self.pool = BlockPool(num_blocks)
        self.retention_interval = retention_interval
        self.num_reprefillable_tokens = max(0, num_prefill_lookahead - 1)   # coordinator.py:117
        self.watermark_blocks = int(watermark * num_blocks)                 # kv_cache_manager.py:207-208
        # 관리자 (그룹 순서: sliding 0..4, full 5)
        # sliding 입장 상한 = cdiv(min(window-1+extra+in_flight, max_len), 16) + 1 = 129
        # (kv_cache_interface.py:859-883, single_type_kv_cache_manager.py:2618-2629)
        cap = cdiv(min(sliding_window - 1 + 0 + max_in_flight_tokens, max_model_len), block_size) + 1
        self.managers: list[_GroupManager] = [
            SlidingWindowManager(self.pool, g, block_size, cap, sliding_window=sliding_window)
            for g in range(num_sliding_groups)
        ]
        self.managers.append(FullAttentionManager(self.pool, num_sliding_groups, block_size, None))
        n = len(self.managers)
        # eagle 그룹: MTP 는 마지막 층(59, full) 의 그룹만 (kv_cache_utils.py:2029-2084);
        # 표시된 그룹이 없으면 전부 (coordinator.py:127-133)
        if eagle_group_ids is None:
            eagle_group_ids = (num_sliding_groups,) if use_eagle else ()
        self.eagle_group_ids = set(eagle_group_ids)
        if use_eagle and not self.eagle_group_ids:
            self.eagle_group_ids = set(range(n))
        # spec 같은 그룹끼리 묶고 full 먼저 (coordinator.py:708-765)
        sliding_ids = list(range(num_sliding_groups))
        full_ids = [num_sliding_groups]
        self.attention_groups = [
            ("full", full_ids, any(g in self.eagle_group_ids for g in full_ids)),
            ("sliding", sliding_ids, any(g in self.eagle_group_ids for g in sliding_ids)),
        ]
        for _, gids, eag in self.attention_groups:
            for g in gids:
                self.managers[g].use_eagle = eag
        self.sliding_window = sliding_window
        self.empty_blocks: tuple = tuple(() for _ in range(n))     # 하나뿐인 "빈" 객체 (identity 로 비교)
        # 통계 (PrefixCacheStats.record 와 같은 뜻, V/v1/metrics/stats.py:138-155)
        self.stats = dict(requests=0, queries=0, hits=0,
                          preempted_requests=0, preempted_queries=0, preempted_hits=0)

    # ---- 조회 ----
    @property
    def usage(self) -> float:
        return self.pool.get_usage()

    @property
    def num_free_blocks(self) -> int:
        return self.pool.get_num_free_blocks()

    def get_block_ids(self, request_id: str) -> list[list[int]]:
        """그룹별 block table (old 배치 6개, packed 배치 11개). 창 밖으로 버린 sliding block 은 0 (null)."""
        return [[b.block_id for b in (m.req_to_blocks.get(request_id) or [])] for m in self.managers]

    @staticmethod
    def block_ids(blocks) -> list[list[int]]:
        return [[b.block_id for b in g] for g in blocks]

    def record_prefix_cache_stats(self, request: KVRequest, num_hits: int) -> None:
        s = self.stats
        if request.num_preemptions > 0:
            s["preempted_requests"] += 1
            s["preempted_queries"] += request.num_tokens
            s["preempted_hits"] += num_hits
        else:
            s["requests"] += 1
            s["queries"] += request.num_tokens
            s["hits"] += num_hits

    # ---- prefix 적중 ----
    def get_computed_blocks(self, request: KVRequest):
        """반환 (그룹별 적중 block, 적중 토큰 수, shared_prefix_boundary). kv_cache_manager.py:264-321."""
        blocks, hit, uncached = self._find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        boundary = hit + uncached if uncached else 0
        return (blocks if any(blocks) else self.empty_blocks), hit, boundary

    def _find_longest_cache_hit(self, block_hashes, max_cache_hit_length):
        # kv_cache_coordinator.py:796-931 (fixed-point; full 1 + sliding 1 = simple hybrid)
        n = len(self.managers)
        bs = self.block_size
        hit_length = max_cache_hit_length
        longest = 0
        hit_blocks: list = [None] * n
        hit_len_by_group = [0] * n
        is_simple_hybrid = len(self.attention_groups) == 2 and self.attention_groups[0][0] == "full"
        eagle_verified: set[int] = set()
        while True:
            curr = hit_length
            for idx, (kind, gids, use_eagle) in enumerate(self.attention_groups):
                g0 = gids[0]
                if kind == "full" and hit_blocks[g0] is not None:
                    curr = min(curr, hit_len_by_group[g0])
                    continue
                drop = use_eagle and idx not in eagle_verified
                max_len = curr
                if drop:
                    max_len = min(curr + bs, len(block_hashes) * bs)     # eagle_proof_margin = block
                if kind == "full":
                    blks, new_hit = FullAttentionManager.find_longest_cache_hit(
                        block_hashes, max_len, gids, self.pool, bs, drop, bs)
                else:
                    blks, new_hit = SlidingWindowManager.find_longest_cache_hit(
                        block_hashes, max_len, gids, self.pool, bs, drop, bs, self.sliding_window)
                if drop:
                    eagle_verified.add(idx)
                elif new_hit < curr:
                    eagle_verified.clear()
                curr = new_hit
                for g, b in zip(gids, blks):
                    hit_blocks[g] = b
                    hit_len_by_group[g] = new_hit
                longest = max(longest, curr)
            if curr >= hit_length:
                break
            hit_length = curr
            if is_simple_hybrid:
                break
        for kind, gids, _ in self.attention_groups:
            if kind != "full":
                continue
            nb = cdiv(hit_length, bs)
            for g in gids:
                if hit_blocks[g] is not None:
                    del hit_blocks[g][nb:]
                    hit_len_by_group[g] = hit_length
        return tuple(b if b is not None else [] for b in hit_blocks), hit_length, longest - hit_length

    # ---- 할당 ----
    def _get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks,
                                    total_computed_tokens, apply_admission_cap=False) -> int:
        # kv_cache_coordinator.py:190-259
        return sum(m.get_num_blocks_to_allocate(request_id, num_tokens, new_computed_blocks[i],
                                                total_computed_tokens, apply_admission_cap)
                   for i, m in enumerate(self.managers))

    def allocate_slots(self, request: KVRequest, num_new_tokens: int, num_new_computed_tokens: int = 0,
                       new_computed_blocks=None, num_lookahead_tokens: int = 0,
                       full_sequence_must_fit: bool = False, has_scheduled_reqs: bool = True):
        """kv_cache_manager.py:371-618. 새 block (그룹별 목록) 또는 None (자리 없음).
        num_in_flight 는 request.num_in_flight_tokens 를 읽음 (sliding 해제 기준 = 처리 끝난 토큰)."""
        if num_new_tokens == 0 and num_new_computed_tokens == 0:
            raise ValueError("num_new_tokens must be greater than 0 when there are no "
                             "computed tokens to adopt")
        new_list = new_computed_blocks if new_computed_blocks is not None else self.empty_blocks
        num_local_computed = request.num_computed_tokens + num_new_computed_tokens
        total_computed = min(num_local_computed, self.max_model_len)
        watermark = 0
        if has_scheduled_reqs and request.status in (WAITING, PREEMPTED):
            watermark = self.watermark_blocks

        if full_sequence_must_fit:
            # 입장 관문: 프롬프트 전체 (sliding 은 129 상한) 가 들어갈 빈 block 이 있어야 (:522-539)
            full_n = min(request.num_tokens, self.max_model_len)
            need = self._get_num_blocks_to_allocate(request.request_id, full_n, new_list,
                                                    total_computed, apply_admission_cap=True)
            if need + watermark > self.pool.get_num_free_blocks():
                return None

        num_tokens_main = total_computed + num_new_tokens
        num_need_slot = min(num_tokens_main + num_lookahead_tokens, self.max_model_len)

        # 창 밖 sliding block 해제 — 할당 실패해도 먼저 (:546-559)
        processed = max(0, total_computed - request.num_in_flight_tokens)
        for m in self.managers:
            m.remove_skipped_blocks(request.request_id, processed)

        need = self._get_num_blocks_to_allocate(request.request_id, num_need_slot, new_list,
                                                num_local_computed)
        if need + watermark > self.pool.get_num_free_blocks():
            return None

        if new_list is not self.empty_blocks:
            # allocate_new_computed_blocks (coordinator.py:261-309): 모든 그룹 touch 먼저
            if any(request.request_id in m.num_cached_block for m in self.managers):
                assert all(len(b) == 0 for b in new_list)
            else:
                for i, m in enumerate(self.managers):
                    m.add_local_computed_blocks(request.request_id, new_list[i], num_local_computed)

        new_blocks = tuple(m.allocate_new_blocks(request.request_id, num_need_slot)
                           for m in self.managers)
        # 확정 토큰만 캐시 (추측 토큰 제외) (:607-616)
        self.cache_blocks(request, min(total_computed + num_new_tokens, request.num_tokens))
        return new_blocks

    def _replay_boundaries(self, num_prompt_tokens: int) -> tuple[int, ...]:
        # kv_cache_coordinator.py:65-86
        if not self.eagle_group_ids:
            return (num_prompt_tokens - 1,)
        b = self.block_size
        resend = (num_prompt_tokens - 1) // b * b
        ext = num_prompt_tokens // b * b
        return tuple(sorted({max(resend - b, 0), max(ext - b, 0)}))

    def cache_blocks(self, request: KVRequest, num_computed_tokens: int) -> None:
        """kv_cache_coordinator.py:354-377 + hybrid get_num_cacheable_tokens (:779-794)."""
        bounds = self._replay_boundaries(request.num_prompt_tokens)
        bs = self.block_size
        for m in self.managers:
            aligned = num_computed_tokens // bs * bs
            n = aligned
            if m.use_eagle and aligned > 0:
                fin = max(0, num_computed_tokens - self.num_reprefillable_tokens)
                n = min(fin, fin // bs * bs + m.block_size)
            m.cache_blocks(request, n, self.retention_interval, bounds)

    def free(self, request: KVRequest) -> None:
        # coordinator.py:400-408: 그룹 순서대로, 각 그룹은 뒤에서부터
        for m in self.managers:
            m.free(request.request_id)
