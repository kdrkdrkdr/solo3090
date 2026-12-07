# nano-vllm 읽기 노트 + solo3090 이식 계획

- 원본: https://github.com/GeeeekExplorer/nano-vllm , 클론 `third_party/nano-vllm`
- 커밋: `bb823b3e06983d71485a8e1f23715ebd87d98ef8` (2026-04-26), 패키지 버전 0.2.0
- 라이선스: MIT (`third_party/nano-vllm/LICENSE`, Copyright (c) 2025 Xingkai Yu). 코드를 가져오면 파일 머리에 출처·저작권 표시를 남길 것.
- 규모: 파이썬 약 1,450줄. 엔진 핵심은 `nanovllm/engine/` 4개 파일 (약 540줄).
- 아래 `파일:줄` 은 모두 `third_party/nano-vllm/nanovllm/` 기준.

---

## 1. Sequence (`engine/sequence.py`)
- 상태 3개: WAITING / RUNNING / FINISHED (`sequence.py:8-11`). 선점된 요청은 다시 WAITING.
- 필드 (`sequence.py:18-31`): `token_ids` (프롬프트+생성 전부), `num_prompt_tokens`, `num_cached_tokens` (KV 가 이미 계산된 토큰 수), `num_scheduled_tokens` (이번 단계에 계산할 수), `block_table`, `is_prefill`, temperature/max_tokens/ignore_eos.
- 블록 단위 보기: `num_blocks`, `last_block_num_tokens`, `block(i)` (`sequence.py:55-65`).
- `__getstate__/__setstate__` (`:72-83`): TP 자식 프로세스로 보낼 때 디코드 단계면 마지막 토큰만 보냄 (TP 전용 최적화, 우리는 불필요).
- 요청 dict 를 쓰는 우리 코드와 달리 "계산 끝난 토큰 수"(num_cached_tokens) 하나로 프리필 조각·prefix 캐시·디코드를 같은 식으로 다룸 → 이 점이 가장 쓸 만함.

## 2. BlockManager (`engine/block_manager.py`)
- 블록 크기: 기본 256, 256 의 배수만 허용 (`config.py:17,22`; flash-attn paged KV 제약). 우리 커널은 16.
- `Block`: block_id, ref_count, hash, token_ids (`:8-23`). token_ids 를 들고 있어 해시 충돌 시 내용 비교로 막음 (`:66`).
- 해시: xxhash64 사슬. `compute_hash(token_ids, prefix)` = xxh64(직전 블록 해시 8바이트 + 이 블록 토큰) (`:35-41`). O(블록 수). 꽉 찬 블록만 해시.
- 상태: `free_block_ids` deque, `used_block_ids` set, `hash_to_block_id` dict (`:28-33`). ref 0 이 된 캐시 블록도 free 큐에 들어가지만 해시는 남아 있어서, 재할당되기 전까지는 다시 찾을 수 있음 (`_allocate_block` 이 재사용 시점에 해시를 지움, `:43-51`). 즉 LRU 를 따로 두지 않고 free 큐 순서가 곧 회수 순서.
- `can_allocate(seq)` (`:58-73`): 마지막 블록을 뺀 앞 블록들을 사슬 해시로 찾아 캐시 적중 블록 수 반환, 빈 블록이 모자라면 -1. 마지막 블록은 캐시 대상 아님 → 최소 1 토큰은 계산 (마지막 hidden 필요).
- `allocate(seq, n_cached)` (`:75-92`): 적중 블록은 ref+1 (free 큐에 있었으면 꺼냄), 나머지는 새 블록. `num_cached_tokens = n_cached * block_size`.
- `deallocate` (`:94-101`): 뒤에서부터 ref-1, 0 이면 free 큐 끝으로.
- `can_append / may_append` (`:103-108`): 디코드 1 토큰 기준. `len(seq) % block_size == 1` 일 때만 새 블록 1개 필요. (한 단계 1 토큰 가정 — MTP 4 토큰이면 고쳐야 함.)
- `hash_blocks(seq)` (`:110-120`): 이번 단계에서 꽉 찬 블록을 해시 등록. scheduler.postprocess 에서 **디코드 중에도** 호출 → 생성한 답도 캐시됨 (다음 턴 대화 프롬프트에 그대로 적중). 우리 PrefixPool 은 프롬프트 블록만 등록.

## 3. Scheduler (`engine/scheduler.py`)
- 큐: `waiting`, `running` deque (`:16-17`). 한도: `max_num_seqs` (기본 512), `max_num_batched_tokens` (기본 16384) (`config.py:9-10`).
- `schedule()`:
  - 프리필 먼저 (`:30-52`): waiting 앞에서부터 블록 할당·토큰 예산 채움. 예산을 넘는 요청은 **배치의 첫 요청일 때만** 잘라서 조각 프리필 (`:42`). 프롬프트를 다 계산하면 RUNNING 으로.
  - 프리필이 하나라도 있으면 그 단계는 **프리필만** (`:54-55`) — 디코드와 섞지 않음.
  - 디코드 (`:58-73`): running 에서 하나씩, 블록이 모자라면 running 의 맨 뒤(가장 늦은) 요청을 선점, 자기밖에 없으면 자기 선점 (`:60-65`).
- `preempt` (`:75-79`): 블록 전부 반납, waiting 맨 앞으로 (recompute 방식, swap 없음). 다시 들어올 때 prefix 캐시로 상당 부분 복구.
- `postprocess` (`:81-92`): hash_blocks → num_cached_tokens 갱신 → 프리필 조각 중간이면 토큰 버림 → eos/max_tokens 이면 FINISHED + 반납.

## 4. ModelRunner (`engine/model_runner.py`)
- 초기화 순서 (`:26-39`): `dist.init_process_group("nccl", ...)` → 모델 생성·로드 → warmup → KV 할당 → CUDA graph 녹화.
- warmup (`:91-101`): `max_num_batched_tokens` 크기의 가짜 프리필 한 번 → 활성값 최대 메모리(peak) 측정.
- KV 크기 결정 (`:103-121`): `total*gpu_memory_utilization - used - peak + current` 를 블록 바이트로 나눔. KV 텐서 하나 `(2, 층, 블록, block_size, kv헤드, head_dim)` 를 만들고 각 Attention 모듈의 `k_cache/v_cache` 에 층별 view 를 꽂음.
- 프리필 입력 (`:129-170`): 요청마다 `[num_cached_tokens, +num_scheduled_tokens)` 구간의 ids/positions, `cu_seqlens_q/k` (k 는 캐시 포함 길이), slot_mapping (블록표로 계산, 블록 경계 처리 `:151-161`). 캐시 적중이 있을 때만 block_tables 를 넘김 (`:162-163`).
- 디코드 입력 (`:172-188`): 요청마다 마지막 토큰 1개, position = len-1, `context_lens`, slot = 마지막 블록의 마지막 칸, block_tables (-1 채움, `:123-127`).
- context: 전역 `Context` dataclass (`utils/context.py:5-27`) 에 넣고, Attention 이 `get_context()` 로 읽음 → forward 인자에 메타데이터를 안 끌고 다님.
- 실행 (`:195-212`): 프리필·eager·bs>512 는 그냥 실행. 디코드는 bs 이상인 가장 작은 graph 선택, 정적 버퍼에 복사 (slot_mapping 은 -1 로 채워 패딩 칸 KV 쓰기 생략 `attention.py:23`, context_lens 0), `graph.replay()`, logits 는 graph 밖에서 계산 (`:212`).
- graph 녹화 (`:222-257`): bs 목록 `[1,2,4,8,16,32,...,max]` (`:234`), 큰 것부터 녹화하고 graph pool 공유 (`:238-246`). 녹화 전에 같은 입력으로 1회 warmup (`:241`). 정적 버퍼: input_ids, positions, slot_mapping, context_lens, block_tables(max_model_len 기준 열 수), outputs (`:228-233`).
- `run` (`:214-220`): prepare → sample 온도 → run_model → sampler → `.tolist()` (여기서 동기화).

## 5. Attention / Sampler / LLMEngine
- Attention (`layers/attention.py`): Triton `store_kvcache` (`:10-40`, slot -1 이면 건너뜀) + flash-attn `flash_attn_varlen_func` (프리필, prefix 캐시 시 paged) / `flash_attn_with_kvcache` (디코드) (`:59-75`). 슬라이딩 창 인자 없음.
- logits: 프리필이면 `cu_seqlens_q[1:]-1` 위치만 뽑아 lm_head (`layers/embed_head.py:59-60`).
- Sampler (`layers/sampler.py:7-12`): `@torch.compile`, 온도 나눔 → softmax → 지수분포로 나눈 argmax (Gumbel-max 와 같은 샘플링). greedy 불가 (`sampling_params.py:11`). top-k/top-p 없음.
- LLMEngine (`engine/llm_engine.py`): TP>1 이면 `mp.get_context("spawn")` 로 자식 ModelRunner (`:24-30`). `step()` = schedule → run → postprocess (`:49-55`). `generate()` 는 오프라인 일괄 (`:60-90`); 서버·스트리밍·요청 취소 없음.

## 6. nano-vllm 에 **없는** 것
- 프리필과 디코드를 한 단계에 섞는 chunked prefill 없음 (프리필 단계 우선, 조각은 첫 요청만, `scheduler.py:42,54`). → 긴 프롬프트가 들어오면 그동안 모든 디코드가 멈춤.
- 추측 디코딩 (MTP/EAGLE, 요청당 여러 query 토큰, 수락/거절, KV 되돌리기) 없음. `may_append` 는 1 토큰 가정.
- 슬라이딩 창 / hybrid KV (층 종류별 블록표, 창 밖 블록 반납) 없음. 모든 층이 같은 블록표·전체 길이 KV.
- 프리필·섞인 단계용 piecewise CUDA graph 없음 (프리필은 항상 eager). torch.compile 은 sampler 와 일부 layer 에만.
- 비동기 스케줄링 (CPU 준비와 GPU 실행 겹치기) 없음 — `run` 끝의 `.tolist()` 에서 매 단계 동기화.
- 양자화 KV / 양자화 가중치, top-k/top-p, logprobs, stop 문자열, 스트리밍, 요청 취소, 우선순위, swap 선점 없음.

## 7. 윈도우에서 깨지는 의존성
- `flash-attn` (`attention.py:6`): 윈도우 휠 사실상 없음. → 우리 `borrowed.attention` (int4 unified attention) 로 대체.
- NCCL: `dist.init_process_group("nccl", "tcp://localhost:2333")` (`model_runner.py:26`), `dist.get_rank/world_size/all_reduce/gather` (`layers/linear.py:23-24,155`, `layers/embed_head.py:17-18,41,64`, `models/qwen3.py:29`). 윈도우 torch 는 NCCL 없음 → 1 GPU 이므로 dist 호출 전부 제거.
- TP 용 `multiprocessing.shared_memory.SharedMemory` + spawn 프로세스 + Event (`model_runner.py:41-83`, `llm_engine.py:24-30`): 1 GPU 에서는 통째로 삭제.
- `xxhash`: vllm env 에 설치 안 됨 (확인함). 설치 대신 `hashlib.blake2b(digest_size=8)` 또는 우리 `hash(tuple)` 유지로 대체.
- Triton (`store_kvcache`, `torch.compile`): env 에 triton 있음 (윈도우판). 다만 우리는 KV 쓰기를 `borrowed.kv_write` 로 하므로 store_kvcache 불필요.
- pin_memory / non_blocking / CUDA graph 자체는 윈도우에서 동작 (우리 엔진이 이미 사용 중).

---

## 8. 우리 엔진과 비교 (solo3090/*.py, 읽기만 함)

| 항목 | nano-vllm | solo3090 지금 |
|---|---|---|
| 블록 크기 | 256 | 16 (int4 커널 `borrowed.kv_write/attention`) |
| KV 배치 | 한 텐서, 층별 view | 층마다 uint8 텐서, sliding=[K\|ks\|V\|vs], global=분리 배치 (`model.py:121-149`) |
| KV 크기 | warmup peak 로 자동 계산 | 고정 `--kv-blocks 850` (`server.py:42`) |
| prefix 해시 | xxhash 사슬 O(n), 내용 비교, 생성 토큰도 등록 | `hash(tuple(ids[:k]))` O(n²/bs) (`scheduler.py:86-88`), 내용 비교 없음, 프롬프트 블록만 등록 (`:276-278`) |
| 캐시 회수 | free 큐 순서 (해시는 재할당 때 지움) | 별도 LRU OrderedDict (`scheduler.py:22,27-36`) |
| 스케줄 | 프리필 단계 / 디코드 단계 분리 | 이미 vLLM 식 섞인 단계: 예산 512 = 16×4 디코드 + 프리필 조각 448 (`scheduler.py:63-73,216-282`) |
| 디코드 graph | bs 별 여러 개, 활성 요청만 압축 | B=16 고정 graph 1개, 빈 슬롯은 0번 블록에서 계산 후 버림 (`engine.py:72-123`) |
| 섞인 단계 | (없음) | eager 전체 (`scheduler.py:253`) |
| 요청 상태 | Sequence 객체 | dict (`"ids","done","out","resume","phase"` …) |
| 추측 | 없음 | MTP 3 추측 + 검증 4 토큰, graph 안에서 수락 판정 (`engine.py:85-104`) |
| 슬라이딩 창 KV | 없음 | 커널이 창 마스크만 적용, 블록은 전체 길이 보관 |

KV 크기 메모: sliding 층 토큰당 16헤드×264B(int4 K+V+스케일) = 4,224B × 50층 ≈ 211KB, global 4헤드×520B = 2,080B × 10층 ≈ 21KB. **KV 의 약 91% 가 창 1024 인 sliding 층** — 긴 문맥에서 가장 큰 낭비.

## 9. 이식 계획 (엔진은 파이썬 유지)

### 9.1 거의 그대로 가져올 것
1. **Sequence** (`sequence.py`) — 요청 dict 대신 사용. 바꿀 점:
   - `__getstate__/__setstate__`, `counter` 이외 TP 관련 제거. temperature 는 지금 무시 (greedy 전용).
   - 필드 추가: `slot` (graph 슬롯 번호), `num_committed` (확정 토큰 수; KV 는 그보다 앞서 Q 칸까지 써짐), `eos` 집합, 서버용 `event`, 통계(accepted/steps).
   - `num_cached_tokens` 의 뜻을 "확정되고 KV 가 맞는 토큰 수" 로 고정. 추측으로 쓴 P..P+3 칸 중 거절분은 다음 검증 때 덮어쓰므로 별도 되돌리기 불필요 (지금 엔진과 같음).
   - 선점 재개: nano 처럼 `token_ids` 에 생성 토큰이 이미 있으므로 우리 `"resume"` 덧붙이기 (`scheduler.py:121,169`) 가 필요 없어짐.
2. **BlockManager** (`block_manager.py`) — `PrefixPool` + `BlockPool` 을 대체. 바꿀 점:
   - block_size 16, 256 배수 assert 제거. **0번 블록 예비** 유지 (빈 슬롯·패딩용): free 큐를 `range(1, n)` 로.
   - 해시: xxhash 대신 `hashlib.blake2b(prev_hash.to_bytes(8) + array('i', ids).tobytes(), digest_size=8)` (설치 없이). 사슬 + token_ids 비교 그대로.
   - `can_append/may_append` 를 `ensure(seq, upto_tokens)` 로 일반화: 디코드 한 단계에 위치 P..P+Q-1 (Q=4) 를 쓰므로 `ceil((num_committed + Q + 1)/16)` 블록까지 확보 (지금 `_grow_blocks` 식 `scheduler.py:182-183` 과 같음). 반환은 필요한 새 블록 수.
   - `hash_blocks` 는 **확정 토큰 기준**으로만 (추측 칸이 들어간 블록은 다음 단계까지 등록 보류). 생성 토큰도 등록 → 같은 대화 다음 턴에 적중.
   - free 큐 순서 = 회수 순서 방식 채택 (LRU dict 제거).
3. **prepare 함수 구조** (`model_runner.py:129-188`) — 프리필 조각 slot_mapping 계산 (`:151-161`) 은 그대로 쓸 만함. 단 지금 우리처럼 GPU 에서 gather 로 계산해도 됨 (`engine.py:72-83`). 섞인 단계 준비 코드를 nano 식 루프로 정리하고 `cu_seqlens_q`, `seqused_k`(=nano 의 cu_seqlens_k 대신 길이 배열), `block_table` 을 넘김. Context 전역 (`utils/context.py`) 은 선택 — 우리 forward 는 인자 8개로 이미 명시적이라 필수 아님.
4. **KV 크기 자동 결정** (`model_runner.py:91-114`): 최대 섞인 단계(512 토큰) eager 1회 → peak 측정 → 블록 수 계산. 블록 바이트 = Σ층 `nkv × 16 × content` = 16×(50×4,224 + 10×2,080) ≈ 3.7MB. 주의: 다른 프로세스가 GPU 를 쓰고 있으면 `mem_get_info` 가 작게 나오므로 `--kv-blocks` 수동 지정도 남길 것. graph 녹화 메모리는 nano 처럼 KV 할당 **뒤에** 녹화하므로 여유분(수백 MB)을 utilization 에서 빼 둘 것.
5. **graph 녹화 방식** (`model_runner.py:222-257`): bs 버킷 + 큰 것부터 + pool 공유 + 패딩 칸 slot -1. 우리 적용안:
   - 슬롯 16 고정은 유지하되 버킷 `{1,2,4,8,16}` 활성 슬롯 수별로 graph 5개 녹화 (pool 공유). 활성 슬롯을 앞쪽으로 압축할 필요가 있음 → `last_tok/base/drafts` 를 슬롯 인덱스 배열로 gather/scatter 하거나, 요청 배정 시 낮은 번호 슬롯부터 채우고 끝난 슬롯 자리에 맨 뒤 슬롯을 옮기는 "압축" 을 스케줄러가 함 (상태 텐서 행 복사 몇 개).
   - 효과는 동시 요청이 적을 때 MTP 추측 3단계·lm_head(262k 어휘 × 64행)·어텐션 계산 절감. Marlin 은 메모리 대역 한계라 64→4 행이 크게 빨라지지 않으므로 **Nsight 로 bs=1·4 일 때 낭비를 먼저 재고** 결정 (feedback-nsight-profiling).
   - `int4ops.reshape_and_cache_int4` 가 slot -1 을 건너뛰는지 확인 필요. 아니면 지금처럼 0번 예비 블록에 씀.
6. **Scheduler 의 선점 규칙** (`scheduler.py:58-65,75-79`): running 맨 뒤를 빼고 waiting 맨 앞으로 (recompute). 지금 우리 규칙과 같으므로 코드만 Sequence 기반으로 정리.

### 9.2 가져오지 말 것
- nano Scheduler 의 `schedule()` 본체: 프리필/디코드 분리 방식이라 우리 섞인 단계보다 퇴보. **우리 섞인 단계 구조(예산 = B×Q + 프리필 조각) 유지**, Sequence/BlockManager 위로 옮기기만.
- Sampler (`torch.compile`, greedy 금지): 우리는 greedy + graph 안 argmax. 샘플링이 필요해지면 MTP 용 rejection sampling 이 필요하므로 vLLM `rejection_sampler` 를 참고.
- LLMEngine 의 TP/멀티프로세스, `dist`, SharedMemory, flash-attn Attention, Qwen3 모델/병렬 Linear 전부.

### 9.3 vLLM 에서 가져와야 할 것
1. **piecewise CUDA graph (섞인 단계)** — 지금 섞인 단계는 eager 전체 (`scheduler.py:253`), 프리필이 이어지는 동안 디코드 속도가 크게 떨어짐. vLLM 은 torch.compile 로 그래프를 어텐션 op 에서 잘라 나머지 조각을 토큰 수 버킷별로 녹화 (`vllm/compilation/` piecewise backend, `CUDAGraphMode.FULL_AND_PIECEWISE`: 디코드만=full graph, 섞임=piecewise). 파이썬 유지 + torch.compile 회피 안:
   - 층마다 조각 A = (이전 층 o_proj 이후 ~ 이번 층 norm·qkv·q/k/v norm·RoPE), 어텐션 = `kv_write + attention` (eager, 가변 길이 메타데이터), 조각 B 는 다음 층 A 와 합침 → 층당 graph 1개, 61개 × 토큰 버킷 (예: 128, 192, 256, 320, 384, 448, 512 — 디코드 64 + 프리필 조각을 버킷으로 패딩).
   - 정적 입력/출력 버퍼는 최대 버킷 크기로 하나씩, 버킷마다 앞부분 view 사용. 메모리 pool 공유. 패딩 토큰은 slot 0번 예비 블록, 어텐션의 cu_q 에서 제외.
   - 녹화 메모리·시간을 먼저 측정 (61×버킷 수). 효과가 작으면 버킷 수를 줄임.
   - 섞인 단계 뒤의 `decode_tail` (수락 판정 + MTP 3단계) 은 디코드 64행 고정이라 따로 full graph 로 녹화 가능 (프리필 끝난 요청의 첫 추측은 eager 유지).
2. **hybrid KV (sliding 층 블록 반납)** — vLLM `v1/core/kv_cache_manager` 의 `HybridKVCacheCoordinator` / `SlidingWindowManager`: 층 종류별 KV 그룹, 그룹별 블록표, sliding 그룹은 창(1024) 밖 블록을 반납·null 블록으로 치환. 우리 경우 KV 의 91% 가 sliding 이라 긴 문맥 동시 처리량이 크게 늘어남. 필요한 변경: block_table 2개 (sliding/global), 블록 풀 2개 (블록 바이트가 다르므로 별도 텐서), `B.attention` 호출 시 층 종류별 표 전달, MTP drafter 도 층 58(sliding)·59(global) 표 구분 (`mtp.py:88`). prefix 캐시는 sliding 그룹에서 "끝에서 창 길이만큼 연속 적중" 규칙이 필요 (vLLM `SlidingWindowManager.find_longest_cache_hit`). 규모가 크므로 9.1 정리 후 별도 단계.
3. **MTP 와 스케줄러의 블록 계산 / 추측 칸 처리** — vLLM 의 `num_lookahead_tokens` 개념 (블록 확보 시 추측 토큰만큼 미리) 과 rejection sampler. greedy 에서는 지금 방식으로 충분, 샘플링 도입 시에만.
4. (선택) 비동기 스케줄링: vLLM `async_scheduling` 처럼 다음 단계 CPU 준비를 GPU graph 재생과 겹치기. 지금 `_apply_decode_results` 에서 매 단계 동기화 (`scheduler.py:199-202`). Nsight 로 CPU 공백이 확인되면.

### 9.4 순서 제안
1. `Sequence` + `BlockManager` (blake2b 사슬 해시, Q 칸 확보, 확정 토큰 기준 해시 등록, 생성 토큰 캐시) 로 `scheduler.py` 내부 교체. 출력이 지금과 토큰 단위로 같은지 golden/동시 요청 테스트로 확인.
2. KV 크기 자동 결정 (+ 수동 지정 유지).
3. Nsight 로 (a) 섞인 단계 비중·시간, (b) 저동시성 B=16 graph 낭비 측정 → piecewise graph 와 bs 버킷 중 효과 큰 것부터.
4. hybrid KV (긴 문맥/동시성 목표가 확정되면).
