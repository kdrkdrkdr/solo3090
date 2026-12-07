# vLLM 0.32 (Windows, 로컬 패치판) 이 Gemma 4 31B 를 돌리는 방식 — 복제용 참고

대상: `serve31_vllm.sh` 설정 (max-model-len 8192, max-num-seqs 16, max-num-batched-tokens 512,
KV int4_per_token_head, kv-cache-memory 3.2e9, prefix caching, TRITON_ATTN, MTP 3토큰, FULL_AND_PIECEWISE, async, V2 runner).
코드 경로 기준: `V = <vllm 설치 경로>/site-packages/vllm`. 설치된 (패치된) 파일을 읽음.
로그 근거: `work/vllm31_small.log` 15299~15309 줄. GPU 는 쓰지 않고 코드·로그만 읽음.

---

## 1. KV 캐시

### 1.1 층별 spec 과 page 크기
- int4_per_token_head 는 Triton 백엔드가 page 내용을 정함: 헤드마다 토큰당 `(hs_k/2 + hs_v/2) 바이트 + fp32 scale 2개`
  (`V/v1/attention/backends/triton_attn.py:284-295` `customize_spec`). page = `num_kv_heads × block_size(16) × content`
  (`V/v1/kv_cache_interface.py:543-561`).
  - sliding 층 (16 KV 헤드, hd 256): 16 × 16 × (128+128+8) = **67,584 B**
  - full 층 (4 KV 헤드, hd 512, k_eq_v 이지만 K 를 K·V 두 칸에 모두 저장 — `V/model_executor/models/gemma4.py:90-118, 421, 536`): 4 × 16 × (256+256+8) = **33,280 B**
- 보조 모델(4층)은 KV 가 없음: 모든 층이 본 모델의 "마지막 비공유 층" (sliding → 층 58, full → 층 59) KV 를 그대로 읽음
  (`V/v1/worker/gpu/spec_decode/gemma4/speculator.py:101-170`, config `num_kv_shared_layers=4`). 그래서 KV spec 에 안 들어감.

### 1.2 그룹 만들기 (6개, 전부 block 16)
- 로그 `Using LBNHC KV cache layout` = 층 바깥쪽 배치 → `_get_packed_kv_cache_groups` 는 None (`kv_cache_utils.py:1875-1878`, block-outermost 아님).
- `unify_kv_cache_spec_page_size` (`V/v1/core/kv_cache_utils.py:1292-1354`): 최대 page 67,584 가 33,280 의 정수배가 아니므로
  full 층은 block 을 키우지 않고 **page 를 67,584 로 패딩** (`page_size_padded`, 1343-1344). → full 층 page 의 약 51% 는 빈 바이트.
- `_get_kv_cache_groups_uniform_page_size` (1362-1502): sliding 50층, full 10층 → group_size = min = 10 (1468),
  sliding 은 `layers[i::5]` 로 5그룹 (1501), full 1그룹 → **6그룹 × 10층**. 로그 `kv cache group sizes (16,16,16,16,16,16)`, `lcm 16` (853-854).
- hash/scheduler block = 16 (`resolve_kv_cache_block_sizes`, 804-907).

### 1.3 3,200,000,000 B → "33,518 tokens" 계산
- 메모리 풀은 하나, 6그룹이 같은 바이트를 겹쳐 씀 (aliasing). block ID 하나 = 한 그룹의 10층 × 16토큰
  (`kv_cache_utils.py:1588-1687`, `V/v1/worker/utils.py:564-625` "Cache groups overlay each other").
- bytes_per_block = max(그룹별 층 page 합) = 10 × 67,584 = **675,840** (`_get_kv_cache_bytes_per_block`, 1520-1530).
- num_blocks = 3,200,000,000 // 675,840 = **4,734** (1627). (0번은 null block, `block_pool.py:187`)
- 요청 하나가 max_model_len 에서 쓰는 block (`get_max_concurrency_for_kv_cache_config`, 1195-1227):
  - full 그룹: cdiv(8192, 16) = 512 (`FullAttentionSpec.max_memory_usage_bytes`, `kv_cache_interface.py:602-608`)
  - sliding 그룹: `min(window-1 + extra_retained + max_in_flight_tokens, max_len)` 토큰 → cdiv(·,16)+1 (`kv_cache_interface.py:860-897`)
    - max_in_flight_tokens = max_concurrent_batches(async+V2 → pp+1 = 2) × 512 = 1024 (`V/config/vllm.py:577-601`)
    - extra_retained = max(0, num_prefill_lookahead − 1) = 0 (MTP 단일 모듈 → lookahead 1; `config/vllm.py:644-664`, `kv_cache_utils.py:2585`)
    - (1023 + 0 + 1024) = 2047 → cdiv 128 + 1 = **129 block**, × 5그룹 = 645
  - 합계 1,157 block/요청 → 4,734 / 1,157 = 4.0916 (로그 "4.09x") × 8192 = **33,518** (`get_kv_cache_capacity`, 2300-2308).
- 즉 "33,518 tokens" 는 8192 토큰 요청 4.09개 분량이라는 뜻일 뿐, 짧은 요청은 훨씬 더 들어감
  (L 토큰 요청 = cdiv(L,16) + 5 × min(cdiv(L,16)+α, 129) block).

### 1.4 sliding 층 block 해제 (창 밖)
- `SlidingWindowManager.get_num_skipped_tokens` = `max(0, n − 1024 + 1 − extra_retained)` (`single_type_kv_cache_manager.py:1135-1170`).
- `remove_skipped_blocks` 가 앞쪽 block 을 null block 으로 바꾸고 풀에 반환 (`:645-710`).
  호출: `allocate_slots` 마다, 기준은 **처리 끝난 토큰** `total_computed − num_in_flight_tokens` (`kv_cache_manager.py:555-559`)
  → async 로 GPU 에서 아직 도는 단계가 읽는 block 은 안 버림 (그래서 위의 in-flight 1024 여유).
- full 그룹은 요청이 끝날 때까지 안 버림 (기본 구현 0 반환, `:712-723`).

### 1.5 block 할당 시점
- **스케줄된 조각마다** 할당: `allocate_slots(num_new_tokens, num_lookahead_tokens=3)` → `cdiv(computed + new + 3, 16)` 까지
  (`kv_cache_manager.py:371-617`, 상수 `num_lookahead_tokens` = MTP 면 num_spec=3, `config/vllm.py:615-641`).
  Gemma4 MTP 는 KV 를 안 쓰지만 3칸은 그래도 예약됨.
- 단, **새 요청 입장** 때는 `full_sequence_must_fit=True` (`scheduler_reserve_full_isl` 기본 True, `config/scheduler.py:190`):
  프롬프트 전체가 (sliding 은 129 block 상한 적용) 들어갈 빈 block 이 있어야 입장 (`kv_cache_manager.py:521-540`, `apply_admission_cap`).
  실제 확보는 첫 조각 분량만.
- 새 block 은 0 으로 지우지 않음 (KV 정밀도 균일 → `needs_kv_cache_zeroing=False`, `kv_cache_interface.py:1586-1594`).

### 1.6 prefix caching
- 해시: 16토큰 block 마다 앞 block 해시를 이어 붙인 sha256 체인 (`prefix_caching_hash_algo="sha256"`, `config/cache.py:143`;
  `kv_cache_utils.py:695-726, 941-1000`). 키 = (block hash, group id) (`:74-93`).
- 최대 적중 길이 = num_tokens − 1 (마지막 토큰은 logits 때문에 재계산; `kv_cache_manager.py:264-321`).
- 하이브리드 조정 (`kv_cache_coordinator.py:796-931`): full 그룹이 먼저 앞에서부터 최장 적중 (`FullAttentionManager.find_longest_cache_hit`, `single_type_kv_cache_manager.py:733-827`),
  sliding 그룹은 **오른쪽에서 왼쪽으로** 훑어 연속 `cdiv(1023,16) = 64` block 이 캐시에 있으면 적중, 그 앞은 null block (`:943-1052`).
  최종 적중 = 그룹들의 최소. eagle/MTP 는 마지막 적중 block 하나를 버려 재계산 (drafter 가 hidden 이 필요해서).
  **[정정 2026-12-04, kvcache.py 를 vLLM 원본과 대조]** MTP 는 마지막 층 규칙 (`kv_cache_utils.py:1997-2084`, method=="mtp") 때문에
  층 59 가 속한 **full 그룹만** eagle 그룹 → 마지막 블록 버리기는 full 그룹만, sliding 은 64 block (처음 적은 65 는 틀림).
- sliding 그룹 캐시 보존: `prefix_cache_retention_interval=0` 기본 (`config/cache.py:159`) → sliding block 은 "재전송 경계"
  (`replay_boundaries`, `kv_cache_coordinator.py:65-86`) 와 공유 prefix 접합점 (`shared_prefix_boundary`, Marconi 방식, `kv_cache_manager.py:313-318`)
  근처의 꼬리 block 만 해시 등록 (`reachable_block_mask`, `single_type_kv_cache_manager.py:1054-1133`). 나머지 sliding block 은 해시 없이 버려짐.
  → 같은 시스템 지시문을 쓰는 첫 번째 형제 요청은 full 만 적중하고 sliding 이 못 따라와 재계산, 그때 접합점이 고정되어 그 다음 요청부터 적중.
- 캐시 등록은 확정 토큰만 (`min(computed+new, request.num_tokens)`, `kv_cache_manager.py:609-615`; async 는 출력 반영 때 `async_scheduler.py:74-77`).

### 1.7 회수(eviction)
- 해제 순서: 요청 block 을 **뒤에서부터** 반환 (`single_type_kv_cache_manager.py:581-591`).
  해시 없는 block → 빈 목록 **앞** (바로 재사용, LIFO), 해시 있는 block → **뒤** (LRU) (`block_pool.py:774-803`).
- `get_new_blocks` 는 앞에서 꺼내고 해시가 있으면 그때 캐시에서 지움 (`block_pool.py:666-750`). 적중 block 은 `touch` 로 빈 목록에서 빼냄 (`:752-772`).
- watermark 기본 0 (`config/scheduler.py:196`).

---

## 2. 스케줄러 (`V/v1/core/sched/scheduler.py`, async 는 `async_scheduler.py`)

### 2.1 예산
- token_budget = `max_num_scheduled_tokens` = 512, input_budget = 512, draft_slots = `max_num_new_slots_for_drafting` = **0** (MTP, `config/speculative.py:1888-1925`) (`scheduler.py:611-614`).
- 경고 "max_num_scheduled_tokens is set to 512 based on the speculative decoding settings" (`config/vllm.py:2254-2286`):
  MTP 는 delta 가 0 이라 512 그대로, **8192 미만이면 무조건 찍히는 경고일 뿐 예산은 안 줄어듦**.
- **decode 몫을 따로 떼어두지 않음.** running 요청마다 `num_tokens_with_spec + placeholders − num_computed` (= 1 + 3 = 4) 를 그 순서대로 예산에서 뺌 (`:659-857`).
  16개 전부 decode 면 64, 남은 448 이 prefill 조각 몫이 되는 것은 결과일 뿐.
- `long_prefill_token_threshold=0` (`config/scheduler.py:79`) → 한 요청 조각 상한 없음.

### 2.2 순서
1. RUNNING 목록을 입장 순서(FCFS)대로: decode 든 진행 중 prefill 조각이든 같은 루프 (`:659`). 조각 = `min(남은 토큰, token_budget)` (`:705-719`).
   주의: 먼저 들어온 긴 prefill 이 남은 예산을 다 먹으면 그 뒤의 (늦게 들어온) decode 는 그 단계에서 빠짐.
2. 이번 단계에 선점이 없었을 때만 WAITING 입장 (`:899-912`). `len(running) < max_num_seqs` 확인 (`:921-923`).
   이미 출력이 있는 (재개) 요청의 1토큰 decode 는 `1+num_spec` 으로 채워 FULL graph 모양 유지 (`:1131-1152`).
3. `_update_after_schedule`: `num_computed_tokens += 스케줄 수` (낙관적, 추측 포함; `:1616-1648`). async 판은 decode 마다
   placeholder (1+3) 를 붙이고 spec_token_ids = [-1]*3 (`async_scheduler.py:25-57`). 실제 추측 토큰 ID 는 GPU 에만 있음.

### 2.3 선점
- `allocate_slots` 가 None 이면 **running[-1] (가장 늦게 들어온 요청)** 을 선점, 다시 시도 (`:774-850`). 자기 자신이 희생자면 포기.
- 방식은 **recompute** (swap 없음): block 해제, `num_computed_tokens=0`, waiting 맨 앞에 넣음 (`:1571-1614`).
  해시 등록된 block 은 LRU 에 남아 재입장 때 prefix 적중으로 일부 회복.

---

## 3. CUDA graph (FULL_AND_PIECEWISE)

### 3.1 크기
- capture sizes = `[1,2,4,8,16,24,…,128]` (19개). 최대 = `min(max_num_seqs × (1+3) × 2, 512)` = 128 (`config/vllm.py:2288-2400`).
- 본 모델 (`V/v1/worker/gpu/cudagraph_utils.py:251-389`, decode_query_len = 4):
  - **FULL 9개** = uniform decode 전용, 토큰 수를 4의 배수로 올리고 요청 수 ≤ 16: 토큰 4,8,16,24,32,40,48,56,64 (요청 1,2,4,6,…,16).
  - **PIECEWISE 19개** = 섞인 배치 (prefill 포함), 토큰 1~128, 요청 수 제한 없음.
- 실행 선택 (`model_runner.py:1784-1798`, `dispatch` `cudagraph_utils.py:518-548`, 조건 `_is_compatible` `:106-133`):
  - 모든 요청이 decode 이고 요청마다 정확히 4토큰 → FULL (요청 수·토큰 수를 다음 capture 크기로 패딩, 예: 13요청 52토큰 → 14요청 56토큰).
  - 그 외 토큰 ≤128 → PIECEWISE (토큰만 다음 크기로 패딩).
  - **토큰 >128 (보통의 prefill 섞인 512 단계) → graph 없음**: torch.compile(inductor) 로 컴파일된 조각을 그냥 실행
    (compile range (1,512) 하나, 로그 `compile_ranges_endpoints [512]`).

### 3.2 piecewise 분할 지점
- splitting_ops (로그 23줄) 중 이 모델에 해당: `vllm::unified_kv_cache_update`, `vllm::unified_attention_with_output`.
- 층마다: [컴파일 조각: norm, qkv, q/k norm, rope] → **KV 쓰기 op (graph 밖)** → **attention op (graph 밖)** → [컴파일 조각: o_proj, MLP, 다음 층 norm…]
  (`V/model_executor/layers/attention/attention.py:540-578`; Triton 은 `forward_includes_kv_cache_update=False`, `triton_attn.py:324`).
  int4 양자화(RHT)는 KV 쓰기 op 안. 즉 PIECEWISE 에서 attention 과 KV 쓰기는 eager.
- attention metadata 는 graph 밖에서 준비 (`model_states/default.py:169-235`): FULL 은 패딩된 크기, PIECEWISE/eager 는 실제 크기.
  query_start_loc 등은 고정 버퍼에 비동기 H2D (`model_runner.py:1427-1435`), block table 은 CPU 에서 새 block 만 staged write 후 GPU 커널로 gather,
  slot mapping 도 GPU 커널 (`block_table.py:233-353`). FULL 녹화 때는 max_seq_len = max_model_len 으로 녹화 (`default.py:197-201`).
- Triton attention 커널: query 길이 >1 이면 항상 2D 커널. 검증 단계(4토큰)는 2D. 1토큰 decode 이고 요청 수 ≤ 임계값이면 3D(split-KV)
  (`V/v1/attention/ops/triton_unified_attention.py:1049-1062`; 임계값 = 128/KV헤드 → capture 크기 중 가까운 값, `triton_attn.py:131-144`).
  **[정정]** 빌더는 KV 헤드 수를 층별이 아니라 `model_config.get_num_kv_heads()` (= 16) 로 읽으므로 **모든 층 임계값 8**
  (처음 적은 "full 32" 는 틀림). 버퍼 head 크기도 `get_head_size()` = 512.

### 3.3 MTP 보조 모델 graph (`spec_decode/target_dependent_ar/speculator.py`)
- 보조 모델 prefill (= 추측 0단계): **본 모델 배치와 같은 토큰 수 전체**를 처리 (입력 id 를 한 칸 당기고 마지막 샘플 토큰을 붙임, hidden = 본 모델 출력),
  본 모델의 attention metadata·slot mapping 재사용, 마지막 확정 위치에서만 샘플 (`:165-300, 432-478`).
  graph 관리자는 본 모델과 같은 규칙 (decode_query_len = 4): PIECEWISE 19 + FULL 9 (로그 15307-15308; `init_cudagraph_manager` `:89-107`).
- 추측 1·2단계: 요청당 1토큰, **FULL_DECODE_ONLY**, 크기 = 요청 수 {1,2,4,8,16} → 5개 (로그 15309). Triton 은 draft metadata 를 제자리 갱신 가능
  → 2단계를 **한 graph 안에 루프로** 녹화 (`_generate_fused_drafts`, `:532-620`; `spec_decode/speculator.py:307-322`).
- Gemma4: Q-only, 위치·seq_len 을 단계마다 늘리지 않음 (`advance_draft_positions=False`, `gemma4/speculator.py:50-54`).
  출력층은 전체 vocab (31B 보조 모델 `use_ordered_embeddings=False` → centroid 희소 head 꺼짐, `gemma4_mtp.py:495-510`), 로컬 패치로 int8.
- 섞인 512 단계에서는 보조 모델 0단계도 512토큰을 eager 로 처리.

---

## 4. async scheduling

- 엔진: `step_with_batch_queue`, 큐 크기 = max_concurrent_batches = 2 (`V/v1/engine/core.py:698-788`).
  단계 N 을 `execute_model(non_block)` + `sample_tokens(non_block)` 로 **커널만 걸고** 돌아와, 바로 단계 N+1 을 스케줄·실행 요청. 큐가 차면 그때 N 결과를 기다림.
- 단일 프로세스 (`UniProcExecutor`): worker 호출은 같은 스레드에서 동기 실행되지만 GPU 일은 stream 에 쌓기만 함 (`V/v1/executor/uniproc_executor.py:32-48, 90-114`).
  → CPU 의 N+1 스케줄·입력 준비가 GPU 의 N 실행과 겹침.
- 데이터 의존을 GPU 안에 둠:
  - 마지막 샘플 토큰·추측 토큰·num_computed_tokens 는 GPU 텐서 (`req_states.last_sampled_tokens/draft_tokens/num_computed_tokens.gpu`).
    N+1 입력은 GPU 커널로 조립 (`combine_sampled_and_draft_tokens`, `prepare_pos_seq_lens`, `model_runner.py:1458-1484`).
  - 수락 수 반영 (`post_update`) 도 GPU 에서 num_computed 를 rejected 만큼 줄임 (`model_runner.py:1679-1707`).
  - 스케줄러는 결과를 모른 채 낙관적으로 4토큰 + 3칸 KV 를 잡음. 결과 도착 후 `update_from_output` 에서 CPU 쪽 수를 고침.
- 결과 읽기: `AsyncOutput` 이 별도 copy stream 에서 main stream 을 기다린 뒤 pinned 비동기 D2H (sampled ids, num_sampled), event 기록
  (`V/v1/worker/gpu/async_utils.py:117-170`). event 는 `blocking=True` (바쁜 대기 대신 sleep). `get_output()` 에서만 sync (`:172-178`).
  copy 는 drafter 실행 **전에** 걸어서 drafter 와 겹침 (`model_runner.py:2183-2221`).
- sliding 해제가 in-flight 토큰을 빼고 계산되는 것 (1.4) 과 KV 용량 계산의 in-flight 1024 (1.3) 가 이 겹침 때문.

---

## 5. 처리량에 영향 주는 기타

- 샘플링: logits 는 요청당 1+3 행만 (`logits_indices`, `model_runner.py:1614-1615`). 추측이 있으면 rejection sampler (`spec_decode/rejection_sampler.py:407-470`).
  temperature 0 이면 "추측 == 본 모델 argmax" 일 때만 수락, 첫 불일치에서 argmax 로 대체 (`rejection_sampler_utils.py:552-596`). 아니면 확률적 + seed 고정 Gumbel.
- 서버 기본 샘플링은 `generation_config.json` 의 temperature 1.0, top_k 64, top_p 0.95 (로그 15317). 요청이 temperature 를 주면 그 값.
- 첫 실제 요청 때 rejection/logits Triton 커널 JIT (로그 15359-15362) → 첫 단계 지연만, 이후 영향 없음.
- 실측 (로그 15364~): 평균 수락 길이 2.4~2.6, 위치별 수락 0.73/0.47/0.30. 동시 16, KV 사용 55~96%, 생성 ~500 tok/s, 프롬프트 ~300~700 tok/s.
- full 층 page 패딩 (1.2) 때문에 full 그룹 block 바이트의 51% 가 빈 칸. 8192 토큰 요청 기준 그 요청이 쓰는 KV 의 약 22% (512/1157 × 0.51), 1024 토큰 이하 요청이면 약 8%.

---

## 6. 복제 상태 (2026-12-04: 완료)

위 1~4 장의 동작을 solo3090 에 모두 옮겼고, 소설 177 요청 오프라인 비교에서 출력 토큰이 vLLM 과 177/177 같다.
- KV: 6 그룹 공유 풀 4,734 블록, sliding 창 밖 반환, 조각별 할당 (lookahead 3), 입장 시 전체 프롬프트 확인, prefix 캐시 (`kvcache.py`, vLLM 원본 클래스와 대조 시험)
- 스케줄러: 예산 512 입장 순서 차감, 선점 없을 때만 입장, async (`scheduler.py`)
- graph: FULL (요청 수 9 종), PIECEWISE (토큰 19 종, 어텐션 graph 밖), eager (> 128) — vLLM 생성 코드 그대로 (`vllm_glue/`)
- MTP: 0단계 배치 전체 토큰, 1·2단계 FULL (요청 수 5 종), 3D 어텐션 임계값 8
- 추가로 맞춰야 했던 것 (이 문서 처음 분석에 없던 것):
  - 작은 연산은 inductor 생성 커널 (합산 순서·중간 반올림이 직접 짠 코드와 다름) → 생성 코드와 vLLM 이 고른 블록 설정을 그대로 복사
  - 출력층 softcap 은 bf16
  - KV page 안 배치 = LBNHC (토큰 바깥). int4 어텐션 커널이 마스크된 칸 값에도 결과 비트가 흔들리고 그룹이 바이트를 겹쳐 쓰므로 필요.
    로컬 패치의 global 층 분리 배치 (`_int4_split_layout`) 는 LBNHC 에서 조건 (`st[1] == bs*content`) 이 안 맞아 실제로 꺼져 있음.
  - Marlin 작업 버퍼는 vLLM workspace 관리자처럼 한 번만 0 으로 만들어 재사용
