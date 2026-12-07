# solo3090

RTX 3090 한 장에서 Gemma 4 31B 를 돌리는 전용 추론 엔진 (nano-vLLM 형태, 파이썬).
설정은 하나로 고정되어 있고 사용자 옵션은 없다. vLLM 서버 대신 같은 클라이언트로 그대로 쓸 수 있다.

## 현재 상태 (2026-12-08 공개판)

| 시험 (소설 번역 177 요청, 프롬프트 101,840 토큰, 동시 16) | 1단계 (vLLM 과 토큰 동일, 82c595c) | 지금 | vLLM 0.32 |
|---|---|---|---|
| 오프라인 처리량 | 512.6 tok/s | **704.8~705.5 tok/s** (동시 26, 확신도 순 행 배분; vLLM 설정이면 615) | 513.9 |
| HTTP 소설 테스트 (`CONC=26 tools/run_novel.sh`) | 505.6 tok/s | **689.7 tok/s**, 오류 0 | 512 |
| 같은 설정 두 번 실행의 출력 | 177/177 같음 | 177/177 같음 | — |
| 품질 (2,015 줄: 빈 줄 / 가나 잔존 / 이름 적중) | 2 / 10 / 568 | 1~3 / 6~14 / 567~569 (vLLM 변동 범위) | 2 / 10~11 / 568~569 |

2단계에서 바꾼 것 (정확도 기준은 "품질 동등" — 출력 토큰은 vLLM 과 더 이상 같지 않다):
- W4A8 행렬곱, 어텐션 (생성 단계 + 큰 프리필 조각), lm_head (int8 GEMV + softcap + argmax), 작은 연산 (glue) + KV 쓰기,
  단계 경계 연산을 모두 우리 CUDA 커널로 (`csrc/*.cu` → `build/*.cubin`, `tools/nvcc_cubin.bat`).
- KV 풀 4734 → 6800 블록 (VRAM 정리: 작업 버퍼 공유, RoPE 표 8,192 위치만, 가중치 버퍼 하나, KV 풀을 마지막에 할당, 작은 프리필용 graph 끔),
  추측 모델 0단계는 요청당 마지막 행만.
- 검증 행 배분: 동시 요청 21 × (확정 1 + 추측 2) 행 = 63 행 (vLLM 설정은 16 × 4). `SOLO_DYN=1` 이면 추측 확신도 순으로 64 행을 나눔
  (동시 24·KV 7800 에서 693 tok/s, 기본은 끔).
- 남은 vLLM 의존: 추측 모델 glue (vLLM 생성 Triton 코드) 와 행렬곱 (cuBLAS), 시작 때 RoPE 표 생성. 기본 경로에서 vLLM 커널 (borrowed.py) 호출은 0.

**분석 기록과 한계: `docs/stage2_progress.md`.** 요점: 엔진은 실행 내내 전력 상한 (약 340 W) 에 붙어 있어 시간 = 에너지이고,
전체 시간의 2/3 인 행렬곱은 이미 그 벽에 있다. 이 벤치마크 (긴 프롬프트, 일본어→한국어라 추측 수락 평균 1.6/3) 에서 전체 1000 tok/s 는
이 카드·이 전력 한도로는 도달할 수 없다. 같은 엔진이 영어 프롬프트 (수락 2.3/3, 짧은 프롬프트) 에서는 1,029 tok/s. 8 절에 2026-12-05 재분석.

비교·디버그 스위치 (환경 변수): `SOLO_ATTN=triton`, `SOLO_ATTN_PF=triton`, `SOLO_LMHEAD=old`, `SOLO_GLUE=fused|triton`,
`SOLO_STEP=torch`, `SOLO_DRAFT0=all`, `SOLO_KV_BLOCKS=<n>`, `SOLO_MAX_SEQS=<n>`, `SOLO_NUM_SPEC=<n>`, `SOLO_DYN=1`, `SOLO_ROWS=<n>`, `SOLO_PW=1`, 분석용 `SOLO_STEPTIME=1`, `SOLO_NVTX=1`, `SOLO_CPUTIME=1`, `SOLO_ATTN_CHECK=1`, `SOLO_CONFLOG=1`.
새 커널을 넣을 때는 `bench/det_runs.sh` (같은 설정 두 번 → 출력 일치) 와 `tools/novel_metrics.py` (품질) 로 검증.

## 실행 환경

- Windows 11 (WSL 아님), RTX 3090 24 GB (sm_86), 전력 제한 그대로.
- conda 환경 `vllm`: Python 3.12, torch 2.11.0+cu130, triton 3.8.0, **vLLM 0.32.0 (Windows 판) + 로컬 패치**
  (`patches/vllm_0.32_windows/apply.py`). vLLM 은 커널을 빌려 쓰기 위해서만 필요하다 (borrowed.py, vllm_glue).
- 환경 변수: `VLLM_MARLIN_INPUT_DTYPE=int8`, `PYTHONUTF8=1`. Nsight 로 잴 때 `SOLO_NSYS=1`, `SOLO_PROFILE=시작,끝`.
- GPU 메모리: 가중치 약 18 GB + KV 풀 3.2 GB + graph·버퍼. 다른 GPU 프로그램이 없어야 한다.
- 모델 (git 밖, `models/`):
  - `gemma4-31b-w4a8/` 본 모델 (구글 공식 QAT int4 → compressed-tensors, 임베딩 int8, down_proj Hadamard 회전)
  - `gemma4-31b-mtp/` MTP 추측 모델 (Gemma4Assistant, bf16)

## 모델 준비

가중치는 저장소에 없다. 구글 공식 체크포인트에서 만든다 (보정 데이터 없음):

```bash
# 1) 받기 (Hugging Face, Gemma 이용 약관 동의 필요)
huggingface-cli download google/gemma-4-31B-it-qat-w4a16-ct --local-dir models/gemma-4-31B-it-qat-w4a16-ct
huggingface-cli download google/gemma-4-31B-it-qat-q4_0-unquantized --local-dir models/gemma-4-31B-it-qat-q4_0-unquantized
huggingface-cli download google/gemma-4-31B-it-qat-q4_0-unquantized-assistant --local-dir models/gemma4-31b-mtp
# 2) 임베딩 int8 → down_proj 블록 Hadamard 회전 + int4 반올림
python tools/model_prep/make_emb8.py models/gemma-4-31B-it-qat-w4a16-ct
python tools/model_prep/make_rotdown.py --block 1024
# 3) 엔진이 읽는 이름으로
mv models/gemma-4-31B-it-qat-w4a16-ct-emb8-rotdown1024 models/gemma4-31b-w4a8
```

Linux 에서도 돈다 (2026-12-06, RTX 3090 × 4 를 각각 독립 엔진으로, CUDA 드라이버로 같은 sm_86 cubin 로드,
vLLM 0.32.0 Linux 판 + 같은 패치). 큐에 쌓인 짧은 문장 일괄 번역에서 GPU 하나당 약 630 tok/s.

## 모델과 양자화

| 부분 | 형식 | 계산 |
|---|---|---|
| 선형층 (qkv, o, gate_up, down) | 가중치 int4, 그룹 32 대칭 (QAT) | Marlin W4A8: 활성값을 토큰마다 int8 로 양자화 (+ 층별 전역 스케일), int8×int4 → int32 누적 |
| down_proj | 입력에 블록 Hadamard (1024) 온라인 회전 | 회전은 가중치에 미리 반영, 실행 때 hadacore 커널 |
| 임베딩 = 출력층 (묶임) | 행별 int8 + bf16 scale | logits = int8 행렬곱 → bf16 → softcap 30·tanh(z/30) (bf16) |
| RMSNorm·잔차·RoPE·GELU×up | bf16 / fp32 | vLLM inductor 생성 Triton 커널 그대로 (vllm_glue) |
| MTP 추측 모델 (4층, hidden 1024) | bf16, 출력층만 행별 int8 | 본 모델 KV 를 읽기만 함 (sliding → 층 58, full → 층 59) |

모델 구조: 60층 (sliding 50층: 창 1024, KV 헤드 16 × 256 / full 10층: 층 5,11,…,59, KV 헤드 4 × 512, k_eq_v,
proportional RoPE partial 0.25), 층마다 layer_scalar, 어휘 262,144. 자세한 계산은 `docs/model_notes.md`.

## KV 캐시

- **int4 토큰·헤드별 비대칭**: 쓰기 전에 K/V 를 무작위 Hadamard 회전 (고정 시드 부호), 토큰·헤드마다 [K 4비트 | K scale f32 | V 4비트 | V scale f32].
- **풀 하나 3.2e9 B = 4,734 블록 × 675,840 B** (vLLM `--kv-cache-memory 3.2e9` 와 같음), 블록 = 16 토큰.
- **6 그룹 × 10 층**: sliding 50층을 `layers[k::5]` 로 5 그룹 (그룹 0~4), full 10층 = 그룹 5. 모든 그룹이 같은 바이트를 겹쳐 쓰고,
  블록 번호 하나는 한 번에 한 그룹에만 배정된다. 요청마다 그룹별 블록표 6 개.
- **배치 (LBNHC)**: 층 바깥쪽 — 그룹 안 j 번째 층의 블록 b = 풀[j × 4734 × 67,584 + b × 67,584 :], page 안은 토큰 바깥·헤드 안.
  int4 어텐션 커널은 마스크된 칸 (창 밖·미래 위치) 값에도 결과 비트가 흔들리고 그룹들이 바이트를 겹쳐 쓰므로,
  page 안 배치까지 vLLM 과 같아야 출력이 같다 (`tests/exp_masked_kv.py`).
- **sliding 창 밖 블록 반환**, **prefix 캐시** (16 토큰 블록 sha256 체인 해시, full 그룹 적중 시 마지막 블록 1개 버림,
  sliding 그룹은 연속 64 블록 필요), **선점** (가장 늦게 들어온 요청, 다시 계산) — 모두 vLLM 그대로 (`kvcache.py`).

## 엔진 구성

```
HTTP 프로세스 (server.py)          엔진 프로세스 (engine.py)
  chat template·토큰화·디코딩  ──큐──▶  Scheduler (scheduler.py) ── KVCacheManager (kvcache.py)
                                          │
                                          ▼ 스케줄 결과 (요청별 토큰 수, 블록 번호)
                                      Runner (runner.py) ── TargetForward / DraftForward (forward.py)
                                                              ├─ vllm_glue/  (vLLM inductor 생성 코드)
                                                              └─ borrowed.py (Marlin 준비·KV 쓰기·어텐션·int8 출력층)
```

- **스케줄러**: vLLM 0.32 스케줄러 + async scheduling 을 옮김. 단계 예산 512 토큰, 입장 순서대로 차감, 선점이 없을 때만 새 요청 입장,
  입장 때 프롬프트 전체가 들어가는지 확인하고 블록은 조각마다 (계산된 토큰 + 새 토큰 + 3) 까지 확보.
  엔진 루프는 `step_with_batch_queue` (큐 2): 단계 N+1 을 GPU 에 건 뒤 단계 N 결과를 처리.
- **실행기**: 배치 순서 (검증 요청 먼저, 토큰 수 오름차순) → 실행 방식 선택
  - 모든 요청이 검증 (요청당 4 토큰): **FULL graph** (요청 수 1,2,4,6,…,16 으로 패딩)
  - 그 외 128 토큰 이하: **PIECEWISE** (조각마다 graph, 토큰 수 1,2,4,8,16,24,…,128 로 패딩, 어텐션은 graph 밖)
  - 그 외: **eager** (생성 코드 그대로)
  → logits (요청당 1+추측 수 행) → greedy 수락 판정 → 결과 비동기 복사 → MTP 0단계 (배치 전체 토큰) → MTP 1·2단계 (FULL graph 1,2,4,8,16)
  → 다음 단계 입력은 GPU 상태 (마지막 토큰·추측 토큰·위치) 에서 바로 만들어짐.
- **어텐션 3D 설정**: vLLM 과 같게 쿼리 길이 1 이고 요청 ≤ 8 이면 split-KV (MTP 1·2단계).

## 파일

| 파일 | 내용 |
|---|---|
| `solo3090/config.py` | 고정 설정 (경로, 최대 길이, 동시 요청, KV 블록 수, EOS …) |
| `solo3090/server.py` | OpenAI 호환 HTTP 서버 (vLLM 과 같은 프롬프트·정지·오류 처리, `docs/api_compat.md`) |
| `solo3090/engine.py` | 엔진 프로세스: build (로드·graph 녹화), 요청 루프 |
| `solo3090/scheduler.py` | 스케줄러·요청 상태·엔진 루프 (vLLM 원본 줄 번호 주석) |
| `solo3090/kvcache.py` | KV 블록 관리 (vLLM 블록 풀·full/sliding 관리자·prefix 캐시) |
| `solo3090/runner.py` | 모델 실행기 (배치 구성·graph 선택·수락 판정·MTP) |
| `solo3090/forward.py` | 본 모델·추측 모델 순전파 (생성 코드 조각 + 어텐션) |
| `solo3090/model.py`, `drafter.py` | 가중치 (Marlin 형식), KV 풀·층별 뷰, 출력층 |
| `solo3090/borrowed.py` | vLLM 에서 빌린 커널 (2단계에서 CUDA 로 바꿀 곳) |
| `solo3090/vllm_glue/` | vLLM inductor 생성 코드 + vLLM 이 고른 블록 설정 (`tools/extract_vllm_glue.py` 로 생성) |
| `solo3090/cubin.py`, `csrc/`, `tools/nvcc_cubin.bat` | 2단계 준비물: nvcc 로 만든 sm_86 cubin 을 드라이버 API 로 로드 |
| `tests/` | vLLM 과 비교하는 시험 (아래) |
| `tools/` | 기준 출력 만들기, 생성 코드 추출, 벤치 실행 |
| `docs/` | `vllm_reference.md` (vLLM 동작 분석), `model_notes.md`, `api_compat.md`, `nanovllm_notes.md` |

## 실행

```bash
# 서버 (기본 127.0.0.1:8000, 모델 이름 gemma4-31b)
python -m solo3090.server
# 소설 테스트 (vLLM 과 같은 클라이언트·조건): 서버 시작 → 15장·동시 16 → 서버 종료
bash tools/run_novel.sh
```

## 검증 (vLLM 과 똑같은지)

| 시험 | 무엇을 | 필요 |
|---|---|---|
| `tests/test_vs_vllm_offline.py` | 177 요청 출력 토큰이 vLLM 과 같은지 (`IDENTICAL 177/177`) | `tools/make_novel_prompts.py`, `tools/vllm_ref_offline.py` 로 기준 출력 |
| `tests/cmp_traces.py` | 단계별 스케줄·블록 번호·입력·hidden 해시·층별 어텐션 해시를 vLLM 기록과 대조해 처음 달라지는 곳 | 양쪽 `--trace` 실행 |
| `tests/cmp_glue_layers.py` | 512 토큰 프리필 60층 q/k/v/어텐션 출력 비트 동일 | `tools/dump_vllm_compiled.py` |
| `tests/test_glue_pw.py` | PIECEWISE graph == 같은 패딩 eager (hidden·KV) | — |
| `tests/test_kvcache_vs_vllm.py` | KV 관리자가 vLLM 원본 클래스와 블록 번호까지 같은지 (GPU 불필요) | — |
| `tests/test_server_api.py` | HTTP API 형식·오류 처리 (GPU 불필요) | — |
| `tests/exp_masked_kv.py` | 마스크된 KV 칸이 어텐션 결과 비트를 바꾼다는 실험 (KV 배치를 vLLM 과 맞춘 근거) | 덤프 |

주의: vLLM 이 **처음 컴파일하는 실행**은 그 뒤 vLLM 실행들과도 출력이 다를 수 있다 (오늘 확인). 기준 출력은 컴파일 캐시가
있는 상태의 vLLM 으로 만든다. 그 뒤의 vLLM 실행은 graph 모드·기록 유무와 관계없이 서로 같다.

### vLLM 생성 코드 다시 만들기 (vLLM 이나 패치가 바뀌었을 때)
1. vLLM 을 서빙 설정으로 한 번 실행 (`tools/vllm_ref_offline.py --n 1` 이면 충분) → `~/.cache/vllm/torch_compile_cache/<hash>/`
2. `python tools/extract_vllm_glue.py --cache ~/.cache/vllm/torch_compile_cache/<hash>/rank_0_0`
3. `tests/cmp_glue_layers.py`, `tests/test_vs_vllm_offline.py` 로 확인

## 맞추면서 알게 된 것

- vLLM 서빙의 작은 연산은 inductor 가 합친 커널이라, 연산 순서만 같게 짜도 합산 순서·중간 반올림이 달라 비트가 다르다
  (eager vLLM 과 비교한 예전 "비트 동일" 은 서빙 경로가 아니었다) → 생성 코드를 그대로 씀.
- softcap 은 bf16 으로 (fp32 면 argmax 동점 처리가 달라짐).
- KV page 안 배치까지 같아야 함 (마스크된 칸이 결과에 영향, 그룹이 바이트를 겹쳐 씀). vLLM 패치의 global 층 분리 배치는
  V2 실행기의 LBNHC 배치에서는 조건이 맞지 않아 실제로 꺼져 있다.
- 단계 입력은 고정 메모리에서 비동기 복사 (일반 메모리면 앞 단계 GPU 작업을 기다려 겹침이 깨짐), Marlin 작업 버퍼는 한 번만 만들어 재사용.
- Nsight Systems 아래에서는 Triton 의 ptxas 버전 확인이 멈추므로 `SOLO_NSYS=1` 로 고정값을 씀. 컴파일 캐시는 nsys 없이 먼저 데워 둔다.
