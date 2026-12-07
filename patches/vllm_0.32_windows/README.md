# vLLM 0.32 (Windows) 로컬 패치 — Gemma 4 31B 를 3090 에서 빠르게

대상: `vllm==0.32.0` (vllm-windows, torch 2.11). 마지막 갱신 2026-12-04.

## 적용하는 패치 (`vllm_gemma4_local.patch`, 6개 파일)
1. `vllm/model_executor/models/gemma4.py`
   - 임베딩 표가 8비트(compressed-tensors `weight_packed`)이면 출력층(tied lm_head)도 그 8비트 표로 계산 (Triton `_i8_logits_kernel`).
   - 16비트 임베딩인 보통 체크포인트에는 영향 없음.
2. `vllm/model_executor/models/gemma4_mtp.py`: MTP 추측 모델 출력층(어휘 26만×1024)을 로드 후 행별 int8 로 바꿔 같은 Triton 커널로 계산 (`VLLM_MTP_I8_HEAD=0` 이면 끔). 추측 채택률 변화 없음 (0.546 vs 0.537).
3. `vllm/v1/attention/ops/int4_per_token_head.py` (int4 KV 어텐션)
   - 곱셈 입력 16비트 (Q·K: bf16, 무손실 / P·V: fp16, FlashAttention 과 같은 방식), 누적 fp32.
     원래는 fp32 입력이라 공유 메모리 60KB → SM 당 1블록 (점유율 8%).
   - 3090 타일/워프: 헤드 256 → 타일 64·워프 4·스테이지 1, 헤드 512 → 타일 32·워프 4·스테이지 2.
   - KV 로드 정렬: 실제 배치는 토큰당 264B 라 정렬을 몰라 1바이트 로드 → K 는 8바이트 힌트, V 는 K 포인터+고정 간격(V_OFF)으로 4바이트 로드.
   - RHT 회전(KV int4 전 Q/K/V 정방향, 출력 역방향) 합치기: 원래는 float 변환·부호 곱·bf16 변환·hadacore·스케일 곱·변환이 각각 PyTorch 커널(층당 ~29개, 순전파당 1,740개 = 5.7ms).
     → Triton 앞처리 1개 + hadacore(그대로) + Triton 뒤처리 1개 (순전파당 660개 = 1.7ms). 같은 fp32 연산·같은 순서·bf16 반올림 1회라 **원래와 비트 단위로 같음**.
     `VLLM_INT4_FUSED_RHT=0` 이면 원래 경로.
   - K/V 회전은 한 번에 (앞처리·hadacore·뒤처리 각 1회), 뒤처리(스케일 곱→bf16) 는 KV 쓰기 커널 로드 직후에 (비트 동일).
   - `VLLM_INT4_ATTN_TUNE=0` 이면 원래 설정. `VLLM_INT4_ATTN_CFG256/512="타일,워프,스테이지,정렬"` 로 탐색용 덮어쓰기.
4. `vllm/v1/attention/backends/triton_attn.py`: int4 KV 분리 배치. (블록, 헤드) 묶음 안을 토큰마다 [K|ks|V|vs] 대신 [K×16|V×16|ks×16|vs×16] 으로 보는 뷰만 바꿈 (같은 할당·같은 바이트 수).
   head 512 (global) 층만: 어텐션 315→253us (Nsight). head 256 은 이득 없어 기존 배치. 결과 비트 동일. `VLLM_INT4_KV_SPLIT=0` 이면 끔.
5. `marlin_utils.py` + `int8_utils.py`: W4A8 의 활성값 int8 양자화와 `a_scales * input_global_scale` (따로 돌던 1블록 커널) 을 한 커널로 (비트 동일). `VLLM_MARLIN_FUSE_GSCALE=0` 이면 끔. (3D 분할 `VLLM_ATTN_3D_SPEC` 코드도 들어 있으나 느려서 기본 꺼짐)

## 적용
```
<vllm 환경 python> patches/vllm_0.32_windows/apply.py --check
<vllm 환경 python> patches/vllm_0.32_windows/apply.py
<vllm 환경 python> patches/vllm_0.32_windows/apply.py --revert
```

## 함께 필요한 것
- 모델 준비는 저장소 README 의 "모델 준비" 절 (`tools/model_prep/`).
- `CUDA_HOME` 은 cu13 런타임 (`cudart64_13.dll`) 이 든 폴더를 가리키게 할 것 (torch cu13 휠의 dll 복사로 충분).

## 컴파일·캐시 (패치에 들어 있지 않음, 새 PC 에서 자동)
- 패치는 소스 수정만. torch.compile(inductor) 결과·Triton 커널(PTX→ptxas→기계어)·CUDA graph 는 처음 서버를 띄울 때 그 PC 에서 자동으로 만들어짐
  (ptxas 는 triton 휠에 들어 있음). 첫 실행만 수 분 더 걸리고 이후는 캐시 (`~/.triton/cache`, `~/.cache/vllm`).
- 캐시는 GPU 종류별이라 옮기지 않음. 타일·워프 설정은 3090(sm_86) 에서 Nsight 로 고른 값 — 다른 GPU 면 계산은 같지만 최적은 아닐 수 있음
  (`VLLM_INT4_ATTN_CFG256/512` 로 재탐색).

## 측정 (RTX 3090, 소설 순번역 출력 tok/s, 이름 목록 포함)
| 설정 | tok/s |
|---|---|
| llama.cpp Q4_0 + MTP (12-03 새벽) | – (역번역 285줄 107초) |
| vLLM 공식 QAT + 8비트 연산(down 제외) | 354 |
| + 어텐션 16비트 곱셈·튜닝 | 385 |
| + down_proj 회전 + 8비트 | 413 |
| + K 정렬 힌트 | 433 (40장 441) |
| + V 정렬 로드 | 444 (15장) |
| + 추측 출력층 int8, 31B 출력층 BK64 | 451 |
| + 창 층 타일 64·워프 4 | 460 |
| + RHT 회전 커널 합치기 (Nsight Systems graph 노드 추적으로 찾음) | 502 (대조 466) |
| + int4 KV 분리 배치 (global 층) | 510 (대조 505) |
| + K/V 회전 묶기·뒤처리 합치기·양자화 전역 스케일 합치기 | **512** |
품질: 블라인드 비교로 차이 없음, 역번역 우럭 61/61, 이름 적중 약 97%.

## 쓰지 않는 실험 (`unused/vllm_unused_experiments.patch`, 적용 안 함)
selector.py (TurboQuant 층별 백엔드), triton_attn.py (3D 버퍼), marlin_utils.py (`VLLM_MARLIN_INT8_SKIP`),
compressed_tensors_wNa16.py (`VLLM_ACT_STATS`), llm_base_proposer.py · eagle/utils.py · qwen3_dflash.py · qwen3_dspark.py (DFlash/DSpark/EAGLE3 공유).
