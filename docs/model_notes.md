# Gemma 4 31B — 엔진에 옮길 계산 (vLLM 0.32 `gemma4.py`, `gemma4_mtp.py` 기준)

## 본 모델 (models/gemma4-31b-w4a8)
- hidden 5376, 60층, vocab 262144, intermediate 21504, rms_norm_eps 1e-6, 활성 gelu_pytorch_tanh (GELU(gate, tanh) * up)
- 층 종류: 5,11,17,...,59 = full(global), 나머지 50층 = sliding (창 1024)
  - sliding: q 32헤드×256, kv 16헤드×256, RoPE theta 1e4, 전 차원 회전 (neox)
  - global: q 32헤드×512, kv 4헤드×512, **k_eq_v** (k_proj 만 있음, V = K 투영값; 단 v_norm 은 따로), RoPE "proportional":
    theta 1e6, partial 0.25 → 회전쌍 64개, 주파수 지수 분모 = head_dim(512), 나머지 쌍은 회전 없음 (cos 1, sin 0)
- 임베딩: int8 행별 (weight_packed + weight_scale), 출력 × sqrt(5376) (bf16 로 캐스팅한 값)
- 출력층: 임베딩과 묶임 (int8), final_logit_softcapping 30 → 30·tanh(z/30)
- 어텐션 scaling = 1.0 (q_norm/k_norm 이 대신), attn softcap 없음

### 층 하나 (Gemma4DecoderLayer.forward)
```
r = x
h = input_layernorm(r)                       # RMSNorm, 가중치 곱 (1+w 아님)
q,k,v = qkv_proj(h)                          # global 은 v = k 투영
q = q_norm(q) (헤드별), k = k_norm(k) (헤드별), v = v_norm(v) (가중치 없는 RMSNorm)
q,k = RoPE(pos)
a = attention(q, k, v)                       # KV 는 int4 (RHT 회전 후 토큰·헤드별 비대칭 양자화)
h = o_proj(a)
h = post_attention_layernorm(h) + r ; r = h
h = pre_feedforward_layernorm(h)
h = down_proj(gelu_tanh(gate(h)) * up(h))    # down_proj 입력은 블록 Hadamard(1024) 온라인 회전 (가중치에 미리 반영)
h = post_feedforward_layernorm(h) + r
x = h * layer_scalar                         # 층마다 스칼라 1개 (체크포인트)
```
마지막: norm(x) → lm_head → softcap.

### 양자화 (compressed-tensors)
- 선형층: int4 대칭 g32 (`weight_packed` int32 에 8개, `weight_scale` bf16 (N, K/32)), 실제 값 = q (부호 있는 4비트) × scale
- 현재 vLLM 경로: Marlin W4A8 — 활성값 토큰별 int8, 그룹 스케일은 층마다 s/max*4096 정수 반올림 (+ 전역 스케일 max/4096)
- down_proj: `v_input.weight` = 블록 Hadamard(1024) 행렬, 입력에 온라인 적용 (hadacore)

## MTP 추측 모델 (models/gemma4-31b-mtp, Gemma4AssistantForCausalLM)
- hidden 1024, 4층 (sliding×3, full×1), intermediate 8192, bf16
- 입력: concat(embed(token)×sqrt(5376), 본 모델 hidden(5376)) → pre_projection(10752→1024)
- 층: q_proj 만 (K/V 없음) — **본 모델 KV 를 공유**: sliding 층 → 본 모델 마지막 sliding 층(58), full 층 → 층 59
- 끝: norm → (a) lm_head (임베딩 묶임, 1024차원; 현재 int8 로 바꿔 씀) (b) post_projection(1024→5376) → 다음 추측 단계 hidden 입력
- KV 를 새로 쓰지 않음 ("positions and seq_lens stay fixed") — 추측 단계 의미 (위치·마스크) 는 구현 때 vLLM speculator 로 다시 확인할 것 (TODO)

## 정답 비교
- `tests/golden/golden.pt`: 소설 요청 16개, 배치 1·추측 없음 greedy 128 토큰 + 위치별 상위 20 logprob (vLLM 패치판)

## 정확성 확인 (2026-12-04, 1단계 ③) — [정정] 아래 비교의 기준은 enforce_eager vLLM 이었고 서빙 (inductor 컴파일) 경로가 아니었음.
지금은 vLLM 생성 코드를 그대로 써서 서빙과 출력 토큰이 같음 (README '현재 상태').
- 연산 단위 재생 비교 (`tests/op_replay.py`, vLLM 중간값 입력): 어텐션·KV 쓰기·Marlin 4종·Hadamard·정규화 모두 비트 동일.
- vLLM 과 맞춰야 했던 반올림 세부:
  - RoPE: cos/sin 표는 bf16 으로 저장, 회전 계산은 fp32, 마지막에 bf16 한 번 반올림 (모두 bf16 연산이면 0.27% 차이)
  - GELU×up: GELU(tanh) 결과를 bf16 으로 반올림한 뒤 up 과 곱함 (fp32 로 곱하면 26% 원소가 다름)
  - RMSNorm: fp32 로 정규화·가중치 곱 후 bf16 (vLLM CUDA 커널; IR 파이썬 연산 순서와 다름)
  - 남은 차이: q_norm 5e-6 (vLLM 내부 합산 순서), 무시 가능
- 전체 (`tests/test_golden.py`): 출력 구간 1등 일치 96.0%, |Δlogprob| 0.34.
  기준 (`tests/self_noise.py`): 같은 엔진에 임베딩 0.1% 원소 1ulp 변화 → 96.6%, 0.32.
  → int8 활성값 양자화로 미세 차이가 60층 동안 증폭되는 모델 고유 민감도. vLLM 과의 차이는 이 수준 = 같은 계산.

## MTP 추측 의미 (vLLM V2 runner, `target_dependent_ar/speculator.py` + `gemma4/speculator.py`, 확인함)
- 본 모델 forward 반환값 = 최종 norm **후** hidden → 이것이 추측 모델 입력 hidden.
- 검증 단계: 본 모델이 [마지막 확정 토큰 t0, 추측 d1, d2, d3] 를 위치 P..P+3 에 처리 (KV 4칸 기록) → 위치별 argmax a0..a3.
  수락: d1==a0, d2==a1, d3==a2 앞에서부터 연속으로 맞은 개수 n, 새로 확정 = a0..a_n (n+1 개).
- 추측 0단계: 입력 토큰 = a_n (새 마지막 토큰), hidden = 본 모델 hidden[P+n], 위치 P+n, seq_len = P+n+1 → 추측 1개
  (vLLM 은 모든 쿼리 위치에 대해 돌리지만 쓰는 건 마지막 확정 위치 하나뿐 — 추측 모델은 KV 를 안 쓰므로 하나만 돌려도 같음)
- 추측 1,2단계: 입력 토큰 = 직전 추측, hidden = 직전 단계 post_projection 출력, **위치·seq_len 고정** (advance_draft_positions=False)
- 추측 모델 어텐션: q 만, KV = 본 모델 층 58 (sliding) / 59 (full) 캐시, 같은 int4 커널
- 추측 수락 확인 (정답 프롬프트 12개 동시, greedy 128 토큰): vLLM 870/669 = 1.30 개/단계, 우리 엔진 1.32 개/단계 → 같음.
  (vLLM 위치별 수락 447/263/160)

## 1단계 ⑦⑧ 첫 실측 (2026-12-04)
- 소설 15장·동시 16 (vLLM 과 같은 테스트): **379 tok/s** (vLLM 512), 이름 568/574, 빈 줄 3, 오류 0. 서버 시작 약 40초.
- prefix 캐시 동작 (프리필 계산 6.85만 토큰, 재사용 3.66만 토큰), 선점 4회, 추측 수락 1.60/단계.
- 원인 후보: 프리필이 graph 없는 eager·생성과 따로 (약 1.4k tok/s 추정), 단계 사이 CPU 처리로 GPU 유휴, KV 부족 선점 → Nsight 로 확인.
- 섞인 단계 Nsight (2026-12-04): 512 토큰 단계당 GPU 약 350ms = Marlin 188ms (연산 한계, vLLM 동일) + 작은 PyTorch 연산 105ms + 어텐션 19ms.
  → RMSNorm·RoPE 는 torch.compile (원래와 비트 동일), GELU×up 은 vLLM C++ 커널과 같은 순서의 Triton 커널 (비트 동일, vLLM act0 100%).
  → 소설 테스트 444 tok/s (363 → 444), 이름 568/574, 정답 비교 96.5% (민감도 범위).
