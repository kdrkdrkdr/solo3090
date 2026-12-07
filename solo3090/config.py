"""엔진 설정. 모델·양자화 형식은 vLLM 서빙 설정 (scripts/distill/serve31_vllm.sh) 과 같고, 동시 요청·추측 수·KV 크기는 3090 에 맞춰 조정함."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models/gemma4-31b-w4a8")        # 본 모델 (W4A8 + int8 임베딩 + down_proj Hadamard)
DRAFTER_DIR = os.path.join(ROOT, "models/gemma4-31b-mtp")       # MTP 추측 모델
MODEL_NAME = "gemma4-31b"                                       # API 의 model 이름

MAX_MODEL_LEN = 8192          # 프롬프트 + 출력 최대 토큰
MAX_BATCH_TOKENS = 512        # 한 단계 토큰 예산 (max_num_scheduled_tokens)
# 동시 요청 × (1 + 추측 수) = 생성 단계의 검증 행 수. 행렬곱 커널은 64 행까지가 가장 유리하고 (그 위는 다른 타일 구성),
# 추측 행은 뒤로 갈수록 토큰이 나올 확률이 떨어짐 (소설 번역 실측: 75% → 52% → 35%). 그래서 같은 64 행을 더 많은 요청에 나눠 줌:
#   16 요청 × 4 행 (vLLM 서빙 설정, 1·2단계 기준)  614.6 tok/s
#   21 요청 × 3 행 (고정)                           668 → 671 tok/s (새 프리필 어텐션)
#   26 요청, 추측 3 개, 64 행을 확신도 순으로 배분 (기본, runner.py SOLO_DYN) 700 tok/s (KV 7800 + packed 배치, 선점 0)
# vLLM 과 같은 설정으로 되돌리려면 SOLO_MAX_SEQS=16 SOLO_NUM_SPEC=3 SOLO_DYN=0 SOLO_KV_LAYOUT=old. 어텐션 커널 한도는 요청 32 개.
MAX_NUM_SEQS = int(os.environ.get("SOLO_MAX_SEQS", "26"))    # 동시 요청
NUM_SPEC = int(os.environ.get("SOLO_NUM_SPEC", "3"))         # MTP 추측 토큰 수 (검증 단계 = 요청당 최대 1 + NUM_SPEC 토큰)
# KV 풀 블록 수 (블록 = 16 토큰 × 10 층 = 675,840 B). vLLM 재현 값은 4734 (= 3.2e9 B). 요청 하나가 약 320 블록을 쓰므로
# 동시 요청 수는 사실상 이 값이 정함 (모자라면 선점 → 프리필 재계산). VRAM 을 정리해 늘려 옴:
#   5700: W4A8 작업 버퍼 공유   6800: RoPE 표 8,192 위치만 + 가중치 버퍼 하나 + KV 풀을 추측 모델 뒤에 할당 + 작은 프리필 graph 끔
#   7800: mem_get_info 여유는 0 으로 보이지만 실제로는 약 0.5 GiB 더 잡힘 (tools/vram_limit.py) → 그 0.5 GiB 를 안전 여유로 남긴 값
KV_BLOCKS = int(os.environ.get("SOLO_KV_BLOCKS", "7800"))
# KV 풀 배치 (solo3090/model.py _alloc_kv). KV_BLOCKS 는 어느 배치든 "675,840 B 단위의 풀 크기" 로 같은 뜻 (풀 바이트가 같음).
#   old    : vLLM 과 같은 6 그룹 × 10 층, 블록 = 10 page = 675,840 B (full 그룹 블록은 page 마다 절반이 빈 칸)
#   packed : 11 그룹, 블록 = 5 page = 337,920 B (블록 수 = 2 × KV_BLOCKS). sliding 10 그룹 × 5 층, full 10 층은 page 하나에 2 층씩
KV_LAYOUT = os.environ.get("SOLO_KV_LAYOUT", "packed")     # packed 로 같은 풀에 요청 26 개가 선점 없이 들어감
assert KV_LAYOUT in ("old", "packed"), f"SOLO_KV_LAYOUT={KV_LAYOUT!r} (old 또는 packed)"
BLOCK_SIZE = 16               # KV 블록 토큰 수

EOS = (1, 106, 50)            # generation_config.json eos_token_id (1 = 토크나이저 eos)
