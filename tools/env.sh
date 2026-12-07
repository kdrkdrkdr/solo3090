#!/bin/bash
# bench/·tools/ 스크립트가 공통으로 읽는 환경. 경로는 저장소 위치에서 계산하고, 기계마다 다른 값은
# tools/env.local.sh (git 밖) 또는 환경 변수로 줌:
#   SOLO_PY        엔진용 파이썬 (기본: python)
#   SOLO_CLIENT_PY 소설 HTTP 시험 클라이언트용 파이썬 (기본: SOLO_PY)
#   SOLO_CUDA_HOME vLLM 이 찾는 CUDA_HOME (선택)
#   SOLO_NSYS_EXE / SOLO_NCU_EXE  Nsight Systems / Compute 실행 파일 (기본: PATH 의 nsys / ncu)
SOLO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$SOLO_ROOT/tools/env.local.sh" ] && . "$SOLO_ROOT/tools/env.local.sh"
PY="${SOLO_PY:-python}"
CLIENT_PY="${SOLO_CLIENT_PY:-$PY}"
NSYS="${SOLO_NSYS_EXE:-nsys}"   # (SOLO_NSYS 는 엔진의 "nsys 아래에서 실행" 표시라 다른 이름)
NCU="${SOLO_NCU_EXE:-ncu}"
O="$SOLO_ROOT/bench/out"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 VLLM_MARLIN_INPUT_DTYPE=int8
[ -n "$SOLO_CUDA_HOME" ] && export CUDA_HOME="$SOLO_CUDA_HOME"
mkdir -p "$O"
