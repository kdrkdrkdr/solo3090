#!/bin/bash
# 전력의 데이터 의존성: 지속 부하 순전파 (M=64,128) 를 가중치 표현 (부호 있음 / 없음) × 활성값 분포별로
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
for x in randn pos lap zeros; do
  echo "== signed weights, x=$x"; SOLO_BENCH_X=$x $PY bench/bench_forward.py --ms 64,128 --sec 6 2>&1 | grep "M="
done
for x in randn lap; do
  echo "== unsigned weights (0..15), x=$x"; SOLO_BENCH_X=$x SOLO_W4A8_CUBIN="$SOLO_ROOT/build/w4a8_unsigned.cubin" $PY bench/bench_forward.py --ms 64,128 --sec 6 2>&1 | grep "M="
done
