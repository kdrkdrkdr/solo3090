#!/bin/bash
# 활성값의 순서·분포에 따른 지속 부하 행렬곱 시간 (값 집합은 같고 순서만 다른 경우 포함)
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
for x in randn sorted abssorted g32sorted colsame sparse; do
  echo "== x=$x"; SOLO_BENCH_X=$x "$PY" bench/bench_forward.py --ms 64,128 --sec 6 2>&1 | grep "M="
done
