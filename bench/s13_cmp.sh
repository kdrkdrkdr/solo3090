#!/bin/bash
# 스케일 13 비트 묶기의 커널 비용 (시간 측정용 변형 build/w4a8_s13.cubin, 결과는 틀림) vs 기본 — 지속 부하
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
for rep in 1 2; do
  echo "== default"; "$PY" bench/bench_forward.py --ms 64,128,512 --sec 6 2>&1 | grep "M="
  echo "== 13-bit unpack (timing only)"; SOLO_W4A8_CUBIN="$SOLO_ROOT/build/w4a8_s13.cubin" "$PY" bench/bench_forward.py --ms 64,128,512 --sec 6 2>&1 | grep "M="
done
