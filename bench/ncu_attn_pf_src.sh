#!/bin/bash
# 프리필 어텐션 커널 한 번의 명령별 표본 (어느 명령에서 시간이 가는지): bench/ncu_attn_pf_src.sh <sliding|global> <모양> <출력 이름> [bench 추가 인자...]
#   → <출력 이름>.ncu-rep, <출력 이름>.sass.txt (SASS 명령별 표본 수·실행 수), SOLO_ATTN_CUBIN 으로 다른 빌드
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
kind=$1; shape=$2; out=$3; shift 3
k=attn_pf_d256; [ "$kind" = global ] && k=attn_pf_d512
rm -f "$out.ncu-rep"
"$NCU" -k "regex:^$k\$" --launch-skip 2 --launch-count 1 --section SourceCounters --section WarpStateStats --warp-sampling-interval 0 -o "$out" \
  "$PY" bench/bench_attn_pf.py --only $kind --shapes $shape --once 3 "$@" 2>&1 | grep -E "rror|once|Saved" | cut -c1-200
"$NCU" --import "$out.ncu-rep" --page source --print-source sass --csv > "$out.sass.txt" 2>&1
wc -l "$out.sass.txt"; head -3 "$out.sass.txt" | cut -c1-600
