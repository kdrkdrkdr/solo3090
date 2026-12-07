#!/bin/bash
# 행렬곱 커널 한 번의 L2 적중률·DRAM 읽기량 (ncu): bench/ncu_l2.sh <모양> <M> [커널 정규식]
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
"$NCU" -k "regex:${3:-w4a8_m}" --launch-skip 2 --launch-count 1 \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_read_lookup_hit.sum,lts__t_sectors_op_read_lookup_miss.sum,lts__t_sector_op_read_hit_rate.pct,lts__t_bytes.sum,gpu__time_duration.sum,l1tex__m_xbar2l1tex_read_bytes.sum \
  "$PY" bench/prof_w4a8.py $1 $2 2>&1 | grep -E "w4a8_m|dram__|lts__|gpu__time|l1tex__|rror" | cut -c1-150
