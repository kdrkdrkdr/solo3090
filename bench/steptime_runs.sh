#!/bin/bash
# 단계별 GPU 시간 계측 실행: 인자 = marlin / ours 중 원하는 것들
. "$(dirname "$0")/../tools/env.sh"
export SOLO_STEPTIME=1
for v in "$@"; do
  d="$SOLO_ROOT"; [ $v = marlin ] && d="$SOLO_ROOT/../solo3090_marlin"
  cd $d && "$PY" -u tests/test_vs_vllm_offline.py --prompts $O/novel_prompts.pt --ref $O/vllm_ref_offline.pt --out $O/st_$v.pt > $O/st_$v.log 2>&1
  grep -a "requests 177" $O/st_$v.log | cut -c1-120
done
