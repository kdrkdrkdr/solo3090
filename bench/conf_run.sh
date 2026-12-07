#!/bin/bash
# 분석용: 추측 토큰 확신도 + 검증 결과 기록 (bench/out/conf.pt.conf)
. "$(dirname "$0")/../tools/env.sh"
export SOLO_CONFLOG=1 SOLO_DRAFT_HEAD_FULL=1 "$@"
cd "$SOLO_ROOT"
"$PY" -u tests/test_vs_vllm_offline.py --out $O/conf.pt > $O/conf.log 2>&1
grep -a 'requests 177' $O/conf.log || tail -5 $O/conf.log
