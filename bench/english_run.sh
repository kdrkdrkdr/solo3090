#!/bin/bash
# 영어 프롬프트 32 개로 수락률 확인 (작업 탓 / 엔진 탓 가리기). 확신도 기록 포함.
. "$(dirname "$0")/../tools/env.sh"
export SOLO_CONFLOG=1 "$@"
cd "$SOLO_ROOT"
"$PY" -u tests/test_vs_vllm_offline.py --prompts $O/english_prompts.pt --ref none --out $O/english.pt > $O/english.log 2>&1
grep -a 'requests ' $O/english.log || tail -5 $O/english.log
"$PY" tools/conf_analysis.py $O/english.pt.conf 2>&1 | grep -v "Warn\|FlashInfer" | head -8
