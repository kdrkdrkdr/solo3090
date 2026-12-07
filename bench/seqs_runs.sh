#!/bin/bash
# 동시 요청 수 (SOLO_MAX_SEQS) 별 오프라인 177 요청 한 번씩. 인자: 동시 요청 수 목록 [환경변수=값 ...] (예: "20 24 32" SOLO_KV_BLOCKS=6000)
list=$1; shift
. "$(dirname "$0")/../tools/env.sh"
[ $# -gt 0 ] && export "$@"
cd "$SOLO_ROOT"
for n in $list; do
  SOLO_MAX_SEQS=$n "$PY" -u tests/test_vs_vllm_offline.py --out $O/seqs_$n.pt > $O/seqs_$n.log 2>&1
  echo "seqs $n: $(grep -a 'requests 177' $O/seqs_$n.log || tail -3 $O/seqs_$n.log)"
done
