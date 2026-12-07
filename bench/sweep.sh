#!/bin/bash
# 설정 조합별 오프라인 177 요청 한 번씩. 인자: "동시요청:추측수[:KV블록] ..." [환경변수=값 ...]   예: bench/sweep.sh "16:3 20:2:6800"
list=$1; shift
. "$(dirname "$0")/../tools/env.sh"
[ $# -gt 0 ] && export "$@"
cd "$SOLO_ROOT"
for c in $list; do
  IFS=: read n s kv <<< "$c"
  tag=n${n}_s${s}_kv${kv:-def}
  env SOLO_MAX_SEQS=$n SOLO_NUM_SPEC=$s ${kv:+SOLO_KV_BLOCKS=$kv} "$PY" -u tests/test_vs_vllm_offline.py --out $O/sw_$tag.pt > $O/sw_$tag.log 2>&1
  echo "$tag: $(grep -a 'requests 177' $O/sw_$tag.log | sed -E 's/requests 177 output tokens ([0-9]+) in ([0-9.]+)s = ([0-9.]+) tok.s, steps ([0-9]+), accept.verify ([0-9.]+), preempted ([0-9]+).*modes (.*)/\3 tok\/s  tokens \1  steps \4  accept \5  preempt \6  \7/' || true) $(grep -a -m1 'Error\|error' $O/sw_$tag.log | cut -c1-150)"
done
