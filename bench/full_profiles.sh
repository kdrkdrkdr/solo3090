#!/bin/bash
# 전체 실행 nsys (graph 단위 기록) : Marlin 버전 (../solo3090_marlin) 과 현재 버전
. "$(dirname "$0")/../tools/env.sh"
export SOLO_NSYS=1 SOLO_NVTX=1 SOLO_PROFILE=1,100000
O="$SOLO_ROOT/bench"
for v in "$@"; do
  d="$SOLO_ROOT"; [ $v = marlin ] && d="$SOLO_ROOT/../solo3090_marlin"
  cd $d
  "$NSYS" profile -t cuda,nvtx --cuda-graph-trace=graph --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/full_$v --force-overwrite=true "$PY" -u tests/test_vs_vllm_offline.py --prompts $O/out/novel_prompts.pt --ref $O/out/vllm_ref_offline.pt --out $O/out/full_$v.pt > $O/out/full_$v.log 2>&1
  "$NSYS" export -t sqlite -o $O/full_$v.sqlite -f true $O/full_$v.nsys-rep > /dev/null 2>&1
  echo "$v done"
done
