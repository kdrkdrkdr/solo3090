#!/bin/bash
# 맨 앞 프리필 단계 (2..12) 를 두 버전에서 같은 조건으로 nsys 기록 (graph 노드 단위)
. "$(dirname "$0")/../tools/env.sh"
export SOLO_NSYS=1 SOLO_NVTX=1 SOLO_PROFILE=2,12
O="$SOLO_ROOT/bench"
for v in "$@"; do
  d="$SOLO_ROOT"; [ $v = marlin ] && d="$SOLO_ROOT/../solo3090_marlin"
  cd $d
  "$NSYS" profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/early_$v --force-overwrite=true "$PY" -u tests/test_vs_vllm_offline.py --prompts $O/out/novel_prompts.pt --ref $O/out/vllm_ref_offline.pt --out $O/out/early_$v.pt > $O/out/early_$v.log 2>&1
  "$NSYS" export -t sqlite -o $O/early_$v.sqlite -f true $O/early_$v.nsys-rep > /dev/null 2>&1
  taskkill //F //IM nsys.exe //T > /dev/null 2>&1
  echo "$v done"
done
