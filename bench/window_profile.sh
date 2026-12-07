#!/bin/bash
# 단계 구간 하나를 nsys (graph 노드 단위) 로 기록: bench/window_profile.sh <이름> <시작,끝 단계>
. "$(dirname "$0")/../tools/env.sh"
export SOLO_NSYS=1 SOLO_NVTX=1 SOLO_PROFILE=$2
O="$SOLO_ROOT/bench"
cd "$SOLO_ROOT"
"$NSYS" profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/$1 --force-overwrite=true "$PY" -u tests/test_vs_vllm_offline.py --out $O/out/$1.pt > $O/out/$1.log 2>&1
"$NSYS" export -t sqlite -o $O/$1.sqlite -f true $O/$1.nsys-rep > /dev/null 2>&1
taskkill //F //IM nsys.exe //T > /dev/null 2>&1
echo "$1 done"
