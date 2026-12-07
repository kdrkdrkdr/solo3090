#!/bin/bash
# KV 블록 수를 바꿔 가며 오프라인 테스트: 선점 수·tok/s·최대 VRAM. 인자: 블록 수들
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
for nb in "$@"; do
  (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/kv_mem_$nb.txt &)
  SOLO_KV_BLOCKS=$nb "$PY" -u tests/test_vs_vllm_offline.py --out $O/kv_$nb.pt > $O/kv_$nb.log 2>&1
  taskkill //F //IM nvidia-smi.exe > /dev/null 2>&1
  echo "blocks $nb: $(grep -a 'requests 177' $O/kv_$nb.log | sed -E 's/.*= ([0-9.]+) tok\/s, steps ([0-9]+).*preempted ([0-9]+), prefix-hit ([0-9]+), modes (.*)/\1 tok\/s steps \2 preempt \3 hit \4 \5/') max VRAM $(sort -n $O/kv_mem_$nb.txt | tail -1) MiB $(grep -a -c 'OutOfMemory' $O/kv_$nb.log) OOM"
done
