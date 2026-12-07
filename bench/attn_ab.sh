#!/bin/bash
# 이전 프리필 어텐션 커널 vs 새 커널을 같은 시간대에 번갈아 두 번씩 (기본 설정, 오프라인 177)
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
for i in 1 2; do
  for v in prepair new; do
    if [ $v = prepair ]; then export SOLO_ATTN_CUBIN="$SOLO_ROOT/build/attn_int4_prepair.cubin"; else unset SOLO_ATTN_CUBIN; fi
    "$PY" -u tests/test_vs_vllm_offline.py --ref none --out $O/ab_${v}_$i.pt > $O/ab_${v}_$i.log 2>&1
    echo "$v run $i: $(grep -a 'requests 177' $O/ab_${v}_$i.log | sed -E 's/.*= ([0-9.]+) tok.*/\1 tok\/s/')"
  done
done
