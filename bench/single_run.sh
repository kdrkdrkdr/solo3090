#!/bin/bash
# 동시 요청 1 개 (채팅처럼 하나씩): 소설 요청 앞 n 개를 차례로. 인자: 추측 수 [n]
. "$(dirname "$0")/../tools/env.sh"
export SOLO_STEPTIME=1
cd "$SOLO_ROOT"
SOLO_MAX_SEQS=1 SOLO_NUM_SPEC=$1 "$PY" -u tests/test_vs_vllm_offline.py --n ${2:-8} --ref none --out $O/single_s$1.pt > $O/single_s$1.log 2>&1
grep -a "requests " $O/single_s$1.log | cut -c1-200
"$PY" -c "
import torch
st=torch.load(r'bench/out/single_s$1.pt.steps')
f=[ms for m,t,ms in st if m=='full']; e=[(t,ms) for m,t,ms in st if m!='full']
print(f'decode steps {len(f)}  mean {sum(f)/len(f):.2f} ms/step | prefill steps {len(e)}  mean {sum(x[1] for x in e)/len(e):.1f} ms for {sum(x[0] for x in e)/len(e):.0f} tokens')" 2>&1 | grep -v Warn
