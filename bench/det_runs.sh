#!/bin/bash
# 결정성 확인: 같은 설정으로 두 번 돌려 출력이 같은지. 인자: 이름 [환경변수=값 ...]
name=$1; shift
. "$(dirname "$0")/../tools/env.sh"
[ $# -gt 0 ] && export "$@"
cd "$SOLO_ROOT"
for i in 1 2; do
  "$PY" -u tests/test_vs_vllm_offline.py --out $O/det_${name}_$i.pt > $O/det_${name}_$i.log 2>&1
  grep -a "requests 177" $O/det_${name}_$i.log | sed -E 's/.*output tokens ([0-9]+).*= ([0-9.]+) tok.*preempted ([0-9]+).*/'"$name run $i"': tokens \1  \2 tok\/s  preempt \3/'
done
"$PY" -c "
import torch
a=torch.load(r'bench/out/det_${name}_1.pt')['outs']; b=torch.load(r'bench/out/det_${name}_2.pt')['outs']
print('$name: identical requests between the two runs:', sum(x==y for x,y in zip(a,b)), '/', len(a))" 2>&1 | grep -v Warn
