#!/bin/bash
# 기본 설정 한 번 실행 → 기준 출력 (인자, 기본 bench/out/det_n21s2_1.pt) 과 요청별로 같은지
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
"$PY" -u tests/test_vs_vllm_offline.py --out $O/default_check.pt > $O/default_check.log 2>&1
grep -a "requests 177\|vram:" $O/default_check.log | cut -c1-200
"$PY" -c "
import torch
a=torch.load(r'bench/out/default_check.pt')['outs']; b=torch.load(r'${1:-bench/out/det_n21s2_1.pt}')['outs']
print('default vs reference: identical requests', sum(x==y for x,y in zip(a,b)), '/', len(a))" 2>&1 | grep -v Warn
