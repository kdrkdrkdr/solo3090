"""오프라인 출력 (.pt, 요청 순서대로 토큰 번호) 에 소설 테스트와 같은 품질 지표를 계산 (빈 줄 / 가나 잔존 / 이름 적중).
원문 줄·이름 목록은 HTTP 소설 테스트 출력 (jsonl, 같은 요청 순서) 에서 가져옴.
사용: python tools/novel_metrics.py <meta.jsonl> a.pt [b.pt ...]"""
import json
import re
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("tools", 1)[0])
from solo3090.config import MODEL_DIR  # noqa: E402

meta = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
for p in sys.argv[2:]:
    outs = torch.load(p)["outs"]
    assert len(outs) == len(meta), (len(outs), len(meta))
    miss = kana = nm_tot = nm_ok = nlines = 0
    for r, ids in zip(meta, outs):
        txt = tok.decode(ids, skip_special_tokens=True)
        out = {}
        for l in txt.split("\n"):
            m = re.match(r"\s*(\d+)\s*[:：]\s*(.*)", l)
            if m:
                out[int(m.group(1))] = m.group(2).strip()
        hyp = [out.get(i + 1, "") for i in range(len(r["lines"]))]
        nlines += len(hyp)
        miss += sum(1 for h in hyp if not h)
        kana += sum(1 for h in hyp if re.search(r"[぀-ヿ]", h))
        joined = "\n".join(hyp)
        for ja, ko in r["names"]:
            nm_tot += 1
            nm_ok += ko in joined
    print(f"{p.split('/')[-1]:28s} tokens {sum(len(x) for x in outs):6d}  lines {nlines}  empty {miss}  kana_left {kana}  name_hit {nm_ok}/{nm_tot}")
