"""소설 속도 시험 (scripts/distill/novel_speed31.py --chapters 15, seed 0) 과 같은 요청을 서버와 같은 방식으로 토큰화해 저장.
vLLM 오프라인 기준 실행 (tools/vllm_ref_offline.py) 과 우리 엔진 (tests/test_vs_vllm_offline.py) 이 같은 입력을 씀.
소설 원문은 재배포 금지 → bench/out/ (git 밖) 에만 저장.
"""
import argparse
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "scripts", "distill"))
import novel_speed31 as N  # noqa: E402
from solo3090.config import MAX_MODEL_LEN, MODEL_DIR  # noqa: E402
from solo3090.server import clamp_max_tokens, render_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--chapters", type=int, default=15)
ap.add_argument("--lines", type=int, default=12)
ap.add_argument("--maxc", type=int, default=900)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(ROOT, "bench/out/novel_prompts.pt"))
a = ap.parse_args()

import pyarrow.dataset as ds  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

R = N.ROOT
ex = set(pq.read_table(R / "work/db/ja_corpus/selection/exclude_hameln_original.parquet", columns=["work_id"])["work_id"].to_pylist())
fmap = pq.read_table(R / "work/db/ja_corpus/names/franchise_work_map.parquet").to_pylist()
have = {p.stem for p in N.CANON.glob("*.tsv")}
cand = [(r["work_id"], r["key"]) for r in fmap if r["subset"] == "Hameln" and r["work_id"] not in ex and r["key"] in have]
rng = random.Random(a.seed)
rng.shuffle(cand)
pick = dict(cand[: a.chapters * 3])
d = ds.dataset(R / "work/db/ja_corpus/source=hf_jnovels_Hameln", format="parquet")
t = d.to_table(columns=["id", "work_id", "text", "len_chars"], filter=ds.field("work_id").isin(list(pick)))
rows = [r for r in t.to_pylist() if r["text"] and 1500 <= (r["len_chars"] or 0) <= 12000]
rng.shuffle(rows)
seen, chosen = set(), []
for r in rows:
    if r["work_id"] in seen:
        continue
    seen.add(r["work_id"]); chosen.append(r)
    if len(chosen) >= a.chapters:
        break
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
canon_cache, reqs = {}, []
for r in chosen:
    key = pick[r["work_id"]]
    if key not in canon_cache:
        canon_cache[key] = N.load_canon(key)
    for k, ls in enumerate(N.chunks(r["text"], a.lines, a.maxc)):
        names = N.names_in("\n".join(ls), canon_cache[key])
        nl = "\n".join(f"{j} → {kk}" for j, kk in names) or "(なし)"
        body_lines = "\n".join(f"{i + 1}: {l}" for i, l in enumerate(ls))
        user = f"# 固有名詞リスト\n{nl}\n\n# 原文\n{body_lines}"
        body = {"max_tokens": max(256, sum(len(l) for l in ls) * 3 + 64),
                "messages": [{"role": "system", "content": N.SYSTEM}, {"role": "user", "content": user}],
                "chat_template_kwargs": {"enable_thinking": False}}
        ids = render_prompt(tok, body)
        reqs.append({"prompt_ids": ids, "max_tokens": clamp_max_tokens(body["max_tokens"], len(ids), MAX_MODEL_LEN)})
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save(reqs, a.out)
print(f"requests {len(reqs)}  prompt tokens {sum(len(r['prompt_ids']) for r in reqs)}  -> {a.out}")
