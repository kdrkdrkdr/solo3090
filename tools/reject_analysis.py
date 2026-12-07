"""추측 토큰이 어디서 왜 거절되는가 (SOLO_CONFLOG=1 기록 + 프롬프트 + 출력).
평가 대상 = "앞 추측이 모두 수락된" 추측 토큰 (위치 j <= 수락 수). 그 자리의 정답 = 본 모델 argmax a_j.
 A. 위치별 수락률   B. 거절된 자리의 정답이 추측 모델 2~5 위에 있었나   C. 정답 토큰 종류별 수락률·거절 비중
 D. n-gram 복사 제안 (프롬프트 + 앞 출력에서 같은 n 토큰 뒤에 온 토큰) 이 맞혔을 비율, 추측 모델과의 보완성
실행: python tools/reject_analysis.py bench/out/conf.pt [bench/out/novel_prompts.pt]"""
import collections
import os
import sys
import unicodedata

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from solo3090.config import MODEL_DIR  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "bench/out/conf.pt")
prompts = torch.load(sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "bench/out/novel_prompts.pt"))
outs = torch.load(out_path)["outs"]
log = torch.load(out_path + ".conf")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)

latest, emitted = {}, collections.Counter()
rec = []            # (rid, 출력 위치, j, 추측, 정답, 1 위 확률, 정답의 추측 모델 순위 (1..5, 6 = 밖), 2 위 확률)
bad = tot = 0
for e in log:
    if e[0] == "V":
        _, slots, kind, nspec, acc, order, res = e
        for i, rid in enumerate(order):
            s, kd, ns, k = int(slots[i]), int(kind[i]), int(nspec[i]), int(acc[i])
            a = res[i, :-1].tolist()
            if kd == 0:
                continue
            if kd == 2 and ns == 3 and s in latest:
                conf, d, tid, tp, alt = latest[s]
                for j in range(min(k, 2) + 1):
                    y = a[j]
                    tot += 1
                    p = emitted[rid] + j
                    if p >= len(outs[rid]) or outs[rid][p] != y:
                        bad += 1
                    ids = tid[j].tolist()
                    rank = ids.index(y) + 1 if y in ids else 6
                    rec.append((rid, p, j, int(d[j]), y, float(conf[j, 1]), rank, float(tp[j, 1]), int(alt[j])))
            emitted[rid] += (k + 1) if kd == 2 else 1
    else:
        _, slots, conf, d_out, tid, tp, alt = e
        for i, s in enumerate(slots.tolist()):
            if s >= 0:
                latest[s] = (conf[i], d_out[i], tid[i], tp[i], alt[i])
print(f"평가 대상 추측 토큰 {tot} 개 (기록과 출력이 어긋난 것 {bad} — 0 에 가까워야 함)")
R = np.array([(r[0], r[1], r[2], r[3], r[4], r[6]) for r in rec], dtype=np.int64)
P1 = np.array([r[5] for r in rec])
ok = R[:, 3] == R[:, 4]
print("\nA. 위치별 수락률: " + "  ".join(f"추측 {j}: {ok[R[:, 2] == j].mean() * 100:.1f}% ({(R[:, 2] == j).sum()})" for j in range(3)) + f"  전체 {ok.mean() * 100:.1f}%")

ALT = np.array([r[8] for r in rec])
if ALT.any():       # SOLO_DRAFT_HEAD_FULL=1 로 돌린 기록: 추측 모델 출력층을 int8 로 줄인 것이 수락률을 깎는가
    okf = ALT == R[:, 4]
    print(f"   추측 모델 출력층 int8 (지금) 수락 {ok.mean() * 100:.2f}%  /  bf16 원본이었다면 {okf.mean() * 100:.2f}%  (두 출력층이 다른 토큰을 고른 비율 {np.mean(ALT != R[:, 3]) * 100:.2f}%)")
rj = ~ok
rank = R[:, 5]
print(f"\nB. 거절 {rj.sum()} 건에서 정답의 추측 모델 순위: " + "  ".join(f"{n} 위 {np.mean(rank[rj] == n) * 100:.1f}%" for n in (2, 3, 4, 5)) + f"  5 위 밖 {np.mean(rank[rj] == 6) * 100:.1f}%")
for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)):
    m = (P1 >= lo) & (P1 < hi)
    print(f"   1 위 확률 [{lo:.2f},{hi:.2f}): 비중 {m.mean() * 100:4.1f}%  수락 {ok[m].mean() * 100:5.1f}%  거절 중 정답이 2 위 {np.mean(rank[m & rj] == 2) * 100:5.1f}%  "
          f"(2 위까지 검증하면 이 구간 적중 {np.mean(rank[m] <= 2) * 100:5.1f}%)")


def cls(t):
    s = tok.decode([t])
    st = s.strip()
    if s == "" or t in tok.all_special_ids:
        return "특수"
    if st == "":
        return "공백·줄바꿈"
    c = st[0]
    if "가" <= c <= "힣":
        return "한글"
    if c.isdigit():
        return "숫자"
    if c.isascii() and c.isalpha():
        return "라틴"
    if "぀" <= c <= "ヿ" or "一" <= c <= "鿿":
        return "가나·한자"
    if unicodedata.category(c).startswith("P") or unicodedata.category(c).startswith("S"):
        return "문장부호"
    return "기타"


cache = {}
C = np.array([cache.setdefault(int(t), cls(int(t))) for t in R[:, 4]])
print("\nC. 정답 토큰 종류별: 비중 / 수락률 / 전체 거절에서 차지하는 몫")
for k in sorted(set(C), key=lambda k: -(C == k).sum()):
    m = C == k
    print(f"   {k:8s} {m.mean() * 100:5.1f}%  수락 {ok[m].mean() * 100:5.1f}%  거절 몫 {(m & rj).sum() / rj.sum() * 100:5.1f}%")
# 한글 토큰: 낱말 처음 (앞에 공백) / 낱말 중간
sp = np.array([tok.decode([int(t)]).startswith(" ") for t in R[:, 4]])
hg = C == "한글"
print(f"   한글 낱말 처음 (공백으로 시작): 비중 {np.mean(hg & sp) * 100:.1f}% 수락 {ok[hg & sp].mean() * 100:.1f}% | 낱말 중간·붙여 쓴 것: 비중 {np.mean(hg & ~sp) * 100:.1f}% 수락 {ok[hg & ~sp].mean() * 100:.1f}%")

# D. n-gram 복사 제안
full = [list(p["prompt_ids"]) for p in prompts]
plen = [len(x) for x in full]
for i, o in enumerate(outs):
    full[i] = full[i] + list(o)


def ngram(seq, end, n):
    """seq[:end] 의 마지막 n 토큰이 그 전에 (가장 최근에) 나온 곳 다음 토큰. 없으면 None."""
    if end < n + 1 or end > len(seq):
        return None
    key = seq[end - n:end]
    for st in range(end - n - 1, -1, -1):
        if seq[st:st + n] == key:
            return seq[st + n]
    return None


print("\nD. n-gram 복사 제안 (프롬프트 + 앞 출력에서 같은 n 토큰 다음에 온 토큰)")
for n in (4, 3, 2, 1):
    pred = np.array([(-1 if (g := ngram(full[r[0]], plen[r[0]] + r[1], n)) is None else g) for r in R])
    have = pred >= 0
    hit = pred == R[:, 4]
    print(f"   n={n}: 일치 구간 있음 {have.mean() * 100:5.1f}%  그때 적중 {hit[have].mean() * 100:5.1f}% | 추측 모델이 거절된 자리 중 n-gram 이 맞힌 것 {np.mean(hit[rj]) * 100:5.1f}%"
          f" | 추측 모델이 맞힌 자리에서 n-gram 이 있고 틀린 것 {np.mean(have[ok] & ~hit[ok]) * 100:5.1f}%")
    for th in (0.5, 0.8):
        low = P1 < th
        sw = low & have                       # 확신도가 낮고 n-gram 이 있으면 n-gram 으로 바꾼다면
        gain = (sw & rj & hit).sum() - (sw & ok & ~hit).sum()
        print(f"        확신도 < {th} 이고 n-gram 있으면 교체: 대상 {sw.mean() * 100:4.1f}%  얻음 {(sw & rj & hit).sum()}  잃음 {(sw & ok & ~hit).sum()}  → 수락률 {ok.mean() * 100:.1f}% → {(ok.sum() + gain) / len(ok) * 100:.1f}%")
