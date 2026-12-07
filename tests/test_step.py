"""단계 경계 커널 (csrc/step.cu, SOLO_STEP=fused) == 기준 경로 (runner.py 의 _prepare_inputs + _sample + _propose) 인가?

모델 없이 Runner 의 버퍼만 만들어, 무작위 배치 (생성 단계·패딩 있는 생성 단계·섞인 단계·프리필) 와 무작위 요청 상태로
두 경로를 돌린 뒤 모든 버퍼 (본 모델 입력, 요청 상태, 결과, 추측 모델 입력) 를 비트 단위로 비교. 본 모델·출력층·추측 graph 는
가짜 (정해진 argmax, 정해진 추측 토큰). 실행: tools/gpu.sh python tests/test_step.py [--trials 300]
"""
import argparse
import collections
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from solo3090 import runner as RN  # noqa: E402
from solo3090 import step  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=300)
a = ap.parse_args()
dev = "cuda"
R, G, H, T, MB, S = 16, 6, 5376, RN.MAX_TOKENS, 512, 3
Q = S + 1

# Runner.__init__ 의 버퍼만 (모델·graph 없이)
r = RN.Runner.__new__(RN.Runner)
r.R, r.S, r.Q, r.G, r.bs, r.max_blocks, r.max_len, r.dev = R, S, Q, G, 16, MB, 8192, dev
z = lambda *shape, dt=torch.long: torch.zeros(*shape, dtype=dt, device=dev)
r.last_sampled, r.drafts, r.num_computed = z(R), z(R, S), z(R)
r.table = z(G, R, MB, dt=torch.int32)
r.h2d_bufs = [torch.zeros(1 << 14, dtype=torch.int64).pin_memory() for _ in range(3)]
r.h2d_event, r.h2d_k = [None] * 3, 0
r.ids, r.pos = z(T), z(T)
r.slots = torch.full((G, T), -1, dtype=torch.long, device=dev)
r.cu, r.seq_lens = z(R + 1, dt=torch.int32), z(R, dt=torch.int32)
r.batch_table = z(G, R, MB, dt=torch.int32)
r.hidden = z(T, H, dt=torch.bfloat16)
r.d_tok, r.d_pos = z(R), z(R)
r.d_hid = z(R, H, dt=torch.bfloat16)
r.d_seq_lens, r.d_cu = z(R, dt=torch.int32), z(R + 1, dt=torch.int32)
r.d_table = z(G, R, MB, dt=torch.int32)
r.d_out = z(R, S)
r.result_host = [torch.zeros(R, Q + 1, dtype=torch.long).pin_memory() for _ in range(2)]
r.result_k = 0
r.mode_count = collections.Counter()
r.trace = None
r.stepk = step.kernels()
r.first_pos, r.res_g = z(R), z(R, Q + 1)
r.d_slots = torch.full((R,), -1, dtype=torch.long, device=dev)
r.draft_graphs = {n: types.SimpleNamespace(replay=lambda: None) for n in RN.DRAFT_REQS}

STATE = ("last_sampled", "drafts", "num_computed", "ids", "pos", "slots", "cu", "seq_lens", "batch_table", "d_tok", "d_pos",
         "d_hid", "d_seq_lens", "d_cu", "d_table")
rng = np.random.default_rng(0)
gen = torch.Generator(device=dev).manual_seed(0)
ri = lambda hi, *shape, dt=torch.long: torch.randint(0, hi, shape, generator=gen, device=dev, dtype=dt)


def make_out(kind):
    """가짜 스케줄러 출력: 검증 요청 (4 토큰, 추측 3) 과 프리필 조각을 섞음."""
    if kind == "full":
        nv, npre = int(rng.integers(1, R + 1)), 0
    elif kind == "mixed":
        nv = int(rng.integers(0, R))
        npre = int(rng.integers(1, R - nv + 1))
    else:
        nv, npre = 0, int(rng.integers(1, 5))
    out = types.SimpleNamespace(num_scheduled_tokens={}, scheduled_spec_decode_tokens={}, reqs={})
    slots = rng.permutation(R)
    r.slot_of = {}
    budget = T - nv * Q
    rids = list(rng.permutation(nv + npre))
    for j, rid in enumerate(rids):
        rid = int(rid) + 1000
        r.slot_of[rid] = int(slots[j])
        if j < nv:
            # 드물게 추측이 3 개보다 적은 검증 요청 (출력 한도 근처) → 생성 graph 가 아닌 경로
            ns = S if kind == "full" or rng.random() < 0.9 else int(rng.integers(1, S))
            out.num_scheduled_tokens[rid] = ns + 1
            out.scheduled_spec_decode_tokens[rid] = [-1] * ns
            out.reqs[rid] = (types.SimpleNamespace(all_token_ids=[]), 0)
        else:
            big = kind == "prefill" or rng.random() < 0.3
            n = int(rng.integers(1, max(2, min(budget - (nv + npre - j), 200 if big else 20))))
            budget -= n
            c = int(rng.integers(0, 3000))
            total = c + n + (0 if rng.random() < 0.5 else int(rng.integers(1, 50)))     # 조각 마지막 / 중간
            out.num_scheduled_tokens[rid] = n
            out.reqs[rid] = (types.SimpleNamespace(all_token_ids=list(rng.integers(0, 262144, total))), c)
    return out


def fake_head(b):
    """정해진 argmax: 검증 요청의 행 j 는 70% 확률로 다음 추측 토큰과 같게 (수락), 아니면 다른 값."""
    La = b["La"]
    a_ = ri(262144, La)
    ids, cu, n, ns = r.ids.tolist(), b["cu_np"], b["n_np"], b["ns_np"]
    start = 0
    u = rng.random(La)
    for i in range(b["nr"]):
        if ns[i] > 0:
            for j in range(int(n[i]) - 1):
                if u[start + j] < 0.7:
                    a_[start + j] = ids[int(cu[i]) + 1 + j]
            start += int(n[i])
        else:
            start += 1
    return a_


def snap():
    torch.cuda.synchronize()
    return {k: getattr(r, k).clone() for k in STATE}


bad = collections.Counter()
modes = collections.Counter()
with torch.inference_mode():
    for trial in range(a.trials):
        # 무작위 요청 상태·블록표·hidden·추측 토큰, 출력 버퍼에는 쓰레기 값
        r.last_sampled.copy_(ri(262144, R))
        r.drafts.copy_(ri(262144, R, S))
        r.num_computed.copy_(ri(7000, R))
        r.table.copy_(ri(5000, G, R, MB, dt=torch.int32))
        r.hidden.view(torch.int16).copy_(ri(30000, T, H, dt=torch.int16))
        r.d_out.copy_(ri(262144, R, S))
        for k in ("ids", "pos", "slots", "d_tok", "d_pos"):
            getattr(r, k).copy_(ri(1000, *getattr(r, k).shape))
        for k in ("cu", "seq_lens", "batch_table", "d_seq_lens", "d_cu", "d_table"):
            getattr(r, k).copy_(ri(1000, *getattr(r, k).shape, dt=torch.int32))
        r.d_hid.view(torch.int16).copy_(ri(30000, R, H, dt=torch.int16))
        s0 = snap()
        out = make_out(("full", "mixed", "prefill")[trial % 3])
        b = r._build_batch(out)
        modes[b["mode"]] += 1
        nr, nrd = b["nr"], RN._round_up(RN.DRAFT_REQS, b["nr"])
        # 기준 경로
        r._prepare_inputs(b)
        a_fixed = fake_head(b)
        r.head = lambda hl: a_fixed
        res, b["accepted"], b["new_last"] = r._sample(b)
        r._propose(b)
        s1 = snap()
        h1 = res.host.clone()
        # 합친 경로 (같은 처음 상태에서)
        for k in STATE:
            getattr(r, k).copy_(s0[k])
        r._prepare_fused(b)
        res = r._sample_propose_fused(b)
        r.stepk["store"].launch(1, 256, 0, r.d_out.data_ptr(), r.d_slots.data_ptr(), r.drafts.data_ptr(), 0, 0, nrd, S, r.R)
        s2 = snap()
        h2 = res.host.clone()
        for k in STATE:
            if not torch.equal(s1[k], s2[k]):
                bad[k] += 1
        if not torch.equal(h1, h2):
            bad["result"] += 1
        if not torch.equal(r.d_slots[nr:], torch.full_like(r.d_slots[nr:], -1)):
            bad["d_slots"] += 1
print(f"trials {a.trials}, modes {dict(modes)}, mismatches {dict(bad)}")
print("PASS" if not bad else "FAIL")
sys.stdout.flush()
os._exit(0)
