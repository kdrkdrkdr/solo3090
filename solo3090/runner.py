"""모델 실행기: vLLM 0.32 V2 GPU model runner (v1/worker/gpu/model_runner.py) + MTP speculator
(v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py, gemma4/speculator.py) 를 우리 설정에 맞게 옮긴 것.

한 단계 (execute) 순서:
 1. 요청 상태: 끝난·선점된 요청 해제, 새 요청 슬롯 배정, 블록표에 새 블록만 덧붙임 (vLLM staged write)
 2. 배치 순서: 추측 검증 요청 먼저, 그다음 토큰 수 오름차순 (sort_batch_req_ids, 안정 정렬)
 3. 입력: 검증 요청은 GPU 상태 [마지막 확정 토큰, 추측 S 개] / 위치 = num_computed(GPU) + i, 프리필은 CPU 의 토큰 id.
    SOLO_DYN (기본): 검증 요청들의 요청별 행 수는 GPU 의 step_alloc 이 추측 확신도 순으로 정함 (총 행 = ROW_BUDGET 까지).
 4. 본 모델 실행 방식 (cudagraph dispatch):
      모두 검증 → FULL graph (요청 수를 FULL_REQS 로 올림, 빈 요청은 길이 0)
      그 외      → eager (실제 토큰 수). PIECEWISE (토큰 <= 128, 조각마다 graph) 는 SOLO_PW=1 일 때만
 5. 토큰 선택: logits 는 요청마다 (1 + 추측 수) 행 (프리필은 조각 마지막 행) 만, greedy rejection
    (추측 == argmax 인 앞부분 k 개 수락, 확정 = a[0..k]; 조각 중간 프리필은 확정 없음)
    결과 (a, k) 는 추측 모델 전에 고정 메모리로 비동기 복사
 6. 추측 0단계: 본 모델 배치 전체 토큰 (입력 id 를 한 칸 당기고 요청마다 마지막 유효 행 = 새 토큰 또는 다음 프리필 토큰),
    hidden = 본 모델 출력. 실행 방식은 본 모델과 같은 규칙. 샘플은 마지막 유효 행.
    기본 (SOLO_DRAFT0=last): 0단계도 요청마다 마지막 유효 행 하나만, 0..S-1 단계를 graph 하나로 (요청 수 DRAFT_REQS).
    추측 1단계부터: 요청마다 1토큰, 위치·seq_len 고정 (Gemma4)
 7. GPU 상태 갱신: num_computed, 마지막 확정 토큰, 추측 토큰 — 다음 단계 입력이 GPU 에서 바로 만들어짐 (비동기 스케줄링)
"""
import collections
import hashlib
import os
import time

import numpy as np
import torch

from .lmhead import LMHeadArgmax

_NVTX = bool(os.environ.get("SOLO_NVTX"))
_STEPTIME = bool(os.environ.get("SOLO_STEPTIME"))
_DRAFT0_LAST = os.environ.get("SOLO_DRAFT0", "last") != "all"       # all = vLLM 처럼 0단계를 배치 전체 행에 대해
# fused = 단계 경계의 torch 작은 연산 (_prepare_inputs·_sample·_propose) 을 커널 3 개로 (csrc/step.cu, 결과는 비트까지 같음)
_STEP_FUSED = os.environ.get("SOLO_STEP", "fused") == "fused" and _DRAFT0_LAST    # 기본 켬, SOLO_STEP=torch 면 기존 경로
# 생성 단계의 행 배분을 GPU 에서 (csrc/step.cu step_alloc): 행 예산 ROW_BUDGET 를 추측 확신도 순으로 요청에 나눠 줌
_DYN = os.environ.get("SOLO_DYN", "1") == "1" and _STEP_FUSED      # 기본 켬 (SOLO_DYN=0 이면 요청마다 1 + 추측 수 행 고정)
ROW_BUDGET = int(os.environ.get("SOLO_ROWS", "64"))                 # 행렬곱 커널이 가장 유리한 행 수 (64 행까지 같은 타일 구성)
_CONFLOG = bool(os.environ.get("SOLO_CONFLOG"))                     # 분석용: 추측 토큰별 확신도 (1·2 위 logit 차, 1 위 확률) 와 검증 결과 기록
_CPUTIME = bool(os.environ.get("SOLO_CPUTIME"))                     # 분석용: 단계마다 CPU 구간 시간·큐 유지 여부 (CpuTimes)

from .forward import DraftForward, TargetForward

from .config import MAX_NUM_SEQS as _R
# 본 모델·추측 0단계 FULL graph 요청 수 (토큰 = 4 × 요청). 16 까지는 vLLM 과 같은 크기, 그 위 (SOLO_MAX_SEQS > 16) 는 1 씩 (빈 요청 행도 행렬곱 시간을 쓰므로 촘촘하게)
FULL_REQS = tuple(sorted({n for n in (1, 2, 4, 6, 8, 10, 12, 14, 16) if n <= _R} | set(range(17, _R + 1))))
# PIECEWISE capture 토큰 수 19 개. 기본은 끔 (SOLO_PW=1 로 켬): 녹화가 VRAM 0.36 GiB 를 쓰는데 (KV 약 570 블록)
# 소설 벤치에서 쓰이는 단계는 1,457 중 11 개뿐. 끄면 그 단계들은 eager 로 (실제 토큰 수, 패딩 없음).
PW_SIZES = ((1, 2, 4, 8) + tuple(range(16, 129, 8))) if os.environ.get("SOLO_PW", "0") == "1" else ()
# 추측 1·2단계 FULL graph 요청 수
DRAFT_REQS = tuple(sorted({n for n in (1, 2, 4, 8, 16) if n <= _R} | set(range(24, _R + 1, 8)) | {_R}))
MAX_TOKENS = 512                                       # 한 단계 최대 토큰 (스케줄러 예산)

# 요청 종류 (배치 안)
MID_PREFILL, LAST_PREFILL, VERIFY = 0, 1, 2


def _round_up(sizes, n):
    return next(s for s in sizes if n <= s)


class CpuTimes:
    """SOLO_CPUTIME=1: 단계마다 CPU 구간 시간 (time.perf_counter) 을 실행 방식별로 모아 EVERY 단계마다 누적 평균을 찍음.
    구간: schedule / update_states / build_batch (numpy + H2D) / prepare / target (graph 재생 호출 또는 eager 커널 호출) /
          sample / propose / result_wait (앞 단계 결과 대기 = CPU 가 쉬는 시간) / update (update_from_output).
    starved = 이 단계를 걸기 시작할 때 앞 단계까지의 GPU 작업이 이미 다 끝나 있었음 (큐가 비어 GPU 가 CPU 를 기다림).
              그때 첫 커널을 걸 때까지의 CPU 시간을 starved_ms 에 더함 (GPU 유휴의 하한)."""
    EVERY = 200

    def __init__(self):
        self.t = collections.defaultdict(lambda: collections.defaultdict(float))
        self.n = collections.Counter()
        self.starved = collections.Counter()
        self.cur = collections.defaultdict(float)
        self.mode, self.steps, self.end_ev, self.was_done = None, 0, None, False

    def add(self, key, dt):
        self.cur[key] += dt

    def commit(self):
        """EngineLoop.step 끝에서: 이번 반복의 구간들을 이번에 건 단계의 실행 방식에 더함."""
        mode = self.mode or "none"
        for k, v in self.cur.items():
            self.t[mode][k] += v
        self.n[mode] += 1
        if self.was_done:
            self.starved[mode] += 1
        self.cur.clear()
        self.mode, self.was_done = None, False
        self.steps += 1
        if self.steps % self.EVERY == 0:
            self.report()

    def report(self):
        print(f"[cputime] steps {self.steps}", flush=True)
        for mode, n in sorted(self.n.items()):
            t = self.t[mode]
            print(f"[cputime]   {mode:5s} n {n:5d} starved {self.starved[mode]:4d} | " +
                  " ".join(f"{k} {v / n * 1e3:.2f}" for k, v in sorted(t.items(), key=lambda x: -x[1])) + "  (ms/step)", flush=True)


class StepResult:
    """비동기 결과: 단계 N 의 확정 토큰. result() 는 단계 N 의 GPU 작업이 끝날 때까지 기다린 뒤 {요청: 토큰 목록}."""

    def __init__(self, event, host, rows):
        self.event, self.host, self.rows = event, host, rows

    def result(self):
        self.event.synchronize()
        h = self.host.tolist()
        out = {}
        for i, (rid, kind) in enumerate(self.rows):
            if kind != MID_PREFILL:
                k = h[i][-1]                # 수락 수 (마지막 칸)
                out[rid] = h[i][:k + 1]
        return out


class Runner:
    def __init__(self, model, drafter, max_reqs=16, max_model_len=8192, max_blocks=512, num_spec=3):
        self.m, self.d = model, drafter
        # 출력층: int8 GEMV + softcap + argmax 를 합친 우리 커널 (solo3090/lmhead.py). 작업 버퍼는 여기서 미리 잡음
        if os.environ.get("SOLO_LMHEAD", "ours") == "old":           # 비교·디버그용 스위치: vLLM Triton 경로
            self.head = lambda h: model.logits_from_normed(h).argmax(-1)
            self.dhead = lambda h: drafter.head(h).argmax(-1)
        else:
            self.head = LMHeadArgmax(model.emb_packed, model.emb_scale, softcap=model.cfg.softcap, nd=2)   # 자리수 2 개: 실제 hidden 878 행 argmax 일치, M=64 2.98 -> 2.38 ms
            self.dhead = LMHeadArgmax(drafter.head_packed, drafter.head_scale, softcap=0.0, suppress=drafter.suppress, margin=_DYN)
        self.target = TargetForward(model)
        self.draft = DraftForward(drafter, model, self.target.rope)
        self.R, self.S, self.Q = max_reqs, num_spec, num_spec + 1
        self.max_len = max_model_len
        self.max_blocks = max_blocks
        self.bs = model.bs
        self.G = model.n_groups
        dev = self.dev = model.dev
        R, G, H, T = self.R, self.G, model.cfg.H, MAX_TOKENS

        # 요청 상태 (vLLM req_states): 슬롯 = 상태 인덱스
        self.free_slots = list(range(R - 1, -1, -1))
        self.slot_of = {}                                   # 요청 id → 슬롯
        self.table_len = {}                                 # 슬롯 → 그룹별 블록표 길이 (CPU)
        self.last_sampled = torch.zeros(R, dtype=torch.long, device=dev)
        self.drafts = torch.zeros(R, num_spec, dtype=torch.long, device=dev)
        self.num_computed = torch.zeros(R, dtype=torch.long, device=dev)
        # 블록표: CPU 사본 → 고정 메모리 (2개 번갈아) → GPU
        self.table = torch.zeros(G, R, max_blocks, dtype=torch.int32, device=dev)
        self.table_host = torch.zeros(G, R, max_blocks, dtype=torch.int32)
        self.table_stage = [torch.zeros(G, R, max_blocks, dtype=torch.int32).pin_memory() for _ in range(2)]
        self.table_event = [None, None]
        self.table_k = 0
        # 단계 입력용 고정 메모리 링 버퍼 (3개)
        self.h2d_bufs = [torch.zeros(1 << 14, dtype=torch.int64).pin_memory() for _ in range(3)]
        self.h2d_event = [None] * 3
        self.h2d_k = 0
        # graph 정적 버퍼 (본 모델)
        self.ids = torch.zeros(T, dtype=torch.long, device=dev)
        self.pos = torch.zeros(T, dtype=torch.long, device=dev)
        self.slots = torch.full((G, T), -1, dtype=torch.long, device=dev)       # 그룹별 KV 슬롯 (-1 = 안 씀)
        self.cu = torch.zeros(R + 1, dtype=torch.int32, device=dev)             # 요청 경계 (query_start_loc)
        self.seq_lens = torch.zeros(R, dtype=torch.int32, device=dev)
        self.batch_table = torch.zeros(G, R, max_blocks, dtype=torch.int32, device=dev)   # 배치 순서 블록표
        self.hidden = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)       # 본 모델 최종 norm 후 hidden
        # graph 정적 버퍼 (추측 모델)
        self.d_ids = torch.zeros(T, dtype=torch.long, device=dev)
        self.d_last = torch.zeros(R, dtype=torch.long, device=dev)              # 요청별 마지막 유효 행
        self.d_tok = torch.zeros(R, dtype=torch.long, device=dev)
        self.d_hid = torch.zeros(R, H, dtype=torch.bfloat16, device=dev)
        self.d_pos = torch.zeros(R, dtype=torch.long, device=dev)
        self.d_seq_lens = torch.zeros(R, dtype=torch.int32, device=dev)
        self.d_cu = torch.zeros(R + 1, dtype=torch.int32, device=dev)
        self.d_table = torch.zeros(G, R, max_blocks, dtype=torch.int32, device=dev)
        self.d_out = torch.zeros(R, num_spec, dtype=torch.long, device=dev)
        # 결과 읽기용 고정 메모리 (2개 번갈아): [a0..a3, 수락 수]
        self.result_host = [torch.zeros(R, self.Q + 1, dtype=torch.long).pin_memory() for _ in range(2)]
        self.result_k = 0
        self.full_graphs, self.draft0_graphs, self.draft_graphs = {}, {}, {}
        # SOLO_STEP=fused: 단계 경계 커널 (solo3090/step.py) 과 그 버퍼
        self.stepk = None
        if _STEP_FUSED:
            from . import step
            assert self.Q <= 8 and max_blocks % 4 == 0
            assert R * num_spec <= 256, "step_store: 블록 하나 (256 스레드) 가 추측 토큰 전부를 옮김"
            self.stepk = step.kernels()
            self.first_pos = torch.zeros(R, dtype=torch.long, device=dev)                # 요청별 첫 위치
            self.res_g = torch.zeros(R, self.Q + 1, dtype=torch.long, device=dev)        # [a0..a3, 수락 수]
            self.d_slots = torch.full((R,), -1, dtype=torch.long, device=dev)            # 추측 토큰을 받을 슬롯 (-1 = 빈 자리)
        if _DYN:
            assert self.stepk is not None and R * num_spec <= 256 and R <= 64
            assert ROW_BUDGET >= R, f"SOLO_ROWS={ROW_BUDGET} < 동시 요청 {R}: 요청마다 확정 행 1 개는 있어야 함"
            self.dconf = torch.zeros(R, num_spec, dtype=torch.float32, device=dev)      # 슬롯별 추측 누적 확신도 (step_store 가 씀)
            self.d_margin = torch.zeros(num_spec, R, dtype=torch.float32, device=dev)   # 추측 단계별 1·2 위 logit 차 (배치 순서)
        self.cputime = CpuTimes() if _CPUTIME else None
        self.mode_count = collections.Counter()
        self.d_conf = torch.zeros(R, num_spec, 2, dtype=torch.float32, device=dev)     # SOLO_CONFLOG
        self.d_top_id = torch.zeros(R, num_spec, 5, dtype=torch.long, device=dev)
        self.d_top_p = torch.zeros(R, num_spec, 5, dtype=torch.float32, device=dev)
        self.d_alt = torch.zeros(R, num_spec, dtype=torch.long, device=dev)
        self.conf_log = []                              # SOLO_CONFLOG: ("V", 슬롯, 종류, 추측 수, 수락 수) / ("D", 슬롯, 확신도)
        self.step_times = []                            # SOLO_STEPTIME: (모드, 토큰 수, 시작 이벤트, 끝 이벤트)
        self.trace = None              # 비교용 기록 (tests/cmp_traces.py): 단계 입력·logits 행 hidden 해시

    # ------------------------------------------------------------------
    # graph 로 녹화하는 본문 (정적 버퍼만 읽고 씀)
    def _full_rows(self, nr):
        """생성 단계 (요청 nr 개) 의 행 수: 고정 배분이면 요청마다 Q 행, GPU 배분 (SOLO_DYN) 이면 행 예산까지."""
        return min(self.Q * nr, ROW_BUDGET) if _DYN else self.Q * nr

    def _target_full(self, nr):
        T = self._full_rows(nr)
        h = self.target.forward(self.ids[:T], self.pos[:T], self.slots[:, :T], self.cu[:nr + 1], self.Q,
                                self.seq_lens[:nr], self.max_len, self.batch_table[:, :nr])
        self.hidden[:T].copy_(h)

    def _draft_step0(self, T, nr, max_q):
        """추측 0단계: T 행 전체, 어텐션 메타데이터는 본 모델 것. 샘플은 d_last[:nr] 행."""
        dn, post = self.draft.forward(self.d_ids[:T], self.hidden[:T], self.pos[:T], self.cu[:nr + 1], max_q,
                                      self.seq_lens[:nr], self.max_len, self.batch_table[:, :nr])
        rows = self.d_last[:nr]
        tok = self.dhead(dn[rows])
        self.d_out[:nr, 0].copy_(tok)
        self.d_tok[:nr].copy_(tok)
        self.d_hid[:nr].copy_(post[rows])

    def _draft_steps12(self, nr):
        """추측 1·2단계 (vLLM _generate_fused_drafts 처럼 graph 하나 안에 루프). 위치·seq_len 고정."""
        tok, hid = self.d_tok[:nr], self.d_hid[:nr]
        for s in range(1, self.S):
            dn, hid = self.draft.forward(tok, hid, self.d_pos[:nr], self.d_cu[:nr + 1], 1, self.d_seq_lens[:nr],
                                         self.max_len, self.d_table[:, :nr])
            tok = self.dhead(dn)
            self.d_out[:nr, s].copy_(tok)

    def _draft_steps(self, nr):
        """추측 0·1·2단계를 한 graph 에서, 요청당 마지막 유효 행 하나만 (SOLO_DRAFT0=last, 기본).
        0단계도 1·2단계와 같은 위치·seq_len (= 본 모델 seq_len - 거절 수) 을 쓰므로 행별 계산은 _draft_step0 와 같고,
        배치 전체 (생성 64 행, 프리필 512 행) 대신 요청 수만큼만 계산함. 입력: d_tok (다음 토큰), d_hid (본 모델 hidden)."""
        tok, hid = self.d_tok[:nr], self.d_hid[:nr]
        for s in range(self.S):
            dn, hid = self.draft.forward(tok, hid, self.d_pos[:nr], self.d_cu[:nr + 1], 1, self.d_seq_lens[:nr],
                                         self.max_len, self.d_table[:, :nr])
            tok = self.dhead(dn, margin=self.d_margin[s]) if _DYN else self.dhead(dn)
            self.d_out[:nr, s].copy_(tok)
            if _CONFLOG:                # 분석용 (graph 안, 고정 버퍼에 씀): 이 추측 토큰의 1·2 위 logit 차와 1 위 확률
                lg = self.d.head(dn).float()
                top = lg.topk(2, -1).values
                self.d_conf[:nr, s, 0].copy_(top[:, 0] - top[:, 1])
                pr = torch.softmax(lg, -1)
                self.d_conf[:nr, s, 1].copy_(pr.amax(-1))
                tk = pr.topk(5, -1)                      # 거절 분석용: 추측 모델의 상위 5 후보와 확률
                self.d_top_id[:nr, s].copy_(tk.indices)
                self.d_top_p[:nr, s].copy_(tk.values)
                if hasattr(self.d, "head_full"):         # int8 출력층 대신 원래 (bf16) 출력층이면 무엇을 골랐을지
                    lf = (dn.to(torch.bfloat16) @ self.d.head_full.t()).float()
                    if self.d.suppress is not None:
                        lf.index_fill_(1, self.d.suppress, -float("inf"))
                    self.d_alt[:nr, s].copy_(lf.argmax(-1))
        if self.stepk is not None:      # 추측 토큰 → 요청 상태 (drafts[슬롯]) 까지 graph 안에서. d_slots 는 step_sample 이 채움
            self.stepk["store"].launch(1, 256, 0, self.d_out.data_ptr(), self.d_slots.data_ptr(), self.drafts.data_ptr(),
                                       self.d_margin.data_ptr() if _DYN else 0, self.dconf.data_ptr() if _DYN else 0,
                                       nr, self.S, self.R)

    @staticmethod
    def _record(fn, pool, side):
        """워밍업 2회 (별도 스트림) 후 녹화."""
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            fn()
        return g

    @torch.inference_mode()
    def capture(self):
        pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        dev = self.dev
        if PW_SIZES:
            self.target.capture_pw(PW_SIZES, pool, self.slots)
        for nr in reversed(FULL_REQS):
            # 녹화용 메타데이터: 요청 nr 개 × 4토큰, null 블록 0, 슬롯 -1 (KV 안 씀)
            T = self._full_rows(nr)
            # 요청별 행 수 (녹화용): 앞 요청부터 Q 행씩, 예산이 모자라면 나머지는 1 행 이상으로 (재생 때는 step_alloc 이 정함)
            extra, cnt = T - nr, []
            for _ in range(nr):
                e = min(self.S, extra)
                cnt.append(1 + e)
                extra -= e
            cuv = torch.tensor([0] + cnt, dtype=torch.int32, device=dev).cumsum(0).to(torch.int32)
            self.cu[:nr + 1] = cuv
            self.seq_lens[:nr] = torch.tensor(cnt, dtype=torch.int32, device=dev)
            self.batch_table.zero_()
            self.slots.fill_(-1)
            self.d_last[:nr] = (cuv[1:] - 1).long()
            self.full_graphs[nr] = self._record(lambda: self._target_full(nr), pool, side)
            if not _DRAFT0_LAST:
                self.draft0_graphs[nr] = self._record(lambda: self._draft_step0(T, nr, self.Q), pool, side)
        for nr in reversed(DRAFT_REQS):
            self.d_cu[:nr + 1] = torch.arange(nr + 1, dtype=torch.int32, device=dev)
            self.d_seq_lens[:nr] = 1
            self.d_table.zero_()
            self.d_pos[:nr] = 0
            fn = self._draft_steps if _DRAFT0_LAST else self._draft_steps12
            self.draft_graphs[nr] = self._record(lambda: fn(nr), pool, side)
        torch.cuda.synchronize()

    # ------------------------------------------------------------------
    def _h2d(self, arrays):
        """int64 numpy 배열 여러 개 → 고정 메모리 링 버퍼에 이어 붙여 한 번에 비동기 복사 → GPU 조각들.
        (일반 메모리에서 복사하면 앞 단계 GPU 작업이 끝날 때까지 CPU 가 막혀 비동기 겹침이 깨짐)"""
        k = self.h2d_k
        self.h2d_k = (k + 1) % len(self.h2d_bufs)
        if self.h2d_event[k] is not None:
            self.h2d_event[k].synchronize()             # 이 버퍼의 지난 복사가 끝났는지 (보통 이미 끝남)
        buf = self.h2d_bufs[k]
        view = buf.numpy()
        off, spans = 0, []
        for a in arrays:
            view[off:off + a.size] = a
            spans.append((off, a.size))
            off += a.size
        g = buf[:off].to(self.dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.h2d_event[k] = ev
        return [g[o:o + sz] for o, sz in spans]

    def _sync_table(self):
        k = self.table_k
        if self.table_event[k] is not None:
            self.table_event[k].synchronize()
        self.table_stage[k].copy_(self.table_host)
        self.table.copy_(self.table_stage[k], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.table_event[k] = ev
        self.table_k = 1 - k

    def _update_states(self, out):
        """1. 요청 상태·블록표 갱신."""
        for rid in list(out.finished_req_ids) + list(out.preempted_req_ids):
            slot = self.slot_of.pop(rid, None)
            if slot is not None:
                self.free_slots.append(slot)
                self.table_host[:, slot].zero_()
                self.table_len.pop(slot, None)
        for req in out.new_reqs:
            slot = self.free_slots.pop()
            self.slot_of[req.request_id] = slot
            self.table_host[:, slot].zero_()
            self.table_len[slot] = [0] * self.G
        changed = False
        for rid, groups in out.req_new_block_ids.items():
            slot = self.slot_of[rid]
            lens = self.table_len[slot]
            for g, ids in enumerate(groups):
                if len(ids) > lens[g]:                  # 새로 늘어난 블록만 씀 (vLLM append_block_ids)
                    self.table_host[g, slot, lens[g]:len(ids)] = torch.tensor(ids[lens[g]:], dtype=torch.int32)
                    lens[g] = len(ids)
                    changed = True
        if changed or out.new_reqs:
            self._sync_table()

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def execute(self, out):
        """스케줄러 출력 하나를 GPU 에 걸고 (기다리지 않음) StepResult 를 돌려줌."""
        ct = self.cputime
        if ct is not None:
            return self._execute_timed(out, ct)
        self._update_states(out)
        b = self._build_batch(out)
        if _NVTX:                                       # 분석용: 단계마다 "모드 토큰수" 범위 (SOLO_NVTX=1)
            torch.cuda.nvtx.range_push(f"{b['mode']} T={b['T']}")
        if _STEPTIME:                                   # 분석용: 단계마다 GPU 시간 (CUDA 이벤트, SOLO_STEPTIME=1)
            e0 = torch.cuda.Event(enable_timing=True)
            e0.record()
        if self.stepk is not None and self.trace is None:
            self._prepare_fused(b)
            self._run_target(b)
            result = self._sample_propose_fused(b)
        else:
            self._prepare_inputs(b)
            self._run_target(b)
            result, b["accepted"], b["new_last"] = self._sample(b)
            self._propose(b)
        if _NVTX:
            torch.cuda.nvtx.range_pop()
        if _STEPTIME:
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
            self.step_times.append((b["mode"], b["T"], e0, e1))
        return result

    def _execute_timed(self, out, ct):
        """execute 와 같은 순서, 구간마다 CPU 시간을 잼 (SOLO_CPUTIME=1)."""
        pc = time.perf_counter
        t0 = pc()
        ct.was_done = ct.end_ev is not None and ct.end_ev.query()       # 앞 단계 GPU 작업이 이미 끝났나 (큐가 비었나)
        self._update_states(out)
        t1 = pc()
        b = self._build_batch(out)
        t2 = pc()
        ct.mode = b["mode"]
        fused = self.stepk is not None and self.trace is None
        if fused:
            self._prepare_fused(b)
        else:
            self._prepare_inputs(b)
        t3 = pc()
        self._run_target(b)
        t4 = pc()
        if fused:
            result = self._sample_propose_fused(b)
            t5 = t6 = pc()
        else:
            result, b["accepted"], b["new_last"] = self._sample(b)
            t5 = pc()
            self._propose(b)
            t6 = pc()
        ct.end_ev = torch.cuda.Event()
        ct.end_ev.record()
        for k, v in (("update_states", t1 - t0), ("build_batch", t2 - t1), ("prepare", t3 - t2), ("target", t4 - t3),
                     ("sample", t5 - t4), ("propose", t6 - t5)):
            ct.add(k, v)
        if ct.was_done:
            ct.add("starved_ms", t2 - t0)               # 첫 커널을 걸 때까지 GPU 가 비어 있던 시간의 하한
        return result

    def _build_batch(self, out):
        """2·4. CPU 쪽 배치 구성: 순서, 실행 방식, 프리필 토큰, logits 행."""
        Q, S = self.Q, self.S
        nst, spec = out.num_scheduled_tokens, out.scheduled_spec_decode_tokens
        order = sorted(nst, key=lambda r: (not spec.get(r), nst[r] != Q, nst[r]))
        nr = len(order)
        n = np.array([nst[r] for r in order], dtype=np.int64)              # 요청별 토큰 수
        ns = np.array([len(spec.get(r, ())) for r in order], dtype=np.int64)   # 요청별 추측 수
        slots = np.array([self.slot_of[r] for r in order], dtype=np.int64)
        full = all(ns[i] == S and n[i] == Q for i in range(nr))
        # GPU 행 배분 (SOLO_DYN): 앞쪽의 "추측 S 개를 다 거는 검증 요청" nv 개는 행 수를 GPU 가 정함 (step_alloc, 확신도 순).
        # CPU 가 아는 것은 그 묶음의 총 행 수 Bv 뿐 (예산까지 꽉 채움) → 그 뒤 요청들의 자리는 그대로 정해짐.
        # 여기서는 Bv 를 고르게 나눈 자리 표시값만 넣어 두고 (합 = Bv), 요청별 값은 step_alloc 이 GPU 배열에 덮어씀.
        nv = Bv = 0
        if _DYN:
            while nv < nr and ns[nv] == S and n[nv] == Q:
                nv += 1
            if nv:
                Bv = min(Q * nv, ROW_BUDGET)
                n[:nv] = Bv // nv
                n[:Bv % nv] += 1
                ns[:nv] = n[:nv] - 1
        cu = np.zeros(nr + 1, dtype=np.int64)
        np.cumsum(n, out=cu[1:])
        T = int(cu[-1])
        if full:
            mode, nrp = "full", _round_up(FULL_REQS, nr)
            Tp = self._full_rows(nrp)
        elif PW_SIZES and T <= PW_SIZES[-1]:
            mode, nrp, Tp = "pw", nr, _round_up(PW_SIZES, T)
        else:
            mode, nrp, Tp = "eager", nr, T
        self.mode_count[mode] += 1

        ids = np.zeros(Tp, dtype=np.int64)              # 프리필 토큰 (검증 행은 GPU 에서 채움)
        pos = np.zeros(Tp, dtype=np.int64)
        is_verify = np.zeros(Tp, dtype=np.int64)
        row_slot = np.zeros(Tp, dtype=np.int64)
        row_j = np.zeros(Tp, dtype=np.int64)            # 요청 안 행 번호
        row_req = np.full(Tp, -1, dtype=np.int64)       # 배치 안 요청 번호 (-1 = 패딩)
        kind = np.zeros(nr, dtype=np.int64)
        next_tok = np.zeros(nr, dtype=np.int64)         # 조각 중간 프리필: 다음 조각 첫 토큰 (추측 0단계 입력)
        logit_rows, rows = [], []
        for i, rid in enumerate(order):
            req, c = out.reqs[rid]
            a, e = int(cu[i]), int(cu[i + 1])
            row_req[a:e] = i
            row_slot[a:e] = slots[i]
            row_j[a:e] = np.arange(e - a)
            if ns[i] > 0 or i < nv:
                is_verify[a:e] = 1
                kind[i] = VERIFY
                logit_rows.extend(range(a, e))
            else:
                toks = req.all_token_ids
                ids[a:e] = toks[c:e - a + c]
                pos[a:e] = np.arange(c, c + e - a)
                logit_rows.append(e - 1)
                if c + e - a >= len(toks):
                    kind[i] = LAST_PREFILL
                else:
                    kind[i] = MID_PREFILL
                    next_tok[i] = toks[c + e - a]
            rows.append((rid, int(kind[i])))
        n_logits = np.where(ns > 0, n, 1)
        if nv:
            n_logits[:nv] = n[:nv]
        arrays = [ids, pos, is_verify, row_slot, row_j, row_req, slots, cu, n,
                  np.asarray(logit_rows, dtype=np.int64), n_logits, ns, kind, next_tok]
        keys = ("ids", "pos", "is_verify", "row_slot", "row_j", "row_req", "slots", "cu", "n",
                "logit_rows", "n_logits", "n_spec", "kind", "next_tok")
        if self.stepk is not None:                      # step_sample 용: 요청별 logits 시작 행 (기준 경로는 GPU 에서 cumsum)
            arrays.append(np.cumsum(n_logits) - n_logits)
            keys += ("lstart",)
        g = self._h2d(arrays)
        b = {k + "_g": v for k, v in zip(keys, g)}
        b.update(order=order, nr=nr, nrp=nrp, T=T, Tp=Tp, mode=mode, rows=rows, max_q=int(max(n.max(), Q if nv else 0)),
                 n_np=n, ns_np=ns, cu_np=cu, La=len(logit_rows))
        if nv:
            b["dyn"] = (nv, Bv, Tp if full else Bv)     # (요청 수, 행 수, 채울 행 범위: 생성 단계는 graph 패딩 행까지)
        return b

    # --- SOLO_STEP=fused: 아래 _prepare_inputs / _sample / _propose 와 같은 일을 커널 3 개로 (csrc/step.cu) ---------
    def _prepare_fused(self, b):
        """3. GPU 입력 (= _prepare_inputs): 커널 하나."""
        nr, nrp, T, Tp = b["nr"], b["nrp"], b["T"], b["Tp"]
        p = lambda k: b[k + "_g"].data_ptr()
        if b.get("dyn"):
            nv, Bv, fill = b["dyn"]
            self.stepk["alloc"].launch(
                1, 256, 0, p("slots"), self.dconf.data_ptr(), p("is_verify"), p("row_slot"), p("row_j"), p("row_req"),
                p("cu"), p("n"), p("lstart"), p("n_spec"), p("kind"), p("next_tok"), fill, Bv, nv, self.S)
        n = max(Tp, self.R + 1, self.G * nrp * (self.max_blocks // 4))
        self.stepk["prepare"].launch(
            (n + 255) // 256, 256, 0,
            p("ids"), p("pos"), p("is_verify"), p("row_slot"), p("row_j"), p("row_req"), p("slots"), p("cu"), p("n"),
            self.last_sampled.data_ptr(), self.drafts.data_ptr(), self.num_computed.data_ptr(), self.table.data_ptr(),
            self.ids.data_ptr(), self.pos.data_ptr(), self.slots.data_ptr(), self.cu.data_ptr(), self.seq_lens.data_ptr(),
            self.batch_table.data_ptr(), self.first_pos.data_ptr(),
            Tp, T, nr, nrp, self.R, self.G, self.max_blocks, self.Q, self.bs, self.slots.shape[1])

    def _sample_propose_fused(self, b):
        """5·6·7. (= _sample + _propose): 출력층 argmax → 커널 하나 (수락 판정·상태 갱신·추측 모델 입력) → 결과 비동기 복사
        → 추측 단계 graph (추측 토큰을 요청 상태에 쓰는 것까지 graph 안)."""
        nr, T = b["nr"], b["T"]
        # 생성 단계 (모두 검증 4 토큰) 는 logits 행 = 모든 행이라 hidden 을 그대로, 그 밖은 logits 행만 모음
        hl = self.hidden[:T] if b["mode"] == "full" else self.hidden[b["logit_rows_g"]]
        a = self.head(hl)
        nrd = _round_up(DRAFT_REQS, nr)
        p = lambda k: b[k + "_g"].data_ptr()
        self.stepk["sample"].launch(
            self.R, 256, 0,
            a.data_ptr(), p("lstart"), p("cu"), p("n"), p("n_spec"), p("kind"), p("slots"), p("next_tok"),
            self.ids.data_ptr(), self.pos.data_ptr(), self.seq_lens.data_ptr(), self.first_pos.data_ptr(),
            self.hidden.data_ptr(), self.batch_table.data_ptr(), self.num_computed.data_ptr(), self.last_sampled.data_ptr(),
            self.res_g.data_ptr(), self.d_slots.data_ptr(), self.d_tok.data_ptr(), self.d_hid.data_ptr(),
            self.d_pos.data_ptr(), self.d_seq_lens.data_ptr(), self.d_cu.data_ptr(), self.d_table.data_ptr(),
            b["La"], b["Tp"], nr, nrd, self.R, self.G, self.max_blocks, self.Q, self.hidden.shape[1])
        # 결과 복사는 추측 모델 전에 (기준 경로와 같음)
        host = self.result_host[self.result_k]
        self.result_k ^= 1
        host[:nr].copy_(self.res_g[:nr], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.draft_graphs[nrd].replay()
        if _CONFLOG:
            # V: 이 단계의 검증 결과 (요청 번호, 본 모델 argmax a0..aS + 수락 수). D: 이 단계 뒤에 만든 추측 (토큰, 확신도, 상위 5)
            self.conf_log.append(("V", b["slots_g"][:nr].clone(), b["kind_g"][:nr].clone(), b["n_spec_g"][:nr].clone(),
                                  self.res_g[:nr, self.Q].clone(), list(b["order"]), self.res_g[:nr].clone()))
            self.conf_log.append(("D", self.d_slots[:nr].clone(), self.d_conf[:nr].clone(), self.d_out[:nr].clone(),
                                  self.d_top_id[:nr].clone(), self.d_top_p[:nr].clone(), self.d_alt[:nr].clone()))
        return StepResult(ev, host[:nr], b["rows"])

    def _prepare_inputs(self, b):
        """3. GPU 입력: 토큰·위치·KV 슬롯·요청 경계·seq_len·배치 블록표 (vLLM prepare_inputs / compute_slot_mappings)."""
        Q, nr, nrp, T, Tp = self.Q, b["nr"], b["nrp"], b["T"], b["Tp"]
        verify = b["is_verify_g"].bool()
        valid = b["row_req_g"] >= 0
        seq_tok = torch.cat([self.last_sampled[:, None], self.drafts], 1)              # (R, 4)
        ids = torch.where(verify, seq_tok[b["row_slot_g"], b["row_j_g"].clamp_max(Q - 1)], b["ids_g"])
        pos = torch.where(verify, self.num_computed[b["row_slot_g"]] + b["row_j_g"], b["pos_g"])
        self.ids[:Tp].copy_(torch.where(valid, ids, torch.zeros_like(ids)))
        self.pos[:Tp].copy_(torch.where(valid, pos, torch.zeros_like(pos)))
        pos = self.pos[:Tp]
        self.batch_table[:, :nr].copy_(self.table[:, b["slots_g"]])
        if nrp > nr:
            self.batch_table[:, nr:nrp].zero_()
        blk = self.batch_table[:, b["row_req_g"].clamp_min(0), (pos // self.bs).clamp_max(self.max_blocks - 1)].long()
        sl = blk * self.bs + (pos % self.bs)[None, :]
        self.slots[:, :Tp].copy_(torch.where(valid[None, :], sl, torch.full_like(sl, -1)))
        cu = b["cu_g"].to(torch.int32)
        self.cu[:nr + 1].copy_(cu)
        self.cu[nr + 1:].fill_(T)                       # FULL graph 의 빈 요청 = 길이 0
        b["first_pos"] = self.pos[cu[:-1].long()]
        self.seq_lens[:nr].copy_((b["first_pos"] + b["n_g"]).to(torch.int32))
        self.seq_lens[nr:].zero_()
        if self.trace is not None:
            idl, pl, c = self.ids[:T].tolist(), self.pos[:T].tolist(), b["cu_np"]
            self.trace.append(("I", [(rid, idl[int(c[i]):int(c[i + 1])], pl[int(c[i])]) for i, rid in enumerate(b["order"])],
                               b["mode"]))

    def _run_target(self, b):
        """4. 본 모델."""
        nr, T, Tp, mode = b["nr"], b["T"], b["Tp"], b["mode"]
        if mode == "full":
            self.full_graphs[b["nrp"]].replay()
            return
        args = (self.cu[:nr + 1], b["max_q"], self.seq_lens[:nr], self.max_len, self.batch_table[:, :nr])
        if mode == "pw":
            h = self.target.forward_pw(Tp, self.ids[:Tp], self.pos[:Tp], self.slots[:, :Tp], *args, T)
        else:
            h = self.target.forward(self.ids[:T], self.pos[:T], self.slots[:, :T], *args)
        self.hidden[:T].copy_(h[:T])

    def _sample(self, b):
        """5. logits → greedy rejection → 결과 비동기 복사 → GPU 상태 (num_computed, 마지막 확정 토큰) 갱신."""
        Q, S, nr = self.Q, self.S, b["nr"]
        dev = self.dev
        hl = self.hidden[b["logit_rows_g"]]
        a = self.head(hl)                                   # logits 행별 argmax
        if self.trace is not None:
            hh = hl.contiguous().view(torch.int16).cpu()
            cl = np.concatenate([[0], np.cumsum(np.where(b["ns_np"] > 0, b["n_np"], 1))])
            self.trace.append(("H", {rid: hashlib.sha1(hh[cl[i]:cl[i + 1]].numpy().tobytes()).hexdigest()[:12]
                                     for i, rid in enumerate(b["order"])}))
        start = torch.zeros(nr + 1, dtype=torch.long, device=dev)
        start[1:] = torch.cumsum(b["n_logits_g"], 0)
        j = torch.arange(Q, device=dev)
        A = a[(start[:-1, None] + j[None, :]).clamp_max(a.shape[0] - 1)]               # (nr, 4)
        drafts_in = self.ids[(b["cu_g"][:-1, None] + 1 + j[None, :S]).clamp_max(b["Tp"] - 1)]
        match = (drafts_in == A[:, :S]) & (j[None, :S] < b["n_spec_g"][:, None])
        accepted = torch.cumprod(match.long(), 1).sum(1)
        new_last = A.gather(1, accepted[:, None]).squeeze(1)
        # 결과 복사는 추측 모델 전에 (vLLM model_runner.py:2183-2221)
        host = self.result_host[self.result_k]
        self.result_k ^= 1
        host[:nr].copy_(torch.cat([A, accepted[:, None]], 1), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        result = StepResult(ev, host[:nr], b["rows"])
        # post_update
        b["rejected"] = torch.where(b["kind_g"] == VERIFY, b["n_spec_g"] - accepted, torch.zeros_like(accepted))
        sampled = b["kind_g"] != MID_PREFILL
        slots = b["slots_g"]
        self.num_computed[slots] = b["first_pos"] + b["n_g"] - b["rejected"]
        self.last_sampled[slots] = torch.where(sampled, new_last, self.last_sampled[slots])
        b["sampled"] = sampled
        return result, accepted, new_last

    def _propose(self, b):
        """6·7. 추측 0단계 → 추측 1·2단계 → 추측 토큰 저장 (vLLM prepare_prefill_inputs / prepare_decode_inputs)."""
        nr, nrp, Tp = b["nr"], b["nrp"], b["Tp"]
        last_row = b["cu_g"][:-1] + (b["n_g"] - b["rejected"]) - 1                    # 요청별 마지막 유효 행
        nxt = torch.where(b["sampled"], b["new_last"], b["next_tok_g"])
        if _DRAFT0_LAST:        # 0단계 입력 = 마지막 유효 행의 (다음 토큰, 본 모델 hidden); 계산은 아래 graph 에서 1·2단계와 함께
            self.d_tok[:nr].copy_(nxt)
            self.d_hid[:nr].copy_(self.hidden[last_row])
        else:
            d_ids = torch.cat([self.ids[1:Tp], self.ids[Tp - 1:Tp]])                   # 입력 id 한 칸 당김
            d_ids[last_row] = nxt
            self.d_ids[:Tp].copy_(d_ids)
            self.d_last[:nr].copy_(last_row)
            if nrp > nr:
                self.d_last[nr:nrp].zero_()
            if b["mode"] == "full":
                self.draft0_graphs[nrp].replay()
            else:       # PIECEWISE 와 eager 는 같은 계산 (선형층 행 수 = 패딩 토큰 수, 어텐션은 실제 요청)
                self._draft_step0(Tp, nr, b["max_q"])
        # 추측 1·2단계: 위치 = 마지막 유효 위치, seq_len = 본 모델 seq_len - 거절 수
        nrd = _round_up(DRAFT_REQS, nr)
        self.d_pos[:nr].copy_(self.pos[last_row])
        self.d_seq_lens[:nr].copy_((self.seq_lens[:nr].long() - b["rejected"]).to(torch.int32))
        self.d_seq_lens[nr:].zero_()
        ar = torch.arange(self.R + 1, dtype=torch.int32, device=self.dev)
        self.d_cu.copy_(torch.minimum(ar, torch.full_like(ar, nr)))
        self.d_table[:, :nr].copy_(self.batch_table[:, :nr])
        if nrd > nr:
            self.d_tok[nr:nrd].zero_()
            self.d_pos[nr:nrd].zero_()
        self.draft_graphs[nrd].replay()
        self.drafts[b["slots_g"]] = self.d_out[:nr]
