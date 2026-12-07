"""int4 KV paged attention 디코드 커널 (csrc/attn_int4.cu) 의 파이썬 쪽.

borrowed.attention (vLLM unified_attention_int4) 대신: 생성 커널 (요청당 쿼리 <= 4 토큰: 검증, MTP 1 토큰) 과
프리필 커널 (큰 조각, 블록 = (쿼리 묶음, KV 헤드) 쌍 하나).
같은 KV 풀·같은 메타데이터 (cu_q, seq_lens, 블록표: GPU int32) 를 그대로 받음. 호스트 동기화 없음 → CUDA graph 녹화 가능.

    from solo3090 import attn
    attn.attention(q, kc, vc, out, cu_q, max_q, seq_lens, window, block_table, ks, vs)   # borrowed.attention 과 같은 인자

- fused=True (기본): q 의 RHT (부호 × Hadamard) 와 출력의 역 RHT 를 커널 안에서 fp32 로 → 커널 하나.
  fused=False: vLLM 과 같은 경계 — 바깥에서 int4ops._rht_fwd(q) → 커널 (회전된 출력 bf16) → int4ops._rht_inv_out(out).
- 작업 버퍼 (조각 fp32·카운터) 는 장치마다 한 번 만들어 모든 층이 차례로 같이 씀 (같은 스트림 전제).
"""
import ctypes
import math
import os

import torch

from . import cubin

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUBIN = os.environ.get("SOLO_ATTN_CUBIN") or os.path.join(_DIR, "build", "attn_int4.cubin")
BS = 16                 # KV 블록 크기 (커널 상수)
MAXSEQ = 32             # 커널 상수
MAXV = 160              # 커널 상수 (프리필 커널 가상 요청 수)
N_SM = 82

# 블록당 최소 타일 수 (조각 fp32 R×HD 쓰기·합치기 비용 vs 병렬성). bench_attn 으로 고름
MINP = {(256, 8): 2, (512, 8): 2, (512, 16): 6, (512, 32): 12}
if os.environ.get("SOLO_ATTN_MINP"):           # 조율용: "s8,g8,g16,g32"
    MINP = dict(zip(((256, 8), (512, 8), (512, 16), (512, 32)), map(int, os.environ["SOLO_ATTN_MINP"].split(","))))
MINP_PF = int(os.environ.get("SOLO_ATTN_MINP_PF", "4"))
# 생성 단계 커널 고르기: "p" = 파이프라인판 (dp_body), "old" = 이전 판
PIPE = {"attn_d512_r32": os.environ.get("SOLO_ATTN_R32", "p"),      # global 4 토큰
        "attn_d256_r8": os.environ.get("SOLO_ATTN_R8", "old"),      # sliding
        "attn_d512_r8": os.environ.get("SOLO_ATTN_G8", "old")}      # global 1 토큰 (추측 단계)
_mod = None
_kern = {}
_bufs = {}
_signs = {}
_pf_pair = {}           # hd → 프리필 커널이 '블록 = 쌍 하나' 판인지 (cubin 의 <이름>_pair, 없으면 stream-K)


def _module():
    global _mod
    if _mod is None:
        _mod = cubin.Module(CUBIN)
    return _mod


def _read_global(name, n=1):
    """cubin 안의 __device__ int 변수 (공유 메모리 크기·설정) 읽기."""
    m = _module()
    dptr, size = ctypes.c_uint64(), ctypes.c_size_t()
    cubin._check(cubin._cuda.cuModuleGetGlobal_v2(ctypes.byref(dptr), ctypes.byref(size), m.mod, name.encode()),
                 f"cuModuleGetGlobal({name})")
    buf = (ctypes.c_int * n)()
    cubin._check(cubin._cuda.cuMemcpyDtoH_v2(buf, dptr, ctypes.c_size_t(4 * n)), "cuMemcpyDtoH")
    return list(buf)


def rows_for(hd, qpkv, max_q):
    """커널 행 수 R (= 쿼리 토큰 × QPKV 를 8 의 배수로)."""
    r = max_q * qpkv
    if hd == 256:
        assert r <= 8, "sliding 커널: 요청당 쿼리 4 토큰까지"
        return 8
    assert r <= 32, "global 커널: 요청당 쿼리 4 토큰까지"
    return 8 if r <= 8 else 16 if r <= 16 else 32


def _kernel(hd, r):
    """(커널, 공유 메모리, grid 블록 수, 스레드 수, 조각 버퍼 한 칸 크기, R). r = 행 수 또는 "pf" (프리필 커널)."""
    key = (hd, r)
    k = _kern.get(key)
    if k is None:
        name = f"attn_pf_d{hd}" if r == "pf" else f"attn_d{hd}_r{r}"
        if (name, PIPE.get(name)) in (("attn_d512_r32", "p"), ("attn_d256_r8", "p"), ("attn_d512_r8", "p")):
            name = name + "p"                       # 파이프라인판 (csrc dp_body)
        fn = _module().kernel(name)
        smem = _read_global(name + "_smem")[0]
        if r == "pf":
            nw, tk, nst, rr = _read_global(name + "_cfg", 4)
            try:
                _pf_pair[hd] = _read_global(name + "_pair")[0]
            except RuntimeError:            # 이전 cubin: 변수 없음 → stream-K
                _pf_pair[hd] = 0
        else:
            (nw, tk, nst), rr = _read_global(name + "_cfg", 3), r
        fn.set_max_smem(smem)
        nb = ctypes.c_int()
        cubin._check(cubin._cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), fn.fn, nw * 32,
                                                                              ctypes.c_size_t(smem)), "occupancy")
        vp, ll, ci, cf = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_float
        args = [vp, ll, ll, vp, ll, ll, vp, ll, ll, ll, vp, ll, vp, vp, ci, ci, ci, cf, vp, ci, vp, vp, ci]
        fn.signature(*(args + [ci] if r == "pf" else args))
        k = _kern[key] = (fn, smem, N_SM * max(1, nb.value), nw * 32, rr * hd + 2 * rr, rr)
    return k


def _buffers(dev):
    b = _bufs.get(dev)
    if b is None:
        # 조각 칸 = 블록당 2 칸. 모든 커널 중 가장 큰 것
        need = 0
        for hd, r in ((256, 8), (512, 8), (512, 16), (512, 32), (256, "pf"), (512, "pf")):
            _, _, G, _, psz, _ = _kernel(hd, r)
            need = max(need, 2 * G * psz)
        part = torch.empty(need, dtype=torch.float32, device=dev)
        cnt = torch.zeros(MAXV * 16, dtype=torch.int32, device=dev)        # 쌍 (가상 요청 × KV 헤드) 카운터
        b = _bufs[dev] = (part, cnt)
    return b


def signs(hd, dev):
    """vLLM RHT 부호 (int4ops._get_rht_signs(hd, 0)) 를 float32 로."""
    key = (hd, str(dev))
    s = _signs.get(key)
    if s is None:
        import vllm.v1.attention.ops.int4_per_token_head as int4ops
        s = _signs[key] = int4ops._get_rht_signs(hd, 0, dev).to(torch.float32).contiguous()
        assert s.data_ptr() % 16 == 0        # 프리필 커널이 16 바이트씩 읽음
    return s


def check_layout(kc, vc, ks, vs):
    """KV 뷰가 커널이 가정한 레코드 배치 ([K | ks | V | vs] 연속, 블록 16 토큰) 인지."""
    nb, bs, nkv, padded = kc.shape
    hd = (padded - 4) * 2
    assert bs == BS and kc.stride(3) == 1 and kc.dtype == torch.uint8
    assert kc.stride(2) == hd + 8, "헤드 간격 = 레코드 (HD+8)"
    assert vc.data_ptr() == kc.data_ptr() + hd // 2 + 4 and vc.stride() == kc.stride()
    assert ks.data_ptr() == kc.data_ptr() + hd // 2 and vs.data_ptr() == kc.data_ptr() + hd + 4
    assert kc.data_ptr() % 8 == 0 and all(s % 8 == 0 for s in kc.stride()[:3])
    return hd, nkv


def attention(q, kc, vc, out, cu_q, max_q, seq_lens, window, block_table, ks, vs, fused=True, softmax_scale=1.0,
              q_rotated=False):
    """아래 _attention 과 같음. SOLO_ATTN_CHECK=1 이면 호출마다 (graph 안에서도) 검사를 덧붙임 (진단용).
    q_rotated=True: q 가 이미 RHT 회전됨 (vLLM _rht_fwd 와 같은 값, bf16) → 커널은 출력 쪽 역 RHT 만 (fused 일 때)."""
    if q_rotated and fused:
        fused = 2
    _attention(q, kc, vc, out, cu_q, max_q, seq_lens, window, block_table, ks, vs, fused, softmax_scale)
    if _CHECK:
        _check(q, kc, vc, out, cu_q, max_q, seq_lens, window, block_table, ks, vs, fused, softmax_scale)


# ---- 진단: 같은 호출을 한 번 더 (비트 비교) + Triton 과 비교. 통계는 GPU 텐서에 누적 → 프로세스 끝에 출력 ----
_CHECK = bool(os.environ.get("SOLO_ATTN_CHECK"))
_ck = {"sites": {}, "stats": None, "s2": None, "s3": None}


def _check(q, kc, vc, out, cu_q, max_q, seq_lens, window, block_table, ks, vs, fused, softmax_scale):
    from . import borrowed as B
    dev = q.device
    if _ck["stats"] is None:
        _ck["stats"] = torch.zeros(256, 6, dtype=torch.float32, device=dev)   # [다른 원소 수 최대, 누적 호출 중 다른 호출 수, Triton 상대 오차 최대, 호출 수]
        _ck["s2"] = torch.empty(512 * 32 * 512, dtype=torch.bfloat16, device=dev)
        _ck["s3"] = torch.empty(512 * 32 * 512, dtype=torch.bfloat16, device=dev)
        import atexit
        atexit.register(_check_report)
        _exit0 = os._exit                    # 시험 스크립트가 os._exit 로 끝나므로 그 앞에서 보고 (진단 모드에서만)

        def _exit_with_report(code):
            try:
                _check_report()
            finally:
                _exit0(code)
        os._exit = _exit_with_report
    key = (q.shape[2], max_q if max_q <= 4 else ">4", seq_lens.shape[0], torch.cuda.is_current_stream_capturing())
    site = _ck["sites"].setdefault(key, len(_ck["sites"]))
    n = q.shape[0] * q.shape[1] * q.shape[2]
    o2 = _ck["s2"][:n].view(q.shape)
    o3 = _ck["s3"][:n].view(q.shape)
    _attention(q, kc, vc, o2, cu_q, max_q, seq_lens, window, block_table, ks, vs, fused, softmax_scale)
    B.attention(q, kc, vc, o3, cu_q, max_q, seq_lens, 0, window, block_table, ks, vs)
    # 실제 요청의 행만 (패딩 토큰 행은 아무도 안 씀)
    T = cu_q[-1]
    rows = (torch.arange(q.shape[0], device=dev) < T)[:, None, None]
    d = ((out != o2) & rows).sum().float()
    st = _ck["stats"][site]
    st[0] = torch.maximum(st[0], d)
    st[1] += (d > 0).float()
    ref = torch.where(rows, o3.float(), torch.zeros((), device=dev))
    err = (torch.where(rows, out.float(), torch.zeros((), device=dev)) - ref).abs().max() / ref.abs().max().clamp_min(1e-30)
    st[2] = torch.maximum(st[2], torch.nan_to_num(err, nan=-1.0))
    st[3] += 1
    st[4] += (torch.isnan(out.float()) & rows).any().float()        # 우리 출력에 NaN 이 있던 호출 수
    st[5] += (torch.isnan(o3.float()) & rows).any().float()         # Triton 출력에 NaN 이 있던 호출 수


def _check_report():
    s = _ck["stats"].cpu()
    print("[attn check] (hd, max_q, 요청 수, graph): 다른 원소 최대 / 두 번 실행이 다른 호출 수 / Triton 대비 상대 오차 최대 (NaN 제외) / 호출 수 / 우리 NaN 호출 / Triton NaN 호출", flush=True)
    for key, i in sorted(_ck["sites"].items(), key=lambda kv: kv[1]):
        a = s[i].tolist()
        print(f"[attn check] {key}: {a[0]:.0f} / {a[1]:.0f} / {a[2]:.3g} / {a[3]:.0f} / {a[4]:.0f} / {a[5]:.0f}", flush=True)


def _attention(q, kc, vc, out, cu_q, max_q, seq_lens, window, block_table, ks, vs, fused=True, softmax_scale=1.0):
    """borrowed.attention 과 같은 인자 (max_k 없음). q (T, nq, hd) bf16 → out (T, nq, hd) bf16.
    window = vLLM window_size 튜플 ((-1,-1) 또는 (W-1, 0)). cu_q (요청+1,), seq_lens (요청,), block_table (요청, 최대 블록) int32.
    max_q <= 4: 디코드 커널 하나. max_q > 4 (프리필·섞인 단계): 디코드 커널 (쿼리 <= 4 인 요청만) + 프리필 커널 (나머지).
    T <= 512 토큰 (프리필 커널의 가상 요청 수 한도)."""
    hd, nkv = check_layout(kc, vc, ks, vs)
    nq = q.shape[1]
    qpkv = nq // nkv
    assert q.shape[2] == hd and q.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    nseq = seq_lens.shape[0]
    assert nseq <= MAXSEQ and nkv <= 16 and cu_q.dtype == torch.int32 and seq_lens.dtype == torch.int32
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    part, cnt = _buffers(q.device)
    W = window[0] + 1 if window[0] >= 0 else 0
    rht_norm = hd                                       # 2 의 거듭제곱 → largest_power_of_2_divisor(hd) = hd
    if not fused:
        import vllm.v1.attention.ops.int4_per_token_head as int4ops
        q = int4ops._rht_fwd(q)
    for t in (q, out):
        assert t.stride(2) == 1 and t.data_ptr() % 16 == 0 and t.stride(0) % 8 == 0 and t.stride(1) % 8 == 0
    sg = signs(hd, q.device)
    args = (q.data_ptr(), q.stride(0), q.stride(1), out.data_ptr(), out.stride(0), out.stride(1),
            kc.data_ptr(), kc.stride(0), kc.stride(1), kc.stride(2),
            block_table.data_ptr(), block_table.stride(0), seq_lens.data_ptr(), cu_q.data_ptr(),
            nseq, nkv, W, float(softmax_scale) / rht_norm, sg.data_ptr(), int(fused),
            part.data_ptr(), cnt.data_ptr())
    r = rows_for(hd, qpkv, min(max_q, 4))
    fn, smem, G, nt, psz, _ = _kernel(hd, r)
    fn.launch(G, nt, smem, *args, MINP.get((hd, r), 2))
    if max_q > 4:
        fn, smem, G, nt, psz, R = _kernel(hd, "pf")
        assert q.shape[0] // (R // qpkv) + nseq <= MAXV, "프리필 커널: 토큰 수 한도 (512)"
        if _pf_pair[hd]:                    # 블록 = 쌍 하나: grid = 쌍 수의 상한 (가상 요청 <= 토큰/BQ + 요청 수), 남는 블록은 바로 끝남
            G = (-(-q.shape[0] // (R // qpkv)) + nseq) * nkv
        fn.launch(G, nt, smem, *args, MINP_PF, 4)
    if not fused:
        int4ops._rht_inv_out(out, rht_norm)
