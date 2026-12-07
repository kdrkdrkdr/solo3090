// int4 KV paged attention (디코드: 요청당 쿼리 1..4 토큰) — vLLM `_attn_packed` + `reduce_segments`
// (vllm/v1/attention/ops/int4_per_token_head.py, 로컬 패치판) 를 대신하는 CUDA 커널.
//
// KV 캐시 형식 (쓰기는 그대로 vLLM `_reshape_cache_int4_kernel`):
//   (블록, 토큰, KV 헤드) 마다 연속 레코드 HD+8 바이트 = [K 니블 HD/2 | ks f32 | V 니블 HD/2 | vs f32]
//   니블: 바이트 i 의 아래 4비트 = 차원 2i, 위 4비트 = 차원 2i+1 (0..15). RHT 회전된 값의 토큰·헤드별 비대칭 양자화.
//   scale f32 의 가수 아래 4비트 = 영점 zp (0..15), 나머지 비트 = scale.  실제 값 = scale × (u - zp).
//   주소 = kv + 블록번호 × s_blk + (위치 % 16) × s_tok + 헤드 × s_head  (LBNHC: 토큰 바깥, 헤드 안).
//
// 계산 (vLLM 과 같은 식, 정밀도는 같거나 더 높음):
//   점수 S = Σ_d q_d × ks × (k_d - zp_k) × scale,  P = softmax (온라인, fp32),  out = Σ P × vs × (v_d - zp_v) / ΣP
//   - q (RHT 회전 후) 를 행별 16비트 고정소수 q16 = round(q / qmax × 32767) 로 → 상위 바이트 (s8) + 하위 바이트 (u8)
//     두 번의 int8 mma (니블 u8 그대로) → 정수 합이 정확 → Σq16(k - zp) 도 정수로 정확 (영점 상쇄 오차 없음).
//     (vLLM 은 q bf16 × k bf16 의 fp32 누적: q 를 bf16 로 반올림. q16 의 상대 오차는 그보다 작음)
//   - P·vs 를 타일 (TK 키) 마다 행별 최대값 기준 16비트 고정소수 Pq (0..65535) 로 → 상위·하위 바이트 두 번의 int8 mma.
//     영점 보정 Σ Pq × zp_v 도 같은 Pq 로 정수 계산 → (Σ Pq v - Σ Pq zp) × (pmax / 65535). 오차 ≤ 타일 최대 기여의 2^-17 수준.
//     (vLLM 은 P·vs 를 fp16 으로 반올림해 fp16 mma)
//   - 마스크: 인과 (키 <= 쿼리 위치), sliding window (쿼리 위치 - 키 < W), 요청 안의 쿼리 토큰 수.
//
// RHT 경계: vLLM 은 q 에 RHT (_rht_fwd: 부호 × Hadamard, bf16) → 커널 → 출력에 역 RHT (_rht_inv_out) 를 커널 밖에서 함.
//   fused=0: 이 커널도 회전된 q (bf16) 를 받아 회전된 출력 (bf16) 을 씀 → 바깥에서 같은 _rht_fwd / _rht_inv_out.
//   fused=1: 원래 q 를 받아 커널 안에서 fp32 로 부호 × FWHT (= _rht_fwd), 출력도 FWHT × 부호 / HD (= _rht_inv_out) 후 bf16.
//            (q 회전·출력 회전의 bf16 반올림이 없어지는 것 외에는 같은 식. 작은 커널 5 개가 빠짐)
//
// 작업 분배 (stream-K, 결정적): (요청, KV 헤드) 쌍마다 키 구간 [klo, seq_len) 을 TK 키 타일로 → 전체 타일 열을
//   블록 G 개에 연속 구간으로 똑같이 나눔. 쌍 전체를 맡은 블록은 바로 출력. 나뉜 쌍은 조각마다 (acc, M, L) fp32 를
//   작업 버퍼에 쓰고, 마지막에 도착한 블록 (원자 카운터) 이 조각 순서대로 합쳐 출력 (어느 블록이 마지막이든 같은 순서 → 비트 결정적).
//   카운터는 마지막 블록이 0 으로 되돌림 → CUDA graph 재실행 가능. 메타데이터 (cu_q, seq_lens, 블록표) 는 GPU 에서 읽음.
//
// 블록 구조 (타일마다): cp.async 로 레코드 TK 개를 공유 메모리에 NST 단 미리 올림 →
//   A) S^T = K · Q^T  (mma m16n8k32: 키 16 행 × 쿼리 행 8 열, 워프 하나가 (키 16, 쿼리 행 8) 한 칸) → sS
//   B) 행별 온라인 softmax, Pq 양자화 → sP (PV 의 B 조각 순서)
//   C) out^T += V^T · P^T  (mma: 차원 16 행 × 쿼리 행 8 열, 워프마다 차원 64·128 개 담당, acc 는 레지스터 fp32)
// GQA: 같은 KV 헤드를 쓰는 쿼리 행 (토큰 × q 헤드 QPKV 개) 전부를 한 번 읽은 KV 로 계산.
#include <cuda_bf16.h>
#include <stdint.h>

#define BS 16                           // KV 블록 크기 (토큰)
#define MAXSEQ 32                       // 한 번에 처리하는 최대 요청 수
#define NEG_INF __int_as_float(0xff800000)
#ifdef DEBUG_RACE
// 진단용: 쌍 끝 출력 정리 버퍼를 쓰는 순간 아직 C 단계를 안 끝낸 워프가 있으면 셈 (FIX_RACE 를 끄고 빌드해 확인)
extern "C" __device__ int attn_race = 0;
#endif

__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// A u8 (니블) × B s8 / u8 → s32 누적
__device__ __forceinline__ void mma_us(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_uu(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {        // 2^x (ex2.approx, -inf → 0)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t ld_s32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// 공유 메모리 배치 (호스트는 <이름>_smem 전역 변수로 크기를 읽음)
template <int HD, int R, int NW, int TK, int NST>
struct Lay {
    static constexpr int REC = HD + 8;                                   // 레코드 바이트
    static constexpr int RS = ((REC - 16 + 127) / 128) * 128 + 16;       // 공유 메모리 레코드 간격 ≡ 16 (mod 128): K·V 읽기 뱅크 충돌 없음
    static constexpr int SST = TK + 4;                                   // sS 행 간격 (float)
    static constexpr int PST = TK + 16;                                  // sP 행 간격 (바이트)
    static constexpr int QST = HD + 8;                                   // sQ16 행 간격 (int16)
    static constexpr int OR = R > 16 ? 16 : R;                           // 출력 정리 한 번에 다루는 행 수
    static constexpr int OST = HD + 4;                                   // sO 행 간격 (float)
    static constexpr int UB0 = R * QST * 2 > OR * OST * 4 ? R * QST * 2 : OR * OST * 4;
    // Q 준비·출력 정리 버퍼: 타일 버퍼 하나에 들어가면 그 순간 비어 있는 타일 버퍼를 빌려 씀 (공유 메모리 절약 → 블록 수 ↑)
    static constexpr bool ALIAS = TK * RS >= UB0;
    static constexpr int UB = ALIAS ? 0 : (UB0 + 15) / 16 * 16;
    static constexpr int O_S = NST * TK * RS;
    static constexpr int O_P = O_S + R * SST * 4;
    static constexpr int O_U = O_P + 2 * R * PST;
    static constexpr int O_ROW = O_U + UB;
    static constexpr int O_INFO = O_ROW + 7 * R * 4;
    static constexpr int O_SG = O_INFO + (MAXSEQ * 8 + MAXSEQ + 4) * 4;     // RHT 부호 (HD 512 만: 레지스터 대신)
    static constexpr int BYTES = O_SG + (HD > 256 ? HD * 4 : 0);
};

// x[EPL] (원소 e = lane × EPL + i) 의 길이 HD 비정규 Walsh-Hadamard (Sylvester 순서, H·x)
template <int EPL>
__device__ __forceinline__ void fwht(float (&x)[EPL], int lane) {
#pragma unroll
    for (int h = 1; h < EPL; h <<= 1)
#pragma unroll
        for (int i = 0; i < EPL; i++)
            if (!(i & h)) {
                float a = x[i], b = x[i + h];
                x[i] = a + b;
                x[i + h] = a - b;
            }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int i = 0; i < EPL; i++) {
            float y = __shfl_xor_sync(0xffffffffu, x[i], m);
            x[i] = (lane & m) ? (y - x[i]) : (x[i] + y);
        }
}

template <int HD, int QPKV, int R, int NW, int TK, int NST>
__device__ __forceinline__ void attn_body(
    const __nv_bfloat16* __restrict__ q, long long q_s0, long long q_s1,
    __nv_bfloat16* __restrict__ out, long long o_s0, long long o_s1,
    const uint8_t* __restrict__ kv, long long s_blk, long long s_tok, long long s_head,
    const int* __restrict__ bt, long long bt_s, const int* __restrict__ seq_lens, const int* __restrict__ cu_q,
    int nseq, int nkv, int window, float scale, const float* __restrict__ signs, int fused,
    float* __restrict__ part, int* __restrict__ cnt, int minp) {
    using L_ = Lay<HD, R, NW, TK, NST>;
    constexpr int NT = NW * 32;
    constexpr int HB = HD / 2;                  // K (또는 V) 바이트
    constexpr int RS = L_::RS, SST = L_::SST, PST = L_::PST, QST = L_::QST, OR = L_::OR, OST = L_::OST;
    constexpr int CH = L_::REC / 8;             // 레코드당 8바이트 조각 수
    constexpr int MT = TK / 16;                 // A 단계 키 m-타일 수
    constexpr int NR = R / 8;                   // 쿼리 행 n-타일 수
    constexpr int KS = HD / 32;                 // A 단계 k-스텝 수
    constexpr int PVM = HD / 16 / NW;           // C 단계 워프당 차원 m-타일 수
    constexpr int NG = PVM / 4;                 // 워프당 차원 단어 묶음 (묶음 = 단어 8 개 = 차원 64)
    constexpr int KB = TK / 32;                 // C 단계 k-스텝 수
    constexpr int EPT = (R * TK / NT >= 4) ? 4 : 2;     // B 단계 스레드당 키
    constexpr int TPR = TK / EPT;               // B 단계 행당 스레드
    constexpr int EPL = HD / 32;                // 행을 워프 하나가 다룰 때 레인당 원소
    constexpr int PSZ = R * HD + 2 * R;         // 조각 작업 버퍼 한 칸 (float)
    constexpr uint32_t M4 = 0x0F0F0F0Fu;
    static_assert(MT * NR <= NW, "phase A: one cell per warp");
    static_assert(PVM % 4 == 0 && PVM >= 4, "phase C: dim m-tiles per warp multiple of 4");
    static_assert(R * TPR <= NT && (R * TPR) % 32 == 0 && NST >= 3, "phase B threads / stages");
    static_assert(TK % 32 == 0 && R % 8 == 0 && R % QPKV == 0, "shape");

    extern __shared__ __align__(16) uint8_t smem[];
    float* sS = reinterpret_cast<float*>(smem + L_::O_S);
    uint8_t* sPh = smem + L_::O_P;
    uint8_t* sPl = sPh + R * PST;
    int16_t* sQ16 = reinterpret_cast<int16_t*>(smem + L_::O_U);
    float* sO = reinterpret_cast<float*>(smem + L_::O_U);
    auto use_u = [&](int buf) {            // ALIAS: 타일 버퍼 buf 를 Q·출력 버퍼로
        if (L_::ALIAS) {
            sQ16 = reinterpret_cast<int16_t*>(smem + buf * (TK * RS));
            sO = reinterpret_cast<float*>(smem + buf * (TK * RS));
        }
    };
    float* sAlpha = reinterpret_cast<float*>(smem + L_::O_ROW);
    float* sQs = sAlpha + R;
    int* sCorr = reinterpret_cast<int*>(sQs + R);
    float* sQsc = reinterpret_cast<float*>(sCorr + R);
    int* sQsum = reinterpret_cast<int*>(sQsc + R);
    float* sM = reinterpret_cast<float*>(sQsum + R);
    float* sL = sM + R;
    int* sInfo = reinterpret_cast<int*>(smem + L_::O_INFO);     // 요청마다 8 칸: q0 qlen ctx klo khi kfirst ntile -
    int* sPref = sInfo + MAXSEQ * 8;                            // 요청별 타일 누적 (쌍 타일 수 × nkv)
    int* sFlag = sPref + MAXSEQ + 1;
    float* sSg = reinterpret_cast<float*>(smem + L_::O_SG);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
    if (HD > 256)
        for (int i = tid; i < HD; i += NW * 32) sSg[i] = fused ? signs[i] : 1.f;     // (아래 첫 __syncthreads 뒤에 읽음)
    const int blk = blockIdx.x;

    // ---- 요청 정보·타일 누적 (모든 블록이 똑같이 계산) ----
    if (tid < nseq) {
        const int q0 = cu_q[tid], qlen = cu_q[tid + 1] - q0, sl = seq_lens[tid], ctx = sl - qlen;
        const int klo = window > 0 ? max(0, ctx - window + 1) : 0;
        // 쿼리가 이 커널 행 수 (R / QPKV 토큰) 보다 긴 요청은 건너뜀 → 섞인 단계에서 프리필 커널 (attn_pf_*) 이 맡음
        const int nt = (qlen > 0 && qlen <= R / QPKV && sl > klo) ? (sl + TK - 1) / TK - klo / TK : 0;
        int* f = sInfo + tid * 8;
        f[0] = q0; f[1] = qlen; f[2] = ctx; f[3] = klo; f[4] = sl; f[5] = klo / TK * TK; f[6] = nt;
    }
    __syncthreads();
    if (tid == 0) {
        sFlag[1] = 0;
        int a = 0, np = 0;
        for (int s = 0; s < nseq; s++) { sPref[s] = a; a += sInfo[s * 8 + 6] * nkv; np += sInfo[s * 8 + 6] > 0 ? nkv : 0; }
        sPref[nseq] = a;
        *sFlag = np;                        // 쌍 수 (블록 수 하한)
    }
    __syncthreads();
    const int T = sPref[nseq];
    // 쓰는 블록 수: 블록당 최소 minp 타일 (조각이 너무 잘면 조각 쓰기·합치기 비용이 커짐)
    //   단 쌍 수보다는 적게 쓰지 않음 (쌍 하나의 고정 지연이 커서 한 블록에 여러 쌍을 몰면 느림)
    const int G = max(1, min((int)gridDim.x, max(*sFlag, T / max(1, minp))));
    if (blk >= G) return;
    // 32비트로 충분: T <= 32 요청 × 16 헤드 × 257 타일, G <= 수백
    const int start = (int)((unsigned)(blk * T) / (unsigned)G), end = (int)((unsigned)((blk + 1) * T) / (unsigned)G);
    if (start >= end) return;

    auto seq_of = [&](int t) { int s = 0; while (sPref[s + 1] <= t) s++; return s; };
    auto owner = [&](int t) { return (int)((unsigned)((t + 1) * G - 1) / (unsigned)T); };          // 타일 t 를 맡은 블록
    auto bstart = [&](int bb) { return (int)((unsigned)(bb * T) / (unsigned)G); };
    // RHT 부호 (레인이 맡는 원소 lane × EPL + i 는 Q 준비·출력 정리에서 같음) → 레지스터에 한 번
    // (HD 512 커널은 레지스터가 빠듯해 그때그때 읽음)
    constexpr bool SGN_REG = HD <= 256;
    float sgn[SGN_REG ? EPL : 1];
    auto sg = [&](int i) { return SGN_REG ? sgn[SGN_REG ? i : 0] : sSg[lane * EPL + i]; };
    if (SGN_REG)
#pragma unroll
    for (int v = 0; v < (SGN_REG ? EPL / 4 : 0); v++) {
        const float4 y = fused ? reinterpret_cast<const float4*>(signs + lane * EPL)[v] : make_float4(1.f, 1.f, 1.f, 1.f);
        sgn[4 * v] = y.x; sgn[4 * v + 1] = y.y; sgn[4 * v + 2] = y.z; sgn[4 * v + 3] = y.w;
    }

    // 타일 커서: 타일 번호를 하나씩 늘리며 (요청, 헤드, 타일) 을 따라감 (매번 누적표를 훑지 않게)
    struct Cur { int s, h, j, nt; };
    auto cur_at = [&](int t) {
        Cur u; u.s = seq_of(t); u.nt = sInfo[u.s * 8 + 6];
        const int rem = t - sPref[u.s]; u.h = rem / u.nt; u.j = rem - u.h * u.nt; return u;
    };
    auto cur_next = [&](Cur& u) {
        if (++u.j == u.nt) {
            u.j = 0;
            if (++u.h == nkv) {
                u.h = 0;
                do { u.s++; } while (u.s < nseq && sInfo[u.s * 8 + 6] == 0);
                if (u.s < nseq) u.nt = sInfo[u.s * 8 + 6];
            }
        }
    };

    // ---- 타일의 레코드를 버퍼 buf 로 (cp.async 8B). 키 하나를 스레드 TPK 개가 조각 tq, tq+TPK, ... 로 나눠 읽음
    //      (같은 명령의 레인들이 레코드의 연속 구간 → 섹터 단위로 모임). 범위 밖 키는 읽지 않음 (마스크됨) ----
    constexpr int TPK = NT / TK;
    static_assert(NT % TK == 0, "threads per key");
    // 다음 발행 타일의 블록 번호를 한 타일 앞서 읽어 둠 (발행 경로에서 블록표 읽기 지연을 없앰). -1 = 읽지 않는 키
    auto prep = [&](const Cur& u) {
        const int* f = sInfo + u.s * 8;
        const int ka = f[5] + u.j * TK + tid / TPK;
        return (ka >= f[3] && ka < f[4]) ? bt[u.s * bt_s + ka / BS] : -1;
    };
    auto issue = [&](bool on, const Cur& u, int buf, int pbv) {
        if (on) {
            const int* f = sInfo + u.s * 8;
            const int key = tid / TPK, tq = tid - key * TPK;
            const int ka = f[5] + u.j * TK + key;
            if (pbv >= 0) {
                const long long pb = pbv;
                const uint8_t* src = kv + pb * s_blk + (ka % BS) * s_tok + u.h * s_head;
                uint8_t* dst = smem + buf * (TK * RS) + key * RS;
#pragma unroll
                for (int ch = tq; ch < CH; ch += TPK) cp_async8(dst + ch * 8, src + ch * 8);
            }
        }
        cp_async_commit();
    };

    Cur ic = cur_at(start);
    int inext = start;
    int ipb = prep(ic);
#pragma unroll
    for (int i = 0; i < NST - 1; i++) {
        const bool on = inext < end;
        issue(on, ic, i, ipb);
        if (on) { inext++; if (inext < end) { cur_next(ic); ipb = prep(ic); } }
    }

    // 워프별 A 단계 칸
    const bool a_on = warp < MT * NR;
    const int a_mt = warp % MT, a_nt = warp / MT;
    uint32_t qh[KS][2], ql[KS][2];              // Q 의 B 조각 (상위 s8 / 하위 u8)
    float qf[2];                                // 행 (2c, 2c+1) 의 qmax/32767 × scale × log2e
    int qsm[2];                                 // 행의 Σ q16
    float acc[NG][4][NR][4];                    // C 단계 누적 (차원 × 행)
    float Mrow = NEG_INF, Lrow = 0.f;         // B 단계 스레드의 행 상태 (밑 2)
    const int b_r = tid / TPR, b_q4 = tid % TPR;
    const bool b_on = tid < R * TPR;
    int cs = -1, cq0 = 0, cqlen = 0, cctx = 0, ch_ = 0;   // 현재 쌍
    int tdone = 0;                                          // (DEBUG_RACE) 이 블록이 끝낸 타일 수

    // ---- 단계 함수들 ----
    // 쌍 시작: Q 준비 (워프당 행 하나씩: 읽기 → [부호 × FWHT] → 행 최대 → q16), Q 조각, 누적 초기화. 동기화 포함.
    auto begin_pair = [&](const Cur& u) {
            // ---- 쌍 시작: Q 준비 (워프당 행 하나씩: 읽기 → [부호 × FWHT] → 행 최대 → q16) ----
            const int* f = sInfo + u.s * 8;
            const int h = u.h;
            cs = u.s; cq0 = f[0]; cqlen = f[1]; cctx = f[2]; ch_ = h;
#pragma unroll
            for (int r = warp, rr = 0; rr < (R + NW - 1) / NW; rr++, r += NW) if (r < R) {
                const int qi = r / QPKV, hq = h * QPKV + r % QPKV;
                float x[EPL];
                if (qi < cqlen) {
                    const uint4* p = reinterpret_cast<const uint4*>(q + (cq0 + qi) * q_s0 + hq * q_s1 + lane * EPL);
#pragma unroll
                    for (int v = 0; v < EPL / 8; v++) {
                        uint4 u = p[v];
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            float2 ff = __bfloat1622float2(b2[e]);
                            x[v * 8 + 2 * e] = ff.x;
                            x[v * 8 + 2 * e + 1] = ff.y;
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] = 0.f;
                }
                if (fused & 1) {                        // (fused 2 = q 는 이미 회전됨)
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] *= sg(i);
                    fwht<EPL>(x, lane);
                }
                float amax = 0.f;
#pragma unroll
                for (int i = 0; i < EPL; i++) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
                for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                const float inv = amax > 0.f ? 32767.f / amax : 0.f;
                int sum = 0;
                int16_t v16[EPL];
#pragma unroll
                for (int i = 0; i < EPL; i++) {
                    int v = __float2int_rn(x[i] * inv);
                    v = max(-32767, min(32767, v));
                    v16[i] = (int16_t)v;
                    sum += v;
                }
#pragma unroll
                for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
                uint4* d = reinterpret_cast<uint4*>(sQ16 + r * QST + lane * EPL);
#pragma unroll
                for (int v = 0; v < EPL / 8; v++) d[v] = reinterpret_cast<const uint4*>(v16)[v];
                if (lane == 0) {
                    sQsc[r] = amax * (1.f / 32767.f) * scale * 1.4426950408889634f;
                    sQsum[r] = sum;
                }
            }
            __syncthreads();
            if (a_on) {
                const int16_t* qr = sQ16 + (a_nt * 8 + g) * QST + 8 * c;
#pragma unroll
                for (int k = 0; k < KS; k++) {
                    const uint4 u = *reinterpret_cast<const uint4*>(qr + 32 * k);     // 차원 2(16k+4c) .. +7
                    const uint32_t w[4] = {u.x, u.y, u.z, u.w};                       // w[i] = (v_{2i}, v_{2i+1})
                    uint32_t eh = 0, el = 0, oh = 0, ol = 0;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        el |= (w[i] & 0xFFu) << (8 * i);
                        eh |= ((w[i] >> 8) & 0xFFu) << (8 * i);
                        ol |= ((w[i] >> 16) & 0xFFu) << (8 * i);
                        oh |= ((w[i] >> 24) & 0xFFu) << (8 * i);
                    }
                    qh[k][0] = eh; qh[k][1] = oh; ql[k][0] = el; ql[k][1] = ol;
                }
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    qf[e] = sQsc[a_nt * 8 + 2 * c + e];
                    qsm[e] = sQsum[a_nt * 8 + 2 * c + e];
                }
            }
#pragma unroll
            for (int gg = 0; gg < NG; gg++)
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                    for (int n = 0; n < NR; n++)
#pragma unroll
                        for (int e = 0; e < 4; e++) acc[gg][t4][n][e] = 0.f;
            Mrow = NEG_INF;
            Lrow = 0.f;
            };
    // A) S^T = K · Q^T  → sS
    auto phase_a = [&](const uint8_t* st, int k0) {
        if (a_on) {
            int Ch[4] = {0, 0, 0, 0}, Cl[4] = {0, 0, 0, 0}, Ch2[4] = {0, 0, 0, 0}, Cl2[4] = {0, 0, 0, 0};
            const uint8_t* kp0 = st + (a_mt * 16 + g) * RS + 4 * c;
            const uint8_t* kp1 = kp0 + 8 * RS;
#pragma unroll
            for (int k = 0; k < KS; k++) {          // 누적 사슬 둘 (짝·홀 k) → IMMA 지연이 덜 직렬
                const uint32_t w0 = ld_s32(kp0 + 16 * k), w1 = ld_s32(kp1 + 16 * k);
                const uint32_t a[4] = {w0 & M4, w1 & M4, (w0 >> 4) & M4, (w1 >> 4) & M4};
                mma_us((k & 1) ? Ch2 : Ch, a, qh[k][0], qh[k][1]);
                mma_uu((k & 1) ? Cl2 : Cl, a, ql[k][0], ql[k][1]);
            }
#pragma unroll
            for (int e = 0; e < 4; e++) { Ch[e] += Ch2[e]; Cl[e] += Cl2[e]; }
#pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                const int kk = a_mt * 16 + g + 8 * hk, ka = k0 + kk;
                const int kb = __float_as_int(*reinterpret_cast<const float*>(st + kk * RS + HB));
                const float ksc = __int_as_float(kb & ~15);
                const int zp = kb & 15;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int rr = a_nt * 8 + 2 * c + e, qi = rr / QPKV, qa = cctx + qi;
                    const bool ok = qi < cqlen && ka <= qa && (window <= 0 || qa - ka < window);
                    const int si = Ch[2 * hk + e] * 256 + Cl[2 * hk + e] - zp * qsm[e];
                    sS[rr * SST + kk] = ok ? (float)si * qf[e] * ksc : NEG_INF;
                }
            }
        }
    };
    // B) 온라인 softmax (밑 2), P·vs → 16비트 Pq (논리 키 순서로 sP 에)
    auto phase_b = [&](const uint8_t* st) {
        if (b_on) {
            const int L0 = EPT * b_q4;
            float sv[EPT];
            int ph[EPT];
#pragma unroll
            for (int i = 0; i < EPT; i++) {
                const int Lk = L0 + i, lo = Lk & 31;
                ph[i] = (Lk & ~31) + 2 * ((lo & 15) >> 2) + 8 * (lo & 3) + (lo >> 4);   // 논리 키 → 실제 키
                sv[i] = sS[b_r * SST + ph[i]];
            }
            float tm = sv[0];
#pragma unroll
            for (int i = 1; i < EPT; i++) tm = fmaxf(tm, sv[i]);
#pragma unroll
            for (int m = 1; m < TPR; m <<= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, m));
            const float mn = fmaxf(Mrow, tm);
            const float mu = mn == NEG_INF ? 0.f : mn;
            const float alpha = ex2(Mrow - mu);
            float p[EPT], pv[EPT], ls = 0.f, pm = 0.f;
            int zp[EPT];
#pragma unroll
            for (int i = 0; i < EPT; i++) {
                p[i] = ex2(sv[i] - mu);
                ls += p[i];
                const int vb = __float_as_int(*reinterpret_cast<const float*>(st + ph[i] * RS + HD + 4));
                zp[i] = vb & 15;
                pv[i] = p[i] > 0.f ? p[i] * __int_as_float(vb & ~15) : 0.f;
                pm = fmaxf(pm, pv[i]);
            }
#pragma unroll
            for (int m = 1; m < TPR; m <<= 1) {
                ls += __shfl_xor_sync(0xffffffffu, ls, m);
                pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, m));
            }
            Lrow = Lrow * alpha + ls;
            Mrow = mn;
            const float inv = pm > 0.f ? 65535.f / pm : 0.f;
            uint32_t hw = 0, lw = 0;
            int corr = 0;
#pragma unroll
            for (int i = 0; i < EPT; i++) {
                const uint32_t pq = min(__float2uint_rn(pv[i] * inv), 65535u);
                corr += (int)pq * zp[i];
                hw |= (pq >> 8) << (8 * i);
                lw |= (pq & 0xFFu) << (8 * i);
            }
#pragma unroll
            for (int m = 1; m < TPR; m <<= 1) corr += __shfl_xor_sync(0xffffffffu, corr, m);
            if (EPT == 4) {
                *reinterpret_cast<uint32_t*>(sPh + b_r * PST + L0) = hw;
                *reinterpret_cast<uint32_t*>(sPl + b_r * PST + L0) = lw;
            } else {
                *reinterpret_cast<uint16_t*>(sPh + b_r * PST + L0) = (uint16_t)hw;
                *reinterpret_cast<uint16_t*>(sPl + b_r * PST + L0) = (uint16_t)lw;
            }
            if (b_q4 == 0) {
                sAlpha[b_r] = alpha;
                sQs[b_r] = pm * (1.f / 65535.f);
                sCorr[b_r] = corr;
            }
        }
    };
    // C) out^T += V^T · P^T
    auto phase_c = [&](const uint8_t* st) {
        // A 조각 (V^T: 차원 16 × 논리 키 32): 논리 키 16h + 4c + i ↔ 실제 키 2c + 8i + h (뱅크 충돌 없는 배치)
        // m-타일 t4 의 행 g ↔ 차원 8(jb+g) + 2t4, 행 g+8 ↔ 그 다음 차원.
#pragma unroll
        for (int gg = 0; gg < NG; gg++) {
            const int jb = (warp * NG + gg) * 8;
            uint32_t va[KB][4][4];
#pragma unroll
            for (int kb = 0; kb < KB; kb++)
#pragma unroll
                for (int hb = 0; hb < 2; hb++) {
                    const uint8_t* vp = st + (kb * 32 + 2 * c + hb) * RS + HB + 4 + 4 * (jb + g);
                    const uint32_t w0 = ld_s32(vp), w1 = ld_s32(vp + 8 * RS), w2 = ld_s32(vp + 16 * RS),
                                   w3 = ld_s32(vp + 24 * RS);
                    const uint32_t x01l = __byte_perm(w0, w1, 0x5140), x01h = __byte_perm(w0, w1, 0x7362);
                    const uint32_t x23l = __byte_perm(w2, w3, 0x5140), x23h = __byte_perm(w2, w3, 0x7362);
                    const uint32_t tt[4] = {__byte_perm(x01l, x23l, 0x5410), __byte_perm(x01l, x23l, 0x7632),
                                            __byte_perm(x01h, x23h, 0x5410), __byte_perm(x01h, x23h, 0x7632)};
#pragma unroll
                    for (int t4 = 0; t4 < 4; t4++) {
                        va[kb][t4][2 * hb] = tt[t4] & M4;
                        va[kb][t4][2 * hb + 1] = (tt[t4] >> 4) & M4;
                    }
                }
#pragma unroll
            for (int n = 0; n < NR; n++) {
                // 누적 하나: 상위 바이트 mma → ×256 − 영점 보정 (IMAD 하나) → 하위 바이트 mma 를 이어서 누적
                int Cv[4][4];
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                    for (int e = 0; e < 4; e++) Cv[t4][e] = 0;
                const int r0 = n * 8 + 2 * c;
                const int co[2] = {sCorr[r0], sCorr[r0 + 1]};
#pragma unroll
                for (int kb = 0; kb < KB; kb++) {
                    const int po = (n * 8 + g) * PST + kb * 32 + 4 * c;
                    const uint32_t h0 = ld_s32(sPh + po), h1 = ld_s32(sPh + po + 16);
#pragma unroll
                    for (int t4 = 0; t4 < 4; t4++) mma_uu(Cv[t4], va[kb][t4], h0, h1);
                }
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                    for (int e = 0; e < 4; e++) Cv[t4][e] = Cv[t4][e] * 256 - co[e & 1];
#pragma unroll
                for (int kb = 0; kb < KB; kb++) {
                    const int po = (n * 8 + g) * PST + kb * 32 + 4 * c;
                    const uint32_t l0 = ld_s32(sPl + po), l1 = ld_s32(sPl + po + 16);
#pragma unroll
                    for (int t4 = 0; t4 < 4; t4++) mma_uu(Cv[t4], va[kb][t4], l0, l1);
                }
                const float al[2] = {sAlpha[r0], sAlpha[r0 + 1]}, qs[2] = {sQs[r0], sQs[r0 + 1]};
                // 워프의 행들 중 최대가 바뀐 행이 없으면 (alpha == 1) 재척도 생략 (워프 단위 분기)
                if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
#pragma unroll
                    for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                        for (int e = 0; e < 4; e++)
                            acc[gg][t4][n][e] = fmaf(acc[gg][t4][n][e], al[e & 1], (float)Cv[t4][e] * qs[e & 1]);
                } else {
#pragma unroll
                    for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                        for (int e = 0; e < 4; e++) acc[gg][t4][n][e] = fmaf((float)Cv[t4][e], qs[e & 1], acc[gg][t4][n][e]);
                }
            }
        }

    };
    // 쌍 끝: 정규화 (/L) → [FWHT × 부호 / HD] → bf16  (나뉜 쌍은 조각 → 마지막 블록이 합침). 동기화 포함.
    auto end_pair = [&](int nt) {
            // ---- 쌍 끝: 정규화 (/L) → [FWHT × 부호 / HD] → bf16 ----
            auto finish_row = [&](int r, float (&x)[EPL], float lsum) {
                const int qi = r / QPKV;
                if (qi >= cqlen) return;
                const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
#pragma unroll
                for (int i = 0; i < EPL; i++) x[i] *= inv;
                if (fused) {
                    fwht<EPL>(x, lane);
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] *= sg(i) * (1.f / HD);
                }
                uint4* d = reinterpret_cast<uint4*>(out + (cq0 + qi) * o_s0 + (ch_ * QPKV + r % QPKV) * o_s1 + lane * EPL);
#pragma unroll
                for (int v = 0; v < EPL / 8; v++) {
                    uint4 u;
                    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
                    for (int e = 0; e < 4; e++) b2[e] = __floats2bfloat162_rn(x[v * 8 + 2 * e], x[v * 8 + 2 * e + 1]);
                    d[v] = u;
                }
            };
            const int P0 = sPref[cs] + ch_ * nt, P1 = P0 + nt;     // 이 쌍의 전체 타일 구간
            // 출력: acc (쌍 전체의 합) 와 행 합 sL → sO (OR 행씩) → 행마다 [FWHT × 부호] → bf16
            auto write_out = [&]() {
#pragma unroll
                for (int op = 0; op < R / OR; op++) {
#pragma unroll
                    for (int gg = 0; gg < NG; gg++)
#pragma unroll
                        for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                            for (int n = 0; n < NR; n++) {
                                if (n * 8 / OR != op) continue;
                                const int d0 = 8 * ((warp * NG + gg) * 8 + g) + 2 * t4;
                                const int r0 = n * 8 + 2 * c - op * OR;
                                *reinterpret_cast<float2*>(sO + r0 * OST + d0) =
                                    make_float2(acc[gg][t4][n][0], acc[gg][t4][n][2]);
                                *reinterpret_cast<float2*>(sO + (r0 + 1) * OST + d0) =
                                    make_float2(acc[gg][t4][n][1], acc[gg][t4][n][3]);
                            }
                    __syncthreads();
#pragma unroll
                    for (int r = warp, rr = 0; rr < (OR + NW - 1) / NW; rr++, r += NW) if (r < OR) {
                        float x[EPL];
#pragma unroll
                        for (int i = 0; i < EPL; i++) x[i] = sO[r * OST + lane * EPL + i];
                        finish_row(op * OR + r, x, sL[op * OR + r]);
                    }
                    __syncthreads();
                }
            };
            if (P0 >= start && P1 <= end) {
                if (b_on && b_q4 == 0) { sM[b_r] = Mrow; sL[b_r] = Lrow; }
                // ALIAS: sO 는 타일 t 의 버퍼 → 다른 워프가 아직 C(t) 에서 그 버퍼의 V 를 읽는 중일 수 있음.
                // (이 장벽이 없어서 엔진에서 실행마다 결과가 달랐음: 빠른 워프의 sO 쓰기가 느린 워프의 V 를 덮음)
#ifdef DEBUG_RACE
                if (L_::ALIAS && lane == 0 && atomicAdd(&sFlag[1], 0) < NW * tdone) atomicAdd(&attn_race, 1);
#endif
#ifndef NO_FIX_RACE
                if (L_::ALIAS) __syncthreads();
#endif
                write_out();
            } else {
                // 나뉜 쌍: 조각을 스레드 조각 순서 그대로 작업 버퍼에 (원소 k → pb[k·NT + tid]: 묶인 쓰기).
                // 마지막 도착 블록의 같은 스레드가 같은 원소들을 조각 순서대로 합쳐 레지스터 acc 로 → 같은 출력 경로.
                const int slot = (max(P0, start) == start) ? 0 : 1;
                float* pb = part + (long long)(blk * 2 + slot) * PSZ;
                {
                    int k = 0;
#pragma unroll
                    for (int gg = 0; gg < NG; gg++)
#pragma unroll
                        for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                            for (int n = 0; n < NR; n++)
#pragma unroll
                                for (int e = 0; e < 4; e++) pb[(k++) * NT + tid] = acc[gg][t4][n][e];
                }
                if (b_on && b_q4 == 0) { pb[R * HD + b_r] = Mrow; pb[R * HD + R + b_r] = Lrow; }
                __threadfence();
                __syncthreads();
                const int b0 = owner(P0), b1 = owner(P1 - 1);
                if (tid == 0) {
                    const int old = atomicAdd(cnt + cs * nkv + ch_, 1);
                    const int lastb = old == b1 - b0;
                    if (lastb) cnt[cs * nkv + ch_] = 0;
                    *sFlag = lastb;
                }
                __syncthreads();
                if (*sFlag) {
                    __threadfence();
                    const int sl0 = (P0 == bstart(b0)) ? 0 : 1;
                    float mx[NR][2], ls[NR][2];
#pragma unroll
                    for (int n = 0; n < NR; n++)
#pragma unroll
                        for (int j = 0; j < 2; j++) { mx[n][j] = NEG_INF; ls[n][j] = 0.f; }
#pragma unroll 1
                    for (int bb = b0; bb <= b1; bb++) {
                        const float* pp = part + (long long)(bb * 2 + (bb == b0 ? sl0 : 0)) * PSZ;
#pragma unroll
                        for (int n = 0; n < NR; n++)
#pragma unroll
                            for (int j = 0; j < 2; j++) mx[n][j] = fmaxf(mx[n][j], __ldcg(pp + R * HD + n * 8 + 2 * c + j));
                    }
#pragma unroll
                    for (int gg = 0; gg < NG; gg++)
#pragma unroll
                        for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                            for (int n = 0; n < NR; n++)
#pragma unroll
                                for (int e = 0; e < 4; e++) acc[gg][t4][n][e] = 0.f;
#pragma unroll 1
                    for (int bb = b0; bb <= b1; bb++) {         // 조각 순서 고정 → 어느 블록이 합쳐도 같은 비트
                        const float* pp = part + (long long)(bb * 2 + (bb == b0 ? sl0 : 0)) * PSZ;
                        float w[NR][2];
#pragma unroll
                        for (int n = 0; n < NR; n++)
#pragma unroll
                            for (int j = 0; j < 2; j++) {
                                const float m = __ldcg(pp + R * HD + n * 8 + 2 * c + j);
                                w[n][j] = (m == NEG_INF) ? 0.f : ex2(m - mx[n][j]);
                                ls[n][j] += w[n][j] * __ldcg(pp + R * HD + R + n * 8 + 2 * c + j);
                            }
                        int k = 0;
#pragma unroll
                        for (int gg = 0; gg < NG; gg++)
#pragma unroll
                            for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                                for (int n = 0; n < NR; n++)
#pragma unroll
                                    for (int e = 0; e < 4; e++) {
                                        acc[gg][t4][n][e] = fmaf(w[n][e & 1], __ldcg(pp + k * NT + tid), acc[gg][t4][n][e]);
                                        k++;
                                    }
                    }
                    if (warp == 0 && g == 0) {
#pragma unroll
                        for (int n = 0; n < NR; n++)
#pragma unroll
                            for (int j = 0; j < 2; j++) sL[n * 8 + 2 * c + j] = ls[n][j];
                    }
                    __syncthreads();
                    write_out();
                }
                __syncthreads();
            }
    };
    auto stage = [&](int t) { return smem + ((t - start) % NST) * (TK * RS); };

    // ---- 타일 루프: 동기화 2 번 / 타일. C(t) 와 A(t+1) 을 같은 구간에서 (서로 다른 버퍼) ----
    //   [S1: 타일 t+1 도착] B(t) [S2] C(t) ‖ A(t+1)
    Cur lc = cur_at(start);
    cp_async_wait<NST - 2>();
    __syncthreads();
    use_u(NST - 1);                         // 첫 쌍: 마지막 타일 버퍼는 S1 전까지 비어 있음
    begin_pair(lc);
    phase_a(stage(start), sInfo[lc.s * 8 + 5] + lc.j * TK);
    for (int t = start; t < end; t++) {
        Cur nx = lc;
        if (t + 1 < end) cur_next(nx);
        const bool last = (t == end - 1) || (lc.j == lc.nt - 1);
        cp_async_wait<NST - 3>();
        __syncthreads();
        {
            const bool on = inext < end;
            issue(on, ic, (t - start + NST - 1) % NST, ipb);
            if (on) { inext++; if (inext < end) { cur_next(ic); ipb = prep(ic); } }
        }
        phase_b(stage(t));
        __syncthreads();
#ifndef DEBUG_RACE
        if (!last) {
            // 흔한 경우 (쌍 안쪽): C(t) 와 A(t+1) 을 한 기본 블록에 → 컴파일러가 서로 독립인 두 단계의 명령을 섞어 지연을 숨김
            phase_c(stage(t));
            phase_a(stage(t + 1), sInfo[nx.s * 8 + 5] + nx.j * TK);
            tdone++;
            lc = nx;
            continue;
        }
#endif
        phase_c(stage(t));
#ifdef DEBUG_RACE
        __syncwarp();
        if (lane == 0) atomicAdd(&sFlag[1], 1);
#endif
        tdone++;
        use_u((t - start) % NST);           // 타일 t 의 버퍼: C(t) 뒤 ~ 다음 S1 의 발행 전까지 비어 있음
        if (last) end_pair(lc.nt);
        if (t + 1 < end) {
            if (last) begin_pair(nx);
            phase_a(stage(t + 1), sInfo[nx.s * 8 + 5] + nx.j * TK);
        }
        lc = nx;
    }
    cp_async_wait<0>();
}

// =====================================================================================================================
// 프리필·섞인 단계 커널 (요청당 쿼리 5..512 토큰). 계산량이 커서 (쿼리 행 × 키) 텐서 코어가 병목 → FA2 식 배치:
//   블록 = 워프 8 개 = (행 묶음 16 행) × (차원 조각 128). 행 묶음 하나를 DS = HD/128 워프가 차원으로 나눠 맡음.
//   - S = Q · K^T: 워프마다 자기 차원 128 개의 부분 정수합 (mma m16n8k32: Q 16 행 × 키 8 열, Q 는 레지스터)
//     → 같은 행 묶음 워프끼리 공유 메모리로 정수 부분합 교환 (정확한 정수라 순서 무관) → 각 워프가 같은 softmax 를 레지스터에서.
//   - P (16비트 Pq, 두 바이트) 는 S 조각에서 바로 mma A 조각으로 (논리 키 4c+j ↔ 실제 키 2c+{0,1}, 8+2c+{0,1}).
//   - out += P · V: V (B 조각) 는 키 4 개 × 단어 하나를 바이트 전치. 워프는 자기 차원 128 개의 acc (16 × 128 fp32) 만 가짐.
// 행 = 토큰 × QPKV + 헤드 (디코드 커널과 같음). 블록 행 수 R = 16 × (8 / DS): sliding 64 행 (32 토큰), global 32 행 (4 토큰).
// 요청을 R/QPKV 토큰짜리 '가상 요청' (쿼리 묶음) 으로 쪼개고, 그 위에서는 디코드 커널과 같은 stream-K (쌍 = (가상 요청, KV 헤드)).
// qmin: 쿼리 길이 <= qmin 인 요청은 건너뜀 (섞인 단계에서는 디코드 커널이 맡음).
//
// 어디에 시간이 가는가 (ncu 명령별 표본, 엔진 모양 = 문맥 192 + 쿼리 452, sliding): 텐서 코어 (mma) 는 워프 시간의 약 20% 뿐.
//   나머지는 (행, 키) 마다의 softmax, (행, 차원) 마다의 정수 → fp32 누적, 워프 사이 교환, 그리고 쌍 경계 일
//   (Q 의 RHT·양자화, 출력의 역 RHT·bf16: 쌍 하나에 타일 5~6 개 값) 이었음. 그래서 아래 선택지를 둠 (모두 결과 식은 같음):
//   PF_PAIR 1  블록 = 쌍 하나 (stream-K·조각 버퍼 없음)        PF_EDGE 1  쌍 경계 일을 조각 배치 그대로 (워프 8 개가 같이)
//   PF_TILE 1  타일 안 명령 순서·블록표 미리 읽기               PF_TILE 2/3  softmax 를 행마다 한 워프만
//   기본 빌드 (build/attn_int4.cubin) 는 전부 0 = 이전 그대로. 켠 빌드는 build/attn_pfpair.cu (SOLO_ATTN_CUBIN 으로 고름).
#define MAXV 160                        // 가상 요청 최대 수 (512 토큰 / 4 + 요청 32)
// 시간 측정 전용 변형 (결과가 틀림 — 비용을 나눠 보려는 실험용. 기본 0, 실제 빌드에 켜지 말 것). 비트:
//   1 = S mma 생략, 2 = 부분합 교환 생략, 4 = softmax 생략, 8 = P·V 생략, 16 = 쌍 경계 일 (Q 준비·출력) 생략, 32 = KV 읽기 생략
//   64 = Q 를 전역 메모리에서 안 읽음 (0), 128 = 나뉜 쌍도 조각 버퍼 없이 바로 출력, 256 = 출력 (end_pair) 생략
#ifndef PF_T
#define PF_T 0
#endif
// 작업 분배: 0 = stream-K (타일 열을 블록 G 개에 똑같이, 나뉜 쌍은 조각 버퍼로 합침 — 지금 기본 cubin),
//           1 = 블록 하나가 쌍 하나 (grid = 쌍 수의 상한, 호스트가 (토큰/BQ + 요청 수) × KV 헤드로 올림. 조각 버퍼·원자 카운터 없음).
//   stream-K 는 타일 수만 맞추므로 쌍 경계 일 (Q 준비·출력, 타일 여러 개 값) 이 많은 블록이 늦게 끝남 (문맥 0 에서 SM 평균 38% 만 일함).
//   쌍 단위는 결과가 grid 와 무관 (쌍마다 같은 순서로 누적) 하고, 하드웨어가 끝난 SM 에 다음 쌍을 줌.
#ifndef PF_PAIR
#define PF_PAIR 1
#endif

template <int HD, int QPKV, int NST>
struct PfLay {
    static constexpr int DS = HD / 128, RG = 8 / DS, R = 16 * RG, TK = 32, NW = 8;
    static constexpr int REC = HD + 8;
    static constexpr int RS = ((REC - 16 + 127) / 128) * 128 + 16;
    static constexpr int QST = HD + 8;                       // Q int16 행 간격
    static constexpr int OST = HD + 4;                       // 출력 정리 fp32 행 간격 (16 행씩)
    static constexpr int XB = NW * 16 * TK;                  // 정수 부분합 교환 한 벌 (int)
    static constexpr int U0a = R * QST * 2, U0b = 16 * OST * 4, U0c = 2 * XB * 4;
    static constexpr int UB = ((U0a > U0b ? (U0a > U0c ? U0a : U0c) : (U0b > U0c ? U0b : U0c)) + 15) / 16 * 16;
    static constexpr int O_U = NST * TK * RS;
    static constexpr int O_ROW = O_U + UB;
    static constexpr int O_INFO = O_ROW + 4 * R * 4;
    static constexpr int BYTES = O_INFO + (MAXV * 8 + MAXV + 2 + 2 * MAXSEQ) * 4;
};

__device__ __forceinline__ void mma_su(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {      // A s8 × B u8
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
// 키 4 개의 같은 단어 (차원 8 개) → 바이트 b 마다 [키0, 키1, 키2, 키3] 의 바이트
__device__ __forceinline__ void transpose4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t (&tt)[4]) {
    const uint32_t x01l = __byte_perm(w0, w1, 0x5140), x01h = __byte_perm(w0, w1, 0x7362);
    const uint32_t x23l = __byte_perm(w2, w3, 0x5140), x23h = __byte_perm(w2, w3, 0x7362);
    tt[0] = __byte_perm(x01l, x23l, 0x5410); tt[1] = __byte_perm(x01l, x23l, 0x7632);
    tt[2] = __byte_perm(x01h, x23h, 0x5410); tt[3] = __byte_perm(x01h, x23h, 0x7632);
}

// 쌍 경계 일 (Q 준비·출력): 0 = 행 우선 (행 루프, 16 행씩 공유 메모리로 돌려 씀), 1 = 조각 배치 그대로 (아래 begin_pair2 / end_pair2).
// 결과는 비트까지 같음. 1 은 블록 = 쌍 하나 (PF_PAIR) 일 때만.
#ifndef PF_EDGE
#define PF_EDGE PF_PAIR
#endif
// 타일 안 (결과는 비트까지 같음. 블록 = 쌍 하나일 때만: 다음 타일이 같은 쌍이라는 것을 씀):
//   1 = scale 읽기를 S 의 mma 구간으로, P·V 의 acc 갱신을 n-타일 mma 사이로, 블록표는 한 타일 앞서 읽음, 발행 상수 미리 계산
//   2 = 1 + softmax 를 행 묶음의 첫 워프만 (나머지는 P 조각을 받음)
//   3 = 1 + softmax 를 행마다 한 워프만: 행 r0 은 ds 0, 행 r1 은 ds 1 워프 (PF_PAIR 의 기본)
//   지속 부하 (문맥 192 + 쿼리 452): sliding 169 (1) / 174 (2) / 155 (3) µs, global 361 / 355 / 334 µs
#ifndef PF_TILE
#define PF_TILE (PF_PAIR ? 3 : 0)
#endif
#if PF_TILE && !PF_PAIR
#error "PF_TILE 은 PF_PAIR 와 함께"
#endif
#if PF_EDGE && !PF_PAIR
#error "PF_EDGE 는 PF_PAIR 와 함께"
#endif
__device__ __forceinline__ uint32_t bf2_bits(float a, float b) {      // bf16 두 개 (a 가 낮은 주소)
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void st_global_v4(uint4* p, const uint4 v) {      // 16 바이트를 한 명령으로 (정렬된 주소)
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <int HD, int QPKV, int NST>
__device__ __forceinline__ void pf_body(
    const __nv_bfloat16* __restrict__ q, long long q_s0, long long q_s1,
    __nv_bfloat16* __restrict__ out, long long o_s0, long long o_s1,
    const uint8_t* __restrict__ kv, long long s_blk, long long s_tok, long long s_head,
    const int* __restrict__ bt, long long bt_s, const int* __restrict__ seq_lens, const int* __restrict__ cu_q,
    int nseq, int nkv, int window, float scale, const float* __restrict__ signs, int fused,
    float* __restrict__ part, int* __restrict__ cnt, int minp, int qmin) {
    using L_ = PfLay<HD, QPKV, NST>;
    constexpr int NW = 8, NT = 256, TK = 32, DS = L_::DS, R = L_::R;
    constexpr int BQ = R / QPKV;                    // 가상 요청당 쿼리 토큰
    constexpr int HB = HD / 2, RS = L_::RS, QST = L_::QST, OST = L_::OST, XB = L_::XB;
    constexpr int CH = L_::REC / 8;
    constexpr int EPL = HD / 32;
    constexpr int PSZ = R * HD + 2 * R;
    constexpr int TPK = NT / TK;
    constexpr uint32_t M4 = 0x0F0F0F0Fu;
    static_assert(R % QPKV == 0, "rows");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* sU = smem + L_::O_U;
    int16_t* sQ16 = reinterpret_cast<int16_t*>(sU);
    float* sO = reinterpret_cast<float*>(sU);
    int* sX = reinterpret_cast<int*>(sU);
    float* sQsc = reinterpret_cast<float*>(smem + L_::O_ROW);
    int* sQsum = reinterpret_cast<int*>(sQsc + R);
    float* sM = reinterpret_cast<float*>(sQsum + R);
    float* sL = sM + R;
    int* sInfo = reinterpret_cast<int*>(smem + L_::O_INFO);    // 가상 요청마다 8 칸: q0 qlen ctx klo khi kfirst ntile 요청
    int* sPref = sInfo + MAXV * 8;
    int* sFlag = sPref + MAXV + 1;
    int* sNb = sFlag + 1;                                      // 요청별 가상 요청 수 / 시작 번호
    int* sVb0 = sNb + MAXSEQ;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
    const int rg = warp / DS, ds = warp % DS;       // 행 묶음, 차원 조각
    const int blk = blockIdx.x;

    int nv, T, G, start, end;
    if (PF_PAIR) {
        // ---- 블록 = 쌍 하나: 블록 번호 → (가상 요청, KV 헤드). 타일이 많은 쌍부터 차례로 (아래 요청 순서) →
        //      하드웨어의 블록 배정 (번호 순, 끝난 SM 에 다음 블록) 이 '긴 일 먼저' 가 되어 SM 들이 고르게 끝남.
        //      워프 0 의 레인 = 요청 (MAXSEQ 32). 메타데이터는 블록마다 GPU 에서 읽음 (호스트 동기화 없음).
        const int pv = blk / nkv, phd = blk - pv * nkv;
        if (warp == 0) {
            int q0s = 0, qlen = 0, nb = 0, sl = 0;
            if (lane < nseq) {
                q0s = cu_q[lane];
                qlen = cu_q[lane + 1] - q0s;
                nb = (qlen > qmin) ? (qlen + BQ - 1) / BQ : 0;
                sl = seq_lens[lane];
            }
            // 요청 순서: 길이 (문맥 + 쿼리) 가 긴 요청 먼저, 같으면 번호 순. 요청 안에서는 뒤 묶음 (문맥이 긴 쪽) 먼저.
            //   before = 순서가 앞인 요청들의 가상 요청 수 합 (레인끼리 31 번 돌려 봄. 길이 < 2^18, nb < 256)
            const int key = nb ? ((sl << 13) | ((31 - lane) << 8) | nb) : 0;
            int before = 0, tot = nb;
#pragma unroll
            for (int k = 1; k < 32; k++) {
                const int ok = __shfl_sync(0xffffffffu, key, (lane + k) & 31);
                if (ok > key) before += ok & 255;
                tot += ok & 255;
            }
            if (lane == 0) sFlag[0] = pv < tot;
            if (pv >= before && pv < before + nb) {             // 이 가상 요청이 속한 요청 (레인 하나만)
                const int b = nb - 1 - (pv - before), ctxs = sl - qlen;
                const int q0 = q0s + b * BQ, ql = min(BQ, qlen - b * BQ), ctx = ctxs + b * BQ, khi = ctx + ql;
                const int klo = window > 0 ? max(0, ctx - window + 1) : 0;
                const int nt = (khi + TK - 1) / TK - klo / TK;
                sInfo[0] = q0; sInfo[1] = ql; sInfo[2] = ctx; sInfo[3] = klo; sInfo[4] = khi; sInfo[5] = klo / TK * TK;
                sInfo[6] = nt; sInfo[7] = lane;
                sPref[0] = -phd * nt;               // 아래 stream-K 식 커서가 (헤드 phd, 타일 0..nt) 를 가리키게
                sPref[1] = 0x7fffffff;
            }
        }
        __syncthreads();
        if (!sFlag[0]) return;
        nv = 1; T = sInfo[6]; G = 1; start = 0; end = T;
        if (T <= 0) return;
    } else {
    // ---- 가상 요청 (쿼리 BQ 토큰 묶음) 만들기 ----
    if (tid < nseq) {
        const int qlen = cu_q[tid + 1] - cu_q[tid];
        sNb[tid] = (qlen > qmin) ? (qlen + BQ - 1) / BQ : 0;
    }
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int s = 0; s < nseq; s++) { sVb0[s] = a; a += sNb[s]; }
        sFlag[0] = min(a, MAXV);
    }
    __syncthreads();
    nv = sFlag[0];
    if (tid < nseq) {
        const int q0s = cu_q[tid], qlen = cu_q[tid + 1] - q0s, sl = seq_lens[tid], ctxs = sl - qlen;
        for (int b = 0; b < sNb[tid] && sVb0[tid] + b < MAXV; b++) {
            const int q0 = q0s + b * BQ, ql = min(BQ, qlen - b * BQ), ctx = ctxs + b * BQ, khi = ctx + ql;
            const int klo = window > 0 ? max(0, ctx - window + 1) : 0;
            int* f = sInfo + (sVb0[tid] + b) * 8;
            f[0] = q0; f[1] = ql; f[2] = ctx; f[3] = klo; f[4] = khi; f[5] = klo / TK * TK;
            f[6] = (khi + TK - 1) / TK - klo / TK; f[7] = tid;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int a = 0, np = 0;
        for (int v = 0; v < nv; v++) { sPref[v] = a; a += sInfo[v * 8 + 6] * nkv; np += nkv; }
        sPref[nv] = a;
        sFlag[0] = np;
    }
    __syncthreads();
    T = sPref[nv];
    if (T == 0) return;
    G = max(1, min((int)gridDim.x, max(sFlag[0], T / max(1, minp))));
    if (blk >= G) return;
    start = (int)((unsigned)(blk * T) / (unsigned)G), end = (int)((unsigned)((blk + 1) * T) / (unsigned)G);
    if (start >= end) return;
    }

    auto seq_of = [&](int t) { int s = 0; while (sPref[s + 1] <= t) s++; return s; };
    auto owner = [&](int t) { return (int)((unsigned)((t + 1) * G - 1) / (unsigned)T); };
    auto bstart = [&](int bb) { return (int)((unsigned)(bb * T) / (unsigned)G); };
    struct Cur { int s, h, j, nt; };
    auto cur_at = [&](int t) {
        Cur u; u.s = seq_of(t); u.nt = sInfo[u.s * 8 + 6];
        const int rem = t - sPref[u.s]; u.h = rem / u.nt; u.j = rem - u.h * u.nt; return u;
    };
    auto cur_next = [&](Cur& u) {
        if (++u.j == u.nt) {
            u.j = 0;
            if (++u.h == nkv) { u.h = 0; u.s++; if (u.s < nv) u.nt = sInfo[u.s * 8 + 6]; }
        }
    };
    int pbn = 0;                                    // (PF_TILE) 다음에 올릴 타일의 블록 번호: 한 타일 앞서 읽어 둠 (읽기 지연이 발행을 안 막음)
    // (PF_TILE) 쌍 하나 동안 안 바뀌는 발행 상수 (스레드 = 키 하나의 조각 몇 개): 타일마다 다시 계산하지 않음
    const int i_key = tid / TPK, i_tq = tid - i_key * TPK;
    int i_ka0 = 0, i_klo = 0, i_khi = 0;
    long long i_off = 0;
    const int* i_bt = bt;
    auto issue = [&](bool on, const Cur& u, int buf) {
        if (PF_TILE) {
            if (on) {
                const int ka = i_ka0 + u.j * TK;
                if (ka >= i_klo && ka < i_khi) {
                    const uint8_t* src = kv + (long long)pbn * s_blk + i_off;
                    uint8_t* dst = smem + buf * (TK * RS) + i_key * RS;
#pragma unroll
                    for (int ch = i_tq; ch < CH; ch += TPK) cp_async8(dst + ch * 8, src + ch * 8);
                }
                const int kn = ka + TK;             // (블록 = 쌍 하나: 다음 타일은 같은 쌍의 다음 32 키)
                if (kn >= i_klo && kn < i_khi) pbn = i_bt[kn / BS];
            }
            cp_async_commit();
            return;
        }
        if (on && !(PF_T & 32)) {
            const int* f = sInfo + u.s * 8;
            const int key = tid / TPK, tq = tid - key * TPK;
            const int ka = f[5] + u.j * TK + key;
            if (ka >= f[3] && ka < f[4]) {
                const long long pb = PF_TILE ? pbn : bt[f[7] * bt_s + ka / BS];
                const uint8_t* src = kv + pb * s_blk + (ka % BS) * s_tok + u.h * s_head;
                uint8_t* dst = smem + buf * (TK * RS) + key * RS;
#pragma unroll
                for (int ch = tq; ch < CH; ch += TPK) cp_async8(dst + ch * 8, src + ch * 8);
            }
        }
        cp_async_commit();
    };
    auto stage = [&](int t) { return smem + ((t - start) % NST) * (TK * RS); };

    Cur ic = cur_at(start);
    int inext = start;
    // (PF_EDGE) 이 쌍의 Q 행 (bf16, 스레드 = 두 행 × 16 바이트 4 조각) 을 가장 먼저 읽기 시작 → 전역 메모리 지연이
    //   아래 KV 발행과 겹침. 값은 begin_pair2 가 씀 (조각 s: 차원 128 ds + 32 s + 8 c 부터 8 개)
    uint4 qraw[2][4];
    if (PF_EDGE) {
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            const int r = rg * 16 + g + 8 * hr, qi = r / QPKV, hq = ic.h * QPKV + r % QPKV;
            if (qi < sInfo[1]) {
                const uint4* p = reinterpret_cast<const uint4*>(q + (sInfo[0] + qi) * q_s0 + hq * q_s1 + 128 * ds + 8 * c);
#pragma unroll
                for (int s = 0; s < 4; s++) qraw[hr][s] = p[4 * s];      // (원소 32 s 개 뒤 = uint4 네 칸)
            } else {
#pragma unroll
                for (int s = 0; s < 4; s++) qraw[hr][s] = make_uint4(0, 0, 0, 0);
            }
        }
    }
    if (PF_TILE) {
        i_ka0 = sInfo[5] + i_key; i_klo = sInfo[3]; i_khi = sInfo[4];
        i_bt = bt + sInfo[7] * bt_s;
        i_off = (i_ka0 % BS) * s_tok + ic.h * s_head;          // (TK 가 BS 의 배수 → 블록 안 자리는 타일마다 같음)
        if (i_ka0 >= i_klo && i_ka0 < i_khi) pbn = i_bt[i_ka0 / BS];
    }
#pragma unroll
    for (int i = 0; i < NST - 1; i++) {
        const bool on = inext < end;
        issue(on, ic, i);
        if (on) { inext++; if (inext < end) cur_next(ic); }
    }

    // RHT 부호 (레인 원소 lane × EPL + i)
    auto sg = [&](int i) { return __ldg(signs + lane * EPL + i); };

    // ---- 스레드 상태 ----
    const int r0 = rg * 16 + g, r1 = r0 + 8;        // 이 스레드의 두 행
    uint32_t qh[4][4], ql[4][4];                     // Q A 조각 (자기 차원 조각의 k-스텝 4 개)
    float qf[2];
    int qsm[2];
    float acc[2][8][4];                              // [단어 묶음][n-타일 (바이트 b, 니블 h)][원소]
    float Mr[2], Lt[2];                              // 행 최대 (밑 2), 스레드 부분 합
    int cs = 0, cq0 = 0, cqlen = 0, cctx = 0, ch_ = 0;

    auto finish_row = [&](int r, float (&x)[EPL]) {
        const int qi = r / QPKV;
        if (qi >= cqlen) return;
        if (fused) {
            fwht<EPL>(x, lane);
#pragma unroll
            for (int i = 0; i < EPL; i++) x[i] *= sg(i) * (1.f / HD);
        }
        uint4* d = reinterpret_cast<uint4*>(out + (cq0 + qi) * o_s0 + (ch_ * QPKV + r % QPKV) * o_s1 + lane * EPL);
#pragma unroll
        for (int v = 0; v < EPL / 8; v++) {
            uint4 u;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
            for (int e = 0; e < 4; e++) b2[e] = __floats2bfloat162_rn(x[v * 8 + 2 * e], x[v * 8 + 2 * e + 1]);
            d[v] = u;
        }
    };

    auto begin_pair = [&](const Cur& u) {
        const int* f = sInfo + u.s * 8;
        cs = u.s; cq0 = f[0]; cqlen = f[1]; cctx = f[2]; ch_ = u.h;
        for (int r = warp; r < R; r += NW) {
            const int qi = r / QPKV, hq = ch_ * QPKV + r % QPKV;
            float x[EPL];
            if (qi < cqlen && !(PF_T & 64)) {
                const uint4* p = reinterpret_cast<const uint4*>(q + (cq0 + qi) * q_s0 + hq * q_s1 + lane * EPL);
#pragma unroll
                for (int v = 0; v < EPL / 8; v++) {
                    uint4 uu = p[v];
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        float2 ff = __bfloat1622float2(b2[e]);
                        x[v * 8 + 2 * e] = ff.x;
                        x[v * 8 + 2 * e + 1] = ff.y;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < EPL; i++) x[i] = 0.f;
            }
            if (fused & 1) {
#pragma unroll
                for (int i = 0; i < EPL; i++) x[i] *= sg(i);
                fwht<EPL>(x, lane);
            }
            float amax = 0.f;
#pragma unroll
            for (int i = 0; i < EPL; i++) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
            for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
            const float inv = amax > 0.f ? 32767.f / amax : 0.f;
            int sum = 0;
            int16_t v16[EPL];
#pragma unroll
            for (int i = 0; i < EPL; i++) {
                int v = __float2int_rn(x[i] * inv);
                v = max(-32767, min(32767, v));
                v16[i] = (int16_t)v;
                sum += v;
            }
#pragma unroll
            for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
            uint4* d = reinterpret_cast<uint4*>(sQ16 + r * QST + lane * EPL);
#pragma unroll
            for (int v = 0; v < EPL / 8; v++) d[v] = reinterpret_cast<const uint4*>(v16)[v];
            if (lane == 0) {
                sQsc[r] = amax * (1.f / 32767.f) * scale * 1.4426950408889634f;
                sQsum[r] = sum;
            }
        }
        __syncthreads();
        // A 조각: 행 g (a0 짝수 차원, a2 홀수), 행 g+8 (a1, a3). k-스텝 s (전체 4ds+s) 의 차원 2(16(4ds+s)+4c)+0..7
#pragma unroll
        for (int s = 0; s < 4; s++) {
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
                const uint4 uu = *reinterpret_cast<const uint4*>(sQ16 + (hr ? r1 : r0) * QST + 32 * (4 * ds + s) + 8 * c);
                const uint32_t w[4] = {uu.x, uu.y, uu.z, uu.w};
                uint32_t eh = 0, el = 0, oh = 0, ol = 0;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    el |= (w[i] & 0xFFu) << (8 * i);
                    eh |= ((w[i] >> 8) & 0xFFu) << (8 * i);
                    ol |= ((w[i] >> 16) & 0xFFu) << (8 * i);
                    oh |= ((w[i] >> 24) & 0xFFu) << (8 * i);
                }
                qh[s][hr] = eh; qh[s][2 + hr] = oh;
                ql[s][hr] = el; ql[s][2 + hr] = ol;
            }
        }
        qf[0] = sQsc[r0]; qf[1] = sQsc[r1];
        qsm[0] = sQsum[r0]; qsm[1] = sQsum[r1];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[a][n][e] = 0.f;
        Mr[0] = Mr[1] = NEG_INF;
        Lt[0] = Lt[1] = 0.f;
        // (sQ16 는 다음 타일 꼭대기 __syncthreads 뒤에야 교환 버퍼로 덮임)
    };

    auto tile = [&](const uint8_t* st, int k0, int par) {
        // scale·영점 (키 8u + 2c + e1). PF_TILE: S 의 mma 32 개와 같은 구간에 둠 (텐서 코어가 밀려 있는 동안 스칼라 일을 채움)
        int zpv[4][2], zpk[4][2];
        float vsc[4][2], ksc[4][2];
        auto ldscale = [&]() {
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++) {
                    const int kk = 8 * u + 2 * c + e1;
                    const int kbits = __float_as_int(*reinterpret_cast<const float*>(st + kk * RS + HB));
                    const int vbits = __float_as_int(*reinterpret_cast<const float*>(st + kk * RS + HD + 4));
                    ksc[u][e1] = __int_as_float(kbits & ~15);
                    zpk[u][e1] = kbits & 15;
                    zpv[u][e1] = vbits & 15;
                    vsc[u][e1] = __int_as_float(vbits & ~15);
                }
        };
        // softmax 중복 없애기 (같은 행 묶음의 워프 DS 개가 같은 행들의 softmax 를 저마다 계산하던 것. 결과는 비트까지 같음):
        //   SM1 (PF_TILE 2): ds 0 워프만 계산하고 나머지는 P 조각을 받음
        //   SM2 (PF_TILE 3): 행 r0 은 ds 0, 행 r1 은 ds 1 워프가 계산 (워프당 softmax 일이 절반), 서로·나머지에 P 조각을 넘김
        constexpr bool SM1 = PF_TILE == 2 && DS > 1, SM2 = PF_TILE >= 3 && DS > 1;
        const bool smx = SM2 ? ds < 2 : (!SM1 || ds == 0);  // 이 워프가 softmax 를 계산하는지 (scale 이 필요한지)
        if (PF_TILE && smx) ldscale();
        // ---- S 부분합 (자기 차원 128) ----
        int C[4][4];
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int e = 0; e < 4; e++) C[u][e] = 0;
        uint32_t kb[4][4][2];                        // [키 n-타일][k-스텝][b0,b1]
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const uint32_t w = ld_s32(st + (8 * u + g) * RS + 16 * (4 * ds + s) + 4 * c);
                kb[u][s][0] = w & M4;
                kb[u][s][1] = (w >> 4) & M4;
            }
        if (!(PF_T & 1)) {
#pragma unroll
        for (int s = 0; s < 4; s++)
#pragma unroll
            for (int u = 0; u < 4; u++) mma_su(C[u], qh[s], kb[u][s][0], kb[u][s][1]);
        }
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int e = 0; e < 4; e++) C[u][e] <<= 8;
        if (!(PF_T & 1)) {
#pragma unroll
        for (int s = 0; s < 4; s++)
#pragma unroll
            for (int u = 0; u < 4; u++) mma_uu(C[u], ql[s], kb[u][s][0], kb[u][s][1]);
        }
        // ---- 같은 행 묶음 워프끼리 정수 부분합 교환 ----
        int* xb = sX + par * XB;
        if (SM2) {
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int e = 0; e < 4; e++) xb[warp * 512 + (u * 4 + e) * 32 + lane] = C[u][e];
            bar_named(1 + rg, DS * 32);             // (읽기는 아래 행 주인이)
        } else if (SM1) {
            // softmax 는 행 묶음의 첫 워프 (ds 0) 만 계산: 나머지 워프는 부분합을 보내기만 하고, 아래에서 P 조각을 받음.
            //   (전에는 같은 행 묶음의 워프 DS 개가 똑같은 softmax 를 저마다 계산. 값이 같으므로 결과는 비트까지 같음)
            if (ds != 0) {
#pragma unroll
                for (int u = 0; u < 4; u++)
#pragma unroll
                    for (int e = 0; e < 4; e++) xb[warp * 512 + (u * 4 + e) * 32 + lane] = C[u][e];
            }
            bar_named(1 + rg, DS * 32);
            if (ds == 0) {
#pragma unroll
                for (int d = 1; d < DS; d++) {
                    const int* ob = xb + (rg * DS + d) * 512;
#pragma unroll
                    for (int u = 0; u < 4; u++)
#pragma unroll
                        for (int e = 0; e < 4; e++) C[u][e] += ob[(u * 4 + e) * 32 + lane];
                }
            }
        } else if (DS > 1 && !(PF_T & 2)) {
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int e = 0; e < 4; e++) xb[warp * 512 + (u * 4 + e) * 32 + lane] = C[u][e];
            bar_named(1 + rg, DS * 32);
#pragma unroll
            for (int d = 0; d < DS; d++) {
                if (d == ds) continue;
                const int* ob = xb + (rg * DS + d) * 512;
#pragma unroll
                for (int u = 0; u < 4; u++)
#pragma unroll
                    for (int e = 0; e < 4; e++) C[u][e] += ob[(u * 4 + e) * 32 + lane];
            }
        }
        // ---- 점수 → 온라인 softmax (행 r0: e 0,1 / r1: e 2,3, 키 8u + 2c + (e&1)) ----
        float alpha[2], qs[2];
        int corr[2];
        uint32_t ph[4] = {0, 0, 0, 0}, pl[4] = {0, 0, 0, 0};
        bool rescale = false;
        if (SM2) {
            // P 를 넘기는 자리 = 교환 버퍼의 반대쪽 벌 (앞 타일 것: 타일 꼭대기 장벽 뒤라 모두 다 읽음), 행 묶음의 첫 두 워프 자리
            int* pb = sX + (par ^ 1) * XB + (rg * DS) * 512;
            const bool full = cqlen == BQ && k0 + TK - 1 <= cctx && (window <= 0 || cctx + BQ - 1 - k0 < window);
            int fl[2] = {0, 0};
            auto own = [&](const int hr) {          // 행 hr 의 주인 (ds == hr) 이 부름. 식·순서는 아래 (!SM2) 와 같음
#pragma unroll
                for (int d = 0; d < DS; d++) {
                    if (d == hr) continue;
                    const int* ob = xb + (rg * DS + d) * 512;
#pragma unroll
                    for (int u = 0; u < 4; u++)
#pragma unroll
                        for (int e1 = 0; e1 < 2; e1++) C[u][2 * hr + e1] += ob[(u * 4 + 2 * hr + e1) * 32 + lane];
                }
                float Sr[4][2];
                if (full) {
#pragma unroll
                    for (int u = 0; u < 4; u++)
#pragma unroll
                        for (int e1 = 0; e1 < 2; e1++)
                            Sr[u][e1] = (float)(C[u][2 * hr + e1] - zpk[u][e1] * qsm[hr]) * qf[hr] * ksc[u][e1];
                } else {
#pragma unroll
                    for (int u = 0; u < 4; u++)
#pragma unroll
                        for (int e1 = 0; e1 < 2; e1++) {
                            const int ka = k0 + 8 * u + 2 * c + e1;
                            const int rr = hr ? r1 : r0, qi = rr / QPKV, qa = cctx + qi;
                            const bool ok = qi < cqlen && ka <= qa && (window <= 0 || qa - ka < window);
                            const int si = C[u][2 * hr + e1] - zpk[u][e1] * qsm[hr];
                            Sr[u][e1] = ok ? (float)si * qf[hr] * ksc[u][e1] : NEG_INF;
                        }
                }
                float tm = NEG_INF;
#pragma unroll
                for (int u = 0; u < 4; u++) tm = fmaxf(tm, fmaxf(Sr[u][0], Sr[u][1]));
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
                const float mn = fmaxf(Mr[hr], tm);
                const float mu = mn == NEG_INF ? 0.f : mn;
                alpha[hr] = ex2(Mr[hr] - mu);
                Mr[hr] = mn;
                float p[4][2], ls = 0.f, pm = 0.f;
#pragma unroll
                for (int u = 0; u < 4; u++)
#pragma unroll
                    for (int e1 = 0; e1 < 2; e1++) {
                        const float pp = ex2(Sr[u][e1] - mu);
                        ls += pp;
                        p[u][e1] = (full || pp > 0.f) ? pp * vsc[u][e1] : 0.f;
                        pm = fmaxf(pm, p[u][e1]);
                    }
                Lt[hr] = Lt[hr] * alpha[hr] + ls;
                pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
                pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
                const float inv = pm > 0.f ? 65535.f / pm : 0.f;
                qs[hr] = pm * (1.f / 65535.f);
                int co = 0;
#pragma unroll
                for (int u = 0; u < 4; u++)
#pragma unroll
                    for (int e1 = 0; e1 < 2; e1++) {
                        const uint32_t pq = min(__float2uint_rn(p[u][e1] * inv), 65535u);
                        co += (int)pq * zpv[u][e1];
                        const int ri = (u >> 1) * 2 + hr, sh = 8 * ((u & 1) * 2 + e1);
                        ph[ri] |= (pq >> 8) << sh;
                        pl[ri] |= (pq & 0xFFu) << sh;
                    }
                co += __shfl_xor_sync(0xffffffffu, co, 1);
                co += __shfl_xor_sync(0xffffffffu, co, 2);
                corr[hr] = co;
                fl[hr] = __any_sync(0xffffffffu, alpha[hr] != 1.f);
                int* o = pb + hr * 512;
                o[0 * 32 + lane] = (int)ph[hr]; o[1 * 32 + lane] = (int)ph[2 + hr];
                o[2 * 32 + lane] = (int)pl[hr]; o[3 * 32 + lane] = (int)pl[2 + hr];
                o[4 * 32 + lane] = __float_as_int(alpha[hr]); o[5 * 32 + lane] = __float_as_int(qs[hr]);
                o[6 * 32 + lane] = corr[hr]; o[7 * 32 + lane] = fl[hr];
            };
            if (ds == 0) own(0);
            else if (ds == 1) own(1);
            bar_named(1 + rg, DS * 32);
#pragma unroll
            for (int hr = 0; hr < 2; hr++)
                if (ds != hr) {                      // 자기 행이 아닌 쪽을 받음 (주인이 아닌 워프는 둘 다)
                    const int* o = pb + hr * 512;
                    ph[hr] = (uint32_t)o[0 * 32 + lane]; ph[2 + hr] = (uint32_t)o[1 * 32 + lane];
                    pl[hr] = (uint32_t)o[2 * 32 + lane]; pl[2 + hr] = (uint32_t)o[3 * 32 + lane];
                    alpha[hr] = __int_as_float(o[4 * 32 + lane]); qs[hr] = __int_as_float(o[5 * 32 + lane]);
                    corr[hr] = o[6 * 32 + lane]; fl[hr] = o[7 * 32 + lane];
                }
            rescale = (fl[0] | fl[1]) != 0;
        }
        if (smx && !SM2) {
        float S[4][4];
        // 타일 전체가 모든 행에 대해 인과·window 안이면 (요청 안쪽 타일 대부분) 원소별 마스크를 건너뜀 (블록 단위로 같은 분기)
        const bool full = cqlen == BQ && k0 + TK - 1 <= cctx && (window <= 0 || cctx + BQ - 1 - k0 < window);
        if (!PF_TILE) ldscale();
        if (full) {
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++)
#pragma unroll
                    for (int hr = 0; hr < 2; hr++)
                        S[u][2 * hr + e1] = (float)(C[u][2 * hr + e1] - zpk[u][e1] * qsm[hr]) * qf[hr] * ksc[u][e1];
        } else {
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++) {
                    const int ka = k0 + 8 * u + 2 * c + e1;
#pragma unroll
                    for (int hr = 0; hr < 2; hr++) {
                        const int rr = hr ? r1 : r0, qi = rr / QPKV, qa = cctx + qi;
                        const bool ok = qi < cqlen && ka <= qa && (window <= 0 || qa - ka < window);
                        const int si = C[u][2 * hr + e1] - zpk[u][e1] * qsm[hr];
                        S[u][2 * hr + e1] = ok ? (float)si * qf[hr] * ksc[u][e1] : NEG_INF;
                    }
                }
        }
        if (PF_T & 4) {                              // (시간 측정 전용) softmax 없이 점수 비트를 그대로 P 로
#pragma unroll
            for (int i = 0; i < 4; i++) { ph[i] = (uint32_t)C[i][0] ^ (uint32_t)C[i][2]; pl[i] = (uint32_t)C[i][1] ^ (uint32_t)C[i][3]; }
            alpha[0] = alpha[1] = 1.f; qs[0] = qs[1] = 1.f; corr[0] = corr[1] = 0;
            Lt[0] += 1.f; Lt[1] += 1.f;
        } else
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            float tm = NEG_INF;
#pragma unroll
            for (int u = 0; u < 4; u++) tm = fmaxf(tm, fmaxf(S[u][2 * hr], S[u][2 * hr + 1]));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
            const float mn = fmaxf(Mr[hr], tm);
            const float mu = mn == NEG_INF ? 0.f : mn;
            alpha[hr] = ex2(Mr[hr] - mu);
            Mr[hr] = mn;
            float p[4][2], ls = 0.f, pm = 0.f;
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++) {
                    const float pp = ex2(S[u][2 * hr + e1] - mu);
                    ls += pp;
                    p[u][e1] = (full || pp > 0.f) ? pp * vsc[u][e1] : 0.f;       // (마스크된 키의 scale 은 쓰레기일 수 있음)
                    pm = fmaxf(pm, p[u][e1]);
                }
            Lt[hr] = Lt[hr] * alpha[hr] + ls;
            pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
            pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
            const float inv = pm > 0.f ? 65535.f / pm : 0.f;
            qs[hr] = pm * (1.f / 65535.f);
            int co = 0;
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++) {
                    const uint32_t pq = min(__float2uint_rn(p[u][e1] * inv), 65535u);
                    co += (int)pq * zpv[u][e1];
                    // A 조각: 레지스터 (u>>1)*2 + hr, 바이트 (u&1)*2 + e1
                    const int ri = (u >> 1) * 2 + hr, sh = 8 * ((u & 1) * 2 + e1);
                    ph[ri] |= (pq >> 8) << sh;
                    pl[ri] |= (pq & 0xFFu) << sh;
                }
            co += __shfl_xor_sync(0xffffffffu, co, 1);
            co += __shfl_xor_sync(0xffffffffu, co, 2);
            corr[hr] = co;
        }
        // 워프 안 어느 행도 최대가 안 바뀌었으면 (alpha == 1) acc 재척도를 건너뜀 (워프 단위 분기)
        rescale = __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f);
        }       // (smx)
        if (SM1) {
            // P 조각 (상위·하위 바이트 4 단어씩) 과 행별 값을 ds 0 워프의 교환 자리 (자기 부분합을 안 보내므로 비어 있음) 로 넘김
            int* pb = xb + (rg * DS) * 512;
            if (ds == 0) {
#pragma unroll
                for (int i = 0; i < 4; i++) { pb[i * 32 + lane] = (int)ph[i]; pb[(4 + i) * 32 + lane] = (int)pl[i]; }
#pragma unroll
                for (int hr = 0; hr < 2; hr++) {
                    pb[(8 + hr) * 32 + lane] = __float_as_int(alpha[hr]);
                    pb[(10 + hr) * 32 + lane] = __float_as_int(qs[hr]);
                    pb[(12 + hr) * 32 + lane] = corr[hr];
                }
                pb[14 * 32 + lane] = rescale;
            }
            bar_named(1 + rg, DS * 32);
            if (ds != 0) {
#pragma unroll
                for (int i = 0; i < 4; i++) { ph[i] = (uint32_t)pb[i * 32 + lane]; pl[i] = (uint32_t)pb[(4 + i) * 32 + lane]; }
#pragma unroll
                for (int hr = 0; hr < 2; hr++) {
                    alpha[hr] = __int_as_float(pb[(8 + hr) * 32 + lane]);
                    qs[hr] = __int_as_float(pb[(10 + hr) * 32 + lane]);
                    corr[hr] = pb[(12 + hr) * 32 + lane];
                }
                rescale = pb[14 * 32 + lane] != 0;
            }
        }
        // ---- out += P · V (자기 차원 128 = 단어 묶음 2 개 × n-타일 8) ----
        if (PF_T & 8) {                              // (시간 측정 전용) P·V 없이 P 만 살려 둠
            acc[0][0][0] += (float)(ph[0] ^ ph[1] ^ ph[2] ^ ph[3] ^ pl[0] ^ pl[1] ^ pl[2] ^ pl[3]) * qs[0] * alpha[1];
        } else
#pragma unroll
        for (int a = 0; a < 2; a++) {
            const int jb = ds * 16 + a * 8;
            const uint8_t* vp = st + HB + 4 + 4 * (jb + g);
            uint32_t tA[4], tB[4];
            transpose4(ld_s32(vp + (2 * c) * RS), ld_s32(vp + (2 * c + 1) * RS), ld_s32(vp + (8 + 2 * c) * RS),
                       ld_s32(vp + (9 + 2 * c) * RS), tA);
            transpose4(ld_s32(vp + (16 + 2 * c) * RS), ld_s32(vp + (17 + 2 * c) * RS), ld_s32(vp + (24 + 2 * c) * RS),
                       ld_s32(vp + (25 + 2 * c) * RS), tB);
            int Cv[8][4];
            if (PF_TILE) {
                // 같은 계산, 순서만: n-타일 n 의 mma 두 개 뒤에 n-1 의 acc 갱신 (fp32) 을 둠 → mma 가 밀릴 때 채울 일이 있음
                auto pv_n = [&](int n) {
                    const int b = n >> 1, hh = n & 1;
                    const uint32_t b0 = hh ? (tA[b] >> 4) & M4 : tA[b] & M4;
                    const uint32_t b1 = hh ? (tB[b] >> 4) & M4 : tB[b] & M4;
#pragma unroll
                    for (int e = 0; e < 4; e++) Cv[n][e] = 0;
                    mma_uu(Cv[n], ph, b0, b1);
#pragma unroll
                    for (int e = 0; e < 4; e++) Cv[n][e] = Cv[n][e] * 256 - corr[e >> 1];
                    mma_uu(Cv[n], pl, b0, b1);
                };
                if (rescale) {
#pragma unroll
                    for (int n = 0; n <= 8; n++) {
                        if (n < 8) pv_n(n);
                        if (n > 0) {
#pragma unroll
                            for (int e = 0; e < 4; e++)
                                acc[a][n - 1][e] = fmaf(acc[a][n - 1][e], alpha[e >> 1], (float)Cv[n - 1][e] * qs[e >> 1]);
                        }
                    }
                } else {
#pragma unroll
                    for (int n = 0; n <= 8; n++) {
                        if (n < 8) pv_n(n);
                        if (n > 0) {
#pragma unroll
                            for (int e = 0; e < 4; e++) acc[a][n - 1][e] = fmaf((float)Cv[n - 1][e], qs[e >> 1], acc[a][n - 1][e]);
                        }
                    }
                }
                continue;
            }
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const int b = n >> 1, hh = n & 1;
                const uint32_t b0 = hh ? (tA[b] >> 4) & M4 : tA[b] & M4;
                const uint32_t b1 = hh ? (tB[b] >> 4) & M4 : tB[b] & M4;
#pragma unroll
                for (int e = 0; e < 4; e++) Cv[n][e] = 0;
                mma_uu(Cv[n], ph, b0, b1);
#pragma unroll
                for (int e = 0; e < 4; e++) Cv[n][e] = Cv[n][e] * 256 - corr[e >> 1];      // 상위 바이트 자리 + 영점 보정 (IMAD 하나)
                mma_uu(Cv[n], pl, b0, b1);
            }
            if (rescale) {
#pragma unroll
                for (int n = 0; n < 8; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++)
                        acc[a][n][e] = fmaf(acc[a][n][e], alpha[e >> 1], (float)Cv[n][e] * qs[e >> 1]);
            } else {
#pragma unroll
                for (int n = 0; n < 8; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[a][n][e] = fmaf((float)Cv[n][e], qs[e >> 1], acc[a][n][e]);
            }
        }
    };

    auto end_pair = [&](int nt) {
        if (PF_T & 256) { if (lane == 0) sM[r0] = acc[0][0][0] + acc[1][7][3] + Lt[0] + Lt[1]; return; }     // (시간 측정 전용) 출력 생략
        // 스레드 부분 합 → 행 합
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            Lt[hr] += __shfl_xor_sync(0xffffffffu, Lt[hr], 1);
            Lt[hr] += __shfl_xor_sync(0xffffffffu, Lt[hr], 2);
        }
        const int P0 = sPref[cs] + ch_ * nt, P1 = P0 + nt;
        __syncthreads();                             // 교환 버퍼 (sU) 를 다 읽은 뒤 출력 정리에 씀
        // 차원: n-타일 n = (바이트 b, 니블 hh), 열 col = 2c + (e&1) → 8(jb + col) + 2b + hh
        if ((P0 >= start && P1 <= end) || (PF_T & 128)) {
            for (int p = 0; p < R / 16; p++) {
                if (rg == p) {
                    const float inv0 = Lt[0] > 0.f ? 1.f / Lt[0] : 0.f, inv1 = Lt[1] > 0.f ? 1.f / Lt[1] : 0.f;
#pragma unroll
                    for (int a = 0; a < 2; a++)
#pragma unroll
                        for (int n = 0; n < 8; n++)
#pragma unroll
                            for (int e = 0; e < 4; e++) {
                                const int jb = ds * 16 + a * 8, col = 2 * c + (e & 1);
                                const int d = 8 * (jb + col) + 2 * (n >> 1) + (n & 1);
                                sO[(g + 8 * (e >> 1)) * OST + d] = acc[a][n][e] * ((e >> 1) ? inv1 : inv0);
                            }
                }
                __syncthreads();
                for (int r = warp; r < 16; r += NW) {
                    float x[EPL];
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] = sO[r * OST + lane * EPL + i];
                    finish_row(p * 16 + r, x);
                }
                __syncthreads();
            }
        } else {
            const int slot = (max(P0, start) == start) ? 0 : 1;
            float* pb = part + (long long)(blk * 2 + slot) * PSZ;
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int n = 0; n < 8; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int jb = ds * 16 + a * 8, col = 2 * c + (e & 1);
                        const int d = 8 * (jb + col) + 2 * (n >> 1) + (n & 1);
                        pb[(rg * 16 + g + 8 * (e >> 1)) * HD + d] = acc[a][n][e];
                    }
            if (ds == 0 && c == 0) {
                pb[R * HD + r0] = Mr[0]; pb[R * HD + r1] = Mr[1];
                pb[R * HD + R + r0] = Lt[0]; pb[R * HD + R + r1] = Lt[1];
            }
            __threadfence();
            __syncthreads();
            const int b0 = owner(P0), b1 = owner(P1 - 1);
            if (tid == 0) {
                const int old = atomicAdd(cnt + cs * nkv + ch_, 1);
                const int lastb = old == b1 - b0;
                if (lastb) cnt[cs * nkv + ch_] = 0;
                sFlag[0] = lastb;
            }
            __syncthreads();
            if (sFlag[0]) {
                __threadfence();
                const int sl0 = (P0 == bstart(b0)) ? 0 : 1;
                for (int r = warp; r < R; r += NW) {
                    if (r / QPKV >= cqlen) continue;
                    float mx = NEG_INF;
                    for (int bb = b0; bb <= b1; bb++) {
                        const float* pp = part + (long long)(bb * 2 + (bb == b0 ? sl0 : 0)) * PSZ;
                        mx = fmaxf(mx, __ldcg(pp + R * HD + r));
                    }
                    float x[EPL], ls = 0.f;
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] = 0.f;
#pragma unroll 4
                    for (int bb = b0; bb <= b1; bb++) {
                        const float* pp = part + (long long)(bb * 2 + (bb == b0 ? sl0 : 0)) * PSZ;
                        const float m = __ldcg(pp + R * HD + r);
                        const float w = (m == NEG_INF) ? 0.f : ex2(m - mx);
                        ls += w * __ldcg(pp + R * HD + R + r);
                        const float4* xp = reinterpret_cast<const float4*>(pp + r * HD + lane * EPL);
#pragma unroll
                        for (int v = 0; v < EPL / 4; v++) {
                            const float4 y = __ldcg(xp + v);
                            x[4 * v] += w * y.x; x[4 * v + 1] += w * y.y; x[4 * v + 2] += w * y.z; x[4 * v + 3] += w * y.w;
                        }
                    }
                    const float inv = ls > 0.f ? 1.f / ls : 0.f;
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] *= inv;
                    finish_row(r, x);
                }
            }
            __syncthreads();
        }
    };

    // =================================================================================================================
    // 쌍 경계 일의 빠른 판 (PF_EDGE, 블록 = 쌍 하나일 때만). 위 begin_pair / end_pair (온전한 쌍) 와 비트까지 같은 결과:
    //   Hadamard 의 단계 순서 (차원 비트 0 → 높은 비트) 와 단계마다의 식 (낮은 쪽 = a + b, 높은 쪽 = a - b) 을 그대로 두고,
    //   값을 행 우선 (레인 = 차원 EPL 개) 으로 옮기지 않고 mma 조각 배치 그대로 (스레드 = 두 행 × 차원 32 개) 계산.
    //   → 워프 8 개가 처음부터 끝까지 같이 일하고 (행 루프·16 행씩 돌려 쓰기 없음), 스레드 안의 64 값이 서로 독립이라 명령이 밀리지 않음.
    //   차원 비트: 스레드 안 (레지스터끼리) / 레인 c 두 비트 (shfl xor 1, 2) / 워프 ds (공유 메모리로 교환, 행 묶음 장벽).
    // Q 조각 배치 (k-스텝 s, 레인 c, 바이트 j): 차원 = 128 ds + 32 s + 8 c + j
    // acc 배치 (단어 묶음 a, 열 홀짝 e1, n-타일 n): 차원 = 128 ds + 64 a + 16 c + 8 e1 + n
    float* sXF = reinterpret_cast<float*>(sU);                 // 워프 사이 교환 [워프][값 32][레인] (행 절반씩)
    float* sRa = reinterpret_cast<float*>(sInfo + 16);         // 행별 부분 최대 [ds][R]
    int* sRs = sInfo + 16 + DS * R;                            // 행별 부분 합 [ds][R]
    static_assert(16 + 2 * DS * R <= MAXV * 8, "행 교환 자리");
    static_assert(NW * 32 * 32 * 4 <= L_::UB && R * HD * 2 <= L_::UB, "교환·출력 버퍼");
    // 워프 사이 단계 (차원 비트 7 이상): 자기 값 32 개를 쓰고, 같은 행 묶음의 다른 워프 값을 읽어 합침
    auto xwarp = [&](float (&x)[32]) {
#pragma unroll
        for (int v = 0; v < 32; v++) sXF[(warp * 32 + v) * 32 + lane] = x[v];
        bar_named(1 + rg, DS * 32);
#pragma unroll
        for (int v = 0; v < 32; v++) {
            if (DS == 2) {
                const float y = sXF[((warp ^ 1) * 32 + v) * 32 + lane];
                x[v] = ds ? (y - x[v]) : (x[v] + y);
            } else {
                float xs[4];
#pragma unroll
                for (int k = 0; k < 4; k++) xs[k] = (k == ds) ? x[v] : sXF[((rg * DS + k) * 32 + v) * 32 + lane];
                const float pa = (ds & 1) ? (xs[0] - xs[1]) : (xs[0] + xs[1]);
                const float pb = (ds & 1) ? (xs[2] - xs[3]) : (xs[2] + xs[3]);
                x[v] = (ds & 2) ? (pa - pb) : (pa + pb);
            }
        }
        bar_named(1 + rg, DS * 32);                 // 모두 읽은 뒤에야 다음 내용이 이 자리를 덮음
    };
    // 스레드 안 단계: 값 번호의 비트 h (1, 2, 4, 8, 16) 에 대한 나비
    auto bfly = [&](float (&x)[32], int h) {
#pragma unroll
        for (int i = 0; i < 32; i++)
            if (!(i & h)) {
                const float a = x[i], b = x[i + h];
                x[i] = a + b;
                x[i + h] = a - b;
            }
    };
    // 레인 단계: 레인 비트 m (c 의 비트)
    auto lfly = [&](float (&x)[32], int m) {
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const float y = __shfl_xor_sync(0xffffffffu, x[i], m);
            x[i] = (lane & m) ? (y - x[i]) : (x[i] + y);
        }
    };

    auto begin_pair2 = [&](const Cur& u) {
        const int* f = sInfo + u.s * 8;
        cs = u.s; cq0 = f[0]; cqlen = f[1]; cctx = f[2]; ch_ = u.h;
        float x[2][32];                              // [행][s * 8 + j]
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const uint4 uu = qraw[hr][s];            // (블록 처음에 읽어 둔 것. 범위 밖 행은 0)
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float2 ff = __bfloat1622float2(b2[e]);
                    x[hr][s * 8 + 2 * e] = ff.x;
                    x[hr][s * 8 + 2 * e + 1] = ff.y;
                }
            }
        }
        if (fused & 1) {
            const float4* sp = reinterpret_cast<const float4*>(signs + 128 * ds + 8 * c);
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const float4 s0 = __ldg(sp + 8 * s), s1 = __ldg(sp + 8 * s + 1);
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int j = 0; j < 8; j++) { x[0][s * 8 + j] *= sv[j]; x[1][s * 8 + j] *= sv[j]; }
            }
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
                bfly(x[hr], 1); bfly(x[hr], 2); bfly(x[hr], 4);     // 비트 0..2 (j)
                lfly(x[hr], 1); lfly(x[hr], 2);                     // 비트 3, 4 (c)
                bfly(x[hr], 8); bfly(x[hr], 16);                    // 비트 5, 6 (s)
            }
            xwarp(x[0]);                                            // 비트 7 이상 (ds)
            xwarp(x[1]);
        }
        // 행 최대 (c 4 레인 × 워프 DS 개)
        float amax[2];
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(x[hr][i]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (c == 0) sRa[ds * R + (hr ? r1 : r0)] = m;
            amax[hr] = m;
        }
        bar_named(1 + rg, DS * 32);
        int v16[2][32], qsum[2];
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            const int r = hr ? r1 : r0;
#pragma unroll
            for (int k = 0; k < DS; k++)
                if (k != ds) amax[hr] = fmaxf(amax[hr], sRa[k * R + r]);
            const float inv = amax[hr] > 0.f ? 32767.f / amax[hr] : 0.f;
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 32; i++) {
                int v = __float2int_rn(x[hr][i] * inv);
                v = max(-32767, min(32767, v));
                v16[hr][i] = v;
                sum += v;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (c == 0) sRs[ds * R + r] = sum;
            qsum[hr] = sum;
        }
        bar_named(1 + rg, DS * 32);
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            const int r = hr ? r1 : r0;
#pragma unroll
            for (int k = 0; k < DS; k++)
                if (k != ds) qsum[hr] += sRs[k * R + r];
            qf[hr] = amax[hr] * (1.f / 32767.f) * scale * 1.4426950408889634f;
            qsm[hr] = qsum[hr];
            // A 조각: 짝수 j (= 2 i) 의 바이트 i → 레지스터 hr, 홀수 j → 2 + hr. 상위 바이트 qh, 하위 바이트 ql
#pragma unroll
            for (int s = 0; s < 4; s++)
#pragma unroll
                for (int od = 0; od < 2; od++) {
                    const int* w = &v16[hr][s * 8 + od];
                    const uint32_t ta = __byte_perm((uint32_t)w[0], (uint32_t)w[2], 0x5410);
                    const uint32_t tb = __byte_perm((uint32_t)w[4], (uint32_t)w[6], 0x5410);
                    ql[s][2 * od + hr] = __byte_perm(ta, tb, 0x6420);
                    qh[s][2 * od + hr] = __byte_perm(ta, tb, 0x7531);
                }
        }
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[a][n][e] = 0.f;
        Mr[0] = Mr[1] = NEG_INF;
        Lt[0] = Lt[1] = 0.f;
        // (sXF·sRa·sRs 는 다음 타일 꼭대기 __syncthreads 뒤에야 다른 용도로 덮임)
    };

    auto end_pair2 = [&]() {
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            Lt[hr] += __shfl_xor_sync(0xffffffffu, Lt[hr], 1);
            Lt[hr] += __shfl_xor_sync(0xffffffffu, Lt[hr], 2);
        }
        // (softmax 를 한 워프만 계산한 행: 행 합 Lt 도 그 워프에서 받음)
        constexpr bool SM1 = PF_TILE == 2 && DS > 1, SM2 = PF_TILE >= 3 && DS > 1;
        if (SM1 && ds == 0 && c == 0) { sRa[r0] = Lt[0]; sRa[r1] = Lt[1]; }
        if (SM2 && c == 0) {
            if (ds == 0) sRa[r0] = Lt[0];
            if (ds == 1) sRa[r1] = Lt[1];
        }
        __syncthreads();                             // 모든 행 묶음이 마지막 타일의 교환 버퍼 (sU) 를 다 읽은 뒤
        if (SM1 && ds != 0) { Lt[0] = sRa[r0]; Lt[1] = sRa[r1]; }
        if (SM2) {
            if (ds != 0) Lt[0] = sRa[r0];
            if (ds != 1) Lt[1] = sRa[r1];
        }
        float x[2][32];                              // [행][a * 16 + e1 * 8 + n]
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            const float inv = Lt[hr] > 0.f ? 1.f / Lt[hr] : 0.f;
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++)
#pragma unroll
                    for (int n = 0; n < 8; n++) x[hr][a * 16 + e1 * 8 + n] = acc[a][n][2 * hr + e1] * inv;
        }
        if (fused) {
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
                bfly(x[hr], 1); bfly(x[hr], 2); bfly(x[hr], 4);     // 비트 0..2 (n)
                bfly(x[hr], 8);                                     // 비트 3 (e1)
                lfly(x[hr], 1); lfly(x[hr], 2);                     // 비트 4, 5 (c)
                bfly(x[hr], 16);                                    // 비트 6 (a)
            }
            xwarp(x[0]);                                            // 비트 7 이상 (ds)
            xwarp(x[1]);
            const float4* sp = reinterpret_cast<const float4*>(signs + 128 * ds + 16 * c);
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++) {
                    const float4 s0 = __ldg(sp + 16 * a + 2 * e1), s1 = __ldg(sp + 16 * a + 2 * e1 + 1);
                    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                    for (int n = 0; n < 8; n++) {
                        const float w = sv[n] * (1.f / HD);
                        x[0][a * 16 + e1 * 8 + n] *= w;
                        x[1][a * 16 + e1 * 8 + n] *= w;
                    }
                }
        }
        // bf16 로 → 공유 메모리에 행 우선으로 (행 묶음의 16 행) → 행마다 레인이 16 바이트씩 이어서 한 명령으로 씀
        //   (조각 배치 그대로 쓰면 명령 하나가 32 바이트 섹터의 절반씩만 채움. 4 바이트씩 쓰던 이전 판은 섹터당 4 번)
        uint8_t* sB = sU;
#pragma unroll
        for (int hr = 0; hr < 2; hr++)
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int e1 = 0; e1 < 2; e1++) {
                    const float* xx = &x[hr][a * 16 + e1 * 8];
                    const uint4 w4 = make_uint4(bf2_bits(xx[0], xx[1]), bf2_bits(xx[2], xx[3]), bf2_bits(xx[4], xx[5]),
                                                bf2_bits(xx[6], xx[7]));
                    *reinterpret_cast<uint4*>(sB + (hr ? r1 : r0) * (HD * 2) + 2 * (128 * ds + 64 * a + 16 * c + 8 * e1)) = w4;
                }
        bar_named(1 + rg, DS * 32);
#pragma unroll
        for (int k = 0; k < 16 / DS; k++) {
            const int r = rg * 16 + ds * (16 / DS) + k, qi = r / QPKV;
            if (qi < cqlen) {
                uint4* d = reinterpret_cast<uint4*>(out + (cq0 + qi) * o_s0 + (ch_ * QPKV + r % QPKV) * o_s1);
                const uint4* sp4 = reinterpret_cast<const uint4*>(sB + r * (HD * 2));
#pragma unroll
                for (int v = 0; v < EPL / 8; v++) st_global_v4(d + v * 32 + lane, sp4[v * 32 + lane]);
            }
        }
    };

    // ---- 타일 루프: 꼭대기 __syncthreads 하나 (타일 버퍼 재사용·교환 버퍼 안전) + 행 묶음 이름 붙은 장벽 하나 ----
    Cur lc = cur_at(start);
    if (PF_EDGE) begin_pair2(lc); else begin_pair(lc);
    for (int t = start; t < end; t++) {
        Cur nx = lc;
        if (t + 1 < end) cur_next(nx);
        const bool last = (t == end - 1) || (lc.j == lc.nt - 1);
        cp_async_wait<NST - 2>();
        __syncthreads();
        {
            const bool on = inext < end;
            issue(on, ic, (t - start + NST - 1) % NST);
            if (on) { inext++; if (inext < end) cur_next(ic); }
        }
        tile(stage(t), sInfo[lc.s * 8 + 5] + lc.j * TK, (t - start) & 1);
        if (last && (!(PF_T & 16) || t == end - 1)) {      // (PF_T 16: 시간 측정 전용 — 쌍 경계 일을 블록 끝에 한 번만)
            if (PF_EDGE) end_pair2(); else end_pair(lc.nt);
            if (!PF_PAIR && t + 1 < end) begin_pair(nx);        // (블록 = 쌍 하나면 다음 쌍 없음)
        }
        lc = nx;
    }
    cp_async_wait<0>();
}

// =====================================================================================================================
// 생성 단계 global 층 (HD 512, QPKV 8, R 32 = 4 토큰) 파이프라인 커널 attn_d512_r32p.
// attn_body 와 같은 계산·같은 작업 분배·같은 조각 합치기. 차이는 타일 일정:
//   구간 s 하나 = [B(s) softmax] + [C(s-1) PV] + [A(s+1) q·k] 를 장벽 하나 뒤에 한 기본 블록으로 (서로 독립 → 지연 겹침).
//   sS·sP·행 통계는 타일 짝수/홀수로 두 벌. 타일 버퍼 4 개: s-1 (V), s (scale), s+1 (K), s+2 (구간 s 시작에 발행).
//   쌍 경계 일은 구간 사이 '틈' 에서: 틈 (구간 s 뒤) 에는 타일 s-1 의 버퍼가 비어 있음 (C(s-1) 끝, 다음 발행은 구간 s+1 장벽 뒤)
//   → 출력 정리 (8 행씩) 와 Q 준비 (16 행씩) 를 그 버퍼에서.
//   행 최대·합 (B 스레드 레지스터) 은 다음 쌍의 첫 B 직전 (또는 마지막 구간) 에 sM/sL 로 옮겨 둠 → 출력 때 읽음.
template <int HD_, int QPKV_, int R_, int NW_>
struct DP {
    static constexpr int HD = HD_, QPKV = QPKV_, R = R_, NW = NW_, NT = NW_ * 32, TK = 32, NB = 4;
    static constexpr int HB = HD / 2, REC = HD + 8, RS = ((REC - 16 + 127) / 128) * 128 + 16, CH = REC / 8;
    static constexpr int BUFB = TK * RS;
    static constexpr int SST = TK + 4, PST = TK + 16, QST = HD + 8, OST = HD + 4, OR = 8, QR = R < 16 ? R : 16;
    static constexpr int O_S = NB * BUFB;                       // sS[2] (float R×SST)
    static constexpr int O_P = O_S + 2 * R * SST * 4;           // sP[2][상위/하위] (u8 R×PST)
    static constexpr int O_ST = O_P + 2 * 2 * R * PST;          // 행 통계 [2][alpha, qs, corr][R]
    static constexpr int O_ROW = O_ST + 2 * 3 * R * 4;          // sQsc, sQsum, sM, sL
    static constexpr int O_INFO = O_ROW + 4 * R * 4;
    static constexpr int O_SG = O_INFO + (MAXSEQ * 8 + MAXSEQ + 4) * 4;
    static constexpr int BYTES = O_SG + HD * 4;
    static_assert(QR * QST * 2 <= BUFB && OR * OST * 4 <= BUFB, "Q/out staging fits one tile buffer");
};

template <int HD_, int QPKV_, int R_, int NW_>
__device__ __forceinline__ void dp_body(
    const __nv_bfloat16* __restrict__ q, long long q_s0, long long q_s1,
    __nv_bfloat16* __restrict__ out, long long o_s0, long long o_s1,
    const uint8_t* __restrict__ kv, long long s_blk, long long s_tok, long long s_head,
    const int* __restrict__ bt, long long bt_s, const int* __restrict__ seq_lens, const int* __restrict__ cu_q,
    int nseq, int nkv, int window, float scale, const float* __restrict__ signs, int fused,
    float* __restrict__ part, int* __restrict__ cnt, int minp) {
    using L = DP<HD_, QPKV_, R_, NW_>;
    constexpr int HD = L::HD, QPKV = L::QPKV, R = L::R, NW = L::NW, NT = L::NT, TK = L::TK;
    constexpr int HB = L::HB, RS = L::RS, CH = L::CH, BUFB = L::BUFB;
    constexpr int SST = L::SST, PST = L::PST, QST = L::QST, OST = L::OST, OR = L::OR, QR = L::QR;
    constexpr int MT = TK / 16, NR = R / 8, KS = HD / 32, EPL = HD / 32;
    constexpr int EPT = (R * TK / NT >= 4) ? 4 : 2, TPR = TK / EPT, TPK = NT / TK;
    constexpr int PSZ = R * HD + 2 * R;
    constexpr uint32_t M4 = 0x0F0F0F0Fu;
    static_assert(MT * NR <= NW && HD / 16 / NW == 4 && R * TPR <= NT && (R * TPR) % 32 == 0 && QR % NW == 0, "shape");

    extern __shared__ __align__(16) uint8_t smem[];
    float* sQsc = reinterpret_cast<float*>(smem + L::O_ROW);
    int* sQsum = reinterpret_cast<int*>(sQsc + R);
    float* sM = reinterpret_cast<float*>(sQsum + R);
    float* sL = sM + R;
    int* sInfo = reinterpret_cast<int*>(smem + L::O_INFO);
    int* sPref = sInfo + MAXSEQ * 8;
    int* sFlag = sPref + MAXSEQ + 1;
    float* sSg = reinterpret_cast<float*>(smem + L::O_SG);
    auto sS = [&](int par) { return reinterpret_cast<float*>(smem + L::O_S) + par * R * SST; };
    auto sPh = [&](int par) { return smem + L::O_P + par * 2 * R * PST; };
    auto sPl = [&](int par) { return smem + L::O_P + par * 2 * R * PST + R * PST; };
    auto sAl = [&](int par) { return reinterpret_cast<float*>(smem + L::O_ST) + par * 3 * R; };
    auto sQs = [&](int par) { return reinterpret_cast<float*>(smem + L::O_ST) + par * 3 * R + R; };
    auto sCo = [&](int par) { return reinterpret_cast<int*>(smem + L::O_ST) + par * 3 * R + 2 * R; };

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
    const int blk = blockIdx.x;
    for (int i = tid; i < HD; i += NT) sSg[i] = fused ? signs[i] : 1.f;

    // ---- 요청 정보·타일 누적 (attn_body 와 같음) ----
    if (tid < nseq) {
        const int q0 = cu_q[tid], qlen = cu_q[tid + 1] - q0, sl = seq_lens[tid], ctx = sl - qlen;
        const int klo = window > 0 ? max(0, ctx - window + 1) : 0;
        const int nt = (qlen > 0 && qlen <= R / QPKV && sl > klo) ? (sl + TK - 1) / TK - klo / TK : 0;
        int* f = sInfo + tid * 8;
        f[0] = q0; f[1] = qlen; f[2] = ctx; f[3] = klo; f[4] = sl; f[5] = klo / TK * TK; f[6] = nt;
    }
    __syncthreads();
    if (tid == 0) {
        int a = 0, np = 0;
        for (int s = 0; s < nseq; s++) { sPref[s] = a; a += sInfo[s * 8 + 6] * nkv; np += sInfo[s * 8 + 6] > 0 ? nkv : 0; }
        sPref[nseq] = a;
        *sFlag = np;
    }
    __syncthreads();
    const int T = sPref[nseq];
    const int G = max(1, min((int)gridDim.x, max(*sFlag, T / max(1, minp))));
    if (blk >= G) return;
    const int start = (int)((unsigned)(blk * T) / (unsigned)G), end = (int)((unsigned)((blk + 1) * T) / (unsigned)G);
    if (start >= end) return;

    auto seq_of = [&](int t) { int s = 0; while (sPref[s + 1] <= t) s++; return s; };
    auto owner = [&](int t) { return (int)((unsigned)((t + 1) * G - 1) / (unsigned)T); };
    auto bstart = [&](int bb) { return (int)((unsigned)(bb * T) / (unsigned)G); };
    struct Cur { int s, h, j, nt; };
    auto cur_at = [&](int t) {
        Cur u; u.s = seq_of(t); u.nt = sInfo[u.s * 8 + 6];
        const int rem = t - sPref[u.s]; u.h = rem / u.nt; u.j = rem - u.h * u.nt; return u;
    };
    auto cur_next = [&](Cur& u) {
        if (++u.j == u.nt) {
            u.j = 0;
            if (++u.h == nkv) {
                u.h = 0;
                do { u.s++; } while (u.s < nseq && sInfo[u.s * 8 + 6] == 0);
                if (u.s < nseq) u.nt = sInfo[u.s * 8 + 6];
            }
        }
    };
    auto buf = [&](int t) { return smem + ((t - start) & (L::NB - 1)) * BUFB; };
    auto prep = [&](const Cur& u) {
        const int* f = sInfo + u.s * 8;
        const int ka = f[5] + u.j * TK + tid / TPK;
        return (ka >= f[3] && ka < f[4]) ? bt[u.s * bt_s + ka / BS] : -1;
    };
    auto issue = [&](bool on, const Cur& u, uint8_t* dstb, int pbv) {
        if (on && pbv >= 0) {
            const int* f = sInfo + u.s * 8;
            const int key = tid / TPK, tq = tid - key * TPK;
            const int ka = f[5] + u.j * TK + key;
            const uint8_t* src = kv + (long long)pbv * s_blk + (ka % BS) * s_tok + u.h * s_head;
            uint8_t* dst = dstb + key * RS;
#pragma unroll
            for (int ch = tq; ch < CH; ch += TPK) cp_async8(dst + ch * 8, src + ch * 8);
        }
        cp_async_commit();
    };
    auto sg = [&](int i) { return sSg[lane * EPL + i]; };

    // ---- 스레드 상태 ----
    const int a_mt = warp % MT, a_nt = warp / MT;
    const bool a_on = (MT * NR == NW) || warp < MT * NR;        // (R 32 이면 컴파일 때 참)
    uint32_t qh[KS][2], ql[KS][2];
    float qf[2];
    int qsm[2];
    int a_ctx = 0, a_qlen = 0;                      // A 쪽 (q·k 마스크) 의 현재 쌍
    float acc[4][NR][4];                            // [m-타일][행 n-타일][원소], 워프 차원 64
    float Mrow = NEG_INF, Lrow = 0.f;
    const int b_r = tid / TPR, b_q4 = tid % TPR;
    const bool b_on = (R * TPR == NT) || tid < R * TPR;

    // ---- Q 준비 (쌍 u, 빈 타일 버퍼 ub 를 16 행씩 빌려 씀). 동기화 포함 ----
    auto prep_q = [&](const Cur& u, uint8_t* ub) {
        const int* f = sInfo + u.s * 8;
        const int cq0 = f[0], cqlen = f[1];
        a_ctx = f[2]; a_qlen = cqlen;
        int16_t* sQ16 = reinterpret_cast<int16_t*>(ub);
#pragma unroll 1
        for (int hf = 0; hf < R / QR; hf++) {
#pragma unroll
            for (int rr = 0; rr < QR / NW; rr++) {
                const int lr = warp + rr * NW, r = hf * QR + lr;
                const int qi = r / QPKV, hq = u.h * QPKV + r % QPKV;
                float x[EPL];
                if (qi < cqlen) {
                    const uint4* p = reinterpret_cast<const uint4*>(q + (cq0 + qi) * q_s0 + hq * q_s1 + lane * EPL);
#pragma unroll
                    for (int v = 0; v < EPL / 8; v++) {
                        uint4 uu = p[v];
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            float2 ff = __bfloat1622float2(b2[e]);
                            x[v * 8 + 2 * e] = ff.x;
                            x[v * 8 + 2 * e + 1] = ff.y;
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] = 0.f;
                }
                if (fused & 1) {                        // (fused 2 = q 는 이미 회전됨: 출력 쪽만)
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] *= sg(i);
                    fwht<EPL>(x, lane);
                }
                float amax = 0.f;
#pragma unroll
                for (int i = 0; i < EPL; i++) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
                for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                const float inv = amax > 0.f ? 32767.f / amax : 0.f;
                int sum = 0;
                int16_t v16[EPL];
#pragma unroll
                for (int i = 0; i < EPL; i++) {
                    int v = __float2int_rn(x[i] * inv);
                    v = max(-32767, min(32767, v));
                    v16[i] = (int16_t)v;
                    sum += v;
                }
#pragma unroll
                for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
                uint4* d = reinterpret_cast<uint4*>(sQ16 + lr * QST + lane * EPL);
#pragma unroll
                for (int v = 0; v < EPL / 8; v++) d[v] = reinterpret_cast<const uint4*>(v16)[v];
                if (lane == 0) {
                    sQsc[r] = amax * (1.f / 32767.f) * scale * 1.4426950408889634f;
                    sQsum[r] = sum;
                }
            }
            __syncthreads();
            if (a_on && a_nt / (QR / 8) == hf) {                // 이 16 행이 자기 n-타일인 워프만 조각을 만듦
                const int16_t* qr = sQ16 + ((a_nt * 8 - hf * QR) + g) * QST + 8 * c;
#pragma unroll
                for (int k = 0; k < KS; k++) {
                    const uint4 uu = *reinterpret_cast<const uint4*>(qr + 32 * k);
                    const uint32_t w[4] = {uu.x, uu.y, uu.z, uu.w};
                    uint32_t eh = 0, el = 0, oh = 0, ol = 0;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        el |= (w[i] & 0xFFu) << (8 * i);
                        eh |= ((w[i] >> 8) & 0xFFu) << (8 * i);
                        ol |= ((w[i] >> 16) & 0xFFu) << (8 * i);
                        oh |= ((w[i] >> 24) & 0xFFu) << (8 * i);
                    }
                    qh[k][0] = eh; qh[k][1] = oh; ql[k][0] = el; ql[k][1] = ol;
                }
            }
            __syncthreads();                            // (다음 반쪽이 같은 버퍼를 덮기 전에)
        }
        if (a_on) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                qf[e] = sQsc[a_nt * 8 + 2 * c + e];
                qsm[e] = sQsum[a_nt * 8 + 2 * c + e];
            }
        }
    };

    // ---- A) S^T = K · Q^T → sS[par] ----
    auto phase_a = [&](const uint8_t* st, int k0, int par) {
        int Ch[4] = {0, 0, 0, 0}, Cl[4] = {0, 0, 0, 0}, Ch2[4] = {0, 0, 0, 0}, Cl2[4] = {0, 0, 0, 0};
        const uint8_t* kp0 = st + (a_mt * 16 + g) * RS + 4 * c;
        const uint8_t* kp1 = kp0 + 8 * RS;
#pragma unroll
        for (int k = 0; k < KS; k++) {
            const uint32_t w0 = ld_s32(kp0 + 16 * k), w1 = ld_s32(kp1 + 16 * k);
            const uint32_t a[4] = {w0 & M4, w1 & M4, (w0 >> 4) & M4, (w1 >> 4) & M4};
            mma_us((k & 1) ? Ch2 : Ch, a, qh[k][0], qh[k][1]);
            mma_uu((k & 1) ? Cl2 : Cl, a, ql[k][0], ql[k][1]);
        }
        float* ss = sS(par);
#pragma unroll
        for (int hk = 0; hk < 2; hk++) {
            const int kk = a_mt * 16 + g + 8 * hk, ka = k0 + kk;
            const int kb = __float_as_int(*reinterpret_cast<const float*>(st + kk * RS + HB));
            const float ksc = __int_as_float(kb & ~15);
            const int zp = kb & 15;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int rr = a_nt * 8 + 2 * c + e, qi = rr / QPKV, qa = a_ctx + qi;
                const bool ok = qi < a_qlen && ka <= qa && (window <= 0 || qa - ka < window);
                const int si = (Ch[2 * hk + e] + Ch2[2 * hk + e]) * 256 + Cl[2 * hk + e] + Cl2[2 * hk + e] - zp * qsm[e];
                ss[rr * SST + kk] = ok ? (float)si * qf[e] * ksc : NEG_INF;
            }
        }
    };

    // ---- B) 온라인 softmax → sP[par], 행 통계[par] ----
    auto phase_b = [&](const uint8_t* st, int par) {
        const int L0 = EPT * b_q4;
        const float* ss = sS(par);
        float sv[EPT];
        int ph[EPT];
#pragma unroll
        for (int i = 0; i < EPT; i++) {
            const int Lk = L0 + i, lo = Lk & 31;
            ph[i] = (Lk & ~31) + 2 * ((lo & 15) >> 2) + 8 * (lo & 3) + (lo >> 4);
            sv[i] = ss[b_r * SST + ph[i]];
        }
        float tm = sv[0];
#pragma unroll
        for (int i = 1; i < EPT; i++) tm = fmaxf(tm, sv[i]);
#pragma unroll
        for (int m = 1; m < TPR; m <<= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, m));
        const float mn = fmaxf(Mrow, tm);
        const float mu = mn == NEG_INF ? 0.f : mn;
        const float alpha = ex2(Mrow - mu);
        float p[EPT], pv[EPT], ls = 0.f, pm = 0.f;
        int zp[EPT];
#pragma unroll
        for (int i = 0; i < EPT; i++) {
            p[i] = ex2(sv[i] - mu);
            ls += p[i];
            const int vb = __float_as_int(*reinterpret_cast<const float*>(st + ph[i] * RS + HD + 4));
            zp[i] = vb & 15;
            pv[i] = p[i] > 0.f ? p[i] * __int_as_float(vb & ~15) : 0.f;
            pm = fmaxf(pm, pv[i]);
        }
#pragma unroll
        for (int m = 1; m < TPR; m <<= 1) {
            ls += __shfl_xor_sync(0xffffffffu, ls, m);
            pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, m));
        }
        Lrow = Lrow * alpha + ls;
        Mrow = mn;
        const float inv = pm > 0.f ? 65535.f / pm : 0.f;
        uint32_t hw = 0, lw = 0;
        int corr = 0;
#pragma unroll
        for (int i = 0; i < EPT; i++) {
            const uint32_t pq = min(__float2uint_rn(pv[i] * inv), 65535u);
            corr += (int)pq * zp[i];
            hw |= (pq >> 8) << (8 * i);
            lw |= (pq & 0xFFu) << (8 * i);
        }
#pragma unroll
        for (int m = 1; m < TPR; m <<= 1) corr += __shfl_xor_sync(0xffffffffu, corr, m);
        if (EPT == 4) {
            *reinterpret_cast<uint32_t*>(sPh(par) + b_r * PST + L0) = hw;
            *reinterpret_cast<uint32_t*>(sPl(par) + b_r * PST + L0) = lw;
        } else {
            *reinterpret_cast<uint16_t*>(sPh(par) + b_r * PST + L0) = (uint16_t)hw;
            *reinterpret_cast<uint16_t*>(sPl(par) + b_r * PST + L0) = (uint16_t)lw;
        }
        if (b_q4 == 0) {
            sAl(par)[b_r] = alpha;
            sQs(par)[b_r] = pm * (1.f / 65535.f);
            sCo(par)[b_r] = corr;
        }
    };

    // ---- C) out^T += V^T · P^T (워프 차원 64 = 단어 8 개) ----
    auto phase_c = [&](const uint8_t* st, int par) {
        const int jb = warp * 8;
        uint32_t va[4][4];
#pragma unroll
        for (int hb = 0; hb < 2; hb++) {
            const uint8_t* vp = st + (2 * c + hb) * RS + HB + 4 + 4 * (jb + g);
            uint32_t tt[4];
            transpose4(ld_s32(vp), ld_s32(vp + 8 * RS), ld_s32(vp + 16 * RS), ld_s32(vp + 24 * RS), tt);
#pragma unroll
            for (int t4 = 0; t4 < 4; t4++) {
                va[t4][2 * hb] = tt[t4] & M4;
                va[t4][2 * hb + 1] = (tt[t4] >> 4) & M4;
            }
        }
        const uint8_t* ph_ = sPh(par);
        const uint8_t* pl_ = sPl(par);
        const float* al_ = sAl(par);
        const float* qs_ = sQs(par);
        const int* co_ = sCo(par);
#pragma unroll
        for (int n = 0; n < NR; n++) {
            const int r0 = n * 8 + 2 * c;
            const int co[2] = {co_[r0], co_[r0 + 1]};
            const int po = (n * 8 + g) * PST + 4 * c;
            int Cv[4][4];
#pragma unroll
            for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                for (int e = 0; e < 4; e++) Cv[t4][e] = 0;
            const uint32_t h0 = ld_s32(ph_ + po), h1 = ld_s32(ph_ + po + 16);
#pragma unroll
            for (int t4 = 0; t4 < 4; t4++) mma_uu(Cv[t4], va[t4], h0, h1);
#pragma unroll
            for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                for (int e = 0; e < 4; e++) Cv[t4][e] = Cv[t4][e] * 256 - co[e & 1];
            const uint32_t l0 = ld_s32(pl_ + po), l1 = ld_s32(pl_ + po + 16);
#pragma unroll
            for (int t4 = 0; t4 < 4; t4++) mma_uu(Cv[t4], va[t4], l0, l1);
            const float al[2] = {al_[r0], al_[r0 + 1]}, qs[2] = {qs_[r0], qs_[r0 + 1]};
            if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                    for (int e = 0; e < 4; e++)
                        acc[t4][n][e] = fmaf(acc[t4][n][e], al[e & 1], (float)Cv[t4][e] * qs[e & 1]);
            } else {
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[t4][n][e] = fmaf((float)Cv[t4][e], qs[e & 1], acc[t4][n][e]);
            }
        }
    };

    // ---- 쌍 출력 (쌍 u, sM/sL, 빈 버퍼 ub). 들어올 때 모든 워프가 C 를 끝낸 상태 (호출 전 __syncthreads). 동기화 포함 ----
    auto output = [&](const Cur& u, uint8_t* ub) {
        const int* f = sInfo + u.s * 8;
        const int cq0 = f[0], cqlen = f[1], ch = u.h;
        float* sO = reinterpret_cast<float*>(ub);
        auto finish_row = [&](int r, float (&x)[EPL], float lsum) {
            const int qi = r / QPKV;
            if (qi >= cqlen) return;
            const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
#pragma unroll
            for (int i = 0; i < EPL; i++) x[i] *= inv;
            if (fused) {
                fwht<EPL>(x, lane);
#pragma unroll
                for (int i = 0; i < EPL; i++) x[i] *= sg(i) * (1.f / HD);
            }
            uint4* d = reinterpret_cast<uint4*>(out + (cq0 + qi) * o_s0 + (ch * QPKV + r % QPKV) * o_s1 + lane * EPL);
#pragma unroll
            for (int v = 0; v < EPL / 8; v++) {
                uint4 uu;
                __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&uu);
#pragma unroll
                for (int e = 0; e < 4; e++) b2[e] = __floats2bfloat162_rn(x[v * 8 + 2 * e], x[v * 8 + 2 * e + 1]);
                d[v] = uu;
            }
        };
        auto write_out = [&]() {                        // acc 와 sL → 8 행씩 sO → 행마다 출력
#pragma unroll
            for (int op = 0; op < R / OR; op++) {
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++) {
                    const int d0 = 8 * (warp * 8 + g) + 2 * t4;
                    const int r0 = 2 * c;               // n-타일 op 의 행 (op*8 + 2c, +1) → 지역 행
                    *reinterpret_cast<float2*>(sO + r0 * OST + d0) = make_float2(acc[t4][op][0], acc[t4][op][2]);
                    *reinterpret_cast<float2*>(sO + (r0 + 1) * OST + d0) = make_float2(acc[t4][op][1], acc[t4][op][3]);
                }
                __syncthreads();
#pragma unroll
                for (int r = warp; r < OR; r += NW) {   // 8 행을 워프들이 나눠
                    float x[EPL];
#pragma unroll
                    for (int i = 0; i < EPL; i++) x[i] = sO[r * OST + lane * EPL + i];
                    finish_row(op * OR + r, x, sL[op * OR + r]);
                }
                __syncthreads();
            }
        };
        const int P0 = sPref[u.s] + u.h * u.nt, P1 = P0 + u.nt;
        if (P0 >= start && P1 <= end) {
            write_out();
        } else {
            const int slot = (max(P0, start) == start) ? 0 : 1;
            float* pb = part + (long long)(blk * 2 + slot) * PSZ;
            {
                int k = 0;
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                    for (int n = 0; n < NR; n++)
#pragma unroll
                        for (int e = 0; e < 4; e++) pb[(k++) * NT + tid] = acc[t4][n][e];
            }
            if (tid < R) { pb[R * HD + tid] = sM[tid]; pb[R * HD + R + tid] = sL[tid]; }
            __threadfence();
            __syncthreads();
            const int b0 = owner(P0), b1 = owner(P1 - 1);
            if (tid == 0) {
                const int old = atomicAdd(cnt + u.s * nkv + u.h, 1);
                const int lastb = old == b1 - b0;
                if (lastb) cnt[u.s * nkv + u.h] = 0;
                *sFlag = lastb;
            }
            __syncthreads();
            if (*sFlag) {
                __threadfence();
                const int sl0 = (P0 == bstart(b0)) ? 0 : 1;
                float mx[NR][2], ls[NR][2];
#pragma unroll
                for (int n = 0; n < NR; n++)
#pragma unroll
                    for (int j = 0; j < 2; j++) { mx[n][j] = NEG_INF; ls[n][j] = 0.f; }
#pragma unroll 1
                for (int bb = b0; bb <= b1; bb++) {
                    const float* pp = part + (long long)(bb * 2 + (bb == b0 ? sl0 : 0)) * PSZ;
#pragma unroll
                    for (int n = 0; n < NR; n++)
#pragma unroll
                        for (int j = 0; j < 2; j++) mx[n][j] = fmaxf(mx[n][j], __ldcg(pp + R * HD + n * 8 + 2 * c + j));
                }
#pragma unroll
                for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                    for (int n = 0; n < NR; n++)
#pragma unroll
                        for (int e = 0; e < 4; e++) acc[t4][n][e] = 0.f;
#pragma unroll 1
                for (int bb = b0; bb <= b1; bb++) {
                    const float* pp = part + (long long)(bb * 2 + (bb == b0 ? sl0 : 0)) * PSZ;
                    float w[NR][2];
#pragma unroll
                    for (int n = 0; n < NR; n++)
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            const float m = __ldcg(pp + R * HD + n * 8 + 2 * c + j);
                            w[n][j] = (m == NEG_INF) ? 0.f : ex2(m - mx[n][j]);
                            ls[n][j] += w[n][j] * __ldcg(pp + R * HD + R + n * 8 + 2 * c + j);
                        }
                    int k = 0;
#pragma unroll
                    for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
                        for (int n = 0; n < NR; n++)
#pragma unroll
                            for (int e = 0; e < 4; e++) {
                                acc[t4][n][e] = fmaf(w[n][e & 1], __ldcg(pp + k * NT + tid), acc[t4][n][e]);
                                k++;
                            }
                }
                if (warp == 0 && g == 0) {
#pragma unroll
                    for (int n = 0; n < NR; n++)
#pragma unroll
                        for (int j = 0; j < 2; j++) sL[n * 8 + 2 * c + j] = ls[n][j];
                }
                __syncthreads();
                write_out();
            }
            __syncthreads();
        }
#pragma unroll
        for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
            for (int n = 0; n < NR; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[t4][n][e] = 0.f;
    };

    // ---- 파이프라인 ----
#pragma unroll
    for (int t4 = 0; t4 < 4; t4++)
#pragma unroll
        for (int n = 0; n < NR; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[t4][n][e] = 0.f;
    // 커서: cA = 타일 s+1, cB = s, cC = s-1, ic = 발행할 타일 s+2
    Cur cA = cur_at(start), cB = cA, cC = cA;
    Cur ic = cA;
    int pbv = prep(ic);
    issue(true, ic, buf(start), pbv);                // 프롤로그: 타일 start
    int inext = start + 1;
    if (inext < end) { cur_next(ic); pbv = prep(ic); }
    // 틈 (구간 start-1 앞): 첫 쌍의 Q 준비. 빈 버퍼 = 타일 start-3 자리 (= start+1 자리, 아직 발행 전)
    __syncthreads();                                 // (sSg 쓰기 → Q 준비에서 읽음)
    prep_q(cA, buf(start + 1));
    for (int s = start - 1; s <= end; s++) {
        const bool hasB = s >= start && s < end, hasC = s - 1 >= start, hasA = s + 1 < end;
        cp_async_wait<0>();
        __syncthreads();
        {   // 타일 s+2 발행 (빈 자리 = 타일 s-2 의 버퍼)
            const bool on = inext < end && inext == s + 2;
            issue(on, ic, buf(s + 2), pbv);
            if (on) { inext++; if (inext < end) { cur_next(ic); pbv = prep(ic); } }
        }
        // 쌍 경계: 타일 s 가 새 쌍의 처음이거나 범위 끝이면, 앞 쌍의 행 최대·합을 sM/sL 로 옮기고 초기화
        if (s > start && (s == end || cB.j == 0) && b_on && b_q4 == 0) { sM[b_r] = Mrow; sL[b_r] = Lrow; }
        if (s > start && s < end && cB.j == 0) { Mrow = NEG_INF; Lrow = 0.f; }
#ifndef D32_ORDER
#define D32_ORDER 0
#endif
        if (D32_ORDER == 0) {           // B, C, A
            if (hasB && b_on) phase_b(buf(s), s & 1);
            if (hasC) phase_c(buf(s - 1), (s - 1) & 1);
            if (hasA && a_on) phase_a(buf(s + 1), sInfo[cA.s * 8 + 5] + cA.j * TK, (s + 1) & 1);
        } else if (D32_ORDER == 1) {    // C, A, B
            if (hasC) phase_c(buf(s - 1), (s - 1) & 1);
            if (hasA) phase_a(buf(s + 1), sInfo[cA.s * 8 + 5] + cA.j * TK, (s + 1) & 1);
            if (hasB) phase_b(buf(s), s & 1);
        } else {                        // A, B, C
            if (hasA) phase_a(buf(s + 1), sInfo[cA.s * 8 + 5] + cA.j * TK, (s + 1) & 1);
            if (hasB) phase_b(buf(s), s & 1);
            if (hasC) phase_c(buf(s - 1), (s - 1) & 1);
        }
        // ---- 틈 (구간 s 뒤, 구간 s+1 앞): 빈 버퍼 = 타일 s-1 의 버퍼 ----
        const bool needOut = hasC && (s - 1 == end - 1 || cC.j == cC.nt - 1);
        Cur cN = cA;                                // 타일 s+2 의 커서
        bool needQ = false;
        if (s + 2 < end) { cur_next(cN); needQ = cN.j == 0; }
        if (needOut || needQ) {
            uint8_t* ub = buf(s - 1);
            __syncthreads();                            // 모든 워프의 C(s-1)·A(s+1) 끝 (버퍼·sM/sL·qh 안전)
            if (needOut) output(cC, ub);
            if (needQ) prep_q(cN, ub);
        }
        // 커서 이동
        cC = cB;
        cB = cA;
        if (s + 1 < end) cA = cN;                       // (s+2 < end 일 때만 cN 이 다음 타일)
    }
    cp_async_wait<0>();
}

#define ARGS                                                                                                       \
    const __nv_bfloat16 *q, long long q_s0, long long q_s1, __nv_bfloat16 *out, long long o_s0, long long o_s1,   \
        const uint8_t *kv, long long s_blk, long long s_tok, long long s_head, const int *bt, long long bt_s,      \
        const int *seq_lens, const int *cu_q, int nseq, int nkv, int window, float scale, const float *signs,      \
        int fused, float *part, int *cnt, int minp
#define PASS q, q_s0, q_s1, out, o_s0, o_s1, kv, s_blk, s_tok, s_head, bt, bt_s, seq_lens, cu_q, nseq, nkv, window, \
             scale, signs, fused, part, cnt, minp

// 이름: attn_d<HD>_r<R>.  <이름>_smem = 동적 공유 메모리 바이트, <이름>_cfg = {NW, TK, NST}
#define DEF(NAME, HD, QPKV, R, NW, TK, NST, MINB)                                                                  \
    extern "C" __global__ void __launch_bounds__(NW * 32, MINB) NAME(ARGS) {                                       \
        attn_body<HD, QPKV, R, NW, TK, NST>(PASS);                                                                 \
    }                                                                                                              \
    extern "C" __device__ int NAME##_smem = Lay<HD, R, NW, TK, NST>::BYTES;                                        \
    extern "C" __device__ int NAME##_cfg[3] = {NW, TK, NST};

#ifndef S_TK
#define S_TK 32
#endif
#ifndef S_NST
#define S_NST 3
#endif
#ifndef S_MINB
#define S_MINB 3
#endif
#ifndef S_NW
#define S_NW 4
#endif
#ifndef G_TK
#define G_TK 32
#endif
#ifndef G_NST
#define G_NST 3
#endif

// sliding 층: HD 256, q 헤드 32 / KV 헤드 16 → QPKV 2, 쿼리 4 토큰 × 2 = 8 행
DEF(attn_d256_r8, 256, 2, 8, S_NW, S_TK, S_NST, S_MINB)
// global 층: HD 512, KV 헤드 4 → QPKV 8. 행 = 토큰 × 8 (1 토큰 = 8, 2 = 16, 3·4 = 32)
DEF(attn_d512_r8, 512, 8, 8, 8, G_TK, G_NST, 1)
DEF(attn_d512_r16, 512, 8, 16, 8, G_TK, G_NST, 1)
DEF(attn_d512_r32, 512, 8, 32, 8, G_TK, G_NST, 1)

// 프리필·섞인 단계: <이름>_smem, <이름>_cfg = {NW, TK, NST, R}
#ifndef PF_NST
#define PF_NST 3
#endif
#define DEF_PF(NAME, HD, QPKV, NST)                                                                                \
    extern "C" __global__ void __launch_bounds__(256, 1) NAME(ARGS, int qmin) {                                    \
        pf_body<HD, QPKV, NST>(PASS, qmin);                                                                        \
    }                                                                                                              \
    extern "C" __device__ int NAME##_smem = PfLay<HD, QPKV, NST>::BYTES;                                           \
    extern "C" __device__ int NAME##_cfg[4] = {8, 32, NST, PfLay<HD, QPKV, NST>::R};                               \
    extern "C" __device__ int NAME##_pair = PF_PAIR;
DEF_PF(attn_pf_d256, 256, 2, PF_NST)
DEF_PF(attn_pf_d512, 512, 8, PF_NST)

// 생성 단계 global 4 토큰 파이프라인판 (attn_d512_r32 와 같은 결과 형식·같은 인자)
#define DEF_P(NAME, HD, QPKV, R, NW, MINB)                                                                             extern "C" __global__ void __launch_bounds__(NW * 32, MINB) NAME(ARGS) { dp_body<HD, QPKV, R, NW>(PASS); }          extern "C" __device__ int NAME##_smem = DP<HD, QPKV, R, NW>::BYTES;                                                extern "C" __device__ int NAME##_cfg[3] = {NW, 32, 4};
DEF_P(attn_d512_r32p, 512, 8, 32, 8, 1)
// sliding 생성 (4 토큰 × 2 헤드), 추측 단계 global (1 토큰 × 8 헤드) 파이프라인판
DEF_P(attn_d256_r8p, 256, 2, 8, 4, 2)
DEF_P(attn_d512_r8p, 512, 8, 8, 8, 1)
