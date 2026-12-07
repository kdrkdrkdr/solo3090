// int8 묶인 출력층 + softcap + argmax 를 하나로: 행 (토큰) 마다 argmax 토큰 번호만 냄 (logits 텐서를 쓰지 않음).
//
// 기준 경로 (vLLM gemma4.py _i8_logits_kernel → model.py logits_from_normed → argmax):
//   z[m, v] = bf16( (Σ_k x[m,k] · (u[v,k] - 128)) · s[v] )        x bf16, u = q+128 바이트, 누적 fp32
//   f = bf16(bf16(tanh(bf16(z · (1/c)))) · c)                       (torch bf16 연산: z / c 는 z * (1/c) 로 계산됨)
//   argmax(f) — 같은 값이면 작은 번호 (torch.argmax).
//
// 활성값 → int8 자리수 (prep 커널): 행마다 2 의 거듭제곱 S 를 골라 X = rint(x · 2^S) (|X| < 2^(7·ND-1)),
//   X = Σ_c d_c · 256^c, 아랫 자리 d_c 는 0..255 (u8, mma u8×u8), 윗 자리는 -128..127 (s8, mma u8×s8).
//   2 의 거듭제곱 배라 bf16 값 그대로: 행 최댓값의 2^-(8·ND-9) 배 이상인 원소는 X 가 정확
//   (ND=2: 2^-7, ND=3: 2^-15 배 이상), 더 작은 원소만 격자 2^-S (≈ 최댓값·2^-(8·ND-1)) 로 반올림.
//   → 가중치 바이트를 변환 없이 int8 텐서코어 (mma m16n8k32 u8×s8 → s32) 에 바로 넣음 (bf16 변환 명령이 병목이라서).
//   Σ_k u·d_c 는 정수로 정확, 128·Σ_k d_c 를 빼면 Σ_k q·d_c. 자리수 결과를 fp32 로 합쳐 × 2^-S × s[v] → bf16.
//
// k 순서: 내적은 k 순서와 무관하므로, 스레드 (g = lane/4, t = lane%4) 는 64 바이트 k 조각 중 [t·16, t·16+16) 을
//   A (가중치 행 g, g+8) 와 B (토큰 g 의 자리수) 모두에서 같은 위치로 읽음 → LDS.128 하나가 mma 2 개 분량, 재배치 없음.
//
// 구조: 블록 = 8·WM 워프 = 어휘 128·MT 행, 워프 = 어휘 16·MT 행 × 토큰 NT·8/WM 개. K 를 KC (64/128) 씩 STAGES 단
//   cp.async 파이프라인 (동적 공유 메모리는 128 B 정렬로 맞춤 — 안 맞추면 L2 섹터 읽기가 2 배). 조합은 lmhead_cfg.h.
// 마무리: 블록 안 토큰별 최대 → softcap 후 같은 값인 것 중 가장 작은 번호 → (값, ~번호) 64 비트 atomicMax.
//   마지막 블록이 토큰 번호 (int64) 를 쓰고 카운터를 0 으로 되돌림 (graph 재생 가능).
#include <cuda_bf16.h>
#include <stdint.h>

#define BV 128                   // 블록당 어휘 행
#define NTHR 256

#ifdef EXP_L2PF
#define CPA_PF ".L2::128B"
#else
#define CPA_PF ""
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global" CPA_PF " [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async16_ef(void* smem, const void* gmem, uint64_t pol) {   // L2 evict_first (한 번만 읽는 가중치)
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
#ifdef EXP_NOHINT
    asm volatile("cp.async.cg.shared.global" CPA_PF " [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint" CPA_PF " [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "l"(pol));
#endif
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// B 가 부호 있음 (윗 자리) / 없음 (아랫 자리, 0..255)

__device__ __forceinline__ void mma_u8x8(bool BSIGNED, int c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#ifdef EXP_NOMMA
    c[0] += a0 ^ b0; c[1] += a1 ^ b1; c[2] += a2; c[3] += a3;   // 실험: mma 대신 정수 연산
    return;
#endif
    if (BSIGNED)
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    else
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// 기준 경로의 softcap (bf16 연산 3 번). c <= 0 이면 softcap 없음.
__device__ __forceinline__ float softcap_bf16(float z, float c, float inv_c) {
    if (c <= 0.f) return z;
    float a = bf16r(z * inv_c);
    float t = bf16r(tanhf(a));
    return bf16r(t * c);
}

// 같은 값이면 작은 번호가 이기도록: 상위 32 = 순서 보존 float 비트, 하위 32 = ~번호
__device__ __forceinline__ unsigned ord_f(float f) {
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float unord_f(unsigned o) {          // ord_f 의 역
    return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}

// ---------------------------------------------------------------------------
// prep: x (M, K) bf16 → xd [ND][Mpad][K] int8, tsum [ND][Mpad] (= 128·Σ_k d_c), rs [Mpad] (= 2^-S), keys [Mpad] = 0.
// 블록 하나 = 행 하나 (Mpad 블록). 행 m >= M 은 0.
template <int ND>
__device__ void prep_body(const __nv_bfloat16* __restrict__ x, int ldx, int8_t* __restrict__ xd, int* __restrict__ tsum,
                          float* __restrict__ rs, unsigned long long* __restrict__ keys, int M, int Mpad, int K) {
    const int m = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[NTHR / 32];
    __shared__ int redi[ND][NTHR / 32];
    const bool live = m < M;
    const __nv_bfloat16* xr = x + (size_t)m * ldx;
    // 1) 행 최댓값
    float amax = 0.f;
    if (live)
        for (int k = tid * 8; k < K; k += NTHR * 8) {
            uint4 v = *reinterpret_cast<const uint4*>(xr + k);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 f = __bfloat1622float2(p[j]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((tid & 31) == 0) red[tid >> 5] = amax;
    __syncthreads();
    amax = 0.f;
#pragma unroll
    for (int w = 0; w < NTHR / 32; w++) amax = fmaxf(amax, red[w]);
    // 2) S: amax · 2^S < 2^(8·ND-1)  (amax < 2^E 인 가장 작은 E 를 frexp 로). bf16 이라 amax ≤ 2^E - 2^(E-8)
    //    → |X| ≤ 2^(8·ND-1) - 2^(8·ND-9), 윗 자리 floor(X / 256^(ND-1)) 는 [-128, 127]
    int E = 0;
    if (amax > 0.f) frexpf(amax, &E);            // amax = f · 2^E, 0.5 <= f < 1 → amax < 2^E
    const int S = (8 * ND - 1) - E;
    const float sc = ldexpf(1.f, S);
    // 3) 자리수
    int ts[ND];
#pragma unroll
    for (int c = 0; c < ND; c++) ts[c] = 0;
    for (int k = tid * 8; k < K; k += NTHR * 8) {
        float f[8];
        if (live) {
            uint4 v = *reinterpret_cast<const uint4*>(xr + k);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 q = __bfloat1622float2(p[j]);
                f[2 * j] = q.x;
                f[2 * j + 1] = q.y;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) f[j] = 0.f;
        }
        uint32_t out[ND][2];
#pragma unroll
        for (int c = 0; c < ND; c++) out[c][0] = out[c][1] = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int X = __float2int_rn(f[j] * sc);
#pragma unroll
            for (int c = 0; c < ND; c++) {
                int d;
                if (c < ND - 1) {
                    d = X & 255;              // 아랫 자리: 0..255 (부호 없음)
                    X >>= 8;                  // 산술 shift = floor
                } else {
                    d = X;                    // 윗 자리: -128..127
                }
                ts[c] += d;
                out[c][j >> 2] |= (uint32_t)(d & 0xff) << ((j & 3) * 8);
            }
        }
#pragma unroll
        for (int c = 0; c < ND; c++)
            *reinterpret_cast<uint2*>(xd + ((size_t)c * Mpad + m) * K + k) = make_uint2(out[c][0], out[c][1]);
    }
#pragma unroll
    for (int c = 0; c < ND; c++) {
        int v = ts[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((tid & 31) == 0) redi[c][tid >> 5] = v;
    }
    __syncthreads();
    if (tid < ND) {
        int v = 0;
#pragma unroll
        for (int w = 0; w < NTHR / 32; w++) v += redi[tid][w];
        tsum[tid * Mpad + m] = 128 * v;
    }
    if (tid == 0) {
        rs[m] = live ? ldexpf(1.f, -S) : 0.f;
        keys[m] = 0ull;
    }
}

// ---------------------------------------------------------------------------
// 본 커널. grid = N / (128·MT).
//   xd [ND][Mpad][K] s8, tsum [ND][Mpad], rs [Mpad], w (N, K) u8 (= q+128), ws (N) bf16,
//   mask: 어휘 비트맵 (u32, 1 = 제외) 또는 nullptr, keys [Mpad] u64 (prep 이 0 으로), counter u32 (처음 0), out [M] int64.
//   pairs [Mpad] u64 (처음 0, 마지막 블록이 0 으로 되돌림) + margin [M] f32: 1·2 위 logit (softcap 전, bf16 값) 의 차. pairs = nullptr 이면 안 냄.
// 공유 메모리 행 안 16 B 조각 위치: KC=128 이면 홀수 행은 조각 번호 ^ 4 (LDS.128 8 스레드 = 행 2 개 × 64 B 가 뱅크 충돌 없게)
template <int KC>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * KC + ((KC == 128 ? (chunk ^ ((row & 1) << 2)) : chunk) << 4);
}

// MT = 워프당 어휘 m 타일 (16 행) 수, WM = 토큰을 나눠 맡는 워프 무리 수.
// 블록 = 256·WM 스레드, 어휘 BVb = 128·MT 행. 워프 (어휘 무리 vw = 0..7, 토큰 무리 wm) = 어휘 16·MT 행 × 토큰 NTW·8 개.
template <int NT, int ND, int STAGES, int KC, int MT, int WM>
__device__ __forceinline__ void lmhead_body(const int8_t* __restrict__ xd, const int* __restrict__ tsum,
                                            const float* __restrict__ rs, const uint8_t* __restrict__ w,
                                            const __nv_bfloat16* __restrict__ wscale, const unsigned* __restrict__ mask,
                                            unsigned long long* keys, unsigned* counter, long long* out, int M, int K,
                                            float softcap, unsigned long long* pairs, float* margin) {
    constexpr int MP = NT * 8;
    constexpr int THR = NTHR * WM;
    constexpr int NTW = NT / WM;
    static_assert(NT % WM == 0, "NT % WM");
    constexpr int BVb = BV * MT;
    constexpr int W_BYTES = BVb * KC;
    constexpr int CPR = KC / 16;                     // 행당 16 B 조각 수
    constexpr int X_BYTES = ND * MP * KC;
    constexpr int ST_BYTES = W_BYTES + X_BYTES;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    // 동적 공유 메모리는 정적 배열 뒤에 오므로 128 B 정렬이 아님 → 직접 맞춤 (LDGSTS 목적지가 128 B 정렬이 아니면
    // 요청이 잘게 쪼개져 L2 섹터 읽기가 2 배가 됨, ncu 로 확인). 호스트는 128 B 더 잡음.
    uint8_t* smem = smem_raw + ((128u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 127u)) & 127u);
    __shared__ float red_f[8][MP];
    __shared__ int red_i[8][MP];
    __shared__ float s_fmax[MP], s_low[MP];
    __shared__ float red_f2[8][MP], s_m1[MP], s_m2[MP];         // 토큰별 둘째로 큰 값 (1·2 위 차 = 추측 확신도용)
    __shared__ int s_last;

    const int tid = threadIdx.x, lane = tid & 31, vw = (tid >> 5) & 7, wm = tid >> 8;
    const int g = lane >> 2, t = lane & 3;
    const int v0 = blockIdx.x * BVb;
    const int nk = K / KC;

    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));

    const uint8_t* wblk = w + (size_t)v0 * K;
    auto load_stage = [&](int ks, int slot) {
        uint8_t* st = smem + slot * ST_BYTES;
        // 가중치: BVb 행 × KC B (CPR 스레드가 한 행의 KC B 연속)
#pragma unroll
        for (int i = 0; i < W_BYTES / 16 / THR; i++) {
            int q = tid + i * THR;
            int row = q / CPR, part = q % CPR;
#ifdef EXP_NOLOAD
            cp_async16_ef(st + swz<KC>(row, part), wblk + (size_t)row * K + part * 16, pol);   // 실험: 같은 곳만 (L2)
#else
            cp_async16_ef(st + swz<KC>(row, part), wblk + (size_t)row * K + ks * KC + part * 16, pol);
#endif
        }
        // 자리수: ND × MP 행 × KC B
        uint8_t* xs = st + W_BYTES;
        constexpr int XCH = X_BYTES / 16;
#pragma unroll
        for (int i = 0; i < (XCH + THR - 1) / THR; i++) {
            int q = tid + i * THR;
            if (XCH % THR == 0 || q < XCH) {
                int row = q / CPR, part = q % CPR;       // row = c·MP + n
                cp_async16(xs + swz<KC>(row, part), xd + (size_t)row * K + ks * KC + part * 16);
            }
        }
    };

    int acc[MT][NTW][ND][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int n = 0; n < NTW; n++)
#pragma unroll
            for (int c = 0; c < ND; c++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[a][n][c][i] = 0;

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < nk) load_stage(s, s);
        cp_async_commit();
    }

    for (int ks = 0; ks < nk; ks++) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            int kn = ks + STAGES - 1;
            if (kn < nk) load_stage(kn, kn % STAGES);
            cp_async_commit();
        }
        const uint8_t* st = smem + (ks % STAGES) * ST_BYTES;
        const uint8_t* xs = st + W_BYTES;
#pragma unroll
        for (int h = 0; h < KC / 64; h++) {              // 64 B 반 조각: 스레드 t 는 조각 h·4 + t
            uint4 ag[MT], ah[MT];
#pragma unroll
            for (int a = 0; a < MT; a++) {
                ag[a] = *reinterpret_cast<const uint4*>(st + swz<KC>((vw * MT + a) * 16 + g, h * 4 + t));
                ah[a] = *reinterpret_cast<const uint4*>(st + swz<KC>((vw * MT + a) * 16 + g + 8, h * 4 + t));
            }
            // 같은 누적기에 mma 2 개를 연달아 걸지 않도록: (a, c) 앞 반 전부 → 뒤 반 전부
#pragma unroll
            for (int n = 0; n < NTW; n++) {
                uint4 b[ND];
#pragma unroll
                for (int c = 0; c < ND; c++) {
                    b[c] = *reinterpret_cast<const uint4*>(xs + swz<KC>(c * MP + (wm * NTW + n) * 8 + g, h * 4 + t));
#pragma unroll
                    for (int a = 0; a < MT; a++)
                        mma_u8x8(c == ND - 1, acc[a][n][c], ag[a].x, ah[a].x, ag[a].y, ah[a].y, b[c].x, b[c].y);
                }
#pragma unroll
                for (int c = 0; c < ND; c++)
#pragma unroll
                    for (int a = 0; a < MT; a++)
                        mma_u8x8(c == ND - 1, acc[a][n][c], ag[a].z, ah[a].z, ag[a].w, ah[a].w, b[c].z, b[c].w);
            }
        }
    }
    cp_async_wait<0>();

    // ---- 마무리: 값 r (기준 경로의 bf16 logits, softcap 전). 스레드 = 어휘 2·MT 행 × 토큰 2·NTW 개 ----
    const float inv_c = softcap > 0.f ? 1.0f / softcap : 0.f;
    float r[MT][NTW][4];
    int vr[MT][2];
#pragma unroll
    for (int a = 0; a < MT; a++) {
        vr[a][0] = v0 + (vw * MT + a) * 16 + g;
        vr[a][1] = vr[a][0] + 8;
        float sc[2];
        bool ok[2];
#pragma unroll
        for (int e = 0; e < 2; e++) {
            sc[e] = __bfloat162float(wscale[vr[a][e]]);
            ok[e] = mask ? !((mask[vr[a][e] >> 5] >> (vr[a][e] & 31)) & 1u) : true;
        }
#pragma unroll
        for (int n = 0; n < NTW; n++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int col = (wm * NTW + n) * 8 + 2 * t + (i & 1);
                float v;
                if (ND == 3) {
                    v = fmaf((float)(acc[a][n][2][i] - tsum[2 * MP + col]), 65536.f,
                             fmaf((float)(acc[a][n][1][i] - tsum[MP + col]), 256.f,
                                  (float)(acc[a][n][0][i] - tsum[col])));
                } else if (ND == 2) {
                    v = fmaf((float)(acc[a][n][1][i] - tsum[MP + col]), 256.f, (float)(acc[a][n][0][i] - tsum[col]));
                } else {
                    v = (float)(acc[a][n][0][i] - tsum[col]);
                }
                v *= rs[col];
                r[a][n][i] = ok[i >> 1] ? bf16r(v * sc[i >> 1]) : __int_as_float(0xff800000);
            }
        }
    }
    // 1) 블록 안 토큰별 최대 r
#pragma unroll
    for (int n = 0; n < NTW; n++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            // (m, m2) = 가장 큰 값, 둘째로 큰 값 (같은 값이 둘이면 m2 == m). 합치기: (max, max(min(두 최대), 두 둘째))
            float m = fmaxf(r[0][n][j], r[0][n][j + 2]);
            float m2 = fminf(r[0][n][j], r[0][n][j + 2]);
#pragma unroll
            for (int a = 1; a < MT; a++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float v = r[a][n][j + 2 * e];
                    m2 = fmaxf(m2, fminf(m, v));
                    m = fmaxf(m, v);
                }
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, o), om2 = __shfl_xor_sync(0xffffffffu, m2, o);
                m2 = fmaxf(fminf(m, om), fmaxf(m2, om2));
                m = fmaxf(m, om);
            }
            if (g == 0) {
                red_f[vw][(wm * NTW + n) * 8 + 2 * t + j] = m;
                red_f2[vw][(wm * NTW + n) * 8 + 2 * t + j] = m2;
            }
        }
    }
    __syncthreads();
    if (tid < MP) {
        float m = red_f[0][tid], m2 = red_f2[0][tid];
#pragma unroll
        for (int q = 1; q < 8; q++) {
            const float x = red_f[q][tid], x2 = red_f2[q][tid];
            m2 = fmaxf(fminf(m, x), fmaxf(m2, x2));
            m = fmaxf(m, x);
        }
        s_m1[tid] = m;
        s_m2[tid] = m2;
        const float fm = softcap_bf16(m, softcap, inv_c);
        // f(r) == fm 이려면 r >= low (bf16 반올림 4 번의 상대 오차 < 1% 라 2% 여유면 안전)
        float low = m;
        if (softcap > 0.f) {
            float gq = fm - 0.02f * fabsf(fm) - 1e-6f;
            float a = gq * inv_c;
            low = (a <= -1.f) ? __int_as_float(0xff800000) : softcap * atanhf(fminf(a, 0.99999f));
            low = fminf(low, m);
        }
        s_fmax[tid] = fm;
        s_low[tid] = low;
    }
    __syncthreads();
    // 2) softcap 후 같은 값 (= 블록 최대) 인 것 중 가장 작은 어휘 번호
#pragma unroll
    for (int n = 0; n < NTW; n++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int col = (wm * NTW + n) * 8 + 2 * t + j;
            const float fm = s_fmax[col], low = s_low[col];
            int best = 0x7fffffff;
#pragma unroll
            for (int a = 0; a < MT; a++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float v = r[a][n][j + 2 * e];
                    if (v >= low && softcap_bf16(v, softcap, inv_c) == fm) best = min(best, vr[a][e]);
                }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
            if (g == 0) red_i[vw][col] = best;
        }
    }
    __syncthreads();
    if (tid < M && tid < MP) {
        int b = red_i[0][tid];
#pragma unroll
        for (int q = 1; q < 8; q++) b = min(b, red_i[q][tid]);
        if (b != 0x7fffffff) {
            unsigned long long key = ((unsigned long long)ord_f(s_fmax[tid]) << 32) | (unsigned)(~(unsigned)b);
            atomicMax(keys + tid, key);
        }
        if (pairs) {
            // 전체 어휘의 (가장 큰 값, 둘째) 를 64 비트 하나에 (순서 보존 비트 32 + 32). 합치기는 순서와 무관 → 결과가 실행마다 같음
            const unsigned mh = ord_f(s_m1[tid]), ml = ord_f(s_m2[tid]);
            unsigned long long old = __ldcg(pairs + tid);
            while (true) {
                const unsigned oh = (unsigned)(old >> 32), ol = (unsigned)old;
                const unsigned nh = max(oh, mh), nl = max(min(oh, mh), max(ol, ml));
                const unsigned long long nw = ((unsigned long long)nh << 32) | nl;
                if (nw == old) break;
                const unsigned long long got = atomicCAS(pairs + tid, old, nw);
                if (got == old) break;
                old = got;
            }
        }
    }
    // 3) 마지막 블록: 번호를 쓰고 카운터를 되돌림
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(counter, 1u) == gridDim.x - 1);
    __syncthreads();
    if (s_last) {
        __threadfence();
        if (tid < M && tid < MP) {
            unsigned long long key = __ldcg(keys + tid);
            out[tid] = (long long)(~(unsigned)(key & 0xffffffffull));
            if (pairs) {                                        // 1·2 위 logit 차 (둘째가 없으면 +inf), 다음 호출을 위해 0 으로
                const unsigned long long pr = __ldcg(pairs + tid);
                margin[tid] = unord_f((unsigned)(pr >> 32)) - unord_f((unsigned)pr);
                pairs[tid] = 0ull;
            }
        }
        if (tid == 0) *counter = 0u;
    }
}

#define DEF_PREP(ND)                                                                                              \
    extern "C" __global__ void __launch_bounds__(NTHR) lmhead_prep_d##ND(                                        \
        const __nv_bfloat16* x, int ldx, int8_t* xd, int* tsum, float* rs, unsigned long long* keys, int M,      \
        int Mpad, int K) {                                                                                         \
        prep_body<ND>(x, ldx, xd, tsum, rs, keys, M, Mpad, K);                                                    \
    }
DEF_PREP(2)
DEF_PREP(3)

#define DEF(NT, ND, ST, KC, MT, WM, MINB)                                                                         \
    extern "C" __global__ void __launch_bounds__(NTHR * WM, MINB) lmhead_nt##NT##_d##ND(                         \
        const int8_t* xd, const int* tsum, const float* rs, const uint8_t* w, const __nv_bfloat16* ws,           \
        const unsigned* mask, unsigned long long* keys, unsigned* counter, long long* out, int M, int K,          \
        float softcap, unsigned long long* pairs, float* margin) {                                                 \
        lmhead_body<NT, ND, ST, KC, MT, WM>(xd, tsum, rs, w, ws, mask, keys, counter, out, M, K, softcap, pairs,  \
                                            margin);                                                               \
    }
// 커널 목록 (단 수·KC·MT·WM) 은 lmhead_cfg.h. lmhead.py 가 같은 파일을 읽어 공유 메모리·블록·grid 크기를 정함.
#include "lmhead_cfg.h"
