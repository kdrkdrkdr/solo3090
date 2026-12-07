// W4A8 행렬곱 (행 M <= 128, 더 큰 M 은 파이썬에서 128 행씩): out[m, n] = a_scale[m] * sum_g s[g, n] * sum_{k in g} xq[m, k] * (w[n, k] - 8)
//
// 입력 (vLLM 경로와 같은 양자화):
//   xq      int8  [M, K]        토큰별 int8 활성값 (per_token_quant_int8_gs)
//   a_scale f32   [M]           토큰 스케일 (absmax/127 × 층 전역 스케일)
//   w       u32   [N/8][K/128][32][4]   int4 가중치 (0..15 = q+8), mma m16n8k32 의 B 조각 순서로 다시 묶음 (w4a8.repack)
//   s       int16 [K/32, N]     그룹 스케일 정수 (round(s / smax × 4096), Marlin act-int8 과 같은 값)
//
// 계산: 그룹(32) 마다 int8 mma → int32 부분합 × 정수 스케일 → 블록의 K 구간 전체를 int32 누적
//       (Marlin act-int8 과 같음: 정확한 정수 합. 넘침 조건도 vLLM 경로와 같음) → 출력 때 float. 마지막에 × a_scale → bf16.
// 구조: 블록 = 8 워프, K 를 KC=128 씩 (행·열 타일 크기는 아래 w4a8_body 설명).
//       가중치·활성값 조각을 cp.async 로 공유 메모리에 STAGES 단 미리 올림 (메모리 요청을 많이 걸어 두고 지연을 숨김).
// 작업 분배 (stream-K): (열 타일, K 조각) 단위 W 개를 블록 G 개 (SM 수) 에 연속 구간으로 똑같이 나눔.
//   타일을 혼자 다 맡은 블록은 바로 bf16 출력. 나뉜 타일은 첫 조각 블록이 나머지 fp32 조각을 깃발로 기다려 순서대로 더함 (결정적).
#include <cuda_bf16.h>
#include <stdint.h>

#define KC 128
#define SLABS (KC / 32)                 // 4
#ifndef WARPS
#define WARPS 8
#endif
#ifndef LAG
#define LAG 6                           // mma 결과를 몇 쌍 뒤에 쓰는지 (IMMA 지연 숨기기)
#endif
#define STAGES 3
#ifndef EXP_S13
#define EXP_S13 0
#endif
#ifndef EXP_NOA
#define EXP_NOA 0                       // 실험: 활성값을 처음 몇 단만 올림 (시간만 봄, 결과는 틀림)
#endif
#define A_STRIDE (KC + 16)              // 144 B: 행 8 개 × tig 4 개가 서로 다른 뱅크

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    int sz = valid ? 16 : 0;            // 0 이면 0 으로 채움
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma_s8(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// int4 단어 하나 (니블 슬롯 0,2,4,6 = b0 의 k 0..3, 슬롯 1,3,5,7 = b1 의 k 16..19) → int8 4 개씩 두 레지스터.
// 바이트마다 u (0..15) → u - 8: (u | 0x80) - 8 은 바이트 사이 빌림이 없고, ^ 0x80 으로 부호 있는 값이 됨.
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t m, uint32_t o) {   // (a & m) | o 를 명령 하나로
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(o));
    return r;
}
__device__ __forceinline__ void dequant(uint32_t w, uint32_t& b0, uint32_t& b1) {
    b0 = (lop3_and_or(w, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;
    b1 = (lop3_and_or(w >> 4, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

// A 조각 (16 행 × 32 바이트) 을 mma A 레지스터 4 개로: 행렬 0..3 = (행 0-7, 8-15) × (바이트 0-15, 16-31)
__device__ __forceinline__ void ldmatrix_x4(uint32_t a[4], const void* row_ptr) {
    unsigned p = (unsigned)__cvta_generic_to_shared(row_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(p));
}

// MT: 행 블록 (16 행) 수, NT: 워프당 n8 열 타일 수. 블록 = 워프 8 개 × 열 NT*8 → 열 BN = 64*NT.
//   M <= 64: (MT 1..4, NT 4) → 블록 64 행 × 256 열.  64 < M <= 128: (MT 5..8, NT 2) → 128 행 × 128 열
//   (워프 누적 레지스터 MT*NT*4 = 64 개로 같게 맞춤).
template <int MT, int NT>
__device__ __forceinline__ void w4a8_body(const int8_t* __restrict__ xq, const float* __restrict__ a_scale,
                                          const uint4* __restrict__ w, const int16_t* __restrict__ s,
                                          __nv_bfloat16* __restrict__ out, float* __restrict__ ws,
                                          unsigned* __restrict__ flags, int M, int N, int K, int pmax, int rt) {
    constexpr int BLOCK_N = WARPS * NT * 8;
    constexpr int B_STAGE_BYTES = WARPS * NT * 512;                 // 타일당 k128 = 512 B
    constexpr int A_STAGE_BYTES = MT * 16 * A_STRIDE;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* Bs = smem;                                             // [STAGES][32 타일][32 lane][16 B]
    uint8_t* As = Bs + STAGES * B_STAGE_BYTES;                      // [STAGES][MT*16][A_STRIDE]
    uint8_t* Ss = As + STAGES * A_STAGE_BYTES;                  // [STAGES][SLABS][256] int16
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int kc = K / KC, K128 = K / 128;
    const int W = (N / BLOCK_N) * kc;                               // 작업 단위 = (열 타일, K 조각)
    // 행 타일 묶음 (M > 128): 블록 번호 = 묶음 b × rt + 행 타일 r. 같은 묶음의 블록 rt 개가 같은 (열 타일, K 조각) 을
    // 동시에 처리하므로 가중치는 DRAM 에서 한 번만 오고 나머지는 L2 에서 받음 (128 행씩 따로 부르면 DRAM 을 rt 번 읽음).
    const int r = blockIdx.x % rt, b = blockIdx.x / rt, G = gridDim.x / rt;
    if (b >= G) return;
    if (rt > 1) {
        constexpr int RM = MT * 16;                                 // 행 타일 크기
        xq += (size_t)r * RM * K;
        a_scale += r * RM;
        out += (size_t)r * RM * N;
        ws += (size_t)r * (N / BLOCK_N) * pmax * RM * BLOCK_N;
        flags += r * (N / BLOCK_N) * pmax;
        M = min(M - r * RM, RM);
    }
    const int u0 = (int)((long long)b * W / G), u1 = (int)((long long)(b + 1) * W / G);
    const int n_units = u1 - u0;

    int lT = u0 / kc, lc = u0 % kc;     // 올릴 다음 단위 (열 타일, K 조각) — load_stage 는 i 순서대로 불림
    int cT = lT, cc = lc;               // 계산할 다음 단위
    // 단위 i (= u0 + i) 를 단 st 에 올림: 가중치 8*NT 타일 × 512 B, 활성값 MT*16 행 × 128 B, 스케일 4 그룹 × BN 열.
    // 스레드별 주소 오프셋은 여기서 한 번만 계산하고, 단위마다 (열 타일 T, K 조각 c) 부분만 더함.
    constexpr int NTHR = WARPS * 32;
    constexpr int AV = MT * 16 * (KC / 16), AJ = (AV + NTHR - 1) / NTHR;   // 활성값 16 B 조각 수, 스레드당 개수
    const uint4* wB = w + (size_t)warp * K128 * 32 + lane;                // 가중치: 타일 warp + 8j, lane
    const size_t wJ = (size_t)WARPS * K128 * 32;
    const int8_t* aSrc[AJ];
    uint32_t aDst[AJ];
    bool aOk[AJ], aOn[AJ];
#pragma unroll
    for (int j = 0; j < AJ; j++) {
        const int v = threadIdx.x + j * NTHR, r = v / (KC / 16), col = (v % (KC / 16)) * 16;
        aOn[j] = v < AV;
        aOk[j] = r < M;
        aSrc[j] = xq + (size_t)(aOk[j] ? r : 0) * K + col;
        aDst[j] = r * A_STRIDE + col;
    }
    constexpr int SV = BLOCK_N / 8;                                     // 스케일 한 그룹 = 16 B 조각 SV 개
    const int16_t* sSrc = s + (size_t)(threadIdx.x / SV) * N + (threadIdx.x % SV) * 8;
    auto load_stage = [&](int st, int i) {
        if (i < n_units) {
            const int T = lT, c = lc;
            if (++lc == kc) { lc = 0; ++lT; }
            uint8_t* bs = Bs + st * B_STAGE_BYTES + threadIdx.x * 16;
            const uint4* pb = wB + ((size_t)T * WARPS * NT * K128 + c) * 32;
#pragma unroll
            for (int j = 0; j < WARPS * NT * 32 / NTHR; j++) cp_async16(bs + j * NTHR * 16, pb + j * wJ, true);
            uint8_t* as = As + st * A_STAGE_BYTES;
#pragma unroll
            for (int j = 0; j < AJ; j++)
                if (aOn[j] && (!EXP_NOA || i < STAGES)) cp_async16(as + aDst[j], aSrc[j] + c * KC, aOk[j]);
            if (threadIdx.x < SLABS * SV)
                cp_async16(Ss + st * SLABS * BLOCK_N * 2 + threadIdx.x * 16, sSrc + (size_t)c * SLABS * N + T * BLOCK_N, true);
        }
        cp_async_commit();
    };

    // int32 누적: 블록이 맡은 K 구간 전체를 int32 로 (vLLM Marlin act-int8 과 같은 방식), 출력 직전에 float
    int iacc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) iacc[a][t][j] = 0;

    // 슬랩 하나 (그룹 32) 계산: 가중치는 레지스터 bq 에서, 활성값·스케일은 공유 메모리 단 st 에서
    auto compute_slab = [&](const int sl, const uint4 (&bq)[NT], const int st) {
        const uint8_t* as = As + st * A_STAGE_BYTES;
        const int16_t* ss = reinterpret_cast<const int16_t*>(Ss + st * SLABS * BLOCK_N * 2);
        int sc[NT][2];                                              // 그룹 스케일 (열 2*tig, 2*tig+1)
#pragma unroll
        for (int t = 0; t < NT; t++) {
#if EXP_S13
            // 실험 (시간만 봄, 결과는 틀림): 스케일을 13 비트로 묶었을 때 푸는 비용 — 정렬된 단어 2 개 + funnel shift + 13 비트 자르기 2 번.
            // (n8 타일 하나 = 스케일 8 개 = 104 비트 = 13 바이트, 스레드의 쌍은 비트 26·tig 부터 26 비트)
            const int bit = (warp * NT + t) * 104 + tig * 26;
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(ss + sl * BLOCK_N) + (bit >> 5);
            const uint32_t pair = __funnelshift_r(sw[0], sw[1], bit & 31);
            sc[t][0] = (int)(pair & 0x1FFF);
            sc[t][1] = (int)((pair >> 13) & 0x1FFF);
#else
            const uint32_t pair = *reinterpret_cast<const uint32_t*>(ss + sl * BLOCK_N + (warp * NT + t) * 8 + tig * 2);
            sc[t][0] = (int)(int16_t)(pair & 0xFFFF);
            sc[t][1] = (int)(int16_t)(pair >> 16);
#endif
        }
        uint32_t b0[NT], b1[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const uint32_t word = (sl == 0) ? bq[t].x : (sl == 1) ? bq[t].y : (sl == 2) ? bq[t].z : bq[t].w;
            dequant(word, b0[t], b1[t]);
        }
        // mma 와 스케일 곱을 겹침: 쌍 p (= 행 블록 a, 열 타일 t) 의 mma 를 걸고, LAG 쌍 전의 결과에 스케일을 곱해 누적
        // (한꺼번에 mma → 곱으로 나누면 텐서코어가 몰려 바쁘다 쉬다를 반복함)
        constexpr int P = MT * NT;
        constexpr int R = LAG + 1;
        int cf[R][4];
        uint32_t af[4];
#pragma unroll
        for (int p = 0; p < P + LAG; p++) {
            if (p < P) {
                const int a = p / NT, t = p % NT;
                if (t == 0) ldmatrix_x4(af, as + (a * 16 + (lane & 15)) * A_STRIDE + sl * 32 + (lane >> 4) * 16);
                cf[p % R][0] = cf[p % R][1] = cf[p % R][2] = cf[p % R][3] = 0;
                mma_s8(cf[p % R], af, b0[t], b1[t]);
            }
            if (p >= LAG) {
                const int q = p - LAG, a = q / NT, t = q % NT;
                iacc[a][t][0] += cf[q % R][0] * sc[t][0];
                iacc[a][t][1] += cf[q % R][1] * sc[t][1];
                iacc[a][t][2] += cf[q % R][2] * sc[t][0];
                iacc[a][t][3] += cf[q % R][3] * sc[t][1];
            }
        }
    };
    auto load_bq = [&](uint4 (&bq)[NT], const int st) {
        const uint8_t* bs = Bs + st * B_STAGE_BYTES;
#pragma unroll
        for (int t = 0; t < NT; t++) bq[t] = *reinterpret_cast<const uint4*>(bs + ((warp * NT + t) * 32 + lane) * 16);
    };

    // 파이프라인: 단위 i 의 슬랩 0..2 계산 → 단위 i+1 도착 대기 + 배리어 → 단위 i+2 를 비는 단 ((i-1)%3) 에 걸고,
    // 단위 i+1 가중치를 레지스터로 미리 읽음 → 단위 i 의 마지막 슬랩 계산 (그동안 읽기 지연이 숨음).
    // 배리어는 단위당 한 번: 그 시점에 모든 워프가 단위 i-1 을 다 읽었으므로 그 단을 덮어써도 됨.
#pragma unroll
    for (int st = 0; st < STAGES - 1; st++) load_stage(st, st);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    uint4 bq[NT], bq_next[NT];
    load_bq(bq, 0);

    for (int i = 0; i < n_units; i++) {
        const int st = i % STAGES;
#pragma unroll
        for (int sl = 0; sl < SLABS - 1; sl++) compute_slab(sl, bq, st);
        cp_async_wait<0>();
        __syncthreads();
        load_stage((i + STAGES - 1) % STAGES, i + STAGES - 1);
        if (i + 1 < n_units) load_bq(bq_next, (i + 1) % STAGES);
        compute_slab(SLABS - 1, bq, st);
#pragma unroll
        for (int t = 0; t < NT; t++) bq[t] = bq_next[t];
        // 열 타일이 끝났거나 내 몫이 끝나면 내보냄: 타일 전체가 내 것이면 바로 bf16, 아니면 조각 합을 작업 버퍼에
        const int T = cT, c = cc;
        if (++cc == kc) { cc = 0; ++cT; }
        const bool flush = (c == kc - 1) || (i == n_units - 1);
        if (flush) {
            float facc[MT][NT][4];
#pragma unroll
            for (int a = 0; a < MT; a++)
#pragma unroll
                for (int t = 0; t < NT; t++)
#pragma unroll
                    for (int j = 0; j < 4; j++) facc[a][t][j] = (float)iacc[a][t][j];
            // 타일 T 를 나눠 맡은 블록 bf..bl. 첫 조각 블록 (bf) 이 나머지 조각을 기다렸다가 순서대로 더해 bf16 으로 씀.
            // 나머지 조각 블록은 자기 몫을 작업 버퍼에 쓰고 깃발을 세움. bf 는 늘 더 큰 번호 블록만 기다리고,
            // 블록 수 = SM 수 (SM 당 1 개) 라 모두 동시에 올라가 있으므로 교착이 없음. 더하는 순서가 고정 → 결정적.
            const int bf = (int)(((long long)(T * kc + 1) * G - 1) / W);
            const int part = b - bf;
            if (part > 0) {
#pragma unroll
                for (int a = 0; a < MT; a++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int m = a * 16 + g + h * 8;
                        if (m < M) {
#pragma unroll
                            for (int t = 0; t < NT; t++) {
                                const int col = (warp * NT + t) * 8 + tig * 2;
                                __stcg(reinterpret_cast<float2*>(ws + (((size_t)T * pmax + part) * M + m) * BLOCK_N + col),
                                       make_float2(facc[a][t][h * 2], facc[a][t][h * 2 + 1]));
                            }
                        }
                    }
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0)
                    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(flags + T * pmax + part), "r"(1u) : "memory");
            } else {
                const int bl = (int)(((long long)(T * kc + kc) * G - 1) / W);
                if (bl > bf) {
                    if (threadIdx.x == 0) {
                        for (int p = 1; p <= bl - bf; p++) {
                            unsigned v;
                            do {
                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(flags + T * pmax + p) : "memory");
                            } while (v == 0);
                        }
                    }
                    __syncthreads();
                    for (int p = 1; p <= bl - bf; p++) {
#pragma unroll
                        for (int a = 0; a < MT; a++)
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const int m = a * 16 + g + h * 8;
                                if (m < M) {
#pragma unroll
                                    for (int t = 0; t < NT; t++) {
                                        const int col = (warp * NT + t) * 8 + tig * 2;
                                        const float2 v = __ldcg(reinterpret_cast<const float2*>(
                                            ws + (((size_t)T * pmax + p) * M + m) * BLOCK_N + col));
                                        facc[a][t][h * 2] += v.x;
                                        facc[a][t][h * 2 + 1] += v.y;
                                    }
                                }
                            }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0)
                        for (int p = 1; p <= bl - bf; p++) flags[T * pmax + p] = 0u;   // 다음 호출을 위해 되돌림
                }
#pragma unroll
                for (int a = 0; a < MT; a++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int m = a * 16 + g + h * 8;
                        if (m < M) {
                            const float as_ = a_scale[m];
#pragma unroll
                            for (int t = 0; t < NT; t++) {
                                const int col = (warp * NT + t) * 8 + tig * 2;
                                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)m * N + T * BLOCK_N + col) =
                                    __floats2bfloat162_rn(facc[a][t][h * 2] * as_, facc[a][t][h * 2 + 1] * as_);
                            }
                        }
                    }
            }
#pragma unroll
            for (int a = 0; a < MT; a++)
#pragma unroll
                for (int t = 0; t < NT; t++)
#pragma unroll
                    for (int j = 0; j < 4; j++) iacc[a][t][j] = 0;
        }
    }
    cp_async_wait<0>();
}

#define DEF(MT, NT)                                                                                              extern "C" __global__ void __launch_bounds__(WARPS * 32) w4a8_m##MT(                                             const int8_t* xq, const float* a_scale, const uint4* w, const int16_t* s, __nv_bfloat16* out,               float* ws, unsigned* flags, int M, int N, int K, int pmax, int rt) {                                                w4a8_body<MT, NT>(xq, a_scale, w, s, out, ws, flags, M, N, K, pmax, rt);                                   }
DEF(1, 4)
DEF(2, 4)
DEF(3, 4)
DEF(4, 4)
DEF(5, 2)
DEF(6, 2)
DEF(7, 2)
DEF(8, 2)
