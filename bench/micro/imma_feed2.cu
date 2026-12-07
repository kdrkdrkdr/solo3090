// 데이터 공급 방식 비교 (지속 부하용). 가중치·스케일은 DRAM 크기 버퍼를 순서대로 읽음 (실제와 같음), A 는 작은 버퍼 (L2).
//   feedA : 지금 구조 — 가중치·스케일·A 모두 cp.async 로 공유 메모리 3 단, LDS / ldmatrix 로 읽음
//   feedB : 가중치·스케일은 전역 메모리에서 레지스터로 바로 (ld.global, 한 단위 앞서), A 만 cp.async + ldmatrix
// MT/NT 는 컴파일 때 정함 (기본 4/4).
#include <stdint.h>
#ifndef MT
#define MT 4
#endif
#ifndef NT
#define NT 4
#endif
#define LAG 6
#define WARPS 8
#define A_STRIDE 144
#define BLOCK_N (WARPS * NT * 8)
#define STAGES 3
#define B_STAGE (WARPS * NT * 512)
#define A_STAGE (MT * 16 * A_STRIDE)
#define S_STAGE (4 * BLOCK_N * 2)

__device__ __forceinline__ void mma_s8(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t m, uint32_t o) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(o));
    return r;
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t a[4], const void* p_) {
    unsigned p = (unsigned)__cvta_generic_to_shared(p_);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(p));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}

// 슬랩 하나: b 단어·스케일 쌍은 레지스터로 받음
#define SLAB(sl, WORD, PAIR)                                                                                   \
    {                                                                                                          \
        int sc[NT][2];                                                                                         \
        uint32_t b0[NT], b1[NT];                                                                               \
        _Pragma("unroll") for (int t = 0; t < NT; t++) {                                                       \
            const uint32_t pair = PAIR, word = WORD;                                                           \
            sc[t][0] = (int)(pair & 0xFFFF);                                                                   \
            sc[t][1] = (int)(pair >> 16);                                                                      \
            b0[t] = (lop3_and_or(word, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;                 \
            b1[t] = (lop3_and_or(word >> 4, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;            \
        }                                                                                                      \
        constexpr int P = MT * NT, R = LAG + 1;                                                                \
        int cf[R][4];                                                                                          \
        uint32_t af[4];                                                                                        \
        _Pragma("unroll") for (int p = 0; p < P + LAG; p++) {                                                  \
            if (p < P) {                                                                                       \
                const int a = p / NT, t = p % NT;                                                              \
                if (t == 0) ldmatrix_x4(af, as + (a * 16 + (lane & 15)) * A_STRIDE + sl * 32 + (lane >> 4) * 16); \
                cf[p % R][0] = cf[p % R][1] = cf[p % R][2] = cf[p % R][3] = 0;                                 \
                mma_s8(cf[p % R], af, b0[t], b1[t]);                                                           \
            }                                                                                                  \
            if (p >= LAG) {                                                                                    \
                const int q = p - LAG, a = q / NT, t = q % NT;                                                 \
                iacc[a][t][0] += cf[q % R][0] * sc[t][0]; iacc[a][t][1] += cf[q % R][1] * sc[t][1];            \
                iacc[a][t][2] += cf[q % R][2] * sc[t][0]; iacc[a][t][3] += cf[q % R][3] * sc[t][1];            \
            }                                                                                                  \
        }                                                                                                      \
    }

#define COMP(v, sl) ((sl) == 0 ? (v).x : (sl) == 1 ? (v).y : (sl) == 2 ? (v).z : (v).w)

// src: 큰 버퍼 (블록마다 units × (B_STAGE + S_STAGE) 바이트 구간), asrc: 작은 버퍼
template <int DIRECT>
__device__ __forceinline__ void body(int* out, const uint8_t* src, const uint8_t* asrc, int units) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tig = lane & 3;
    constexpr int ST = DIRECT ? A_STAGE : (B_STAGE + A_STAGE + S_STAGE);
    for (int i = threadIdx.x; i < STAGES * ST / 4; i += WARPS * 32) reinterpret_cast<uint32_t*>(smem)[i] = i * 2654435761u;
    __syncthreads();
    int iacc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) iacc[a][t][j] = 0;
    const uint8_t* gw = src + (size_t)blockIdx.x * units * (B_STAGE + S_STAGE);         // 이 블록의 가중치·스케일 구간
    const uint8_t* ga = asrc + (size_t)blockIdx.x * 4096 + threadIdx.x * 16;
    // 가중치: 타일 (warp*NT+t), lane 의 16 B. 스케일: 타일·tig 의 16 B (슬랩 4 개의 쌍) — 단위 뒤쪽 S_STAGE 구간에 있다고 봄
    uint4 bq[NT], sq[NT], bqn[NT], sqn[NT], bqn2[NT], sqn2[NT];
    auto ldg_unit = [&](uint4 (&b)[NT], uint4 (&sv)[NT], int u) {
        const uint8_t* base = gw + (size_t)u * (B_STAGE + S_STAGE);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            b[t] = __ldcg(reinterpret_cast<const uint4*>(base + ((warp * NT + t) * 32 + lane) * 16));
            sv[t] = __ldcg(reinterpret_cast<const uint4*>(base + B_STAGE + ((warp * NT + t) * 4 + tig) * 16));
        }
    };
    if (DIRECT) { ldg_unit(bqn, sqn, 0); ldg_unit(bqn2, sqn2, 1); }
    for (int u = 0; u < units; u++) {
        const int st = u % STAGES;
        __syncthreads();
        asm volatile("cp.async.wait_group 1;" ::);
        uint8_t* dst = smem + ((u + 2) % STAGES) * ST + threadIdx.x * 16;
        const uint8_t* gau = ga + ((u * 7) & 15) * A_STAGE;
        if (DIRECT) {
#pragma unroll
            for (int j = 0; j < (A_STAGE + 4095) / 4096; j++)
                if (threadIdx.x * 16 + j * 4096 < A_STAGE) cp_async16(dst + j * 4096, gau + j * 4096);
        } else {
            const uint8_t* gwu = gw + (size_t)min(u + 2, units - 1) * (B_STAGE + S_STAGE) + threadIdx.x * 16;
#pragma unroll
            for (int j = 0; j < B_STAGE / 4096; j++) cp_async16(dst + j * 4096, gwu + j * 4096);                 // 가중치
            if (threadIdx.x * 16 < S_STAGE) cp_async16(dst + B_STAGE + A_STAGE, gwu + B_STAGE);                  // 스케일
#pragma unroll
            for (int j = 0; j < (A_STAGE + 4095) / 4096; j++)
                if (threadIdx.x * 16 + j * 4096 < A_STAGE) cp_async16(dst + B_STAGE + j * 4096, gau + j * 4096); // A
        }
        asm volatile("cp.async.commit_group;" ::);
        const uint8_t* stg = smem + st * ST;
        const uint8_t* as = DIRECT ? stg : stg + B_STAGE;
        if (DIRECT) {
#pragma unroll
            for (int t = 0; t < NT; t++) { bq[t] = bqn[t]; sq[t] = sqn[t]; bqn[t] = bqn2[t]; sqn[t] = sqn2[t]; }
            ldg_unit(bqn2, sqn2, min(u + 2, units - 1));                                // 두 단위 앞서 읽어 둠
        } else {
            const int16_t* ss = reinterpret_cast<const int16_t*>(stg + B_STAGE + A_STAGE);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                bq[t] = *reinterpret_cast<const uint4*>(stg + ((warp * NT + t) * 32 + lane) * 16);
                sq[t].x = *reinterpret_cast<const uint32_t*>(ss + 0 * BLOCK_N + (warp * NT + t) * 8 + tig * 2);
                sq[t].y = *reinterpret_cast<const uint32_t*>(ss + 1 * BLOCK_N + (warp * NT + t) * 8 + tig * 2);
                sq[t].z = *reinterpret_cast<const uint32_t*>(ss + 2 * BLOCK_N + (warp * NT + t) * 8 + tig * 2);
                sq[t].w = *reinterpret_cast<const uint32_t*>(ss + 3 * BLOCK_N + (warp * NT + t) * 8 + tig * 2);
            }
        }
#pragma unroll
        for (int sl = 0; sl < 4; sl++) SLAB(sl, COMP(bq[t], sl), COMP(sq[t], sl))
    }
    asm volatile("cp.async.wait_group 0;" ::);
    int s = 0;
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) s += iacc[a][t][j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
extern "C" __global__ void __launch_bounds__(WARPS * 32) feedA(int* out, const uint8_t* src, const uint8_t* asrc, int units) { body<0>(out, src, asrc, units); }
extern "C" __global__ void __launch_bounds__(WARPS * 32) feedB(int* out, const uint8_t* src, const uint8_t* asrc, int units) { body<1>(out, src, asrc, units); }
