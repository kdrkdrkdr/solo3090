// 메모리 접근 없이 W4A8 안쪽 루프의 명령 구성만 돌려 텐서코어 처리량을 잼 (원인 분리용).
//   v0: IMMA 만                         v1: IMMA 1 + IMAD 4 (스케일 곱, LAG 6)
//   v2: v1 + int4 풀기 (타일 4 개당 1 번)   v3: v2 에서 IMAD 대신 IADD (곱 없이 더하기만)
#include <stdint.h>

__device__ __forceinline__ void mma_s8(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t m, uint32_t o) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(o));
    return r;
}

#define MT 4
#define NT 4
#define LAG 6

template <int V>
__device__ __forceinline__ void body(int* out, int iters) {
    int iacc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) iacc[a][t][j] = 0;
    uint32_t af[MT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int j = 0; j < 4; j++) af[a][j] = threadIdx.x * (2654435761u + a * 97 + j * 13);
    uint32_t w = threadIdx.x * 40503u + blockIdx.x;
    int sc0 = (threadIdx.x & 255) + 1, sc1 = (threadIdx.x & 127) + 3;
    for (int it = 0; it < iters; it++) {
        uint32_t b0[NT], b1[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (V >= 2) {
                const uint32_t word = w + t * 0x9E3779B9u + it;
                b0[t] = (lop3_and_or(word, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                b1[t] = (lop3_and_or(word >> 4, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            } else {
                b0[t] = w + t;
                b1[t] = w ^ (t * 77);
            }
        }
        if (V == 0) {
#pragma unroll
            for (int p = 0; p < MT * NT; p++) mma_s8(iacc[p / NT][p % NT], af[p / NT], b0[p % NT], b1[p % NT]);
        } else {
            constexpr int P = MT * NT, R = LAG + 1;
            int cf[R][4];
#pragma unroll
            for (int p = 0; p < P + LAG; p++) {
                if (p < P) {
                    cf[p % R][0] = cf[p % R][1] = cf[p % R][2] = cf[p % R][3] = 0;
                    mma_s8(cf[p % R], af[p / NT], b0[p % NT], b1[p % NT]);
                }
                if (p >= LAG) {
                    const int q = p - LAG, a = q / NT, t = q % NT;
                    if (V == 3) {
                        iacc[a][t][0] += cf[q % R][0]; iacc[a][t][1] += cf[q % R][1];
                        iacc[a][t][2] += cf[q % R][2]; iacc[a][t][3] += cf[q % R][3];
                    } else {
                        iacc[a][t][0] += cf[q % R][0] * sc0; iacc[a][t][1] += cf[q % R][1] * sc1;
                        iacc[a][t][2] += cf[q % R][2] * sc0; iacc[a][t][3] += cf[q % R][3] * sc1;
                    }
                }
            }
        }
        sc0 += it & 1;      // 스케일을 상수로 접지 못하게
    }
    int s = 0;
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) s += iacc[a][t][j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
extern "C" __global__ void mix0(int* out, int iters) { body<0>(out, iters); }
extern "C" __global__ void mix1(int* out, int iters) { body<1>(out, iters); }
extern "C" __global__ void mix2(int* out, int iters) { body<2>(out, iters); }
extern "C" __global__ void mix3(int* out, int iters) { body<3>(out, iters); }
