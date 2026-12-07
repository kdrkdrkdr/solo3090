// int8 mma (m16n8k32) 최대 처리량 측정: 워프마다 독립 누적 CH 개를 ITER 번 돌림
#include <stdint.h>
template <int CH>
__device__ void body(int* out, int iters) {
    int c[CH][4] = {};
    uint32_t a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int k = 0; k < CH; k++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+r"(c[k][0]), "+r"(c[k][1]), "+r"(c[k][2]), "+r"(c[k][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    int s = 0;
#pragma unroll
    for (int k = 0; k < CH; k++) s += c[k][0] + c[k][1] + c[k][2] + c[k][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
extern "C" __global__ void imma8(int* out, int iters) { body<8>(out, iters); }
extern "C" __global__ void imma16(int* out, int iters) { body<16>(out, iters); }
