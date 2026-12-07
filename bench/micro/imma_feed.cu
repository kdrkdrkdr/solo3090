// W4A8 안쪽 루프에 데이터 공급 요소를 하나씩 더해 텐서코어 처리량이 어디서 떨어지는지 봄 (원인 분리용).
// F 비트: 1 = A 를 ldmatrix 로 (슬랩마다 MT 번), 2 = 스케일·가중치를 공유 메모리에서 (LDS),
//         4 = 단위(4 슬랩)마다 __syncthreads, 8 = 단위마다 cp.async 로 다음 단 올림 + wait (원본은 작은 버퍼 → L2)
#include <stdint.h>
#define MT 4
#define NT 4
#define LAG 6
#define WARPS 8
#define KC 128
#define A_STRIDE 144
#define BLOCK_N 256
#define STAGES 3
#define B_STAGE (WARPS * NT * 512)
#define A_STAGE (MT * 16 * A_STRIDE)
#define S_STAGE (4 * BLOCK_N * 2)
#define STAGE (B_STAGE + A_STAGE + S_STAGE)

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
__device__ __forceinline__ void ldmatrix_x4(uint32_t a[4], const void* p_) {
    unsigned p = (unsigned)__cvta_generic_to_shared(p_);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(p));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

template <int F>
__device__ __forceinline__ void body(int* out, const uint8_t* src, int units) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tig = lane & 3;
    for (int i = threadIdx.x; i < STAGES * STAGE / 4; i += WARPS * 32) reinterpret_cast<uint32_t*>(smem)[i] = i * 2654435761u;
    __syncthreads();
    int iacc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) iacc[a][t][j] = 0;
    uint32_t afr[MT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int j = 0; j < 4; j++) afr[a][j] = threadIdx.x * (2654435761u + a * 97 + j * 13);
    for (int u = 0; u < units; u++) {
        const int st = u % STAGES;
        const uint8_t* bs = smem + st * STAGE;
        const uint8_t* as = bs + B_STAGE;
        const int16_t* ss = reinterpret_cast<const int16_t*>(as + A_STAGE);
        if (F & 4) __syncthreads();
        if (F & 8) {
            if (!(F & 16)) asm volatile("cp.async.wait_group 1;" ::);
            uint8_t* dst = smem + ((u + 2) % STAGES) * STAGE;
            const uint8_t* g = src + (size_t)blockIdx.x * 4096 + ((u * 7) & 15) * STAGE;      // L2 에 머무는 작은 범위
            const int nbytes = (F & 32) ? B_STAGE : STAGE;                                    // 32: 가중치 16 KB 만
            if (F & 64) {                                                                      // 64: 펼친 루프, 스레드당 고정 개수
                const uint8_t* gp = g + threadIdx.x * 16;
                uint8_t* dp = dst + threadIdx.x * 16;
#pragma unroll
                for (int j = 0; j < 4; j++) cp_async16(dp + j * 4096, gp + j * 4096);
                if (!(F & 32)) {
#pragma unroll
                    for (int j = 4; j < 6; j++) cp_async16(dp + j * 4096, gp + j * 4096);
                }
            } else {
                for (int v = threadIdx.x; v < nbytes / 16; v += WARPS * 32) cp_async16(dst + v * 16, g + v * 16);
            }
            asm volatile("cp.async.commit_group;" ::);
        }
        uint4 bq[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (F & 2) bq[t] = *reinterpret_cast<const uint4*>(bs + ((warp * NT + t) * 32 + lane) * 16);
            else { bq[t].x = u + t; bq[t].y = u * 3 + t; bq[t].z = u * 5 + t; bq[t].w = u * 7 + t; }
        }
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            int sc[NT][2];
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (F & 2) {
                    const uint32_t pair = *reinterpret_cast<const uint32_t*>(ss + sl * BLOCK_N + (warp * NT + t) * 8 + tig * 2);
                    sc[t][0] = (int)(int16_t)(pair & 0xFFFF);
                    sc[t][1] = (int)(int16_t)(pair >> 16);
                } else { sc[t][0] = (threadIdx.x & 255) + 1 + u; sc[t][1] = (threadIdx.x & 127) + 3 + t; }
            }
            uint32_t b0[NT], b1[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const uint32_t word = (sl == 0) ? bq[t].x : (sl == 1) ? bq[t].y : (sl == 2) ? bq[t].z : bq[t].w;
                b0[t] = (lop3_and_or(word, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                b1[t] = (lop3_and_or(word >> 4, 0x0F0F0F0Fu, 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            }
            constexpr int P = MT * NT, R = LAG + 1;
            int cf[R][4];
            uint32_t af[4];
#pragma unroll
            for (int p = 0; p < P + LAG; p++) {
                if (p < P) {
                    const int a = p / NT, t = p % NT;
                    if (t == 0) {
                        if (F & 1) ldmatrix_x4(af, as + (a * 16 + (lane & 15)) * A_STRIDE + sl * 32 + (lane >> 4) * 16);
                        else { af[0] = afr[a][0] + sl; af[1] = afr[a][1]; af[2] = afr[a][2]; af[3] = afr[a][3]; }
                    }
                    cf[p % R][0] = cf[p % R][1] = cf[p % R][2] = cf[p % R][3] = 0;
                    mma_s8(cf[p % R], af, b0[t], b1[t]);
                }
                if (p >= LAG) {
                    const int q = p - LAG, a = q / NT, t = q % NT;
                    iacc[a][t][0] += cf[q % R][0] * sc[t][0]; iacc[a][t][1] += cf[q % R][1] * sc[t][1];
                    iacc[a][t][2] += cf[q % R][2] * sc[t][0]; iacc[a][t][3] += cf[q % R][3] * sc[t][1];
                }
            }
        }
    }
    if (F & 8) asm volatile("cp.async.wait_group 0;\n" ::);
    int s = 0;
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) s += iacc[a][t][j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
#define DEF(F) extern "C" __global__ void __launch_bounds__(WARPS * 32) feed##F(int* out, const uint8_t* src, int units) { body<F>(out, src, units); }
DEF(0) DEF(1) DEF(2) DEF(3) DEF(4) DEF(7) DEF(15) DEF(111)
