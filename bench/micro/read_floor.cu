// 메모리 읽기만 하는 커널 (지속 부하에서 읽기 하한 측정용).
//   rd_ldg : 스레드마다 ld.global 16 B 를 UNR 개씩 겹쳐 읽어 xor (공유 메모리 안 씀)
//   rd_cpa : cp.async 로 공유 메모리 3 단에 올리기만 함 (W4A8 커널의 적재 구조와 같음, 단위 16 KB)
#include <stdint.h>
#define UNR 8
extern "C" __global__ void rd_ldg(const uint4* src, unsigned* out, long long n16) {     // n16 = 16 B 조각 수
    const long long per = n16 / gridDim.x;
    const uint4* p = src + per * blockIdx.x + threadIdx.x;
    const int iters = (int)(per / blockDim.x);
    unsigned acc = 0;
    int i = 0;
    for (; i + UNR <= iters; i += UNR) {
        uint4 v[UNR];
#pragma unroll
        for (int j = 0; j < UNR; j++) v[j] = __ldcg(p + (long long)(i + j) * blockDim.x);
#pragma unroll
        for (int j = 0; j < UNR; j++) acc ^= v[j].x ^ v[j].w;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = acc;
}
extern "C" __global__ void rd_cpa(const uint4* src, unsigned* out, long long n16) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int STAGE = 16384, ST = 3;
    const long long per = n16 / gridDim.x;
    const uint4* p = src + per * blockIdx.x + threadIdx.x;
    const int per_thr = STAGE / 16 / blockDim.x;                    // 단위당 스레드별 조각 수
    const int units = (int)(per / (STAGE / 16));
    unsigned acc = 0;
    for (int u = 0; u < units; u++) {
        if (u >= ST - 1) asm volatile("cp.async.wait_group 1;" ::);
        __syncthreads();
        unsigned d = (unsigned)__cvta_generic_to_shared(smem + (u % ST) * STAGE + threadIdx.x * 16);
        for (int j = 0; j < per_thr; j++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d + j * blockDim.x * 16), "l"(p + ((long long)u * per_thr + j) * blockDim.x));
        asm volatile("cp.async.commit_group;" ::);
        acc ^= *reinterpret_cast<unsigned*>(smem + ((u + 1) % ST) * STAGE + threadIdx.x * 16);
    }
    asm volatile("cp.async.wait_group 0;" ::);
    if (threadIdx.x == 0) out[blockIdx.x] = acc;
}
