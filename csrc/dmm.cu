// 추측 모델용 bf16 행렬곱, 행 16 개 이하:  out (M, N) = x (M, K) · W (N, K)^T   (M <= 16, 가중치는 체크포인트 모양 그대로).
//
// 행이 16 뿐이라 계산은 거의 없고 시간은 가중치 (N·K·2 바이트) 를 DRAM 에서 읽는 데 든다 → 읽기를 SM 82 개에 고르게 나누는 것이 전부.
//   단위 = 출력 128 행 (묶음) × k 32 개 = 가중치 8 KB. 단위를 (묶음, k) 순서로 한 줄로 세워 블록 G 개에 같은 개수씩 준다 (stream-K).
//   블록 = 8 워프, 워프 하나가 출력 16 행 (n8 타일 2 개): 텐서코어 mma m16n8k16 의 A = x (행 16 × k 16), B = W (k 16 × 출력 8).
//   x 는 블록이 맡은 k 구간만 공유 메모리에 미리 올림 (L2 에서, 가중치 바이트의 1/8), W 는 레지스터로 세 단위 앞서 읽음.
//   k 순서: 내적은 k 순서와 무관하므로 스레드 (g = lane/4, t = lane%4) 가 32 k 조각의 [8t, 8t+8) 을 A·B 에서 같은 자리로 읽는다
//           → 16 바이트 읽기 하나가 mma 2 개 분량, 재배치 없음 (csrc/lmhead.cu 와 같은 방법).
// 누적: 한 묶음의 K 를 여러 블록이 나눠 맡으므로 커널 둘로 나눔.
//   dmm_stream  블록마다 텐서코어 fp32 부분합을 작업 버퍼 part[블록][0|1][묶음 안 행 128][행 16] 에 그냥 씀 (블록은 묶음 2 개까지 걸침)
//   dmm_reduce  출력 원소마다 그 묶음을 맡은 블록들의 부분합을 블록 번호 순서로 (= k 순서, 항상 같은 순서) double 로 더해
//               fp32 → bf16 으로 한 번 반올림
//   (부분합을 double atomicAdd 로 모으고 마지막 블록이 마무리하는 커널 하나짜리는 읽기 24.6 µs 뒤에 마무리만 12 µs 가 붙어 더 느렸음)
#include <stdint.h>

#define NB 128               // 묶음 = 출력 행 수
#define WB 8                 // 블록의 워프 수
#define NT 2                 // 워프당 n8 타일
#define THREADS (WB * 32)
#define KU 32                // 단위의 k 수
#if defined(LA2)             // W 를 몇 단위 앞서 읽나 (실험용 빌드: -DLA2, -DLA5)
#define LA 2
#elif defined(LA5)
#define LA 5
#else
#define LA 3
#endif

__device__ __forceinline__ void mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t f2bf(float f) {          // fp32 → bf16 비트 (가장 가까운 짝수로)
    uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// grid = G 블록 × 256 스레드, 공유 메모리 = ceil(단위 수 / G) · 1024 바이트. 조건: 단위 수 >= G, 묶음 수 <= G (블록이 묶음 2 개까지만 걸침).
extern "C" __global__ void __launch_bounds__(THREADS) dmm_stream(
    const uint4* __restrict__ x, const uint4* __restrict__ W, float* __restrict__ part, int M, int N, int K) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int cpg = K / KU;                                  // 묶음 하나의 단위 수
    const long long U = (long long)(N / NB) * cpg;
    const int u0 = (int)(U * blockIdx.x / gridDim.x), u1 = (int)(U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    const int grp0 = u0 / cpg, c0 = u0 % cpg;
    const int k8 = K / 8;
    const int wrow = warp * (NT * 8) + g;                    // 묶음 안 이 스레드의 첫 타일 행
    int pg = grp0, pc = c0;                                  // 다음에 읽을 단위의 (묶음, k 조각)
    uint4 s[LA][NT];
#pragma unroll
    for (int a = 0; a < LA; a++) {                           // x 를 올리기 전에 W 읽기부터 걸어 둠
#pragma unroll
        for (int tl = 0; tl < NT; tl++) s[a][tl] = W[(size_t)(pg * NB + wrow + tl * 8) * k8 + pc * 4 + t];
        if (a + 1 < nu) {
            pc++;
            if (pc == cpg) { pc = 0; pg++; }
        }
    }
    // 이 블록이 쓸 x 조각을 공유 메모리에: [단위][절반 h][lane] 16 B = x[g + 8h][32c + 8t ..] (행 >= M 은 0)
    uint4* xs = reinterpret_cast<uint4*>(smem);
    for (int e = tid; e < nu * 64; e += THREADS) {
        const int j = e >> 6, h = (e >> 5) & 1, l = e & 31;
        const int row = (l >> 2) + 8 * h, c = (c0 + j) % cpg;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < M) v = x[(size_t)row * k8 + c * 4 + (l & 3)];
        xs[e] = v;
    }
    __syncthreads();
    float acc[NT][4];
#pragma unroll
    for (int tl = 0; tl < NT; tl++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[tl][i] = 0.f;
    int c = c0;
    float* pslot = part + (size_t)blockIdx.x * (2 * NB * 16);
    for (int j = 0; j < nu; j++) {
        uint4 sn[NT];                                        // 단위 j + LA (끝을 넘으면 마지막 단위를 다시 — L1 에 있음)
#pragma unroll
        for (int tl = 0; tl < NT; tl++) sn[tl] = W[(size_t)(pg * NB + wrow + tl * 8) * k8 + pc * 4 + t];
        if (j + LA + 1 < nu) {
            pc++;
            if (pc == cpg) { pc = 0; pg++; }
        }
        const uint4 X0 = xs[j * 64 + lane], X1 = xs[j * 64 + 32 + lane];
#pragma unroll
        for (int tl = 0; tl < NT; tl++) {
            mma_bf16(acc[tl], X0.x, X1.x, X0.y, X1.y, s[0][tl].x, s[0][tl].y);
            mma_bf16(acc[tl], X0.z, X1.z, X0.w, X1.w, s[0][tl].z, s[0][tl].w);
#pragma unroll
            for (int a = 0; a + 1 < LA; a++) s[a][tl] = s[a + 1][tl];
            s[LA - 1][tl] = sn[tl];
        }
        c++;
        if (c == cpg || j == nu - 1) {
            // 묶음의 끝 (또는 이 블록 몫의 끝): 부분합을 이 블록의 칸에. C 조각: (행 g, 열 2t·2t+1), (행 g+8, 열 2t·2t+1)
#pragma unroll
            for (int tl = 0; tl < NT; tl++) {
                float* p = pslot + (size_t)(warp * (NT * 8) + tl * 8 + 2 * t) * 16;
                if (g < M) {
                    p[g] = acc[tl][0];
                    p[16 + g] = acc[tl][1];
                }
                if (g + 8 < M) {
                    p[g + 8] = acc[tl][2];
                    p[16 + g + 8] = acc[tl][3];
                }
#pragma unroll
                for (int i = 0; i < 4; i++) acc[tl][i] = 0.f;
            }
            pslot += NB * 16;                                // 다음 묶음은 둘째 칸
            c = 0;
        }
    }
}

// 스레드 = (출력 n, 행 4 개): grid = ceil(N · 4 / 64) 블록 × 64 (작은 블록 여러 개로 SM 에 퍼지게). G = dmm_stream 의 블록 수.
extern "C" __global__ void dmm_reduce(const float4* __restrict__ part, uint16_t* __restrict__ out, int M, int N, int K, int G) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = e >> 2, m0 = (e & 3) * 4;
    if (n >= N || m0 >= M) return;
    const int cpg = K / KU, grp = n / NB, nl = n % NB;
    const long long U = (long long)(N / NB) * cpg;
    // 묶음의 단위 [grp·cpg, (grp+1)·cpg) 를 맡은 블록들: 단위 u 를 가진 블록 = floor(((u + 1)·G - 1) / U)
    const long long ua = (long long)grp * cpg, ub = ua + cpg - 1;
    const int bl = (int)(((ua + 1) * G - 1) / U), bh = (int)(((ub + 1) * G - 1) / U);
    // 첫 블록만 앞 묶음에서 넘어온 것일 수 있음 (그러면 둘째 칸), 나머지는 이 묶음에서 시작하므로 첫째 칸
    const int slot0 = (U * bl / G) < ua ? 1 : 0;
    const float4* p = part + ((size_t)(bl * 2) * NB + nl) * 4 + (m0 >> 2);
    float4 v = p[slot0 * NB * 4];
    double s0 = v.x, s1 = v.y, s2 = v.z, s3 = v.w;
#pragma unroll 4
    for (int b = bl + 1; b <= bh; b++) {
        p += 2 * NB * 4;
        v = *p;
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
    out[(size_t)m0 * N + n] = (uint16_t)f2bf((float)s0);
    if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + n] = (uint16_t)f2bf((float)s1);
    if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + n] = (uint16_t)f2bf((float)s2);
    if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + n] = (uint16_t)f2bf((float)s3);
}
