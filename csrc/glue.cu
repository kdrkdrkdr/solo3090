// 층 사이 작은 연산 (glue) 을 합친 커널: 행렬곱 입력 하나를 커널 하나가 만든다 (int8 토큰별 양자화까지).
//
// 기준 경로 = vLLM inductor 생성 코드 (solo3090/vllm_glue/backbone/piece_01.py, 조각 i = 층 i-1 뒷부분 + 층 i 앞부분):
//   clone(ao) → quant → [o_proj] → (RMSNorm·잔차·RMSNorm) → quant → [gate_up] → GELU×up → hadacore(1024) → quant → [down]
//   → (RMSNorm·잔차·layer_scalar·RMSNorm) → quant → [qkv] → (제곱합 q/k, v norm) → (q/k norm·RoPE) → copy(ao)
//   = Triton 7 + 양자화 4 + hadacore 1 (행렬곱 4 개 사이). 여기서는 5 개:
//
//   glue_embed         (조각 0) 토큰 번호 → 임베딩 · normalizer  → 잔차 bf16, xq, a_scale            [층 0 qkv 입력]
//   glue_quant_j{2,4}  ao (T, 8192|16384) bf16                → xq int8, a_scale                 [o_proj 입력]
//   glue_pre_ff        o_out, 잔차                            → xq, a_scale, ss1 (o_out 제곱합)  [gate_up 입력]
//   glue_gelu_had      gate_up 출력 (T, 43008)                → xq (T, 21504), a_scale           [down 입력]
//   glue_post_ff       down 출력, o_out, 잔차, ss1            → 새 잔차 bf16, xq, a_scale        [qkv 입력]
//   glue_post_ff_final 〃 (마지막 조각)                        → 최종 norm 후 hidden bf16
//   glue_qkv_d{256,512} qkv 출력                              → q, k (norm·RoPE), v (norm) bf16  [KV 쓰기·어텐션 입력]
//   glue_qkv_kv_d{256,512} 〃 + KV 쓰기 (RHT + int4) 까지      → q bf16, KV 캐시 (k, v bf16 은 선택)
//
// 수치: 기준 경로와 같은 fp32 연산 순서, bf16 반올림도 기준 경로가 bf16 으로 저장하는 자리에서만 (round-to-nearest-even).
//   달라지는 곳은 (1) 제곱합의 더하는 순서 (fp32 끝자리), (2) Hadamard: hadacore 는 bf16 텐서코어 mma 를 여러 번 거치며
//   단계마다 bf16 으로 반올림하지만 여기서는 fp32 로 한 번에 합하고 마지막에 한 번만 반올림 (더 정확).
// 양자화 (vLLM _per_token_quant_int8_gs 와 같음): absmax = max(|x|, 1e-10), xq = round(x · (127 / absmax)) (0.5 는 바깥쪽으로),
//   a_scale = absmax / 127 · 전역 스케일.
//
// 배치: 행 (토큰) 마다 블록 하나, 행 안 원소는 스레드 레지스터에만 둔다 (공유 메모리는 블록 합·최댓값 모으기에만).
//   H = 5376 = 21 워프 × 32 lane × 8 원소, MLP 21504 = 21 워프 × (lane 32 × 레지스터 32 = Hadamard 블록 1024).
#include <stdint.h>

#define H 5376
#define HT 672                   // H / 8 = 21 워프
#define NWH 21
#define EPS 1e-6f

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
// fp32 → bf16 비트 (가장 가까운 짝수로). NaN 은 다루지 않음.
__device__ __forceinline__ uint32_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float bf16r(float f) { return bf2f(f2bf(f)); }

__device__ __forceinline__ void unpack8(const uint4 u, float* f) {
    f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xFFFF0000u);
    f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t q8(float x, float inv) { return (uint32_t)(int)roundf(x * inv) & 0xFFu; }

// 블록 합: 워프 합 → part[워프] → 배리어 → lane 이 part[lane] 을 읽어 다시 워프 합 (모든 스레드가 같은 값)
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* part) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    const int lane = threadIdx.x & 31;
    if (lane == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = lane < NW ? part[lane] : 0.f;
#pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    return s;
}
template <int NW>
__device__ __forceinline__ uint32_t block_max(uint32_t v, uint32_t* part) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, d));
    const int lane = threadIdx.x & 31;
    if (lane == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    uint32_t s = lane < NW ? part[lane] : 0u;
#pragma unroll
    for (int d = 16; d; d >>= 1) s = max(s, __shfl_xor_sync(0xffffffffu, s, d));
    return s;
}

// ---------------------------------------------------------------------------
// 1) bf16 행 → int8 (o_proj 입력 = 어텐션 출력). 블록 = 행, 512 스레드, 스레드당 uint4 NJ 개 (K = NJ · 4096).
//    absmax 는 bf16 비트의 정수 비교로 (부호 뺀 15 비트는 크기 순서와 같음).
#define QT 512
template <int NJ>
__device__ __forceinline__ void quant_body(const uint4* __restrict__ x, const float* __restrict__ gs,
                                           unsigned long long* __restrict__ xq, float* __restrict__ ascale) {
    __shared__ uint32_t part[32];
    const int t = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * (NJ * QT) + t;
    uint4 u[NJ];
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        u[j] = x[base + j * QT];
        m = max(m, max(max(u[j].x & 0x7FFFu, (u[j].x >> 16) & 0x7FFFu), max(u[j].y & 0x7FFFu, (u[j].y >> 16) & 0x7FFFu)));
        m = max(m, max(max(u[j].z & 0x7FFFu, (u[j].z >> 16) & 0x7FFFu), max(u[j].w & 0x7FFFu, (u[j].w >> 16) & 0x7FFFu)));
    }
    m = block_max<QT / 32>(m, part);
    const float amax = fmaxf(bf2f(m), 1e-10f);
    const float inv = 127.0f / amax;
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        float f[8];
        unpack8(u[j], f);
        const uint32_t lo = q8(f[0], inv) | (q8(f[1], inv) << 8) | (q8(f[2], inv) << 16) | (q8(f[3], inv) << 24);
        const uint32_t hi = q8(f[4], inv) | (q8(f[5], inv) << 8) | (q8(f[6], inv) << 16) | (q8(f[7], inv) << 24);
        xq[base + j * QT] = (unsigned long long)lo | ((unsigned long long)hi << 32);
    }
    if (t == 0) ascale[blockIdx.x] = amax / 127.0f * gs[0];
}
extern "C" __global__ void __launch_bounds__(QT) glue_quant_j2(const uint4* x, const float* gs, unsigned long long* xq,
                                                               float* ascale) { quant_body<2>(x, gs, xq, ascale); }
extern "C" __global__ void __launch_bounds__(QT) glue_quant_j4(const uint4* x, const float* gs, unsigned long long* xq,
                                                               float* ascale) { quant_body<4>(x, gs, xq, ascale); }

// ---------------------------------------------------------------------------
// 2) gate_up 입력: h1 = rms(o_out) · w_pa + 잔차 (fp32 그대로), y = bf16(rms(h1) · w_pf) → int8.
//    ss1 (o_out 제곱합) 은 glue_post_ff 가 h1 을 다시 만들 때 쓰도록 내보냄 (기준 경로도 같은 값을 넘김).
extern "C" __global__ void __launch_bounds__(HT) glue_pre_ff(
    const uint4* __restrict__ o_out, const uint4* __restrict__ res, const uint4* __restrict__ w_pa,
    const uint4* __restrict__ w_pf, const float* __restrict__ gs, unsigned long long* __restrict__ xq,
    float* __restrict__ ascale, float* __restrict__ ss1_out) {
    __shared__ float ps[2][32];
    __shared__ uint32_t pm[32];
    const int t = threadIdx.x, row = blockIdx.x;
    const size_t base = (size_t)row * HT + t;
    // 읽기는 모두 맨 앞에서 (배리어 뒤에 읽으면 메모리 지연이 세 번 차례로 쌓임)
    const uint4 u_o = o_out[base], u_r = res[base], u_wa = w_pa[t], u_wf = w_pf[t];
    const float g = gs[0];
    float a[8], r[8], w[8], h[8];
    unpack8(u_o, a);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += a[i] * a[i];
    const float ss1 = block_sum<NWH>(s, ps[0]);
    const float r1 = rsqrtf(ss1 / 5376.0f + EPS);
    unpack8(u_r, r);
    unpack8(u_wa, w);
    s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        h[i] = a[i] * r1 * w[i] + r[i];
        s += h[i] * h[i];
    }
    const float ss2 = block_sum<NWH>(s, ps[1]);
    const float r2 = rsqrtf(ss2 / 5376.0f + EPS);
    unpack8(u_wf, w);
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t b = f2bf(h[i] * r2 * w[i]);
        h[i] = bf2f(b);
        m = max(m, b & 0x7FFFu);
    }
    m = block_max<NWH>(m, pm);
    const float amax = fmaxf(bf2f(m), 1e-10f);
    const float inv = 127.0f / amax;
    const uint32_t lo = q8(h[0], inv) | (q8(h[1], inv) << 8) | (q8(h[2], inv) << 16) | (q8(h[3], inv) << 24);
    const uint32_t hi = q8(h[4], inv) | (q8(h[5], inv) << 8) | (q8(h[6], inv) << 16) | (q8(h[7], inv) << 24);
    xq[base] = (unsigned long long)lo | ((unsigned long long)hi << 32);
    if (t == 0) {
        ascale[row] = amax / 127.0f * g;
        ss1_out[row] = ss1;
    }
}

// ---------------------------------------------------------------------------
// 3) down 입력: bf16(gelu_tanh(gate) · up) → 1024 블록 Hadamard (÷32) → bf16 → int8.
//    블록 = 행, 워프 하나 = Hadamard 블록 하나 (21 워프): 스레드가 연속 32 원소를 레지스터에 들고 (원소 = lane·32 + j),
//    j 쪽 5 단계는 레지스터끼리, lane 쪽 5 단계는 워프 셔플 → 공유 메모리·배리어 없음 (행 absmax 모을 때 한 번만).
// gelu_tanh(x) = 0.5·x·(1 + tanh(z)),  z = 0.79788456·(x + 0.044715·x³)  — 기준 경로와 같은 식 (libdevice tanhf).
//   GELU_FAST (기본 아님): 같은 값의 다른 꼴 x / (1 + 2^a), a = -2z·log2(e) 를 MUFU.EX2·RCP 로 바로 (명령 수 2072 → 1592).
//   재 보니 시간이 거의 같았다 (64 행 13.5 vs 13.6 µs, 512 행 88.6 vs 90.5 µs): 이 커널은 명령 수가 아니라
//   행 하나 (gate_up 출력 86 KB) 를 SM 하나가 읽어 오는 속도에 묶여 있음 → 기준과 같은 tanhf 를 그대로 씀.
//   (정확한 expf + 나눗셈으로 쓴 꼴은 더 느렸고, SM 당 블록 2 개가 들어가게 레지스터를 40 개로 줄인 빌드도 더 느렸음)
#ifdef GELU_FAST
__device__ __forceinline__ float ex2_approx(float a) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float rcp_approx(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
#endif
__device__ __forceinline__ float gelu_tanh(float x) {
#ifdef GELU_FAST
    const float C1 = -2.0f * 0.7978845608028654f * 1.4426950408889634f;      // -2 · sqrt(2/π) · log2(e)
    const float a = x * (x * x * (C1 * 0.044715f) + C1);                      // -2z · log2(e)
    return x * rcp_approx(1.0f + ex2_approx(a));
#else
    const float z = (x + x * x * x * 0.044715f) * 0.7978845608028654f;
    return (x * 0.5f) * (tanhf(z) + 1.0f);
#endif
}

__device__ __forceinline__ void gelu_had_body(const uint4* __restrict__ gu, const float* __restrict__ gs,
                                              uint4* __restrict__ xq, float* __restrict__ ascale) {
    __shared__ uint32_t pm[32];
    const int t = threadIdx.x, lane = t & 31, row = blockIdx.x;
    const uint4* g = gu + (size_t)row * (43008 / 8) + t * 4;        // gate: 스레드당 32 원소 = uint4 4 개
    const uint4* up = g + 21504 / 8;
    float x[32];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float a[8], b[8];
        unpack8(g[j], a);
        unpack8(up[j], b);
#pragma unroll
        for (int i = 0; i < 8; i++) x[j * 8 + i] = bf16r(gelu_tanh(a[i]) * b[i]);
    }
    // 레지스터 5 단계 (원소 번호 아래 5 비트)
#pragma unroll
    for (int d = 1; d < 32; d <<= 1)
#pragma unroll
        for (int j = 0; j < 32; j++)
            if (!(j & d)) {
                const float p = x[j], q = x[j + d];
                x[j] = p + q;
                x[j + d] = p - q;
            }
    // 워프 5 단계 (위 5 비트 = lane): lane 비트가 0 이면 나 + 상대, 1 이면 상대 - 나
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float sg = (lane & d) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 32; j++) x[j] = __shfl_xor_sync(0xffffffffu, x[j], d) + sg * x[j];
    }
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        const uint32_t b = f2bf(x[j] * 0.03125f);
        x[j] = bf2f(b);
        m = max(m, b & 0x7FFFu);
    }
    m = block_max<NWH>(m, pm);
    const float amax = fmaxf(bf2f(m), 1e-10f);
    const float inv = 127.0f / amax;
    uint4* o = xq + (size_t)row * (21504 / 16) + t * 2;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        uint4 v;
        const float* f = x + j * 16;
        v.x = q8(f[0], inv) | (q8(f[1], inv) << 8) | (q8(f[2], inv) << 16) | (q8(f[3], inv) << 24);
        v.y = q8(f[4], inv) | (q8(f[5], inv) << 8) | (q8(f[6], inv) << 16) | (q8(f[7], inv) << 24);
        v.z = q8(f[8], inv) | (q8(f[9], inv) << 8) | (q8(f[10], inv) << 16) | (q8(f[11], inv) << 24);
        v.w = q8(f[12], inv) | (q8(f[13], inv) << 8) | (q8(f[14], inv) << 16) | (q8(f[15], inv) << 24);
        o[j] = v;
    }
    if (t == 0) ascale[row] = amax / 127.0f * gs[0];
}
extern "C" __global__ void __launch_bounds__(HT) glue_gelu_had(const uint4* gu, const float* gs, uint4* xq, float* ascale) {
    gelu_had_body(gu, gs, xq, ascale);
}

// ---------------------------------------------------------------------------
// 4) qkv 입력: h2 = (rms(down) · w_pff + h1) · layer_scalar → 새 잔차 (bf16 저장),
//    y = bf16(bf16(h2) · rsqrt(mean(h2²)) · w_in) → int8.  (제곱합은 기준 경로처럼 반올림 전 fp32 h2 로)
//    FINAL (마지막 조각): 잔차·양자화 없이 최종 norm 만 — y = bf16(h2 · rsqrt(mean(h2²)) · w_norm) 를 res_out 자리에 (h2 는 fp32 그대로).
template <bool FINAL>
__device__ __forceinline__ void post_ff_body(
    const uint4* __restrict__ d_out, const uint4* __restrict__ o_out, const uint4* __restrict__ res,
    const float* __restrict__ ss1_in, const uint4* __restrict__ w_pff, const uint4* __restrict__ w_pa,
    const uint16_t* __restrict__ scalar, const uint4* __restrict__ w_in, const float* __restrict__ gs,
    uint4* __restrict__ res_out, unsigned long long* __restrict__ xq, float* __restrict__ ascale) {
    __shared__ float ps[2][32];
    __shared__ uint32_t pm[32];
    const int t = threadIdx.x, row = blockIdx.x;
    const size_t base = (size_t)row * HT + t;
    const uint4 u_d = d_out[base], u_o = o_out[base], u_r = res[base], u_wff = w_pff[t], u_wa = w_pa[t], u_wi = w_in[t];
    const float ss1 = ss1_in[row], sc = bf2f(scalar[0]);
    const float g = FINAL ? 0.f : gs[0];
    float d[8], a[8], r[8], w[8], w2[8], h[8];
    unpack8(u_d, d);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += d[i] * d[i];
    const float ss3 = block_sum<NWH>(s, ps[0]);
    const float r3 = rsqrtf(ss3 / 5376.0f + EPS);
    const float r1 = rsqrtf(ss1 / 5376.0f + EPS);
    unpack8(u_o, a);
    unpack8(u_r, r);
    unpack8(u_wff, w);
    unpack8(u_wa, w2);
    s = 0.f;
    uint32_t hb[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float h1 = a[i] * r1 * w2[i] + r[i];
        const float h2 = (d[i] * r3 * w[i] + h1) * sc;
        s += h2 * h2;
        if (FINAL) {
            h[i] = h2;
        } else {
            hb[i] = f2bf(h2);
            h[i] = bf2f(hb[i]);
        }
    }
    uint4 ro;
    if (!FINAL) {
        ro.x = hb[0] | (hb[1] << 16); ro.y = hb[2] | (hb[3] << 16); ro.z = hb[4] | (hb[5] << 16); ro.w = hb[6] | (hb[7] << 16);
        res_out[base] = ro;
    }
    const float ss4 = block_sum<NWH>(s, ps[1]);
    const float r4 = rsqrtf(ss4 / 5376.0f + EPS);
    unpack8(u_wi, w);
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        hb[i] = f2bf(h[i] * r4 * w[i]);
        h[i] = bf2f(hb[i]);
        m = max(m, hb[i] & 0x7FFFu);
    }
    if (FINAL) {
        ro.x = hb[0] | (hb[1] << 16); ro.y = hb[2] | (hb[3] << 16); ro.z = hb[4] | (hb[5] << 16); ro.w = hb[6] | (hb[7] << 16);
        res_out[base] = ro;
        return;
    }
    m = block_max<NWH>(m, pm);
    const float amax = fmaxf(bf2f(m), 1e-10f);
    const float inv = 127.0f / amax;
    const uint32_t lo = q8(h[0], inv) | (q8(h[1], inv) << 8) | (q8(h[2], inv) << 16) | (q8(h[3], inv) << 24);
    const uint32_t hi = q8(h[4], inv) | (q8(h[5], inv) << 8) | (q8(h[6], inv) << 16) | (q8(h[7], inv) << 24);
    xq[base] = (unsigned long long)lo | ((unsigned long long)hi << 32);
    if (t == 0) ascale[row] = amax / 127.0f * g;
}
extern "C" __global__ void __launch_bounds__(HT) glue_post_ff(
    const uint4* d_out, const uint4* o_out, const uint4* res, const float* ss1_in, const uint4* w_pff, const uint4* w_pa,
    const uint16_t* scalar, const uint4* w_in, const float* gs, uint4* res_out, unsigned long long* xq, float* ascale) {
    post_ff_body<false>(d_out, o_out, res, ss1_in, w_pff, w_pa, scalar, w_in, gs, res_out, xq, ascale);
}
extern "C" __global__ void __launch_bounds__(HT) glue_post_ff_final(
    const uint4* d_out, const uint4* o_out, const uint4* res, const float* ss1_in, const uint4* w_pff, const uint4* w_pa,
    const uint16_t* scalar, const uint4* w_norm, uint4* hidden) {
    post_ff_body<true>(d_out, o_out, res, ss1_in, w_pff, w_pa, scalar, w_norm, nullptr, hidden, nullptr, nullptr);
}

// ---------------------------------------------------------------------------
// 0) 조각 0 (임베딩 → 층 0 의 qkv 입력): 임베딩은 행별 int8 (int32 하나에 4 개, 바이트 = q + 128) + 행별 bf16 scale.
//    e = bf16(q · scale[id]), h = e · normalizer → 잔차 bf16(h), y = bf16(bf16(h) · rsqrt(mean(h²)) · w_in) → int8.
//    (기준: to_copy + _dequant_gather_kernel + mul_rms_norm_1 + quant. 제곱합은 기준처럼 반올림 전 h 로)
extern "C" __global__ void __launch_bounds__(HT) glue_embed(
    const int* __restrict__ ids, const unsigned long long* __restrict__ packed, const uint16_t* __restrict__ escale,
    const uint16_t* __restrict__ normalizer, const uint4* __restrict__ w_in, const float* __restrict__ gs,
    uint4* __restrict__ res_out, unsigned long long* __restrict__ xq, float* __restrict__ ascale) {
    __shared__ float ps[32];
    __shared__ uint32_t pm[32];
    const int t = threadIdx.x, row = blockIdx.x;
    const size_t base = (size_t)row * HT + t;
    const long long id = ids[row];
    const unsigned long long pk = packed[(size_t)id * HT + t];
    const float sc = bf2f(escale[id]), nz = bf2f(normalizer[0]), g = gs[0];
    const uint4 u_wi = w_in[t];
    float h[8], w[8];
    uint32_t hb[8];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int q = (int)((pk >> (8 * i)) & 0xFFu) - 128;
        const float hf = bf16r((float)q * sc) * nz;
        s += hf * hf;
        hb[i] = f2bf(hf);
        h[i] = bf2f(hb[i]);
    }
    uint4 ro;
    ro.x = hb[0] | (hb[1] << 16); ro.y = hb[2] | (hb[3] << 16); ro.z = hb[4] | (hb[5] << 16); ro.w = hb[6] | (hb[7] << 16);
    res_out[base] = ro;
    const float ss = block_sum<NWH>(s, ps);
    const float r = rsqrtf(ss / 5376.0f + EPS);
    unpack8(u_wi, w);
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t b = f2bf(h[i] * r * w[i]);
        h[i] = bf2f(b);
        m = max(m, b & 0x7FFFu);
    }
    m = block_max<NWH>(m, pm);
    const float amax = fmaxf(bf2f(m), 1e-10f);
    const float inv = 127.0f / amax;
    const uint32_t lo = q8(h[0], inv) | (q8(h[1], inv) << 8) | (q8(h[2], inv) << 16) | (q8(h[3], inv) << 24);
    const uint32_t hi = q8(h[4], inv) | (q8(h[5], inv) << 8) | (q8(h[6], inv) << 16) | (q8(h[7], inv) << 24);
    xq[base] = (unsigned long long)lo | ((unsigned long long)hi << 32);
    if (t == 0) ascale[row] = amax / 127.0f * g;
}

// ---------------------------------------------------------------------------
// 5) qkv 출력 (행마다 [q 32 헤드 | k nkv 헤드 | v nkv 헤드] × HD) → q, k: RMSNorm(가중치) + RoPE, v: RMSNorm (가중치 없음).
//    워프 하나 = 헤드 하나: lane 이 앞 절반 [E·lane, +E) 과 뒤 절반 같은 자리를 들고 있어 RoPE 짝이 스레드 안에 있음.
//    블록 = 8 워프, 워프마다 헤드 hpb/8 개를 차례로 (grid = 행 × 전체 헤드 / hpb). cos_sin 표 = [위치][cos HD/2 | sin HD/2].
template <int HD>
__device__ __forceinline__ void load_half(const uint16_t* p, float* f) {
    if (HD == 256) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xFFFF0000u);
        f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    } else {
        unpack8(*reinterpret_cast<const uint4*>(p), f);
    }
}
template <int HD>
__device__ __forceinline__ void store_half(uint16_t* p, const float* f) {
    if (HD == 256) {
        uint2 u;
        u.x = f2bf(f[0]) | (f2bf(f[1]) << 16); u.y = f2bf(f[2]) | (f2bf(f[3]) << 16);
        *reinterpret_cast<uint2*>(p) = u;
    } else {
        uint4 u;
        u.x = f2bf(f[0]) | (f2bf(f[1]) << 16); u.y = f2bf(f[2]) | (f2bf(f[3]) << 16);
        u.z = f2bf(f[4]) | (f2bf(f[5]) << 16); u.w = f2bf(f[6]) | (f2bf(f[7]) << 16);
        *reinterpret_cast<uint4*>(p) = u;
    }
}

// KV 쓰기까지 (glue_qkv_kv_*): k, v 헤드는 이어서 RHT (부호 × Hadamard(HD), fp32) → bf16 → 헤드별 비대칭 int4 → KV 캐시 레코드
//   [K 니블 HD/2 B | K scale f32 | V 니블 HD/2 B | V scale f32] (헤드 간격 HD+8) 에 바로 씀. 슬롯 < 0 (패딩 행) 은 안 씀.
//   기준 경로 (vLLM reshape_and_cache_int4): bf16(x·부호) → hadacore (÷√HD, bf16) → bf16(·√HD) → min/max →
//   scale = max((max-min)/15, 1e-6), zp = clamp(round(-min/scale), 0, 15), q = clamp(round(x/scale + zp), 0, 15),
//   scale 비트 아래 4 개에 zp. 여기서는 Hadamard 만 fp32 로 한 번에 (÷√HD·×√HD 없이 bf16 반올림 한 번).
struct KVArgs {
    const long long* slots;      // (T,) 이 층 그룹의 KV 슬롯
    uint8_t* kc;                 // 층의 K 캐시 시작 (블록 0, 토큰 0, 헤드 0)
    long long st_blk, st_tok;    // 블록·토큰 간격 (바이트)
    const float* signs;          // RHT 부호 (HD,) ±1
};

__device__ __forceinline__ float round_clamp15(float s) {     // (s ± 0.5) 를 0 쪽으로 자른 뒤 [0, 15]
    const float r = (float)(int)(s >= 0.f ? s + 0.5f : s - 0.5f);
    return fminf(fmaxf(r, 0.f), 15.f);
}

// 헤드 하나의 bf16 값 (z1 = 앞 절반, z2 = 뒤 절반; 이 스레드 몫 E 개씩) 을 RHT → int4 → dst (K 또는 V 니블 시작) 에.
template <int HD>
__device__ __forceinline__ void kv_write_head(float* z1, float* z2, const float* __restrict__ signs, uint8_t* dst, int lane) {
    constexpr int E = HD / 64;
    constexpr int HH = HD / 2;
    const float* sg = signs + lane * E;
#pragma unroll
    for (int i = 0; i < E; i++) { z1[i] *= sg[i]; z2[i] *= sg[HH + i]; }
#pragma unroll
    for (int d = 1; d < E; d <<= 1)                              // 원소 번호 아래 비트: 레지스터끼리
#pragma unroll
        for (int i = 0; i < E; i++)
            if (!(i & d)) {
                float p = z1[i], q = z1[i + d];
                z1[i] = p + q; z1[i + d] = p - q;
                p = z2[i]; q = z2[i + d];
                z2[i] = p + q; z2[i + d] = p - q;
            }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {                           // lane 비트: 워프 셔플
        const float sn = (lane & d) ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < E; i++) {
            z1[i] = __shfl_xor_sync(0xffffffffu, z1[i], d) + sn * z1[i];
            z2[i] = __shfl_xor_sync(0xffffffffu, z2[i], d) + sn * z2[i];
        }
    }
    float mn = 3.0e38f, mx = -3.0e38f;
#pragma unroll
    for (int i = 0; i < E; i++) {                                // 맨 위 비트 (앞·뒤 절반), bf16 반올림, min/max
        const float p = z1[i], q = z2[i];
        z1[i] = bf16r(p + q);
        z2[i] = bf16r(p - q);
        mn = fminf(mn, fminf(z1[i], z2[i]));
        mx = fmaxf(mx, fmaxf(z1[i], z2[i]));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, d));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    }
    const float scale = fmaxf((mx - mn) / 15.0f, 1e-6f);
    const float zp = round_clamp15(-mn / scale);
    const float inv = 1.0f / scale;
    uint32_t a = 0, b = 0;
#pragma unroll
    for (int i = 0; i < E; i++) {
        a |= (uint32_t)round_clamp15(z1[i] * inv + zp) << (4 * i);
        b |= (uint32_t)round_clamp15(z2[i] * inv + zp) << (4 * i);
    }
    if (HD == 256) {
        *reinterpret_cast<uint16_t*>(dst + lane * 2) = (uint16_t)a;
        *reinterpret_cast<uint16_t*>(dst + HH / 2 + lane * 2) = (uint16_t)b;
    } else {
        *reinterpret_cast<uint32_t*>(dst + lane * 4) = a;
        *reinterpret_cast<uint32_t*>(dst + HH / 2 + lane * 4) = b;
    }
    if (lane == 0) *reinterpret_cast<uint32_t*>(dst + HH) = (__float_as_uint(scale) & ~15u) | (uint32_t)zp;
}

template <int HD, bool KV>
__device__ __forceinline__ void qkv_body(const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ wq,
                                         const uint16_t* __restrict__ wk, const long long* __restrict__ pos,
                                         const uint16_t* __restrict__ cs, uint16_t* __restrict__ q,
                                         uint16_t* __restrict__ k, uint16_t* __restrict__ v, int nkv, int hpb,
                                         const KVArgs kv) {
    constexpr int E = HD / 64;               // lane 당 반쪽 원소 수
    constexpr int HH = HD / 2;
    const int ntot = 32 + 2 * nkv;
    const int nb = ntot / hpb;
    const int row = blockIdx.x / nb, lane = threadIdx.x & 31;
    const int h0 = (blockIdx.x % nb) * hpb + (threadIdx.x >> 5);
    const uint16_t* src_row = qkv + (size_t)row * ntot * HD;
    long long p = pos[row];
    if (p < 0) p += 262144;
    const uint16_t* c = cs + (size_t)p * HD + lane * E;
    uint8_t* rec = nullptr;                  // 이 행 (토큰) 의 KV 레코드 시작, 슬롯 < 0 이면 없음
    if (KV) {
        const long long slot = kv.slots[row];
        if (slot >= 0) rec = kv.kc + (slot >> 4) * kv.st_blk + (slot & 15) * kv.st_tok;
    }
    for (int head = h0; head < h0 + hpb; head += 8) {
        const uint16_t* src = src_row + head * HD + lane * E;
        float x1[E], x2[E];
        load_half<HD>(src, x1);
        load_half<HD>(src + HH, x2);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < E; i++) s += x1[i] * x1[i];
#pragma unroll
        for (int i = 0; i < E; i++) s += x2[i] * x2[i];
#pragma unroll
        for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
        const float r = rsqrtf(s / (float)HD + EPS);
        float o1[E], o2[E];
        uint16_t* o;
        const bool isv = head >= 32 + nkv, isq = head < 32;
        if (isv) {
            o = v ? v + ((size_t)row * nkv + (head - 32 - nkv)) * HD + lane * E : nullptr;
#pragma unroll
            for (int i = 0; i < E; i++) { o1[i] = x1[i] * r; o2[i] = x2[i] * r; }
        } else {
            const uint16_t* w = (isq ? wq : wk) + lane * E;
            o = isq ? q + ((size_t)row * 32 + head) * HD + lane * E
                    : (k ? k + ((size_t)row * nkv + (head - 32)) * HD + lane * E : nullptr);
            float w1[E], w2[E], co[E], si[E];
            load_half<HD>(w, w1);
            load_half<HD>(w + HH, w2);
            load_half<HD>(c, co);
            load_half<HD>(c + HH, si);
#pragma unroll
            for (int i = 0; i < E; i++) {
                const float a = x1[i] * r * w1[i], b = x2[i] * r * w2[i];
                o1[i] = a * co[i] - b * si[i];
                o2[i] = b * co[i] + a * si[i];
            }
        }
        if (o) {
            store_half<HD>(o, o1);
            store_half<HD>(o + HH, o2);
        }
        if (KV && !isq && rec) {
#pragma unroll
            for (int i = 0; i < E; i++) { o1[i] = bf16r(o1[i]); o2[i] = bf16r(o2[i]); }
            const int hk = isv ? head - 32 - nkv : head - 32;
            kv_write_head<HD>(o1, o2, kv.signs, rec + (size_t)hk * (HD + 8) + (isv ? HH + 4 : 0), lane);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) glue_qkv_d256(
    const uint16_t* qkv, const uint16_t* wq, const uint16_t* wk, const long long* pos, const uint16_t* cs, uint16_t* q,
    uint16_t* k, uint16_t* v, int nkv, int hpb) { qkv_body<256, false>(qkv, wq, wk, pos, cs, q, k, v, nkv, hpb, KVArgs{}); }
extern "C" __global__ void __launch_bounds__(256) glue_qkv_d512(
    const uint16_t* qkv, const uint16_t* wq, const uint16_t* wk, const long long* pos, const uint16_t* cs, uint16_t* q,
    uint16_t* k, uint16_t* v, int nkv, int hpb) { qkv_body<512, false>(qkv, wq, wk, pos, cs, q, k, v, nkv, hpb, KVArgs{}); }
// k, v 는 0 이면 bf16 을 쓰지 않음 (KV 캐시에만)
extern "C" __global__ void __launch_bounds__(256) glue_qkv_kv_d256(
    const uint16_t* qkv, const uint16_t* wq, const uint16_t* wk, const long long* pos, const uint16_t* cs, uint16_t* q,
    uint16_t* k, uint16_t* v, int nkv, int hpb, const long long* slots, uint8_t* kc, long long st_blk, long long st_tok,
    const float* signs) {
    qkv_body<256, true>(qkv, wq, wk, pos, cs, q, k, v, nkv, hpb, KVArgs{slots, kc, st_blk, st_tok, signs});
}
extern "C" __global__ void __launch_bounds__(256) glue_qkv_kv_d512(
    const uint16_t* qkv, const uint16_t* wq, const uint16_t* wk, const long long* pos, const uint16_t* cs, uint16_t* q,
    uint16_t* k, uint16_t* v, int nkv, int hpb, const long long* slots, uint8_t* kc, long long st_blk, long long st_tok,
    const float* signs) {
    qkv_body<512, true>(qkv, wq, wk, pos, cs, q, k, v, nkv, hpb, KVArgs{slots, kc, st_blk, st_tok, signs});
}
