// 단계 경계의 작은 연산을 커널로 (solo3090/runner.py 의 SOLO_STEP=fused 경로, 파이썬 쪽은 solo3090/step.py).
//
// 기준 경로 (runner.py _prepare_inputs / _sample / _propose) 는 같은 일을 torch 작은 연산 약 74 개 + 작은 복사 약 15 개로 한다
// (작은 커널 하나 2 µs + 커널 앞 빈 틈 5 µs → 단계당 약 0.6 ms 였음). 여기는 모두 정수 연산·복사라 결과가 비트까지 같다.
//
//   step_prepare  CPU 가 올린 배치 배열 + GPU 요청 상태 (마지막 확정 토큰, 추측 토큰, 계산된 토큰 수) + 블록표
//                 → 본 모델 입력 (토큰, 위치, 그룹별 KV 슬롯, 요청 경계, seq_len, 배치 순서 블록표), 요청별 첫 위치
//   step_sample   출력층 argmax → greedy 수락 판정 → 결과 (a0..a3, 수락 수), 요청 상태 갱신,
//                 추측 모델 입력 (다음 토큰, 마지막 유효 행의 hidden·위치, seq_len, 요청 경계, 블록표), 추측 토큰을 받을 슬롯
//   step_store    추측 토큰 (배치 순서) → 요청 상태 (슬롯 순서), 추측 누적 확신도. 추측 단계 graph 의 마지막 노드로 녹화됨
//   step_alloc    (SOLO_DYN) 검증 요청들에 행 예산을 추측 누적 확신도 순으로 나눔 → 배치 배열을 GPU 에서 덮어씀
#include <stdint.h>

typedef long long i64;

// 블록 256 스레드, grid = ceil(max(Tp, R + 1, G·nrp·MB/4) / 256). 원소 번호 e 하나가 세 가지 일을 겸함.
extern "C" __global__ void step_prepare(
    const i64* __restrict__ ids_c, const i64* __restrict__ pos_c, const i64* __restrict__ is_verify,
    const i64* __restrict__ row_slot, const i64* __restrict__ row_j, const i64* __restrict__ row_req,
    const i64* __restrict__ slots_c, const i64* __restrict__ cu_c, const i64* __restrict__ n_c,
    const i64* __restrict__ last_sampled, const i64* __restrict__ drafts, const i64* __restrict__ num_computed,
    const int* __restrict__ table,
    i64* __restrict__ ids_o, i64* __restrict__ pos_o, i64* __restrict__ slots_o, int* __restrict__ cu_o,
    int* __restrict__ seq_lens_o, int* __restrict__ bt_o, i64* __restrict__ first_pos_o,
    int Tp, int T, int nr, int nrp, int R, int G, int MB, int Q, int bs, int TS) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    // 1) 토큰 행: 검증 행은 GPU 상태 [마지막 확정 토큰 | 추측 토큰] / 위치 = 계산된 토큰 수 + 행 번호, 프리필 행은 CPU 값, 패딩 행은 0
    if (e < Tp) {
        const i64 rq = row_req[e];
        i64 id = 0, pos = 0;
        if (rq >= 0) {
            if (is_verify[e]) {
                const i64 s = row_slot[e], rj = row_j[e];
                const i64 j = rj < Q - 1 ? rj : Q - 1;
                id = j == 0 ? last_sampled[s] : drafts[s * (Q - 1) + j - 1];
                pos = num_computed[s] + rj;
            } else {
                id = ids_c[e];
                pos = pos_c[e];
            }
        }
        ids_o[e] = id;
        pos_o[e] = pos;
        // KV 슬롯 = 블록 번호 · 블록 크기 + 블록 안 자리 (블록표는 요청 슬롯 순서의 원본에서 바로 읽음), 패딩 행은 -1
        i64 pb = pos / bs;
        if (pb > MB - 1) pb = MB - 1;
        const i64 off = pos % bs;
#pragma unroll 1
        for (int g = 0; g < G; g++) {
            i64 sl = -1;
            if (rq >= 0) sl = (i64)table[((size_t)g * R + slots_c[rq]) * MB + pb] * bs + off;
            slots_o[(size_t)g * TS + e] = sl;
        }
    }
    // 2) 요청: 경계 (빈 요청 = 길이 0 → T), 첫 위치, seq_len = 첫 위치 + 토큰 수
    if (e <= R) {
        cu_o[e] = e <= nr ? (int)cu_c[e] : T;
        if (e < R) {
            i64 fp = 0;
            int sq = 0;
            if (e < nr) {
                const i64 t0 = cu_c[e];
                fp = is_verify[t0] ? num_computed[row_slot[t0]] + row_j[t0] : pos_c[t0];
                sq = (int)(fp + n_c[e]);
            }
            first_pos_o[e] = fp;
            seq_lens_o[e] = sq;
        }
    }
    // 3) 배치 순서 블록표 (G, nrp, MB): 요청 i < nr 은 슬롯의 블록표, 그 뒤 (graph 크기까지의 빈 요청) 는 0. int32 4 개씩
    const int m4 = MB / 4;
    if (e < G * nrp * m4) {
        const int g = e / (nrp * m4), rem = e % (nrp * m4);
        const int i = rem / m4, x = rem % m4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (i < nr) v = reinterpret_cast<const uint4*>(table)[((size_t)g * R + slots_c[i]) * m4 + x];
        reinterpret_cast<uint4*>(bt_o)[((size_t)g * R + i) * m4 + x] = v;
    }
}

// 블록 = 요청 (grid = R), 256 스레드. 요청 i >= nr 은 추측 단계 graph 의 빈 자리를 0 으로.
#define VERIFY 2
#define MID_PREFILL 0
extern "C" __global__ void step_sample(
    const i64* __restrict__ a, const i64* __restrict__ lstart, const i64* __restrict__ cu_c, const i64* __restrict__ n_c,
    const i64* __restrict__ n_spec, const i64* __restrict__ kind, const i64* __restrict__ slots_c,
    const i64* __restrict__ next_tok, const i64* __restrict__ ids, const i64* __restrict__ pos,
    const int* __restrict__ seq_lens, const i64* __restrict__ first_pos, const uint4* __restrict__ hidden,
    const uint4* __restrict__ bt, i64* __restrict__ num_computed, i64* __restrict__ last_sampled,
    i64* __restrict__ res, i64* __restrict__ d_slots, i64* __restrict__ d_tok, uint4* __restrict__ d_hid,
    i64* __restrict__ d_pos, int* __restrict__ d_seq_lens, int* __restrict__ d_cu, uint4* __restrict__ d_table,
    int La, int Tp, int nr, int nrd, int R, int G, int MB, int Q, int H) {
    const int i = blockIdx.x, t = threadIdx.x;
    if (i == 0 && t <= R) d_cu[t] = t < nr ? t : nr;            // 추측 단계: 요청당 1 토큰, 빈 요청 = 길이 0
    if (i >= nr) {
        if (t == 0) {
            d_seq_lens[i] = 0;
            d_slots[i] = -1;
            if (i < nrd) {
                d_tok[i] = 0;
                d_pos[i] = 0;
            }
        }
        return;
    }
    // greedy 수락: 추측 == argmax 인 앞부분 k 개 (모든 스레드가 같은 값을 계산)
    const int S = Q - 1;
    const i64 c0 = cu_c[i], n = n_c[i], ns = n_spec[i];
    i64 A[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (j < Q) {
            i64 r = lstart[i] + j;
            if (r > La - 1) r = La - 1;
            A[j] = a[r];
        } else {
            A[j] = 0;
        }
    }
    int acc = 0;
    bool run = true;
#pragma unroll
    for (int j = 0; j < 7; j++) {
        if (j < S) {
            i64 r = c0 + 1 + j;
            if (r > Tp - 1) r = Tp - 1;
            run = run && j < ns && ids[r] == A[j];
            acc += run ? 1 : 0;
        }
    }
    const i64 new_last = A[acc];
    const i64 rej = kind[i] == VERIFY ? ns - acc : 0;
    const bool sampled = kind[i] != MID_PREFILL;
    const i64 last_row = c0 + (n - rej) - 1;                    // 마지막 유효 행
    if (t == 0) {
        for (int j = 0; j < Q; j++) res[(size_t)i * (Q + 1) + j] = A[j];
        res[(size_t)i * (Q + 1) + Q] = acc;
        const i64 slot = slots_c[i];
        num_computed[slot] = first_pos[i] + n - rej;
        if (sampled) last_sampled[slot] = new_last;
        d_slots[i] = slot;
        d_tok[i] = sampled ? new_last : next_tok[i];            // 조각 중간 프리필: 다음 조각 첫 토큰
        d_pos[i] = pos[last_row];
        d_seq_lens[i] = seq_lens[i] - (int)rej;
    }
    // 추측 0단계 hidden = 본 모델의 마지막 유효 행, 추측 단계 블록표 = 배치 순서 블록표
    const int h16 = H / 8;
    for (int x = t; x < h16; x += blockDim.x) d_hid[(size_t)i * h16 + x] = hidden[(size_t)last_row * h16 + x];
    const int m4 = MB / 4;
    for (int g = 0; g < G; g++)
        for (int x = t; x < m4; x += blockDim.x) d_table[((size_t)g * R + i) * m4 + x] = bt[((size_t)g * R + i) * m4 + x];
}

// 추측 토큰 d_out (n, S) (배치 순서) → drafts (R, S) (슬롯 순서). 슬롯 -1 (빈 자리) 은 건너뜀. 블록 하나.
// conf != nullptr 이면 추측 확신도도: margin (S, ldm) = 추측 단계 s 의 요청별 1·2 위 logit 차 →
// conf[슬롯][s] = Π_{s' <= s} sigmoid(margin[s'][i])  (추측 s 까지 모두 맞을 가능성의 추정, s 에 대해 줄기만 함). step_alloc 이 씀.
extern "C" __global__ void step_store(const i64* __restrict__ d_out, const i64* __restrict__ d_slots,
                                      i64* __restrict__ drafts, const float* __restrict__ margin, float* __restrict__ conf,
                                      int n, int S, int ldm) {
    const int t = threadIdx.x;
    if (t < n * S) {
        const int i = t / S, s = t % S;
        const i64 slot = d_slots[i];
        if (slot >= 0) {
            drafts[slot * S + s] = d_out[(size_t)i * S + s];
            if (conf) {
                float c = 1.f;
                for (int q = 0; q <= s; q++) {
                    float m = margin[(size_t)q * ldm + i];
                    if (!(m >= 0.f)) m = 0.f;                   // NaN·음수 방어 (차는 항상 >= 0)
                    c *= 1.f / (1.f + expf(-m));
                }
                conf[slot * S + s] = c;
            }
        }
    }
}

// 생성 단계 (모든 요청이 검증) 의 행 배분: 행 예산 T 를 요청 nr 개에 나눔. 블록 하나 (256 스레드, nr·S <= 256).
//   요청마다 확정 행 1 개 + 추측 후보 S 개. 후보 nr·S 개 중 conf (누적 확신도) 가 큰 순으로 T - nr 개를 고름 (같으면 번호가 작은 것).
//   누적 확신도는 줄기만 하므로 요청마다 앞 추측부터 골라짐. T >= nr·(S+1) 이면 전부 (= 고정 배분과 같음).
//   출력은 CPU 가 올리던 배치 배열과 같은 꼴 (i64) → step_prepare / step_sample 이 그대로 읽음.
//   스케줄러는 요청마다 추측 S 개를 건 것으로 알고 있고, 검증하지 않은 추측은 거절된 것과 똑같이 처리됨 (수락 수 <= 검증한 수).
extern "C" __global__ void step_alloc(
    const i64* __restrict__ slots_c, const float* __restrict__ conf,
    i64* __restrict__ is_verify, i64* __restrict__ row_slot, i64* __restrict__ row_j, i64* __restrict__ row_req,
    i64* __restrict__ cu_c, i64* __restrict__ n_c, i64* __restrict__ lstart, i64* __restrict__ n_spec,
    i64* __restrict__ kind, i64* __restrict__ next_tok, int Tp, int T, int nr, int S) {
    __shared__ float sc[256];
    __shared__ int sel[256], nn[64], cu[65];
    const int t = threadIdx.x, C = nr * S, D = T - nr;
    if (t < C) sc[t] = conf[slots_c[t / S] * S + t % S];
    __syncthreads();
    if (t < C) {
        const float me = sc[t];
        int rank = 0;
        for (int u = 0; u < C; u++) rank += (sc[u] > me || (sc[u] == me && u < t)) ? 1 : 0;
        sel[t] = rank < D ? 1 : 0;
    }
    __syncthreads();
    if (t < nr) {
        int c = 1;
        for (int j = 0; j < S; j++) c += sel[t * S + j];
        nn[t] = c;
    }
    __syncthreads();
    if (t <= nr) {
        int c = 0;
        for (int u = 0; u < t; u++) c += nn[u];
        cu[t] = c;
    }
    __syncthreads();
    if (t <= nr) {
        cu_c[t] = cu[t];
        if (t < nr) {
            n_c[t] = nn[t];
            lstart[t] = cu[t];
            n_spec[t] = nn[t] - 1;
            kind[t] = VERIFY;
            next_tok[t] = 0;
        }
    }
    for (int e = t; e < Tp; e += blockDim.x) {
        int i = -1;
        if (e < cu[nr]) {
            i = 0;
            while (cu[i + 1] <= e) i++;
        }
        row_req[e] = i;
        row_slot[e] = i >= 0 ? slots_c[i] : 0;
        row_j[e] = i >= 0 ? e - cu[i] : 0;
        is_verify[e] = i >= 0 ? 1 : 0;
    }
}
