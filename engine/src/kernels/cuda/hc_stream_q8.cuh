// src/kernels/cuda/hc_stream_q8.cuh - the Q8_0 hyper-connection read for n_embd 2048, hc 4, hc_lr 256 (sm_80+ Tensor Cores).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside fused_gr.cu's anonymous namespace.  Two launches, like the read it replaces, with less repeated work:
//   down  A block covers KC columns and RB rows.  Each activation is read by LR / RB blocks (the default read: 9), and the
//         weight norm once for all tokens.  The activations are 16-bit fixed point per 32 columns, multiplied as a signed high
//         and an unsigned low byte: the integer dot is exact, so the rounding stays near FP32's.  The inject rows are FP32.
//         The last block of a row group to finish sums the group's partials (in a fixed order, whichever block it is) and
//         writes SiLU(lo) as int8 per 32 rows, so no block of `up` has to repeat that and no third launch is needed.
//   up    int8 Tensor Cores against that image, quantized as in gr_up_q8_tc_kernel.
// Partials: token k's 8192 scratch floats hold [chunk][row]; its `mixed` (overwritten by `up`) holds the sums of squares and the
// inject partials; its `lo` holds the int8 image and then the block scales.
#if STRATA_GR_Q8_TC_SM80
constexpr bool kHcStreamShape = N == 2048 && HC == 4 && LR == 256;
static __device__ unsigned g_hcs_count[LR / 32];

__device__ __forceinline__ void hcs_mma_s8u8(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4 weights of a Q8_0 block in shared memory (block b of a 16-byte aligned row: its codes start at 34 b + 2, 4-byte aligned for odd b)
__device__ __forceinline__ uint32_t hcs_code4(const uint8_t* row, int b, int at) {
    const uint8_t* p = row + b * Q8B + 2 + at;
    return (b & 1) ? *reinterpret_cast<const uint32_t*>(p) : (q8_smem_ld16(p) | q8_smem_ld16(p + 2) << 16);
}

// s26ts::tsum with max for +: P warp maxima at once, value tsum_token<P>(lane)'s in each lane
template <int CNT, int O = 16>
__device__ __forceinline__ float hcs_tmax(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) v[j] = fmaxf(hi ? v[j + H] : v[j], s26ts::xmov<O>(hi ? v[j] : v[j + H]));
        return hcs_tmax<H, O / 2>(v, lane);
    } else {
        float x = v[0];
#pragma unroll
        for (int o = O; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
        return x;
    }
}

template <int T, int KC, int RB>
__global__ void __launch_bounds__(THREADS) gr_down_hcs_kernel(GrMulti m, float* __restrict__ part) {
    constexpr int P = pow2_ceil(T), NKC = D / KC, NB = KC / 32, ROW16 = NB * Q8B / 16;
    constexpr int TILES = RB / 16, SPLIT = WARPS / TILES, NBW = NB / SPLIT, RG = LR / RB;
    static_assert(NB * Q8B % 16 == 0 && NB % SPLIT == 0 && SPLIT >= 1 && RG >= HC && NKC * LR <= D && 2 * RG * NKC <= N, "hcs down shape");
    __shared__ __align__(16) uint4 sw[RB][ROW16];
    __shared__ __align__(16) int8_t xh[T][KC];
    __shared__ __align__(16) uint8_t xl[T][KC];
    __shared__ float xd[T][NB];
    __shared__ float red[2][WARPS][T];
    __shared__ float acc_s[SPLIT][RB][8];
    __shared__ int last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / (N / KC), row0 = rg * RB;
    const bool inj = rg < HC && (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);

    constexpr int LW = (RB * ROW16 + THREADS - 1) / THREADS;
    uint4 wq[LW];   // the weights, one row (ROW16 x 16 bytes) after the other: all loads are issued before anything waits for one
#pragma unroll
    for (int i = 0; i < LW; ++i) {
        const int u = i * THREADS + t, r = u / ROW16, j = u - r * ROW16;
        if (u < RB * ROW16)
            wq[i] = __ldg(reinterpret_cast<const uint4*>(m.a[0].q8_down + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * NB * Q8B) + j);
    }
    float ssp[P], ijp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = ijp[k] = 0.0f;
#pragma unroll
    for (int i = 0; i < KC / THREADS; ++i) {
        const int x = i * THREADS + t, col = kc * KC + x, b = x >> 5;
        const float g = __ldg(m.a[0].w_norm + col);
        float wi = 0.0f;
        if (inj && m.a[0].q8_inject != nullptr) {
            const uint8_t* blk = m.a[0].q8_inject + ((size_t) rg * (D / 32) + col / 32) * Q8B;
            wi = q8_half(q8_ld16(blk)) * (float) (int8_t) __ldg(blk + 2 + lane);
        } else if (inj) wi = __uint_as_float((uint32_t) __ldg(m.a[0].w_inject + (size_t) rg * D + col) << 16);
        float rv[T], bv[T], gw[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            rv[k] = m.a[k].R[col];
            bv[k] = gw[k] = 0.0f;
            if (m.a[k].apply) { bv[k] = m.a[k].bo_prev[col - c * N]; gw[k] = m.a[k].inj_prev[c]; }
        }
        float am[P];
#pragma unroll
        for (int k = T; k < P; ++k) am[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            if (m.a[k].apply) rv[k] = fmaf(bv[k], 2.0f * sigmoidf_(gw[k] / (float) HC), rv[k]);
            ssp[k] = fmaf(rv[k], rv[k], ssp[k]);
            rv[k] *= g;
            ijp[k] = fmaf(wi, rv[k], ijp[k]);
            am[k] = fabsf(rv[k]);
        }
        {
            const float top = hcs_tmax<P>(am, lane);
#pragma unroll
            for (int k = 0; k < T; ++k) am[k] = P == 1 ? top : __shfl_sync(0xffffffffu, top, tsum_lane<P>(k));
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int q = am[k] > 0.0f ? max(-32767, min(32767, __float2int_rn(rv[k] * (32767.0f / am[k])))) : 0;
            xh[k][x] = (int8_t) (q >> 8);
            xl[k][x] = (uint8_t) (q & 255);
            if (lane == 0) xd[k][b] = am[k] * (1.0f / 32767.0f);
        }
    }
#pragma unroll
    for (int i = 0; i < LW; ++i)
        if (i * THREADS + t < RB * ROW16) (&sw[0][0])[i * THREADS + t] = wq[i];
    {
        const int tk = tsum_token<P>(lane);
        const bool owner = lane == tsum_lane<P>(tk) && tk < T;
        const float v0 = tsum<P>(ssp, lane);
        if (owner) red[0][warp][tk] = v0;
        if (inj) {
            const float v1 = tsum<P>(ijp, lane);
            if (owner) red[1][warp][tk] = v1;
        }
    }
    __syncthreads();

    if (t < 2 * T) {
        const int k = t >> 1, w = t & 1;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < WARPS; ++i) s += red[w][i][k];
        if (w == 0 || inj) m.a[k].mixed[(w * RG + rg) * NKC + kc] = s;
    }
    {
        const int tile = warp % TILES, sp = warp / TILES, g = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw[tile * 16 + g]);
        const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw[tile * 16 + 8 + g]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < NBW; ++i) {
            const int b = sp * NBW + i, at = tig * 4;
            const uint32_t a0 = hcs_code4(w0, b, at), a1 = hcs_code4(w1, b, at), a2 = hcs_code4(w0, b, at + 16), a3 = hcs_code4(w1, b, at + 16);
            uint32_t h0 = 0, h1 = 0, l0 = 0, l1 = 0;
            if (g < T) {
                h0 = *reinterpret_cast<const uint32_t*>(&xh[g][b * 32 + at]); h1 = *reinterpret_cast<const uint32_t*>(&xh[g][b * 32 + 16 + at]);
                l0 = *reinterpret_cast<const uint32_t*>(&xl[g][b * 32 + at]); l1 = *reinterpret_cast<const uint32_t*>(&xl[g][b * 32 + 16 + at]);
            }
            int32_t d[4] = {0, 0, 0, 0};
            gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, h0, h1);
#pragma unroll
            for (int j = 0; j < 4; ++j) d[j] *= 256;
            hcs_mma_s8u8(d, a0, a1, a2, a3, l0, l1);
            const float s0 = q8_half(q8_smem_ld16(w0 + b * Q8B)), s1 = q8_half(q8_smem_ld16(w1 + b * Q8B));
            const float x0 = t0 < T ? xd[t0][b] : 0.0f, x1 = t1 < T ? xd[t1][b] : 0.0f;
            acc[0] = fmaf(s0 * x0, (float) d[0], acc[0]); acc[1] = fmaf(s0 * x1, (float) d[1], acc[1]);
            acc[2] = fmaf(s1 * x0, (float) d[2], acc[2]); acc[3] = fmaf(s1 * x1, (float) d[3], acc[3]);
        }
        acc_s[sp][tile * 16 + g][t0] = acc[0]; acc_s[sp][tile * 16 + g][t1] = acc[1];
        acc_s[sp][tile * 16 + 8 + g][t0] = acc[2]; acc_s[sp][tile * 16 + 8 + g][t1] = acc[3];
    }
    __syncthreads();
    for (int u = t; u < T * RB; u += THREADS) {
        const int k = u / RB, r = u - k * RB;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < SPLIT; ++i) s += acc_s[i][r][k];
        part[(size_t) k * D + kc * LR + row0 + r] = s;
    }
    __threadfence();
    __syncthreads();
    if (t == 0) {
        last = atomicAdd(&g_hcs_count[rg], 1u) == (unsigned) (NKC - 1);
        if (last) atomicExch(&g_hcs_count[rg], 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    // the row group's last block: the stream sums, rs, SiLU(lo) and its int8 image, the inject row
    constexpr int G32 = RB / 32, CPS = NKC / HC;
    __shared__ float rsS[T][HC];
    float ps[(T * G32 + WARPS - 1) / WARPS][HC];
#pragma unroll
    for (int i = 0; i < (T * G32 + WARPS - 1) / WARPS; ++i) {
        const int kb = i * WARPS + warp, k = kb / G32, r = row0 + (kb - k * G32) * 32 + lane;
        if (kb >= T * G32) break;
        const float* p = part + (size_t) k * D + r;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float v = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) v += __ldcg(p + (s * CPS + j) * LR);
            ps[i][s] = v;
        }
    }
    float injv = 0.0f;
    if (t < T * HC) {
        const int k = t / HC, s = t - k * HC;
        const float* a = m.a[k].mixed + rg * NKC + s * CPS;
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < CPS; ++j) { v += __ldcg(a + j); if (inj) injv += __ldcg(a + RG * NKC + j); }
        const float rs = rsqrtf(fmaf(v, 1.0f / (float) N, m.a[k].eps));
        rsS[k][s] = rs;
        injv *= rs;
        if (rg == 0) m.a[k].rs[s] = rs;
    }
    if (inj) {   // the four streams' parts of a token are in lanes 4k .. 4k + 3
        injv += __shfl_xor_sync(0xffffffffu, injv, 1);
        injv += __shfl_xor_sync(0xffffffffu, injv, 2);
        if (t < T * HC && t % HC == 0) m.a[t / HC].inject_out[rg] = injv;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < (T * G32 + WARPS - 1) / WARPS; ++i) {
        const int kb = i * WARPS + warp, k = kb / G32, b = row0 / 32 + (kb - k * G32);
        if (kb >= T * G32) break;
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) sum = fmaf(rsS[k][s], ps[i][s], sum);
        const float x = sum / (float) HC, v = x / (1.0f + __expf(-x));
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float dx = am * (1.0f / 127.0f);
        const int q = dx > 0.0f ? max(-127, min(127, __float2int_rn(v * (1.0f / dx)))) : 0;
        reinterpret_cast<int8_t*>(m.a[k].lo)[b * 32 + lane] = (int8_t) q;
        if (lane == 0) m.a[k].lo[LR / 4 + b] = dx;
    }
}

template <int T, int UC>
__global__ void __launch_bounds__(THREADS) gr_up_hcs_kernel(GrMulti m) {
    constexpr int NB = LR / 32, ROWS = HC * UC, ROW16 = NB * Q8B / 16, TILES = ROWS / 16, SPLIT = WARPS / TILES, NBW = NB / SPLIT;
    static_assert(T * UC <= THREADS && SPLIT >= 1 && NB % SPLIT == 0 && NB * Q8B % 16 == 0, "hcs up shape");
    __shared__ __align__(16) uint4 sw[ROWS][ROW16];
    __shared__ float acc_s[SPLIT][ROWS][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, d0 = blockIdx.x * UC;
    constexpr int LW = (ROWS * ROW16 + THREADS - 1) / THREADS;
    uint4 wq[LW];
#pragma unroll
    for (int i = 0; i < LW; ++i) {
        const int u = i * THREADS + t, r = u / ROW16, j = u - r * ROW16;
        if (u < ROWS * ROW16) wq[i] = __ldg(reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) ((r / UC) * N + d0 + r % UC) * NB * Q8B) + j);
    }
    const int tile = warp % TILES, sp = warp / TILES, g = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
    uint32_t b0[NBW], b1[NBW];
    float x0[NBW], x1[NBW];
#pragma unroll
    for (int i = 0; i < NBW; ++i) {
        const int b = sp * NBW + i;
        b0[i] = b1[i] = 0u; x0[i] = x1[i] = 0.0f;
        if (g < T) {
            const uint32_t* q = reinterpret_cast<const uint32_t*>(m.a[g].lo) + b * 8 + tig;
            b0[i] = q[0]; b1[i] = q[4];
        }
        if (t0 < T) x0[i] = m.a[t0].lo[LR / 4 + b];
        if (t1 < T) x1[i] = m.a[t1].lo[LR / 4 + b];
    }
    const int k = t / UC, col = d0 + t % UC;
    float rv[HC], xn[HC];
    auto store_w = [&] {
#pragma unroll
        for (int i = 0; i < LW; ++i)
            if (i * THREADS + t < ROWS * ROW16) (&sw[0][0])[i * THREADS + t] = wq[i];
    };
    if (t < T * UC) {   // this thread's output column: the streams' values, with the pending write
        const FusedGrArgs& a = m.a[k];
        float gn[HC], rs[HC], gi[HC], bo = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) { rv[s] = a.R[s * N + col]; gn[s] = a.w_norm[s * N + col]; rs[s] = a.rs[s]; gi[s] = 0.0f; }
        if (a.apply) {
            bo = a.bo_prev[col];
#pragma unroll
            for (int s = 0; s < HC; ++s) gi[s] = a.inj_prev[s];
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                rv[s] = fmaf(bo, 2.0f * sigmoidf_(gi[s] / (float) HC), rv[s]);
                a.R_out[s * N + col] = rv[s];
            }
        }
#pragma unroll
        for (int s = 0; s < HC; ++s) xn[s] = rv[s] * gn[s] * rs[s];
    }
    store_w();
    __syncthreads();
    {
        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw[tile * 16 + g]);
        const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw[tile * 16 + 8 + g]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < NBW; ++i) {
            const int b = sp * NBW + i, at = tig * 4;
            int32_t d[4] = {0, 0, 0, 0};
            gr_mma_s8_m16n8k32(d, hcs_code4(w0, b, at), hcs_code4(w1, b, at), hcs_code4(w0, b, at + 16), hcs_code4(w1, b, at + 16), b0[i], b1[i]);
            const float s0 = q8_half(q8_smem_ld16(w0 + b * Q8B)), s1 = q8_half(q8_smem_ld16(w1 + b * Q8B));
            acc[0] = fmaf(s0 * x0[i], (float) d[0], acc[0]); acc[1] = fmaf(s0 * x1[i], (float) d[1], acc[1]);
            acc[2] = fmaf(s1 * x0[i], (float) d[2], acc[2]); acc[3] = fmaf(s1 * x1[i], (float) d[3], acc[3]);
        }
        acc_s[sp][tile * 16 + g][t0] = acc[0]; acc_s[sp][tile * 16 + g][t1] = acc[1];
        acc_s[sp][tile * 16 + 8 + g][t0] = acc[2]; acc_s[sp][tile * 16 + 8 + g][t1] = acc[3];
    }
    __syncthreads();
    if (t < T * UC) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < SPLIT; ++i) dot += acc_s[i][s * UC + t % UC][k];
            sum += xn[s] * sigmoidf_(dot);
        }
        m.a[k].mixed[col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<32 / UC>(m, d0);
}

// STRATA_HC_STREAM=0|1: off / on; unset: on where it was measured (sm_86), off elsewhere.  g_hcs_count is one set of counters a
// device, so two such reads must not run at the same time on one card (the verifier's reads are on one stream).
static bool hc_stream_on() {
    static const int env = [] { const char* e = std::getenv("STRATA_HC_STREAM"); return e && e[0] ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env == 1;
    static int sm[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (sm[dev] == 0) {
        int mj = 0, mn = 0;
        cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev);
        sm[dev] = mj * 10 + mn;
    }
    return sm[dev] == 86;
}
template <int T>
static bool launch_hc_stream(const GrMulti& m, float* part, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    if (!hc_stream_on()) return false;
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_hcs_kernel<T, 256, 64><<<dim3(LR / 64, D / 256), THREADS, 0, st>>>(m, part);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_hcs_kernel<T, 8><<<N / 8, THREADS, 0, st>>>(m);
    return true;
}
#endif
