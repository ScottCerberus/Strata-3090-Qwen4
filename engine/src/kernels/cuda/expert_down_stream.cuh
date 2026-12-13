// src/kernels/cuda/expert_down_stream.cuh - the routed experts' down projection, Q4_K and IQ3_S, n_ff = 512, up to 8 entries a group (sm_86).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside an anonymous namespace in iq_kernels.cu.  One block an SM: it walks units of 64 rows of one group (a warp: 16 rows),
// the next superblocks' weights and the next unit's activations arriving by cp.async while the current ones are multiplied on the
// Tensor Cores.  The read of the weights then runs at the memory's speed instead of waiting for each row's loads.
#pragma once

#if !defined(__HIPCC__)
namespace down_stream {
constexpr int kW = 4, kNS = 3, kSB = 2, kGroups = 64, kXRow = 592;   // kXRow: 16 q8_1 blocks of 36 bytes and padding (bank conflicts)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void mma32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__global__ void __launch_bounds__(kW * 32) down_stream_q4k_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                                  const block_q8_1* __restrict__ hq, size_t down_off, int n_embd, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_trigger();
    pdl_wait();
    __shared__ alignas(16) uint8_t sw[kW][kNS][16][144];
    __shared__ alignas(16) uint8_t sx[2][8][kXRow];
    __shared__ float sd[16][8], ss[16][8];
    __shared__ unsigned long long gp[kGroups];
    __shared__ int32_t gs[kGroups + 1], gd[kGroups];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int ng = min(*n_groups, kGroups), per = n_embd / 64, units = ng * per, step = gridDim.x;
    if (tid < ng) gp[tid] = grp_ptr[tid];
    if (tid <= ng) gs[tid] = grp_start[tid];
    if (tid < kGroups) gd[tid] = ent_dst[tid];
    __syncthreads();
    auto stage = [&](int u, int c, int slot, int xs) {   // superblock c of this warp's 16 rows; with c = 0 the unit's activations
        if (u < units) {
            const int q = u / per, r = (u % per) * 64 + warp * 16;
            const uint8_t* w = reinterpret_cast<const uint8_t*>(gp[q]) + down_off + (size_t) r * (kSB * 144) + c * 144;
            for (int i = lane; i < 16 * 9; i += 32) { const int row = i / 9, at = (i - row * 9) * 16; cp16(&sw[warp][slot][row][at], w + (size_t) row * (kSB * 144) + at, true); }   // neighbours share cache lines
            if (c == 0) {
                const int e0 = gs[q], ne = gs[q + 1] - e0;
                const uint8_t* x = reinterpret_cast<const uint8_t*>(hq + (size_t) e0 * 16);
                for (int i = tid; i < 8 * 36; i += kW * 32) { const int e = i / 36, at = (i - e * 36) * 16; cp16(&sx[xs][e][at], x + (size_t) e * 576 + at, e < ne); }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int u = blockIdx.x, slot = 0, xs = 0;
    stage(u, 0, 0, 0);
    stage(u, 1, 1, 0);
    for (; u < units; u += step, xs ^= 1) {
        const int q = u / per, e0 = gs[q], ne = gs[q + 1] - e0;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int c = 0; c < kSB; ++c) {
            if (c == 0) __syncthreads();   // every warp is done with the other activations
            stage(u + step, c, slot == 0 ? 2 : slot - 1, xs ^ 1);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
            if (c == 0) {
                __syncthreads();
                const int b = tid & 15, e = tid >> 4;
                const uint32_t* p = reinterpret_cast<const uint32_t*>(&sx[xs][e][b * 36]);
                int sum = 0;
#pragma unroll
                for (int j = 1; j < 9; ++j) sum = __dp4a(0x01010101, (int) p[j], sum);
                const float d = __low2float(*reinterpret_cast<const half2*>(p));
                sd[b][e] = d;
                ss[b][e] = d * (float) sum;
                __syncthreads();
            } else __syncwarp();
            auto w = [](const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
            const uint8_t *p0 = sw[warp][slot][g], *p1 = sw[warp][slot][g + 8];
            const half2 dm0 = *reinterpret_cast<const half2*>(p0), dm1 = *reinterpret_cast<const half2*>(p1);
            const float d0 = __low2float(dm0), m0 = __high2float(dm0), d1 = __low2float(dm1), m1 = __high2float(dm1);
            const uint32_t s0[3] = {w(p0 + 4), w(p0 + 8), w(p0 + 12)}, s1[3] = {w(p1 + 4), w(p1 + 8), w(p1 + 12)};
            auto sc = [](const uint32_t (&k)[3], int b) { return b < 4 ? (k[0] >> (8 * b)) & 63u : ((k[2] >> (8 * (b - 4))) & 15u) | (((k[0] >> (8 * (b - 4) + 6)) & 3u) << 4); };
            auto mn = [](const uint32_t (&k)[3], int b) { return b < 4 ? (k[1] >> (8 * b)) & 63u : ((k[2] >> (8 * (b - 4) + 4)) & 15u) | (((k[1] >> (8 * (b - 4) + 6)) & 3u) << 4); };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int o = 16 + 32 * j + 4 * tig;
                const uint32_t r0l = w(p0 + o), r0h = w(p0 + o + 16), r1l = w(p1 + o), r1h = w(p1 + o + 16);
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int b = 2 * j + hi, sh = 4 * hi, k = c * 8 + b;
                    const uint32_t* xb = reinterpret_cast<const uint32_t*>(&sx[xs][g][k * 36 + 4]);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma32(d, (r0l >> sh) & 0x0F0F0F0Fu, (r1l >> sh) & 0x0F0F0F0Fu, (r0h >> sh) & 0x0F0F0F0Fu, (r1h >> sh) & 0x0F0F0F0Fu, xb[tig], xb[4 + tig]);
                    const float2 dx = *reinterpret_cast<const float2*>(&sd[k][2 * tig]);
                    const float2 xm = *reinterpret_cast<const float2*>(&ss[k][2 * tig]);
                    const float ds0 = d0 * (float) sc(s0, b), ms0 = m0 * (float) mn(s0, b);
                    const float ds1 = d1 * (float) sc(s1, b), ms1 = m1 * (float) mn(s1, b);
                    acc[0] = fmaf(ds0 * dx.x, (float) d[0], fmaf(-ms0, xm.x, acc[0]));
                    acc[1] = fmaf(ds0 * dx.y, (float) d[1], fmaf(-ms0, xm.y, acc[1]));
                    acc[2] = fmaf(ds1 * dx.x, (float) d[2], fmaf(-ms1, xm.x, acc[2]));
                    acc[3] = fmaf(ds1 * dx.y, (float) d[3], fmaf(-ms1, xm.y, acc[3]));
                }
            }
            __syncwarp();
            slot = slot == 2 ? 0 : slot + 1;
        }
        const int r = (u % per) * 64 + warp * 16 + g, t = 2 * tig;
        if (t < ne) { float* o = out + (size_t) gd[e0 + t] * n_embd + r; o[0] = acc[0]; o[8] = acc[2]; }
        if (t + 1 < ne) { float* o = out + (size_t) gd[e0 + t + 1] * n_embd + r; o[0] = acc[1]; o[8] = acc[3]; }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) hq; (void) down_off; (void) n_embd; (void) out;
#endif
}

// The same walk for IQ3_S (110 bytes a superblock, a warp's 16 rows are 3520 bytes without a gap).  A lane takes neighbouring groups of
// four weights, 8 inputs in a row, so one 16-bit load has both codes and one byte both sign nibbles; the activations' words are read in that order.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// four weights with the signs in bits 0 - 3 (HI = 0) or 4 - 7 of n.  The product puts each sign in a byte's top bit, the permute spreads it
// over the byte, and for an odd v flipping every bit but the lowest is the negation.
template <int HI>
__device__ __forceinline__ uint32_t iq3s_signed(uint32_t v, uint32_t n) {
    const uint32_t t = HI ? (n & 0xF0u) * 0x01020408u : (n & 0x0Fu) * 0x10204080u;
    uint32_t m;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(m) : "r"(t));
    return v ^ (m & 0xFEFEFEFEu);
}
// an integer below 2^22 added to the bits of 1.5 * 2^23 is that float plus the integer: an addition instead of a conversion
constexpr int32_t kMagic = 0x4B400000;
__device__ __forceinline__ float unmagic(int32_t v) { return __int_as_float(v) - 12582912.0f; }
// PAIRS pairs of sub-blocks from pair j0 of one superblock, rows g and g + 8: x(b, half) the activation words, dx(b) the two tokens' scales
template <int PAIRS, class XW, class DX>
__device__ __forceinline__ void iq3s_eval(const uint8_t* p0, const uint8_t* p1, const uint32_t* grid, int tig, int j0, XW x, DX dx, float (&acc)[4]) {
    auto h = [](const uint8_t* p) { return (uint32_t) *reinterpret_cast<const uint16_t*>(p); };
    const float d0 = __half2float(__ushort_as_half((uint16_t) h(p0))), d1 = __half2float(__ushort_as_half((uint16_t) h(p1)));
    const uint32_t s0 = h(p0 + 106) | h(p0 + 108) << 16, s1 = h(p1 + 106) | h(p1 + 108) << 16;
#pragma unroll
    for (int jj = 0; jj < PAIRS; ++jj) {
        const int j = j0 + jj;
        const uint32_t q0 = h(p0 + 66 + 2 * j) >> (2 * tig), q1 = h(p1 + 66 + 2 * j) >> (2 * tig);   // the codes' ninth bits
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = 2 * j + i;
            const uint32_t c0 = h(p0 + 2 + 8 * b + 2 * tig), c1 = h(p1 + 2 + 8 * b + 2 * tig), n0 = p0[74 + 4 * b + tig], n1 = p1[74 + 4 * b + tig];
            const uint32_t e0 = q0 >> (8 * i), e1 = q1 >> (8 * i);
            int32_t d[4] = {kMagic, kMagic, kMagic, kMagic};
            mma32(d, iq3s_signed<0>(grid[(c0 & 255u) | (e0 & 1u) << 8], n0), iq3s_signed<0>(grid[(c1 & 255u) | (e1 & 1u) << 8], n1),
                     iq3s_signed<1>(grid[(c0 >> 8) | (e0 & 2u) << 7], n0), iq3s_signed<1>(grid[(c1 >> 8) | (e1 & 2u) << 7], n1), x(b, 0), x(b, 1));
            const float w0 = d0 * unmagic(kMagic + 1 + 2 * (int) ((s0 >> (4 * b)) & 15u)), w1 = d1 * unmagic(kMagic + 1 + 2 * (int) ((s1 >> (4 * b)) & 15u));
            const float2 xs = dx(b);
            acc[0] = fmaf(w0 * xs.x, unmagic(d[0]), acc[0]);
            acc[1] = fmaf(w0 * xs.y, unmagic(d[1]), acc[1]);
            acc[2] = fmaf(w1 * xs.x, unmagic(d[2]), acc[2]);
            acc[3] = fmaf(w1 * xs.y, unmagic(d[3]), acc[3]);
        }
    }
}
#endif

template <int NS>   // tiles of weights held a warp
__global__ void __launch_bounds__(kW * 32) down_stream_iq3s_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                                   const block_q8_1* __restrict__ hq, size_t down_off, int n_embd, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_trigger();
    pdl_wait();
    constexpr int kRow = kSB * 110, kTile = 16 * kRow;
    __shared__ alignas(16) uint8_t sw[kW][NS][kTile];
    __shared__ alignas(16) uint8_t sx[NS][8][kXRow];
    __shared__ uint32_t grid[512];
    __shared__ float sd[16][8];
    __shared__ unsigned long long gp[kGroups];
    __shared__ int32_t gs[kGroups + 1], gd[kGroups];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int ng = min(*n_groups, kGroups), per = n_embd / 64, units = ng * per, step = gridDim.x;
    if (tid < ng) gp[tid] = grp_ptr[tid];
    if (tid <= ng) gs[tid] = grp_start[tid];
    if (tid < kGroups) gd[tid] = ent_dst[tid];
#pragma unroll
    for (int i = tid; i < 512; i += kW * 32) grid[i] = iq3s_grid[i];
    __syncthreads();
    auto stage = [&](int u, int slot) {   // this warp's 16 rows and the unit's activations
        if (u < units) {
            const int q = u / per;
            const uint8_t* w = reinterpret_cast<const uint8_t*>(gp[q]) + down_off + (size_t) ((u % per) * 4 + warp) * kTile;
            for (int i = lane * 16; i < kTile; i += 32 * 16) cp16(&sw[warp][slot][i], w + i, true);
            const int e0 = gs[q], ne = gs[q + 1] - e0;
            const uint8_t* x = reinterpret_cast<const uint8_t*>(hq + (size_t) e0 * 16);
            for (int i = tid; i < 8 * 36; i += kW * 32) { const int e = i / 36, at = (i - e * 36) * 16; cp16(&sx[slot][e][at], x + (size_t) e * 576 + at, e < ne); }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int u = blockIdx.x, slot = 0;
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) stage(u + i * step, i);
    for (; u < units; u += step, slot = slot + 1 == NS ? 0 : slot + 1) {
        const int q = u / per, e0 = gs[q], ne = gs[q + 1] - e0;
        __syncthreads();   // every warp is done with the activations this replaces
        stage(u + (NS - 1) * step, slot == 0 ? NS - 1 : slot - 1);
        if constexpr (NS == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else                   asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        { const int b = tid & 15, e = tid >> 4; sd[b][e] = __low2float(*reinterpret_cast<const half2*>(&sx[slot][e][b * 36])); }
        __syncthreads();
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int c = 0; c < kSB; ++c)
            iq3s_eval<4>(&sw[warp][slot][g * kRow + c * 110], &sw[warp][slot][(g + 8) * kRow + c * 110], grid, tig, 0,
                      [&](int b, int half) { return *reinterpret_cast<const uint32_t*>(&sx[slot][g][(c * 8 + b) * 36 + 4 + 8 * tig + 4 * half]); },
                      [&](int b) { return *reinterpret_cast<const float2*>(&sd[c * 8 + b][2 * tig]); }, acc);
        const int r = (u % per) * 64 + warp * 16 + g, t = 2 * tig;
        if (t < ne) { float* o = out + (size_t) gd[e0 + t] * n_embd + r; o[0] = acc[0]; o[8] = acc[2]; }
        if (t + 1 < ne) { float* o = out + (size_t) gd[e0 + t + 1] * n_embd + r; o[0] = acc[1]; o[8] = acc[3]; }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) hq; (void) down_off; (void) n_embd; (void) out;
#endif
}

// ---- gate / up, IQ3_S, n_embd = 2048: a block holds the window's activations once and walks units of 32 gate and 32 up rows of one expert
// (16 of them a pair of warps, each half of the sub-blocks), then SwiGLU and q8_1 of the unit's 32 values an entry, as native_gu_fused_kernel does.
constexpr int kGuT = 256;
template <int NS>
__global__ void __launch_bounds__(kGuT) gu_stream_iq3s_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                              const block_q8_1* __restrict__ X, size_t up_off, int T, block_q8_1* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_trigger();
    pdl_wait();
    constexpr int CH = 8, kUnits = 16, kSeg = 8, kStride = 144;   // superblocks a row; units an expert (n_ff 512); 128 bytes hold 110 at any offset, 16 more keep the rows in different banks
    __shared__ alignas(16) uint8_t sw[kW][NS][16][kStride];
    __shared__ alignas(16) int8_t sx[64][8][32];
    __shared__ float sd[64][8];
    __shared__ uint32_t grid[512];
    __shared__ float res[kW][8][16];
    __shared__ unsigned long long gp[kGroups];
    __shared__ int32_t gs[kGroups + 1];
    __shared__ uint8_t gt[kGroups];
    const int tid = threadIdx.x, warp = (tid >> 5) & 3, half = tid >> 7, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int ng = min(*n_groups, kGroups), units = ng * kUnits, step = gridDim.x;
    if (tid < ng) gp[tid] = grp_ptr[tid];
    if (tid <= ng) gs[tid] = grp_start[tid];
    if (tid < kGroups) gt[tid] = (uint8_t) ent_tok[tid];
#pragma unroll
    for (int i = tid; i < 512; i += kGuT) grid[i] = iq3s_grid[i];
    for (int i = tid; i < 64 * 8; i += kGuT) {
        const int t = i & 7, b = i >> 3;
        if (t < T) {
            const block_q8_1& k = X[(size_t) t * 64 + b];
            const uint32_t* v = reinterpret_cast<const uint32_t*>(k.qs);
            sd[b][t] = __low2float(k.ds);
#pragma unroll
            for (int j = 0; j < 8; ++j) reinterpret_cast<uint32_t*>(sx[b][t])[j] = v[j];
        } else sd[b][t] = 0.0f;
    }
    auto stage = [&](int u, int c, int slot) {
        if (u < units) {
            const uint8_t* e = reinterpret_cast<const uint8_t*>(gp[u / kUnits]) + (size_t) (u % kUnits) * (32 * CH * 110) + ((c * 110) & ~15);
            for (int i = tid; i < kW * 16 * kSeg; i += kGuT) {
                const int seg = i & (kSeg - 1), row = (i >> 3) & 15, tl = i >> 7;   // neighbours share cache lines
                cp16(&sw[tl][slot][row][seg * 16], e + (tl >= 2 ? up_off : 0) + ((tl & 1) * 16 + row) * (CH * 110) + seg * 16, true);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    __syncthreads();
    int u = blockIdx.x, slot = 0;
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) stage(u, i, i);
    for (; u < units; u += step) {
        const int q = u / kUnits, e0 = gs[q], ne = gs[q + 1] - e0;
        const int tk = gt[e0 + min(g, ne - 1)], t0 = gt[e0 + min(2 * tig, ne - 1)], t1 = gt[e0 + min(2 * tig + 1, ne - 1)];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 2
        for (int c = 0; c < CH; ++c) {
            constexpr int A = NS - 1;
            stage(c + A < CH ? u : u + step, (c + A) & 7, slot == 0 ? NS - 1 : slot - 1);
            if constexpr (NS == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else                   asm volatile("cp.async.wait_group 2;" ::: "memory");
            __syncthreads();
            const int o = (c * 110) & 15;
            iq3s_eval<2>(sw[warp][slot][g] + o, sw[warp][slot][g + 8] + o, grid, tig, 2 * half,
                         [&](int b, int h) { return reinterpret_cast<const uint32_t*>(sx[c * 8 + b][tk])[2 * tig + h]; },
                         [&](int b) { return make_float2(sd[c * 8 + b][t0], sd[c * 8 + b][t1]); }, acc);
            __syncthreads();
            slot = slot + 1 == NS ? 0 : slot + 1;
        }
        float (&rs)[8][16] = res[warp];
        if (half == 1) { rs[2 * tig][g] = acc[0]; rs[2 * tig + 1][g] = acc[1]; rs[2 * tig][g + 8] = acc[2]; rs[2 * tig + 1][g + 8] = acc[3]; }
        __syncthreads();
        if (half == 0) { rs[2 * tig][g] += acc[0]; rs[2 * tig + 1][g] += acc[1]; rs[2 * tig][g + 8] += acc[2]; rs[2 * tig + 1][g + 8] += acc[3]; }
        __syncthreads();
        const int e = half * 4 + warp;
        if (e < ne) {
            const float gg = res[lane >> 4][e][lane & 15], uu = res[2 + (lane >> 4)][e][lane & 15];
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            block_q8_1* y = hq + (size_t) (e0 + e) * 16 + (u % kUnits);
            y->qs[lane] = q8_1_quant(xi, d, amax);
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        __syncthreads();   // res is free again
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok; (void) X; (void) up_off; (void) T; (void) hq;
#endif
}

inline bool on_this_card(int env) {
    if (env == 0) return false;
    if (env > 0) return true;
    int dev = 0, mj = 0, mi = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && mj * 10 + mi == 86;
}

// STRATA_GU_STREAM=0|1; unset: on for compute capability 8.6 and a listed model.  `cap_entries` / 8 experts a token is the window.
bool launch_gu(const NativeExpertLayout& L, int64_t cap_groups, int64_t cap_entries, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, block_q8_1* hq) {
    auto num = [](const char* n, int d) { const char* v = std::getenv(n); return v == nullptr || v[0] == '\0' ? d : std::atoi(v); };
    static const int env = num("STRATA_GU_STREAM", -1), grid = std::max(1, num("STRATA_GU_STREAM_GRID", 164));
    if (env < 0 && !strata::core::tuned_model_flag()) return false;   // strata/core/tuned_model.hpp
    if (env == 0 || L.gu_type != 21 || L.n_ff != 512 || L.n_embd != 2048 || L.gu_row != 8 * 110 || L.had_block > 0 || L.gu_nib || L.tail_off || L.up_off % 16 != 0 ||
        L.bytes % 16 != 0 || cap_groups > kGroups || cap_entries > kGroups || cap_entries < 8 || cap_entries % 8 != 0 || !on_this_card(env)) return false;
    launch_pdl(gu_stream_iq3s_kernel<2>, dim3((unsigned) grid), dim3(kGuT), 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L.up_off, (int) (cap_entries / 8), hq);
    return true;
}

// STRATA_DOWN_STREAM=0|1; unset: on for compute capability 8.6
bool launch(const NativeExpertLayout& L, int64_t cap_groups, int64_t cap_entries, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
            const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    static const int env = [] { const char* v = std::getenv("STRATA_DOWN_STREAM"); return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v); }();
    static const int grid = [] { const char* v = std::getenv("STRATA_DOWN_STREAM_GRID"); return v == nullptr || v[0] == '\0' ? 164 : std::max(1, std::atoi(v)); }();
    if (env < 0 && !strata::core::tuned_model_flag()) return false;   // strata/core/tuned_model.hpp
    if (env == 0 || (L.d_type != 12 && L.d_type != 21) || L.n_ff != 512 || L.n_embd % 64 != 0 || L.d_row != kSB * (L.d_type == 12 ? 144 : 110) || L.had_block > 0 || L.down_off % 16 != 0 || L.bytes % 16 != 0 ||
        cap_groups > kGroups || cap_entries > kGroups) return false;
    if (!on_this_card(env)) return false;
    if (L.d_type == 21) {
        launch_pdl(down_stream_iq3s_kernel<2>, dim3((unsigned) grid), dim3(kW * 32), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L.down_off, (int) L.n_embd, out);
        return true;
    }
    launch_pdl(down_stream_q4k_kernel, dim3((unsigned) grid), dim3(kW * 32), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L.down_off, (int) L.n_embd, out);
    return true;
}
}  // namespace down_stream
#endif
