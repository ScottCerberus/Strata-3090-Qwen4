// src/kernels/cuda/dense_stream_tc.cuh - Weight-streaming INT8 Tensor Core GEMM, Q4_K, Q5_K, Q6_K and IQ4_XS, n_in = 2048 or 4096, T <= 8 (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside namespace strata::kernels in dense_i8_tc.cu.  A block copies the whole activation window into shared memory
// once; after that its warps never synchronise with each other.  Each warp streams 16-row tiles past it: the next
// superblock's weights arrive by cp.async while the current one is multiplied, across tile borders too, so activation
// reads stay small next to the weight bytes whatever the matrix height.  A warp sums its whole rows, so there is no reduction.
// With 4096 inputs (few rows, long ones) a block has one tile, its warps a quarter of the columns each: dense_stream_wide_kernel.
#pragma once

template <int GTYPE> struct StreamFmt;
template <> struct StreamFmt<kTypeQ5_K> { static constexpr int bytes = 176, segs = 11, stride = 176; };
template <> struct StreamFmt<kTypeQ4_K> { static constexpr int bytes = 144, segs = 9, stride = 144; };
template <> struct StreamFmt<kTypeIQ4_XS> { static constexpr int bytes = 136, segs = 9, stride = 144; };   // an odd superblock starts 8 bytes into its first segment
template <> struct StreamFmt<kTypeQ6_K> { static constexpr int bytes = 210, segs = 14, stride = 240; };   // padded: no bank conflicts

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
struct StreamX {                       // [sub-block][token]: a fragment read touches 32 different banks
    alignas(16) int8_t q[64][8][32];
    float d[64][8];                    // scale
    float s[64][8];                    // scale * sum of the quantized values (Q4_K's and Q5_K's min term)
    __device__ __forceinline__ uint32_t word(int b, int g, int tig, int half) const { return reinterpret_cast<const uint32_t*>(q[b][g])[half * 4 + tig]; }
    __device__ __forceinline__ float2 scale(int b, int tig) const { return *reinterpret_cast<const float2*>(&d[b][2 * tig]); }
    __device__ __forceinline__ float2 sum(int b, int tig) const { return *reinterpret_cast<const float2*>(&s[b][2 * tig]); }
};
struct StreamXW {                      // one superblock's activations in the lane's registers; the scales and sums of all in shared memory
    uint32_t q[8][2];
    const float (*d)[8];
    const float (*s)[8];
    __device__ __forceinline__ uint32_t word(int b, int, int, int half) const { return q[b][half]; }
    __device__ __forceinline__ float2 scale(int b, int tig) const { return *reinterpret_cast<const float2*>(&d[b][2 * tig]); }
    __device__ __forceinline__ float2 sum(int b, int tig) const { return *reinterpret_cast<const float2*>(&s[b][2 * tig]); }
};

__device__ __forceinline__ uint32_t stream_w32(const uint8_t* p, bool odd) {   // odd: p is 2 mod 4
    if (!odd) return *reinterpret_cast<const uint32_t*>(p);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}

// one superblock (8 sub-blocks from k0) of rows g and g + 8
template <bool Q5, class X>   // Q5_K, or Q4_K: the same without the fifth bits
__device__ __forceinline__ void stream_eval_qk(const uint8_t* p0, const uint8_t* p1, const X& x, int k0, int g, int tig,
                                                float (&acc)[4]) {
    auto w = [](const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
    const half2 dm0 = *reinterpret_cast<const half2*>(p0), dm1 = *reinterpret_cast<const half2*>(p1);
    const float d0 = __low2float(dm0), m0 = __high2float(dm0), d1 = __low2float(dm1), m1 = __high2float(dm1);
    const uint32_t s0[3] = {w(p0 + 4), w(p0 + 8), w(p0 + 12)}, s1[3] = {w(p1 + 4), w(p1 + 8), w(p1 + 12)};
    auto sc = [](const uint32_t (&k)[3], int b) { return b < 4 ? (k[0] >> (8 * b)) & 63u : ((k[2] >> (8 * (b - 4))) & 15u) | (((k[0] >> (8 * (b - 4) + 6)) & 3u) << 4); };
    auto mn = [](const uint32_t (&k)[3], int b) { return b < 4 ? (k[1] >> (8 * b)) & 63u : ((k[2] >> (8 * (b - 4) + 4)) & 15u) | (((k[1] >> (8 * (b - 4) + 6)) & 3u) << 4); };
    const int o = tig * 4;
    constexpr int L = Q5 ? 48 : 16;   // the low bits
    uint32_t h0l = 0, h0h = 0, h1l = 0, h1h = 0;
    if constexpr (Q5) { h0l = w(p0 + 16 + o); h0h = w(p0 + 32 + o); h1l = w(p1 + 16 + o); h1h = w(p1 + 32 + o); }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t r0l = w(p0 + L + 32 * j + o), r0h = w(p0 + L + 16 + 32 * j + o);
        const uint32_t r1l = w(p1 + L + 32 * j + o), r1h = w(p1 + L + 16 + 32 * j + o);
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int b = 2 * j + hi, sh = 4 * hi;
            auto q5 = [&](uint32_t r, uint32_t h) {
                if constexpr (Q5) return ((r >> sh) & 0x0F0F0F0Fu) | (((h >> b) & 0x01010101u) << 4);
                else return (r >> sh) & 0x0F0F0F0Fu;
            };
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, q5(r0l, h0l), q5(r1l, h1l), q5(r0h, h0h), q5(r1h, h1h), x.word(k0 + b, g, tig, 0), x.word(k0 + b, g, tig, 1));
            const float2 dx = x.scale(k0 + b, tig);
            const float2 xs = x.sum(k0 + b, tig);
            const float ds0 = d0 * (float) sc(s0, b), ms0 = m0 * (float) mn(s0, b);
            const float ds1 = d1 * (float) sc(s1, b), ms1 = m1 * (float) mn(s1, b);
            acc[0] = fmaf(ds0 * dx.x, (float) d[0], fmaf(-ms0, xs.x, acc[0]));
            acc[1] = fmaf(ds0 * dx.y, (float) d[1], fmaf(-ms0, xs.y, acc[1]));
            acc[2] = fmaf(ds1 * dx.x, (float) d[2], fmaf(-ms1, xs.x, acc[2]));
            acc[3] = fmaf(ds1 * dx.y, (float) d[3], fmaf(-ms1, xs.y, acc[3]));
        }
    }
}

template <class X>
__device__ __forceinline__ void stream_eval_iq4xs(const uint8_t* p0, const uint8_t* p1, const X& x, int k0, int g, int tig, float (&acc)[4]) {
    auto w = [](const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
    const uint32_t h0 = w(p0), h1 = w(p1), l0 = w(p0 + 4), l1 = w(p1 + 4);   // the scale and the 16 high bits; the low bits
    const float d0 = __low2float(*reinterpret_cast<const half2*>(&h0)), d1 = __low2float(*reinterpret_cast<const half2*>(&h1));
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const uint2 a0 = iq4nl_lut8(w(p0 + 8 + 16 * b + 4 * tig)), a1 = iq4nl_lut8(w(p1 + 8 + 16 * b + 4 * tig));
        int32_t d[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(d, a0.x, a1.x, a0.y, a1.y, x.word(k0 + b, g, tig, 0), x.word(k0 + b, g, tig, 1));
        const float2 dx = x.scale(k0 + b, tig);
        const float w0 = d0 * (float) ((int) (((l0 >> (4 * b)) & 15u) | (((h0 >> (16 + 2 * b)) & 3u) << 4)) - 32);
        const float w1 = d1 * (float) ((int) (((l1 >> (4 * b)) & 15u) | (((h1 >> (16 + 2 * b)) & 3u) << 4)) - 32);
        acc[0] = fmaf(w0 * dx.x, (float) d[0], acc[0]);
        acc[1] = fmaf(w0 * dx.y, (float) d[1], acc[1]);
        acc[2] = fmaf(w1 * dx.x, (float) d[2], acc[2]);
        acc[3] = fmaf(w1 * dx.y, (float) d[3], acc[3]);
    }
}

template <class X>
__device__ __forceinline__ void stream_eval_q6k(const uint8_t* p0, const uint8_t* p1, bool odd, const X& x, int k0, int g, int tig,
                                                float (&acc)[4]) {
    const float d0 = smem_ld_fp16_b2(p0 + 208), d1 = smem_ld_fp16_b2(p1 + 208);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint32_t sa0 = stream_w32(p0 + 192 + 8 * n, odd), sb0 = stream_w32(p0 + 196 + 8 * n, odd);
        const uint32_t sa1 = stream_w32(p1 + 192 + 8 * n, odd), sb1 = stream_w32(p1 + 196 + 8 * n, odd);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int o = hf * 16 + tig * 4;
            const uint32_t h0 = stream_w32(p0 + 128 + 32 * n + o, odd), h1 = stream_w32(p1 + 128 + 32 * n + o, odd);
            const uint32_t l0[2] = {stream_w32(p0 + 64 * n + o, odd), stream_w32(p0 + 64 * n + 32 + o, odd)};
            const uint32_t l1[2] = {stream_w32(p1 + 64 * n + o, odd), stream_w32(p1 + 64 * n + 32 + o, odd)};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int b = k0 + 4 * n + q, byte = 8 * (2 * (q & 1) + hf), sh = (q >> 1) * 4;
                auto q6 = [&](uint32_t l, uint32_t h) { return __vsub4(((l >> sh) & 0x0F0F0F0Fu) | (((h >> (2 * q)) & 0x03030303u) << 4), 0x20202020u); };
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, q6(l0[q & 1], h0), q6(l1[q & 1], h1), x.word(b, g, tig, hf));
                const float2 dx = x.scale(b, tig);
                const float w0 = d0 * (float) (int8_t) (((q < 2) ? sa0 : sb0) >> byte), w1 = d1 * (float) (int8_t) (((q < 2) ? sa1 : sb1) >> byte);
                acc[0] = fmaf(w0 * dx.x, (float) d[0], acc[0]);
                acc[1] = fmaf(w0 * dx.y, (float) d[1], acc[1]);
                acc[2] = fmaf(w1 * dx.x, (float) d[2], acc[2]);
                acc[3] = fmaf(w1 * dx.y, (float) d[3], acc[3]);
            }
        }
    }
}
#endif

template <int GTYPE, int W, int NS = 2>   // NS: chunks of weights held a warp, NS - 1 of them on their way
__global__ void __launch_bounds__(W * 32) dense_stream_tc_kernel(const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
                                                               float* __restrict__ y, int n_out, int T,
                                                               const uint8_t* __restrict__ weights2 = nullptr, float* __restrict__ y2 = nullptr, int n_out2 = 0) {   // a second matrix on the same input
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using F = StreamFmt<GTYPE>;
    constexpr int CH = 8;                       // superblocks a row (n_in = 2048)
    constexpr size_t RB = (size_t) CH * F::bytes;   // a multiple of 16 for every format
    __shared__ StreamX x;
    __shared__ alignas(16) uint8_t sw[W][NS][16][F::stride];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tiles1 = (n_out + 15) >> 4, tiles = tiles1 + ((n_out2 + 15) >> 4), step = (int) gridDim.x * W;

    auto stage = [&](int tile, int c, int slot) {   // superblock c of the 16 rows of a tile
        const size_t off = ((size_t) c * F::bytes) & ~(size_t) 15;
        const bool second = tile >= tiles1;
        const uint8_t* const wb = second ? weights2 : weights;
        const int t1 = second ? tile - tiles1 : tile, nr = second ? n_out2 : n_out;
        for (int i = lane; i < 16 * F::segs; i += 32) {
            const int row = i / F::segs, seg = i - row * F::segs, r = t1 * 16 + row;   // neighbours share cache lines
            const bool ok = r < nr;
            const uint8_t* src = wb + (ok ? (size_t) r * RB + off + (size_t) seg * 16u : 0);
            const unsigned dst = (unsigned) __cvta_generic_to_shared(&sw[warp][slot][row][seg * 16]);
            const int n = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int tile = (int) blockIdx.x * W + warp;
    auto ahead = [&](int c, int d, int slot) {   // stage the chunk d after chunk c of this tile
        const int k = c + d, nt = tile + (k >= CH ? step : 0);
        if (nt < tiles) stage(nt, k >= CH ? k - CH : k, slot);
        else asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int d = 0; d < NS - 1; ++d) ahead(0, d, d);
    for (int i = tid; i < 64 * 8; i += W * 32) {
        const int tk = i & 7, b = i >> 3;
        uint32_t* q = reinterpret_cast<uint32_t*>(x.q[b][tk]);
        if (tk < T) {
            const Q81Block& k = xq[(size_t) tk * 64 + b];
            const uint32_t* s = reinterpret_cast<const uint32_t*>(k.qs);
            const float d = __low2float(k.ds);
            int sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { const uint32_t v = s[j]; q[j] = v; sum = __dp4a(0x01010101, (int) v, sum); }
            x.d[b][tk] = d;
            x.s[b][tk] = d * (float) sum;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) q[j] = 0u;
            x.d[b][tk] = 0.0f;
            x.s[b][tk] = 0.0f;
        }
    }
    __syncthreads();

    int slot = 0;
    for (; tile < tiles; tile += step) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < CH; ++c, slot = slot + 1 == NS ? 0 : slot + 1) {
            ahead(c, NS - 1, slot == 0 ? NS - 1 : slot - 1);
            if constexpr (NS == 2)      asm volatile("cp.async.wait_group 1;" ::: "memory");
            else if constexpr (NS == 3) asm volatile("cp.async.wait_group 2;" ::: "memory");
            else                        asm volatile("cp.async.wait_group 3;" ::: "memory");
            __syncwarp();
            const int o = (c * F::bytes) & 15, k0 = c * 8;
            const uint8_t* p0 = sw[warp][slot][g] + o;
            const uint8_t* p1 = sw[warp][slot][g + 8] + o;
            if constexpr (GTYPE == kTypeQ5_K || GTYPE == kTypeQ4_K) stream_eval_qk<GTYPE == kTypeQ5_K>(p0, p1, x, k0, g, tig, acc);
            else if constexpr (GTYPE == kTypeIQ4_XS)                stream_eval_iq4xs(p0, p1, x, k0, g, tig, acc);
            else                                                    stream_eval_q6k(p0, p1, (c & 1) != 0, x, k0, g, tig, acc);
            __syncwarp();
        }
        const bool second = tile >= tiles1;
        float* const yo = second ? y2 : y;
        const int no = second ? n_out2 : n_out;
        const int r0 = (second ? tile - tiles1 : tile) * 16 + g, r1 = r0 + 8, t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < T) {
            if (r0 < no) yo[(size_t) t0 * no + r0] = acc[0];
            if (r1 < no) yo[(size_t) t0 * no + r1] = acc[2];
        }
        if (t1 < T) {
            if (r0 < no) yo[(size_t) t1 * no + r0] = acc[1];
            if (r1 < no) yo[(size_t) t1 * no + r1] = acc[3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T; (void) weights2; (void) y2; (void) n_out2;
#endif
}

// n_in = 4096: a block has one tile of 16 rows and each of its 4 warps 4 of the 16 superblocks; the codes of the activations are read
// from global memory (the blocks of an SM share them in L1), their scales and sums are in shared memory.
template <int GTYPE, int NS>
__global__ void __launch_bounds__(128) dense_stream_wide_kernel(const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
                                                                float* __restrict__ y, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using F = StreamFmt<GTYPE>;
    constexpr int CH = 16, W = 4, CW = CH / W;
    constexpr size_t RB = (size_t) CH * F::bytes;
    __shared__ float xd[CH * 8][8], xs[CH * 8][8];
    __shared__ alignas(16) uint8_t sw[W][NS][16][F::stride];
    __shared__ float red[W][16][8];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3, row0 = (int) blockIdx.x * 16;
    auto stage = [&](int i, int slot) {   // this warp's superblock i
        const int c = warp * CW + i;
        const size_t off = ((size_t) c * F::bytes) & ~(size_t) 15;
        for (int u = lane; u < 16 * F::segs; u += 32) {
            const int row = u / F::segs, seg = u - row * F::segs, r = row0 + row;
            const bool ok = r < n_out;
            const uint8_t* src = weights + (ok ? (size_t) r * RB + off + (size_t) seg * 16u : 0);
            const unsigned dst = (unsigned) __cvta_generic_to_shared(&sw[warp][slot][row][seg * 16]);
            const int n = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
        }
    };
    auto commit = [] { asm volatile("cp.async.commit_group;" ::: "memory"); };
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) { stage(i, i); commit(); }
#pragma unroll
    for (int i = 0; i < CH * 8 * 8 / 128; ++i) {
        const int u = i * 128 + tid, tk = u & 7, b = u >> 3;
        if (tk < T) {
            const Q81Block& k = xq[(size_t) tk * (CH * 8) + b];
            const uint32_t* q = reinterpret_cast<const uint32_t*>(k.qs);
            const float d = __low2float(k.ds);
            int sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = __dp4a(0x01010101, (int) q[j], sum);
            xd[b][tk] = d;
            xs[b][tk] = d * (float) sum;
        } else xd[b][tk] = xs[b][tk] = 0.0f;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const Q81Block* const xg = xq + (size_t) min(g, T - 1) * (CH * 8) + warp * CW * 8;   // a token past the window: its products meet a scale of zero
    StreamXW x;
    int slot = 0;
#pragma unroll
    for (int i = 0; i < CW; ++i, slot = slot + 1 == NS ? 0 : slot + 1) {
        if (i + NS - 1 < CW) stage(i + NS - 1, slot == 0 ? NS - 1 : slot - 1);
        commit();
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t* q = reinterpret_cast<const uint32_t*>(xg[i * 8 + b].qs);
            x.q[b][0] = q[tig];
            x.q[b][1] = q[4 + tig];
        }
        if constexpr (NS == 2)      asm volatile("cp.async.wait_group 1;" ::: "memory");
        else if constexpr (NS == 3) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else                        asm volatile("cp.async.wait_group 3;" ::: "memory");
        if (i == 0) __syncthreads();
        else __syncwarp();
        const int c = warp * CW + i, o = (c * F::bytes) & 15;
        const uint8_t* p0 = sw[warp][slot][g] + o;
        const uint8_t* p1 = sw[warp][slot][g + 8] + o;
        x.d = &xd[c * 8];
        x.s = &xs[c * 8];
        if constexpr (GTYPE == kTypeQ5_K || GTYPE == kTypeQ4_K) stream_eval_qk<GTYPE == kTypeQ5_K>(p0, p1, x, 0, g, tig, acc);
        else if constexpr (GTYPE == kTypeIQ4_XS)                stream_eval_iq4xs(p0, p1, x, 0, g, tig, acc);
        else                                                    stream_eval_q6k(p0, p1, (c & 1) != 0, x, 0, g, tig, acc);
        __syncwarp();
    }
    red[warp][g][2 * tig] = acc[0];     red[warp][g][2 * tig + 1] = acc[1];
    red[warp][g + 8][2 * tig] = acc[2]; red[warp][g + 8][2 * tig + 1] = acc[3];
    __syncthreads();
    const int row = tid >> 3, tk = tid & 7;
    if (tk < T && row0 + row < n_out)
        y[(size_t) tk * n_out + row0 + row] = (red[0][row][tk] + red[1][row][tk]) + (red[2][row][tk] + red[3][row][tk]);
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T;
#endif
}

// true when the kernel covers this call.  STRATA_DENSE_STREAM=0 turns it off; _W (2 - 4 warps a block) and _P (tiles a warp) are for tuning.
static bool dense_stream_tc_launch(int type, const uint8_t* w, const Q81Block* xq, float* y, int n_in, int n_out, int T, cudaStream_t s) {
#if !defined(__HIPCC__)
    auto env = [](const char* n, int d) { const char* e = std::getenv(n); return e != nullptr && e[0] != '\0' ? std::atoi(e) : d; };
    static const bool on = strata::core::tuned_switch("STRATA_DENSE_STREAM"), by_hand = env("STRATA_DENSE_STREAM", 0) != 0;
    static const int ew = env("STRATA_DENSE_STREAM_W", 0), ep = env("STRATA_DENSE_STREAM_P", 0);
    const bool q4 = type == kTypeQ4_K || type == kTypeIQ4_XS;
    if (!on || T > 8 || (n_in != 2048 && n_in != 4096) || (type != kTypeQ5_K && type != kTypeQ6_K && !q4) || ((uintptr_t) w & 15u) != 0 || !(by_hand ? current_cc() >= 80 : strata::core::tuned_card())) return false;
    if (n_in == 4096) {
        const unsigned gw = (unsigned) ((n_out + 15) / 16);
        if (type == kTypeQ5_K)      dense_stream_wide_kernel<kTypeQ5_K, 3><<<gw, 128, 0, s>>>(w, xq, y, n_out, T);
        else if (type == kTypeQ6_K) dense_stream_wide_kernel<kTypeQ6_K, 2><<<gw, 128, 0, s>>>(w, xq, y, n_out, T);
        else if (type == kTypeQ4_K) dense_stream_wide_kernel<kTypeQ4_K, 3><<<gw, 128, 0, s>>>(w, xq, y, n_out, T);
        else                        dense_stream_wide_kernel<kTypeIQ4_XS, 3><<<gw, 128, 0, s>>>(w, xq, y, n_out, T);
        return true;
    }
    if (q4) {
        const unsigned g4 = (unsigned) ((((n_out + 15) / 16) + 4 * std::max(ep, 1) - 1) / (4 * std::max(ep, 1)));
        if (type == kTypeQ4_K) dense_stream_tc_kernel<kTypeQ4_K, 4><<<g4, 128, 0, s>>>(w, xq, y, n_out, T);
        else                   dense_stream_tc_kernel<kTypeIQ4_XS, 4><<<g4, 128, 0, s>>>(w, xq, y, n_out, T);
        return true;
    }
    const int tiles = (n_out + 15) / 16, W = ew ? ew : (type == kTypeQ5_K ? 4 : 3);   // a block's shared memory is at most 48 KiB: 4 warps of Q5_K, 3 of Q6_K
    const int P = ep ? ep : (type == kTypeQ5_K && tiles >= 512 ? 2 : 1);   // measured on an RTX 3090
    const unsigned grid = (unsigned) ((tiles + W * P - 1) / (W * P));
    if (type == kTypeQ5_K) {
        if (W == 2)      dense_stream_tc_kernel<kTypeQ5_K, 2><<<grid, 64, 0, s>>>(w, xq, y, n_out, T);
        else if (W == 3) dense_stream_tc_kernel<kTypeQ5_K, 3><<<grid, 96, 0, s>>>(w, xq, y, n_out, T);
        else             dense_stream_tc_kernel<kTypeQ5_K, 4><<<grid, 128, 0, s>>>(w, xq, y, n_out, T);
    } else {
        if (W == 2)      dense_stream_tc_kernel<kTypeQ6_K, 2><<<grid, 64, 0, s>>>(w, xq, y, n_out, T);
        else             dense_stream_tc_kernel<kTypeQ6_K, 3><<<grid, 96, 0, s>>>(w, xq, y, n_out, T);
    }
    return true;
#else
    (void) type; (void) w; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T; (void) s;
    return false;
#endif
}

// two Q4_K, Q5_K or IQ4_XS matrices on the same input in one launch (a recurrent layer's q / k / v and its output gate)
static bool dense_stream_tc_launch2(int type, const uint8_t* w, float* y, int n_out, const uint8_t* w2, float* y2, int n_out2, const Q81Block* xq, int n_in, int T, cudaStream_t s) {
#if !defined(__HIPCC__)
    auto env = [](const char* n, int d) { const char* e = std::getenv(n); return e != nullptr && e[0] != '\0' ? std::atoi(e) : d; };
    static const bool on = strata::core::tuned_switch("STRATA_DENSE_STREAM") && env("STRATA_DENSE_STREAM_PAIR", 1) != 0;
    if (!on || T < 2 || T > 8 || n_in != 2048 || (type != kTypeQ5_K && type != kTypeQ4_K && type != kTypeIQ4_XS) || (((uintptr_t) w | (uintptr_t) w2) & 15u) != 0 || !strata::core::tuned_card() || n_out % 16 || n_out2 % 16) return false;
    const int tiles = (n_out + n_out2) / 16;
    const unsigned grid = (unsigned) std::min((tiles + 3) / 4, env("STRATA_DENSE_STREAM_PAIR_GRID", 82));   // one block an SM: two share its L1 and lose a quarter
    if (type == kTypeQ5_K)      dense_stream_tc_kernel<kTypeQ5_K, 4><<<grid, 128, 0, s>>>(w, xq, y, n_out, T, w2, y2, n_out2);
    else if (type == kTypeQ4_K) dense_stream_tc_kernel<kTypeQ4_K, 4><<<grid, 128, 0, s>>>(w, xq, y, n_out, T, w2, y2, n_out2);
    else                        dense_stream_tc_kernel<kTypeIQ4_XS, 4><<<grid, 128, 0, s>>>(w, xq, y, n_out, T, w2, y2, n_out2);
    return true;
#else
    (void) type; (void) w; (void) y; (void) n_out; (void) w2; (void) y2; (void) n_out2; (void) xq; (void) n_in; (void) T; (void) s;
    return false;
#endif
}
