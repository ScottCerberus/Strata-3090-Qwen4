// shared_stream_tc.cuh - the shared expert of a short window (1 - 8 tokens, Q8_0 gate / up / down) in two launches:
//   1. quantize x + gate + up + SwiGLU + quantize h: 32 rows of h and a quarter of the input a block; the last block of a row group finishes it
//   2. down: 32 output rows a block, the whole rows staged at once
// instead of quantize, the gate / up pair, SwiGLU + quantize and down.  Same per-row order of operations as sh_mma_q8_256's callers.
// Included by shared_expert.cu inside namespace sh_w64_tc.  STRATA_SH_STREAM_TC=0 / 1; unset = on for compute capability 8.6 (measured on an RTX 3090).

struct ShSlot {
    alignas(16) uint8_t w[64 * kRowChunkB];
    alignas(16) int8_t q[kBN * kXRowStride];
    float d[kBN * 8];
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void sh_cp16(void* dst, const void* src) {
    const unsigned p = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(p), "l"(src) : "memory");
}
#endif

// native_quantize_q8_1's rounding with its fast division (native_mmvq.cu is compiled with --use_fast_math)
__device__ __forceinline__ int sh_q8(float x, float d, float amax) {
    return amax == 0.0f ? 0 : max(-127, min(127, (int) roundf(__fdividef(x, d))));
}

constexpr int kShKS = 4;                                // the blocks that share a row group's 8 K-chunks, two each
__device__ float g_sh_part[16][kShKS][2][kBN][32];      // their partial sums: [row group][block][gate / up][token][row]
__device__ unsigned g_sh_count[16];                     // blocks done; the last of each kShKS adds the partials.  One shared expert at a time on a card.

__global__ void __launch_bounds__(128) sh_gu_stream_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, const float* __restrict__ x,
                                                          ShQ81Block* __restrict__ hq, int n_embd, int n_ff, int T) {   // 2048 -> 512
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ ShSlot sl[2];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int rg = (int) blockIdx.y, ks = (int) blockIdx.x, c0 = ks * 2;
    const size_t rb = 8 * (size_t) kRowChunkB;
    const uint8_t* const base = (warp < 2 ? wg : wu) + (size_t) (rg * 32 + (warp & 1) * 16) * rb + (size_t) c0 * kRowChunkB;
    for (int i = lane; i < 16 * 34; i += 32) {
        const int row = i / 34, seg = i - row * 34, c = seg >= 17;   // neighbours share cache lines
        sh_cp16(sl[c].w + (warp * 16 + row) * kRowChunkB + (seg - 17 * c) * 16, base + (size_t) row * rb + seg * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    // x: 8 tokens x 16 sub-blocks of 32 values, 8 lanes each; every load is issued before the first is used
    float4 v[8];
    const int l8 = lane & 7;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tk = i, b = tid >> 3;
        v[i] = tk < T ? *reinterpret_cast<const float4*>(x + (size_t) tk * n_embd + c0 * 256 + b * 32 + l8 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = tid >> 3;
        ShSlot& S = sl[b >> 3];
        float m = fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w)));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        const float d = q8_1_finite(__fdividef(m, 127.0f));
        if (l8 == 0) S.d[i * 8 + (b & 7)] = __half2float(__float2half_rn(d));
        const uint32_t q = (uint32_t) (sh_q8(v[i].x, d, m) & 255) | ((uint32_t) (sh_q8(v[i].y, d, m) & 255) << 8) |
                           ((uint32_t) (sh_q8(v[i].z, d, m) & 255) << 16) | ((uint32_t) sh_q8(v[i].w, d, m) << 24);
        *reinterpret_cast<uint32_t*>(S.q + i * kXRowStride + (b & 7) * 32 + l8 * 4) = q;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int r = warp * 16 + g;
#pragma unroll
    for (int c = 0; c < 2; ++c) sh_mma_q8_256(sl[c].w + r * kRowChunkB, sl[c].w + (r + 8) * kRowChunkB, sl[c].q, sl[c].d, g, tig, acc);
    const int l0 = (warp & 1) * 16 + g, t0 = 2 * tig;
    float (*pt)[32] = g_sh_part[rg][ks][warp >> 1];
    if (t0 < T) { pt[t0][l0] = acc[0]; pt[t0][l0 + 8] = acc[2]; }
    if (t0 + 1 < T) { pt[t0 + 1][l0] = acc[1]; pt[t0 + 1][l0 + 8] = acc[3]; }
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (tid == 0) last = (atomicAdd(&g_sh_count[rg], 1u) + 1u) % kShKS == 0;
    __syncthreads();
    if (!last) return;
    __threadfence();
    float gi[2], ui[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        gi[i] = ui[i] = 0.0f;
        const int t = warp + 4 * i;
        if (t < T) {
            float a[kShKS], b[kShKS];
#pragma unroll
            for (int k = 0; k < kShKS; ++k) {
                a[k] = *const_cast<const volatile float*>(&g_sh_part[rg][k][0][t][lane]);
                b[k] = *const_cast<const volatile float*>(&g_sh_part[rg][k][1][t][lane]);
            }
#pragma unroll
            for (int k = 0; k < kShKS; ++k) { gi[i] += a[k]; ui[i] += b[k]; }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = warp + 4 * i;
        if (t >= T) break;
        const float xi = __fmul_rn(__fdividef(gi[i], __fadd_rn(1.0f, __expf(-gi[i]))), ui[i]);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(__fdividef(amax, 127.0f));
        ShQ81Block* o = hq + (size_t) t * 16 + rg;
        o->qs[lane] = (int8_t) sh_q8(xi, d, amax);
        if (lane == 0) o->ds = q8_1_ds(d, sum);
    }
#else
    (void) wg; (void) wu; (void) x; (void) hq; (void) n_embd; (void) n_ff; (void) T;
#endif
}

__global__ void __launch_bounds__(64) sh_down_stream_kernel(const uint8_t* __restrict__ wd, const ShQ81Block* __restrict__ hq, float* __restrict__ out,
                                                           int n_ff, int n_embd, int T) {   // n_ff == 512
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ ShSlot sl[2];   // (32 of the 64 rows are used)
    __shared__ float so[kBN][32];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = (int) blockIdx.x * 32;
    const uint8_t* const base = wd + (size_t) (m0 + warp * 16) * (2 * kRowChunkB);
    for (int i = lane; i < 16 * 34; i += 32) {
        const int row = i / 34, seg = i - row * 34, c = seg >= 17;   // neighbours share cache lines
        sh_cp16(sl[c].w + (warp * 16 + row) * kRowChunkB + (seg - 17 * c) * 16, base + (size_t) row * (2 * kRowChunkB) + seg * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // 8 tokens x 16 sub-blocks, a thread each
        const int sb = i * 64 + tid, tk = sb >> 4, b = sb & 7, c = (sb >> 3) & 1;
        uint32_t* q = reinterpret_cast<uint32_t*>(sl[c].q + tk * kXRowStride + b * 32);
        if (tk < T) {
            const ShQ81Block* h = hq + (size_t) tk * 16 + c * 8 + b;
            sl[c].d[tk * 8 + b] = __low2float(h->ds);
            const uint32_t* s = reinterpret_cast<const uint32_t*>(h->qs);
#pragma unroll
            for (int j = 0; j < 8; ++j) q[j] = s[j];
        } else {
            sl[c].d[tk * 8 + b] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) q[j] = 0u;
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int r = warp * 16 + g, t0 = 2 * tig;
#pragma unroll
    for (int c = 0; c < 2; ++c) sh_mma_q8_256(sl[c].w + r * kRowChunkB, sl[c].w + (r + 8) * kRowChunkB, sl[c].q, sl[c].d, g, tig, acc);
    so[t0][r] = acc[0]; so[t0][r + 8] = acc[2]; so[t0 + 1][r] = acc[1]; so[t0 + 1][r + 8] = acc[3];
    __syncthreads();
    const int t = tid >> 3, k = (tid & 7) * 4;
    if (t < T) *reinterpret_cast<float4*>(out + (size_t) t * n_embd + m0 + k) = *reinterpret_cast<const float4*>(&so[t][k]);
#else
    (void) wd; (void) hq; (void) out; (void) n_ff; (void) n_embd; (void) T;
#endif
}

static bool stream_launch(int T, const float* x, const NativeSharedWeights& nw, float* out, int64_t n_embd, int64_t n_ff, cudaStream_t cs) {
    auto al = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    const char* e = std::getenv("STRATA_SH_STREAM_TC");
    if (!strata::core::tuned_switch("STRATA_SH_STREAM_TC")) return false;
    int dev = 0, mj = 0, mn = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev);
    if (mj < 8 || !((e != nullptr && e[0] == '1') || (mj == 8 && mn == 6))) return false;
    if (T < 1 || T > kBN || nw.gate_type != 8 || nw.up_type != 8 || nw.down_type != 8 || n_embd != 2048 || n_ff != 512 || x == nullptr ||
        !al(x) || !al(out) || !al(nw.gate_data) || !al(nw.up_data) || !al(nw.down_data)) return false;
    auto* hq = static_cast<ShQ81Block*>(nw.q8_1);
    sh_gu_stream_kernel<<<dim3(kShKS, (unsigned) (n_ff / 32)), 128, 0, cs>>>(static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data), x, hq,
                                                                  (int) n_embd, (int) n_ff, T);
    sh_down_stream_kernel<<<(unsigned) (n_embd / 32), 64, 0, cs>>>(static_cast<const uint8_t*>(nw.down_data), hq, out, (int) n_ff, (int) n_embd, T);
    return true;
}
