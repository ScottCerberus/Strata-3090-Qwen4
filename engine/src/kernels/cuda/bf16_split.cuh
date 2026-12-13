// bf16_split.cuh - small BF16 matrices (2048 inputs; the router's 256 rows + the shared gate's row, the recurrent layers' 64 a / b rows,
// the block indexer's 128 / 512, the per-layer embedding's 2048 / 8192) times
// 2 - 8 rows of float32 activations.  A block takes 16 rows and 2048 / KS inputs: the activations are loaded once for all its rows, in shared memory
// with the tokens side by side, and the KS blocks of a row group run side by side; the last of them to finish adds the partial sums and writes the rows.
// Float32 arithmetic as the kernels it replaces; only the order of the additions differs.  Not for two such reads at once from one .cu file on a card.
// STRATA_BF16_SPLIT=0 / 1; unset = on for compute capability 8.6 (measured on an RTX 3090).
#if !defined(__HIPCC__)
namespace bf16_split {

constexpr int kIn = 2048, kRows = 8192, kBlocks = 2048;   // [0, kSmall): up to 512 rows (+ 1), [kSmall, ..): the large ones, so a large read may run beside a small one
constexpr int kSmall = 33 * 16;
static __device__ float g_part[kSmall + kBlocks][8][16];
static __device__ unsigned g_count[kSmall + kRows / 16];

struct Out {           // what becomes of a row's sum
    float* y; long long ldy; int n_out;          // rows 0 .. n_out - 1 -> y[t * ldy + row]
    float* y_aux; long long ldy_aux;             // row n_out (w_aux) -> y_aux[t * ldy_aux]
    const float *dt, *ssm_a;                     // set: rows [0, h_v) are the decay gate, [h_v, 2 h_v) the beta gate -> y / y_aux, stride h_v
};

template <int KS, bool AB>
__global__ void __launch_bounds__(128) split_kernel(const float* __restrict__ x, long long ldx, const uint16_t* __restrict__ w, const uint16_t* __restrict__ w2,
                                                    Out o, int rows, int T, int bank) {   // rows >= n_out read w2
    constexpr int KC = kIn / KS, PER = KC / 8;        // a row's KC inputs over 8 lanes
    __shared__ alignas(16) float sx[2][PER][8][4];     // [token half][a lane's input][lane][token]: the 8 lanes of a row read 32 different banks
    __shared__ int last;
    const int tid = (int) threadIdx.x, ks = (int) blockIdx.x, rg = (int) blockIdx.y, k0 = ks * KC, l8 = tid & 7;
    const int row = rg * 16 + (tid >> 3);             // 4 rows a warp
    const bool on = row < rows;
    const uint16_t* wr = row < o.n_out ? w + (size_t) row * kIn : w2 + (size_t) (row - o.n_out) * kIn;
    uint4 wv[PER / 8];                                // 8 weights each
#pragma unroll
    for (int i = 0; i < PER / 8; ++i) wv[i] = on ? *reinterpret_cast<const uint4*>(wr + k0 + (i * 8 + l8) * 8) : make_uint4(0u, 0u, 0u, 0u);
    constexpr int NX = 8 * KC / 4 / 128;              // float4 loads a thread
    float4 xv[NX];
#pragma unroll
    for (int i = 0; i < NX; ++i) {
        const int j = i * 128 + tid, t = j / (KC / 4), k = j % (KC / 4);
        xv[i] = t < T ? *reinterpret_cast<const float4*>(x + (size_t) t * ldx + k0 + k * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int i = 0; i < NX; ++i) {
        const int j = i * 128 + tid, t = j / (KC / 4), k = (j % (KC / 4)) * 4, u = (k >> 6) * 8 + (k & 7), l = (k >> 3) & 7;
        float (*c)[8][4] = &sx[t >> 2][u];
        c[0][l][t & 3] = xv[i].x; c[1][l][t & 3] = xv[i].y; c[2][l][t & 3] = xv[i].z; c[3][l][t & 3] = xv[i].w;
    }
    __syncthreads();
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < PER / 8; ++i) {
        const uint32_t q[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float f = __uint_as_float((j & 1) ? (q[j >> 1] & 0xffff0000u) : (q[j >> 1] << 16));
            const float4 p = *reinterpret_cast<const float4*>(&sx[0][i * 8 + j][l8][0]);
            a[0] = fmaf(f, p.x, a[0]); a[1] = fmaf(f, p.y, a[1]); a[2] = fmaf(f, p.z, a[2]); a[3] = fmaf(f, p.w, a[3]);
            if (T > 4) {
                const float4 r = *reinterpret_cast<const float4*>(&sx[1][i * 8 + j][l8][0]);
                a[4] = fmaf(f, r.x, a[4]); a[5] = fmaf(f, r.y, a[5]); a[6] = fmaf(f, r.z, a[6]); a[7] = fmaf(f, r.w, a[7]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int s = 4; s > 0; s >>= 1) a[t] += __shfl_xor_sync(0xffffffffu, a[t], s);
        if (l8 == 0) g_part[bank + rg * KS + ks][t][tid >> 3] = a[t];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = (atomicAdd(&g_count[bank + rg], 1u) + 1u) % KS == 0;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int r = tid & 15, t = tid >> 4, rr = rg * 16 + r;   // a thread an output
    if (t >= T || rr >= rows) return;
    float p[KS], s = 0.0f;
#pragma unroll
    for (int k = 0; k < KS; ++k) p[k] = *const_cast<const volatile float*>(&g_part[bank + rg * KS + k][t][r]);
#pragma unroll
    for (int k = 0; k < KS; ++k) s += p[k];
    if constexpr (AB) {
        const int hv = o.n_out;
        if (rr >= hv) {
            o.y_aux[(size_t) t * hv + rr - hv] = 1.0f / (1.0f + __expf(-s));
        } else {
            const float v = s + o.dt[rr];
            o.y[(size_t) t * hv + rr] = (v > 20.0f ? v : log1pf(__expf(v))) * o.ssm_a[rr];
        }
    } else {
        if (rr >= o.n_out) o.y_aux[(size_t) t * o.ldy_aux + rr - o.n_out] = s;
        else o.y[(size_t) t * o.ldy + rr] = s;
    }
}

static bool on() {
    static int per_dev[64];   // 0 unknown, 1 off, 2 on
    static const int env = [] { const char* v = std::getenv("STRATA_BF16_SPLIT"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] != '0'); }();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int mj = 0, mn = 0;
        cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = (env >= 0 ? env == 1 : (strata::core::tuned_model_flag() && mj == 8 && mn == 6)) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

static bool launch(const float* x, long long ldx, const uint16_t* w, const uint16_t* w2, const Out& o, int rows, int n_in, int T, bool ab, cudaStream_t s) {
    auto al = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    if (!on() || n_in != kIn || T < 2 || T > 8 || rows < 1 || rows > kRows || (ldx & 3) != 0 || !al(x) || !al(w) || (w2 != nullptr && !al(w2))) return false;
    static const int eks = [] { const char* v = std::getenv("STRATA_BF16_SPLIT_KS"); return v ? std::atoi(v) : 0; }();
    const bool big = rows > kSmall - 16;
    const int KS = big ? 4 : eks ? eks : 16, bank = big ? kSmall : 0;
    if (big && T < 4) return false;   // (no gain there)
    const unsigned rg = (unsigned) ((rows + 15) / 16);
    if (KS == 4) { if (ab) split_kernel<4, true><<<dim3(4, rg), 128, 0, s>>>(x, ldx, w, w2, o, rows, T, bank); else split_kernel<4, false><<<dim3(4, rg), 128, 0, s>>>(x, ldx, w, w2, o, rows, T, bank); }
    else if (KS == 16) { if (ab) split_kernel<16, true><<<dim3(16, rg), 128, 0, s>>>(x, ldx, w, w2, o, rows, T, bank); else split_kernel<16, false><<<dim3(16, rg), 128, 0, s>>>(x, ldx, w, w2, o, rows, T, bank); }
    else { if (ab) split_kernel<8, true><<<dim3(8, rg), 128, 0, s>>>(x, ldx, w, w2, o, rows, T, bank); else split_kernel<8, false><<<dim3(8, rg), 128, 0, s>>>(x, ldx, w, w2, o, rows, T, bank); }
    return true;
}

}  // namespace bf16_split
#endif
