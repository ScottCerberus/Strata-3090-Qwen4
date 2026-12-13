// strata/core/tuned_card.hpp - the streaming kernels are on only for the card they were measured on, the GeForce RTX 3090.
//
// Compute capability 8.6 is the whole RTX 30 series and its workstation cards; 82 SMs of it is the RTX 3090 (3080: 68 or 70, 3080 Ti: 80, 3090 Ti and
// RTX A6000: 84).  The block counts of these kernels (164, 82) and their switch points are that card's, so another card keeps the kernels it had.
//   STRATA_TUNED_CARD=1 treats every 8.6 card as that one (to measure another), =0 none.  A kernel's own switch set to 1 still turns it on by hand.
// CUDA only: include it where cuda_runtime.h is the real one.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

namespace strata::core {

inline bool tuned_card(int dev) {
    static std::atomic<signed char> known[64];   // 0 not asked yet, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    signed char k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        const char* e = std::getenv("STRATA_TUNED_CARD");
        const bool forced = e != nullptr && e[0] != '\0';
        int mj = 0, mn = 0, sm = 0;
        if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        k = mj == 8 && mn == 6 && (forced ? e[0] != '0' : sm == 82) ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
}

/// The same for the calling thread's current device.
inline bool tuned_card() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return tuned_card(dev);
}

}  // namespace strata::core
