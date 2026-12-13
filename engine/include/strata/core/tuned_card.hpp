// strata/core/tuned_card.hpp - the streaming kernels are on only for the GeForce RTX 3090, the card they were measured on, and the RTX 3090 Ti.
//
// Compute capability 8.6 is the whole RTX 30 series and its workstation cards; 82 SMs of it is the RTX 3090 (3080: 68 or 70, 3080 Ti: 80).  The 3090 Ti is
// the same chip with 84, and so is the RTX A6000, so that one is told by its name.  The block counts of these kernels (164, 82) and their switch points are
// the 3090's: NOT MEASURED on a 3090 Ti.  Every other card keeps the kernels it had.
//   STRATA_TUNED_CARD=1 treats every 8.6 card as that one (to measure another), =0 none.  A kernel's own switch set to 1 still turns it on by hand.
// CUDA only: include it where cuda_runtime.h is the real one.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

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
        bool listed = sm == 82;
        if (!forced && mj == 8 && mn == 6 && sm == 84) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) listed = std::strstr(p.name, "RTX 3090 Ti") != nullptr;
            else (void) cudaGetLastError();
        }
        k = mj == 8 && mn == 6 && (forced ? e[0] != '0' : listed) ? 2 : 1;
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
