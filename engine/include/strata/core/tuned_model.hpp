// strata/core/tuned_model.hpp - the RTX 3090 streaming kernels are on only for the model files they were checked with (and only on that card: tuned_card.hpp).
//
// dense_stream_tc, bf16_split, hc_stream_q8, shared_stream_tc, expert_down_stream, the 8-value GDN step on sm_86 and the split attention default were measured,
// and their answers scored, with the files listed below.  Any other model runs the code it ran before, until it is tested and added here.
// The default is off: an engine path that never calls tuned_model_detect (the other model families) keeps the old kernels too.
//   STRATA_TUNED_MODEL=1 treats the loaded model as listed (to test a new one), =0 turns all of them off; each kernel's own switch still wins over both.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace strata::core {

struct TunedModel {
    const char* name;
    uint64_t bytes;   // the model file (its first shard)
    uint64_t head;    // FNV-1a 64 of its first kTunedHeadBytes: the metadata and the tensor table
};
constexpr uint64_t kTunedHeadBytes = 16ull << 20;
inline constexpr TunedModel kTunedModels[] = {
    {"Qwen4-35B-A3B UD-IQ4_XS (2026-12-07)", 19922402432ull, 0x302409fa61232389ull},
    {"Qwen4-35B-A3B GSQ-RCO IQ3_S", 16127163712ull, 0xcb763573cc555aa7ull},
};

inline bool& tuned_model_flag() { static bool v = false; return v; }

/// A tuned kernel's switch: its own variable when set (0 = off), else whether the loaded model is a listed one.
inline bool tuned_switch(const char* env) {
    const char* e = std::getenv(env);
    return e != nullptr && e[0] != '\0' ? e[0] != '0' : tuned_model_flag();
}

/// The listed model `path` is, or null.  `bytes` / `head` return what was read.
inline const TunedModel* tuned_model_find(const std::string& path, uint64_t& bytes, uint64_t& head) {
    bytes = head = 0;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return nullptr;
    bytes = (uint64_t) f.tellg();
    f.seekg(0);
    std::vector<char> b((size_t) (bytes < kTunedHeadBytes ? bytes : kTunedHeadBytes));
    if (!f.read(b.data(), (std::streamsize) b.size())) return nullptr;
    head = 14695981039346656037ull;
    for (char c : b) head = (head ^ (uint8_t) c) * 1099511628211ull;
    for (const TunedModel& m : kTunedModels)
        if (m.bytes == bytes && m.head == head) return &m;
    return nullptr;
}

/// Sets the flag for this process and says which it is.  Call before any kernel reads its switch.
inline bool tuned_model_detect(const std::string& path) {
    uint64_t bytes = 0, head = 0;
    const TunedModel* m = tuned_model_find(path, bytes, head);
    const char* e = std::getenv("STRATA_TUNED_MODEL");
    const bool forced = e != nullptr && e[0] != '\0';
    tuned_model_flag() = forced ? e[0] != '0' : m != nullptr;
    std::fprintf(stderr, "strata: streaming kernels %s: %s (file %llu bytes, head %016llx)\n", tuned_model_flag() ? "on" : "off",
                 forced ? "STRATA_TUNED_MODEL" : m != nullptr ? m->name : "this model is not one they were tested with",
                 (unsigned long long) bytes, (unsigned long long) head);
    return tuned_model_flag();
}

}  // namespace strata::core
