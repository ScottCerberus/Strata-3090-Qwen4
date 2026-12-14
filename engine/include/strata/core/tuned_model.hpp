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
    {"Qwen4-35B-A3B UD-IQ1_S", 9265290368ull, 0x8eabe1ecdb94f3b2ull},
    {"Qwen4-35B-A3B UD-IQ1_M", 10339032192ull, 0x531f87f62fca50acull},
    {"Qwen4-35B-A3B UD-IQ2_XXS", 11389738112ull, 0xa19ab82971e9ae04ull},
    {"Qwen4-35B-A3B UD-IQ2_XS", 12467321984ull, 0x81fd9ca8c956c069ull},
    {"Qwen4-35B-A3B UD-IQ2_S", 13533289600ull, 0xae633a8ae8ee895dull},
    {"Qwen4-35B-A3B UD-IQ2_M", 14605950080ull, 0x274ac23e248347ecull},
    {"Qwen4-35B-A3B UD-Q2_K_XL", 15674752128ull, 0x4c74891cf3193744ull},
    {"Qwen4-35B-A3B UD-IQ3_XXS", 16728177792ull, 0xfce935fe064461f8ull},
    {"Qwen4-35B-A3B UD-IQ3_S", 17802148992ull, 0x477a7cfc3a47bfdcull},
    {"Qwen4-35B-A3B UD-Q3_K_XL", 18873957504ull, 0xeddaf2ddf0081c40ull},
    {"Qwen4-35B-A3B UD-IQ4_NL", 20987886720ull, 0x5f566ada12bcbe62ull},
    {"Qwen4-35B-A3B UD-Q4_K_S", 22061628544ull, 0x4019545655aeea7cull},
    {"Qwen4-35B-A3B UD-Q4_K_M", 23070448768ull, 0x170b7ca13023f0cfull},
    {"Qwen4-35B-A3B GSQ-RCO IQ2_S", 12899605824ull, 0x383f81622544ee88ull},
    {"Qwen4-35B-A3B GSQ-RCO Q2_K_XL", 13976141120ull, 0x9fc561ef0141245full},
    {"Qwen4-35B-A3B GSQ-RCO IQ3_XXS", 15051128128ull, 0x2b4087f28e95bd67ull},
    {"Qwen4-35B-A3B UD-Q4_K_XL", 24125226112ull, 0xa8b4df8ee6e6d612ull},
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
