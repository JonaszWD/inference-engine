// Chooses the next token from the model's logits.
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace tinyinfer {

struct SamplerOptions {
    float temperature = 1.0F;  // 0 means greedy: always take the most likely token
    float top_p = 0.9F;        // 1 disables nucleus sampling
    std::uint64_t seed = 42;
};

// The same options and logits always give the same tokens, on every platform
// whose floating-point results agree.
class Sampler {
public:
    explicit Sampler(const SamplerOptions& options = {});

    int sample(std::span<const float> logits);

private:
    struct Candidate {
        float probability;
        int token;
    };

    SamplerOptions options_;
    std::mt19937_64 rng_;
    std::vector<Candidate> candidates_;
};

}  // namespace tinyinfer
