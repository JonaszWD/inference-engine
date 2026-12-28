#include <tinyinfer/sampler.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tinyinfer {

Sampler::Sampler(const SamplerOptions& options) : options_(options), rng_(options.seed) {
    if (!(options.temperature >= 0)) throw std::invalid_argument("temperature must be >= 0");
    if (!(options.top_p > 0 && options.top_p <= 1)) {
        throw std::invalid_argument("top_p must be in (0, 1]");
    }
}

int Sampler::sample(std::span<const float> logits) {
    if (logits.empty()) throw std::invalid_argument("no logits to sample from");
    const auto largest = std::max_element(logits.begin(), logits.end());
    if (options_.temperature == 0) return static_cast<int>(largest - logits.begin());

    // Softmax with temperature.
    candidates_.resize(logits.size());
    double sum = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float p = std::exp((logits[i] - *largest) / options_.temperature);
        candidates_[i] = {p, static_cast<int>(i)};
        sum += p;
    }

    std::size_t kept = candidates_.size();
    double kept_sum = sum;
    if (options_.top_p < 1) {
        // Keep the smallest set of most likely tokens whose probability reaches
        // top_p. Tokens below the cutoff cannot be in it: even all together
        // they have less than 1 - top_p. Dropping them first avoids sorting the
        // whole vocabulary.
        const double cutoff = (1.0 - options_.top_p) * sum / static_cast<double>(kept);
        const auto end = std::remove_if(candidates_.begin(), candidates_.end(),
                                        [&](const Candidate& c) { return c.probability < cutoff; });
        std::sort(candidates_.begin(), end, [](const Candidate& a, const Candidate& b) {
            return a.probability != b.probability ? a.probability > b.probability
                                                  : a.token < b.token;
        });
        const auto available = static_cast<std::size_t>(end - candidates_.begin());
        kept = 0;
        kept_sum = 0;
        while (kept < available && kept_sum < options_.top_p * sum) {
            kept_sum += candidates_[kept++].probability;
        }
    }

    // std::uniform_real_distribution may differ between standard libraries, so
    // turn the top 53 bits into a number in [0, 1) by hand.
    const double uniform = static_cast<double>(rng_() >> 11U) * 0x1.0p-53;
    double remaining = uniform * kept_sum;
    for (std::size_t i = 0; i < kept; ++i) {
        remaining -= candidates_[i].probability;
        if (remaining < 0) return candidates_[i].token;
    }
    return candidates_[kept - 1].token;  // reached only through rounding
}

}  // namespace tinyinfer
