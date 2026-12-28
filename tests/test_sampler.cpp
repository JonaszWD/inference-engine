#include <tinyinfer/sampler.hpp>

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "check.hpp"

using namespace tinyinfer;

namespace {
// Probabilities 0.1, 0.2, 0.3 and 0.4 at temperature 1.
const std::vector<float> kLogits = {std::log(1.0F), std::log(2.0F), std::log(3.0F), std::log(4.0F)};

std::array<int, 4> histogram(const SamplerOptions& options, int draws) {
    Sampler sampler(options);
    std::array<int, 4> counts{};
    for (int i = 0; i < draws; ++i) ++counts[static_cast<std::size_t>(sampler.sample(kLogits))];
    return counts;
}
}  // namespace

TEST(zero_temperature_is_greedy) {
    Sampler sampler({.temperature = 0});
    CHECK(sampler.sample(kLogits) == 3);
}

TEST(frequencies_match_probabilities) {
    const auto counts = histogram({.temperature = 1, .top_p = 1}, 100000);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK_NEAR(counts[i] / 1e5, 0.1 * static_cast<double>(i + 1), 0.01);
    }
}

TEST(top_p_drops_the_unlikely_tokens) {
    const auto counts = histogram({.temperature = 1, .top_p = 0.65F}, 100000);
    CHECK(counts[0] == 0 && counts[1] == 0);
    CHECK_NEAR(counts[3] / 1e5, 4.0 / 7.0, 0.01);
}

TEST(tiny_top_p_keeps_one_token) {
    CHECK(histogram({.temperature = 1, .top_p = 1e-6F}, 100)[3] == 100);
}

TEST(same_seed_same_tokens) {
    Sampler a({.seed = 5});
    Sampler b({.seed = 5});
    Sampler c({.seed = 6});
    bool differs = false;
    for (int i = 0; i < 100; ++i) {
        const int token = a.sample(kLogits);
        CHECK(token == b.sample(kLogits));
        differs |= token != c.sample(kLogits);
    }
    CHECK(differs);
}

TEST(rejects_bad_options) {
    CHECK_THROWS(Sampler({.temperature = -1}), std::invalid_argument);
    CHECK_THROWS(Sampler({.top_p = 0}), std::invalid_argument);
    CHECK_THROWS(Sampler({.temperature = NAN}), std::invalid_argument);
}

int main() { return check::run_all(); }
