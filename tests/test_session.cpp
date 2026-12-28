#include <tinyinfer/session.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "tiny_model.hpp"

using namespace tinyinfer;

namespace {

const std::vector<int> kTokens = {1, 17, 300, 5, 5, 42, 0, 99, 123, 7, 250};

std::vector<float> all_logits(const Model& model, const SessionOptions& options) {
    Session session(model, options);
    const auto logits = session.forward_all(kTokens);
    return {logits.begin(), logits.end()};
}

double largest_difference(std::span<const float> a, std::span<const float> b) {
    CHECK(a.size() == b.size());
    double largest = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        largest = std::max(largest, std::fabs(double{a[i]} - double{b[i]}));
    }
    return largest;
}

}  // namespace

TEST(kv_cache_matches_recomputation) {
    const Model model = tiny_model();
    Session incremental(model);
    for (std::size_t n = 1; n <= kTokens.size(); ++n) {
        const auto cached = incremental.forward({&kTokens[n - 1], 1});
        Session fresh(model);
        const auto recomputed = fresh.forward({kTokens.data(), n});
        CHECK(largest_difference(cached, recomputed) < 1e-5);
    }
}

TEST(attention_is_causal) {
    // Changing a later token must not change the logits of earlier ones, even
    // though the whole batch is in the cache at once.
    const Model model = tiny_model();
    const auto vocab = static_cast<std::size_t>(model.config().vocab_size);
    const auto before = all_logits(model, {});
    std::vector<int> changed = kTokens;
    changed.back() = 11;
    Session session(model);
    const auto after = session.forward_all(changed);
    const std::size_t earlier = (kTokens.size() - 1) * vocab;
    CHECK(std::equal(before.begin(), before.begin() + static_cast<std::ptrdiff_t>(earlier), after.begin()));
    CHECK(largest_difference(std::span(before).last(vocab), after.last(vocab)) > 1e-3);
}

TEST(position_matters) {
    const Model model = tiny_model();
    Session a(model);
    Session b(model);
    const std::vector<int> forwards = {1, 17, 42, 5};
    const std::vector<int> swapped = {1, 42, 17, 5};
    CHECK(largest_difference(a.forward(forwards), b.forward(swapped)) > 1e-3);
}

TEST(options_do_not_change_the_result) {
    for (const bool tied : {true, false}) {
        const Model model = tiny_model(tied);
        const Model quantized = model.quantize();
        for (const Model* m : {&model, &quantized}) {
            const auto expected = all_logits(*m, {.backend = Backend::naive, .max_batch = 1});
            for (const Backend backend : {Backend::naive, Backend::blocked, Backend::simd}) {
                for (const int threads : {1, 3}) {
                    for (const int max_batch : {1, 4, 32}) {
                        const auto actual = all_logits(
                            *m, {.threads = threads, .backend = backend, .max_batch = max_batch});
                        CHECK(largest_difference(expected, actual) < 1e-4);
                    }
                }
            }
        }
    }
}

TEST(forward_returns_the_last_row_of_forward_all) {
    const Model model = tiny_model();
    Session session(model, {.max_batch = 4});
    const auto last = session.forward(kTokens);
    const auto all = all_logits(model, {.max_batch = 4});
    CHECK(largest_difference(last, std::span(all).last(last.size())) == 0);
}

TEST(quantized_model_is_close) {
    const Model model = tiny_model();
    const auto exact = all_logits(model, {});
    const auto quantized = all_logits(model.quantize(), {});
    const auto [low, high] = std::minmax_element(exact.begin(), exact.end());
    CHECK(largest_difference(exact, quantized) < 0.05 * double{*high - *low});
}

TEST(rewind_restores_the_state) {
    const Model model = tiny_model();
    Session session(model);
    const auto first = session.forward(kTokens);
    const std::vector<float> expected(first.begin(), first.end());
    session.rewind(4);
    CHECK(session.position() == 4);
    CHECK(largest_difference(expected, session.forward(std::span(kTokens).subspan(4))) < 1e-5);
    CHECK_THROWS(session.rewind(100), std::invalid_argument);
}

TEST(rejects_bad_input) {
    const Model model = tiny_model();
    Session session(model);
    const std::vector<int> negative = {-1};
    const std::vector<int> too_big = {301};
    CHECK_THROWS(session.forward({}), std::invalid_argument);
    CHECK_THROWS(session.forward(negative), std::invalid_argument);
    CHECK_THROWS(session.forward(too_big), std::invalid_argument);
    CHECK(session.position() == 0);
    const std::vector<int> full(48, 1);
    session.forward(full);
    CHECK_THROWS(session.forward({full.data(), 1}), std::length_error);
    CHECK_THROWS(session.cached_keys(2, 0), std::out_of_range);
    CHECK_THROWS(Session(model, {.threads = -1}), std::invalid_argument);
    CHECK_THROWS(Session(model, {.max_batch = 0}), std::invalid_argument);
}

int main() { return check::run_all(); }
