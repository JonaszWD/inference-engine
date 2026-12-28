// Runs the forward pass and owns the KV cache.
#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

#include <tinyinfer/model.hpp>

namespace tinyinfer {

// Implementation of the matrix multiply. The slower ones are kept so that the
// benchmark can show what each step gained.
enum class Backend {
    naive,    // plain loops, one token and one row at a time
    blocked,  // four rows at a time, and all tokens of a batch per row block
    simd,     // blocked, with NEON or AVX2 (same as blocked on other CPUs)
};

// Instruction set used by Backend::simd in this build, e.g. "neon+dotprod".
std::string_view simd_name();

struct SessionOptions {
    int threads = 1;  // 0 means one per hardware thread
    Backend backend = Backend::simd;
    int max_batch = 32;    // prompt tokens processed together
    bool profile = false;  // fill in Session::profile()
};

// Wall-clock seconds spent in each part of the forward pass.
struct Profile {
    double attention_projections = 0;  // wq, wk, wv, wo
    double attention = 0;              // scores, softmax, weighted sum, RoPE
    double feed_forward = 0;
    double output_logits = 0;
    double other = 0;  // norms, embedding lookup, residual additions
};

// One sequence being processed. Not thread-safe; use one Session per thread.
class Session {
public:
    // Keeps a reference to `model`, which must outlive the session.
    explicit Session(const Model& model, const SessionOptions& options = {});
    ~Session();
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;

    // Appends `tokens` to the sequence and returns the vocab_size logits that
    // follow the last one. The span is valid until the next forward call.
    // Throws std::invalid_argument if a token is out of range or `tokens` is
    // empty, and std::length_error if the context would overflow.
    std::span<const float> forward(std::span<const int> tokens);

    // As forward(), but returns logits after every token: size() * vocab_size.
    std::span<const float> forward_all(std::span<const int> tokens);

    // Number of tokens in the KV cache.
    std::size_t position() const;
    // Forgets all tokens after the first `position`.
    void rewind(std::size_t position = 0);

    // Cached keys (after rotary embedding) and values of one token.
    std::span<const float> cached_keys(std::size_t layer, std::size_t position) const;
    std::span<const float> cached_values(std::size_t layer, std::size_t position) const;
    std::size_t cache_bytes() const;

    int threads() const;
    const Model& model() const;
    const Profile& profile() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinyinfer
