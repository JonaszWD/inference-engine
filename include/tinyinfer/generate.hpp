// Text generation and evaluation built on Session.
#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include <tinyinfer/sampler.hpp>
#include <tinyinfer/session.hpp>
#include <tinyinfer/tokenizer.hpp>

namespace tinyinfer {

struct GenerateResult {
    std::vector<int> tokens;  // newly generated tokens, without the end marker
    std::size_t prompt_tokens = 0;
    double seconds_to_first_token = 0;  // prompt processing plus the first sample
    double decode_seconds = 0;          // everything after the first token
    std::size_t decode_steps = 0;       // forward passes during decode_seconds

    double decode_tokens_per_second() const {
        return decode_seconds > 0 ? static_cast<double>(decode_steps) / decode_seconds : 0;
    }
};

// Continues `prompt` from a fresh context until the model ends the text,
// `max_tokens` were produced or the context is full. `on_text` receives each
// piece as soon as it is known; a piece can be part of a UTF-8 character.
GenerateResult generate(Session& session, const Tokenizer& tokenizer, Sampler& sampler,
                        std::string_view prompt, std::size_t max_tokens,
                        const std::function<void(std::string_view)>& on_text = {});

struct Likelihood {
    double negative_log_likelihood = 0;  // summed, natural logarithm
    std::size_t predicted_tokens = 0;

    double perplexity() const;
};

// How well the model predicts each token of `tokens` from the ones before it.
// The first token is given. Longer inputs are cut to the context length.
Likelihood evaluate(Session& session, std::span<const int> tokens);

}  // namespace tinyinfer
