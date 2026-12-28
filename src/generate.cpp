#include <tinyinfer/generate.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace tinyinfer {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

GenerateResult generate(Session& session, const Tokenizer& tokenizer, Sampler& sampler,
                        std::string_view prompt, std::size_t max_tokens,
                        const std::function<void(std::string_view)>& on_text) {
    const std::vector<int> prompt_tokens = tokenizer.encode(prompt);
    const auto context = static_cast<std::size_t>(session.model().config().seq_len);
    GenerateResult result;
    result.prompt_tokens = prompt_tokens.size();
    session.rewind();
    if (max_tokens == 0) return result;

    auto start = Clock::now();
    int token = sampler.sample(session.forward(prompt_tokens));
    result.seconds_to_first_token = seconds_since(start);

    int previous = prompt_tokens.back();
    start = Clock::now();
    while (token != Tokenizer::kBos && token != Tokenizer::kEos) {
        result.tokens.push_back(token);
        if (on_text) on_text(tokenizer.decode(previous, token));
        if (result.tokens.size() == max_tokens || session.position() == context) break;
        previous = token;
        token = sampler.sample(session.forward({&token, 1}));
        ++result.decode_steps;
    }
    result.decode_seconds = seconds_since(start);
    return result;
}

double Likelihood::perplexity() const {
    return std::exp(negative_log_likelihood / static_cast<double>(predicted_tokens));
}

Likelihood evaluate(Session& session, std::span<const int> tokens) {
    const ModelConfig& config = session.model().config();
    const auto vocab = static_cast<std::size_t>(config.vocab_size);
    tokens = tokens.first(std::min(tokens.size(), static_cast<std::size_t>(config.seq_len) + 1));
    Likelihood result;
    if (tokens.size() < 2) return result;

    session.rewind();
    const std::span<const float> all = session.forward_all(tokens.first(tokens.size() - 1));
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
        const auto logits = all.subspan(i * vocab, vocab);
        const float largest = *std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (const float logit : logits) sum += std::exp(static_cast<double>(logit - largest));
        const float target = logits[static_cast<std::size_t>(tokens[i + 1])];
        result.negative_log_likelihood += std::log(sum) - static_cast<double>(target - largest);
        ++result.predicted_tokens;
    }
    return result;
}

}  // namespace tinyinfer
