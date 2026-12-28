// Measures time to first token and decoding speed. Prints one JSON object.
//
// Decoding is greedy and ignores end-of-text, so every run does the same work.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include <tinyinfer/tinyinfer.hpp>

#include "args.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Range {
    double median, min, max;
};

Range summarize(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return {values[values.size() / 2], values.front(), values.back()};
}

int argmax(std::span<const float> logits) {
    return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

int run(int argc, char** argv) {
    const Args args(argc, argv,
                    {"--threads", "--backend", "--prompt-tokens", "--gen-tokens", "--repeat",
                     "--max-batch"},
                    {"--no-kv-cache", "--profile"});
    if (args.positional().size() != 1) {
        std::fprintf(stderr,
                     "usage: tinyinfer_bench MODEL [--threads N] [--backend naive|blocked|simd]\n"
                     "       [--prompt-tokens N] [--gen-tokens N] [--max-batch N] [--repeat N]\n"
                     "       [--no-kv-cache] [--profile]\n");
        return 2;
    }
    const auto model = tinyinfer::Model::load(args.positional()[0]);
    tinyinfer::SessionOptions options;
    options.threads = args.integer("--threads", 1);
    options.backend = args.backend();
    options.max_batch = args.integer("--max-batch", 32);
    options.profile = args.has("--profile");
    const bool use_cache = !args.has("--no-kv-cache");
    const int prompt_tokens = args.integer("--prompt-tokens", 64);
    const int gen_tokens = args.integer("--gen-tokens", 128);
    const int repeat = args.integer("--repeat", 5);
    if (prompt_tokens < 1 || gen_tokens < 1 || repeat < 1 ||
        prompt_tokens + gen_tokens > model.config().seq_len) {
        throw std::invalid_argument("prompt and generated tokens must fit the context");
    }

    // The token values do not change the amount of work, only its order.
    std::vector<int> prompt{tinyinfer::Tokenizer::kBos};
    for (int i = 1; i < prompt_tokens; ++i) prompt.push_back(300 + i * 37 % 1000);

    tinyinfer::Session session(model, options);
    session.forward(prompt);  // warm up: page in the weights, start the threads
    const tinyinfer::Profile before = session.profile();

    std::vector<double> first_ms;
    std::vector<double> rates;
    for (int r = 0; r < repeat; ++r) {
        std::vector<int> tokens = prompt;
        session.rewind();
        auto start = Clock::now();
        tokens.push_back(argmax(session.forward(prompt)));
        first_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());

        start = Clock::now();
        for (int i = 0; i < gen_tokens; ++i) {
            if (use_cache) {
                tokens.push_back(argmax(session.forward({&tokens.back(), 1})));
            } else {
                session.rewind();
                tokens.push_back(argmax(session.forward(tokens)));
            }
        }
        rates.push_back(gen_tokens / std::chrono::duration<double>(Clock::now() - start).count());
    }

    const Range first = summarize(first_ms);
    const Range rate = summarize(rates);
    std::printf("{\"tokens_per_s\": %.1f, \"tokens_per_s_min\": %.1f, \"tokens_per_s_max\": %.1f, "
                "\"first_token_ms\": %.2f, \"threads\": %d, \"prompt_tokens\": %d, "
                "\"gen_tokens\": %d, \"repeat\": %d, \"weight_mb\": %.1f, \"kv_cache_mb\": %.1f, "
                "\"simd\": \"%s\"",
                rate.median, rate.min, rate.max, first.median, session.threads(), prompt_tokens,
                gen_tokens, repeat, static_cast<double>(model.weight_bytes()) / 1e6,
                static_cast<double>(session.cache_bytes()) / 1e6,
                std::string(tinyinfer::simd_name()).c_str());
    if (options.profile) {
        const tinyinfer::Profile& p = session.profile();
        std::printf(", \"profile_ms\": {\"attention_projections\": %.2f, \"attention\": %.2f, "
                    "\"feed_forward\": %.2f, \"output_logits\": %.2f, \"other\": %.2f}",
                    1e3 * (p.attention_projections - before.attention_projections) / repeat,
                    1e3 * (p.attention - before.attention) / repeat,
                    1e3 * (p.feed_forward - before.feed_forward) / repeat,
                    1e3 * (p.output_logits - before.output_logits) / repeat,
                    1e3 * (p.other - before.other) / repeat);
    }
    std::printf("}\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
