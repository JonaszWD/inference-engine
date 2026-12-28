// Command-line program: generate text, quantize a model, measure perplexity.
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>

#include <tinyinfer/tinyinfer.hpp>

#include "args.hpp"

namespace {

constexpr const char* kUsage = R"(usage:
  tinyinfer generate MODEL [--prompt TEXT] [--max-tokens N] [--temperature T]
                           [--top-p P] [--seed N] [--quiet]
  tinyinfer quantize MODEL OUTPUT
  tinyinfer perplexity MODEL TEXT_FILE
  tinyinfer tokenize MODEL TEXT
  tinyinfer info MODEL

common options:
  --tokenizer FILE   default: tokenizer.bin next to MODEL
  --threads N        default: 4; 0 uses every hardware thread
  --backend NAME     naive, blocked or simd (default)

Perplexity texts are split at lines containing only <|endoftext|>.
)";

tinyinfer::Tokenizer load_tokenizer(const Args& args, const tinyinfer::Model& model,
                                    const std::string& model_path) {
    const auto beside = std::filesystem::path(model_path).parent_path() / "tokenizer.bin";
    return tinyinfer::Tokenizer::load(args.text("--tokenizer", beside.string()),
                                      model.config().vocab_size);
}

tinyinfer::SessionOptions session_options(const Args& args) {
    tinyinfer::SessionOptions options;
    options.threads = args.integer("--threads", 4);
    options.backend = args.backend();
    return options;
}

void print_piece(std::string_view piece) {
    // Do not let the model send control characters to the terminal.
    if (piece.size() == 1) {
        const auto byte = static_cast<unsigned char>(piece[0]);
        if ((byte < 0x20 && byte != '\n' && byte != '\t') || byte == 0x7F) return;
    }
    std::cout << piece << std::flush;
}

void generate(const Args& args, const std::string& model_path) {
    const auto model = tinyinfer::Model::load(model_path);
    const auto tokenizer = load_tokenizer(args, model, model_path);
    tinyinfer::Session session(model, session_options(args));
    tinyinfer::SamplerOptions sampling;
    sampling.temperature = static_cast<float>(args.number("--temperature", 1.0));
    sampling.top_p = static_cast<float>(args.number("--top-p", 0.9));
    sampling.seed = static_cast<std::uint64_t>(args.integer("--seed", 42));
    tinyinfer::Sampler sampler(sampling);

    const std::string prompt = args.text("--prompt", "");
    std::cout << prompt << std::flush;
    const auto result =
        tinyinfer::generate(session, tokenizer, sampler, prompt,
                            static_cast<std::size_t>(args.integer("--max-tokens", 256)), print_piece);
    std::cout << '\n';
    if (!args.has("--quiet")) {
        std::fprintf(stderr,
                     "\n[%zu prompt tokens, first token after %.1f ms; %zu tokens generated, "
                     "%.0f tokens/s, %d threads]\n",
                     result.prompt_tokens, result.seconds_to_first_token * 1e3,
                     result.tokens.size(), result.decode_tokens_per_second(), session.threads());
    }
}

void quantize(const std::string& input, const std::string& output) {
    const auto model = tinyinfer::Model::load(input).quantize();
    model.save(output);
    const auto before = std::filesystem::file_size(input);
    const auto after = std::filesystem::file_size(output);
    std::printf("%s: %.1f MB -> %s: %.1f MB (%.2fx smaller)\n", input.c_str(),
                static_cast<double>(before) / 1e6, output.c_str(), static_cast<double>(after) / 1e6,
                static_cast<double>(before) / static_cast<double>(after));
}

void perplexity(const Args& args, const std::string& model_path, const std::string& text_path) {
    const auto model = tinyinfer::Model::load(model_path);
    const auto tokenizer = load_tokenizer(args, model, model_path);
    tinyinfer::Session session(model, session_options(args));
    std::ifstream in(text_path, std::ios::binary);
    if (!in) throw std::runtime_error(text_path + ": cannot open file");

    tinyinfer::Likelihood total;
    std::size_t documents = 0;
    const auto add_document = [&](std::string text) {
        while (!text.empty() && text.back() == '\n') text.pop_back();
        if (text.empty()) return;
        const auto part = tinyinfer::evaluate(session, tokenizer.encode(text));
        total.negative_log_likelihood += part.negative_log_likelihood;
        total.predicted_tokens += part.predicted_tokens;
        ++documents;
    };
    std::string document;
    for (std::string line; std::getline(in, line);) {
        if (line == "<|endoftext|>") {
            add_document(std::move(document));
            document.clear();
        } else {
            document += line + '\n';
        }
    }
    add_document(std::move(document));
    if (total.predicted_tokens == 0) throw std::runtime_error(text_path + ": no text to evaluate");
    std::printf("perplexity %.4f, %.4f nats/token (%zu tokens in %zu documents)\n",
                total.perplexity(),
                total.negative_log_likelihood / static_cast<double>(total.predicted_tokens),
                total.predicted_tokens, documents);
}

void info(const std::string& path) {
    const auto model = tinyinfer::Model::load(path);
    const auto& c = model.config();
    std::printf("layers %d, heads %d (%d for keys and values), width %d, feed-forward width %d\n"
                "vocabulary %d, context %d\n"
                "weights: %s, %.1f MB in memory\n"
                "SIMD: %s\n",
                c.n_layers, c.n_heads, c.n_kv_heads, c.dim, c.hidden_dim, c.vocab_size, c.seq_len,
                model.quantized() ? "int8" : "float32",
                static_cast<double>(model.weight_bytes()) / 1e6,
                std::string(tinyinfer::simd_name()).c_str());
}

int run(int argc, char** argv) {
    const Args args(argc, argv,
                    {"--prompt", "--max-tokens", "--temperature", "--top-p", "--seed",
                     "--tokenizer", "--threads", "--backend"},
                    {"--quiet", "--help"});
    const auto& words = args.positional();
    const auto is = [&](const char* command, std::size_t operands) {
        return words.size() == operands + 1 && words[0] == command;
    };
    if (args.has("--help")) {
        std::fputs(kUsage, stdout);
    } else if (is("generate", 1)) {
        generate(args, words[1]);
    } else if (is("quantize", 2)) {
        quantize(words[1], words[2]);
    } else if (is("perplexity", 2)) {
        perplexity(args, words[1], words[2]);
    } else if (is("tokenize", 2)) {
        const auto model = tinyinfer::Model::load(words[1]);
        for (const int id : load_tokenizer(args, model, words[1]).encode(words[2])) {
            std::printf("%d ", id);
        }
        std::printf("\n");
    } else if (is("info", 1)) {
        info(words[1]);
    } else {
        std::fputs(kUsage, stderr);
        return 2;
    }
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
