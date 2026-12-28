// Compares the engine with values recorded from llama2.c on the real model.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <tinyinfer/tinyinfer.hpp>

#include "check.hpp"

using namespace tinyinfer;

namespace {

std::filesystem::path model_dir;
std::filesystem::path data_dir;

const Model& model() {
    static const Model m = Model::load(model_dir / "stories15M.bin");
    return m;
}

const Tokenizer& tokenizer() {
    static const Tokenizer t = Tokenizer::load(model_dir / "tokenizer.bin", model().config().vocab_size);
    return t;
}

std::vector<int> read_ids(std::istringstream& in) {
    std::vector<int> ids;
    for (int id = 0; in >> id;) ids.push_back(id);
    return ids;
}

std::string from_hex(const std::string& hex) {
    std::string text;
    if (hex == "-") return text;
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        text += static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16));
    }
    return text;
}

struct Comparison {
    double largest_error = 0;
    double largest_value = 0;
    void add(std::span<const float> actual, const float* expected) {
        for (std::size_t i = 0; i < actual.size(); ++i) {
            largest_error = std::max(largest_error, std::fabs(double{actual[i]} - double{expected[i]}));
            largest_value = std::max(largest_value, std::fabs(double{expected[i]}));
        }
    }
};

}  // namespace

TEST(token_ids_match) {
    std::ifstream in(data_dir / "tokenizer_cases.txt");
    int cases = 0;
    for (std::string line; std::getline(in, line); ++cases) {
        std::istringstream words(line);
        std::string hex;
        words >> hex;
        const std::string text = from_hex(hex);
        const std::vector<int> ids = tokenizer().encode(text);
        CHECK(ids == read_ids(words));
        CHECK(tokenizer().decode(ids) == text || text.find("<0x") != std::string::npos);
    }
    CHECK(cases > 300);
}

// The keys and values of layer n depend on the output of every layer before it,
// so comparing the whole cache shows the first layer that goes wrong. The logits
// cover the last layer.
TEST(every_layer_and_the_logits_match) {
    std::ifstream in(data_dir / "forward.bin", std::ios::binary);
    const auto read = [&](auto& values) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(values[0])));
        CHECK(static_cast<bool>(in));
    };
    std::vector<std::int32_t> count(1);
    read(count);
    std::vector<int> tokens(static_cast<std::size_t>(count[0]));
    read(tokens);

    for (const Backend backend : {Backend::naive, Backend::blocked, Backend::simd}) {
        in.seekg(static_cast<std::streamoff>((1 + tokens.size()) * sizeof(int)));
        Session session(model(), {.threads = 2, .backend = backend});
        const auto logits = session.forward(tokens);
        const auto kv_dim = static_cast<std::size_t>(model().config().kv_dim());
        std::vector<float> keys(tokens.size() * kv_dim);
        std::vector<float> values(tokens.size() * kv_dim);
        for (std::size_t l = 0; l < static_cast<std::size_t>(model().config().n_layers); ++l) {
            read(keys);
            read(values);
            Comparison c;
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                c.add(session.cached_keys(l, t), keys.data() + t * kv_dim);
                c.add(session.cached_values(l, t), values.data() + t * kv_dim);
            }
            std::cout << "  layer " << l << ": largest error " << c.largest_error
                      << ", largest value " << c.largest_value << '\n';
            CHECK(c.largest_error < 1e-4);
        }
        std::vector<float> expected(logits.size());
        read(expected);
        Comparison c;
        c.add(logits, expected.data());
        std::cout << "  logits:  largest error " << c.largest_error << ", largest value "
                  << c.largest_value << '\n';
        CHECK(c.largest_error < 1e-3);
    }
}

TEST(greedy_generation_matches_token_for_token) {
    std::ifstream in(data_dir / "greedy_cases.txt");
    int cases = 0;
    for (std::string line; std::getline(in, line); ++cases) {
        std::istringstream words(line);
        std::size_t prompt_size = 0;
        words >> prompt_size;
        const std::vector<int> expected = read_ids(words);
        const std::span prompt = std::span(expected).first(prompt_size);

        Session session(model(), {.threads = 4});
        Sampler sampler({.temperature = 0});
        const GenerateResult result =
            generate(session, tokenizer(), sampler, tokenizer().decode(prompt), 1000);
        std::vector<int> actual(prompt.begin(), prompt.end());
        actual.insert(actual.end(), result.tokens.begin(), result.tokens.end());
        CHECK(result.prompt_tokens == prompt_size);
        CHECK(actual == expected);
    }
    CHECK(cases == 4);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: test_reference MODEL_DIR DATA_DIR\n";
        return 2;
    }
    model_dir = argv[1];
    data_dir = argv[2];
    if (!std::filesystem::exists(model_dir / "stories15M.bin") ||
        !std::filesystem::exists(model_dir / "tokenizer.bin")) {
        std::cout << "skipped: run scripts/download_model.sh first\n";
        return 77;
    }
    return check::run_all();
}
