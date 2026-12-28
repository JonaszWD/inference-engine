// Writes small checkpoints with random weights in the llama2.c format.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <tinyinfer/model.hpp>

// A file name that is deleted at the end of the scope.
class TempFile {
public:
    TempFile() {
        std::random_device random;
        path_ = std::filesystem::temp_directory_path() /
                ("tinyinfer-test-" + std::to_string(random()) + std::to_string(random()));
    }
    ~TempFile() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

// Widths are not multiples of the SIMD or quantization group sizes on purpose.
inline constexpr tinyinfer::ModelConfig kTinyConfig{.dim = 40,
                                                    .hidden_dim = 70,
                                                    .n_layers = 2,
                                                    .n_heads = 4,
                                                    .n_kv_heads = 2,
                                                    .vocab_size = 301,
                                                    .seq_len = 48};

inline void write_checkpoint(const std::filesystem::path& path, const tinyinfer::ModelConfig& c,
                             bool tied) {
    const std::int32_t header[7] = {c.dim,        c.hidden_dim, c.n_layers,
                                    c.n_heads,    c.n_kv_heads, tied ? c.vocab_size : -c.vocab_size,
                                    c.seq_len};
    const int per_layer = 2 * c.dim + 2 * c.dim * c.dim + 2 * c.dim * c.kv_dim() + 3 * c.dim * c.hidden_dim;
    const int count = c.vocab_size * c.dim * (tied ? 1 : 2) + c.n_layers * per_layer + c.dim +
                      c.seq_len * c.head_dim();
    std::mt19937 rng(7);
    std::vector<float> weights(static_cast<std::size_t>(count));
    for (float& w : weights) w = static_cast<float>(rng() % 2001) / 4000.0F - 0.25F;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(weights.data()),
              static_cast<std::streamsize>(weights.size() * sizeof(float)));
}

inline tinyinfer::Model tiny_model(bool tied = true) {
    const TempFile file;
    write_checkpoint(file.path(), kTinyConfig, tied);
    return tinyinfer::Model::load(file.path());
}
