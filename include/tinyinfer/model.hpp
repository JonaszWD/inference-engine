// Model weights: loading, quantizing and saving.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace tinyinfer {

struct ModelConfig {
    int dim = 0;         // width of the residual stream
    int hidden_dim = 0;  // width inside the feed-forward block
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;  // fewer than n_heads means grouped-query attention
    int vocab_size = 0;
    int seq_len = 0;  // maximum context length

    int head_dim() const { return dim / n_heads; }
    int kv_dim() const { return head_dim() * n_kv_heads; }
};

// Number of consecutive columns that share one scale in a quantized matrix.
inline constexpr std::size_t kQuantGroup = 32;

// Non-owning, row-major matrix. Holds either 32-bit floats or 8-bit integers.
//
// In the 8-bit form each row is padded with zeros to a multiple of kQuantGroup
// and value(r, c) = q8[r * stride() + c] * scales[r * groups() + c / kQuantGroup].
struct MatrixView {
    std::size_t rows = 0;
    std::size_t cols = 0;
    const float* f32 = nullptr;
    const std::int8_t* q8 = nullptr;
    const float* scales = nullptr;

    std::size_t groups() const { return (cols + kQuantGroup - 1) / kQuantGroup; }
    std::size_t stride() const { return groups() * kQuantGroup; }
};

struct LayerWeights {
    const float* attention_norm = nullptr;
    const float* ffn_norm = nullptr;
    MatrixView wq, wk, wv, wo;  // attention projections
    MatrixView w1, w2, w3;      // SwiGLU: w2(silu(w1 x) * w3 x)
};

// Immutable weights. One Model can be shared by several Sessions, including
// Sessions on different threads. It must outlive them.
class Model {
public:
    // Reads a llama2.c float checkpoint or a file written by save(); the format
    // is detected from the header. Throws std::runtime_error on a bad file.
    static Model load(const std::filesystem::path& path);

    Model(Model&&) = default;
    Model& operator=(Model&&) = default;
    Model(const Model&) = delete;  // the views point into this object's storage
    Model& operator=(const Model&) = delete;

    // Returns a copy whose matrices are 8-bit. Norm weights stay in float.
    Model quantize() const;

    // Writes a quantized model. Throws std::logic_error for a float model.
    void save(const std::filesystem::path& path) const;

    const ModelConfig& config() const { return config_; }
    bool quantized() const { return quantized_; }
    // Bytes of weights held in memory.
    std::size_t weight_bytes() const;

    const MatrixView& embedding() const { return embedding_; }
    const LayerWeights& layer(std::size_t i) const { return layers_[i]; }
    const float* final_norm() const { return final_norm_; }
    // The output projection. Usually the same matrix as the embedding.
    const MatrixView& classifier() const { return tied_ ? embedding_ : classifier_; }

private:
    Model(const ModelConfig& config, bool tied);

    static Model load_float(const std::filesystem::path& path);
    static Model load_quantized(const std::filesystem::path& path);

    std::vector<MatrixView*> matrices();
    void bind_float();
    void allocate_quantized();

    ModelConfig config_;
    bool tied_ = true;
    bool quantized_ = false;
    MatrixView embedding_;
    MatrixView classifier_;
    std::vector<LayerWeights> layers_;
    const float* final_norm_ = nullptr;

    std::vector<float> floats_;       // all weights, or norms and scales if quantized
    std::vector<std::int8_t> bytes_;  // quantized matrices
};

}  // namespace tinyinfer
