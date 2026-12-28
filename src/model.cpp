#include <tinyinfer/model.hpp>

#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "kernels.hpp"

namespace tinyinfer {
namespace {

static_assert(std::endian::native == std::endian::little, "the file formats are little-endian");

constexpr std::array<char, 4> kMagic = {'T', 'I', 'Q', '8'};
constexpr std::int32_t kVersion = 1;

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
    throw std::runtime_error(path.string() + ": " + reason);
}

std::ifstream open(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "cannot open file");
    return in;
}

template <class T>
void read(std::ifstream& in, const std::filesystem::path& path, T* data, std::size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) fail(path, "file is truncated");
}

template <class T>
void write(std::ofstream& out, const T* data, std::size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

// Seven 32-bit integers, in this order, in both file formats.
using RawConfig = std::array<std::int32_t, 7>;

ModelConfig parse_config(const RawConfig& raw, const std::filesystem::path& path) {
    // Generous limits that keep every size computation far from overflow.
    constexpr std::array<std::int32_t, 7> kLimits = {1 << 16, 1 << 18, 1 << 10, 1 << 10,
                                                     1 << 10, 1 << 20, 1 << 20};
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] <= 0 || raw[i] > kLimits[i]) fail(path, "not a model file (bad header)");
    }
    const ModelConfig c{raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6]};
    if (c.dim % c.n_heads != 0 || c.head_dim() % 2 != 0 || c.n_heads % c.n_kv_heads != 0) {
        fail(path, "inconsistent attention head sizes in header");
    }
    return c;
}

void check_size(const std::filesystem::path& path, std::uintmax_t expected) {
    const std::uintmax_t actual = std::filesystem::file_size(path);
    if (actual != expected) {
        fail(path, "expected " + std::to_string(expected) + " bytes for this header, found " +
                       std::to_string(actual));
    }
}

}  // namespace

Model::Model(const ModelConfig& config, bool tied)
    : config_(config), tied_(tied), layers_(static_cast<std::size_t>(config.n_layers)) {
    const auto dim = static_cast<std::size_t>(config.dim);
    const auto kv_dim = static_cast<std::size_t>(config.kv_dim());
    const auto hidden = static_cast<std::size_t>(config.hidden_dim);
    const auto vocab = static_cast<std::size_t>(config.vocab_size);
    embedding_ = {.rows = vocab, .cols = dim};
    if (!tied) classifier_ = {.rows = vocab, .cols = dim};
    for (LayerWeights& layer : layers_) {
        layer.wq = {.rows = dim, .cols = dim};
        layer.wk = {.rows = kv_dim, .cols = dim};
        layer.wv = {.rows = kv_dim, .cols = dim};
        layer.wo = {.rows = dim, .cols = dim};
        layer.w1 = {.rows = hidden, .cols = dim};
        layer.w2 = {.rows = dim, .cols = hidden};
        layer.w3 = {.rows = hidden, .cols = dim};
    }
}

std::vector<MatrixView*> Model::matrices() {
    std::vector<MatrixView*> all{&embedding_};
    for (LayerWeights& layer : layers_) {
        for (MatrixView* m :
             {&layer.wq, &layer.wk, &layer.wv, &layer.wo, &layer.w1, &layer.w2, &layer.w3}) {
            all.push_back(m);
        }
    }
    if (!tied_) all.push_back(&classifier_);
    return all;
}

Model Model::load(const std::filesystem::path& path) {
    std::array<char, 4> magic{};
    std::ifstream in = open(path);
    read(in, path, magic.data(), magic.size());
    in.close();
    return magic == kMagic ? load_quantized(path) : load_float(path);
}

// llama2.c "version 0" checkpoint: header, then float weights grouped by kind.
Model Model::load_float(const std::filesystem::path& path) {
    std::ifstream in = open(path);
    RawConfig raw{};
    read(in, path, raw.data(), raw.size());
    // A negative vocabulary size marks a separate output matrix.
    const bool tied = raw[5] > 0;
    if (raw[5] < 0 && raw[5] != std::numeric_limits<std::int32_t>::min()) raw[5] = -raw[5];

    Model model(parse_config(raw, path), tied);
    const ModelConfig& c = model.config_;
    std::size_t count = static_cast<std::size_t>(2 * c.n_layers + 1) * static_cast<std::size_t>(c.dim);
    for (const MatrixView* m : model.matrices()) count += m->rows * m->cols;
    // Old files also contain rotary embedding tables. The session computes those.
    count += static_cast<std::size_t>(c.seq_len) * static_cast<std::size_t>(c.head_dim());
    check_size(path, sizeof(raw) + std::uintmax_t{count} * sizeof(float));

    model.floats_.resize(count);
    read(in, path, model.floats_.data(), count);
    model.bind_float();
    return model;
}

void Model::bind_float() {
    const float* next = floats_.data();
    const auto dim = static_cast<std::size_t>(config_.dim);
    const auto take_vector = [&](const float*& vector) {
        vector = next;
        next += dim;
    };
    const auto take_matrix = [&](MatrixView& m) {
        m.f32 = next;
        next += m.rows * m.cols;
    };
    take_matrix(embedding_);
    for (LayerWeights& layer : layers_) take_vector(layer.attention_norm);
    for (auto member : {&LayerWeights::wq, &LayerWeights::wk, &LayerWeights::wv, &LayerWeights::wo}) {
        for (LayerWeights& layer : layers_) take_matrix(layer.*member);
    }
    for (LayerWeights& layer : layers_) take_vector(layer.ffn_norm);
    for (auto member : {&LayerWeights::w1, &LayerWeights::w2, &LayerWeights::w3}) {
        for (LayerWeights& layer : layers_) take_matrix(layer.*member);
    }
    take_vector(final_norm_);
    next += static_cast<std::size_t>(config_.seq_len) * static_cast<std::size_t>(config_.head_dim());
    if (!tied_) take_matrix(classifier_);
}

// Quantized storage: floats_ holds all norms followed by all scales, bytes_ the
// matrices, both in the order of matrices(). The file is the header followed by
// these two arrays.
void Model::allocate_quantized() {
    const auto dim = static_cast<std::size_t>(config_.dim);
    const std::size_t norms = (2 * layers_.size() + 1) * dim;
    std::size_t scale_count = 0;
    std::size_t byte_count = 0;
    for (const MatrixView* m : matrices()) {
        scale_count += m->rows * m->groups();
        byte_count += m->rows * m->stride();
    }
    floats_.resize(norms + scale_count);
    bytes_.resize(byte_count);
    quantized_ = true;

    const float* norm = floats_.data();
    for (LayerWeights& layer : layers_) {
        layer.attention_norm = norm;
        layer.ffn_norm = norm + dim;
        norm += 2 * dim;
    }
    final_norm_ = norm;
    const float* scales = norm + dim;
    const std::int8_t* q8 = bytes_.data();
    for (MatrixView* m : matrices()) {
        m->scales = scales;
        m->q8 = q8;
        scales += m->rows * m->groups();
        q8 += m->rows * m->stride();
    }
}

Model Model::quantize() const {
    if (quantized_) throw std::logic_error("model is already quantized");
    Model result(config_, tied_);
    result.allocate_quantized();

    const std::size_t bytes = static_cast<std::size_t>(config_.dim) * sizeof(float);
    float* norm = result.floats_.data();
    const auto copy_norm = [&](const float* from) {
        std::memcpy(norm, from, bytes);
        norm += config_.dim;
    };
    for (const LayerWeights& layer : layers_) {
        copy_norm(layer.attention_norm);
        copy_norm(layer.ffn_norm);
    }
    copy_norm(final_norm_);

    float* scales = norm;
    std::int8_t* q8 = result.bytes_.data();
    const auto quantize_matrix = [&](const MatrixView& from) {
        for (std::size_t r = 0; r < from.rows; ++r) {
            kernels::quantize_row(from.f32 + r * from.cols, from.cols, q8, scales);
            q8 += from.stride();
            scales += from.groups();
        }
    };
    // matrices() only hands out pointers; nothing is modified through them.
    for (const MatrixView* m : const_cast<Model*>(this)->matrices()) quantize_matrix(*m);
    return result;
}

void Model::save(const std::filesystem::path& path) const {
    if (!quantized_) throw std::logic_error("only quantized models can be saved");
    std::ofstream out(path, std::ios::binary);
    if (!out) fail(path, "cannot create file");
    const ModelConfig& c = config_;
    const RawConfig raw = {c.dim,        c.hidden_dim, c.n_layers, c.n_heads,
                           c.n_kv_heads, c.vocab_size, c.seq_len};
    const std::array<std::int32_t, 3> extra = {kVersion, static_cast<std::int32_t>(kQuantGroup),
                                               tied_ ? 1 : 0};
    write(out, kMagic.data(), kMagic.size());
    write(out, extra.data(), extra.size());
    write(out, raw.data(), raw.size());
    write(out, floats_.data(), floats_.size());
    write(out, bytes_.data(), bytes_.size());
    out.close();
    if (!out) fail(path, "write failed");
}

Model Model::load_quantized(const std::filesystem::path& path) {
    std::ifstream in = open(path);
    std::array<char, 4> magic{};
    std::array<std::int32_t, 3> extra{};
    RawConfig raw{};
    read(in, path, magic.data(), magic.size());
    read(in, path, extra.data(), extra.size());
    read(in, path, raw.data(), raw.size());
    if (extra[0] != kVersion) fail(path, "unsupported file version " + std::to_string(extra[0]));
    if (extra[1] != static_cast<std::int32_t>(kQuantGroup)) fail(path, "unsupported group size");

    Model model(parse_config(raw, path), extra[2] != 0);
    // Check the size before allocating, so a corrupt header cannot ask for
    // absurd amounts of memory.
    std::uintmax_t expected = sizeof(magic) + sizeof(extra) + sizeof(raw);
    expected += (2 * model.layers_.size() + 1) * static_cast<std::size_t>(model.config_.dim) * sizeof(float);
    for (const MatrixView* m : model.matrices()) {
        expected += m->rows * (m->groups() * sizeof(float) + m->stride());
    }
    check_size(path, expected);

    model.allocate_quantized();
    read(in, path, model.floats_.data(), model.floats_.size());
    read(in, path, model.bytes_.data(), model.bytes_.size());
    return model;
}

std::size_t Model::weight_bytes() const {
    return floats_.size() * sizeof(float) + bytes_.size();
}

}  // namespace tinyinfer
