#include <tinyinfer/session.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

#include "kernels.hpp"
#include "thread_pool.hpp"

namespace tinyinfer {
namespace {

using Clock = std::chrono::steady_clock;

int resolve_threads(int requested) {
    if (requested < 0) throw std::invalid_argument("threads must be >= 0");
    if (requested > 0) return requested;
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

std::size_t to_size(int value) { return static_cast<std::size_t>(value); }

}  // namespace

struct Session::Impl {
    Impl(const Model& m, const SessionOptions& o);

    std::span<const float> run(std::span<const int> tokens, bool all_logits);
    void embed(std::span<const int> tokens);
    void attention(const LayerWeights& weights, std::size_t layer, std::size_t batch);
    void attend(std::size_t layer, std::size_t token, std::size_t head);
    void feed_forward(const LayerWeights& weights, std::size_t batch);
    void rotate(float* heads, std::size_t head_count, std::size_t pos) const;
    void normalize(const float* weight, std::size_t batch);
    void add_residual(std::size_t batch);

    // set_input() must come first. It is separate because several matrices are
    // applied to the same input, which then needs quantizing only once.
    void set_input(const float* x, std::size_t cols, std::size_t batch);
    void multiply(const MatrixView& w, float* y, std::size_t batch);

    float* keys_at(std::size_t layer, std::size_t pos) {
        return key_cache.data() + (layer * seq_len + pos) * kv_dim;
    }
    float* values_at(std::size_t layer, std::size_t pos) {
        return value_cache.data() + (layer * seq_len + pos) * kv_dim;
    }

    // Adds the time since the last call to `bucket`.
    void lap(double& bucket) {
        if (!options.profile) return;
        const auto now = Clock::now();
        bucket += std::chrono::duration<double>(now - lap_start).count();
        lap_start = now;
    }

    const Model* model;
    SessionOptions options;
    ThreadPool pool;

    std::size_t dim, hidden_dim, heads, kv_heads, head_dim, kv_dim, vocab, seq_len, max_batch;
    std::size_t position = 0;

    // KV cache, indexed [layer][position][kv_dim].
    std::vector<float> key_cache, value_cache;
    // Rotary embedding angles, indexed [position][head_dim / 2].
    std::vector<float> rope_cos, rope_sin;

    // Work buffers holding one row per token of the batch.
    std::vector<float> x;                // residual stream
    std::vector<float> normed;           // input of the current block
    std::vector<float> block_out;        // output of the current block
    std::vector<float> query, mixed;     // attention queries, and result before wo
    std::vector<float> scores;           // attention weights, [token][head][seq_len]
    std::vector<float> hidden, gate;     // the two halves of SwiGLU
    std::vector<float> logits;

    const float* input = nullptr;
    std::vector<std::int8_t> input_q8;
    std::vector<float> input_scales;

    Profile profile;
    Clock::time_point lap_start;
};

Session::Impl::Impl(const Model& m, const SessionOptions& o)
    : model(&m), options(o), pool(resolve_threads(o.threads)) {
    if (o.max_batch < 1) throw std::invalid_argument("max_batch must be >= 1");
    const ModelConfig& c = m.config();
    dim = to_size(c.dim);
    hidden_dim = to_size(c.hidden_dim);
    heads = to_size(c.n_heads);
    kv_heads = to_size(c.n_kv_heads);
    head_dim = to_size(c.head_dim());
    kv_dim = to_size(c.kv_dim());
    vocab = to_size(c.vocab_size);
    seq_len = to_size(c.seq_len);
    max_batch = std::min(to_size(o.max_batch), seq_len);

    const std::size_t cache_size = to_size(c.n_layers) * seq_len * kv_dim;
    key_cache.resize(cache_size);
    value_cache.resize(cache_size);

    x.resize(max_batch * dim);
    normed.resize(max_batch * dim);
    block_out.resize(max_batch * dim);
    query.resize(max_batch * dim);
    mixed.resize(max_batch * dim);
    scores.resize(max_batch * heads * seq_len);
    hidden.resize(max_batch * hidden_dim);
    gate.resize(max_batch * hidden_dim);
    logits.resize(vocab);
    if (m.quantized()) {
        const std::size_t groups = std::max(dim, hidden_dim) / kQuantGroup + 1;
        input_q8.resize(max_batch * groups * kQuantGroup);
        input_scales.resize(max_batch * groups);
    }

    // Pair i of each head turns by position / 10000^(2i / head_dim) radians.
    const std::size_t pairs = head_dim / 2;
    rope_cos.resize(seq_len * pairs);
    rope_sin.resize(seq_len * pairs);
    for (std::size_t i = 0; i < pairs; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim);
        const float frequency = 1.0F / std::pow(10000.0F, exponent);
        for (std::size_t pos = 0; pos < seq_len; ++pos) {
            const float angle = static_cast<float>(pos) * frequency;
            rope_cos[pos * pairs + i] = std::cos(angle);
            rope_sin[pos * pairs + i] = std::sin(angle);
        }
    }
}

void Session::Impl::set_input(const float* values, std::size_t cols, std::size_t batch) {
    input = values;
    if (!model->quantized()) return;
    const std::size_t groups = (cols + kQuantGroup - 1) / kQuantGroup;
    for (std::size_t t = 0; t < batch; ++t) {
        kernels::quantize_row(values + t * cols, cols, input_q8.data() + t * groups * kQuantGroup,
                              input_scales.data() + t * groups);
    }
}

void Session::Impl::multiply(const MatrixView& w, float* y, std::size_t batch) {
    // Several chunks per thread, so that a slow core does not hold up the rest.
    constexpr std::size_t kChunksPerThread = 4;
    const std::size_t blocks = (w.rows + kernels::kRowBlock - 1) / kernels::kRowBlock;
    const std::size_t grain = blocks / (to_size(pool.size()) * kChunksPerThread) + 1;
    pool.parallel_for(blocks, grain, [&](std::size_t first, std::size_t last) {
        const std::size_t begin = first * kernels::kRowBlock;
        const std::size_t end = std::min(last * kernels::kRowBlock, w.rows);
        if (model->quantized()) {
            kernels::matmul_q8(options.backend, w, input_q8.data(), input_scales.data(), y, batch,
                               begin, end);
        } else {
            kernels::matmul(options.backend, w, input, y, batch, begin, end);
        }
    });
}

void Session::Impl::embed(std::span<const int> tokens) {
    const MatrixView& table = model->embedding();
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const std::size_t row = to_size(tokens[t]);
        float* out = x.data() + t * dim;
        if (model->quantized()) {
            kernels::dequantize_row(table.q8 + row * table.stride(),
                                    table.scales + row * table.groups(), dim, out);
        } else {
            std::copy_n(table.f32 + row * dim, dim, out);
        }
    }
}

void Session::Impl::normalize(const float* weight, std::size_t batch) {
    for (std::size_t t = 0; t < batch; ++t) {
        kernels::rms_norm(x.data() + t * dim, weight, dim, normed.data() + t * dim);
    }
}

void Session::Impl::add_residual(std::size_t batch) {
    for (std::size_t i = 0; i < batch * dim; ++i) x[i] += block_out[i];
}

// Treats each pair of neighbouring values as a 2-D point and rotates it by an
// angle that depends on the position. The dot product of a rotated query and key
// then depends only on how far apart the two tokens are.
void Session::Impl::rotate(float* values, std::size_t head_count, std::size_t pos) const {
    const std::size_t pairs = head_dim / 2;
    const float* cosine = rope_cos.data() + pos * pairs;
    const float* sine = rope_sin.data() + pos * pairs;
    for (std::size_t h = 0; h < head_count; ++h) {
        float* v = values + h * head_dim;
        for (std::size_t i = 0; i < pairs; ++i) {
            const float a = v[2 * i];
            const float b = v[2 * i + 1];
            v[2 * i] = a * cosine[i] - b * sine[i];
            v[2 * i + 1] = a * sine[i] + b * cosine[i];
        }
    }
}

// One head of one token: softmax(q . k / sqrt(head_dim)) . v
void Session::Impl::attend(std::size_t layer, std::size_t token, std::size_t head) {
    // Only this token and earlier ones are visited. That makes attention causal,
    // even when later tokens of the same batch are already in the cache.
    const std::size_t visible = position + token + 1;
    const std::size_t kv_offset = head / (heads / kv_heads) * head_dim;
    const float* q = query.data() + token * dim + head * head_dim;
    const float* keys = keys_at(layer, 0) + kv_offset;
    const float* values = values_at(layer, 0) + kv_offset;
    float* weights = scores.data() + (token * heads + head) * seq_len;
    float* out = mixed.data() + token * dim + head * head_dim;

    const float root = std::sqrt(static_cast<float>(head_dim));
    for (std::size_t i = 0; i < visible; ++i) {
        weights[i] = kernels::dot(options.backend, q, keys + i * kv_dim, head_dim) / root;
    }
    kernels::softmax(weights, visible);
    std::fill_n(out, head_dim, 0.0F);
    for (std::size_t i = 0; i < visible; ++i) {
        kernels::axpy(options.backend, weights[i], values + i * kv_dim, out, head_dim);
    }
}

void Session::Impl::attention(const LayerWeights& weights, std::size_t layer, std::size_t batch) {
    set_input(normed.data(), dim, batch);
    multiply(weights.wq, query.data(), batch);
    // Keys and values go straight into the cache, which is the point of it:
    // later tokens read them instead of computing them again.
    multiply(weights.wk, keys_at(layer, position), batch);
    multiply(weights.wv, values_at(layer, position), batch);
    lap(profile.attention_projections);

    for (std::size_t t = 0; t < batch; ++t) {
        rotate(query.data() + t * dim, heads, position + t);
        rotate(keys_at(layer, position + t), kv_heads, position + t);
    }
    pool.parallel_for(batch * heads, 1, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) attend(layer, i / heads, i % heads);
    });
    lap(profile.attention);

    set_input(mixed.data(), dim, batch);
    multiply(weights.wo, block_out.data(), batch);
    lap(profile.attention_projections);
}

// SwiGLU: w2(silu(w1 x) * w3 x)
void Session::Impl::feed_forward(const LayerWeights& weights, std::size_t batch) {
    set_input(normed.data(), dim, batch);
    multiply(weights.w1, hidden.data(), batch);
    multiply(weights.w3, gate.data(), batch);
    kernels::silu(hidden.data(), batch * hidden_dim);
    for (std::size_t i = 0; i < batch * hidden_dim; ++i) hidden[i] *= gate[i];
    set_input(hidden.data(), hidden_dim, batch);
    multiply(weights.w2, block_out.data(), batch);
    lap(profile.feed_forward);
}

std::span<const float> Session::Impl::run(std::span<const int> tokens, bool all_logits) {
    if (tokens.empty()) throw std::invalid_argument("forward needs at least one token");
    if (tokens.size() > seq_len - position) throw std::length_error("context length exceeded");
    for (const int token : tokens) {
        if (token < 0 || to_size(token) >= vocab) throw std::invalid_argument("token out of range");
    }
    const std::size_t logit_rows = all_logits ? tokens.size() : 1;
    if (logits.size() < logit_rows * vocab) logits.resize(logit_rows * vocab);

    lap_start = Clock::now();
    for (std::size_t done = 0; done < tokens.size();) {
        const std::size_t batch = std::min(max_batch, tokens.size() - done);
        embed(tokens.subspan(done, batch));
        for (std::size_t l = 0; l < to_size(model->config().n_layers); ++l) {
            const LayerWeights& weights = model->layer(l);
            normalize(weights.attention_norm, batch);
            lap(profile.other);
            attention(weights, l, batch);
            add_residual(batch);
            normalize(weights.ffn_norm, batch);
            lap(profile.other);
            feed_forward(weights, batch);
            add_residual(batch);
        }
        position += batch;
        done += batch;

        // The output matrix is the largest one. While reading a prompt only the
        // last token needs it.
        if (all_logits || done == tokens.size()) {
            normalize(model->final_norm(), batch);
            lap(profile.other);
            const std::size_t rows = all_logits ? batch : 1;
            set_input(normed.data() + (batch - rows) * dim, dim, rows);
            multiply(model->classifier(), logits.data() + (all_logits ? done - batch : 0) * vocab,
                     rows);
            lap(profile.output_logits);
        }
    }
    return {logits.data(), logit_rows * vocab};
}

Session::Session(const Model& model, const SessionOptions& options)
    : impl_(std::make_unique<Impl>(model, options)) {}
Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

std::span<const float> Session::forward(std::span<const int> tokens) {
    return impl_->run(tokens, false);
}

std::span<const float> Session::forward_all(std::span<const int> tokens) {
    return impl_->run(tokens, true);
}

std::size_t Session::position() const { return impl_->position; }

void Session::rewind(std::size_t position) {
    if (position > impl_->position) throw std::invalid_argument("cannot rewind forwards");
    impl_->position = position;
}

std::span<const float> Session::cached_keys(std::size_t layer, std::size_t position) const {
    if (layer >= to_size(impl_->model->config().n_layers) || position >= impl_->position) {
        throw std::out_of_range("not in the KV cache");
    }
    return {impl_->keys_at(layer, position), impl_->kv_dim};
}

std::span<const float> Session::cached_values(std::size_t layer, std::size_t position) const {
    if (layer >= to_size(impl_->model->config().n_layers) || position >= impl_->position) {
        throw std::out_of_range("not in the KV cache");
    }
    return {impl_->values_at(layer, position), impl_->kv_dim};
}

std::size_t Session::cache_bytes() const {
    return (impl_->key_cache.size() + impl_->value_cache.size()) * sizeof(float);
}

int Session::threads() const { return impl_->pool.size(); }
const Model& Session::model() const { return *impl_->model; }
const Profile& Session::profile() const { return impl_->profile; }

}  // namespace tinyinfer
