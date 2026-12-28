#include "kernels.hpp"

#include <random>
#include <vector>

#include "check.hpp"

using namespace tinyinfer;

namespace {

std::vector<float> random_vector(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> v(n);
    for (float& x : v) x = static_cast<float>(rng() % 2001) / 1000.0F - 1.0F;
    return v;
}

constexpr Backend kBackends[] = {Backend::naive, Backend::blocked, Backend::simd};

}  // namespace

TEST(matmul_known_values) {
    const std::vector<float> w = {1, 2, 3, 4, 5, 6};
    const std::vector<float> x = {1, 0, -1};
    const MatrixView m{.rows = 2, .cols = 3, .f32 = w.data()};
    for (const Backend backend : kBackends) {
        float y[2] = {};
        kernels::matmul(backend, m, x.data(), y, 1, 0, 2);
        CHECK(y[0] == -2 && y[1] == -2);
    }
}

TEST(all_backends_agree) {
    constexpr std::size_t kBatch = 3;
    // Sizes around the vector width and row block, to cover every tail loop.
    for (const std::size_t cols : {1UL, 7UL, 16UL, 31UL, 32UL, 33UL, 128UL, 131UL, 288UL}) {
        for (const std::size_t rows : {1UL, 4UL, 6UL, 9UL}) {
            const auto w = random_vector(rows * cols, 1);
            const auto x = random_vector(kBatch * cols, 2);
            const MatrixView m{.rows = rows, .cols = cols, .f32 = w.data()};
            for (const Backend backend : kBackends) {
                std::vector<float> y(kBatch * rows, 99);
                kernels::matmul(backend, m, x.data(), y.data(), kBatch, 0, rows);
                for (std::size_t t = 0; t < kBatch; ++t) {
                    for (std::size_t r = 0; r < rows; ++r) {
                        double expected = 0;
                        for (std::size_t c = 0; c < cols; ++c) {
                            expected += double{w[r * cols + c]} * double{x[t * cols + c]};
                        }
                        CHECK_NEAR(y[t * rows + r], expected, 1e-4);
                    }
                }
            }
        }
    }
}

TEST(matmul_writes_only_its_rows) {
    const auto w = random_vector(8 * 16, 3);
    const auto x = random_vector(16, 4);
    const MatrixView m{.rows = 8, .cols = 16, .f32 = w.data()};
    std::vector<float> y(8, 99);
    kernels::matmul(Backend::simd, m, x.data(), y.data(), 1, 2, 7);
    CHECK(y[0] == 99 && y[1] == 99 && y[7] == 99);
    CHECK(y[2] != 99 && y[6] != 99);
}

TEST(quantize_row_error_is_at_most_half_a_step) {
    const std::size_t n = 70;
    const auto x = random_vector(n, 5);
    std::vector<std::int8_t> q(96, 55);
    std::vector<float> scales(3);
    std::vector<float> back(n);
    kernels::quantize_row(x.data(), n, q.data(), scales.data());
    kernels::dequantize_row(q.data(), scales.data(), n, back.data());
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(q[i] >= -127);
        CHECK_NEAR(back[i], x[i], scales[i / kQuantGroup] * 0.5 + 1e-6);
    }
    for (std::size_t i = n; i < 96; ++i) CHECK(q[i] == 0);
}

TEST(quantize_row_handles_zero_and_tiny_groups) {
    for (const float value : {0.0F, 1e-42F}) {
        const std::vector<float> x(32, value);
        std::int8_t q[32];
        float scale = 1;
        kernels::quantize_row(x.data(), 32, q, &scale);
        for (const std::int8_t v : q) CHECK(v == 0);
    }
}

TEST(quantized_backends_agree_at_extreme_values) {
    // All products are +-127 * 127, the worst case for 16-bit intermediates.
    for (const std::size_t groups : {1UL, 3UL, 4UL, 9UL}) {
        const std::size_t cols = groups * kQuantGroup;
        std::vector<std::int8_t> w(cols, 127);
        std::vector<std::int8_t> x(cols, -127);
        for (std::size_t i = 0; i < kQuantGroup / 2; ++i) x[i] = 127;
        const std::vector<float> scales(groups, 0.5F);
        const MatrixView m{.rows = 1, .cols = cols, .q8 = w.data(), .scales = scales.data()};
        // The first group cancels out; every other one is -127^2 * 32 / 4.
        const double expected = -static_cast<double>(groups - 1) * 127 * 127 * 32 * 0.25;
        for (const Backend backend : kBackends) {
            float y = 0;
            kernels::matmul_q8(backend, m, x.data(), scales.data(), &y, 1, 0, 1);
            CHECK_NEAR(y, expected, 0.5);
        }
    }
}

TEST(quantized_matmul_approximates_float) {
    const std::size_t rows = 5;
    const std::size_t cols = 300;
    const auto w = random_vector(rows * cols, 8);
    const auto x = random_vector(cols, 9);
    MatrixView m{.rows = rows, .cols = cols, .f32 = w.data()};
    std::vector<std::int8_t> wq(rows * m.stride());
    std::vector<std::int8_t> xq(m.stride());
    std::vector<float> ws(rows * m.groups());
    std::vector<float> xs(m.groups());
    for (std::size_t r = 0; r < rows; ++r) {
        kernels::quantize_row(w.data() + r * cols, cols, wq.data() + r * m.stride(),
                              ws.data() + r * m.groups());
    }
    kernels::quantize_row(x.data(), cols, xq.data(), xs.data());
    m.q8 = wq.data();
    m.scales = ws.data();
    std::vector<float> exact(rows);
    kernels::matmul(Backend::naive, m, x.data(), exact.data(), 1, 0, rows);
    for (const Backend backend : kBackends) {
        std::vector<float> y(rows);
        kernels::matmul_q8(backend, m, xq.data(), xs.data(), y.data(), 1, 0, rows);
        for (std::size_t r = 0; r < rows; ++r) CHECK_NEAR(y[r], exact[r], 0.2);
    }
}

TEST(dot_and_axpy) {
    for (const std::size_t n : {1UL, 5UL, 48UL, 51UL}) {
        const auto a = random_vector(n, 10);
        const auto b = random_vector(n, 11);
        CHECK_NEAR(kernels::dot(Backend::simd, a.data(), b.data(), n),
                   kernels::dot(Backend::naive, a.data(), b.data(), n), 1e-5);
        auto y = b;
        kernels::axpy(Backend::simd, 0.5F, a.data(), y.data(), n);
        for (std::size_t i = 0; i < n; ++i) CHECK_NEAR(y[i], b[i] + 0.5F * a[i], 1e-6);
    }
}

TEST(softmax_is_stable_for_large_inputs) {
    float x[] = {1000, 1000, 0};
    kernels::softmax(x, 3);
    CHECK_NEAR(x[0], 0.5, 1e-6);
    CHECK_NEAR(x[1], 0.5, 1e-6);
    CHECK_NEAR(x[2], 0, 1e-6);
}

TEST(rms_norm_known_values) {
    const float x[] = {3, 4};
    const float weight[] = {1, 2};
    float out[2];
    kernels::rms_norm(x, weight, 2, out);
    CHECK_NEAR(out[0], 3 / std::sqrt(12.5), 1e-5);
    CHECK_NEAR(out[1], 8 / std::sqrt(12.5), 1e-5);
}

TEST(silu_known_values) {
    float x[] = {0, 1, -100};
    kernels::silu(x, 3);
    CHECK(x[0] == 0);
    CHECK_NEAR(x[1], 0.731059, 1e-5);
    CHECK_NEAR(x[2], 0, 1e-6);
}

int main() { return check::run_all(); }
