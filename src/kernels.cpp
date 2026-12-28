#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>

#if defined(__ARM_NEON) && defined(__aarch64__)
#define TINYINFER_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#define TINYINFER_AVX2 1
#include <immintrin.h>
#endif

namespace tinyinfer {

std::string_view simd_name() {
#if defined(TINYINFER_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return "neon+dotprod";
#elif defined(TINYINFER_NEON)
    return "neon";
#elif defined(TINYINFER_AVX2)
    return "avx2+fma";
#else
    return "none";
#endif
}

namespace kernels {
namespace {

// ---------------------------------------------------------------- scalar float

float dot_scalar(const float* a, const float* b, std::size_t n) {
    float sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// Dot products of four consecutive rows with x. Sharing each load of x and
// running four independent sums lets the CPU overlap the additions, which form
// one long dependency chain in dot_scalar.
void dot4_scalar(const float* w, std::size_t cols, const float* x, float* out) {
    const float* w0 = w;
    const float* w1 = w + cols;
    const float* w2 = w + 2 * cols;
    const float* w3 = w + 3 * cols;
    float s0 = 0;
    float s1 = 0;
    float s2 = 0;
    float s3 = 0;
    for (std::size_t i = 0; i < cols; ++i) {
        const float xi = x[i];
        s0 += w0[i] * xi;
        s1 += w1[i] * xi;
        s2 += w2[i] * xi;
        s3 += w3[i] * xi;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

// ---------------------------------------------------------------- scalar int8

std::int32_t group_dot_scalar(const std::int8_t* a, const std::int8_t* b) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < kQuantGroup; ++i) sum += a[i] * b[i];
    return sum;
}

float dot_q8_scalar(const std::int8_t* a, const float* a_scales, const std::int8_t* b,
                    const float* b_scales, std::size_t groups) {
    float sum = 0;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::int32_t part = group_dot_scalar(a + g * kQuantGroup, b + g * kQuantGroup);
        sum += static_cast<float>(part) * (a_scales[g] * b_scales[g]);
    }
    return sum;
}

// ---------------------------------------------------------------------- NEON

#if defined(TINYINFER_NEON)

float dot_simd(const float* a, const float* b, std::size_t n) {
    float32x4_t s0 = vdupq_n_f32(0);
    float32x4_t s1 = s0;
    float32x4_t s2 = s0;
    float32x4_t s3 = s0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void axpy_simd(float a, const float* x, float* y, std::size_t n) {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

// Four rows with four vector sums each: 16 independent multiply-adds in flight,
// enough to keep up to four pipelines with a latency of four cycles busy.
void dot4_simd(const float* w, std::size_t cols, const float* x, float* out) {
    float32x4_t sums[4][4];
    for (auto& row : sums) {
        for (auto& sum : row) sum = vdupq_n_f32(0);
    }
    std::size_t i = 0;
    for (; i + 16 <= cols; i += 16) {
        const float32x4x4_t xs = vld1q_f32_x4(x + i);
        for (std::size_t r = 0; r < 4; ++r) {
            const float32x4x4_t ws = vld1q_f32_x4(w + r * cols + i);
            for (std::size_t k = 0; k < 4; ++k) {
                sums[r][k] = vfmaq_f32(sums[r][k], ws.val[k], xs.val[k]);
            }
        }
    }
    for (std::size_t r = 0; r < 4; ++r) {
        const float32x4_t low = vaddq_f32(sums[r][0], sums[r][1]);
        const float32x4_t high = vaddq_f32(sums[r][2], sums[r][3]);
        float sum = vaddvq_f32(vaddq_f32(low, high));
        for (std::size_t j = i; j < cols; ++j) sum += w[r * cols + j] * x[j];
        out[r] = sum;
    }
}

// Four 32-bit partial sums of a 32-element dot product.
int32x4_t group_dot_simd(const std::int8_t* a, const std::int8_t* b) {
    const int8x16_t a0 = vld1q_s8(a);
    const int8x16_t a1 = vld1q_s8(a + 16);
    const int8x16_t b0 = vld1q_s8(b);
    const int8x16_t b1 = vld1q_s8(b + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), a0, b0), a1, b1);
#else
    int32x4_t sum = vpaddlq_s16(vmull_s8(vget_low_s8(a0), vget_low_s8(b0)));
    sum = vpadalq_s16(sum, vmull_high_s8(a0, b0));
    sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(a1), vget_low_s8(b1)));
    return vpadalq_s16(sum, vmull_high_s8(a1, b1));
#endif
}

float dot_q8_simd(const std::int8_t* a, const float* a_scales, const std::int8_t* b,
                  const float* b_scales, std::size_t groups) {
    float32x4_t total = vdupq_n_f32(0);
    std::size_t g = 0;
    // Four groups at a time, so that their scales are applied with one multiply.
    for (; g + 4 <= groups; g += 4) {
        const std::int8_t* pa = a + g * kQuantGroup;
        const std::int8_t* pb = b + g * kQuantGroup;
        const int32x4_t d0 = group_dot_simd(pa, pb);
        const int32x4_t d1 = group_dot_simd(pa + kQuantGroup, pb + kQuantGroup);
        const int32x4_t d2 = group_dot_simd(pa + 2 * kQuantGroup, pb + 2 * kQuantGroup);
        const int32x4_t d3 = group_dot_simd(pa + 3 * kQuantGroup, pb + 3 * kQuantGroup);
        const int32x4_t sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        const float32x4_t scale = vmulq_f32(vld1q_f32(a_scales + g), vld1q_f32(b_scales + g));
        total = vfmaq_f32(total, vcvtq_f32_s32(sums), scale);
    }
    float sum = vaddvq_f32(total);
    for (; g < groups; ++g) {
        const std::int32_t part =
            vaddvq_s32(group_dot_simd(a + g * kQuantGroup, b + g * kQuantGroup));
        sum += static_cast<float>(part) * (a_scales[g] * b_scales[g]);
    }
    return sum;
}

// ---------------------------------------------------------------------- AVX2

#elif defined(TINYINFER_AVX2)

float horizontal_sum(__m256 v) {
    const __m128 half = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
}

float dot_simd(const float* a, const float* b, std::size_t n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = s0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float sum = horizontal_sum(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void axpy_simd(float a, const float* x, float* y, std::size_t n) {
    const __m256 factor = _mm256_set1_ps(a);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i,
                         _mm256_fmadd_ps(factor, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

// Four rows with two vector sums each, which fits the 16 AVX registers.
void dot4_simd(const float* w, std::size_t cols, const float* x, float* out) {
    __m256 sums[4][2];
    for (auto& row : sums) {
        for (auto& sum : row) sum = _mm256_setzero_ps();
    }
    std::size_t i = 0;
    for (; i + 16 <= cols; i += 16) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);
        for (std::size_t r = 0; r < 4; ++r) {
            const float* row = w + r * cols + i;
            sums[r][0] = _mm256_fmadd_ps(_mm256_loadu_ps(row), x0, sums[r][0]);
            sums[r][1] = _mm256_fmadd_ps(_mm256_loadu_ps(row + 8), x1, sums[r][1]);
        }
    }
    for (std::size_t r = 0; r < 4; ++r) {
        float sum = horizontal_sum(_mm256_add_ps(sums[r][0], sums[r][1]));
        for (std::size_t j = i; j < cols; ++j) sum += w[r * cols + j] * x[j];
        out[r] = sum;
    }
}

float dot_q8_simd(const std::int8_t* a, const float* a_scales, const std::int8_t* b,
                  const float* b_scales, std::size_t groups) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 total = _mm256_setzero_ps();
    for (std::size_t g = 0; g < groups; ++g) {
        const __m256i va =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + g * kQuantGroup));
        const __m256i vb =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + g * kQuantGroup));
        // maddubs needs one unsigned operand, so move the sign of a onto b. It
        // adds pairs with 16-bit saturation, but values stay in [-127, 127] and
        // 2 * 127 * 127 = 32258 fits.
        const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(va), _mm256_sign_epi8(vb, va));
        const __m256 sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
        total = _mm256_fmadd_ps(sums, _mm256_set1_ps(a_scales[g] * b_scales[g]), total);
    }
    return horizontal_sum(total);
}

// ------------------------------------------------------------------ fallback

#else

constexpr auto dot_simd = dot_scalar;
constexpr auto dot4_simd = dot4_scalar;
constexpr auto dot_q8_simd = dot_q8_scalar;

void axpy_simd(float a, const float* x, float* y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

#endif

}  // namespace

void matmul(Backend backend, const MatrixView& w, const float* x, float* y, std::size_t batch,
            std::size_t row_begin, std::size_t row_end) {
    const std::size_t cols = w.cols;
    if (backend == Backend::naive) {
        // Reads the whole matrix again for every token of the batch.
        for (std::size_t t = 0; t < batch; ++t) {
            for (std::size_t r = row_begin; r < row_end; ++r) {
                y[t * w.rows + r] = dot_scalar(w.f32 + r * cols, x + t * cols, cols);
            }
        }
        return;
    }
    // Uses a block of rows for every token while it is still in the L1 cache,
    // so the matrix comes from memory once per batch.
    const auto dot4 = backend == Backend::simd ? dot4_simd : dot4_scalar;
    const auto dot1 = backend == Backend::simd ? dot_simd : dot_scalar;
    std::size_t r = row_begin;
    for (; r + kRowBlock <= row_end; r += kRowBlock) {
        for (std::size_t t = 0; t < batch; ++t) {
            dot4(w.f32 + r * cols, cols, x + t * cols, y + t * w.rows + r);
        }
    }
    for (; r < row_end; ++r) {
        for (std::size_t t = 0; t < batch; ++t) {
            y[t * w.rows + r] = dot1(w.f32 + r * cols, x + t * cols, cols);
        }
    }
}

void matmul_q8(Backend backend, const MatrixView& w, const std::int8_t* x, const float* x_scales,
               float* y, std::size_t batch, std::size_t row_begin, std::size_t row_end) {
    const std::size_t groups = w.groups();
    const std::size_t stride = w.stride();
    const auto dot1 = backend == Backend::simd ? dot_q8_simd : dot_q8_scalar;
    for (std::size_t r = row_begin; r < row_end; ++r) {
        for (std::size_t t = 0; t < batch; ++t) {
            y[t * w.rows + r] = dot1(w.q8 + r * stride, w.scales + r * groups, x + t * stride,
                                     x_scales + t * groups, groups);
        }
    }
}

void quantize_row(const float* x, std::size_t n, std::int8_t* q, float* scales) {
    for (std::size_t begin = 0, g = 0; begin < n; begin += kQuantGroup, ++g) {
        const std::size_t size = std::min(kQuantGroup, n - begin);
        float largest = 0;
        for (std::size_t i = 0; i < size; ++i) largest = std::max(largest, std::fabs(x[begin + i]));
        const float scale = largest / 127.0F;
        // A tiny scale would make 1 / scale overflow; such a group is zero anyway.
        const float inverse = scale > 1e-30F ? 1.0F / scale : 0.0F;
        scales[g] = scale;
        for (std::size_t i = 0; i < size; ++i) {
            q[begin + i] = static_cast<std::int8_t>(std::nearbyint(x[begin + i] * inverse));
        }
        std::fill(q + begin + size, q + begin + kQuantGroup, std::int8_t{0});
    }
}

void dequantize_row(const std::int8_t* q, const float* scales, std::size_t n, float* x) {
    for (std::size_t i = 0; i < n; ++i) x[i] = static_cast<float>(q[i]) * scales[i / kQuantGroup];
}

float dot(Backend backend, const float* a, const float* b, std::size_t n) {
    return backend == Backend::simd ? dot_simd(a, b, n) : dot_scalar(a, b, n);
}

void axpy(Backend backend, float a, const float* x, float* y, std::size_t n) {
    if (backend == Backend::simd) {
        axpy_simd(a, x, y, n);
        return;
    }
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

void softmax(float* x, std::size_t n) {
    // Subtracting the maximum keeps exp() from overflowing.
    const float largest = *std::max_element(x, x + n);
    float sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - largest);
        sum += x[i];
    }
    for (std::size_t i = 0; i < n; ++i) x[i] /= sum;
}

void rms_norm(const float* x, const float* weight, std::size_t n, float* out) {
    constexpr float kEpsilon = 1e-5F;
    const float mean_square = dot_scalar(x, x, n) / static_cast<float>(n);
    const float scale = 1.0F / std::sqrt(mean_square + kEpsilon);
    for (std::size_t i = 0; i < n; ++i) out[i] = weight[i] * (scale * x[i]);
}

void silu(float* x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] *= 1.0F / (1.0F + std::exp(-x[i]));
}

}  // namespace kernels
}  // namespace tinyinfer
