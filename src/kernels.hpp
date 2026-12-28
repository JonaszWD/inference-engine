// Numeric building blocks. Internal: not part of the installed API.
#pragma once

#include <cstddef>
#include <cstdint>

#include <tinyinfer/model.hpp>
#include <tinyinfer/session.hpp>

namespace tinyinfer::kernels {

// Rows handled together by the blocked and SIMD kernels.
inline constexpr std::size_t kRowBlock = 4;

// For each of `batch` input vectors x[t] and each row r in [row_begin, row_end):
//   y[t * w.rows + r] = dot(row r of w, x[t])
// The inputs are stored one after another, w.cols floats each.
void matmul(Backend backend, const MatrixView& w, const float* x, float* y, std::size_t batch,
            std::size_t row_begin, std::size_t row_end);

// The same for a quantized matrix. Each input was converted by quantize_row and
// takes w.stride() bytes and w.groups() scales.
void matmul_q8(Backend backend, const MatrixView& w, const std::int8_t* x, const float* x_scales,
               float* y, std::size_t batch, std::size_t row_begin, std::size_t row_end);

// Symmetric quantization to [-127, 127] with one scale per kQuantGroup values.
// Pads the last group with zeros.
void quantize_row(const float* x, std::size_t n, std::int8_t* q, float* scales);
void dequantize_row(const std::int8_t* q, const float* scales, std::size_t n, float* x);

float dot(Backend backend, const float* a, const float* b, std::size_t n);
void axpy(Backend backend, float a, const float* x, float* y, std::size_t n);  // y += a * x

void softmax(float* x, std::size_t n);
void rms_norm(const float* x, const float* weight, std::size_t n, float* out);
void silu(float* x, std::size_t n);

}  // namespace tinyinfer::kernels
