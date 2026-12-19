#include "cpu_op_details.hpp"

#include <cmath>

namespace lion::cpu {

using detail::Measurement;
using detail::overlaps;
using detail::partial_overlap;

namespace {

// The active row data must fit even when the last row has no trailing padding.
bool matrix_fits(std::size_t size, std::size_t rows, std::size_t cols, std::size_t stride) noexcept {
    return size >= cols && rows - 1 <= (size - cols) / stride;
}

} // namespace

CpuOpStatus add_f32(
    std::span<float> out, std::span<const float> a, std::span<const float> b,
    OpResult* diagnostics
) noexcept {
    Measurement measurement;
    if (out.empty() || a.empty() || b.empty()) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }
    if (out.size() != a.size() || out.size() != b.size()) {
        return measurement.finish(diagnostics, CpuOpStatus::DimensionMismatch);
    }
    if (partial_overlap(out, a) || partial_overlap(out, b)) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }

    for (std::size_t i = 0; i < out.size(); ++i) {
        const double lhs = measurement.observe(a[i]);
        const double rhs = measurement.observe(b[i]);
        out[i] = measurement.narrow(lhs + rhs);
    }
    return measurement.finish(diagnostics);
}

CpuOpStatus matmul_f32(
    std::span<float> out, std::size_t M, std::size_t N, std::size_t K,
    std::span<const float> a, std::size_t lda, std::span<const float> b, std::size_t ldb,
    bool trans_b, std::size_t ldc, OpResult* diagnostics
) noexcept {
    Measurement measurement;
    const std::size_t b_rows = trans_b ? N : K;
    const std::size_t b_cols = trans_b ? K : N;
    if (M == 0 || N == 0 || K == 0 || lda < K || ldb < b_cols || ldc < N) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }
    if (!matrix_fits(a.size(), M, K, lda) || !matrix_fits(b.size(), b_rows, b_cols, ldb) ||
        !matrix_fits(out.size(), M, N, ldc)) {
        return measurement.finish(diagnostics, CpuOpStatus::DimensionMismatch);
    }
    if (overlaps(out, a) || overlaps(out, b)) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }

    for (std::size_t row = 0; row < M; ++row) {
        for (std::size_t col = 0; col < N; ++col) {
            double sum = 0.0;
            for (std::size_t i = 0; i < K; ++i) {
                const double lhs = measurement.observe(a[row * lda + i]);
                const double rhs = measurement.observe(b[trans_b ? col * ldb + i : i * ldb + col]);
                sum += lhs * rhs;
            }
            out[row * ldc + col] = measurement.narrow(sum);
        }
    }
    return measurement.finish(diagnostics);
}

CpuOpStatus matmul_f32(
    std::span<float> out, std::size_t M, std::size_t N, std::size_t K,
    std::span<const float> a, std::span<const float> b, OpResult* diagnostics
) noexcept {
    return matmul_f32(out, M, N, K, a, K, b, N, false, N, diagnostics);
}

CpuOpStatus rmsnorm_f32(
    std::span<float> out, std::span<const float> x, std::span<const float> weight,
    float eps, OpResult* diagnostics
) noexcept {
    Measurement measurement;
    if (out.empty() || x.empty() || weight.empty() || !std::isfinite(eps) || eps <= 0.0f) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }
    if (out.size() != x.size() || out.size() != weight.size()) {
        return measurement.finish(diagnostics, CpuOpStatus::DimensionMismatch);
    }
    if (partial_overlap(out, x) || overlaps(out, weight)) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }

    double sum_sq = 0.0;
    for (float input : x) {
        const double value = measurement.observe(input);
        sum_sq += value * value;
    }

    const double rms = std::sqrt(sum_sq / static_cast<double>(x.size()) + eps);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double scale = measurement.observe(weight[i]);
        out[i] = measurement.narrow(scale * (static_cast<double>(x[i]) / rms));
    }
    return measurement.finish(diagnostics);
}

} // namespace lion::cpu
