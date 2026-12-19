#pragma once

#include <span>
#include <cstddef>
#include <cstdint>

namespace lion::cpu {

// Error codes for CPU operations
enum class CpuOpStatus : std::int32_t {
    Success = 0,
    InvalidArgument = -1,
    DimensionMismatch = -2,
    NonFiniteInput = -3,
    Overflow = -4,

};

// Result structure for operations that need to report diagnostics
struct OpResult {
    CpuOpStatus status = CpuOpStatus::Success;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    bool has_nan = false;
    bool has_inf = false;
};

// =====================================================================
// Element-wise Addition
// =====================================================================
// out[i] = a[i] + b[i] for i in [0, n)
// Spans must be nonempty and equal in size. out may be identical to a or b.
// Diagnostics report NaN/Inf and the rounding error for representable outputs.
[[nodiscard]] CpuOpStatus add_f32(
    std::span<float> out,
    std::span<const float> a,
    std::span<const float> b,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// Matrix Multiplication (Row-Major)
// =====================================================================
// Computes a * b when trans_b is false and a * transpose(b) otherwise.
// Shapes:
//   a: [M, K] (row-major, leading dimension lda >= K)
//   b: [K, N] (row-major, leading dimension ldb >= N) if !trans_b
//   b: [N, K] (row-major, leading dimension ldb >= K) if trans_b
//   out: [M, N] (row-major, leading dimension ldc >= N)
// Output and input spans must not overlap. M, N, K > 0.
[[nodiscard]] CpuOpStatus matmul_f32(
    std::span<float> out,
    std::size_t M, std::size_t N, std::size_t K,
    std::span<const float> a, std::size_t lda,
    std::span<const float> b, std::size_t ldb,
    bool trans_b,
    std::size_t ldc,
    OpResult* diagnostics = nullptr
) noexcept;

// Convenience overload for standard row-major (no transpose, lda=K, ldb=N, ldc=N)
[[nodiscard]] CpuOpStatus matmul_f32(
    std::span<float> out,
    std::size_t M, std::size_t N, std::size_t K,
    std::span<const float> a,
    std::span<const float> b,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// RMSNorm (Root Mean Square Normalization)
// =====================================================================
// out[i] = weight[i] * (x[i] / sqrt(mean(x^2) + eps))
// x: input array of length n (can be same as out for in-place)
// weight: scale array of length n, disjoint from out
// out: output array of length n
// eps: finite positive constant for numerical stability (typically 1e-6)
// Diagnostics report NaN/Inf and the rounding error for representable outputs.
[[nodiscard]] CpuOpStatus rmsnorm_f32(
    std::span<float> out,
    std::span<const float> x,
    std::span<const float> weight,
    float eps,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// Tolerance Constants
// =====================================================================
// Recommended tolerances for FP32 reference vs double-precision reference
inline constexpr float kAbsTolF32 = 1e-6f;
inline constexpr float kRelTolF32 = 1e-5f;

// For operations with accumulation (matmul), slightly relaxed
inline constexpr float kAbsTolMatmulF32 = 1e-5f;
inline constexpr float kRelTolMatmulF32 = 1e-4f;

} // namespace lion::cpu