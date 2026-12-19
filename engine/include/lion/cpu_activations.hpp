#pragma once

#include "lion/cpu_ops.hpp"

namespace lion::cpu {

// =====================================================================
// SiLU (Sigmoid-weighted Linear Unit)
// =====================================================================
// out[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i]))
// Spans must be nonempty and equal in size.
// In-place allowed: out may be identical to x.
// Diagnostics report NaN/Inf and the rounding error for representable outputs.
[[nodiscard]] CpuOpStatus silu_f32(
    std::span<float> out,
    std::span<const float> x,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// Softmax (Stable)
// =====================================================================
// Computes softmax over a vector: out[i] = exp(x[i] - max(x)) / sum(exp(x - max(x)))
// Spans must be nonempty and equal in size.
// In-place allowed: out may be identical to x.
// Diagnostics report NaN/Inf, overflow, and the rounding error for representable outputs.
// Nonfinite input returns NonFiniteInput without modifying out.
[[nodiscard]] CpuOpStatus softmax_f32(
    std::span<float> out,
    std::span<const float> x,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// Tolerance Constants
// =====================================================================
// For operations with exp/sigmoid, slightly relaxed
inline constexpr float kAbsTolActivationF32 = 1e-5f;
inline constexpr float kRelTolActivationF32 = 1e-4f;

} // namespace lion::cpu