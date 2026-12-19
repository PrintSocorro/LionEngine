#pragma once

#include "lion/qwen3_attention.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace lion::qwen3::detail {

// One visible Qwen3 head. The caller selects its KV head and supplies the
// softmax prefix, prior V rows in token order and the pending (uncached) row.
// All reads finish before output is written. Use precise FP without contraction.
[[nodiscard]] inline AttentionStatus pv_head_x64(
    std::span<const float> probabilities, std::span<const float> history,
    std::span<const float> current, std::span<float> output) noexcept {
    constexpr std::size_t width = 128;
    if (probabilities.empty()) return AttentionStatus::InvalidArgument;
    if (probabilities.size() > 4096 || current.size() != width || output.size() != width ||
        history.size() != (probabilities.size() - 1) * width) {
        return AttentionStatus::DimensionMismatch;
    }

    // Normalization belongs to softmax. Do not renormalize its rounded result.
    bool any_positive = false;
    std::array<double, width> sums{};
    for (std::size_t t = 0; t < probabilities.size(); ++t) {
        const float p = probabilities[t];
        if (!std::isfinite(p)) return AttentionStatus::NonFiniteInput;
        if (p < 0.0f || p > 1.0f) return AttentionStatus::InvalidArgument;
        any_positive |= p > 0.0f;
        const auto row = t + 1 == probabilities.size()
            ? current : history.subspan(t * width, width);
        for (std::size_t i = 0; i < width; ++i) {
            if (!std::isfinite(row[i])) return AttentionStatus::NonFiniteInput;
            const float product = p * row[i];
            sums[i] += product;
        }
    }
    if (!any_positive) return AttentionStatus::InvalidArgument;

    // Each product is bounded by FLT_MAX. The sum fits in FP64, but may
    // exceed the FP32 output range. Reject the entire head before writing.
    for (double x : sums) {
        if (std::abs(x) > std::numeric_limits<float>::max()) return AttentionStatus::Overflow;
    }
    for (std::size_t i = 0; i < width; ++i) output[i] = static_cast<float>(sums[i]);
    return AttentionStatus::Success;
}

} // namespace lion::qwen3::detail
