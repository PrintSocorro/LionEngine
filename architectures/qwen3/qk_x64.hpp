#pragma once

#include "lion/qwen3_attention.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace lion::qwen3::detail {

struct QKScore {
    float raw;
    float scaled;
};

// One visible pair of rotated Qwen3 heads, before masking or softmax.
// The caller selects the KV head and supplies the positive FP32 attention scale.
// Compile with precise FP semantics, without contraction or reassociation.
[[nodiscard]] inline AttentionStatus qk_score_x64(
    std::span<const float> query, std::span<const float> key,
    float scale, QKScore& score) noexcept {
    constexpr std::size_t width = 128;
    if (query.size() != width || key.size() != width) return AttentionStatus::DimensionMismatch;
    if (!std::isfinite(scale)) return AttentionStatus::NonFiniteInput;
    if (scale <= 0.0f) return AttentionStatus::InvalidArgument;

    double sum = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
        if (!std::isfinite(query[i]) || !std::isfinite(key[i])) {
            return AttentionStatus::NonFiniteInput;
        }
        const float product = query[i] * key[i];
        if (!std::isfinite(product)) return AttentionStatus::Overflow;
        sum += product;
    }
    // The dot is a separate FP32 tensor. Scaling the wider sum changes rounding.
    if (std::abs(sum) > std::numeric_limits<float>::max()) return AttentionStatus::Overflow;
    const float raw = static_cast<float>(sum);
    const float scaled = raw * scale;
    if (!std::isfinite(scaled)) return AttentionStatus::Overflow;
    score = {raw, scaled};
    return AttentionStatus::Success;
}

} // namespace lion::qwen3::detail
