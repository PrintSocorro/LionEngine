#pragma once

#include "lion/qwen3_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace lion::qwen3::detail {

namespace softmax_x64_detail {

// Scalar evaluation of the pinned x64 vector exponential on nonpositive
// differences. Keep separate FP32 operations (/fp:precise, no contraction).
// Polynomial and split ln(2) follow the GGML CPU exp approximation (2ed8d0971).
[[nodiscard]] inline float exp_shifted(float x) noexcept {
    // Also covers -infinity from subtracting opposite finite extremes.
    if (x <= -105.0f) return 0.0f;

    constexpr float bias = 0x1.8p23f;
    const float power = (x * 0x1.715476p0f + bias) - bias;
    const float r = (x - power * 0x1.62e4p-1f) - power * 0x1.7f7d1cp-20f;
    const float r2 = r * r;
    const float high = 0x1.0e4020p-7f * r + 0x1.573e2ep-5f;
    const float low = 0x1.555e66p-3f * r + 0x1.fffdb6p-2f;
    const float delta = (high * r2 + low) * r2 + 0x1.ffffecp-1f * r;
    // At the normal/subnormal boundary the product rounds before addition.
    const int exponent = static_cast<int>(power);
    if (exponent < -126) return std::ldexp(1.0f + delta, exponent);
    const float factor = std::ldexp(1.0f, exponent);
    return delta * factor + factor;
}

} // namespace softmax_x64_detail

// One causal head, up to the compact session limit. Supply only the
// visible prefix, already scaled. The omitted suffix has zero exponential.
// No allocation. A rejected row is unchanged.
[[nodiscard]] inline AttentionStatus softmax_x64_in_place(std::span<float> scores) noexcept {
    if (scores.empty()) return AttentionStatus::InvalidArgument;
    if (scores.size() > 4096) return AttentionStatus::DimensionMismatch;

    float maximum = scores.front();
    for (float x : scores) {
        if (!std::isfinite(x)) return AttentionStatus::NonFiniteInput;
        maximum = std::max(maximum, x);
    }

    // Each group sums adjacent pairs in FP32 before entering the FP64 sum.
    // At least one exponential is 1, so the denominator is in [1, 4096].
    double sum = 0.0;
    for (std::size_t i = 0; i < scores.size(); i += 4) {
        float group[4]{};
        for (std::size_t j = 0; j < 4 && i + j < scores.size(); ++j) {
            group[j] = softmax_x64_detail::exp_shifted(scores[i + j] - maximum);
            scores[i + j] = group[j];
        }
        sum += (group[0] + group[1]) + (group[2] + group[3]);
    }
    const float inverse = static_cast<float>(1.0 / sum);
    for (float& x : scores) x *= inverse;
    return AttentionStatus::Success;
}

} // namespace lion::qwen3::detail
