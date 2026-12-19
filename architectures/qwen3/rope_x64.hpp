#pragma once

#include "lion/qwen3_attention.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <span>

namespace lion::qwen3::detail {

// Diagnostic Qwen3 profile: unscaled NeoX, 128 channels per head, base 1e6.
// In-place on two disjoint, contiguous, normalized Q and K buffers.
// Use precise FP32 without contraction. Context capacity belongs to the session.
[[nodiscard]] inline AttentionStatus apply_rope_x64(
    std::span<float> q, std::span<float> k, std::size_t q_heads,
    std::size_t kv_heads, std::size_t head_dim, std::size_t position) noexcept {
    constexpr std::size_t width = 128;
    constexpr std::size_t half = width / 2;
    if (!q_heads || !kv_heads || q_heads % kv_heads != 0 || head_dim != width) {
        return AttentionStatus::InvalidArgument;
    }
    if (q.size() % width || q.size() / width != q_heads ||
        k.size() % width || k.size() / width != kv_heads) {
        return AttentionStatus::DimensionMismatch;
    }
    const std::less<const float*> before;
    if (before(q.data(), k.data() + k.size()) && before(k.data(), q.data() + q.size())) {
        return AttentionStatus::InvalidArgument;
    }
    // Beyond this point successive integer positions can collapse to the same float.
    if (position > (1u << 24)) return AttentionStatus::InvalidPosition;

    struct Rotation { float cosine, sine; };
    std::array<Rotation, half> angles;
    const float ratio = std::pow(1'000'000.0f, -2.0f / width);
    float theta = static_cast<float>(position);
    for (auto& angle : angles) {
        angle = {std::cos(theta), std::sin(theta)};
        theta *= ratio;
    }

    // Check both tensors before changing either one. Each pair is independent.
    const auto rotate = [&](std::span<float> heads, bool write) {
        for (std::size_t base = 0; base < heads.size(); base += width) {
            for (std::size_t i = 0; i < half; ++i) {
                const auto [c, s] = angles[i];
                const float x = heads[base + i], y = heads[base + half + i];
                if (!std::isfinite(x) || !std::isfinite(y)) return AttentionStatus::NonFiniteInput;
                const float u = x * c - y * s;
                const float v = x * s + y * c;
                if (!std::isfinite(u) || !std::isfinite(v)) return AttentionStatus::Overflow;
                if (write) {
                    heads[base + i] = u;
                    heads[base + half + i] = v;
                }
            }
        }
        return AttentionStatus::Success;
    };
    for (bool write : {false, true}) {
        for (auto tensor : {q, k}) {
            const auto status = rotate(tensor, write);
            if (status != AttentionStatus::Success) return status;
        }
    }
    return AttentionStatus::Success;
}

} // namespace lion::qwen3::detail
