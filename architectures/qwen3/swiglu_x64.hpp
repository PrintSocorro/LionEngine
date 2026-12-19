#pragma once

// Diagnostic x64-compatible SwiGLU for the pinned llama.cpp generic x64 DLL.
// That DLL takes the SSE2 four-lane polynomial path; this is not a general
// replacement for silu_f32, whose libm path has different rounding.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace lion::qwen3::detail {

enum class SwiGLUStatus : std::uint8_t {
    success,
    invalid_shape,
    partial_overlap,
    non_finite_input,
    overflow,
};

namespace swiglu_x64_detail {

[[nodiscard]] inline float mul_round(float a, float b) noexcept {
    volatile float product = a * b;
    return product;
}

[[nodiscard]] inline float add_round(float a, float b) noexcept {
    volatile float sum = a + b;
    return sum;
}

[[nodiscard]] inline float sub_round(float a, float b) noexcept {
    volatile float difference = a - b;
    return difference;
}

[[nodiscard]] inline float exp_sse2(float x) noexcept {
    // Scalar lane-for-lane translation of ggml-cpu/vec.h's SSE2 exp path at
    // llama.cpp 2ed8d0971 with __FMA__ disabled. Preserve each SIMD operation's
    // FP32 rounding; this differs from the AVX2/FMA polynomial in the same file.
    const float r = 0x1.8p23f;
    const float z = add_round(mul_round(x, 0x1.715476p+0f), r);
    const float n = sub_round(z, r);
    const float b = sub_round(sub_round(x, mul_round(n, 0x1.62e4p-1f)),
                              mul_round(n, 0x1.7f7d1cp-20f));
    const std::uint32_t e = std::bit_cast<std::uint32_t>(z) << 23;
    const float k = std::bit_cast<float>(e + 0x3f800000U);
    const bool c = std::fabs(n) > 126.0f;
    const float u = mul_round(b, b);
    const float p0 = add_round(mul_round(0x1.0e4020p-7f, b), 0x1.573e2ep-5f);
    const float p1 = add_round(mul_round(0x1.555e66p-3f, b), 0x1.fffdb6p-2f);
    const float p2 = add_round(mul_round(p0, u), p1);
    const float j = add_round(mul_round(p2, u), mul_round(0x1.ffffecp-1f, b));

    if (!c) return add_round(mul_round(j, k), k);

    const std::uint32_t g = n <= 0.0f ? 0x82000000U : 0U;
    const float s1 = std::bit_cast<float>(g + 0x7f000000U);
    const float s2 = std::bit_cast<float>(e - g);
    if (std::fabs(n) > 192.0f) return mul_round(s1, s1);
    return mul_round(add_round(mul_round(s2, j), s2), s1);
}

[[nodiscard]] inline float swiglu_lane(float gate, float up,
                                       bool vector_lane) noexcept {
    if (vector_lane) {
        const float exp_neg = exp_sse2(0.0f - gate);
        const float activated = gate / (1.0f + exp_neg);
        return activated * up;
    }

    // GGML's scalar tail is ggml_silu_f32(x) * g, using expf.
    return (gate / (1.0f + ::expf(-gate))) * up;
}

[[nodiscard]] inline bool invalid_span_range(const void* data,
                                             std::size_t count) noexcept {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) return true;
    const auto begin = reinterpret_cast<std::uintptr_t>(data);
    const auto bytes = count * sizeof(float);
    return begin > std::numeric_limits<std::uintptr_t>::max() - bytes;
}

[[nodiscard]] inline bool partial_overlap(std::span<float> gate,
                                          std::span<const float> up) noexcept {
    if (gate.data() == up.data()) return false;
    const auto gate_begin = reinterpret_cast<std::uintptr_t>(gate.data());
    const auto up_begin = reinterpret_cast<std::uintptr_t>(up.data());
    const auto bytes = gate.size() * sizeof(float);
    return gate_begin < up_begin + bytes && up_begin < gate_begin + bytes;
}

[[nodiscard]] inline bool evaluate(std::span<const float> gate,
                                   std::span<const float> up,
                                   std::size_t i,
                                   std::size_t vector_end,
                                   float& result) noexcept {
    result = swiglu_lane(gate[i], up[i], i < vector_end);
    return std::isfinite(result);
}

} // namespace swiglu_x64_detail

// Computes gate = SiLU(gate) * up in place. Exact gate/up aliasing is safe;
// partial overlap is rejected. A preflight pass leaves gate unchanged on any
// invalid input or output overflow. No allocation is performed.
[[nodiscard]] inline SwiGLUStatus swiglu_x64_f32_in_place(
    std::span<float> gate, std::span<const float> up) noexcept {
    if (gate.empty() || gate.size() != up.size() ||
        swiglu_x64_detail::invalid_span_range(gate.data(), gate.size()) ||
        swiglu_x64_detail::invalid_span_range(up.data(), up.size())) {
        return SwiGLUStatus::invalid_shape;
    }
    if (swiglu_x64_detail::partial_overlap(gate, up)) {
        return SwiGLUStatus::partial_overlap;
    }

    for (std::size_t i = 0; i < gate.size(); ++i) {
        if (!std::isfinite(gate[i]) || !std::isfinite(up[i])) {
            return SwiGLUStatus::non_finite_input;
        }
    }

    const std::size_t vector_end = gate.size() & ~std::size_t{3};
    for (std::size_t i = 0; i < gate.size(); ++i) {
        float result = 0.0f;
        if (!swiglu_x64_detail::evaluate(gate, up, i, vector_end, result)) {
            return SwiGLUStatus::overflow;
        }
    }

    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = swiglu_x64_detail::swiglu_lane(gate[i], up[i], i < vector_end);
    }
    return SwiGLUStatus::success;
}

} // namespace lion::qwen3::detail
