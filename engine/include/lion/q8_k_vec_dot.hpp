#pragma once

// Diagnostic-only scalar Q8_K packing and Q4_K/Q6_K × Q8_K dot products.
// Arithmetic follows GGML b13024 (2ed8d0971), generic x64 fallback order.
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace lion::qwen3::detail {

inline constexpr std::size_t q8_k_elements = 256;
inline constexpr std::size_t q8_k_bytes = 292;
inline constexpr std::size_t q4_k_bytes = 144;
inline constexpr std::size_t q6_k_bytes = 210;

struct Q8KBlock {
    float d{};
    std::array<std::int8_t, q8_k_elements> qs{};
    std::array<std::int16_t, q8_k_elements / 16> bsums{};
};
static_assert(sizeof(Q8KBlock) == q8_k_bytes);
static_assert(offsetof(Q8KBlock, qs) == 4);
static_assert(offsetof(Q8KBlock, bsums) == 260);
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

enum class Q8KStatus : std::uint8_t {
    success,
    invalid_shape,
    non_finite_input,
    invalid_scale,
};

// Deterministic magic-bias nearest integer used by GGML's scalar reference.
[[nodiscard]] inline int nearest_integer(float value) noexcept {
    const float biased = value + 12582912.0F;
    const auto bits = std::bit_cast<std::uint32_t>(biased);
    return static_cast<int>(bits & 0x007fffffU) - 0x00400000;
}

// The caller supplies reusable storage with exactly one Q8_K block per 256
// input values. The entire input is checked before any output byte is written.
[[nodiscard]] inline Q8KStatus quantize_q8_k(
    std::span<const float> input, std::span<Q8KBlock> output) noexcept {
    if (input.empty() || input.size() % q8_k_elements != 0 ||
        output.size() != input.size() / q8_k_elements) {
        return Q8KStatus::invalid_shape;
    }
    for (const float x : input) {
        if (!std::isfinite(x)) return Q8KStatus::non_finite_input;
    }
    for (std::size_t block = 0; block < output.size(); ++block) {
        float signed_max = 0.0F;
        float abs_max = 0.0F;
        const auto base = block * q8_k_elements;
        for (std::size_t j = 0; j < q8_k_elements; ++j) {
            const float value = input[base + j];
            const float magnitude = std::fabs(value);
            if (magnitude > abs_max) {
                abs_max = magnitude;
                signed_max = value;
            }
        }
        if (abs_max != 0.0F) {
            const float inverse_scale = -127.0F / signed_max;
            if (!std::isfinite(inverse_scale) || inverse_scale == 0.0F ||
                !std::isfinite(1.0F / inverse_scale)) {
                return Q8KStatus::invalid_scale;
            }
        }
    }
    for (std::size_t block = 0; block < output.size(); ++block) {
        auto& packed = output[block];
        packed = {};
        float signed_max = 0.0F;
        float abs_max = 0.0F;
        const auto base = block * q8_k_elements;
        for (std::size_t j = 0; j < q8_k_elements; ++j) {
            const float value = input[base + j];
            const float magnitude = std::fabs(value);
            if (magnitude > abs_max) {
                abs_max = magnitude;
                signed_max = value;
            }
        }
        if (abs_max == 0.0F) continue;
        const float inverse_scale = -127.0F / signed_max;
        for (std::size_t j = 0; j < q8_k_elements; ++j) {
            const int quant = nearest_integer(inverse_scale * input[base + j]);
            packed.qs[j] = static_cast<std::int8_t>(quant < 127 ? quant : 127);
        }
        for (std::size_t group = 0; group < packed.bsums.size(); ++group) {
            int sum = 0;
            for (std::size_t j = 0; j < 16; ++j) {
                sum += packed.qs[group * 16 + j];
            }
            packed.bsums[group] = static_cast<std::int16_t>(sum);
        }
        packed.d = 1.0F / inverse_scale;
    }
    return Q8KStatus::success;
}

[[nodiscard]] inline std::uint8_t u8(
    std::span<const std::byte> bytes, std::size_t index) noexcept {
    return std::to_integer<std::uint8_t>(bytes[index]);
}

[[nodiscard]] inline std::uint16_t u16le(
    std::span<const std::byte> bytes, std::size_t index) noexcept {
    return static_cast<std::uint16_t>(u8(bytes, index)) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(u8(bytes, index + 1)) << 8);
}

[[nodiscard]] inline std::uint32_t u32le(
    std::span<const std::byte> bytes, std::size_t index) noexcept {
    return static_cast<std::uint32_t>(u8(bytes, index)) |
           (static_cast<std::uint32_t>(u8(bytes, index + 1)) << 8) |
           (static_cast<std::uint32_t>(u8(bytes, index + 2)) << 16) |
           (static_cast<std::uint32_t>(u8(bytes, index + 3)) << 24);
}

[[nodiscard]] inline bool half_to_float(std::uint16_t bits, float& value) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
    const auto exponent = static_cast<std::uint16_t>((bits >> 10) & 0x1fU);
    const auto mantissa = static_cast<std::uint16_t>(bits & 0x03ffU);
    if (exponent == 0x1fU) return false;
    if (exponent == 0) {
        const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
        value = std::bit_cast<float>(std::bit_cast<std::uint32_t>(magnitude) | sign);
        return true;
    }
    const auto bits32 = sign | ((static_cast<std::uint32_t>(exponent) + 112U) << 23) |
                        (static_cast<std::uint32_t>(mantissa) << 13);
    value = std::bit_cast<float>(bits32);
    return true;
}

[[nodiscard]] inline std::int8_t s8(std::span<const std::byte> bytes,
                                    std::size_t index) noexcept {
    return std::bit_cast<std::int8_t>(u8(bytes, index));
}

// One encoded matrix row times one packed activation vector. Dot products
// follow the generic GGML fallback's integer grouping and float lane order.
[[nodiscard]] inline bool dot_q4_k_q8_k(
    std::span<const std::byte> weights, std::span<const Q8KBlock> input,
    float& result) noexcept {
    if (weights.empty() || weights.size() % q4_k_bytes != 0 ||
        input.size() != weights.size() / q4_k_bytes) return false;
    for (std::size_t b = 0; b < input.size(); ++b) {
        float d = 0.0F, dmin = 0.0F;
        if (!std::isfinite(input[b].d) ||
            !half_to_float(u16le(weights, b * q4_k_bytes), d) ||
            !half_to_float(u16le(weights, b * q4_k_bytes + 2), dmin)) return false;
    }
    std::array<float, 8> sums{};
    float sumf = 0.0F;
    constexpr std::uint32_t kmask1 = 0x3f3f3f3fU;
    constexpr std::uint32_t kmask2 = 0x0f0f0f0fU;
    constexpr std::uint32_t kmask3 = 0x03030303U;
    for (std::size_t block = 0; block < input.size(); ++block) {
        const auto q8 = std::span<const std::int8_t>(input[block].qs);
        std::array<std::int8_t, q8_k_elements> unpacked{};
        const auto offset = block * q4_k_bytes;
        for (std::size_t chunk = 0; chunk < 4; ++chunk) {
            for (std::size_t lane = 0; lane < 32; ++lane) {
                const auto packed = u8(weights, offset + 16 + chunk * 32 + lane);
                unpacked[chunk * 64 + lane] = static_cast<std::int8_t>(packed & 0x0fU);
                unpacked[chunk * 64 + 32 + lane] = static_cast<std::int8_t>(packed >> 4);
            }
        }
        std::array<std::uint32_t, 4> words{
            u32le(weights, offset + 4), u32le(weights, offset + 8),
            u32le(weights, offset + 12), 0U};
        words[3] = ((words[2] >> 4) & kmask2) | (((words[1] >> 6) & kmask3) << 4);
        const std::uint32_t auxiliary = words[1] & kmask1;
        words[1] = (words[2] & kmask2) | (((words[0] >> 6) & kmask3) << 4);
        words[2] = auxiliary;
        words[0] &= kmask1;
        std::array<std::uint8_t, 8> scales{};
        std::array<std::uint8_t, 8> mins{};
        for (std::size_t j = 0; j < 8; ++j) {
            const std::size_t word = j / 4;
            const std::size_t shift = (j % 4) * 8;
            scales[j] = static_cast<std::uint8_t>((words[word] >> shift) & 0xffU);
            mins[j] = static_cast<std::uint8_t>((words[2 + j / 4] >> shift) & 0xffU);
        }
        int sumi = 0;
        for (std::size_t j = 0; j < 16; ++j) {
            sumi += static_cast<int>(input[block].bsums[j]) * mins[j / 2];
        }
        std::array<std::int32_t, 8> aux32{};
        for (std::size_t group = 0; group < 8; ++group) {
            for (std::size_t segment = 0; segment < 4; ++segment) {
                std::array<std::int16_t, 8> aux16{};
                const auto base = group * 32 + segment * 8;
                for (std::size_t lane = 0; lane < 8; ++lane) {
                    aux16[lane] = static_cast<std::int16_t>(q8[base + lane] * unpacked[base + lane]);
                }
                for (std::size_t lane = 0; lane < 8; ++lane) {
                    aux32[lane] += static_cast<std::int32_t>(scales[group]) * aux16[lane];
                }
            }
        }
        float d = 0.0F, dmin = 0.0F;
        (void)half_to_float(u16le(weights, offset), d);
        (void)half_to_float(u16le(weights, offset + 2), dmin);
        d *= input[block].d;
        dmin *= input[block].d;
        for (std::size_t lane = 0; lane < 8; ++lane) sums[lane] += d * aux32[lane];
        sumf -= dmin * sumi;
    }
    for (const float lane : sums) sumf += lane;
    result = sumf;
    return std::isfinite(result);
}

[[nodiscard]] inline bool dot_q6_k_q8_k(
    std::span<const std::byte> weights, std::span<const Q8KBlock> input,
    float& result) noexcept {
    if (weights.empty() || weights.size() % q6_k_bytes != 0 ||
        input.size() != weights.size() / q6_k_bytes) return false;
    for (std::size_t b = 0; b < input.size(); ++b) {
        float d = 0.0F;
        if (!std::isfinite(input[b].d) ||
            !half_to_float(u16le(weights, b * q6_k_bytes + 208), d)) return false;
    }
    std::array<float, 8> sums{};
    float sumf = 0.0F;
    for (std::size_t block = 0; block < input.size(); ++block) {
        const auto offset = block * q6_k_bytes;
        std::array<std::int8_t, q8_k_elements> unpacked{};
        for (std::size_t half = 0; half < 2; ++half) {
            const auto ql = offset + half * 64;
            const auto qh = offset + 128 + half * 32;
            const auto target = half * 128;
            for (std::size_t lane = 0; lane < 32; ++lane) {
                const auto low0 = u8(weights, ql + lane);
                const auto low1 = u8(weights, ql + lane + 32);
                const auto high = u8(weights, qh + lane);
                unpacked[target + lane] = static_cast<std::int8_t>(
                    ((low0 & 0x0fU) | ((high & 0x03U) << 4)) - 32);
                unpacked[target + 32 + lane] = static_cast<std::int8_t>(
                    ((low1 & 0x0fU) | (((high >> 2) & 0x03U) << 4)) - 32);
                unpacked[target + 64 + lane] = static_cast<std::int8_t>(
                    ((low0 >> 4) | (((high >> 4) & 0x03U) << 4)) - 32);
                unpacked[target + 96 + lane] = static_cast<std::int8_t>(
                    ((low1 >> 4) | (((high >> 6) & 0x03U) << 4)) - 32);
            }
        }
        std::array<std::int32_t, 8> aux32{};
        std::size_t group = 0;
        for (std::size_t segment = 0; segment < 16; ++segment) {
            const int scale = s8(weights, offset + 192 + segment);
            for (std::size_t repeat = 0; repeat < 2; ++repeat, ++group) {
                std::array<std::int16_t, 8> aux16{};
                const auto base = group * 8;
                for (std::size_t lane = 0; lane < 8; ++lane) {
                    aux16[lane] = static_cast<std::int16_t>(
                        input[block].qs[base + lane] * unpacked[base + lane]);
                }
                for (std::size_t lane = 0; lane < 8; ++lane) {
                    aux32[lane] += scale * aux16[lane];
                }
            }
        }
        float d = 0.0F;
        (void)half_to_float(u16le(weights, offset + 208), d);
        d *= input[block].d;
        for (std::size_t lane = 0; lane < 8; ++lane) sums[lane] += d * aux32[lane];
    }
    for (const float lane : sums) sumf += lane;
    result = sumf;
    return std::isfinite(result);
}

} // namespace lion::qwen3::detail
