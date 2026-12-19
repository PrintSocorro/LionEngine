#pragma once

#include "lion/quantization.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace lion::quantization::detail {

[[noreturn]] inline void fail(
    ErrorCode code, std::size_t offset, std::string_view message) {
    throw DecodeError(code, offset, std::string(message));
}

[[nodiscard]] inline std::uint16_t read_u16_le(
    std::span<const std::byte> bytes, std::size_t offset) noexcept {
    const auto low = std::to_integer<std::uint16_t>(bytes[offset]);
    const auto high = std::to_integer<std::uint16_t>(bytes[offset + 1]);
    return static_cast<std::uint16_t>(low | (high << 8));
}

// IEEE 754 binary16 to binary32. Normal values are assembled bit by bit; zero
// and subnormal values pass through ldexp, then receive the original sign.
[[nodiscard]] inline float binary16_to_float(std::uint16_t bits, std::size_t offset) {
    constexpr std::uint16_t exponent_mask = 0x7c00;
    constexpr std::uint16_t max_exponent = 0x1f;
    constexpr std::uint16_t mantissa_mask = 0x03ff;

    const auto sign_bit = static_cast<std::uint32_t>(bits & 0x8000) << 16;
    const auto exponent = static_cast<std::uint16_t>((bits & exponent_mask) >> 10);
    const auto mantissa = static_cast<std::uint16_t>(bits & mantissa_mask);

    if (exponent == max_exponent) {
        fail(ErrorCode::invalid_scale, offset,
             "quantization scale is not a finite binary16 value");
    }

    if (exponent == 0) {
        const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
        return std::bit_cast<float>(std::bit_cast<std::uint32_t>(magnitude) | sign_bit);
    }

    constexpr std::uint32_t exponent_bias = 127 - 15;
    const auto result = sign_bit |
                        ((static_cast<std::uint32_t>(exponent) + exponent_bias) << 23) |
                        (static_cast<std::uint32_t>(mantissa) << 13);
    return std::bit_cast<float>(result);
}

// Rejects a byte input overlapping the output prefix that will be written.
// Only the written prefix matters; an input in the untouched output tail is
// valid.
inline void require_disjoint(
    std::span<const std::byte> input, std::span<float> written_output) {
    if (input.empty() || written_output.empty()) {
        return;
    }

    const auto written = std::as_writable_bytes(written_output);
    const std::less<const std::byte*> before;
    if (before(input.data(), written.data() + written.size()) &&
        before(written.data(), input.data() + input.size())) {
        fail(ErrorCode::overlapping_buffers, 0,
             "quantization input and output overlap");
    }
}

} // namespace lion::quantization::detail
