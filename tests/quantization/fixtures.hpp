#pragma once

#include "lion/quantization.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace lion::quantization::test_fixtures {

using Bytes = std::vector<std::byte>;

inline constexpr std::uint16_t half_positive_zero = 0x0000;
inline constexpr std::uint16_t half_negative_zero = 0x8000;
inline constexpr std::uint16_t half_smallest_subnormal = 0x0001;
inline constexpr std::uint16_t half_one = 0x3c00;
inline constexpr std::uint16_t half_half = 0x3800;
inline constexpr std::uint16_t half_negative_two = 0xc000;
inline constexpr std::uint16_t half_largest_finite = 0x7bff;
inline constexpr std::uint16_t half_positive_infinity = 0x7c00;
inline constexpr std::uint16_t half_negative_infinity = 0xfc00;
inline constexpr std::uint16_t half_nan = 0x7e00;

inline void append_u16_le(Bytes& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::byte>(value & 0xff));
    bytes.push_back(static_cast<std::byte>((value >> 8) & 0xff));
}

inline void append_block(
    Bytes& bytes, std::uint16_t scale, std::span<const std::int8_t> quants) {
    if (quants.size() != q8_0_block_elements) {
        throw std::invalid_argument("Q8_0 fixture block needs exactly 32 quants");
    }

    append_u16_le(bytes, scale);
    for (const auto quant : quants) {
        bytes.push_back(static_cast<std::byte>(static_cast<std::uint8_t>(quant)));
    }
}

inline Bytes single_block() {
    std::array<std::int8_t, q8_0_block_elements> quants{};
    for (std::size_t index = 0; index < quants.size(); ++index) {
        quants[index] = static_cast<std::int8_t>(static_cast<int>(index) - 16);
    }

    Bytes bytes;
    append_block(bytes, half_one, quants);
    return bytes;
}

inline Bytes multi_block() {
    std::array<std::int8_t, q8_0_block_elements> sequential{};
    std::array<std::int8_t, q8_0_block_elements> extremes{};
    std::array<std::int8_t, q8_0_block_elements> ramp{};
    for (std::size_t index = 0; index < q8_0_block_elements; ++index) {
        sequential[index] = static_cast<std::int8_t>(static_cast<int>(index) - 16);
        extremes[index] = (index % 2 == 0) ? std::int8_t{127} : std::int8_t{-128};
        ramp[index] = static_cast<std::int8_t>(static_cast<int>(index) * 4 - 64);
    }

    Bytes bytes;
    append_block(bytes, half_one, sequential);
    append_block(bytes, half_half, extremes);
    append_block(bytes, half_negative_two, ramp);
    return bytes;
}

inline Bytes subnormal_block() {
    std::array<std::int8_t, q8_0_block_elements> quants{};
    for (std::size_t index = 0; index < quants.size(); ++index) {
        quants[index] = (index % 2 == 0) ? std::int8_t{127} : std::int8_t{-128};
    }

    Bytes bytes;
    append_block(bytes, half_smallest_subnormal, quants);
    return bytes;
}

inline Bytes invalid_scale_block() {
    std::array<std::int8_t, q8_0_block_elements> quants{};
    for (std::size_t index = 0; index < quants.size(); ++index) {
        quants[index] = static_cast<std::int8_t>(static_cast<int>(index) - 16);
    }

    Bytes bytes;
    append_block(bytes, half_nan, quants);
    return bytes;
}

inline constexpr std::size_t q4_k_groups = q4_k_block_elements / 32;
inline constexpr std::size_t q4_k_group_elements = 32;
inline constexpr std::size_t q4_k_scale_min_bytes = 12;
inline constexpr std::size_t q4_k_quant_bytes = q4_k_block_elements / 2;

struct Q4KBlock {
    std::uint16_t d = half_one;
    std::uint16_t dmin = half_positive_zero;
    std::array<std::uint8_t, q4_k_groups> scales{};
    std::array<std::uint8_t, q4_k_groups> mins{};
    std::array<std::uint8_t, q4_k_block_elements> quants{};
};

inline void validate_q4_k_block(const Q4KBlock& block) {
    for (std::size_t group = 0; group < q4_k_groups; ++group) {
        if (block.scales[group] > 0x3f) {
            throw std::invalid_argument("Q4_K fixture scale must fit in six bits");
        }
        if (block.mins[group] > 0x3f) {
            throw std::invalid_argument("Q4_K fixture minimum must fit in six bits");
        }
    }
    for (const auto quant : block.quants) {
        if (quant > 0x0f) {
            throw std::invalid_argument("Q4_K fixture quant must fit in four bits");
        }
    }
}

inline std::array<std::uint8_t, q4_k_scale_min_bytes> pack_q4_k_scale_min(
    const Q4KBlock& block) {
    std::array<std::uint8_t, q4_k_scale_min_bytes> packed{};
    for (std::size_t group = 0; group < 4; ++group) {
        packed[group] = static_cast<std::uint8_t>(
            (block.scales[group] & 0x3f) | ((block.scales[group + 4] >> 4) << 6));
        packed[group + 4] = static_cast<std::uint8_t>(
            (block.mins[group] & 0x3f) | ((block.mins[group + 4] >> 4) << 6));
        packed[group + 8] = static_cast<std::uint8_t>(
            (block.scales[group + 4] & 0x0f) | ((block.mins[group + 4] & 0x0f) << 4));
    }
    return packed;
}

inline void append_q4_k_block(Bytes& bytes, const Q4KBlock& block) {
    validate_q4_k_block(block);

    append_u16_le(bytes, block.d);
    append_u16_le(bytes, block.dmin);
    for (const auto value : pack_q4_k_scale_min(block)) {
        bytes.push_back(static_cast<std::byte>(value));
    }

    // Each 32-byte chunk stores the low nibbles of the next 32 elements and
    // the high nibbles of the following 32 elements.
    for (std::size_t chunk = 0; chunk < 4; ++chunk) {
        for (std::size_t element = 0; element < q4_k_group_elements; ++element) {
            const auto low = block.quants[chunk * 2 * q4_k_group_elements + element];
            const auto high = block.quants[chunk * 2 * q4_k_group_elements +
                                           q4_k_group_elements + element];
            bytes.push_back(static_cast<std::byte>(low | (high << 4)));
        }
    }
}

inline Q4KBlock q4_k_single_params() {
    Q4KBlock block{};
    block.d = half_one;
    block.dmin = half_half;
    block.scales = {1, 2, 3, 4, 0x15, 0x26, 0x37, 0x3f};
    block.mins = {8, 7, 6, 5, 0x18, 0x29, 0x3a, 0x3f};
    for (std::size_t index = 0; index < q4_k_block_elements; ++index) {
        block.quants[index] = static_cast<std::uint8_t>(
            (index % 16) ^ (index / q4_k_group_elements));
    }
    return block;
}

inline Bytes q4_k_single_block() {
    Bytes bytes;
    append_q4_k_block(bytes, q4_k_single_params());
    return bytes;
}

inline std::array<Q4KBlock, 3> q4_k_multi_params() {
    Q4KBlock first = q4_k_single_params();

    Q4KBlock second{};
    second.d = half_half;
    second.dmin = half_one;
    second.scales = {0x3f, 0x30, 0x21, 0x12, 0x03, 0x04, 0x05, 0x06};
    second.mins = {0x06, 0x05, 0x04, 0x03, 0x12, 0x21, 0x30, 0x3f};
    for (std::size_t index = 0; index < q4_k_block_elements; ++index) {
        second.quants[index] = static_cast<std::uint8_t>((index * 3 + 7) % 16);
    }

    Q4KBlock third{};
    third.d = half_negative_two;
    third.dmin = half_positive_zero;
    third.scales = {1, 2, 3, 4, 5, 6, 7, 8};
    third.mins.fill(0);
    for (std::size_t index = 0; index < q4_k_block_elements; ++index) {
        third.quants[index] = static_cast<std::uint8_t>(15 - (index % 16));
    }

    return {first, second, third};
}

inline Bytes q4_k_multi_block() {
    Bytes bytes;
    for (const auto& block : q4_k_multi_params()) {
        append_q4_k_block(bytes, block);
    }
    return bytes;
}

inline Bytes q4_k_subnormal_block() {
    Q4KBlock block{};
    block.d = half_smallest_subnormal;
    block.dmin = half_smallest_subnormal;
    block.scales = {1, 2, 3, 4, 5, 6, 7, 8};
    block.mins = {8, 7, 6, 5, 4, 3, 2, 1};
    for (std::size_t index = 0; index < q4_k_block_elements; ++index) {
        block.quants[index] = static_cast<std::uint8_t>(index % 16);
    }

    Bytes bytes;
    append_q4_k_block(bytes, block);
    return bytes;
}

inline Bytes q4_k_invalid_dmin_block() {
    Q4KBlock block = q4_k_single_params();
    block.dmin = half_positive_infinity;

    Bytes bytes;
    append_q4_k_block(bytes, block);
    return bytes;
}

} // namespace lion::quantization::test_fixtures
