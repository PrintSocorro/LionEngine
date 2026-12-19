#include "lion/quantization.hpp"

#include "common.hpp"
#include "q6_k_layout.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>

namespace lion::quantization {
namespace {

static_assert(q6_k_block_bytes == 128 + 64 + 16 + 2);
static_assert(q6_k_block_elements == 256);

inline constexpr std::size_t q6_k_qh_offset = 128;
inline constexpr std::size_t q6_k_scales_offset = 192;
inline constexpr std::size_t q6_k_scale_offset = 208;

[[nodiscard]] std::uint8_t byte_at(
    std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

[[nodiscard]] std::int8_t signed_byte_at(
    std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::bit_cast<std::int8_t>(byte_at(bytes, offset));
}

[[nodiscard]] int q6_quant(
    std::uint8_t low_nibble, std::uint8_t high_bits) noexcept {
    return static_cast<int>(low_nibble | (high_bits << 4)) - 32;
}

} // namespace

std::size_t dequantize_q6_k(
    std::span<const std::byte> blocks, std::span<float> output) {
    const auto block_count = blocks.size() / q6_k_block_bytes;
    const auto remainder = blocks.size() % q6_k_block_bytes;
    if (remainder != 0) {
        detail::fail(ErrorCode::truncated_block,
                     block_count * q6_k_block_bytes,
                     "Q6_K input ends with an incomplete block");
    }

    std::size_t element_count = 0;
    if (!detail::checked_q6_k_element_count(block_count, element_count)) {
        detail::fail(ErrorCode::size_overflow, 0,
                     "decoded Q6_K element count overflows the host range");
    }
    if (output.size() < element_count) {
        detail::fail(ErrorCode::output_too_small, 0,
                     "output span is smaller than the decoded Q6_K element count");
    }
    if (element_count == 0) {
        return 0;
    }
    detail::require_disjoint(blocks, output.first(element_count));

    // Check every block scale before writing, so an invalid later block cannot
    // leave a partially decoded result.
    for (std::size_t block = 0; block < block_count; ++block) {
        const auto offset = block * q6_k_block_bytes + q6_k_scale_offset;
        (void)detail::binary16_to_float(detail::read_u16_le(blocks, offset), offset);
    }

    for (std::size_t block = 0; block < block_count; ++block) {
        const auto block_offset = block * q6_k_block_bytes;
        const auto element_offset = block * q6_k_block_elements;
        const float super_scale = detail::binary16_to_float(
            detail::read_u16_le(blocks, block_offset + q6_k_scale_offset),
            block_offset + q6_k_scale_offset);

        for (std::size_t half = 0; half < 2; ++half) {
            const auto half_element_offset = element_offset + half * 128;
            const auto ql_offset = block_offset + half * 64;
            const auto qh_offset = block_offset + q6_k_qh_offset + half * 32;
            const auto scales_offset = block_offset + q6_k_scales_offset + half * 8;

            for (std::size_t lane = 0; lane < 32; ++lane) {
                const auto subgroup = lane / 16;
                const auto qh = byte_at(blocks, qh_offset + lane);
                const auto ql_first = byte_at(blocks, ql_offset + lane);
                const auto ql_second = byte_at(blocks, ql_offset + lane + 32);

                const int q1 = q6_quant(ql_first & 0x0f, qh & 0x03);
                const int q2 = q6_quant(ql_second & 0x0f, (qh >> 2) & 0x03);
                const int q3 = q6_quant(ql_first >> 4, (qh >> 4) & 0x03);
                const int q4 = q6_quant(ql_second >> 4, (qh >> 6) & 0x03);

                const auto write = [&](std::size_t group, int quant, std::size_t index) {
                    const float group_scale = static_cast<float>(signed_byte_at(
                        blocks, scales_offset + group));
                    output[half_element_offset + index] =
                        super_scale * group_scale * static_cast<float>(quant);
                };

                write(subgroup, q1, lane);
                write(subgroup + 2, q2, lane + 32);
                write(subgroup + 4, q3, lane + 64);
                write(subgroup + 6, q4, lane + 96);
            }
        }
    }

    return element_count;
}

} // namespace lion::quantization
