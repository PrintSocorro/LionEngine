#include "lion/quantization.hpp"

#include "common.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace lion::quantization {
namespace {

static_assert(q4_k_block_bytes == 2 + 2 + 12 + 128);
static_assert(q4_k_block_elements == 256);

inline constexpr std::size_t q4_k_scale_min_offset = 4;
inline constexpr std::size_t q4_k_quant_offset = 16;
inline constexpr std::size_t q4_k_group_elements = 32;

struct ScaleMin {
    std::uint8_t scale;
    std::uint8_t minimum;
};

[[nodiscard]] std::uint8_t byte_at(
    std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

// Mirrors GGML get_scale_min_k4: groups 0..3 keep their six-bit scale and
// minimum in the low bits of the first eight packed bytes. Groups 4..7 store
// the low four bits in bytes 8..11 and the high two bits in the unused top
// bits of the first eight bytes.
[[nodiscard]] ScaleMin scale_min_at(
    std::span<const std::byte> scales, std::size_t group) noexcept {
    if (group < 4) {
        return {static_cast<std::uint8_t>(byte_at(scales, group) & 0x3f),
                static_cast<std::uint8_t>(byte_at(scales, group + 4) & 0x3f)};
    }

    const auto tail = group - 4;
    return {
        static_cast<std::uint8_t>((byte_at(scales, 8 + tail) & 0x0f) |
                                  ((byte_at(scales, tail) >> 6) << 4)),
        static_cast<std::uint8_t>((byte_at(scales, 8 + tail) >> 4) |
                                  ((byte_at(scales, 4 + tail) >> 6) << 4)),
    };
}

} // namespace

std::size_t dequantize_q4_k(
    std::span<const std::byte> blocks, std::span<float> output) {
    const auto block_count = blocks.size() / q4_k_block_bytes;
    const auto remainder = blocks.size() % q4_k_block_bytes;
    if (remainder != 0) {
        detail::fail(ErrorCode::truncated_block, block_count * q4_k_block_bytes,
                     "Q4_K input ends with an incomplete block");
    }

    if (block_count > std::numeric_limits<std::size_t>::max() / q4_k_block_elements) {
        detail::fail(ErrorCode::output_too_small, 0,
                     "output span cannot hold the decoded Q4_K element count");
    }
    const auto element_count = block_count * q4_k_block_elements;
    if (output.size() < element_count) {
        detail::fail(ErrorCode::output_too_small, 0,
                     "output span is smaller than the decoded Q4_K element count");
    }

    if (element_count == 0) {
        return 0;
    }
    detail::require_disjoint(blocks, output.first(element_count));

    // Validate both super-block scales before writing so a bad block cannot
    // leave a partially decoded output behind.
    for (std::size_t block = 0; block < block_count; ++block) {
        const auto offset = block * q4_k_block_bytes;
        (void)detail::binary16_to_float(detail::read_u16_le(blocks, offset), offset);
        (void)detail::binary16_to_float(detail::read_u16_le(blocks, offset + 2), offset + 2);
    }

    for (std::size_t block = 0; block < block_count; ++block) {
        const auto block_offset = block * q4_k_block_bytes;
        const auto element_offset = block * q4_k_block_elements;
        const float scale =
            detail::binary16_to_float(detail::read_u16_le(blocks, block_offset), block_offset);
        const float minimum = detail::binary16_to_float(
            detail::read_u16_le(blocks, block_offset + 2), block_offset + 2);
        const auto packed_scales =
            blocks.subspan(block_offset + q4_k_scale_min_offset, 12);

        for (std::size_t chunk = 0; chunk < 4; ++chunk) {
            const auto first_group = chunk * 2;
            const auto first = scale_min_at(packed_scales, first_group);
            const auto second = scale_min_at(packed_scales, first_group + 1);
            const float first_scale = scale * static_cast<float>(first.scale);
            const float first_min = minimum * static_cast<float>(first.minimum);
            const float second_scale = scale * static_cast<float>(second.scale);
            const float second_min = minimum * static_cast<float>(second.minimum);

            for (std::size_t element = 0; element < q4_k_group_elements; ++element) {
                const auto quant = byte_at(
                    blocks,
                    block_offset + q4_k_quant_offset + chunk * q4_k_group_elements + element);
                output[element_offset + first_group * q4_k_group_elements + element] =
                    first_scale * static_cast<float>(quant & 0x0f) - first_min;
                output[element_offset + (first_group + 1) * q4_k_group_elements + element] =
                    second_scale * static_cast<float>(quant >> 4) - second_min;
            }
        }
    }

    return element_count;
}

} // namespace lion::quantization
