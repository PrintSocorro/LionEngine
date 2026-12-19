#include "lion/quantization.hpp"

#include "common.hpp"

#include <bit>
#include <cstdint>

namespace lion::quantization {
namespace {

static_assert(q8_0_block_bytes == 2 + q8_0_block_elements);
static_assert(q8_0_block_elements == 32);

} // namespace

std::size_t dequantize_q8_0(
    std::span<const std::byte> blocks, std::span<float> output) {
    const auto block_count = blocks.size() / q8_0_block_bytes;
    const auto remainder = blocks.size() % q8_0_block_bytes;
    if (remainder != 0) {
        detail::fail(ErrorCode::truncated_block, block_count * q8_0_block_bytes,
                     "Q8_0 input ends with an incomplete block");
    }

    const auto element_count = block_count * q8_0_block_elements;
    if (output.size() < element_count) {
        detail::fail(ErrorCode::output_too_small, 0,
                     "output span is smaller than the decoded Q8_0 element count");
    }

    if (element_count == 0) {
        return 0;
    }
    detail::require_disjoint(blocks, output.first(element_count));

    // Validate every scale before writing so a bad block cannot leave a
    // partially decoded output behind.
    for (std::size_t block = 0; block < block_count; ++block) {
        const auto offset = block * q8_0_block_bytes;
        (void)detail::binary16_to_float(detail::read_u16_le(blocks, offset), offset);
    }

    for (std::size_t block = 0; block < block_count; ++block) {
        const auto block_offset = block * q8_0_block_bytes;
        const float scale =
            detail::binary16_to_float(detail::read_u16_le(blocks, block_offset), block_offset);
        const auto element_offset = block * q8_0_block_elements;

        for (std::size_t element = 0; element < q8_0_block_elements; ++element) {
            const auto bits = std::to_integer<std::uint8_t>(
                blocks[block_offset + 2 + element]);
            const auto quant = std::bit_cast<std::int8_t>(bits);
            output[element_offset + element] = scale * static_cast<float>(quant);
        }
    }

    return element_count;
}

} // namespace lion::quantization
