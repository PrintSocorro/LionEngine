#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace lion::quantization {

// GGML Q8_0 layout pinned to revision
// 795de7bc58446f6fa425121372fc22aa259dbbd2: one binary16 scale followed by
// 32 signed 8-bit quants. A block is stored little-endian in 34 bytes.
inline constexpr std::size_t q8_0_block_elements = 32;
inline constexpr std::size_t q8_0_block_bytes = 34;

// GGML Q4_K layout pinned to the same revision: two binary16 super-block
// scales (d and dmin), 12 packed bytes with eight 6-bit group scales and eight
// 6-bit group minimums, then 128 bytes holding 256 4-bit quants. A block is
// stored little-endian in 144 bytes.
inline constexpr std::size_t q4_k_block_elements = 256;
inline constexpr std::size_t q4_k_block_bytes = 144;

// GGML Q6_K layout pinned to the same revision: 128 low-nibble bytes, 64
// bytes with packed upper two bits, sixteen signed 8-bit subgroup scales,
// followed by the little-endian binary16 super-block scale. A block stores
// 256 values in 210 bytes.
inline constexpr std::size_t q6_k_block_elements = 256;
inline constexpr std::size_t q6_k_block_bytes = 210;

enum class ErrorCode {
    truncated_block,
    invalid_scale,
    output_too_small,
    overlapping_buffers,
    size_overflow,
};

class DecodeError final : public std::runtime_error {
public:
    DecodeError(ErrorCode code, std::size_t offset, const std::string& message)
        : std::runtime_error(message), code_(code), offset_(offset) {}

    [[nodiscard]] ErrorCode code() const noexcept { return code_; }

    // Byte offset in the input where the error was detected. Zero when the
    // output span is too small or overlaps the input.
    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }

private:
    ErrorCode code_;
    std::size_t offset_;
};

// Decodes little-endian Q8_0 blocks into FP32 as output[i] = scale * quant.
// The input must contain whole blocks; an empty input is valid and decodes to
// zero elements. Non-finite binary16 scales (infinity or NaN) are rejected.
// Subnormal, zero and negative finite scales are accepted.
//
// On success writes blocks * 32 floats and returns that count. The output span
// may be larger and its tail is left untouched. The output is not modified if
// DecodeError is thrown. The input cannot overlap the written output prefix.
[[nodiscard]] std::size_t dequantize_q8_0(
    std::span<const std::byte> blocks,
    std::span<float> output);

// Decodes little-endian Q4_K blocks into FP32 as
// output[element] = d * group_scale * quant - dmin * group_min, where the
// eight 32-element groups use six-bit scales and minimums from each block.
// The input must contain whole blocks; an empty input is valid and decodes to
// zero elements. Non-finite binary16 values in either d or dmin are rejected;
// subnormal, zero and negative finite values are accepted.
//
// On success writes blocks * 256 floats and returns that count. The output span
// may be larger and its tail is left untouched. The output is not modified if
// DecodeError is thrown. The input cannot overlap the written output prefix.
[[nodiscard]] std::size_t dequantize_q4_k(
    std::span<const std::byte> blocks,
    std::span<float> output);

// Decodes little-endian Q6_K blocks into FP32 as
// output[i] = d * signed_group_scale[i / 16] * signed_6_bit_quant[i]. The
// quant range is [-32, 31], and each block has sixteen 16-element groups.
// Non-finite binary16 super-block scales are rejected; finite zero, subnormal,
// and negative scales are accepted.
//
// On success writes blocks * 256 floats and returns that count. The output span
// may be larger and its tail is left untouched. The output is not modified if
// DecodeError is thrown. The input cannot overlap the written output prefix.
[[nodiscard]] std::size_t dequantize_q6_k(
    std::span<const std::byte> blocks,
    std::span<float> output);

} // namespace lion::quantization
