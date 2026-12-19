#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace lion::gguf {

// GGUF v3, little-endian, with every scalar metadata type and flat arrays.
// Nested arrays are valid in GGUF but are outside this parser's current subset.
enum class MetadataType : std::uint32_t {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

using MetadataScalar = std::variant<
    std::uint8_t,
    std::int8_t,
    std::uint16_t,
    std::int16_t,
    std::uint32_t,
    std::int32_t,
    float,
    bool,
    std::string,
    std::uint64_t,
    std::int64_t,
    double>;

struct MetadataArray {
    MetadataType element_type{};
    std::vector<MetadataScalar> values;
};

using MetadataValue = std::variant<MetadataScalar, MetadataArray>;

struct MetadataEntry {
    std::string key;
    MetadataValue value;
};

struct Header {
    std::uint32_t version{};
    std::uint64_t tensor_count{};
    std::vector<MetadataEntry> metadata;

    // Absolute byte offset from the start of the parsed input.
    std::size_t tensor_descriptors_offset{};
};

enum class TensorType : std::uint32_t {
    float32 = 0,
    float16 = 1,
    q8_0 = 8,
    q4_k = 12,
    q6_k = 14,
};

struct TensorDescriptor {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    TensorType type{};

    // Offset stored in the file, relative to File::tensor_data_offset.
    std::uint64_t relative_offset{};

    // Absolute byte interval in the parsed input, excluding alignment padding.
    // For quantized types data_size counts encoded bytes, not decoded floats.
    std::size_t data_offset{};
    std::size_t data_size{};
};

struct File {
    Header header;
    std::uint32_t alignment{};
    std::size_t tensor_data_offset{};
    std::vector<TensorDescriptor> tensors;
};

enum class ErrorCode {
    invalid_magic,
    unsupported_endianness,
    unsupported_version,
    truncated,
    invalid_key,
    duplicate_key,
    invalid_metadata_type,
    unsupported_nested_array,
    invalid_boolean,
    invalid_utf8,
    size_limit_exceeded,
    invalid_tensor_name,
    duplicate_tensor_name,
    invalid_dimensions,
    unsupported_tensor_type,
    invalid_alignment,
    misaligned_tensor_offset,
    invalid_padding,
    data_out_of_bounds,
    overlapping_tensor_data,
    arithmetic_overflow,
};

class ParseError final : public std::runtime_error {
public:
    ParseError(ErrorCode code, std::size_t offset, const std::string& message);

    [[nodiscard]] ErrorCode code() const noexcept { return code_; }
    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }

private:
    ErrorCode code_;
    std::size_t offset_;
};

// Parses the fixed header and all metadata from bytes without reading tensor
// descriptors. The input may end at tensor_descriptors_offset or contain the
// rest of the file. Trailing bytes are never consumed by this function.
//
// Counts and variable-length values are checked against the remaining input
// before every file-driven allocation. Invalid input throws ParseError; an
// actual allocation failure remains std::bad_alloc or std::length_error.
[[nodiscard]] Header parse_header(std::span<const std::byte> bytes);

// Validates F32, F16, Q8_0, Q4_K and Q6_K descriptors, alignment, zero padding and
// intervals without copying or decoding payloads. Only F32/F16 allow scalars.
// Quantized rows require a first axis divisible by 32 (Q8_0) or 256 (Q4_K/Q6_K),
// even when another axis is zero. Any zero dimension denotes an empty payload.
// The input must outlive any use of the returned byte intervals.
[[nodiscard]] File parse_file(std::span<const std::byte> bytes);

} // namespace lion::gguf
