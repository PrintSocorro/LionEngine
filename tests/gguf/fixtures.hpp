#pragma once

#include "lion/gguf.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lion::gguf::test_fixtures {

using Bytes = std::vector<std::byte>;

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t type;
    std::uint64_t relative_offset;
};

inline void append_u8(Bytes& bytes, std::uint8_t value) {
    bytes.push_back(static_cast<std::byte>(value));
}

inline void append_little_endian(Bytes& bytes, std::uint64_t value, std::size_t width) {
    for (std::size_t index = 0; index < width; ++index) {
        append_u8(bytes, static_cast<std::uint8_t>((value >> (index * 8)) & 0xff));
    }
}

inline void append_u16(Bytes& bytes, std::uint16_t value) {
    append_little_endian(bytes, value, sizeof(value));
}

inline void append_u32(Bytes& bytes, std::uint32_t value) {
    append_little_endian(bytes, value, sizeof(value));
}

inline void append_u64(Bytes& bytes, std::uint64_t value) {
    append_little_endian(bytes, value, sizeof(value));
}

inline void append_string(Bytes& bytes, std::string_view value) {
    append_u64(bytes, value.size());
    for (const unsigned char character : value) {
        append_u8(bytes, character);
    }
}

inline void append_header(
    Bytes& bytes,
    std::uint64_t tensor_count,
    std::uint64_t metadata_count,
    std::uint32_t version = 3) {
    append_u8(bytes, 'G');
    append_u8(bytes, 'G');
    append_u8(bytes, 'U');
    append_u8(bytes, 'F');
    append_u32(bytes, version);
    append_u64(bytes, tensor_count);
    append_u64(bytes, metadata_count);
}

inline void begin_entry(Bytes& bytes, std::string_view key, MetadataType type) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(type));
}

inline void append_tensor_descriptor(Bytes& bytes, const TensorSpec& tensor) {
    append_string(bytes, tensor.name);
    append_u32(bytes, static_cast<std::uint32_t>(tensor.dimensions.size()));
    for (const auto dimension : tensor.dimensions) {
        append_u64(bytes, dimension);
    }
    append_u32(bytes, tensor.type);
    append_u64(bytes, tensor.relative_offset);
}

inline Bytes tensor_file(
    const std::vector<TensorSpec>& tensors,
    std::size_t payload_size,
    std::optional<std::uint32_t> alignment = 32) {
    Bytes bytes;
    append_header(bytes, tensors.size(), alignment.has_value() ? 1 : 0);
    if (alignment.has_value()) {
        begin_entry(bytes, "general.alignment", MetadataType::uint32);
        append_u32(bytes, *alignment);
    }
    for (const auto& tensor : tensors) {
        append_tensor_descriptor(bytes, tensor);
    }

    const auto actual_alignment = alignment.value_or(32);
    if (actual_alignment != 0) {
        while (bytes.size() % actual_alignment != 0) {
            append_u8(bytes, 0);
        }
    }
    bytes.insert(bytes.end(), payload_size, std::byte{0});
    return bytes;
}

inline Bytes f32_f16_file() {
    return tensor_file({{"f32", {2, 3}, 0, 0}, {"f16", {2}, 1, 32}}, 36);
}

inline Bytes mixed_quantized_file() {
    // Raw GGML identifiers and independently specified packed byte ranges.
    // Descriptors are deliberately out of order. Only tensor starts are aligned.
    auto bytes = tensor_file({{"q4", {512, 2, 1, 2}, 12, 224},
                              {"f32", {1}, 0, 1376},
                              {"q8", {64, 3}, 8, 0},
                              {"f16", {1}, 1, 1408}}, 1410);
    const auto base = bytes.size() - 1410;
    bytes[base + 203] = std::byte{0x81};
    bytes[base + 1375] = std::byte{0xff};
    return bytes;
}

inline Bytes default_alignment_file() {
    return tensor_file({{"f16", {2}, 1, 0}}, 4, std::nullopt);
}

inline Bytes header_only() {
    Bytes bytes;
    append_header(bytes, 0, 0);
    return bytes;
}

inline Bytes all_supported_values() {
    Bytes bytes;
    append_header(bytes, 7, 15);

    begin_entry(bytes, "test.uint8", MetadataType::uint8);
    append_u8(bytes, 0xfe);

    begin_entry(bytes, "test.int8", MetadataType::int8);
    append_u8(bytes, static_cast<std::uint8_t>(-8));

    begin_entry(bytes, "test.uint16", MetadataType::uint16);
    append_u16(bytes, 0xfedc);

    begin_entry(bytes, "test.int16", MetadataType::int16);
    append_u16(bytes, static_cast<std::uint16_t>(-1'234));

    begin_entry(bytes, "test.uint32", MetadataType::uint32);
    append_u32(bytes, 0xfedc'ba98);

    begin_entry(bytes, "test.int32", MetadataType::int32);
    append_u32(bytes, static_cast<std::uint32_t>(-123'456));

    begin_entry(bytes, "test.float32", MetadataType::float32);
    append_u32(bytes, std::bit_cast<std::uint32_t>(1.5f));

    begin_entry(bytes, "test.bool", MetadataType::boolean);
    append_u8(bytes, 1);

    begin_entry(bytes, "test.string", MetadataType::string);
    append_string(bytes, "Lion \xF0\x9F\xA6\x81");

    begin_entry(bytes, "test.uint64", MetadataType::uint64);
    append_u64(bytes, 0xfedc'ba98'7654'3210);

    begin_entry(bytes, "test.int64", MetadataType::int64);
    append_u64(bytes, static_cast<std::uint64_t>(-9'876'543'210));

    begin_entry(bytes, "test.float64", MetadataType::float64);
    append_u64(bytes, std::bit_cast<std::uint64_t>(-2.25));

    begin_entry(bytes, "test.uint16_array", MetadataType::array);
    append_u32(bytes, static_cast<std::uint32_t>(MetadataType::uint16));
    append_u64(bytes, 3);
    append_u16(bytes, 1);
    append_u16(bytes, 65'535);
    append_u16(bytes, 42);

    begin_entry(bytes, "test.string_array", MetadataType::array);
    append_u32(bytes, static_cast<std::uint32_t>(MetadataType::string));
    append_u64(bytes, 2);
    append_string(bytes, "a");
    append_string(bytes, "caf\xC3\xA9");

    begin_entry(bytes, "test.empty_bool_array", MetadataType::array);
    append_u32(bytes, static_cast<std::uint32_t>(MetadataType::boolean));
    append_u64(bytes, 0);

    return bytes;
}

inline Bytes truncated_values() {
    auto bytes = all_supported_values();
    bytes.pop_back();
    return bytes;
}

} // namespace lion::gguf::test_fixtures
