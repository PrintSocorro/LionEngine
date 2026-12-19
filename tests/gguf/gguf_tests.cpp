#include "lion/gguf.hpp"

#include "fixtures.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using lion::gguf::ErrorCode;
using lion::gguf::File;
using lion::gguf::Header;
using lion::gguf::MetadataArray;
using lion::gguf::MetadataScalar;
using lion::gguf::MetadataType;
using lion::gguf::ParseError;
using lion::gguf::TensorType;
using namespace lion::gguf::test_fixtures;

class TestFailure final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void check(bool condition, std::string_view message) {
    if (!condition) {
        throw TestFailure(std::string(message));
    }
}

[[nodiscard]] Header parse(const Bytes& bytes) {
    return lion::gguf::parse_header(std::span<const std::byte>(bytes.data(), bytes.size()));
}

[[nodiscard]] File parse_complete(const Bytes& bytes) {
    return lion::gguf::parse_file(std::span<const std::byte>(bytes.data(), bytes.size()));
}

void expect_error(ErrorCode expected, const Bytes& bytes, std::string_view message) {
    try {
        (void)parse(bytes);
    } catch (const ParseError& error) {
        if (error.code() != expected) {
            throw TestFailure(
                std::string(message) + ": wrong error code " +
                std::to_string(static_cast<unsigned>(error.code())) + ": " + error.what());
        }
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string(message) + ": wrong exception: " + error.what());
    }
    throw TestFailure(std::string(message) + ": no exception");
}

void expect_file_error(ErrorCode expected, const Bytes& bytes, std::string_view message) {
    try {
        (void)parse_complete(bytes);
    } catch (const ParseError& error) {
        if (error.code() != expected) {
            throw TestFailure(
                std::string(message) + ": wrong error code " +
                std::to_string(static_cast<unsigned>(error.code())) + ": " + error.what());
        }
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string(message) + ": wrong exception: " + error.what());
    }
    throw TestFailure(std::string(message) + ": no exception");
}

template <typename T>
void check_scalar(const Header& header, std::size_t index, const T& expected) {
    const auto& scalar = std::get<MetadataScalar>(header.metadata[index].value);
    check(std::get<T>(scalar) == expected, "scalar metadata value differs");
}

void valid_header_and_descriptor_offset() {
    const auto bytes = header_only();
    const auto header = parse(bytes);
    check(header.version == 3, "GGUF version");
    check(header.tensor_count == 0, "empty tensor count");
    check(header.metadata.empty(), "empty metadata");
    check(header.tensor_descriptors_offset == 24, "fixed header size");

    Bytes with_descriptors;
    append_header(with_descriptors, 3, 0);
    append_u32(with_descriptors, 0xaabb'ccdd);
    const auto with_trailing_data = parse(with_descriptors);
    check(with_trailing_data.tensor_count == 3, "tensor count is retained");
    check(with_trailing_data.tensor_descriptors_offset == 24,
          "descriptor bytes are not consumed");
}

void all_scalar_values() {
    const auto bytes = all_supported_values();
    const auto header = parse(bytes);
    check(header.tensor_count == 7, "metadata fixture tensor count");
    check(header.metadata.size() == 15, "metadata entry count");
    check(header.tensor_descriptors_offset == bytes.size(), "metadata end offset");

    check_scalar<std::uint8_t>(header, 0, 0xfe);
    check_scalar<std::int8_t>(header, 1, -8);
    check_scalar<std::uint16_t>(header, 2, 0xfedc);
    check_scalar<std::int16_t>(header, 3, -1'234);
    check_scalar<std::uint32_t>(header, 4, 0xfedc'ba98);
    check_scalar<std::int32_t>(header, 5, -123'456);
    check_scalar<float>(header, 6, 1.5f);
    check_scalar<bool>(header, 7, true);
    check_scalar<std::string>(header, 8, "Lion \xF0\x9F\xA6\x81");
    check_scalar<std::uint64_t>(header, 9, 0xfedc'ba98'7654'3210);
    check_scalar<std::int64_t>(header, 10, -9'876'543'210);
    check_scalar<double>(header, 11, -2.25);

    check(header.metadata[0].key == "test.uint8", "first metadata key");
    check(header.metadata[11].key == "test.float64", "last scalar metadata key");
}

void flat_array_values() {
    const auto header = parse(all_supported_values());

    const auto& integers = std::get<MetadataArray>(header.metadata[12].value);
    check(integers.element_type == MetadataType::uint16, "integer array element type");
    check(integers.values.size() == 3, "integer array size");
    check(std::get<std::uint16_t>(integers.values[0]) == 1, "integer array first value");
    check(std::get<std::uint16_t>(integers.values[1]) == 65'535, "integer array maximum");
    check(std::get<std::uint16_t>(integers.values[2]) == 42, "integer array last value");

    const auto& strings = std::get<MetadataArray>(header.metadata[13].value);
    check(strings.element_type == MetadataType::string, "string array element type");
    check(strings.values.size() == 2, "string array size");
    check(std::get<std::string>(strings.values[0]) == "a", "string array first value");
    check(std::get<std::string>(strings.values[1]) == "caf\xC3\xA9", "string array UTF-8");

    const auto& empty = std::get<MetadataArray>(header.metadata[14].value);
    check(empty.element_type == MetadataType::boolean, "empty array element type");
    check(empty.values.empty(), "empty array size");
}

void every_truncation_is_rejected() {
    const auto complete = all_supported_values();
    for (std::size_t size = 0; size < complete.size(); ++size) {
        const Bytes prefix(complete.begin(), complete.begin() + static_cast<std::ptrdiff_t>(size));
        expect_error(ErrorCode::truncated, prefix, "truncated valid fixture");
    }

    const auto truncated = truncated_values();
    check(truncated.size() + 1 == complete.size(), "truncated fixture construction");
    expect_error(ErrorCode::truncated, truncated, "last byte removed");
}

void magic_version_and_endianness() {
    auto invalid_magic = header_only();
    invalid_magic[0] = static_cast<std::byte>('X');
    expect_error(ErrorCode::invalid_magic, invalid_magic, "invalid magic");

    const Bytes reversed_magic{
        static_cast<std::byte>('F'),
        static_cast<std::byte>('U'),
        static_cast<std::byte>('G'),
        static_cast<std::byte>('G'),
    };
    expect_error(ErrorCode::invalid_magic, reversed_magic, "reversed magic");

    auto big_endian = header_only();
    big_endian[4] = std::byte{0};
    big_endian[7] = std::byte{3};
    expect_error(ErrorCode::unsupported_endianness, big_endian, "big-endian version");

    for (const std::uint32_t version : {1U, 2U, 4U, 0xffff'ffffU}) {
        Bytes bytes;
        append_header(bytes, 0, 0, version);
        expect_error(ErrorCode::unsupported_version, bytes, "unsupported version");
    }
}

void invalid_types_and_boolean() {
    Bytes invalid_type;
    append_header(invalid_type, 0, 1);
    append_string(invalid_type, "test.value");
    append_u32(invalid_type, 13);
    expect_error(ErrorCode::invalid_metadata_type, invalid_type, "unknown scalar type");

    Bytes invalid_array_type;
    append_header(invalid_array_type, 0, 1);
    begin_entry(invalid_array_type, "test.value", MetadataType::array);
    append_u32(invalid_array_type, 13);
    expect_error(ErrorCode::invalid_metadata_type, invalid_array_type, "unknown array type");

    Bytes nested_array;
    append_header(nested_array, 0, 1);
    begin_entry(nested_array, "test.value", MetadataType::array);
    append_u32(nested_array, static_cast<std::uint32_t>(MetadataType::array));
    expect_error(ErrorCode::unsupported_nested_array, nested_array, "nested array");

    Bytes invalid_bool;
    append_header(invalid_bool, 0, 1);
    begin_entry(invalid_bool, "test.value", MetadataType::boolean);
    append_u8(invalid_bool, 2);
    expect_error(ErrorCode::invalid_boolean, invalid_bool, "invalid boolean");
}

void key_validation_and_duplicates() {
    for (const std::string_view key : {"Test.value", "test..value", "test.value.", "test.-value"}) {
        Bytes bytes;
        append_header(bytes, 0, 1);
        begin_entry(bytes, key, MetadataType::uint8);
        append_u8(bytes, 0);
        expect_error(ErrorCode::invalid_key, bytes, "invalid metadata key");
    }

    Bytes duplicate;
    append_header(duplicate, 0, 2);
    begin_entry(duplicate, "test.same", MetadataType::uint8);
    append_u8(duplicate, 1);
    begin_entry(duplicate, "test.same", MetadataType::uint8);
    append_u8(duplicate, 2);
    expect_error(ErrorCode::duplicate_key, duplicate, "duplicate metadata key");

    Bytes oversized_key;
    append_header(oversized_key, 0, 1);
    append_u64(oversized_key, 65'536);
    append_u64(oversized_key, 0); // Satisfies the count precheck; no key bytes are read.
    expect_error(ErrorCode::size_limit_exceeded, oversized_key, "oversized metadata key");
}

void invalid_utf8_and_large_lengths() {
    Bytes invalid_utf8;
    append_header(invalid_utf8, 0, 1);
    begin_entry(invalid_utf8, "test.utf8", MetadataType::string);
    append_u64(invalid_utf8, 1);
    append_u8(invalid_utf8, 0x80);
    expect_error(ErrorCode::invalid_utf8, invalid_utf8, "invalid UTF-8 string");

    Bytes oversized_metadata_count;
    append_header(oversized_metadata_count, 0, std::numeric_limits<std::uint64_t>::max());
    expect_error(ErrorCode::truncated, oversized_metadata_count, "huge metadata count");

    Bytes oversized_string;
    append_header(oversized_string, 0, 1);
    begin_entry(oversized_string, "test.string", MetadataType::string);
    append_u64(oversized_string, std::numeric_limits<std::uint64_t>::max());
    expect_error(ErrorCode::truncated, oversized_string, "huge string length");

    Bytes oversized_array;
    append_header(oversized_array, 0, 1);
    begin_entry(oversized_array, "test.array", MetadataType::array);
    append_u32(oversized_array, static_cast<std::uint32_t>(MetadataType::uint32));
    append_u64(oversized_array, std::numeric_limits<std::uint64_t>::max());
    expect_error(ErrorCode::truncated, oversized_array, "huge array count");
}

void complete_tensor_files() {
    const auto bytes = f32_f16_file();
    const auto file = parse_complete(bytes);
    check(file.header.tensor_count == 2, "complete file tensor count");
    check(file.alignment == 32, "explicit tensor alignment");
    check(file.tensor_data_offset % 32 == 0, "absolute tensor data alignment");
    check(file.tensors.size() == 2, "descriptor count");

    const auto& f32 = file.tensors[0];
    check(f32.name == "f32", "F32 tensor name");
    check(f32.dimensions == std::vector<std::uint64_t>{2, 3}, "F32 dimensions");
    check(f32.type == TensorType::float32, "F32 tensor type");
    check(f32.relative_offset == 0, "F32 relative offset");
    check(f32.data_offset == file.tensor_data_offset, "F32 absolute offset");
    check(f32.data_size == 24, "F32 byte size");

    const auto& f16 = file.tensors[1];
    check(f16.name == "f16", "F16 tensor name");
    check(f16.dimensions == std::vector<std::uint64_t>{2}, "F16 dimensions");
    check(f16.type == TensorType::float16, "F16 tensor type");
    check(f16.relative_offset == 32, "F16 relative offset");
    check(f16.data_offset == file.tensor_data_offset + 32, "F16 absolute offset");
    check(f16.data_size == 4, "F16 byte size");

    const auto default_file = parse_complete(default_alignment_file());
    check(default_file.header.metadata.empty(), "default alignment has no metadata");
    check(default_file.alignment == 32, "default alignment value");
    check(default_file.tensor_data_offset % 32 == 0, "default data alignment");
    check(default_file.tensors[0].data_size == 4, "default alignment payload size");

    const auto non_power_of_two = parse_complete(tensor_file({{"f32", {1}, 0, 0}}, 4, 24));
    check(non_power_of_two.alignment == 24, "multiple-of-eight alignment");
    check(non_power_of_two.tensor_data_offset % 24 == 0, "24-byte data alignment");

    const auto no_tensors = parse_complete(tensor_file({}, 0));
    check(no_tensors.tensors.empty(), "zero-tensor file");
    check(no_tensors.tensor_data_offset >= no_tensors.header.tensor_descriptors_offset,
          "zero-tensor data follows descriptors");
    check(no_tensors.tensor_data_offset % 32 == 0, "zero-tensor data alignment");

    const auto scalar = parse_complete(tensor_file({{"scalar", {}, 0, 0}}, 4));
    check(scalar.tensors[0].dimensions.empty(), "scalar dimensions");
    check(scalar.tensors[0].data_size == 4, "scalar element size");

    const auto empty = parse_complete(tensor_file({{"empty", {4, 0, 3}, 1, 0}}, 0));
    check(empty.tensors[0].dimensions.size() == 3, "empty tensor dimensions");
    check(empty.tensors[0].data_size == 0, "zero dimension produces empty data");

    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    const auto zero_last = parse_complete(tensor_file({{"zero_last", {maximum, 2, 0}, 1, 0}}, 0));
    check(zero_last.tensors[0].data_size == 0, "empty size independent of axis order");
}

void tensor_count_names_and_duplicates() {
    Bytes excessive_count;
    append_header(excessive_count, std::numeric_limits<std::uint64_t>::max(), 0);
    expect_file_error(ErrorCode::truncated, excessive_count, "huge tensor count");

    expect_file_error(
        ErrorCode::invalid_tensor_name, tensor_file({{"", {1}, 0, 0}}, 4), "empty tensor name");

    const std::string oversized_name(65, 'n');
    expect_file_error(
        ErrorCode::size_limit_exceeded,
        tensor_file({{oversized_name, {1}, 0, 0}}, 4),
        "oversized tensor name");

    const std::string maximum_name(64, 'n');
    const auto maximum = parse_complete(tensor_file({{maximum_name, {1}, 0, 0}}, 4));
    check(maximum.tensors[0].name == maximum_name, "64-byte tensor name");

    const std::string invalid_utf8_name("bad\x80", 4);
    expect_file_error(
        ErrorCode::invalid_utf8,
        tensor_file({{invalid_utf8_name, {1}, 0, 0}}, 4),
        "invalid UTF-8 tensor name");

    expect_file_error(
        ErrorCode::duplicate_tensor_name,
        tensor_file({{"same", {1}, 0, 0}, {"same", {1}, 1, 32}}, 36),
        "duplicate tensor name");
}

void dimensions_and_tensor_types() {
    expect_file_error(
        ErrorCode::invalid_dimensions,
        tensor_file({{"tensor", {1, 1, 1, 1, 1}, 0, 0}}, 4),
        "five tensor dimensions");

    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    expect_file_error(
        ErrorCode::arithmetic_overflow,
        tensor_file({{"tensor", {maximum, 2}, 0, 0}}, 0),
        "element count overflow");
    expect_file_error(
        ErrorCode::arithmetic_overflow,
        tensor_file({{"tensor", {maximum / 2 + 1}, 0, 0}}, 0),
        "F32 byte size overflow");

    for (const std::uint32_t type : {2U, 4U, 7U, 9U, 11U, 13U, 28U, 0xffff'ffffU}) {
        expect_file_error(
            ErrorCode::unsupported_tensor_type,
            tensor_file({{"tensor", {1}, type, 0}}, 4),
            "unsupported tensor type");
    }
}

void quantized_rows_and_mixed_offsets() {
    const auto bytes = mixed_quantized_file();
    const auto file = parse_complete(bytes);
    const auto base = bytes.size() - 1410;
    check(file.tensor_data_offset == base && file.tensors.size() == 4, "mixed tensor data");
    const auto& q4 = file.tensors[0];
    check(q4.type == TensorType::q4_k && q4.data_size == 1152, "four Q4_K rows of 288 bytes");
    check(q4.relative_offset == 224 && q4.data_offset == base + 224, "Q4_K offset");
    const auto& q8 = file.tensors[2];
    check(q8.type == TensorType::q8_0 && q8.data_size == 204, "three Q8_0 rows of 68 bytes");
    check(q8.relative_offset == 0 && q8.data_offset == base, "Q8_0 offset");
    check(file.tensors[1].data_offset == base + 1376 && file.tensors[1].data_size == 4,
          "F32 starts exactly at Q4_K end");
    check(file.tensors[3].data_offset == base + 1408 && file.tensors[3].data_size == 2,
          "F16 after aligned gap");

    const auto empty = parse_complete(tensor_file(
        {{"q8", {0, 1}, 8, 0}, {"q4", {256, 0}, 12, 0}}, 0));
    check(empty.tensors[0].data_size == 0 && empty.tensors[1].data_size == 0,
          "zero axes have no payload");
}

void q6_k_tensor_type_and_size() {
    const auto bytes = tensor_file({{"q6", {512, 2}, 14, 0}}, 840);
    const auto file = parse_complete(bytes);
    check(file.tensors.size() == 1, "Q6_K descriptor count");
    check(file.tensors[0].type == TensorType::q6_k, "Q6_K tensor type ID 14");
    check(file.tensors[0].data_size == 840, "Q6_K has 210 bytes per 256 values");

    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    expect_file_error(ErrorCode::invalid_dimensions,
                      tensor_file({{"q6", {255}, 14, 0}}, 0),
                      "Q6_K first dimension must contain whole blocks");
    expect_file_error(ErrorCode::arithmetic_overflow,
                      tensor_file({{"q6", {256, maximum / 210 + 1}, 14, 0}}, 0),
                      "Q6_K total byte size overflow");
}

void quantized_invalid_dimensions_and_sizes() {
    for (const auto type : {8U, 12U, 14U}) {
        const auto width = type == 8 ? 32U : 256U;
        expect_file_error(ErrorCode::invalid_dimensions,
                          tensor_file({{"q", {}, type, 0}}, 0), "quantized scalar");
        expect_file_error(ErrorCode::invalid_dimensions,
                          tensor_file({{"q", {width / 2, 2}, type, 0}}, 144),
                          "whole tensor divisible but first axis is not");
        expect_file_error(ErrorCode::invalid_dimensions,
                          tensor_file({{"q", {width + 1, 0}, type, 0}}, 0),
                          "zero rows cannot hide an invalid width");
    }

    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    expect_file_error(ErrorCode::arithmetic_overflow,
                      tensor_file({{"q8", {maximum - 31}, 8, 0}}, 0), "Q8_0 row bytes");
    expect_file_error(ErrorCode::arithmetic_overflow,
                      tensor_file({{"q8", {32, maximum / 34 + 1}, 8, 0}}, 0), "Q8_0 total bytes");
    expect_file_error(ErrorCode::arithmetic_overflow,
                      tensor_file({{"q4", {256, maximum, 2}, 12, 0}}, 0), "Q4_K row count");
    expect_file_error(ErrorCode::arithmetic_overflow,
                      tensor_file({{"q4", {256, maximum / 256 + 1}, 12, 0}}, 0),
                      "Q4_K logical count overflows even though packed bytes fit");
    expect_file_error(ErrorCode::arithmetic_overflow,
                      tensor_file({{"q6", {256, maximum / 210 + 1}, 14, 0}}, 0),
                      "Q6_K total bytes");
}

void quantized_intervals_and_padding() {
    for (const auto type : {8U, 12U, 14U}) {
        const auto width = type == 8 ? 32U : 256U;
        const auto size = type == 8 ? 34U : (type == 12 ? 144U : 210U);
        const auto one = tensor_file({{"q", {width}, type, 0}}, size, std::nullopt);
        const auto file = parse_complete(one);
        check(file.tensors[0].data_size == size, "exact single block without trailing padding");
        for (std::size_t length = 0; length < one.size(); ++length) {
            const Bytes prefix(one.begin(), one.begin() + static_cast<std::ptrdiff_t>(length));
            expect_file_error(length < file.tensor_data_offset ? ErrorCode::truncated
                                                              : ErrorCode::data_out_of_bounds,
                              prefix, "truncated quantized file");
        }
        expect_file_error(ErrorCode::misaligned_tensor_offset,
                          tensor_file({{"q", {width}, type, 1}}, size + 1), "unaligned block");
        constexpr auto huge = std::numeric_limits<std::uint64_t>::max() - 31;
        expect_file_error(ErrorCode::arithmetic_overflow,
                          tensor_file({{"q", {width}, type, huge}}, 0), "absolute offset overflow");
        expect_file_error(ErrorCode::overlapping_tensor_data,
                          tensor_file({{"q", {width}, type, 0}, {"f16", {1}, 1, size / 32 * 32}},
                                      size), "aligned start inside final block");
    }
    auto bytes = mixed_quantized_file();
    bytes[bytes.size() - 1410 + 204] = std::byte{1};
    expect_file_error(ErrorCode::invalid_padding, bytes, "nonzero gap after Q8_0");
}

void alignment_metadata() {
    for (const std::uint32_t alignment : {0U, 4U, 7U, 12U}) {
        expect_file_error(
            ErrorCode::invalid_alignment,
            tensor_file({}, 0, alignment),
            "invalid general.alignment");
    }

    Bytes wrong_type;
    append_header(wrong_type, 0, 1);
    begin_entry(wrong_type, "general.alignment", MetadataType::uint64);
    append_u64(wrong_type, 32);
    expect_file_error(ErrorCode::invalid_alignment, wrong_type, "alignment metadata type");

    const auto eight = parse_complete(tensor_file({}, 0, 8));
    check(eight.alignment == 8, "minimum alignment");
    check(eight.header.tensor_descriptors_offset == 57, "metadata end offset");
    check(eight.tensor_data_offset == 64, "eight-byte aligned empty file");
}

void descriptor_and_data_truncation() {
    const auto complete = f32_f16_file();
    const auto parsed = parse_complete(complete);
    for (std::size_t size = 0; size < complete.size(); ++size) {
        const Bytes prefix(complete.begin(), complete.begin() + static_cast<std::ptrdiff_t>(size));
        const auto expected =
            size < parsed.tensor_data_offset ? ErrorCode::truncated : ErrorCode::data_out_of_bounds;
        expect_file_error(expected, prefix, "truncated complete tensor file");
    }

    auto truncated = complete;
    truncated.pop_back();
    expect_file_error(ErrorCode::data_out_of_bounds, truncated, "last payload byte removed");
}

void tensor_offsets_and_bounds() {
    expect_file_error(
        ErrorCode::misaligned_tensor_offset,
        tensor_file({{"tensor", {1}, 0, 1}}, 8),
        "misaligned relative tensor offset");

    const auto aligned_overflow = std::numeric_limits<std::uint64_t>::max() - 31;
    expect_file_error(
        ErrorCode::arithmetic_overflow,
        tensor_file({{"tensor", {1}, 0, aligned_overflow}}, 4),
        "absolute data offset overflow");

    expect_file_error(
        ErrorCode::data_out_of_bounds,
        tensor_file({{"tensor", {1}, 0, 64}}, 4),
        "tensor offset beyond input");
    expect_file_error(
        ErrorCode::data_out_of_bounds,
        tensor_file({{"tensor", {2}, 0, 0}}, 4),
        "tensor size beyond input");
}

void tensor_padding() {
    auto header_padding = f32_f16_file();
    const auto parsed = parse_complete(header_padding);
    check(parsed.tensor_data_offset > 0, "header padding location");
    header_padding[parsed.tensor_data_offset - 1] = std::byte{1};
    expect_file_error(ErrorCode::invalid_padding, header_padding, "nonzero header padding");

    auto data_padding = f32_f16_file();
    data_padding[parsed.tensor_data_offset + 24] = std::byte{1};
    expect_file_error(ErrorCode::invalid_padding, data_padding, "nonzero tensor gap padding");
}

void tensor_overlap_and_descriptor_order() {
    expect_file_error(
        ErrorCode::overlapping_tensor_data,
        tensor_file({{"large", {16}, 0, 0}, {"small", {1}, 1, 32}}, 66),
        "overlapping aligned tensor intervals");

    const auto reordered = parse_complete(
        tensor_file({{"later", {2}, 1, 32}, {"first", {2, 3}, 0, 0}}, 36));
    check(reordered.tensors[0].name == "later", "descriptor order is preserved");
    check(reordered.tensors[0].data_offset == reordered.tensor_data_offset + 32,
          "out-of-order later data offset");
    check(reordered.tensors[1].data_offset == reordered.tensor_data_offset,
          "out-of-order first data offset");
}

using Test = std::pair<std::string_view, void (*)()>;

bool write_fixture(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(
        reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    output.close();
    return static_cast<bool>(output);
}

bool write_fixtures(const std::filesystem::path& directory) {
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) {
        std::cerr << "Cannot create fixture directory: " << error.message() << '\n';
        return false;
    }

    const auto header = header_only();
    const auto values = all_supported_values();
    const auto truncated = truncated_values();
    const auto tensors = f32_f16_file();
    const auto default_tensors = default_alignment_file();
    const auto quantized = mixed_quantized_file();
    const bool ok = write_fixture(directory / "header_only.gguf", header) &&
                    write_fixture(directory / "metadata_all_types.gguf", values) &&
                    write_fixture(directory / "metadata_truncated.gguf", truncated) &&
                    write_fixture(directory / "tensors_f32_f16.gguf", tensors) &&
                    write_fixture(directory / "tensors_mixed_quantized.gguf", quantized) &&
                    write_fixture(directory / "tensors_default_alignment.gguf", default_tensors);
    if (ok) {
        std::cout << "Fixtures written: header_only=" << header.size()
                  << " bytes, metadata_all_types=" << values.size()
                  << " bytes, metadata_truncated=" << truncated.size()
                  << " bytes, tensors_f32_f16=" << tensors.size()
                  << " bytes, tensors_mixed_quantized=" << quantized.size()
                  << " bytes, tensors_default_alignment=" << default_tensors.size() << " bytes\n";
    }
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 1 && !(argc == 3 && std::string_view(argv[1]) == "--write-fixtures")) {
        std::cerr << "Usage: gguf_tests [--write-fixtures DIRECTORY]\n";
        return 2;
    }

    const std::array tests{
        Test{"valid_header_and_descriptor_offset", valid_header_and_descriptor_offset},
        Test{"all_scalar_values", all_scalar_values},
        Test{"flat_array_values", flat_array_values},
        Test{"every_truncation_is_rejected", every_truncation_is_rejected},
        Test{"magic_version_and_endianness", magic_version_and_endianness},
        Test{"invalid_types_and_boolean", invalid_types_and_boolean},
        Test{"key_validation_and_duplicates", key_validation_and_duplicates},
        Test{"invalid_utf8_and_large_lengths", invalid_utf8_and_large_lengths},
        Test{"complete_tensor_files", complete_tensor_files},
        Test{"tensor_count_names_and_duplicates", tensor_count_names_and_duplicates},
        Test{"dimensions_and_tensor_types", dimensions_and_tensor_types},
        Test{"quantized_rows_and_mixed_offsets", quantized_rows_and_mixed_offsets},
        Test{"q6_k_tensor_type_and_size", q6_k_tensor_type_and_size},
        Test{"quantized_invalid_dimensions_and_sizes", quantized_invalid_dimensions_and_sizes},
        Test{"quantized_intervals_and_padding", quantized_intervals_and_padding},
        Test{"alignment_metadata", alignment_metadata},
        Test{"descriptor_and_data_truncation", descriptor_and_data_truncation},
        Test{"tensor_offsets_and_bounds", tensor_offsets_and_bounds},
        Test{"tensor_padding", tensor_padding},
        Test{"tensor_overlap_and_descriptor_order", tensor_overlap_and_descriptor_order},
    };

    int failures = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "[ OK ] " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[ FAILED ] " << name << ": " << error.what() << '\n';
        } catch (...) {
            ++failures;
            std::cerr << "[ FAILED ] " << name << ": unknown exception\n";
        }
    }

    std::cout << (tests.size() - static_cast<std::size_t>(failures)) << '/' << tests.size()
              << " tests passed\n";
    if (failures != 0) {
        return 1;
    }
    if (argc == 3 && !write_fixtures(argv[2])) {
        std::cerr << "Fixture write failed\n";
        return 1;
    }
    return 0;
}
