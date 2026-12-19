#include "lion/gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace lion::gguf {
namespace {

constexpr std::uint64_t max_metadata_key_bytes = 65'535;
constexpr std::uint64_t min_metadata_entry_bytes = 14;
constexpr std::uint64_t max_tensor_name_bytes = 64;
constexpr std::uint32_t max_tensor_dimensions = 4;
constexpr std::uint64_t min_tensor_descriptor_bytes = 24;
constexpr std::uint32_t default_alignment = 32;

[[nodiscard]] constexpr std::uint64_t remaining_count(
    std::size_t remaining, std::uint64_t minimum_size) noexcept {
    return remaining / minimum_size;
}

[[noreturn]] void fail(ErrorCode code, std::size_t offset, const std::string& message) {
    throw ParseError(code, offset, message);
}

bool is_valid_utf8(std::span<const std::byte> bytes) {
    std::size_t position = 0;
    while (position < bytes.size()) {
        const auto first = std::to_integer<std::uint8_t>(bytes[position]);
        if (first <= 0x7f) {
            ++position;
            continue;
        }

        std::uint32_t code_point = 0;
        std::size_t continuation_count = 0;
        if (first >= 0xc2 && first <= 0xdf) {
            code_point = first & 0x1f;
            continuation_count = 1;
        } else if (first >= 0xe0 && first <= 0xef) {
            code_point = first & 0x0f;
            continuation_count = 2;
        } else if (first >= 0xf0 && first <= 0xf4) {
            code_point = first & 0x07;
            continuation_count = 3;
        } else {
            return false;
        }

        if (continuation_count > bytes.size() - position - 1) {
            return false;
        }
        for (std::size_t index = 1; index <= continuation_count; ++index) {
            const auto next = std::to_integer<std::uint8_t>(bytes[position + index]);
            if ((next & 0xc0) != 0x80) {
                return false;
            }
            code_point = (code_point << 6) | (next & 0x3f);
        }

        if ((continuation_count == 2 && code_point < 0x800) ||
            (continuation_count == 3 && code_point < 0x10'000) ||
            (code_point >= 0xd800 && code_point <= 0xdfff) || code_point > 0x10'ffff) {
            return false;
        }
        position += continuation_count + 1;
    }
    return true;
}

void validate_key(std::string_view key, std::size_t offset) {
    if (key.empty()) {
        fail(ErrorCode::invalid_key, offset, "metadata key must not be empty");
    }

    bool segment_start = true;
    for (const unsigned char character : key) {
        if (character == '.') {
            if (segment_start) {
                fail(ErrorCode::invalid_key, offset, "metadata key contains an empty segment");
            }
            segment_start = true;
            continue;
        }
        if (!((character >= 'a' && character <= 'z') ||
              (character >= '0' && character <= '9') || character == '_')) {
            fail(ErrorCode::invalid_key, offset,
                 "metadata key must contain only lowercase ASCII snake_case segments");
        }
        segment_start = false;
    }
    if (segment_start) {
        fail(ErrorCode::invalid_key, offset, "metadata key must not end with a dot");
    }
}

class Reader final {
public:
    explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size() - offset_; }

    [[nodiscard]] std::uint8_t read_u8() {
        require(1);
        return std::to_integer<std::uint8_t>(bytes_[offset_++]);
    }

    [[nodiscard]] std::uint16_t read_u16() {
        return static_cast<std::uint16_t>(read_little_endian(2));
    }

    [[nodiscard]] std::uint32_t read_u32() {
        return static_cast<std::uint32_t>(read_little_endian(4));
    }

    [[nodiscard]] std::uint64_t read_u64() { return read_little_endian(8); }

    [[nodiscard]] std::span<const std::byte> read_bytes(std::size_t count) {
        require(count);
        const auto result = bytes_.subspan(offset_, count);
        offset_ += count;
        return result;
    }

    [[nodiscard]] std::string read_string(
        std::uint64_t maximum_length = std::numeric_limits<std::uint64_t>::max()) {
        const auto length_offset = offset_;
        const auto length = read_u64();
        if (length > maximum_length) {
            fail(ErrorCode::size_limit_exceeded, length_offset, "GGUF string exceeds its size limit");
        }
        if (length > remaining()) {
            fail(ErrorCode::truncated, offset_, "GGUF string extends beyond the input");
        }
        if (length > std::string().max_size()) {
            fail(ErrorCode::size_limit_exceeded, length_offset,
                 "GGUF string exceeds the host string size limit");
        }

        const auto content_offset = offset_;
        const auto content = read_bytes(static_cast<std::size_t>(length));
        if (!is_valid_utf8(content)) {
            fail(ErrorCode::invalid_utf8, content_offset, "GGUF string is not valid UTF-8");
        }
        return std::string(reinterpret_cast<const char*>(content.data()), content.size());
    }

private:
    void require(std::size_t count) const {
        if (count > remaining()) {
            fail(ErrorCode::truncated, offset_, "unexpected end of GGUF input");
        }
    }

    [[nodiscard]] std::uint64_t read_little_endian(std::size_t width) {
        require(width);
        std::uint64_t value = 0;
        for (std::size_t index = 0; index < width; ++index) {
            value |= static_cast<std::uint64_t>(
                         std::to_integer<std::uint8_t>(bytes_[offset_ + index]))
                     << (index * 8);
        }
        offset_ += width;
        return value;
    }

    std::span<const std::byte> bytes_;
    std::size_t offset_{};
};

[[nodiscard]] MetadataType read_metadata_type(Reader& reader) {
    const auto type_offset = reader.offset();
    const auto raw_type = reader.read_u32();
    if (raw_type > static_cast<std::uint32_t>(MetadataType::float64)) {
        fail(ErrorCode::invalid_metadata_type, type_offset, "unknown GGUF metadata value type");
    }
    return static_cast<MetadataType>(raw_type);
}

[[nodiscard]] std::uint64_t scalar_minimum_size(MetadataType type) {
    switch (type) {
    case MetadataType::uint8:
    case MetadataType::int8:
    case MetadataType::boolean:
        return 1;
    case MetadataType::uint16:
    case MetadataType::int16:
        return 2;
    case MetadataType::uint32:
    case MetadataType::int32:
    case MetadataType::float32:
        return 4;
    case MetadataType::string:
    case MetadataType::uint64:
    case MetadataType::int64:
    case MetadataType::float64:
        return 8;
    case MetadataType::array:
        return 1; // Rejected before this helper is used.
    }
    return 1;
}

[[nodiscard]] MetadataScalar read_scalar(Reader& reader, MetadataType type) {
    switch (type) {
    case MetadataType::uint8:
        return reader.read_u8();
    case MetadataType::int8:
        return std::bit_cast<std::int8_t>(reader.read_u8());
    case MetadataType::uint16:
        return reader.read_u16();
    case MetadataType::int16:
        return std::bit_cast<std::int16_t>(reader.read_u16());
    case MetadataType::uint32:
        return reader.read_u32();
    case MetadataType::int32:
        return std::bit_cast<std::int32_t>(reader.read_u32());
    case MetadataType::float32:
        return std::bit_cast<float>(reader.read_u32());
    case MetadataType::boolean: {
        const auto value_offset = reader.offset();
        const auto value = reader.read_u8();
        if (value > 1) {
            fail(ErrorCode::invalid_boolean, value_offset,
                 "GGUF boolean must be encoded as zero or one");
        }
        return value == 1;
    }
    case MetadataType::string:
        return reader.read_string();
    case MetadataType::uint64:
        return reader.read_u64();
    case MetadataType::int64:
        return std::bit_cast<std::int64_t>(reader.read_u64());
    case MetadataType::float64:
        return std::bit_cast<double>(reader.read_u64());
    case MetadataType::array:
        break;
    }
    fail(ErrorCode::invalid_metadata_type, reader.offset(), "scalar metadata type expected");
}

[[nodiscard]] MetadataArray read_array(Reader& reader) {
    const auto type_offset = reader.offset();
    const auto element_type = read_metadata_type(reader);
    if (element_type == MetadataType::array) {
        fail(ErrorCode::unsupported_nested_array, type_offset,
             "nested GGUF metadata arrays are outside the supported subset");
    }

    const auto count_offset = reader.offset();
    const auto count = reader.read_u64();
    const auto minimum_size = scalar_minimum_size(element_type);
    if (count > remaining_count(reader.remaining(), minimum_size)) {
        fail(ErrorCode::truncated, count_offset, "GGUF array count exceeds the remaining input");
    }

    MetadataArray result{element_type, {}};
    const auto host_count = static_cast<std::size_t>(count);
    if (host_count > result.values.max_size()) {
        fail(ErrorCode::size_limit_exceeded, count_offset,
             "GGUF array exceeds the host container size limit");
    }
    for (std::size_t index = 0; index < host_count; ++index) {
        result.values.push_back(read_scalar(reader, element_type));
    }
    return result;
}

[[nodiscard]] std::uint32_t read_alignment(const Header& header) {
    for (const auto& entry : header.metadata) {
        if (entry.key != "general.alignment") {
            continue;
        }

        const auto* scalar = std::get_if<MetadataScalar>(&entry.value);
        const auto* value = scalar == nullptr ? nullptr : std::get_if<std::uint32_t>(scalar);
        if (value == nullptr || *value == 0 || *value % 8 != 0) {
            fail(ErrorCode::invalid_alignment, header.tensor_descriptors_offset,
                 "general.alignment must be a nonzero uint32 multiple of 8");
        }
        return *value;
    }
    return default_alignment;
}

[[nodiscard]] std::size_t align_offset(std::size_t offset, std::uint32_t alignment) {
    const auto padding = (alignment - offset % alignment) % alignment;
    if (padding > std::numeric_limits<std::size_t>::max() - offset) {
        fail(ErrorCode::arithmetic_overflow, offset, "GGUF aligned offset overflows the host range");
    }
    return offset + padding;
}

struct BlockLayout {
    std::uint64_t elements;
    std::uint64_t bytes;
};

// GGML 795de7bc, ggml.h and ggml-common.h (standard 256-element K blocks).
[[nodiscard]] BlockLayout block_layout(TensorType type, std::size_t type_offset) {
    switch (type) {
    case TensorType::float32: return {1, 4};
    case TensorType::float16: return {1, 2};
    case TensorType::q8_0: return {32, 34};
    case TensorType::q4_k: return {256, 144};
    case TensorType::q6_k: return {256, 210};
    }
    fail(ErrorCode::unsupported_tensor_type, type_offset,
         "only GGUF F32, F16, Q8_0, Q4_K and Q6_K tensors are supported");
}

[[nodiscard]] std::size_t tensor_bytes(
    const TensorDescriptor& tensor, std::size_t shape_offset, std::size_t type_offset) {
    const auto block = block_layout(tensor.type, type_offset);
    const auto& shape = tensor.dimensions;
    const auto width = shape.empty() ? std::uint64_t{1} : shape.front();
    if (width % block.elements != 0) {
        fail(ErrorCode::invalid_dimensions, shape_offset,
             "quantized GGUF tensor requires a first axis of whole blocks");
    }
    if (std::ranges::find(shape, 0) != shape.end()) {
        return 0;
    }

    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    const auto blocks_per_row = width / block.elements;
    if (blocks_per_row > maximum / block.bytes) {
        fail(ErrorCode::arithmetic_overflow, shape_offset, "GGUF row byte size overflows uint64");
    }
    const auto row_bytes = blocks_per_row * block.bytes;
    std::uint64_t rows = 1;
    for (std::size_t axis = 1; axis < shape.size(); ++axis) {
        if (rows > maximum / shape[axis]) {
            fail(ErrorCode::arithmetic_overflow, shape_offset + axis * sizeof(std::uint64_t),
                 "GGUF row count overflows uint64");
        }
        rows *= shape[axis];
    }
    // Q4_K can fit in bytes even when the logical element count overflows.
    if (rows > maximum / width || rows > maximum / row_bytes) {
        fail(ErrorCode::arithmetic_overflow, type_offset, "GGUF tensor size overflows uint64");
    }
    const auto bytes = rows * row_bytes;
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        fail(ErrorCode::size_limit_exceeded, type_offset, "GGUF tensor byte size exceeds host range");
    }
    return static_cast<std::size_t>(bytes);
}

void validate_zero_padding(
    std::span<const std::byte> bytes, std::size_t begin, std::size_t end) {
    for (std::size_t offset = begin; offset < end; ++offset) {
        if (bytes[offset] != std::byte{0}) {
            fail(ErrorCode::invalid_padding, offset, "GGUF padding must contain only zero bytes");
        }
    }
}

void validate_tensor_layout(std::span<const std::byte> bytes, const File& file) {
    std::vector<const TensorDescriptor*> ordered;
    ordered.reserve(file.tensors.size());
    for (const auto& tensor : file.tensors) {
        if (tensor.data_size != 0) {
            ordered.push_back(&tensor);
        }
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto* left, const auto* right) {
        return left->data_offset < right->data_offset;
    });

    auto previous_end = file.tensor_data_offset;
    for (const auto* tensor : ordered) {
        if (tensor->data_offset < previous_end) {
            fail(ErrorCode::overlapping_tensor_data, tensor->data_offset,
                 "GGUF tensor data intervals overlap");
        }
        validate_zero_padding(bytes, previous_end, tensor->data_offset);
        previous_end = tensor->data_offset + tensor->data_size;
    }
}

} // namespace

ParseError::ParseError(ErrorCode code, std::size_t offset, const std::string& message)
    : std::runtime_error(message + " at byte " + std::to_string(offset)),
      code_(code),
      offset_(offset) {}

Header parse_header(std::span<const std::byte> bytes) {
    if (bytes.size() < 4) {
        fail(ErrorCode::truncated, bytes.size(), "GGUF magic is incomplete");
    }

    constexpr std::array<std::uint8_t, 4> magic{'G', 'G', 'U', 'F'};
    const auto byte_at = [&](std::size_t index) {
        return std::to_integer<std::uint8_t>(bytes[index]);
    };
    bool magic_matches = true;
    for (std::size_t index = 0; index < magic.size(); ++index) {
        magic_matches = magic_matches && byte_at(index) == magic[index];
    }
    if (!magic_matches) {
        fail(ErrorCode::invalid_magic, 0, "invalid GGUF magic");
    }

    Reader reader(bytes);
    (void)reader.read_bytes(4);
    const auto version_offset = reader.offset();
    const auto version = reader.read_u32();
    if (version == 0x0300'0000U) {
        fail(ErrorCode::unsupported_endianness, version_offset,
             "big-endian GGUF is outside the supported subset");
    }
    if (version != 3) {
        fail(ErrorCode::unsupported_version, version_offset,
             "only GGUF version 3 is supported");
    }

    Header header;
    header.version = version;
    header.tensor_count = reader.read_u64();
    const auto metadata_count_offset = reader.offset();
    const auto metadata_count = reader.read_u64();
    if (metadata_count > remaining_count(reader.remaining(), min_metadata_entry_bytes)) {
        fail(ErrorCode::truncated, metadata_count_offset,
             "GGUF metadata count exceeds the remaining input");
    }

    const auto host_count = static_cast<std::size_t>(metadata_count);
    if (host_count > header.metadata.max_size()) {
        fail(ErrorCode::size_limit_exceeded, metadata_count_offset,
             "GGUF metadata count exceeds the host container size limit");
    }
    std::unordered_set<std::string> keys;

    for (std::size_t index = 0; index < host_count; ++index) {
        header.metadata.emplace_back();
        auto& entry = header.metadata.back();
        const auto key_offset = reader.offset();
        entry.key = reader.read_string(max_metadata_key_bytes);
        validate_key(entry.key, key_offset + sizeof(std::uint64_t));
        const auto [unused, inserted] = keys.emplace(entry.key);
        (void)unused;
        if (!inserted) {
            fail(ErrorCode::duplicate_key, key_offset, "duplicate GGUF metadata key");
        }

        const auto type = read_metadata_type(reader);
        if (type == MetadataType::array) {
            entry.value = read_array(reader);
        } else {
            entry.value = read_scalar(reader, type);
        }
    }

    header.tensor_descriptors_offset = reader.offset();
    return header;
}

File parse_file(std::span<const std::byte> bytes) {
    auto header = parse_header(bytes);
    const auto alignment = read_alignment(header);

    File result;
    result.header = std::move(header);
    result.alignment = alignment;

    Reader reader(bytes);
    (void)reader.read_bytes(result.header.tensor_descriptors_offset);

    constexpr std::size_t tensor_count_offset = 8;
    const auto tensor_count = result.header.tensor_count;
    if (tensor_count > remaining_count(reader.remaining(), min_tensor_descriptor_bytes)) {
        fail(ErrorCode::truncated, tensor_count_offset,
             "GGUF tensor count exceeds the remaining input");
    }
    if (tensor_count > result.tensors.max_size()) {
        fail(ErrorCode::size_limit_exceeded, tensor_count_offset,
             "GGUF tensor count exceeds the host container size limit");
    }

    std::unordered_set<std::string> names;
    const auto host_count = static_cast<std::size_t>(tensor_count);
    for (std::size_t index = 0; index < host_count; ++index) {
        result.tensors.emplace_back();
        auto& tensor = result.tensors.back();

        const auto name_offset = reader.offset();
        tensor.name = reader.read_string(max_tensor_name_bytes);
        if (tensor.name.empty()) {
            fail(ErrorCode::invalid_tensor_name, name_offset + sizeof(std::uint64_t),
                 "GGUF tensor name must not be empty");
        }
        const auto [unused, inserted] = names.emplace(tensor.name);
        (void)unused;
        if (!inserted) {
            fail(ErrorCode::duplicate_tensor_name, name_offset,
                 "duplicate GGUF tensor name");
        }

        const auto dimensions_offset = reader.offset();
        const auto dimension_count = reader.read_u32();
        if (dimension_count > max_tensor_dimensions) {
            fail(ErrorCode::invalid_dimensions, dimensions_offset,
                 "GGUF tensor dimension count exceeds four");
        }

        const auto shape_offset = reader.offset();
        for (std::uint32_t dimension_index = 0; dimension_index < dimension_count;
             ++dimension_index) {
            tensor.dimensions.push_back(reader.read_u64());
        }

        const auto type_offset = reader.offset();
        tensor.type = static_cast<TensorType>(reader.read_u32());
        tensor.data_size = tensor_bytes(tensor, shape_offset, type_offset);
        tensor.relative_offset = reader.read_u64();
    }

    const auto descriptors_end = reader.offset();
    result.tensor_data_offset = align_offset(descriptors_end, result.alignment);
    if (result.tensor_data_offset > bytes.size()) {
        fail(ErrorCode::truncated, descriptors_end,
             "GGUF tensor data padding extends beyond the input");
    }
    validate_zero_padding(bytes, descriptors_end, result.tensor_data_offset);

    for (auto& tensor : result.tensors) {
        if (tensor.relative_offset % result.alignment != 0) {
            fail(ErrorCode::misaligned_tensor_offset, result.tensor_data_offset,
                 "GGUF tensor data offset is not aligned");
        }
        if (tensor.relative_offset >
            std::numeric_limits<std::size_t>::max() - result.tensor_data_offset) {
            fail(ErrorCode::arithmetic_overflow, result.tensor_data_offset,
                 "GGUF absolute tensor data offset overflows the host range");
        }

        tensor.data_offset =
            result.tensor_data_offset + static_cast<std::size_t>(tensor.relative_offset);
        if (tensor.data_offset > bytes.size() ||
            tensor.data_size > bytes.size() - tensor.data_offset) {
            fail(ErrorCode::data_out_of_bounds, tensor.data_offset,
                 "GGUF tensor data interval extends beyond the input");
        }
    }

    validate_tensor_layout(bytes, result);
    return result;
}

} // namespace lion::gguf
