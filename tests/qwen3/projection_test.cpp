#include "lion/gguf.hpp"
#include "lion/qwen3_projection.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Bytes = std::vector<std::byte>;
using lion::gguf::TensorType;
using lion::qwen3::CompactTensor;
using lion::qwen3::ProjectionWorkspace;

class TestFailure final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void check(bool condition, std::string_view message) {
    if (!condition) throw TestFailure(std::string(message));
}

void append_u8(Bytes& bytes, std::uint8_t value) {
    bytes.push_back(static_cast<std::byte>(value));
}

void append_le(Bytes& bytes, std::uint64_t value, std::size_t width) {
    for (std::size_t i = 0; i < width; ++i) {
        append_u8(bytes, static_cast<std::uint8_t>((value >> (i * 8)) & 0xff));
    }
}

void append_string(Bytes& bytes, std::string_view value) {
    append_le(bytes, value.size(), sizeof(std::uint64_t));
    for (const unsigned char c : value) append_u8(bytes, c);
}

void metadata_header(Bytes& bytes, std::string_view key, lion::gguf::MetadataType type) {
    append_string(bytes, key);
    append_le(bytes, static_cast<std::uint32_t>(type), sizeof(std::uint32_t));
}

void metadata_string(Bytes& bytes, std::string_view key, std::string_view value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::string);
    append_string(bytes, value);
}

void metadata_u32(Bytes& bytes, std::string_view key, std::uint32_t value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::uint32);
    append_le(bytes, value, sizeof(value));
}

void metadata_u64(Bytes& bytes, std::string_view key, std::uint64_t value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::uint64);
    append_le(bytes, value, sizeof(value));
}

void metadata_float(Bytes& bytes, std::string_view key, float value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::float32);
    append_le(bytes, std::bit_cast<std::uint32_t>(value), sizeof(value));
}

void metadata_bool(Bytes& bytes, std::string_view key, bool value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::boolean);
    append_u8(bytes, value ? 1 : 0);
}

struct Spec {
    std::string name;
    std::vector<std::uint64_t> dims;
    TensorType type{TensorType::float32};
    Bytes data;
};

void fill_f32(Spec& spec, bool nonfinite = false) {
    const std::size_t count = static_cast<std::size_t>(spec.dims[0] * spec.dims[1]);
    spec.data.reserve(count * sizeof(float));
    for (std::size_t i = 0; i < count; ++i) {
        const int q = static_cast<int>((i * 7 + i / 512 * 13) % 29) - 14;
        const float value = nonfinite && i == 0
            ? std::numeric_limits<float>::infinity()
            : static_cast<float>(q) * 0.03125f;
        append_le(spec.data, std::bit_cast<std::uint32_t>(value), sizeof(value));
    }
}

void fill_f16(Spec& spec) {
    constexpr std::array<std::uint16_t, 5> patterns{0x3c00, 0xb800, 0x3400, 0x0001, 0xbc00};
    const std::size_t count = static_cast<std::size_t>(spec.dims[0] * spec.dims[1]);
    spec.data.reserve(count * sizeof(std::uint16_t));
    for (std::size_t i = 0; i < count; ++i) {
        append_le(spec.data, patterns[i % patterns.size()], sizeof(std::uint16_t));
    }
}

void fill_q8_0(Spec& spec) {
    const std::size_t count = static_cast<std::size_t>(spec.dims[0] * spec.dims[1]);
    check(spec.dims[0] % 32 == 0 && count % 32 == 0, "Q8_0 fixture dimensions align to blocks");
    for (std::size_t block = 0; block < count / 32; ++block) {
        append_le(spec.data, block % 2 == 0 ? 0x3800 : 0xb800, 2); // +/- 0.5
        for (int i = 0; i < 32; ++i) {
            const auto q = static_cast<std::int8_t>((i % 17) - 8);
            append_u8(spec.data, static_cast<std::uint8_t>(q));
        }
    }
}

void fill_q4_k(Spec& spec) {
    const std::size_t count = static_cast<std::size_t>(spec.dims[0] * spec.dims[1]);
    check(spec.dims[0] % 256 == 0 && count % 256 == 0, "Q4_K fixture dimensions align to blocks");
    for (std::size_t block = 0; block < count / 256; ++block) {
        append_le(spec.data, 0x3800, 2); // d = 0.5
        append_le(spec.data, 0x3400, 2); // dmin = 0.25
        spec.data.insert(spec.data.end(), 4, std::byte{2});
        spec.data.insert(spec.data.end(), 4, std::byte{3});
        spec.data.insert(spec.data.end(), 4, std::byte{0x32});
        spec.data.insert(spec.data.end(), 128, block % 2 == 0 ? std::byte{0xe1} : std::byte{0x4f});
    }
}

void fill_q6_k(Spec& spec, bool invalid_scale) {
    const std::size_t count = static_cast<std::size_t>(spec.dims[0] * spec.dims[1]);
    check(spec.dims[0] % 256 == 0 && count % 256 == 0, "Q6_K fixture dimensions align to blocks");
    for (std::size_t block = 0; block < count / 256; ++block) {
        spec.data.insert(spec.data.end(), 128, std::byte{0x31});
        spec.data.insert(spec.data.end(), 64, std::byte{0xaa});
        spec.data.insert(spec.data.end(), 16, block % 2 == 0 ? std::byte{2} : std::byte{0xfe});
        append_le(spec.data, invalid_scale && block == 0 ? 0x7c00 : 0x3800, 2); // +/-inf or d = 0.5
    }
}

Bytes make_gguf(TensorType target_type, bool target_nonfinite = false,
                bool invalid_q6_scale = false) {
    constexpr std::uint64_t embedding = 256;
    constexpr std::uint64_t ffn = 512;
    constexpr std::uint64_t vocab = 3;
    std::vector<Spec> tensors;
    const auto add_matrix = [&](std::string name, std::uint64_t columns, std::uint64_t rows,
                                TensorType type = TensorType::float32, bool target = false) {
        Spec spec{std::move(name), {columns, rows}, type, {}};
        if (target) {
            switch (type) {
            case TensorType::float32: fill_f32(spec, target_nonfinite); break;
            case TensorType::float16: fill_f16(spec); break;
            case TensorType::q8_0: fill_q8_0(spec); break;
            case TensorType::q4_k: fill_q4_k(spec); break;
            case TensorType::q6_k: fill_q6_k(spec, invalid_q6_scale); break;
            }
        } else {
            const auto count = static_cast<std::size_t>(columns * rows);
            spec.data.reserve(count * sizeof(float));
            for (std::size_t i = 0; i < count; ++i) {
                append_le(spec.data, std::bit_cast<std::uint32_t>(0.0f), sizeof(float));
            }
        }
        tensors.push_back(std::move(spec));
    };
    const auto add_vector = [&](std::string name) {
        Spec spec{std::move(name), {embedding}, TensorType::float32, {}};
        spec.data.reserve(embedding * sizeof(float));
        for (std::size_t i = 0; i < embedding; ++i) {
            append_le(spec.data, std::bit_cast<std::uint32_t>(1.0f), sizeof(float));
        }
        tensors.push_back(std::move(spec));
    };
    add_matrix("token_embd.weight", embedding, vocab);
    add_vector("blk.0.attn_norm.weight");
    add_matrix("blk.0.attn_q.weight", embedding, embedding);
    add_matrix("blk.0.attn_k.weight", embedding, embedding);
    add_matrix("blk.0.attn_v.weight", embedding, embedding);
    add_matrix("blk.0.attn_output.weight", embedding, embedding);
    add_vector("blk.0.attn_q_norm.weight");
    add_vector("blk.0.attn_k_norm.weight");
    add_vector("blk.0.ffn_norm.weight");
    add_matrix("blk.0.ffn_gate.weight", embedding, ffn);
    add_matrix("blk.0.ffn_up.weight", embedding, ffn);
    add_matrix("blk.0.ffn_down.weight", ffn, embedding, target_type, true);
    add_vector("output_norm.weight");
    add_matrix("output.weight", embedding, vocab);

    Bytes bytes;
    append_le(bytes, 0x46554747, 4); // GGUF magic
    append_le(bytes, 3, 4);
    append_le(bytes, tensors.size(), 8);
    append_le(bytes, 15, 8); // metadata entries below
    metadata_string(bytes, "general.architecture", "qwen3");
    metadata_u32(bytes, "general.alignment", 32);
    metadata_u64(bytes, "qwen3.context_length", 32);
    metadata_u64(bytes, "qwen3.embedding_length", embedding);
    metadata_u64(bytes, "qwen3.block_count", 1);
    metadata_u64(bytes, "qwen3.feed_forward_length", ffn);
    metadata_u64(bytes, "qwen3.attention.head_count", 1);
    metadata_u64(bytes, "qwen3.attention.head_count_kv", 1);
    metadata_u32(bytes, "qwen3.attention.key_length", 256);
    metadata_u32(bytes, "qwen3.attention.value_length", 256);
    metadata_u64(bytes, "qwen3.rope.dimension_count", 256);
    metadata_float(bytes, "qwen3.rope.freq_base", 1'000'000.0f);
    metadata_float(bytes, "qwen3.attention.layer_norm_rms_epsilon", 1.0e-6f);
    metadata_u32(bytes, "tokenizer.ggml.eos_token_id", 1);
    metadata_bool(bytes, "tokenizer.ggml.add_bos_token", false);

    std::vector<std::uint64_t> offsets;
    offsets.reserve(tensors.size());
    std::uint64_t next_offset = 0;
    for (const auto& tensor : tensors) {
        next_offset = (next_offset + 31) / 32 * 32;
        offsets.push_back(next_offset);
        next_offset += tensor.data.size();
    }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& tensor = tensors[i];
        append_string(bytes, tensor.name);
        append_le(bytes, tensor.dims.size(), 4);
        for (const auto dim : tensor.dims) append_le(bytes, dim, 8);
        append_le(bytes, static_cast<std::uint32_t>(tensor.type), 4);
        append_le(bytes, offsets[i], 8);
    }
    while (bytes.size() % 32) bytes.push_back(std::byte{0});
    const auto data_base = bytes.size();
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto target = data_base + static_cast<std::size_t>(offsets[i]);
        bytes.resize(target, std::byte{0});
        bytes.insert(bytes.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    return bytes;
}

class BufferMapping final : public lion::qwen3::WeightMapping {
public:
    explicit BufferMapping(Bytes bytes) : bytes_(std::move(bytes)) {}
    std::span<const std::byte> bytes() const noexcept override { return bytes_; }
private:
    Bytes bytes_;
};

CompactTensor load_matrix(TensorType type, bool nonfinite = false,
                          bool invalid_q6_scale = false) {
    auto owner = std::make_shared<BufferMapping>(make_gguf(type, nonfinite, invalid_q6_scale));
    auto weights = lion::qwen3::load_compact_weights(owner, owner->bytes().size());
    return weights.layers.front().ffn_down;
}

double reference_row(const CompactTensor& matrix, std::size_t row,
                     std::span<const float> input, std::vector<float>& decoded) {
    matrix.decode(row, 0, decoded);
    double sum = 0.0;
    for (std::size_t column = 0; column < input.size(); ++column) {
        sum += static_cast<double>(decoded[column]) * static_cast<double>(input[column]);
    }
    return sum;
}

bool close_projection(float actual, double expected) {
    return std::abs(static_cast<double>(actual) - expected) <=
        lion::qwen3::kProjectionAbsTolF32 +
        lion::qwen3::kProjectionRelTolF32 * std::abs(expected);
}

void synthetic_type(TensorType type) {
    const auto matrix = load_matrix(type);
    std::vector<float> input(matrix.columns());
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.015625f;
    }
    constexpr std::size_t first_row = 7;
    std::array<float, 5> actual{};
    ProjectionWorkspace workspace(8, 300, (8 + 300) * sizeof(float));
    check(workspace.buffer_bytes() == (8 + 300) * sizeof(float), "workspace accounts exact byte budget");
    lion::qwen3::project_rows_f32(matrix, first_row, input, actual, workspace);

    std::vector<float> decoded(matrix.columns());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double expected = reference_row(matrix, first_row + i, input, decoded);
        check(close_projection(actual[i], expected), "projection differs from FP32-dequantized reference");
    }
}

template<class Exception, class Operation>
void rejects(Operation&& operation, std::string_view message) {
    try { operation(); }
    catch (const Exception&) { return; }
    throw TestFailure(std::string(message));
}

void validation_and_transactionality() {
    const auto matrix = load_matrix(TensorType::float32);
    std::vector<float> input(matrix.columns(), 0.25f);
    std::array<float, 5> output{73.0f, 73.0f, 73.0f, 73.0f, 73.0f};
    ProjectionWorkspace workspace(5, 300, (5 + 300) * sizeof(float));
    ProjectionWorkspace small_workspace(4, 300, (4 + 300) * sizeof(float));
    rejects<std::invalid_argument>([&] { lion::qwen3::project_rows_f32(matrix, 0, std::span(input).first(3), output, workspace); }, "input width accepted");
    rejects<std::invalid_argument>([&] { lion::qwen3::project_rows_f32(matrix, 0, input, {}, workspace); }, "empty row selection accepted");
    rejects<std::out_of_range>([&] { lion::qwen3::project_rows_f32(matrix, matrix.rows(), input, output, workspace); }, "row past end accepted");
    rejects<std::out_of_range>([&] { lion::qwen3::project_rows_f32(matrix, std::numeric_limits<std::size_t>::max(), input, output, workspace); }, "overflowing row selection accepted");
    rejects<std::length_error>([&] { lion::qwen3::project_rows_f32(matrix, 0, input, output, small_workspace); }, "workspace output limit ignored");
    auto nan_input = input;
    nan_input[8] = std::numeric_limits<float>::quiet_NaN();
    rejects<std::domain_error>([&] { lion::qwen3::project_rows_f32(matrix, 0, nan_input, output, workspace); }, "NaN input accepted");
    check(output[0] == 73.0f && output[1] == 73.0f, "failed validation modified output");

    auto infinite_matrix = load_matrix(TensorType::float32, true);
    rejects<std::domain_error>([&] { lion::qwen3::project_rows_f32(infinite_matrix, 0, input, output, workspace); }, "infinite matrix value accepted");
    check(output[0] == 73.0f && output[1] == 73.0f, "nonfinite matrix modified output");

    auto invalid_scale_matrix = load_matrix(TensorType::q6_k, false, true);
    rejects<lion::qwen3::Error>([&] { lion::qwen3::project_rows_f32(invalid_scale_matrix, 0, input, output, workspace); }, "invalid Q6_K scale accepted");
    check(output[0] == 73.0f && output[1] == 73.0f, "decoder scale error modified output");

    for (std::size_t i = 0; i < input.size(); ++i) {
        const int q = static_cast<int>((i * 7) % 29) - 14;
        input[i] = q < 0 ? -1.0e38f : 1.0e38f;
    }
    rejects<std::overflow_error>([&] { lion::qwen3::project_rows_f32(matrix, 0, input, output, workspace); }, "FP32 result overflow accepted");
    check(output[0] == 73.0f && output[1] == 73.0f, "overflow modified output");
}

void workspace_limits_and_alias() {
    rejects<std::invalid_argument>([] { ProjectionWorkspace invalid(0, 1, 16); }, "zero workspace accepted");
    rejects<std::length_error>([] { ProjectionWorkspace small(4, 300, 100); }, "workspace over budget accepted");
    rejects<std::overflow_error>([] { ProjectionWorkspace huge(std::numeric_limits<std::size_t>::max(), 1, std::numeric_limits<std::size_t>::max()); }, "workspace size overflow accepted");

    const auto matrix = load_matrix(TensorType::q6_k);
    std::vector<float> in_place(matrix.columns());
    for (std::size_t i = 0; i < in_place.size(); ++i) {
        in_place[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.01f;
    }
    std::vector<float> decoded(matrix.columns());
    const double expected = reference_row(matrix, 2, in_place, decoded);
    const float expected_float = static_cast<float>(expected);
    ProjectionWorkspace workspace(matrix.rows(), 300, (matrix.rows() + 300) * sizeof(float));
    lion::qwen3::project_rows_f32(matrix, 2, in_place, std::span<float>(in_place).first(1), workspace);
    check(close_projection(in_place[0], expected_float), "overlapping input/output was not safely committed");

    ProjectionWorkspace undersized(1, 255, (1 + 255) * sizeof(float));
    std::array<float, 1> output{9.0f};
    rejects<std::length_error>([&] { lion::qwen3::project_rows_f32(matrix, 0, std::span<const float>(in_place).first(matrix.columns()), output, undersized); }, "partial Q6_K tile accepted");
    check(output[0] == 9.0f, "short decode tile modified output");
}

class ReadOnlyMapping final : public lion::qwen3::WeightMapping {
public:
    explicit ReadOnlyMapping(const std::filesystem::path& path) {
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open mapped GGUF");
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file_, &size) || size.QuadPart <= 0 ||
            static_cast<unsigned long long>(size.QuadPart) > std::numeric_limits<std::size_t>::max()) {
            CloseHandle(file_); file_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("invalid mapped GGUF size");
        }
        size_ = static_cast<std::size_t>(size.QuadPart);
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            CloseHandle(file_); file_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("cannot create GGUF mapping");
        }
        view_ = static_cast<const std::byte*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, size_));
        if (!view_) {
            CloseHandle(mapping_); mapping_ = nullptr;
            CloseHandle(file_); file_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("cannot map GGUF bytes");
        }
    }
    ~ReadOnlyMapping() override {
        if (view_) UnmapViewOfFile(view_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }
    std::span<const std::byte> bytes() const noexcept override { return {view_, size_}; }
private:
    HANDLE file_{INVALID_HANDLE_VALUE};
    HANDLE mapping_{};
    const std::byte* view_{};
    std::size_t size_{};
};

std::string type_name(TensorType type) {
    switch (type) {
    case TensorType::float32: return "F32";
    case TensorType::float16: return "F16";
    case TensorType::q8_0: return "Q8_0";
    case TensorType::q4_k: return "Q4_K";
    case TensorType::q6_k: return "Q6_K";
    }
    return "unknown";
}

void compare_real_matrix(std::string_view name, const CompactTensor& matrix) {
    constexpr std::size_t selected_rows = 3;
    std::vector<float> input(matrix.columns());
    for (std::size_t c = 0; c < input.size(); ++c) {
        input[c] = 0.025f * std::sin(static_cast<float>(c + 1) * 0.017f);
    }
    ProjectionWorkspace workspace(selected_rows, 256, (selected_rows + 256) * sizeof(float));
    std::vector<float> decoded(matrix.columns());
    double sum_squared_error = 0.0;
    double max_abs_error = 0.0;
    std::size_t measured = 0;
    const std::array<std::size_t, selected_rows> rows{0, matrix.rows() / 2, matrix.rows() - 1};
    for (const std::size_t row : rows) {
        float actual = 0.0f;
        lion::qwen3::project_rows_f32(matrix, row, input, std::span<float>(&actual, 1), workspace);
        const double expected = reference_row(matrix, row, input, decoded);
        check(close_projection(actual, expected), "real-model selected-row projection differs from FP32 reference");
        const double error = std::abs(static_cast<double>(actual) - expected);
        max_abs_error = std::max(max_abs_error, error);
        sum_squared_error += error * error;
        ++measured;
    }
    const double rmse = std::sqrt(sum_squared_error / static_cast<double>(measured));
    std::cout << "MODEL " << name << " type=" << type_name(matrix.type())
              << " rows=3 max_abs=" << max_abs_error << " rmse=" << rmse << '\n';
}

void real_model(const std::filesystem::path& path) {
    auto mapping = std::make_shared<ReadOnlyMapping>(path);
    const auto weights = lion::qwen3::load_compact_weights(mapping, mapping->bytes().size());
    compare_real_matrix("output_weight", weights.output_weight());
    bool value_q4 = false;
    bool value_q6 = false;
    bool down_q4 = false;
    bool down_q6 = false;
    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        const auto& value = weights.layers[i].value;
        if (!value_q4 && value.type() == TensorType::q4_k) {
            compare_real_matrix(prefix + "attn_v", value);
            value_q4 = true;
        }
        if (!value_q6 && value.type() == TensorType::q6_k) {
            compare_real_matrix(prefix + "attn_v", value);
            value_q6 = true;
        }
        const auto& down = weights.layers[i].ffn_down;
        if (!down_q4 && down.type() == TensorType::q4_k) {
            compare_real_matrix(prefix + "ffn_down", down);
            down_q4 = true;
        }
        if (!down_q6 && down.type() == TensorType::q6_k) {
            compare_real_matrix(prefix + "ffn_down", down);
            down_q6 = true;
        }
    }
    check((value_q4 || down_q4) && (value_q6 || down_q6),
          "real Qwen3-4B lacks the expected Q4_K/Q6_K V/down examples");
}

void run(std::string_view name, void (*test)(), int& count) {
    test();
    ++count;
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--model") {
            real_model(std::filesystem::path(argv[2]));
            std::cout << "PASS model projection\n";
            return 0;
        }
        if (argc != 1) throw TestFailure("usage: qwen3_projection_tests [--model path]");
        int count = 0;
        run("synthetic F32", [] { synthetic_type(TensorType::float32); }, count);
        run("synthetic F16", [] { synthetic_type(TensorType::float16); }, count);
        run("synthetic Q8_0", [] { synthetic_type(TensorType::q8_0); }, count);
        run("synthetic Q4_K", [] { synthetic_type(TensorType::q4_k); }, count);
        run("synthetic Q6_K", [] { synthetic_type(TensorType::q6_k); }, count);
        run("validation and failure transactionality", validation_and_transactionality, count);
        run("workspace budget and in-place input/output", workspace_limits_and_alias, count);
        std::cout << count << '/' << count << " tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
