#include "lion/qwen3_weights.hpp"

#include "lion/gguf.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <chrono>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using lion::Tensor;
using lion::gguf::TensorType;
using lion::qwen3::LayerWeights;
using lion::qwen3::Weights;
using Bytes = std::vector<std::byte>;

class TestFailure final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void check(bool condition, std::string_view message) {
    if (!condition) {
        throw TestFailure(std::string(message));
    }
}

void append_u8(Bytes& bytes, std::uint8_t value) {
    bytes.push_back(static_cast<std::byte>(value));
}

void append_little_endian(Bytes& bytes, std::uint64_t value, std::size_t width) {
    for (std::size_t index = 0; index < width; ++index) {
        append_u8(bytes, static_cast<std::uint8_t>((value >> (index * 8)) & 0xff));
    }
}

void append_u32(Bytes& bytes, std::uint32_t value) {
    append_little_endian(bytes, value, sizeof(value));
}

void append_u64(Bytes& bytes, std::uint64_t value) {
    append_little_endian(bytes, value, sizeof(value));
}

void append_string(Bytes& bytes, std::string_view value) {
    append_u64(bytes, value.size());
    for (const unsigned char character : value) {
        append_u8(bytes, character);
    }
}

void append_metadata_header(Bytes& bytes, std::string_view key, lion::gguf::MetadataType type) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(type));
}

void metadata_string(Bytes& bytes, std::string_view key, std::string_view value) {
    append_metadata_header(bytes, key, lion::gguf::MetadataType::string);
    append_string(bytes, value);
}

void metadata_u32(Bytes& bytes, std::string_view key, std::uint32_t value) {
    append_metadata_header(bytes, key, lion::gguf::MetadataType::uint32);
    append_u32(bytes, value);
}

void metadata_u64(Bytes& bytes, std::string_view key, std::uint64_t value) {
    append_metadata_header(bytes, key, lion::gguf::MetadataType::uint64);
    append_u64(bytes, value);
}

void metadata_float(Bytes& bytes, std::string_view key, float value) {
    append_metadata_header(bytes, key, lion::gguf::MetadataType::float32);
    append_u32(bytes, std::bit_cast<std::uint32_t>(value));
}

void metadata_bool(Bytes& bytes, std::string_view key, bool value) {
    append_metadata_header(bytes, key, lion::gguf::MetadataType::boolean);
    append_u8(bytes, value ? 1 : 0);
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    TensorType type{};
    std::vector<std::uint16_t> half_values;
    std::vector<float> float_values;
    std::optional<std::uint32_t> encoded_type;
    Bytes packed;
};

std::size_t element_count(const std::vector<std::uint64_t>& dimensions) {
    std::size_t result = 1;
    for (const auto dimension : dimensions) {
        result *= static_cast<std::size_t>(dimension);
    }
    return result;
}

constexpr std::array<std::uint16_t, 9> finite_half_patterns{
    0x0000, 0x8000, 0x3c00, 0xc000, 0x3800, 0x7bff, 0x0001, 0x03ff, 0x0400,
};

TensorSpec make_tensor(
    std::string name,
    std::vector<std::uint64_t> dimensions,
    TensorType type,
    std::size_t seed) {
    TensorSpec result{std::move(name), std::move(dimensions), type, {}, {}, std::nullopt, {}};
    const auto count = element_count(result.dimensions);
    if (type == TensorType::float16) {
        result.half_values.resize(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.half_values[index] = finite_half_patterns[(index + seed) % 9];
        }
    } else {
        result.float_values.resize(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.float_values[index] =
                static_cast<float>(static_cast<int>((index + seed) % 31) - 15) * 0.25f;
        }
    }
    return result;
}

struct SyntheticModel {
    std::string architecture = "qwen3";
    std::uint64_t context_length = 128;
    std::uint64_t embedding_length = 4;
    std::uint64_t block_count = 2;
    std::uint64_t feed_forward_length = 8;
    std::uint64_t query_head_count = 2;
    std::uint64_t key_value_head_count = 1;
    std::uint64_t key_length = 4;
    std::uint64_t value_length{};
    std::uint64_t rope_dimension_count = 2;
    float rope_frequency_base = 1'000'000.0f;
    float rms_norm_epsilon = 1e-6f;
    std::uint32_t eos_token_id = 4;
    bool add_bos_token = false;
    bool include_rope_dimension = true;
    bool include_eos = true;
    bool include_bos = true;
    bool head_count_as_string = false;
    std::vector<TensorSpec> tensors;
};

SyntheticModel make_synthetic_model(
    std::uint64_t value_length = 4, std::uint64_t embedding_length = 4) {
    SyntheticModel model;
    model.value_length = value_length;
    model.embedding_length = embedding_length;
    const std::uint64_t embedding = model.embedding_length;
    const std::uint64_t ffn = model.feed_forward_length;
    const std::uint64_t query_width = model.query_head_count * model.key_length;
    const std::uint64_t key_width = model.key_value_head_count * model.key_length;
    const std::uint64_t value_width = model.key_value_head_count * model.value_length;
    constexpr std::uint64_t vocab = 5;

    model.tensors.push_back(make_tensor("token_embd.weight", {embedding, vocab},
                                        TensorType::float16, 0));
    auto& token = model.tensors.back().half_values;
    token[8] = 0x7c00;
    token[9] = 0xfc00;
    token[10] = 0x7e00;

    for (std::uint64_t layer = 0; layer < model.block_count; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        const auto matrix_type = layer == 0 ? TensorType::float16 : TensorType::float32;
        model.tensors.push_back(make_tensor(prefix + "attn_norm.weight", {embedding},
                                            TensorType::float32, 10 + layer));
        model.tensors.push_back(make_tensor(prefix + "attn_q.weight", {embedding, query_width},
                                            matrix_type, 20 + layer));
        model.tensors.push_back(make_tensor(prefix + "attn_k.weight", {embedding, key_width},
                                            matrix_type, 30 + layer));
        model.tensors.push_back(make_tensor(prefix + "attn_v.weight", {embedding, value_width},
                                            matrix_type, 40 + layer));
        model.tensors.push_back(make_tensor(prefix + "attn_output.weight", {query_width, embedding},
                                            matrix_type, 50 + layer));
        model.tensors.push_back(make_tensor(prefix + "attn_q_norm.weight", {model.key_length},
                                            TensorType::float32, 60 + layer));
        model.tensors.push_back(make_tensor(prefix + "attn_k_norm.weight", {model.key_length},
                                            TensorType::float32, 70 + layer));
        model.tensors.push_back(make_tensor(prefix + "ffn_norm.weight", {embedding},
                                            TensorType::float32, 80 + layer));
        model.tensors.push_back(make_tensor(prefix + "ffn_gate.weight", {embedding, ffn},
                                            matrix_type, 90 + layer));
        model.tensors.push_back(make_tensor(prefix + "ffn_up.weight", {embedding, ffn},
                                            matrix_type, 100 + layer));
        model.tensors.push_back(make_tensor(prefix + "ffn_down.weight", {ffn, embedding},
                                            matrix_type, 110 + layer));
    }
    model.tensors.push_back(make_tensor("output_norm.weight", {embedding},
                                        TensorType::float32, 200));
    model.tensors.push_back(make_tensor("output.weight", {embedding, vocab},
                                        TensorType::float16, 201));
    return model;
}

std::size_t align32(std::size_t value) {
    return value + (32 - value % 32) % 32;
}

Bytes build_gguf(const SyntheticModel& model) {
    Bytes bytes;
    const std::uint64_t metadata_count =
        12 + (model.include_rope_dimension ? 1 : 0) + (model.include_eos ? 1 : 0) +
        (model.include_bos ? 1 : 0);
    append_u32(bytes, 0x4655'4747);
    append_u32(bytes, 3);
    append_u64(bytes, model.tensors.size());
    append_u64(bytes, metadata_count);

    metadata_string(bytes, "general.architecture", model.architecture);
    metadata_u32(bytes, "general.alignment", 32);
    metadata_u64(bytes, "qwen3.context_length", model.context_length);
    metadata_u64(bytes, "qwen3.embedding_length", model.embedding_length);
    metadata_u64(bytes, "qwen3.block_count", model.block_count);
    metadata_u64(bytes, "qwen3.feed_forward_length", model.feed_forward_length);
    if (model.head_count_as_string) {
        metadata_string(bytes, "qwen3.attention.head_count", "2");
    } else {
        metadata_u64(bytes, "qwen3.attention.head_count", model.query_head_count);
    }
    metadata_u64(bytes, "qwen3.attention.head_count_kv", model.key_value_head_count);
    metadata_u32(bytes, "qwen3.attention.key_length", static_cast<std::uint32_t>(model.key_length));
    metadata_u32(bytes, "qwen3.attention.value_length",
                 static_cast<std::uint32_t>(model.value_length));
    if (model.include_rope_dimension) {
        metadata_u64(bytes, "qwen3.rope.dimension_count", model.rope_dimension_count);
    }
    metadata_float(bytes, "qwen3.rope.freq_base", model.rope_frequency_base);
    metadata_float(bytes, "qwen3.attention.layer_norm_rms_epsilon", model.rms_norm_epsilon);
    if (model.include_eos) {
        metadata_u32(bytes, "tokenizer.ggml.eos_token_id", model.eos_token_id);
    }
    if (model.include_bos) {
        metadata_bool(bytes, "tokenizer.ggml.add_bos_token", model.add_bos_token);
    }

    std::vector<std::uint64_t> offsets;
    offsets.reserve(model.tensors.size());
    std::uint64_t next_offset = 0;
    for (const auto& tensor : model.tensors) {
        next_offset = (next_offset + 31) / 32 * 32;
        offsets.push_back(next_offset);
        const auto element_size = tensor.type == TensorType::float32 ? 4U : 2U;
        next_offset += tensor.packed.empty() ? element_count(tensor.dimensions) * element_size
                                             : tensor.packed.size();
    }

    for (std::size_t index = 0; index < model.tensors.size(); ++index) {
        const auto& tensor = model.tensors[index];
        append_string(bytes, tensor.name);
        append_u32(bytes, static_cast<std::uint32_t>(tensor.dimensions.size()));
        for (const auto dimension : tensor.dimensions) {
            append_u64(bytes, dimension);
        }
        append_u32(bytes, tensor.encoded_type.value_or(static_cast<std::uint32_t>(tensor.type)));
        append_u64(bytes, offsets[index]);
    }

    bytes.resize(align32(bytes.size()), std::byte{0});
    const auto data_base = bytes.size();
    for (std::size_t index = 0; index < model.tensors.size(); ++index) {
        const auto& tensor = model.tensors[index];
        const auto target = data_base + static_cast<std::size_t>(offsets[index]);
        if (bytes.size() < target) {
            bytes.resize(target, std::byte{0});
        }
        if (!tensor.packed.empty()) {
            bytes.insert(bytes.end(), tensor.packed.begin(), tensor.packed.end());
        } else if (tensor.type == TensorType::float32) {
            for (const float value : tensor.float_values) {
                append_u32(bytes, std::bit_cast<std::uint32_t>(value));
            }
        } else {
            for (const auto value : tensor.half_values) {
                append_little_endian(bytes, value, sizeof(value));
            }
        }
    }
    return bytes;
}

float expected_half(std::uint16_t value) {
    switch (value) {
    case 0x0000:
        return 0.0f;
    case 0x8000:
        return -0.0f;
    case 0x3c00:
        return 1.0f;
    case 0xc000:
        return -2.0f;
    case 0x3800:
        return 0.5f;
    case 0x7bff:
        return 65'504.0f;
    case 0x0001:
        return 0x1p-24f;
    case 0x03ff:
        return 1023.0f * 0x1p-24f;
    case 0x0400:
        return 0x1p-14f;
    case 0x7c00:
        return std::numeric_limits<float>::infinity();
    case 0xfc00:
        return -std::numeric_limits<float>::infinity();
    case 0x7e00:
        return std::numeric_limits<float>::quiet_NaN();
    default:
        throw TestFailure("unknown half fixture pattern");
    }
}

template<class Model>
auto tensor_sequence(const Model& weights) {
    std::vector<const decltype(weights.token_embedding)*> result;
    result.push_back(&weights.token_embedding);
    for (const auto& layer : weights.layers) {
        result.push_back(&layer.attention_norm);
        result.push_back(&layer.query);
        result.push_back(&layer.key);
        result.push_back(&layer.value);
        result.push_back(&layer.attention_output);
        result.push_back(&layer.query_norm);
        result.push_back(&layer.key_norm);
        result.push_back(&layer.ffn_norm);
        result.push_back(&layer.ffn_gate);
        result.push_back(&layer.ffn_up);
        result.push_back(&layer.ffn_down);
    }
    result.push_back(&weights.final_norm);
    if (weights.output) {
        result.push_back(&*weights.output);
    }
    return result;
}

void check_tensor_values(const SyntheticModel& model, const Weights& weights) {
    const auto tensors = tensor_sequence(weights);
    check(tensors.size() == model.tensors.size(), "loaded tensor sequence size");
    std::size_t expected_fp32_bytes = 0;
    for (std::size_t index = 0; index < tensors.size(); ++index) {
        const auto& expected = model.tensors[index];
        const auto& actual = *tensors[index];
        check(actual.rank() == expected.dimensions.size(), "loaded tensor rank");
        for (std::size_t axis = 0; axis < actual.rank(); ++axis) {
            check(actual.shape()[axis] == expected.dimensions[axis], "loaded GGUF dimension");
        }
        check(actual.numel() == element_count(expected.dimensions), "loaded tensor numel");
        expected_fp32_bytes += actual.numel() * sizeof(float);

        for (std::size_t element = 0; element < actual.numel(); ++element) {
            const float expected_value = expected.type == TensorType::float16
                                             ? expected_half(expected.half_values[element])
                                             : expected.float_values[element];
            const float actual_value = actual.values()[element];
            if (std::isnan(expected_value)) {
                check(std::isnan(actual_value), "half NaN conversion");
            } else {
                check(std::bit_cast<std::uint32_t>(actual_value) ==
                          std::bit_cast<std::uint32_t>(expected_value),
                      "exact FP32 weight conversion");
            }
        }
    }
    check(weights.fp32_bytes == expected_fp32_bytes, "reported FP32 storage size");
}

Weights load(const SyntheticModel& model) {
    const auto bytes = build_gguf(model);
    return lion::qwen3::load_weights(std::span<const std::byte>(bytes.data(), bytes.size()));
}

void valid_explicit_output_and_values() {
    const auto model = make_synthetic_model();
    const auto weights = load(model);
    check(weights.config.context_length == 128, "context length");
    check(weights.config.embedding_length == 4, "embedding length");
    check(weights.config.block_count == 2, "block count");
    check(weights.config.feed_forward_length == 8, "FFN length");
    check(weights.config.query_head_count == 2, "query heads");
    check(weights.config.key_value_head_count == 1, "KV heads");
    check(weights.config.key_length == 4, "key length");
    check(weights.config.value_length == 4, "value length");
    check(weights.config.rope_dimension_count == 2, "RoPE dimensions");
    check(weights.config.vocab_size == 5, "derived vocabulary size");
    check(weights.config.eos_token_id == 4, "EOS token");
    check(!weights.config.add_bos_token, "add BOS flag");
    check(weights.layers.size() == 2, "layer count");
    check(weights.has_explicit_output(), "explicit output is present");
    check(&weights.output_weight() == &*weights.output, "explicit output is honored");
    check(&weights.output_weight() != &weights.token_embedding,
          "explicit output does not alias embedding");
    check_tensor_values(model, weights);
}

void shared_output_fallback() {
    auto model = make_synthetic_model();
    model.tensors.pop_back();
    const auto weights = load(model);
    check(!weights.has_explicit_output(), "explicit output is absent");
    check(&weights.output_weight() == &weights.token_embedding,
          "missing output shares token embedding");
    check_tensor_values(model, weights);
}

void rope_dimension_fallback() {
    auto model = make_synthetic_model();
    model.include_rope_dimension = false;
    const auto weights = load(model);
    check(weights.config.rope_dimension_count == model.key_length,
          "missing RoPE dimension derives from key length");
}

void expect_weights_error(
    lion::qwen3::ErrorCode expected, const SyntheticModel& model, std::string_view message) {
    try {
        const auto weights = load(model);
        (void)weights;
    } catch (const lion::qwen3::Error& error) {
        check(error.code() == expected, message);
        check(!error.context().empty(), "weight error includes context");
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string(message) + ": wrong exception: " + error.what());
    }
    throw TestFailure(std::string(message) + ": no exception");
}

void invalid_metadata_and_configuration() {
    auto wrong_architecture = make_synthetic_model();
    wrong_architecture.architecture = "qwen4";
    expect_weights_error(lion::qwen3::ErrorCode::invalid_architecture,
                         wrong_architecture, "wrong architecture");

    auto wrong_type = make_synthetic_model();
    wrong_type.head_count_as_string = true;
    expect_weights_error(lion::qwen3::ErrorCode::invalid_metadata_type,
                         wrong_type, "wrong count metadata type");

    auto missing_eos = make_synthetic_model();
    missing_eos.include_eos = false;
    expect_weights_error(lion::qwen3::ErrorCode::missing_metadata,
                         missing_eos, "missing EOS metadata");

    auto invalid_heads = make_synthetic_model();
    invalid_heads.query_head_count = 3;
    invalid_heads.key_value_head_count = 2;
    expect_weights_error(lion::qwen3::ErrorCode::invalid_configuration,
                         invalid_heads, "incompatible head counts");

    auto invalid_eos = make_synthetic_model();
    invalid_eos.eos_token_id = 5;
    expect_weights_error(lion::qwen3::ErrorCode::invalid_configuration,
                         invalid_eos, "EOS outside vocabulary");
}

void invalid_attention_dimensions() {
    // Even if the V tensors agree with their metadata, the cache and
    // the attention output projection require one common head width.
    const auto unequal_widths = make_synthetic_model(2);
    expect_weights_error(lion::qwen3::ErrorCode::invalid_configuration,
                         unequal_widths, "different K and V head widths");

    auto overflowing = make_synthetic_model();
    overflowing.query_head_count = std::numeric_limits<std::uint64_t>::max();
    expect_weights_error(lion::qwen3::ErrorCode::arithmetic_overflow,
                         overflowing, "query projection width overflow");

    auto invalid_rope = make_synthetic_model();
    invalid_rope.rope_dimension_count = 3;
    expect_weights_error(lion::qwen3::ErrorCode::invalid_configuration,
                         invalid_rope, "odd RoPE width");
}

void truncated_payload() {
    auto bytes = build_gguf(make_synthetic_model());
    bytes.pop_back();
    try {
        (void)lion::qwen3::load_weights(bytes);
        throw TestFailure("truncated final tensor: no exception");
    } catch (const lion::gguf::ParseError& error) {
        check(error.code() == lion::gguf::ErrorCode::data_out_of_bounds,
              "truncated final tensor propagates GGUF bounds error");
    }
}

// Independent binary fixtures. All expected results are dyadic, so the
// exact bit comparisons in check_tensor_values also cover the packed tensors.
void pack_known_blocks(TensorSpec& tensor, TensorType type) {
    const auto count = element_count(tensor.dimensions);
    tensor.type = type;
    tensor.half_values.clear();
    tensor.float_values.resize(count);
    auto& bytes = tensor.packed;
    if (type == TensorType::q8_0) {
        check(tensor.dimensions.front() % 32 == 0, "Q8_0 fixture row width");
        for (std::size_t block = 0; block < count / 32; ++block) {
            const bool negative = block % 2 != 0;
            append_little_endian(bytes, negative ? 0xb800 : 0x3800, 2); // -0.5 or 0.5
            for (int i = 0; i < 32; ++i) {
                const int q = i == 0 ? -128 : (i == 31 ? 127 : i - 16);
                append_u8(bytes, static_cast<std::uint8_t>(q));
                tensor.float_values[block * 32 + i] = static_cast<float>(q) *
                    (negative ? -0.5f : 0.5f);
            }
        }
        return;
    }

    check(type == TensorType::q4_k && tensor.dimensions.front() % 256 == 0,
          "Q4_K fixture row width");
    for (std::size_t block = 0; block < count / 256; ++block) {
        append_little_endian(bytes, 0x3800, 2); // d = 0.5
        append_little_endian(bytes, 0x3400, 2); // dmin = 0.25
        bytes.insert(bytes.end(), 4, std::byte{2});
        bytes.insert(bytes.end(), 4, std::byte{3});
        bytes.insert(bytes.end(), 4, std::byte{0x32}); // scale 2 and min 3 in groups 4..7
        const bool odd = block % 2 != 0;
        bytes.insert(bytes.end(), 128, odd ? std::byte{0x4f} : std::byte{0xe1});
        for (std::size_t i = 0; i < 256; ++i) {
            const bool high = i % 64 >= 32;
            tensor.float_values[block * 256 + i] = odd
                ? (high ? 3.25f : 14.25f) : (high ? 13.25f : 0.25f);
        }
    }
}

SyntheticModel mixed_model(bool shared) {
    auto model = make_synthetic_model(4, 256);
    model.rope_dimension_count = model.key_length;
    pack_known_blocks(model.tensors.front(), TensorType::q8_0);
    pack_known_blocks(model.tensors[2], TensorType::q4_k); // first layer Q
    pack_known_blocks(model.tensors[3], TensorType::q8_0); // first layer K
    if (shared) {
        model.tensors.pop_back();
    } else {
        pack_known_blocks(model.tensors.back(), TensorType::q4_k);
    }
    return model;
}

void mixed_quantized_weights() {
    for (const bool shared : {false, true}) {
        const auto model = mixed_model(shared);
        const auto weights = load(model);
        check_tensor_values(model, weights);
        check(weights.has_explicit_output() == !shared, "mixed output presence");
        check((&weights.output_weight() == &weights.token_embedding) == shared,
              "mixed output ownership");
        check(weights.output_weight().values()[0] == (shared ? -64.0f : 0.25f),
              "explicit Q4_K or shared Q8_0 projection");
    }
}

void expect_load_error(const Bytes& bytes, std::size_t limit, lion::qwen3::ErrorCode expected,
                       std::string_view context, std::optional<std::size_t> offset = {}) {
    try {
        (void)lion::qwen3::load_weights(bytes, limit);
    } catch (const lion::qwen3::Error& error) {
        check(error.code() == expected && error.context() == context, "wrong loader error or tensor");
        check(error.offset() == offset, "wrong absolute GGUF offset");
        if (offset) {
            const std::string_view message = error.what();
            check(message.find(context) != message.npos &&
                      message.find(std::to_string(*offset)) != message.npos &&
                      message.find("scale") != message.npos,
                  "diagnostic includes tensor, byte and scale error");
        }
        return;
    }
    throw TestFailure("expected loader error");
}

void fp32_budget() {
    using lion::qwen3::ErrorCode;
    for (const bool shared : {false, true}) {
        const auto model = mixed_model(shared);
        const auto bytes = build_gguf(model);
        // Two layers of 50*256 + 8 elements, final norm, embedding and optional output.
        const std::size_t required = (2 * (50 * 256 + 8) + 256 + (shared ? 1 : 2) * 5 * 256)
                                     * sizeof(float);
        check(lion::qwen3::load_weights(bytes, required).fp32_bytes == required,
              "exact FP32 budget succeeds");
        expect_load_error(bytes, required - 1, ErrorCode::memory_budget_exceeded, "fp32_bytes");
    }
    expect_load_error(build_gguf(make_synthetic_model()), 0, ErrorCode::memory_budget_exceeded,
                      "fp32_bytes");
}

void invalid_quantized_scales() {
    using lion::qwen3::ErrorCode;
    auto model = mixed_model(false);
    auto bytes = build_gguf(model);
    const auto file = lion::gguf::parse_file(bytes);
    const auto& token = file.tensors.front();
    const auto& query = file.tensors[2];
    const auto& output = file.tensors.back();
    for (const auto& [tensor, local] : std::array{
             std::pair{&token, 34U}, std::pair{&query, 144U}, std::pair{&output, 4U * 144U + 2U}}) {
        auto corrupt = bytes;
        const auto offset = tensor->data_offset + local;
        corrupt.at(offset) = std::byte{0};
        corrupt.at(offset + 1) = tensor == &token ? std::byte{0x7e} : std::byte{0x7c};
        expect_load_error(corrupt, std::numeric_limits<std::size_t>::max(),
                          ErrorCode::invalid_scale, tensor->name, offset);
    }

    // An invalid first scale must not mask a later geometry error or a tight budget.
    model.tensors.front().packed[1] = std::byte{0x7c};
    expect_load_error(build_gguf(model), 0, ErrorCode::memory_budget_exceeded, "fp32_bytes");
    model.tensors.back().dimensions = {1280, 1};
    expect_load_error(build_gguf(model), 0, ErrorCode::invalid_tensor_shape, "output.weight");

    bytes.pop_back();
    try {
        (void)lion::qwen3::load_weights(bytes);
        throw TestFailure("truncated Q4_K tensor was accepted");
    } catch (const lion::gguf::ParseError& error) {
        check(error.code() == lion::gguf::ErrorCode::data_out_of_bounds,
              "structural truncation is caught before decoding");
    }
}

void invalid_tensor_sets_and_shapes() {
    auto missing = make_synthetic_model();
    missing.tensors.erase(missing.tensors.begin() + 2);
    expect_weights_error(lion::qwen3::ErrorCode::missing_tensor,
                         missing, "missing required tensor");

    auto unexpected = make_synthetic_model();
    unexpected.tensors.push_back(make_tensor("extra.weight", {1}, TensorType::float32, 1));
    expect_weights_error(lion::qwen3::ErrorCode::unexpected_tensor,
                         unexpected, "unexpected tensor");

    auto wrong_shape = make_synthetic_model();
    wrong_shape.tensors[2] = make_tensor(
        wrong_shape.tensors[2].name, {4, 7}, wrong_shape.tensors[2].type, 2);
    expect_weights_error(lion::qwen3::ErrorCode::invalid_tensor_shape,
                         wrong_shape, "wrong query shape");

    auto wrong_output_shape = make_synthetic_model();
    auto& output = wrong_output_shape.tensors.back();
    output = make_tensor(output.name, {4, 4}, output.type, 3);
    expect_weights_error(lion::qwen3::ErrorCode::invalid_tensor_shape,
                         wrong_output_shape, "wrong output shape");

    auto unsupported_type = make_synthetic_model();
    unsupported_type.tensors[2].encoded_type = 2;
    try {
        const auto weights = load(unsupported_type);
        (void)weights;
        throw TestFailure("unsupported tensor type: no exception");
    } catch (const lion::gguf::ParseError& error) {
        check(error.code() == lion::gguf::ErrorCode::unsupported_tensor_type,
              "unsupported tensor type propagates GGUF error");
    }
}

class FixtureMapping final : public lion::qwen3::WeightMapping {
public:
    explicit FixtureMapping(Bytes data) : bytes_(std::move(data)) {}
    std::span<const std::byte> bytes() const noexcept override { return bytes_; }
private:
    Bytes bytes_;
};

template<class Exception, class Operation>
void rejects(Operation operation) {
    try { operation(); }
    catch (const Exception&) { return; }
    throw TestFailure("compact loader did not reject invalid input");
}

SyntheticModel compact_fixture(bool shared) {
    auto model = mixed_model(shared);
    auto& v = model.tensors[4];
    v.type = TensorType::q6_k;
    v.half_values.clear();
    v.float_values.resize(element_count(v.dimensions));
    // One 256-element block per row. qh=10 binary, so q is 1 or 3.
    for (std::size_t row = 0; row < v.dimensions[1]; ++row) {
        v.packed.insert(v.packed.end(), 128, std::byte{0x31});
        v.packed.insert(v.packed.end(), 64, std::byte{0xaa});
        v.packed.insert(v.packed.end(), 16, row % 2 ? std::byte{0xfe} : std::byte{2});
        append_little_endian(v.packed, 0x3800, 2);
        for (std::size_t i = 0; i < 256; ++i) {
            v.float_values[row * 256 + i] = (row % 2 ? -1.0f : 1.0f) * (i % 128 < 64 ? 1 : 3);
        }
    }
    return model;
}

void compact_mixed() {
    using namespace lion::qwen3;
    for (const bool shared : {true, false}) {
        auto model = compact_fixture(shared);
        const auto owner = std::make_shared<FixtureMapping>(build_gguf(model));
        const auto bytes = owner->bytes();
        const auto compact = load_compact_weights(owner, bytes.size());
        const auto fp32 = load_weights(bytes);
        check_tensor_values(model, fp32);
        const auto expected = tensor_sequence(fp32);
        const auto packed = tensor_sequence(compact);
        check(packed.size() == expected.size() && compact.mapped_bytes == bytes.size() &&
              compact.fp32_bytes == fp32.fp32_bytes, "compact sizes");
        check(compact.has_explicit_output() != shared &&
              (&compact.output_weight() == &compact.token_embedding) == shared, "compact output");
        std::size_t encoded = 0;
        for (std::size_t i = 0; i < packed.size(); ++i) {
            const auto& t = *packed[i];
            check(t.type() == model.tensors[i].type && t.columns() == expected[i]->shape()[0] &&
                  t.rows() * t.columns() == expected[i]->numel(), "compact type and shape");
            encoded += t.byte_size();
            const auto payload = t.encoded_payload();
            check(payload.data() == bytes.data() + t.offset() && payload.size() == t.byte_size(),
                  "complete compact payload aliases source");
            const auto first = t.encoded_row(0);
            const auto last = t.encoded_row(t.rows() - 1);
            check(first.data() == payload.data() &&
                  last.data() + last.size() == payload.data() + payload.size(),
                  "complete payload spans every row");
            std::vector<float> row(t.columns());
            for (std::size_t r = 0; r < t.rows(); ++r) {
                check(t.encoded_row(r).data() == bytes.data() + t.offset() + r * t.encoded_row(r).size(),
                      "compact view aliases source");
                t.decode(r, 0, row);
                check(std::memcmp(row.data(), expected[i]->data() + r * row.size(),
                                  row.size() * sizeof(float)) == 0, "exact compact row");
            }
        }
        check(compact.encoded_bytes == encoded && encoded < fp32.fp32_bytes, "payload counted once");
    }
}

void compact_lifetime_and_bounds() {
    using namespace lion::qwen3;
    std::weak_ptr<const WeightMapping> weak;
    {
        auto tensor = [&] {
            const auto owner = std::make_shared<FixtureMapping>(build_gguf(compact_fixture(true)));
            weak = owner;
            const auto weights = load_compact_weights(owner, owner->bytes().size());
            return weights.output_weight();
        }();
        check(!weak.expired(), "detached tensor retains mapping");
        const auto payload = tensor.encoded_payload();
        check(payload.size() == tensor.byte_size() &&
              payload.data() == tensor.encoded_row(0).data(), "detached payload view");
        std::array<float, 32> block{};
        tensor.decode(4, 224, block);
        check(block.front() == 64.0f && block.back() == -63.5f, "last Q8 block");
        rejects<std::out_of_range>([&] { tensor.decode(5, 0, block); });
        rejects<std::out_of_range>([&] { tensor.decode(0, SIZE_MAX, block); });
        rejects<std::out_of_range>([&] { tensor.decode(0, 256, block); });
        rejects<std::invalid_argument>([&] { tensor.decode(0, 1, block); });
        rejects<std::invalid_argument>([&] { tensor.decode(0, 0, std::span(block).first(31)); });
        rejects<std::invalid_argument>([&] { tensor.decode(0, 0, {}); });
        check(block.front() == 64.0f && block.back() == -63.5f, "invalid slice wrote output");
        auto clone = tensor;
        const auto moved = std::move(clone);
        rejects<std::logic_error>([&] { (void)clone.encoded_payload(); });
        rejects<std::logic_error>([&] { (void)clone.encoded_row(0); });
        check(moved.encoded_payload().size() == moved.byte_size() &&
              moved.encoded_payload().data() == payload.data(), "moved payload owner");
    }
    check(weak.expired(), "last tensor releases mapping");
}

void compact_errors() {
    using namespace lion::qwen3;
    const auto load_bytes = [](Bytes bytes) {
        const auto owner = std::make_shared<FixtureMapping>(std::move(bytes));
        return load_compact_weights(owner, owner->bytes().size());
    };
    rejects<std::invalid_argument>([] { (void)load_compact_weights(nullptr, 0); });
    auto model = compact_fixture(false);
    auto bytes = build_gguf(model);
    const auto owner = std::make_shared<FixtureMapping>(bytes);
    const std::shared_ptr<const WeightMapping> borrowed(std::shared_ptr<void>{}, owner.get());
    rejects<std::invalid_argument>([&] { (void)load_compact_weights(borrowed, bytes.size()); });
    try {
        (void)load_compact_weights(owner, bytes.size() - 1);
        throw TestFailure("compact mapping over budget accepted");
    } catch (const Error& e) {
        check(e.code() == ErrorCode::memory_budget_exceeded && e.context() == "mapped_bytes",
              "compact budget diagnostic");
    }
    const auto file = lion::gguf::parse_file(bytes);
    auto misaligned = bytes;
    // tensor 0: length-prefixed name, rank, two dimensions, type, offset
    const auto first_offset = file.header.tensor_descriptors_offset + 8 +
                              file.tensors.front().name.size() + 4 + 16 + 4;
    misaligned.at(first_offset) = std::byte{1};
    try {
        (void)load_bytes(std::move(misaligned));
        throw TestFailure("unaligned compact offset accepted");
    } catch (const lion::gguf::ParseError& e) {
        check(e.code() == lion::gguf::ErrorCode::misaligned_tensor_offset, "compact offset diagnostic");
    }
    const auto& descriptor = file.tensors.at(4);
    const auto offset = descriptor.data_offset + 3 * 210 + 208;
    bytes.at(offset + 1) = std::byte{0x7c};
    const auto compact = load_bytes(bytes);
    std::array<float, 256> row{};
    row.fill(42.0f);
    try {
        compact.layers[0].value.decode(3, 0, row);
        throw TestFailure("Q6_K invalid scale accepted");
    } catch (const Error& e) {
        check(e.code() == ErrorCode::invalid_scale && e.offset() == offset &&
              e.context() == descriptor.name, "Q6_K scale diagnostic");
        check(std::all_of(row.begin(), row.end(), [](float v) { return v == 42.0f; }),
              "Q6_K scale error partially wrote row");
    }
    bytes.pop_back();
    rejects<lion::gguf::ParseError>([&] { (void)load_bytes(bytes); });
    model.tensors[4].dimensions = {512, 2};
    rejects<Error>([&] { (void)load_bytes(build_gguf(model)); });
    model.tensors[4].encoded_type = 2;
    rejects<lion::gguf::ParseError>([&] { (void)load_bytes(build_gguf(model)); });
    model = compact_fixture(true);
    model.architecture = "other";
    rejects<Error>([&] { (void)load_bytes(build_gguf(model)); });
}

class MappedFile final : public lion::qwen3::WeightMapping {
public:
    explicit MappedFile(const std::filesystem::path& path) {
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw TestFailure("CreateFileW failed for real checkpoint");
        }
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file_, &size) || size.QuadPart <= 0 || size.QuadPart > (4LL << 30)) {
            CloseHandle(file_);
            throw TestFailure("invalid mapped checkpoint size");
        }
        size_ = static_cast<std::uint64_t>(size.QuadPart);
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping_ == nullptr) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
            throw TestFailure("CreateFileMappingW failed for real checkpoint");
        }
        data_ = static_cast<const std::byte*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (data_ == nullptr) {
            CloseHandle(mapping_);
            CloseHandle(file_);
            mapping_ = nullptr;
            file_ = INVALID_HANDLE_VALUE;
            throw TestFailure("MapViewOfFile failed for real checkpoint");
        }
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    ~MappedFile() {
        if (data_ != nullptr) {
            UnmapViewOfFile(data_);
        }
        if (mapping_ != nullptr) {
            CloseHandle(mapping_);
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
        }
    }

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept override {
        return {data_, static_cast<std::size_t>(size_)};
    }
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }

private:
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
    const std::byte* data_ = nullptr;
    std::uint64_t size_{};
};

void real_compact(const std::filesystem::path& path) {
    using namespace lion::qwen3;
    const auto start = std::chrono::steady_clock::now();
    const auto weights = load_compact_weights(std::make_shared<MappedFile>(path), 2'497'280'256ULL);
    const auto ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    check(weights.mapped_bytes == 2'497'280'256ULL && weights.encoded_bytes == 2'491'323'904ULL &&
          weights.fp32_bytes == 16'089'872'384ULL, "4B mapped/encoded/expanded totals");
    check(weights.config.embedding_length == 2560 && weights.config.vocab_size == 151936 &&
          weights.config.feed_forward_length == 9728 && weights.config.query_head_count == 32 &&
          weights.config.key_value_head_count == 8 && weights.layers.size() == 36 &&
          weights.config.eos_token_id == 151645, "4B config");
    check(!weights.has_explicit_output() && &weights.output_weight() == &weights.token_embedding,
          "4B tied output");
    std::array<std::size_t, 15> counts{};
    const auto tensors = tensor_sequence(weights);
    for (const auto* tensor : tensors) {
        ++counts.at(static_cast<std::size_t>(tensor->type()));
        MEMORY_BASIC_INFORMATION info{};
        check(VirtualQuery(tensor->encoded_row(0).data(), &info, sizeof(info)) != 0 &&
              info.Type == MEM_MAPPED && info.Protect == PAGE_READONLY,
              "4B tensor not in read-only mapping");
    }
    check(tensors.size() == 398 && counts[0] == 145 && counts[12] == 216 && counts[14] == 37,
          "4B tensor types");

    // First/middle/last Q6_K blocks in the three pinned GGML reference cases.
    // FNV-style checksum over the 256 FP32 bit patterns, in element order.
    const auto sample = [](const CompactTensor& tensor, std::size_t offset,
                           const std::array<std::uint64_t, 3>& expected) {
        check(tensor.type() == TensorType::q6_k && tensor.offset() == offset &&
              tensor.block_elements() == 256, "4B Q6_K descriptor");
        const auto blocks = tensor.byte_size() / 210;
        const std::array<std::size_t, 3> indices{0, blocks / 2, blocks - 1};
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto element = indices[i] * 256;
            std::array<float, 256> out{};
            tensor.decode(element / tensor.columns(), element % tensor.columns(), out);
            std::uint64_t hash = 14695981039346656037ULL;
            for (float x : out) {
                check(std::isfinite(x), "nonfinite Q6_K value");
                hash = (hash ^ std::bit_cast<std::uint32_t>(x)) * 1099511628211ULL;
            }
            check(hash == expected[i], "Q6_K reference block checksum mismatch");
        }
    };
    sample(weights.token_embedding, 5966592,
           {0x5fe880786ff78905ULL, 0x889c9a212c810cbdULL, 0x243c7c7befc5eae5ULL});
    sample(weights.layers.front().value, 338314496,
           {0xd2bbea4ae23b4aa5ULL, 0x40ea69c24c591ce5ULL, 0xbc98cb8539f59995ULL});
    sample(weights.layers.front().ffn_down, 340464896,
           {0x08fad2a89ede9415ULL, 0x795d240928801365ULL, 0x34c7d6d14e1bc125ULL});
    PROCESS_MEMORY_COUNTERS mem{};
    check(GetProcessMemoryInfo(GetCurrentProcess(), &mem, sizeof(mem)) != 0, "process counters");
    std::cout << "compact_4b tensors=" << tensors.size() << " f32=" << counts[0]
              << " q4_k=" << counts[12] << " q6_k=" << counts[14]
              << " mapped_bytes=" << weights.mapped_bytes << " encoded_bytes=" << weights.encoded_bytes
              << " fp32_equivalent=" << weights.fp32_bytes << " q6_samples=9/9"
              << " peak_working_set=" << mem.PeakWorkingSetSize
              << " peak_commit=" << mem.PeakPagefileUsage << " load_ms=" << ms << '\n';
    check(mem.PeakPagefileUsage < weights.mapped_bytes, "unexpected checkpoint-sized commit");
}

void real_checkpoint(const std::filesystem::path& path) {
    MappedFile mapped(path);
    check(mapped.size() == 1'509'347'424ULL, "real checkpoint file size");
    MEMORY_BASIC_INFORMATION region{};
    check(VirtualQuery(mapped.bytes().data(), &region, sizeof(region)) != 0,
          "query mapped checkpoint region");
    check(region.RegionSize >= mapped.size(), "full checkpoint mapping is reserved");

    MEMORYSTATUSEX memory{sizeof(memory)};
    check(GlobalMemoryStatusEx(&memory) != 0, "query memory before real load");
    constexpr std::uint64_t expected_fp32_bytes = 3'006'529'536ULL;
    check(memory.ullAvailPhys >= expected_fp32_bytes + 1'000'000'000ULL,
          "insufficient free RAM for real FP32 conversion");

    const auto weights = lion::qwen3::load_weights(mapped.bytes());
    check(weights.config.context_length == 40'960, "real context length");
    check(weights.config.embedding_length == 1'024, "real embedding length");
    check(weights.config.block_count == 28, "real block count");
    check(weights.config.feed_forward_length == 3'072, "real FFN length");
    check(weights.config.query_head_count == 16, "real query heads");
    check(weights.config.key_value_head_count == 8, "real KV heads");
    check(weights.config.key_length == 128, "real key length");
    check(weights.config.value_length == 128, "real value length");
    check(weights.config.rope_dimension_count == 128, "real derived RoPE dimension");
    check(weights.config.vocab_size == 151'936, "real vocabulary size");
    check(weights.config.eos_token_id == 151'645, "real EOS");
    check(!weights.config.add_bos_token, "real add BOS");
    check(weights.layers.size() == 28, "real layers");
    check(weights.has_explicit_output(), "real explicit output");
    check(weights.fp32_bytes == expected_fp32_bytes, "real FP32 allocation total");

    const auto& first = weights.layers.front();
    check(first.query.rank() == 2 && first.query.shape()[0] == 1'024 &&
              first.query.shape()[1] == 2'048,
          "real query shape");
    check(first.key.shape()[0] == 1'024 && first.key.shape()[1] == 1'024, "real key shape");
    check(first.value.shape()[0] == 1'024 && first.value.shape()[1] == 1'024,
          "real value shape");
    check(first.attention_output.shape()[0] == 2'048 &&
              first.attention_output.shape()[1] == 1'024,
          "real attention output shape");
    check(first.query_norm.numel() == 128 && first.key_norm.numel() == 128,
          "real Q/K norm shapes");
    check(weights.token_embedding.shape()[0] == 1'024 &&
              weights.token_embedding.shape()[1] == 151'936,
          "real embedding shape");
    check(weights.output_weight().shape()[0] == 1'024 &&
              weights.output_weight().shape()[1] == 151'936,
          "real output shape");
    check(std::equal(weights.token_embedding.values().begin(),
                     weights.token_embedding.values().end(), weights.output->values().begin()),
          "real explicit output values match the checkpoint's duplicated embedding");

    std::cout << "real_checkpoint: tensors=311 fp32_bytes=" << weights.fp32_bytes
              << " mapped_region_bytes=" << region.RegionSize
              << " available_bytes_before=" << memory.ullAvailPhys << '\n';
}

bool write_fixture(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    output.close();
    return static_cast<bool>(output);
}

bool write_fixtures(const std::filesystem::path& directory) {
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) {
        return false;
    }
    auto shared = make_synthetic_model();
    shared.tensors.pop_back();
    const auto explicit_bytes = build_gguf(make_synthetic_model());
    const auto shared_bytes = build_gguf(shared);
    const bool ok = write_fixture(directory / "qwen3_synthetic_explicit.gguf", explicit_bytes) &&
                    write_fixture(directory / "qwen3_synthetic_shared.gguf", shared_bytes) &&
                    write_fixture(directory / "qwen3_mixed_explicit.gguf", build_gguf(mixed_model(false))) &&
                    write_fixture(directory / "qwen3_mixed_shared.gguf", build_gguf(mixed_model(true)));
    if (ok) {
        std::cout << "Fixtures written: explicit=" << explicit_bytes.size()
                  << " bytes, shared=" << shared_bytes.size() << " bytes\n";
    }
    return ok;
}

using Test = std::pair<std::string_view, void (*)()>;

} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc == 3 && std::wstring_view(argv[1]) == L"--compact-4b") {
        try {
            real_compact(argv[2]);
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "[ FAILED ] compact_4b: " << e.what() << '\n';
            return 1;
        }
    }
    const bool real = argc == 3 && std::wstring_view(argv[1]) == L"--model";
    const bool dump = argc == 3 && std::wstring_view(argv[1]) == L"--write-fixtures";
    if (argc != 1 && !real && !dump) {
        std::cerr << "Usage: weights_test [--model PATH | --compact-4b PATH | --write-fixtures DIRECTORY]\n";
        return 2;
    }

    const std::array tests{
        Test{"valid_explicit_output_and_values", valid_explicit_output_and_values},
        Test{"shared_output_fallback", shared_output_fallback},
        Test{"rope_dimension_fallback", rope_dimension_fallback},
        Test{"invalid_metadata_and_configuration", invalid_metadata_and_configuration},
        Test{"invalid_attention_dimensions", invalid_attention_dimensions},
        Test{"truncated_payload", truncated_payload},
        Test{"invalid_tensor_sets_and_shapes", invalid_tensor_sets_and_shapes},
        Test{"mixed_quantized_weights", mixed_quantized_weights},
        Test{"compact_mixed", compact_mixed},
        Test{"compact_lifetime_and_bounds", compact_lifetime_and_bounds},
        Test{"compact_errors", compact_errors},
        Test{"fp32_budget", fp32_budget},
        Test{"invalid_quantized_scales", invalid_quantized_scales},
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

    if (real) {
        try {
            real_checkpoint(argv[2]);
            std::cout << "[ OK ] real_checkpoint\n";
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[ FAILED ] real_checkpoint: " << error.what() << '\n';
        }
    } else {
        std::cout << "real_checkpoint: NOT_RUN (use --model PATH)\n";
    }
    if (dump && !write_fixtures(argv[2])) {
        ++failures;
        std::cerr << "[ FAILED ] fixture write\n";
    }

    const std::size_t total = tests.size() + (real ? 1 : 0);
    std::cout << (total - static_cast<std::size_t>(failures)) << '/' << total
              << " tests passed\n";
    return failures == 0 ? 0 : 1;
}
