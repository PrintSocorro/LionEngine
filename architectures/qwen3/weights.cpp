#include "lion/qwen3_weights.hpp"

#include "lion/gguf.hpp"
#include "lion/quantization.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace lion::qwen3 {
namespace {

using gguf::TensorDescriptor;
using gguf::TensorType;

[[noreturn]] void fail(
    ErrorCode code, const std::string& context, const std::string& message) {
    throw Error(code, context, message);
}

const gguf::MetadataScalar& metadata_scalar(
    const gguf::File& file, const std::string& key) {
    const auto iterator = std::find_if(
        file.header.metadata.begin(), file.header.metadata.end(), [&](const auto& entry) {
            return entry.key == key;
        });
    if (iterator == file.header.metadata.end()) {
        fail(ErrorCode::missing_metadata, key, "required Qwen3 metadata is missing");
    }
    const auto* scalar = std::get_if<gguf::MetadataScalar>(&iterator->value);
    if (scalar == nullptr) {
        fail(ErrorCode::invalid_metadata_type, key, "Qwen3 metadata must be a scalar");
    }
    return *scalar;
}

const std::string& checked_architecture(const std::vector<gguf::MetadataEntry>& metadata) {
    const auto iterator = std::find_if(
        metadata.begin(), metadata.end(), [](const auto& entry) {
            return entry.key == "general.architecture";
        });
    if (iterator == metadata.end()) {
        fail(ErrorCode::missing_metadata, "general.architecture",
             "required Qwen3 metadata is missing");
    }
    const auto* scalar = std::get_if<gguf::MetadataScalar>(&iterator->value);
    if (scalar == nullptr) {
        fail(ErrorCode::invalid_metadata_type, "general.architecture",
             "Qwen3 metadata must be a scalar");
    }
    const auto* architecture = std::get_if<std::string>(scalar);
    if (architecture == nullptr) {
        fail(ErrorCode::invalid_metadata_type, "general.architecture",
             "GGUF architecture must be a string");
    }
    return *architecture;
}

std::size_t metadata_count(const gguf::File& file, const std::string& key) {
    const auto& scalar = metadata_scalar(file, key);
    std::uint64_t value = 0;
    if (const auto* number32 = std::get_if<std::uint32_t>(&scalar)) {
        value = *number32;
    } else if (const auto* number64 = std::get_if<std::uint64_t>(&scalar)) {
        value = *number64;
    } else {
        fail(ErrorCode::invalid_metadata_type, key,
             "Qwen3 count metadata must use uint32 or uint64");
    }
    if (value > std::numeric_limits<std::size_t>::max()) {
        fail(ErrorCode::arithmetic_overflow, key, "metadata count exceeds the host range");
    }
    return static_cast<std::size_t>(value);
}

float metadata_float(const gguf::File& file, const std::string& key) {
    const auto& scalar = metadata_scalar(file, key);
    const auto* value = std::get_if<float>(&scalar);
    if (value == nullptr) {
        fail(ErrorCode::invalid_metadata_type, key, "Qwen3 metadata must be float32");
    }
    return *value;
}

bool metadata_bool(const gguf::File& file, const std::string& key) {
    const auto& scalar = metadata_scalar(file, key);
    const auto* value = std::get_if<bool>(&scalar);
    if (value == nullptr) {
        fail(ErrorCode::invalid_metadata_type, key, "Qwen3 metadata must be boolean");
    }
    return *value;
}

std::size_t checked_product(
    std::size_t left, std::size_t right, const std::string& context) {
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
        fail(ErrorCode::arithmetic_overflow, context, "Qwen3 configuration size overflows");
    }
    return left * right;
}

void validate_type(const TensorDescriptor& tensor) {
    switch (tensor.type) {
    case TensorType::float32:
    case TensorType::float16:
    case TensorType::q8_0:
    case TensorType::q4_k:
    case TensorType::q6_k:
        return;
    }
    fail(ErrorCode::unsupported_tensor_type, tensor.name, "unsupported Qwen3 weight type");
}

void check_budget(std::size_t required, std::size_t limit) {
#ifdef _WIN32
    // The GGUF buffer already exists. Its encoded size is not an upper bound
    // on FP32 storage, especially for Q4_K. Keep the CLI's system headroom.
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory)) {
        fail(ErrorCode::memory_budget_exceeded, "fp32_bytes", "cannot query available RAM");
    }
    constexpr std::uint64_t reserve = 2ULL << 30;
    const auto available = memory.ullAvailPhys > reserve ? memory.ullAvailPhys - reserve : 0;
    if (available < limit) {
        limit = static_cast<std::size_t>(available);
    }
#endif
    if (required > limit) {
        fail(ErrorCode::memory_budget_exceeded, "fp32_bytes",
             "Qwen3 weights require " + std::to_string(required) +
             " FP32 bytes, budget is " + std::to_string(limit));
    }
}

class TensorIndex final {
public:
    explicit TensorIndex(const std::vector<TensorDescriptor>& tensors) {
        by_name_.reserve(tensors.size());
        for (const auto& tensor : tensors) {
            by_name_.emplace(tensor.name, &tensor);
        }
    }

    [[nodiscard]] const TensorDescriptor* take_token_embedding(std::size_t embedding_length) {
        const auto* tensor = take_raw("token_embd.weight");
        validate_type(*tensor);
        if (tensor->dimensions.size() != 2 || tensor->dimensions[0] != embedding_length ||
            tensor->dimensions[1] == 0 ||
            tensor->dimensions[1] > std::numeric_limits<std::size_t>::max()) {
            fail(ErrorCode::invalid_tensor_shape, tensor->name,
                 "token embedding must have shape [embedding_length, vocab_size]");
        }
        account(*tensor);
        return tensor;
    }

    [[nodiscard]] const TensorDescriptor* take(
        const std::string& name, std::initializer_list<std::uint64_t> expected_shape) {
        const auto* tensor = take_raw(name);
        validate_type(*tensor);
        if (tensor->dimensions.size() != expected_shape.size() ||
            !std::equal(tensor->dimensions.begin(), tensor->dimensions.end(),
                        expected_shape.begin(), expected_shape.end())) {
            fail(ErrorCode::invalid_tensor_shape, tensor->name,
                 "Qwen3 tensor shape differs from the GGUF-layout contract");
        }
        account(*tensor);
        return tensor;
    }

    [[nodiscard]] const TensorDescriptor* find_output() const noexcept {
        const auto iterator = by_name_.find("output.weight");
        return iterator == by_name_.end() ? nullptr : iterator->second;
    }

    [[nodiscard]] bool empty() const noexcept { return by_name_.empty(); }

    [[nodiscard]] std::string first_remaining_name() const {
        return by_name_.empty() ? std::string() : std::string(by_name_.begin()->first);
    }

    [[nodiscard]] std::size_t fp32_bytes() const noexcept { return fp32_bytes_; }

private:
    [[nodiscard]] const TensorDescriptor* take_raw(const std::string& name) {
        const auto iterator = by_name_.find(name);
        if (iterator == by_name_.end()) {
            fail(ErrorCode::missing_tensor, name, "required Qwen3 tensor is missing");
        }
        const auto* tensor = iterator->second;
        by_name_.erase(iterator);
        return tensor;
    }

    void account(const TensorDescriptor& tensor) {
        std::size_t count = 1;
        for (const auto dimension : tensor.dimensions) {
            if (dimension > std::numeric_limits<std::size_t>::max()) {
                fail(ErrorCode::arithmetic_overflow, tensor.name, "dimension exceeds host range");
            }
            count = checked_product(count, static_cast<std::size_t>(dimension), tensor.name);
        }
        if (count > std::vector<float>{}.max_size() ||
            count > (std::numeric_limits<std::size_t>::max() - fp32_bytes_) / sizeof(float)) {
            fail(ErrorCode::arithmetic_overflow, tensor.name,
                 "total Qwen3 FP32 storage overflows the host range");
        }
        fp32_bytes_ += count * sizeof(float);
    }

    std::unordered_map<std::string_view, const TensorDescriptor*> by_name_;
    std::size_t fp32_bytes_{};
};

struct LayerDescriptors {
    const TensorDescriptor* attention_norm;
    const TensorDescriptor* query;
    const TensorDescriptor* key;
    const TensorDescriptor* value;
    const TensorDescriptor* attention_output;
    const TensorDescriptor* query_norm;
    const TensorDescriptor* key_norm;
    const TensorDescriptor* ffn_norm;
    const TensorDescriptor* ffn_gate;
    const TensorDescriptor* ffn_up;
    const TensorDescriptor* ffn_down;
};

struct ExpectedWeights {
    const TensorDescriptor* token_embedding;
    std::vector<LayerDescriptors> layers;
    const TensorDescriptor* final_norm;
    const TensorDescriptor* output;
    std::size_t fp32_bytes;
};

struct MoeLayerDescriptors {
    const TensorDescriptor* attention_norm;
    const TensorDescriptor* query;
    const TensorDescriptor* key;
    const TensorDescriptor* value;
    const TensorDescriptor* attention_output;
    const TensorDescriptor* query_norm;
    const TensorDescriptor* key_norm;
    const TensorDescriptor* ffn_norm;
    const TensorDescriptor* ffn_gate_inp;
    const TensorDescriptor* ffn_gate_exps;
    const TensorDescriptor* ffn_up_exps;
    const TensorDescriptor* ffn_down_exps;
};

struct ExpectedMoeWeights {
    const TensorDescriptor* token_embedding;
    std::vector<MoeLayerDescriptors> layers;
    const TensorDescriptor* final_norm;
    const TensorDescriptor* output;
    std::size_t fp32_bytes;
};

std::string layer_name(std::size_t index, std::string_view suffix) {
    return "blk." + std::to_string(index) + "." + std::string(suffix);
}

std::uint16_t read_u16(std::span<const std::byte> bytes, std::size_t offset) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(bytes[offset])) |
           static_cast<std::uint16_t>(
               static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(bytes[offset + 1])) << 8);
}

std::uint32_t read_u32(std::span<const std::byte> bytes, std::size_t offset) {
    std::uint32_t value = 0;
    for (std::size_t index = 0; index < 4; ++index) {
        value |= static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(bytes[offset + index]))
                 << (index * 8);
    }
    return value;
}

float half_to_float(std::uint16_t half) {
    const auto sign = static_cast<std::uint32_t>(half & 0x8000U) << 16;
    const auto exponent = static_cast<std::uint32_t>((half >> 10) & 0x1fU);
    auto mantissa = static_cast<std::uint32_t>(half & 0x03ffU);

    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            std::uint32_t float_exponent = 113;
            while ((mantissa & 0x0400U) == 0) {
                mantissa <<= 1;
                --float_exponent;
            }
            mantissa &= 0x03ffU;
            bits = sign | (float_exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f80'0000U | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112U) << 23) | (mantissa << 13);
    }
    return std::bit_cast<float>(bits);
}

void decode_payload(TensorType type, const std::string& name, std::size_t offset,
                    std::span<const std::byte> payload, std::span<float> output) {
    switch (type) {
    case TensorType::float32:
        for (std::size_t index = 0; index < output.size(); ++index) {
            output[index] = std::bit_cast<float>(
                read_u32(payload, index * sizeof(std::uint32_t)));
        }
        break;
    case TensorType::float16:
        for (std::size_t index = 0; index < output.size(); ++index) {
            output[index] = half_to_float(
                read_u16(payload, index * sizeof(std::uint16_t)));
        }
        break;
    case TensorType::q8_0:
    case TensorType::q4_k:
    case TensorType::q6_k:
        try {
            const auto decoder = type == TensorType::q8_0 ? quantization::dequantize_q8_0
                : type == TensorType::q4_k ? quantization::dequantize_q4_k
                                           : quantization::dequantize_q6_k;
            const auto written = decoder(payload, output);
            if (written != output.size()) {
                fail(ErrorCode::invalid_tensor_shape, name,
                     "decoded element count differs from tensor shape");
            }
        } catch (const quantization::DecodeError& error) {
            const auto code = error.code() == quantization::ErrorCode::invalid_scale
                ? ErrorCode::invalid_scale : ErrorCode::dequantization_failed;
            throw Error(code, name, error.what(), offset + error.offset());
        }
        break;
    default:
        fail(ErrorCode::unsupported_tensor_type, name, "unsupported Qwen3 weight type");
    }
}

Tensor convert_tensor(std::span<const std::byte> bytes, const TensorDescriptor& descriptor) {
    // Both the encoded interval and the expanded shape have been validated.
    const auto payload = bytes.subspan(descriptor.data_offset, descriptor.data_size);
    Tensor result(Tensor::Shape(descriptor.dimensions.begin(), descriptor.dimensions.end()));
    auto output = result.values();
    decode_payload(descriptor.type, descriptor.name, descriptor.data_offset, payload, output);
    return result;
}

LayerWeights convert_layer(
    std::span<const std::byte> bytes, const LayerDescriptors& descriptors) {
    return LayerWeights{
        convert_tensor(bytes, *descriptors.attention_norm),
        convert_tensor(bytes, *descriptors.query),
        convert_tensor(bytes, *descriptors.key),
        convert_tensor(bytes, *descriptors.value),
        convert_tensor(bytes, *descriptors.attention_output),
        convert_tensor(bytes, *descriptors.query_norm),
        convert_tensor(bytes, *descriptors.key_norm),
        convert_tensor(bytes, *descriptors.ffn_norm),
        convert_tensor(bytes, *descriptors.ffn_gate),
        convert_tensor(bytes, *descriptors.ffn_up),
        convert_tensor(bytes, *descriptors.ffn_down),
    };
}

ExpectedWeights validate_weights(const gguf::File& file, Config& config) {
    const auto& architecture_scalar = metadata_scalar(file, "general.architecture");
    const auto* architecture = std::get_if<std::string>(&architecture_scalar);
    if (architecture == nullptr) {
        fail(ErrorCode::invalid_metadata_type, "general.architecture",
             "GGUF architecture must be a string");
    }
    if (*architecture != "qwen3") {
        fail(ErrorCode::invalid_architecture, *architecture,
             "only the qwen3 architecture is supported");
    }

    config.context_length = metadata_count(file, "qwen3.context_length");
    config.embedding_length = metadata_count(file, "qwen3.embedding_length");
    config.block_count = metadata_count(file, "qwen3.block_count");
    config.feed_forward_length = metadata_count(file, "qwen3.feed_forward_length");
    config.query_head_count = metadata_count(file, "qwen3.attention.head_count");
    config.key_value_head_count = metadata_count(file, "qwen3.attention.head_count_kv");
    config.key_length = metadata_count(file, "qwen3.attention.key_length");
    config.value_length = metadata_count(file, "qwen3.attention.value_length");
    config.rope_dimension_count = config.key_length;
    const auto rope_dimension = std::find_if(
        file.header.metadata.begin(), file.header.metadata.end(), [](const auto& entry) {
            return entry.key == "qwen3.rope.dimension_count";
        });
    if (rope_dimension != file.header.metadata.end()) {
        config.rope_dimension_count = metadata_count(file, "qwen3.rope.dimension_count");
    }
    config.rope_frequency_base = metadata_float(file, "qwen3.rope.freq_base");
    config.rms_norm_epsilon = metadata_float(file, "qwen3.attention.layer_norm_rms_epsilon");
    const auto eos = metadata_count(file, "tokenizer.ggml.eos_token_id");
    if (eos > std::numeric_limits<std::uint32_t>::max()) {
        fail(ErrorCode::invalid_configuration, "tokenizer.ggml.eos_token_id",
             "EOS token ID exceeds uint32");
    }
    config.eos_token_id = static_cast<std::uint32_t>(eos);
    config.add_bos_token = metadata_bool(file, "tokenizer.ggml.add_bos_token");

    if (config.context_length == 0 || config.embedding_length == 0 ||
        config.block_count == 0 || config.feed_forward_length == 0 ||
        config.query_head_count == 0 || config.key_value_head_count == 0 ||
        config.key_length == 0 || config.value_length == 0) {
        fail(ErrorCode::invalid_configuration, "qwen3", "Qwen3 dimensions and counts must be nonzero");
    }
    if (config.query_head_count % config.key_value_head_count != 0) {
        fail(ErrorCode::invalid_configuration, "qwen3.attention.head_count_kv",
             "query head count must be divisible by key/value head count");
    }
    // The CPU cache stores K and V with a common stride. Concatenated
    // attention values must also match the input width of attn_output.
    if (config.value_length != config.key_length) {
        fail(ErrorCode::invalid_configuration, "qwen3.attention.value_length",
             "Qwen3 key and value head widths must match");
    }
    if (config.rope_dimension_count == 0 || config.rope_dimension_count > config.key_length ||
        config.rope_dimension_count % 2 != 0) {
        fail(ErrorCode::invalid_configuration, "qwen3.rope.dimension_count",
             "RoPE dimension count must be positive, even and no greater than key_length");
    }
    if (!std::isfinite(config.rope_frequency_base) || config.rope_frequency_base <= 0.0f ||
        !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0.0f) {
        fail(ErrorCode::invalid_configuration, "qwen3",
             "RoPE frequency and RMS epsilon must be finite and positive");
    }
    if (config.block_count > file.tensors.size() / 11) {
        fail(ErrorCode::tensor_count_mismatch, "qwen3.block_count",
             "block count cannot match the GGUF tensor count");
    }

    const auto query_width = checked_product(
        config.query_head_count, config.key_length, "qwen3.attention.key_length");
    const auto key_width = checked_product(
        config.key_value_head_count, config.key_length, "qwen3.attention.key_length");

    TensorIndex index(file.tensors);
    ExpectedWeights expected{};
    expected.token_embedding = index.take_token_embedding(config.embedding_length);
    const auto& token_dimensions = expected.token_embedding->dimensions;
    config.vocab_size = static_cast<std::size_t>(token_dimensions[1]);
    if (config.eos_token_id >= config.vocab_size) {
        fail(ErrorCode::invalid_configuration, "tokenizer.ggml.eos_token_id",
             "EOS token ID must be below the vocabulary size");
    }

    expected.layers.reserve(config.block_count);
    for (std::size_t layer = 0; layer < config.block_count; ++layer) {
        expected.layers.push_back(LayerDescriptors{
            index.take(layer_name(layer, "attn_norm.weight"), {config.embedding_length}),
            index.take(layer_name(layer, "attn_q.weight"),
                       {config.embedding_length, query_width}),
            index.take(layer_name(layer, "attn_k.weight"),
                       {config.embedding_length, key_width}),
            index.take(layer_name(layer, "attn_v.weight"),
                       {config.embedding_length, key_width}),
            index.take(layer_name(layer, "attn_output.weight"),
                       {query_width, config.embedding_length}),
            index.take(layer_name(layer, "attn_q_norm.weight"), {config.key_length}),
            index.take(layer_name(layer, "attn_k_norm.weight"), {config.key_length}),
            index.take(layer_name(layer, "ffn_norm.weight"), {config.embedding_length}),
            index.take(layer_name(layer, "ffn_gate.weight"),
                       {config.embedding_length, config.feed_forward_length}),
            index.take(layer_name(layer, "ffn_up.weight"),
                       {config.embedding_length, config.feed_forward_length}),
            index.take(layer_name(layer, "ffn_down.weight"),
                       {config.feed_forward_length, config.embedding_length}),
        });
    }

    expected.final_norm = index.take("output_norm.weight", {config.embedding_length});
    expected.output = nullptr;
    if (index.find_output() != nullptr) {
        expected.output = index.take(
            "output.weight", {config.embedding_length, config.vocab_size});
    }
    if (!index.empty()) {
        fail(ErrorCode::unexpected_tensor, index.first_remaining_name(),
             "unexpected tensor in the Qwen3 tensor set");
    }
    expected.fp32_bytes = index.fp32_bytes();
    return expected;
}

ExpectedMoeWeights validate_moe_weights(const gguf::File& file, Config& config) {
    const auto& architecture = checked_architecture(file.header.metadata);
    if (architecture != "qwen3moe") {
        fail(ErrorCode::invalid_architecture, architecture,
             "only the qwen3moe architecture is supported");
    }
    config.architecture = Architecture::qwen3moe;
    config.context_length = metadata_count(file, "qwen3moe.context_length");
    config.embedding_length = metadata_count(file, "qwen3moe.embedding_length");
    config.block_count = metadata_count(file, "qwen3moe.block_count");
    config.feed_forward_length = metadata_count(file, "qwen3moe.feed_forward_length");
    config.expert_count = metadata_count(file, "qwen3moe.expert_count");
    config.expert_used_count = metadata_count(file, "qwen3moe.expert_used_count");
    config.expert_feed_forward_length =
        metadata_count(file, "qwen3moe.expert_feed_forward_length");
    config.query_head_count = metadata_count(file, "qwen3moe.attention.head_count");
    config.key_value_head_count = metadata_count(file, "qwen3moe.attention.head_count_kv");
    config.key_length = metadata_count(file, "qwen3moe.attention.key_length");
    config.value_length = metadata_count(file, "qwen3moe.attention.value_length");
    config.rope_dimension_count = config.key_length;
    const auto rope_dimension = std::find_if(
        file.header.metadata.begin(), file.header.metadata.end(), [](const auto& entry) {
            return entry.key == "qwen3moe.rope.dimension_count";
        });
    if (rope_dimension != file.header.metadata.end()) {
        config.rope_dimension_count = metadata_count(file, "qwen3moe.rope.dimension_count");
    }
    config.rope_frequency_base = metadata_float(file, "qwen3moe.rope.freq_base");
    config.rms_norm_epsilon = metadata_float(file, "qwen3moe.attention.layer_norm_rms_epsilon");
    const auto eos = metadata_count(file, "tokenizer.ggml.eos_token_id");
    if (eos > std::numeric_limits<std::uint32_t>::max()) {
        fail(ErrorCode::invalid_configuration, "tokenizer.ggml.eos_token_id",
             "EOS token ID exceeds uint32");
    }
    config.eos_token_id = static_cast<std::uint32_t>(eos);
    config.add_bos_token = metadata_bool(file, "tokenizer.ggml.add_bos_token");

    if (config.context_length == 0 || config.embedding_length == 0 ||
        config.block_count == 0 || config.feed_forward_length == 0 ||
        config.expert_count == 0 || config.expert_used_count == 0 ||
        config.expert_feed_forward_length == 0 || config.query_head_count == 0 ||
        config.key_value_head_count == 0 || config.key_length == 0 ||
        config.value_length == 0) {
        fail(ErrorCode::invalid_configuration, "qwen3moe",
             "Qwen3 MoE dimensions and counts must be nonzero");
    }
    if (config.expert_used_count > config.expert_count) {
        fail(ErrorCode::invalid_configuration, "qwen3moe.expert_used_count",
             "used expert count cannot exceed total expert count");
    }
    if (config.query_head_count % config.key_value_head_count != 0) {
        fail(ErrorCode::invalid_configuration, "qwen3moe.attention.head_count_kv",
             "query head count must be divisible by key/value head count");
    }
    if (config.value_length != config.key_length) {
        fail(ErrorCode::invalid_configuration, "qwen3moe.attention.value_length",
             "Qwen3 key and value head widths must match");
    }
    if (config.rope_dimension_count == 0 || config.rope_dimension_count > config.key_length ||
        config.rope_dimension_count % 2 != 0) {
        fail(ErrorCode::invalid_configuration, "qwen3moe.rope.dimension_count",
             "RoPE dimension count must be positive, even and no greater than key_length");
    }
    if (!std::isfinite(config.rope_frequency_base) || config.rope_frequency_base <= 0.0f ||
        !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0.0f) {
        fail(ErrorCode::invalid_configuration, "qwen3moe",
             "RoPE frequency and RMS epsilon must be finite and positive");
    }
    if (config.block_count > file.tensors.size() / 12) {
        fail(ErrorCode::tensor_count_mismatch, "qwen3moe.block_count",
             "block count cannot match the GGUF tensor count");
    }

    const auto query_width = checked_product(
        config.query_head_count, config.key_length, "qwen3moe.attention.key_length");
    const auto key_width = checked_product(
        config.key_value_head_count, config.key_length, "qwen3moe.attention.key_length");

    TensorIndex index(file.tensors);
    ExpectedMoeWeights expected{};
    expected.token_embedding = index.take_token_embedding(config.embedding_length);
    const auto& token_dimensions = expected.token_embedding->dimensions;
    config.vocab_size = static_cast<std::size_t>(token_dimensions[1]);
    if (config.eos_token_id >= config.vocab_size) {
        fail(ErrorCode::invalid_configuration, "tokenizer.ggml.eos_token_id",
             "EOS token ID must be below the vocabulary size");
    }

    expected.layers.reserve(config.block_count);
    for (std::size_t layer = 0; layer < config.block_count; ++layer) {
        expected.layers.push_back(MoeLayerDescriptors{
            index.take(layer_name(layer, "attn_norm.weight"), {config.embedding_length}),
            index.take(layer_name(layer, "attn_q.weight"),
                       {config.embedding_length, query_width}),
            index.take(layer_name(layer, "attn_k.weight"),
                       {config.embedding_length, key_width}),
            index.take(layer_name(layer, "attn_v.weight"),
                       {config.embedding_length, key_width}),
            index.take(layer_name(layer, "attn_output.weight"),
                       {query_width, config.embedding_length}),
            index.take(layer_name(layer, "attn_q_norm.weight"), {config.key_length}),
            index.take(layer_name(layer, "attn_k_norm.weight"), {config.key_length}),
            index.take(layer_name(layer, "ffn_norm.weight"), {config.embedding_length}),
            index.take(layer_name(layer, "ffn_gate_inp.weight"),
                       {config.embedding_length, config.expert_count}),
            index.take(layer_name(layer, "ffn_gate_exps.weight"),
                       {config.embedding_length, config.expert_feed_forward_length,
                        config.expert_count}),
            index.take(layer_name(layer, "ffn_up_exps.weight"),
                       {config.embedding_length, config.expert_feed_forward_length,
                        config.expert_count}),
            index.take(layer_name(layer, "ffn_down_exps.weight"),
                       {config.expert_feed_forward_length, config.embedding_length,
                        config.expert_count}),
        });
    }

    expected.final_norm = index.take("output_norm.weight", {config.embedding_length});
    expected.output = nullptr;
    if (index.find_output() != nullptr) {
        expected.output = index.take(
            "output.weight", {config.embedding_length, config.vocab_size});
    }
    if (!index.empty()) {
        fail(ErrorCode::unexpected_tensor, index.first_remaining_name(),
             "unexpected tensor in the Qwen3 MoE tensor set");
    }
    expected.fp32_bytes = index.fp32_bytes();
    return expected;
}

} // namespace

Error::Error(ErrorCode code, std::string context, const std::string& message,
             std::optional<std::size_t> offset)
    : std::runtime_error(message + ": " + context +
                         (offset ? " at GGUF byte " + std::to_string(*offset) : "")),
      code_(code),
      context_(std::move(context)),
      offset_(offset) {}

CompactTensor::CompactTensor(std::shared_ptr<const std::byte> payload, const TensorDescriptor& tensor)
    : payload_(std::move(payload)), name_(tensor.name), type_(tensor.type),
      columns_(0), rows_(1), offset_(tensor.data_offset), row_bytes_(0),
      rank_(tensor.dimensions.size()) {
    // The compact layout keeps at most three axes: an expert stack along the
    // last axis is the widest case. gguf.cpp accepts up to four dimensions, so
    // reject wider descriptors before writing the fixed-size dimension array.
    // Valid load paths already refuse them through the exact-shape check; this
    // guard keeps the constructor safe for any future caller.
    if (rank_ > 3) {
        throw std::invalid_argument("Qwen3 tensor " + name_ + " has more than 3 dimensions");
    }
    for (std::size_t axis = 0; axis < rank_; ++axis) {
        dimensions_[axis] = static_cast<std::size_t>(tensor.dimensions[axis]);
    }
    columns_ = dimensions_[0];
    for (std::size_t axis = 1; axis < rank_; ++axis) {
        rows_ *= dimensions_[axis];
    }
    row_bytes_ = tensor.data_size / rows_;
}

std::size_t CompactTensor::block_elements() const noexcept {
    switch (type_) {
    case TensorType::q8_0: return quantization::q8_0_block_elements;
    case TensorType::q4_k: return quantization::q4_k_block_elements;
    case TensorType::q6_k: return quantization::q6_k_block_elements;
    default: return 1;
    }
}

std::span<const std::byte> CompactTensor::encoded_row(std::size_t row) const & {
    if (!payload_) throw std::logic_error("Empty compact Qwen3 tensor");
    if (row >= rows_) throw std::out_of_range("Qwen3 row outside " + name_);
    return {payload_.get() + row * row_bytes_, row_bytes_};
}

std::span<const std::byte> CompactTensor::encoded_payload() const & {
    if (!payload_) throw std::logic_error("Empty compact Qwen3 tensor");
    if (rows_ && row_bytes_ > std::numeric_limits<std::size_t>::max() / rows_) {
        throw std::overflow_error("Qwen3 payload size overflow for " + name_);
    }
    return {payload_.get(), rows_ * row_bytes_};
}

CompactTensor CompactTensor::expert(std::size_t index) const & {
    if (!payload_) throw std::logic_error("Empty compact Qwen3 tensor");
    if (rank_ != 3) throw std::logic_error("Qwen3 tensor is not an expert stack: " + name_);
    const auto count = dimensions_[2];
    if (index >= count) throw std::out_of_range("Qwen3 expert index outside " + name_);
    const auto expert_bytes = byte_size() / count;
    CompactTensor view(*this);
    view.payload_ = std::shared_ptr<const std::byte>(payload_, payload_.get() + index * expert_bytes);
    view.offset_ += index * expert_bytes;
    view.rows_ = dimensions_[1];
    view.rank_ = 2;
    view.dimensions_[2] = 0;
    return view;
}

void CompactTensor::decode(std::size_t row, std::size_t first, std::span<float> output) const {
    const auto data = encoded_row(row);
    const auto block = block_elements();
    if (first > columns_ || output.size() > columns_ - first) {
        throw std::out_of_range("Qwen3 column interval outside " + name_);
    }
    if (output.empty() || first % block || output.size() % block) {
        throw std::invalid_argument("Expected complete Qwen3 blocks for " + name_);
    }
    // The GGUF parser validated the entire row, including block divisibility.
    const auto stride = row_bytes_ / (columns_ / block);
    const auto begin = first / block * stride;
    const auto part = data.subspan(begin, output.size() / block * stride);
    decode_payload(type_, name_, offset_ + row * row_bytes_ + begin, part, output);
}

CompactWeights load_compact_weights(std::shared_ptr<const WeightMapping> mapping,
                                    std::size_t max_mapped_bytes) {
    if (!mapping || mapping.use_count() == 0) throw std::invalid_argument("Missing Qwen3 mapping owner");
    const auto bytes = mapping->bytes();
    if (bytes.size() > max_mapped_bytes) {
        fail(ErrorCode::memory_budget_exceeded, "mapped_bytes",
             "GGUF needs " + std::to_string(bytes.size()) +
             " mapped bytes, budget is " + std::to_string(max_mapped_bytes));
    }
    // Apply the same header ceiling and conservative first-parse allowance
    // as the runtime, including for sources provided outside GenerationSession.
    const auto prefix = bytes.first(std::min<std::size_t>(bytes.size(), 8ULL << 20));
#ifdef _WIN32
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    const auto allowance = (2ULL << 30) + 256ULL * prefix.size();
    if (!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys < allowance + bytes.size() ||
        memory.ullAvailPageFile < allowance) {
        fail(ErrorCode::memory_budget_exceeded, "mapped_bytes",
             "Insufficient RAM or commit for Qwen3 mapping, parser and 2 GiB reserve");
    }
#endif
    // Bound descriptor allocations before parsing the full mapped interval.
    // Dense Qwen3 has at most 36 blocks; qwen3moe has 48 blocks with twelve
    // tensors each. Both allow the optional output.weight tensor.
    const auto prefix_header = [&] {
        try {
            return gguf::parse_header(prefix);
        } catch (const gguf::ParseError& error) {
            if (error.code() == gguf::ErrorCode::truncated && bytes.size() > prefix.size()) {
                throw gguf::ParseError(error.code(), error.offset(),
                                       "Truncated GGUF metadata or compact header exceeds 8 MiB");
            }
            throw;
        }
    }();
    const auto is_moe_prefix = [&] {
        const auto iterator = std::find_if(
            prefix_header.metadata.begin(), prefix_header.metadata.end(), [](const auto& entry) {
                return entry.key == "general.architecture";
            });
        if (iterator == prefix_header.metadata.end()) return false;
        const auto* scalar = std::get_if<gguf::MetadataScalar>(&iterator->value);
        if (scalar == nullptr) return false;
        const auto* architecture = std::get_if<std::string>(scalar);
        return architecture != nullptr && *architecture == "qwen3moe";
    }();
    const auto limit = is_moe_prefix ? max_mapped_bytes
                                     : std::min<std::size_t>(max_mapped_bytes, 4ULL << 30);
    if (bytes.size() > limit) {
        fail(ErrorCode::memory_budget_exceeded, "mapped_bytes",
             "GGUF needs " + std::to_string(bytes.size()) +
             " mapped bytes, budget is " + std::to_string(limit));
    }
    const auto max_tensors = is_moe_prefix ? std::size_t{48 * 12 + 3}
                                           : std::size_t{36 * 11 + 3};
    if (prefix_header.tensor_count > max_tensors) {
        fail(ErrorCode::tensor_count_mismatch, "tensor_count",
             is_moe_prefix ? "Too many Qwen3 MoE tensors" : "Too many dense Qwen3 tensors");
    }
    const auto file = gguf::parse_file(bytes);
    // The checked intervals are non-overlapping subsets of the same mapping.
    std::size_t encoded = 0;
    for (const auto& tensor : file.tensors) encoded += tensor.data_size;

    const auto view = [&](const TensorDescriptor* t) {
        return CompactTensor(std::shared_ptr<const std::byte>(mapping, bytes.data() + t->data_offset), *t);
    };

    Config config;
    if (is_moe_prefix) {
        const auto expected = validate_moe_weights(file, config);
        CompactWeights result{config, view(expected.token_embedding), {}, {},
                              view(expected.final_norm), std::nullopt, bytes.size(), encoded,
                              expected.fp32_bytes};
        result.moe_layers.reserve(expected.layers.size());
        for (const auto& layer : expected.layers) {
            result.moe_layers.push_back({
                view(layer.attention_norm), view(layer.query), view(layer.key), view(layer.value),
                view(layer.attention_output), view(layer.query_norm), view(layer.key_norm),
                view(layer.ffn_norm), view(layer.ffn_gate_inp), view(layer.ffn_gate_exps),
                view(layer.ffn_up_exps), view(layer.ffn_down_exps)});
        }
        if (expected.output) result.output.emplace(view(expected.output));
        return result;
    }

    const auto expected = validate_weights(file, config);
    CompactWeights result{config, view(expected.token_embedding), {}, {},
                          view(expected.final_norm), std::nullopt, bytes.size(), encoded,
                          expected.fp32_bytes};
    result.layers.reserve(expected.layers.size());
    for (const auto& layer : expected.layers) {
        result.layers.push_back({
            view(layer.attention_norm), view(layer.query), view(layer.key), view(layer.value),
            view(layer.attention_output), view(layer.query_norm), view(layer.key_norm),
            view(layer.ffn_norm), view(layer.ffn_gate), view(layer.ffn_up), view(layer.ffn_down)});
    }
    if (expected.output) result.output.emplace(view(expected.output));
    return result;
}

Weights load_weights(std::span<const std::byte> bytes, std::size_t max_fp32_bytes) {
    const auto file = gguf::parse_file(bytes);

    Config config;
    const auto expected = validate_weights(file, config);
    check_budget(expected.fp32_bytes, max_fp32_bytes);

    Weights result{
        config,
        convert_tensor(bytes, *expected.token_embedding),
        {},
        convert_tensor(bytes, *expected.final_norm),
        std::nullopt,
        expected.fp32_bytes,
    };
    result.layers.reserve(expected.layers.size());
    for (const auto& layer : expected.layers) {
        result.layers.push_back(convert_layer(bytes, layer));
    }
    if (expected.output != nullptr) {
        result.output.emplace(convert_tensor(bytes, *expected.output));
    }
    return result;
}

} // namespace lion::qwen3
