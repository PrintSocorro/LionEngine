#include "lion/qwen3_weights.hpp"

#include "lion/gguf.hpp"
#include "lion/quantization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using lion::gguf::TensorType;
using lion::qwen3::CompactTensor;
using lion::qwen3::CompactWeights;
using lion::qwen3::Config;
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

void metadata_header(Bytes& bytes, std::string_view key, lion::gguf::MetadataType type) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(type));
}

void metadata_string(Bytes& bytes, std::string_view key, std::string_view value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::string);
    append_string(bytes, value);
}

void metadata_u32(Bytes& bytes, std::string_view key, std::uint32_t value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::uint32);
    append_u32(bytes, value);
}

void metadata_u64(Bytes& bytes, std::string_view key, std::uint64_t value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::uint64);
    append_u64(bytes, value);
}

void metadata_float(Bytes& bytes, std::string_view key, float value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::float32);
    append_u32(bytes, std::bit_cast<std::uint32_t>(value));
}

void metadata_bool(Bytes& bytes, std::string_view key, bool value) {
    metadata_header(bytes, key, lion::gguf::MetadataType::boolean);
    append_u8(bytes, value ? 1 : 0);
}

std::size_t element_count(const std::vector<std::uint64_t>& dimensions) {
    std::size_t count = 1;
    for (const auto dimension : dimensions) {
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    TensorType type{TensorType::float32};
    std::vector<float> float_values;
    Bytes packed;
    std::optional<std::uint32_t> encoded_type;
};

struct SyntheticMoeModel {
    std::string architecture = "qwen3moe";
    std::uint64_t context_length = 128;
    std::uint64_t embedding_length = 4;
    std::uint64_t block_count = 2;
    std::uint64_t feed_forward_length = 8;
    std::uint64_t expert_count = 128;
    std::uint64_t expert_used_count = 8;
    std::uint64_t expert_feed_forward_length = 8;
    std::uint64_t query_head_count = 2;
    std::uint64_t key_value_head_count = 1;
    std::uint64_t key_length = 4;
    std::uint64_t value_length = 4;
    std::uint64_t rope_dimension_count = 2;
    float rope_frequency_base = 1'000'000.0f;
    float rms_norm_epsilon = 1e-6f;
    std::uint32_t eos_token_id = 4;
    bool add_bos_token = false;
    bool include_output = false;
    bool include_rope_dimension = true;
    bool include_eos = true;
    bool include_bos = true;
    bool include_expert_count = true;
    std::vector<TensorSpec> tensors;
};

void add_f32_tensor(
    SyntheticMoeModel& model,
    std::string name,
    std::vector<std::uint64_t> dimensions) {
    TensorSpec tensor;
    tensor.name = std::move(name);
    tensor.dimensions = std::move(dimensions);
    tensor.type = TensorType::float32;
    const auto count = element_count(tensor.dimensions);
    tensor.float_values.resize(count);
    const auto seed = model.tensors.size() + 1;
    for (std::size_t index = 0; index < count; ++index) {
        tensor.float_values[index] =
            static_cast<float>(static_cast<int>((index + seed * 7) % 37) - 18) * 0.25f;
    }
    model.tensors.push_back(std::move(tensor));
}

void pack_quantized_blocks(TensorSpec& tensor, TensorType type, std::size_t seed) {
    tensor.type = type;
    tensor.float_values.clear();
    tensor.packed.clear();
    const auto count = element_count(tensor.dimensions);
    const std::size_t block_elements = type == TensorType::q8_0 ? 32 : 256;
    const std::size_t block_bytes = type == TensorType::q8_0 ? 34
                                   : type == TensorType::q4_k ? 144
                                                              : 210;
    if (count % block_elements != 0) {
        throw TestFailure("quantized synthetic tensor shape is not block aligned");
    }
    const auto blocks = count / block_elements;
    tensor.packed.reserve(blocks * block_bytes);
    for (std::size_t block = 0; block < blocks; ++block) {
        const auto base = tensor.packed.size();
        tensor.packed.resize(base + block_bytes);
        for (std::size_t index = 0; index < block_bytes; ++index) {
            tensor.packed[base + index] = static_cast<std::byte>(
                (block * 131 + index * 17 + seed * 29) & 0xff);
        }
        if (type == TensorType::q8_0) {
            tensor.packed[base] = std::byte{0x00};
            tensor.packed[base + 1] = std::byte{0x3c};
        } else if (type == TensorType::q4_k) {
            tensor.packed[base] = std::byte{0x00};
            tensor.packed[base + 1] = std::byte{0x3c};
            tensor.packed[base + 2] = std::byte{0x00};
            tensor.packed[base + 3] = std::byte{0x00};
        } else {
            tensor.packed[base + block_bytes - 2] = std::byte{0x00};
            tensor.packed[base + block_bytes - 1] = std::byte{0x3c};
        }
    }
}

void add_quantized_tensor(
    SyntheticMoeModel& model,
    std::string name,
    std::vector<std::uint64_t> dimensions,
    TensorType type) {
    TensorSpec tensor;
    tensor.name = std::move(name);
    tensor.dimensions = std::move(dimensions);
    pack_quantized_blocks(tensor, type, model.tensors.size() + 1);
    model.tensors.push_back(std::move(tensor));
}

SyntheticMoeModel make_small_moe(std::uint64_t blocks = 2, bool include_output = false) {
    SyntheticMoeModel model;
    model.block_count = blocks;
    model.include_output = include_output;
    constexpr std::uint64_t embedding = 4;
    constexpr std::uint64_t vocab = 5;
    constexpr std::uint64_t experts = 128;
    constexpr std::uint64_t expert_ffn = 8;
    constexpr std::uint64_t query_width = 8;
    constexpr std::uint64_t key_width = 4;
    add_f32_tensor(model, "token_embd.weight", {embedding, vocab});
    for (std::uint64_t layer = 0; layer < blocks; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        add_f32_tensor(model, prefix + "attn_norm.weight", {embedding});
        add_f32_tensor(model, prefix + "attn_q.weight", {embedding, query_width});
        add_f32_tensor(model, prefix + "attn_k.weight", {embedding, key_width});
        add_f32_tensor(model, prefix + "attn_v.weight", {embedding, key_width});
        add_f32_tensor(model, prefix + "attn_output.weight", {query_width, embedding});
        add_f32_tensor(model, prefix + "attn_q_norm.weight", {model.key_length});
        add_f32_tensor(model, prefix + "attn_k_norm.weight", {model.key_length});
        add_f32_tensor(model, prefix + "ffn_norm.weight", {embedding});
        add_f32_tensor(model, prefix + "ffn_gate_inp.weight", {embedding, experts});
        add_f32_tensor(model, prefix + "ffn_gate_exps.weight",
                       {embedding, expert_ffn, experts});
        add_f32_tensor(model, prefix + "ffn_up_exps.weight",
                       {embedding, expert_ffn, experts});
        add_f32_tensor(model, prefix + "ffn_down_exps.weight",
                       {expert_ffn, embedding, experts});
    }
    add_f32_tensor(model, "output_norm.weight", {embedding});
    if (include_output) {
        add_f32_tensor(model, "output.weight", {embedding, vocab});
    }
    return model;
}

SyntheticMoeModel make_quantized_moe(std::uint64_t blocks = 2, bool include_output = false) {
    SyntheticMoeModel model;
    model.block_count = blocks;
    model.embedding_length = 512;
    model.feed_forward_length = 8;
    model.expert_count = 128;
    model.expert_used_count = 8;
    model.expert_feed_forward_length = 256;
    model.query_head_count = 2;
    model.key_value_head_count = 1;
    model.key_length = 256;
    model.value_length = 256;
    model.rope_dimension_count = 256;
    model.include_output = include_output;
    constexpr std::uint64_t embedding = 512;
    constexpr std::uint64_t vocab = 5;
    constexpr std::uint64_t experts = 128;
    constexpr std::uint64_t expert_ffn = 256;
    add_quantized_tensor(model, "token_embd.weight", {embedding, vocab}, TensorType::q4_k);
    for (std::uint64_t layer = 0; layer < blocks; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        add_f32_tensor(model, prefix + "attn_norm.weight", {embedding});
        add_quantized_tensor(model, prefix + "attn_q.weight",
                             {embedding, embedding}, TensorType::q4_k);
        add_quantized_tensor(model, prefix + "attn_k.weight",
                             {embedding, 256}, TensorType::q8_0);
        add_quantized_tensor(model, prefix + "attn_v.weight",
                             {embedding, 256}, TensorType::q6_k);
        add_quantized_tensor(model, prefix + "attn_output.weight",
                             {embedding, embedding}, TensorType::q4_k);
        add_f32_tensor(model, prefix + "attn_q_norm.weight", {model.key_length});
        add_f32_tensor(model, prefix + "attn_k_norm.weight", {model.key_length});
        add_f32_tensor(model, prefix + "ffn_norm.weight", {embedding});
        add_f32_tensor(model, prefix + "ffn_gate_inp.weight", {embedding, experts});
        add_quantized_tensor(model, prefix + "ffn_gate_exps.weight",
                             {embedding, expert_ffn, experts}, TensorType::q4_k);
        add_quantized_tensor(model, prefix + "ffn_up_exps.weight",
                             {embedding, expert_ffn, experts}, TensorType::q4_k);
        add_quantized_tensor(model, prefix + "ffn_down_exps.weight",
                             {expert_ffn, embedding, experts},
                             layer == 0 ? TensorType::q6_k : TensorType::q4_k);
    }
    add_f32_tensor(model, "output_norm.weight", {embedding});
    if (include_output) {
        add_quantized_tensor(model, "output.weight", {embedding, vocab}, TensorType::q6_k);
    }
    return model;
}

std::size_t align32(std::size_t value) {
    return value + (32 - value % 32) % 32;
}

std::size_t payload_size(const TensorSpec& tensor) {
    if (!tensor.packed.empty()) {
        return tensor.packed.size();
    }
    const auto count = element_count(tensor.dimensions);
    if (tensor.type == TensorType::float32) {
        return count * sizeof(float);
    }
    if (tensor.type == TensorType::float16) {
        return count * 2;
    }
    throw TestFailure("unsupported synthetic payload type");
}

Bytes build_gguf(const SyntheticMoeModel& model) {
    Bytes bytes;
    const std::uint64_t metadata_count = 14 +
        (model.include_expert_count ? 1 : 0) +
        (model.include_rope_dimension ? 1 : 0) +
        (model.include_eos ? 1 : 0) +
        (model.include_bos ? 1 : 0);
    append_u32(bytes, 0x4655'4747);
    append_u32(bytes, 3);
    append_u64(bytes, model.tensors.size());
    append_u64(bytes, metadata_count);

    metadata_string(bytes, "general.architecture", model.architecture);
    metadata_u32(bytes, "general.alignment", 32);
    metadata_u64(bytes, "qwen3moe.context_length", model.context_length);
    metadata_u64(bytes, "qwen3moe.embedding_length", model.embedding_length);
    metadata_u64(bytes, "qwen3moe.block_count", model.block_count);
    metadata_u64(bytes, "qwen3moe.feed_forward_length", model.feed_forward_length);
    if (model.include_expert_count) {
        metadata_u64(bytes, "qwen3moe.expert_count", model.expert_count);
    }
    metadata_u64(bytes, "qwen3moe.expert_used_count", model.expert_used_count);
    metadata_u64(bytes, "qwen3moe.expert_feed_forward_length",
                 model.expert_feed_forward_length);
    metadata_u64(bytes, "qwen3moe.attention.head_count", model.query_head_count);
    metadata_u64(bytes, "qwen3moe.attention.head_count_kv", model.key_value_head_count);
    metadata_u32(bytes, "qwen3moe.attention.key_length",
                 static_cast<std::uint32_t>(model.key_length));
    metadata_u32(bytes, "qwen3moe.attention.value_length",
                 static_cast<std::uint32_t>(model.value_length));
    if (model.include_rope_dimension) {
        metadata_u64(bytes, "qwen3moe.rope.dimension_count", model.rope_dimension_count);
    }
    metadata_float(bytes, "qwen3moe.rope.freq_base", model.rope_frequency_base);
    metadata_float(bytes, "qwen3moe.attention.layer_norm_rms_epsilon", model.rms_norm_epsilon);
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
        next_offset += payload_size(tensor);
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
            throw TestFailure("missing packed bytes for quantized synthetic tensor");
        }
    }
    return bytes;
}

const TensorSpec& tensor_named(const SyntheticMoeModel& model, std::string_view name) {
    for (const auto& tensor : model.tensors) {
        if (tensor.name == name) {
            return tensor;
        }
    }
    throw TestFailure("synthetic tensor not found: " + std::string(name));
}

TensorSpec& tensor_named(SyntheticMoeModel& model, std::string_view name) {
    for (auto& tensor : model.tensors) {
        if (tensor.name == name) {
            return tensor;
        }
    }
    throw TestFailure("synthetic tensor not found: " + std::string(name));
}

void set_f32_shape(SyntheticMoeModel& model, std::string_view name,
                   std::vector<std::uint64_t> dimensions) {
    auto& tensor = tensor_named(model, name);
    if (tensor.type != TensorType::float32) {
        throw TestFailure("shape mutation helper expects an F32 tensor");
    }
    tensor.dimensions = std::move(dimensions);
    tensor.float_values.resize(element_count(tensor.dimensions));
}

class FixtureMapping final : public lion::qwen3::WeightMapping {
public:
    explicit FixtureMapping(Bytes data) : bytes_(std::move(data)) {}
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept override {
        return bytes_;
    }

private:
    Bytes bytes_;
};

template<class Exception, class Operation>
void rejects(Operation operation) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw TestFailure("expected exception was not thrown");
}

CompactWeights load_compact(const SyntheticMoeModel& model) {
    const auto bytes = build_gguf(model);
    const auto owner = std::make_shared<FixtureMapping>(bytes);
    return lion::qwen3::load_compact_weights(owner, owner->bytes().size());
}

void expect_moe_error(const SyntheticMoeModel& model,
                      lion::qwen3::ErrorCode expected,
                      std::string_view context) {
    const auto bytes = build_gguf(model);
    const auto owner = std::make_shared<FixtureMapping>(bytes);
    try {
        (void)lion::qwen3::load_compact_weights(owner, owner->bytes().size());
    } catch (const lion::qwen3::Error& error) {
        check(error.code() == expected, "wrong compact MoE error code");
        check(error.context() == context, "wrong compact MoE error context");
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string("wrong exception for compact MoE: ") + error.what());
    }
    throw TestFailure("compact MoE invalid input was accepted");
}

void expect_parse_error(const Bytes& bytes,
                        lion::gguf::ErrorCode expected) {
    const auto owner = std::make_shared<FixtureMapping>(bytes);
    try {
        (void)lion::qwen3::load_compact_weights(owner, owner->bytes().size());
    } catch (const lion::gguf::ParseError& error) {
        check(error.code() == expected, "wrong GGUF parse error code");
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string("wrong exception for GGUF layout: ") + error.what());
    }
    throw TestFailure("invalid GGUF layout was accepted");
}

std::size_t read_u64_at(const Bytes& bytes, std::size_t offset) {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return static_cast<std::size_t>(value);
}

std::uint32_t read_u32_at(const Bytes& bytes, std::size_t offset) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

void write_u64_at(Bytes& bytes, std::size_t offset, std::uint64_t value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

std::size_t descriptor_offset_field(
    const Bytes& bytes, const lion::gguf::File& file, std::size_t tensor_index) {
    std::size_t position = file.header.tensor_descriptors_offset;
    for (std::size_t index = 0; index <= tensor_index; ++index) {
        const auto name_length = read_u64_at(bytes, position);
        position += sizeof(std::uint64_t) + static_cast<std::size_t>(name_length);
        const auto rank = read_u32_at(bytes, position);
        position += sizeof(std::uint32_t) + static_cast<std::size_t>(rank) * sizeof(std::uint64_t);
        position += sizeof(std::uint32_t); // tensor type
        if (index == tensor_index) {
            return position;
        }
        position += sizeof(std::uint64_t); // relative offset
    }
    throw TestFailure("descriptor index out of range");
}

void check_expert_view(
    const CompactTensor& stack,
    std::size_t index,
    const TensorSpec& model_tensor,
    std::size_t tensor_ordinal) {
    const auto count = stack.expert_count();
    check(stack.rank() == 3 && count == model_tensor.dimensions[2], "expert stack rank/count");
    const auto& dims = model_tensor.dimensions;
    check(stack.columns() == dims[0], "expert stack first axis");
    check(stack.rows() == dims[1] * dims[2], "expert stack rows flatten outer axes");
    check(stack.shape().size() == 3 && stack.shape()[0] == dims[0] &&
              stack.shape()[1] == dims[1] && stack.shape()[2] == dims[2],
          "expert stack shape");
    const auto expert_bytes = stack.byte_size() / count;
    const auto base_payload = stack.encoded_payload();
    const auto view = stack.expert(index);
    check(view.rank() == 2 && view.expert_count() == 0, "expert view is rank two");
    check(view.shape().size() == 2 && view.shape()[0] == dims[0] &&
              view.shape()[1] == dims[1],
          "expert view shape");
    check(view.columns() == dims[0] && view.rows() == dims[1], "expert view matrix shape");
    check(view.type() == stack.type() && view.block_elements() == stack.block_elements(),
          "expert view type/block");
    check(view.offset() == stack.offset() + index * expert_bytes, "expert view absolute offset");
    check(view.byte_size() == expert_bytes, "expert view encoded byte size");
    const auto view_payload = view.encoded_payload();
    check(view_payload.data() == base_payload.data() + index * expert_bytes &&
              view_payload.size() == expert_bytes,
          "expert view zero-copy alias");
    check(view.encoded_row(0).data() == view_payload.data() &&
              view.encoded_row(view.rows() - 1).data() + view.encoded_row(view.rows() - 1).size() ==
                  view_payload.data() + view_payload.size(),
          "expert view rows span the slice");
    (void)tensor_ordinal;
}

void moe_full_f32_layout() {
    using namespace lion::qwen3;
    for (const bool explicit_output : {false, true}) {
        const auto model = make_small_moe(48, explicit_output);
        const auto bytes = build_gguf(model);
        const auto owner = std::make_shared<FixtureMapping>(bytes);
        const auto compact = load_compact_weights(owner, bytes.size());
        check(compact.is_moe() && compact.config.architecture == Architecture::qwen3moe,
              "MoE architecture flag");
        check(compact.config.context_length == 128 && compact.config.embedding_length == 4 &&
                  compact.config.block_count == 48 && compact.config.feed_forward_length == 8 &&
                  compact.config.expert_count == 128 && compact.config.expert_used_count == 8 &&
                  compact.config.expert_feed_forward_length == 8 &&
                  compact.config.query_head_count == 2 &&
                  compact.config.key_value_head_count == 1 &&
                  compact.config.key_length == 4 && compact.config.value_length == 4 &&
                  compact.config.rope_dimension_count == 2 && compact.config.vocab_size == 5 &&
                  compact.config.eos_token_id == 4 && !compact.config.add_bos_token,
              "MoE configuration values");
        check(compact.layers.empty(), "MoE compact has no dense layers");
        check(compact.moe_layers.size() == 48, "MoE compact block count");
        check(compact.has_explicit_output() == explicit_output, "MoE explicit output presence");
        check((&compact.output_weight() == &compact.token_embedding) == !explicit_output,
              "MoE output fallback alias");

        std::size_t expected_fp32 = 0;
        std::size_t expected_encoded = 0;
        for (const auto& tensor : model.tensors) {
            expected_fp32 += element_count(tensor.dimensions) * sizeof(float);
            expected_encoded += payload_size(tensor);
        }
        check(compact.fp32_bytes == expected_fp32, "MoE fp32 equivalent bytes");
        check(compact.encoded_bytes == expected_encoded && compact.mapped_bytes == bytes.size(),
              "MoE encoded/mapped bytes");

        const auto token = compact.token_embedding;
        check(token.rank() == 2 && token.shape()[0] == 4 && token.shape()[1] == 5,
              "MoE token embedding shape");
        check(token.expert_count() == 0, "dense token embedding has no experts");
        rejects<std::logic_error>([&] { (void)token.expert(0); });

        const auto& layer = compact.moe_layers[0];
        const auto router = layer.ffn_gate_inp;
        const auto& router_tensor = tensor_named(model, "blk.0.ffn_gate_inp.weight");
        check(router.rank() == 2 && router.columns() == 4 && router.rows() == 128 &&
                  router.shape()[0] == 4 && router.shape()[1] == 128,
              "router shape [embedding, expert_count]");
        std::vector<float> router_row(4);
        for (std::size_t row : {std::size_t{0}, std::size_t{63}, std::size_t{127}}) {
            router.decode(row, 0, router_row);
            check(std::memcmp(router_row.data(),
                              router_tensor.float_values.data() + row * 4,
                              router_row.size() * sizeof(float)) == 0,
                  "router row values from F32 slice");
        }
        rejects<std::logic_error>([&] { (void)router.expert(0); });

        for (std::size_t layer_index = 0; layer_index < compact.moe_layers.size();
             ++layer_index) {
            const auto& moe = compact.moe_layers[layer_index];
            const auto prefix = "blk." + std::to_string(layer_index) + ".";
            const std::array<std::pair<const CompactTensor*, std::string>, 4> stacks{{
                {&moe.ffn_gate_exps, prefix + "ffn_gate_exps.weight"},
                {&moe.ffn_up_exps, prefix + "ffn_up_exps.weight"},
                {&moe.ffn_down_exps, prefix + "ffn_down_exps.weight"},
                {&moe.ffn_gate_inp, prefix + "ffn_gate_inp.weight"},
            }};
            for (std::size_t stack_index = 0; stack_index < stacks.size(); ++stack_index) {
                const auto& stack = *stacks[stack_index].first;
                const auto& spec = tensor_named(model, stacks[stack_index].second);
                if (stack_index < 3) {
                    check_expert_view(stack, 0, spec, stack_index);
                    check_expert_view(stack, 127, spec, stack_index);
                    rejects<std::out_of_range>([&] { (void)stack.expert(128); });
                    rejects<std::out_of_range>([&] { (void)stack.expert(SIZE_MAX); });
                    const auto view = stack.expert(127);
                    rejects<std::logic_error>([&] { (void)view.expert(0); });
                } else {
                    check(stack.rank() == 2 && stack.expert_count() == 0,
                          "router is dense rank two");
                }
                const auto payload = stack.encoded_payload();
                check(payload.data() == owner->bytes().data() + stack.offset() &&
                          payload.size() == stack.byte_size(),
                      "stack payload aliases mapped bytes");
            }

            for (const auto& [stack_ptr, name] : stacks) {
                if (&*stack_ptr == &moe.ffn_gate_inp) continue;
                const auto& stack = *stack_ptr;
                const auto& spec = tensor_named(model, name);
                std::vector<float> values(spec.dimensions[0]);
                for (const std::size_t expert_index : {std::size_t{0}, std::size_t{127}}) {
                    const auto view = stack.expert(expert_index);
                    for (const std::size_t row : {std::size_t{0}, spec.dimensions[1] - 1}) {
                        view.decode(row, 0, values);
                        const auto linear = expert_index * spec.dimensions[1] * spec.dimensions[0] +
                                            row * spec.dimensions[0];
                        check(std::memcmp(values.data(), spec.float_values.data() + linear,
                                          values.size() * sizeof(float)) == 0,
                              "expert slice F32 values");
                    }
                }
            }
        }

        const auto stack = compact.moe_layers[47].ffn_down_exps;
        rejects<std::out_of_range>([&] { (void)stack.expert(128); });
        auto clone = stack;
        const auto moved = std::move(clone);
        rejects<std::logic_error>([&] { (void)clone.encoded_payload(); });
        rejects<std::logic_error>([&] { (void)clone.expert(0); });
        check(moved.encoded_payload().size() == moved.byte_size() &&
                  moved.encoded_payload().data() == owner->bytes().data() + moved.offset(),
              "moved expert stack retains mapping");
    }
}

void moe_quantized_experts_zero_copy() {
    using namespace lion::qwen3;
    const auto model = make_quantized_moe(2, false);
    const auto bytes = build_gguf(model);
    const auto owner = std::make_shared<FixtureMapping>(bytes);
    const auto compact = load_compact_weights(owner, bytes.size());
    check(compact.moe_layers.size() == 2 && compact.is_moe(), "quantized MoE layout");
    check(compact.config.embedding_length == 512 &&
              compact.config.expert_feed_forward_length == 256 &&
              compact.config.expert_count == 128,
          "quantized MoE config");

    const auto& layer0 = compact.moe_layers[0];
    check(layer0.query.type() == TensorType::q4_k &&
              layer0.key.type() == TensorType::q8_0 &&
              layer0.value.type() == TensorType::q6_k,
          "per-descriptor attention types");
    check(layer0.ffn_gate_exps.type() == TensorType::q4_k &&
              layer0.ffn_up_exps.type() == TensorType::q4_k &&
              layer0.ffn_down_exps.type() == TensorType::q6_k,
          "layer 0 expert types");
    check(compact.moe_layers[1].ffn_down_exps.type() == TensorType::q4_k,
          "layer 1 Q4_K down stack");

    for (const std::size_t layer_index : {std::size_t{0}, std::size_t{1}}) {
        const auto& layer = compact.moe_layers[layer_index];
        const auto prefix = "blk." + std::to_string(layer_index) + ".";
        for (const auto& [stack_ptr, name] : std::array<std::pair<const CompactTensor*, std::string>, 3>{{
                 {&layer.ffn_gate_exps, prefix + "ffn_gate_exps.weight"},
                 {&layer.ffn_up_exps, prefix + "ffn_up_exps.weight"},
                 {&layer.ffn_down_exps, prefix + "ffn_down_exps.weight"},
             }}) {
            const auto& spec = tensor_named(model, name);
            check_expert_view(*stack_ptr, 0, spec, 0);
            check_expert_view(*stack_ptr, 127, spec, 127);
        }
    }

    const auto& gate = layer0.ffn_gate_exps;
    const auto gate_payload = gate.encoded_payload();
    const auto gate_bytes = gate.byte_size() / 128;
    check(gate.rank() == 3 && gate.columns() == 512 && gate.rows() == 256 * 128 &&
              gate.expert_count() == 128 && gate.byte_size() == 9'437'184 &&
              gate.block_elements() == 256,
          "Q4_K gate stack geometry");
    check(gate_payload.data() == owner->bytes().data() + gate.offset(),
          "Q4_K stack aliases mapping");
    const auto gate0 = gate.expert(0);
    const auto gate127 = gate.expert(127);
    check(gate127.offset() == gate.offset() + 127 * gate_bytes &&
              gate127.encoded_payload().data() == gate_payload.data() + 127 * gate_bytes &&
              gate127.encoded_payload().size() == gate_bytes,
          "gate expert 127 slice offset and pointer");

    const auto& down = layer0.ffn_down_exps;
    const auto down_payload = down.encoded_payload();
    const auto down_bytes = down.byte_size() / 128;
    check(down.rank() == 3 && down.columns() == 256 && down.rows() == 512 * 128 &&
              down.expert_count() == 128 && down.byte_size() == 13'762'560 &&
              down.block_elements() == 256,
          "Q6_K down stack geometry");
    check(down_payload.data() == owner->bytes().data() + down.offset(),
          "Q6_K stack aliases mapping");
    const auto down0 = down.expert(0);
    const auto down127 = down.expert(127);
    check(down127.offset() == down.offset() + 127 * down_bytes &&
              down127.encoded_payload().data() == down_payload.data() + 127 * down_bytes,
          "down expert 127 slice offset and pointer");

    // Re-run the decoder independently over each slice row and compare bits.
    for (const auto& [stack_ptr, expert_index] : std::array{
             std::pair{&gate, std::size_t{0}}, std::pair{&gate, std::size_t{127}},
             std::pair{&down, std::size_t{0}}, std::pair{&down, std::size_t{127}}}) {
        const auto view = stack_ptr->expert(expert_index);
        const auto columns = view.columns();
        const auto row = view.rows() - 1;
        std::vector<float> decoded(columns);
        view.decode(row, 0, decoded);
        std::vector<float> reference(columns);
        const auto encoded_row = view.encoded_row(row);
        const auto written = view.type() == TensorType::q4_k
            ? lion::quantization::dequantize_q4_k(encoded_row, reference)
            : lion::quantization::dequantize_q6_k(encoded_row, reference);
        check(written == columns, "reference decoder count");
        check(std::memcmp(decoded.data(), reference.data(),
                          decoded.size() * sizeof(float)) == 0,
              "expert slice decode matches direct decoder");
        if (view.type() == TensorType::q4_k && columns == 512) {
            std::vector<float> tail(256);
            view.decode(row, 256, tail);
            std::vector<float> tail_ref(256);
            (void)lion::quantization::dequantize_q4_k(encoded_row.subspan(144, 144), tail_ref);
            check(std::memcmp(tail.data(), tail_ref.data(),
                              tail.size() * sizeof(float)) == 0,
                  "expert slice partial block interval");
        }
    }

    // Router is an ordinary F32 [512, 128] compact tensor, read one expert row.
    const auto& router = layer0.ffn_gate_inp;
    const auto& router_spec = tensor_named(model, "blk.0.ffn_gate_inp.weight");
    std::vector<float> router_values(512);
    router.decode(127, 0, router_values);
    check(std::memcmp(router_values.data(), router_spec.float_values.data() + 127 * 512,
                      router_values.size() * sizeof(float)) == 0,
          "F32 router slice row 127");

    // Corruption inside expert 127's scale must only affect that expert's view.
    const auto down_descriptor = [&] {
        const auto file = lion::gguf::parse_file(bytes);
        const auto iterator = std::find_if(file.tensors.begin(), file.tensors.end(),
            [](const auto& tensor) { return tensor.name == "blk.0.ffn_down_exps.weight"; });
        if (iterator == file.tensors.end()) throw TestFailure("Q6_K down descriptor missing");
        return *iterator;
    }();
    Bytes corrupt = bytes;
    const auto corrupt_position = down127.offset() + 209;
    corrupt.at(corrupt_position) = std::byte{0x7c};
    const auto corrupt_owner = std::make_shared<FixtureMapping>(corrupt);
    const auto corrupt_weights = load_compact_weights(corrupt_owner, corrupt.size());
    const auto corrupt_down = corrupt_weights.moe_layers[0].ffn_down_exps;
    const auto bad_expert = corrupt_down.expert(127);
    std::vector<float> untouched(256, 42.0f);
    try {
        bad_expert.decode(0, 0, untouched);
        throw TestFailure("non-finite expert scale was accepted");
    } catch (const Error& error) {
        check(error.code() == ErrorCode::invalid_scale &&
                  error.context() == down_descriptor.name &&
                  error.offset() == down_descriptor.data_offset + 127 * down_bytes + 208,
              "expert slice scale diagnostic offset");
        check(std::all_of(untouched.begin(), untouched.end(),
                          [](float value) { return value == 42.0f; }),
              "failed expert decode left output untouched");
    }
    const auto good_expert = corrupt_down.expert(0);
    std::vector<float> good_values(256);
    good_expert.decode(0, 0, good_values);
    std::vector<float> good_reference(256);
    (void)lion::quantization::dequantize_q6_k(good_expert.encoded_row(0), good_reference);
    check(std::memcmp(good_values.data(), good_reference.data(),
                      good_values.size() * sizeof(float)) == 0,
          "uncorrupted expert remains readable");

    // Lifetime of an extracted expert view keeps the complete mapping alive.
    std::weak_ptr<const WeightMapping> weak;
    const auto expected_offset = down127.offset();
    const std::byte* expected_pointer = nullptr;
    CompactTensor retained = [&] {
        const auto local_owner = std::make_shared<FixtureMapping>(bytes);
        weak = local_owner;
        const auto local = load_compact_weights(local_owner, local_owner->bytes().size());
        const auto local_down = local.moe_layers[0].ffn_down_exps;
        expected_pointer = local_down.encoded_payload().data() + 127 * down_bytes;
        return local_down.expert(127);
    }();
    check(!weak.expired(), "retained expert view keeps mapping owner");
    check(retained.offset() == expected_offset &&
              retained.encoded_payload().data() == expected_pointer &&
              retained.encoded_payload().size() == down_bytes,
          "retained expert view still aliases mapping bytes");
    {
        const auto copy = retained;
        check(copy.encoded_payload().data() == expected_pointer, "copied expert view aliases");
    }
    retained = load_compact(model).moe_layers[0].ffn_down_exps.expert(0);
    check(weak.expired(), "releasing retained view releases previous mapping");
}

void moe_validation_errors() {
    using namespace lion::qwen3;
    // Missing and unexpected names, including dense FFN names in a MoE file.
    auto missing = make_small_moe();
    missing.tensors.erase(std::remove_if(missing.tensors.begin(), missing.tensors.end(),
        [](const auto& tensor) { return tensor.name == "blk.0.ffn_gate_exps.weight"; }),
        missing.tensors.end());
    expect_moe_error(missing, ErrorCode::missing_tensor, "blk.0.ffn_gate_exps.weight");

    auto extra = make_small_moe();
    add_f32_tensor(extra, "blk.0.ffn_gate.weight", {4, 8});
    expect_moe_error(extra, ErrorCode::unexpected_tensor, "blk.0.ffn_gate.weight");

    auto dense_name = make_small_moe();
    tensor_named(dense_name, "blk.0.ffn_gate_exps.weight").name = "blk.0.ffn_gate.weight";
    expect_moe_error(dense_name, ErrorCode::missing_tensor, "blk.0.ffn_gate_exps.weight");

    // Reversed and wrong-rank shapes must fail validation, not be transposed.
    auto reversed_gate = make_small_moe();
    set_f32_shape(reversed_gate, "blk.0.ffn_gate_exps.weight", {8, 4, 128});
    expect_moe_error(reversed_gate, ErrorCode::invalid_tensor_shape,
                     "blk.0.ffn_gate_exps.weight");

    auto reversed_down = make_small_moe();
    set_f32_shape(reversed_down, "blk.0.ffn_down_exps.weight", {4, 8, 128});
    expect_moe_error(reversed_down, ErrorCode::invalid_tensor_shape,
                     "blk.0.ffn_down_exps.weight");

    auto rank_router = make_small_moe();
    set_f32_shape(rank_router, "blk.0.ffn_gate_inp.weight", {4, 128, 1});
    expect_moe_error(rank_router, ErrorCode::invalid_tensor_shape,
                     "blk.0.ffn_gate_inp.weight");

    // gguf.cpp accepts up to four dimensions; the compact layout stores three.
    auto rank_four = make_small_moe();
    set_f32_shape(rank_four, "blk.0.ffn_gate_exps.weight", {4, 8, 128, 2});
    expect_moe_error(rank_four, ErrorCode::invalid_tensor_shape,
                     "blk.0.ffn_gate_exps.weight");

    auto wrong_expert_axis = make_small_moe();
    set_f32_shape(wrong_expert_axis, "blk.1.ffn_up_exps.weight", {4, 128, 8});
    expect_moe_error(wrong_expert_axis, ErrorCode::invalid_tensor_shape,
                     "blk.1.ffn_up_exps.weight");

    auto wrong_token = make_small_moe();
    set_f32_shape(wrong_token, "token_embd.weight", {4});
    expect_moe_error(wrong_token, ErrorCode::invalid_tensor_shape, "token_embd.weight");

    // Architecture, metadata and configuration validation.
    auto other_arch = make_small_moe();
    other_arch.architecture = "other";
    expect_moe_error(other_arch, ErrorCode::invalid_architecture, "other");

    auto missing_expert_metadata = make_small_moe();
    missing_expert_metadata.include_expert_count = false;
    expect_moe_error(missing_expert_metadata, ErrorCode::missing_metadata,
                     "qwen3moe.expert_count");

    auto missing_eos = make_small_moe();
    missing_eos.include_eos = false;
    expect_moe_error(missing_eos, ErrorCode::missing_metadata,
                     "tokenizer.ggml.eos_token_id");

    auto too_many_used = make_small_moe();
    too_many_used.expert_used_count = 129;
    expect_moe_error(too_many_used, ErrorCode::invalid_configuration,
                     "qwen3moe.expert_used_count");

    auto zero_experts = make_small_moe();
    zero_experts.expert_count = 0;
    expect_moe_error(zero_experts, ErrorCode::invalid_configuration, "qwen3moe");

    auto bad_heads = make_small_moe();
    bad_heads.query_head_count = 3;
    bad_heads.key_value_head_count = 2;
    expect_moe_error(bad_heads, ErrorCode::invalid_configuration,
                     "qwen3moe.attention.head_count_kv");

    auto bad_value = make_small_moe();
    bad_value.value_length = 3;
    expect_moe_error(bad_value, ErrorCode::invalid_configuration,
                     "qwen3moe.attention.value_length");

    auto odd_rope = make_small_moe();
    odd_rope.rope_dimension_count = 3;
    expect_moe_error(odd_rope, ErrorCode::invalid_configuration,
                     "qwen3moe.rope.dimension_count");

    auto bad_frequency = make_small_moe();
    bad_frequency.rope_frequency_base = std::numeric_limits<float>::infinity();
    expect_moe_error(bad_frequency, ErrorCode::invalid_configuration, "qwen3moe");

    auto overflow_heads = make_small_moe();
    overflow_heads.query_head_count = std::numeric_limits<std::uint64_t>::max();
    overflow_heads.key_value_head_count = 1;
    expect_moe_error(overflow_heads, ErrorCode::arithmetic_overflow,
                     "qwen3moe.attention.key_length");

    auto bad_eos = make_small_moe();
    bad_eos.eos_token_id = 5;
    expect_moe_error(bad_eos, ErrorCode::invalid_configuration,
                     "tokenizer.ggml.eos_token_id");

    // Dense materialization remains explicitly dense-only.
    const auto moe_bytes = build_gguf(make_small_moe());
    try {
        (void)load_weights(moe_bytes);
        throw TestFailure("dense load_weights accepted qwen3moe");
    } catch (const Error& error) {
        check(error.code() == ErrorCode::invalid_architecture &&
                  error.context() == "qwen3moe",
              "dense loader rejects qwen3moe architecture");
    }

    // Unsupported GGUF types keep propagating as GGUF parser errors.
    for (const std::uint32_t unsupported : {std::uint32_t{2}, std::uint32_t{15}}) {
        auto model = make_small_moe();
        model.tensors[0].encoded_type = unsupported;
        expect_parse_error(build_gguf(model), lion::gguf::ErrorCode::unsupported_tensor_type);
    }

    // Offset alignment, bounds, overlap, overflow and truncation.
    auto valid = build_gguf(make_small_moe());
    const auto file = lion::gguf::parse_file(valid);
    const auto stack_index = [&] {
        for (std::size_t index = 0; index < file.tensors.size(); ++index) {
            if (file.tensors[index].name == "blk.0.ffn_gate_exps.weight") return index;
        }
        throw TestFailure("gate stack descriptor missing");
    }();
    const auto stack_field = descriptor_offset_field(valid, file, stack_index);

    auto misaligned = valid;
    write_u64_at(misaligned, stack_field, read_u64_at(valid, stack_field) + 1);
    expect_parse_error(misaligned, lion::gguf::ErrorCode::misaligned_tensor_offset);

    auto overflowing_offset = valid;
    write_u64_at(overflowing_offset, stack_field,
                 std::numeric_limits<std::uint64_t>::max() - 31);
    expect_parse_error(overflowing_offset, lion::gguf::ErrorCode::arithmetic_overflow);

    auto out_of_bounds = valid;
    write_u64_at(out_of_bounds, stack_field,
                 ((valid.size() + 31) / 32 + 1) * 32);
    expect_parse_error(out_of_bounds, lion::gguf::ErrorCode::data_out_of_bounds);

    auto overlapping = valid;
    const auto first_field = descriptor_offset_field(valid, file, 0);
    write_u64_at(overlapping, stack_field, read_u64_at(valid, first_field));
    expect_parse_error(overlapping, lion::gguf::ErrorCode::overlapping_tensor_data);

    auto truncated = valid;
    truncated.pop_back();
    expect_parse_error(truncated, lion::gguf::ErrorCode::data_out_of_bounds);

    auto short_bytes = valid;
    short_bytes.resize(3);
    expect_parse_error(short_bytes, lion::gguf::ErrorCode::truncated);

    // Budget boundary and mapped-owner requirement.
    const auto owner = std::make_shared<FixtureMapping>(valid);
    rejects<std::invalid_argument>([&] { (void)load_compact_weights(nullptr, valid.size()); });
    try {
        (void)load_compact_weights(owner, valid.size() - 1);
        throw TestFailure("MoE mapping over budget accepted");
    } catch (const Error& error) {
        check(error.code() == ErrorCode::memory_budget_exceeded &&
                  error.context() == "mapped_bytes",
              "MoE compact memory budget diagnostic");
    }
    const auto exact = load_compact_weights(owner, valid.size());
    check(exact.is_moe(), "MoE exact budget accepted");

    // Tensor-count ceiling for the full profile is 48*12 + 3; one extra tensor
    // is rejected by the bounded prefix check before full parser allocation.
    auto full = make_small_moe(48, true);
    add_f32_tensor(full, "extra.weight", {4});
    const auto full_bytes = build_gguf(full);
    const auto full_owner = std::make_shared<FixtureMapping>(full_bytes);
    try {
        (void)load_compact_weights(full_owner, full_bytes.size());
        throw TestFailure("MoE tensor count above ceiling accepted");
    } catch (const Error& error) {
        check(error.code() == ErrorCode::tensor_count_mismatch &&
                  error.context() == "tensor_count",
              "MoE tensor count ceiling diagnostic");
    }
}

using Test = std::pair<std::string_view, void (*)()>;

} // namespace

int main() {
    const std::array tests{
        Test{"moe_full_f32_layout", moe_full_f32_layout},
        Test{"moe_quantized_experts_zero_copy", moe_quantized_experts_zero_copy},
        Test{"moe_validation_errors", moe_validation_errors},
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
    std::cout << (tests.size() - static_cast<std::size_t>(failures)) << '/'
              << tests.size() << " tests passed\n";
    return failures == 0 ? 0 : 1;
}
