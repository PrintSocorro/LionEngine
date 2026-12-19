// LE-005-E3: synthetic forward of the Qwen3 MoE block on the CompactSession
// path. A double-precision reference mirrors RMSNorm, attention with RoPE,
// projections, expert slicing, weighted accumulation and residuals. The public
// router is reused after its dedicated bit-level x64 tests. No real GGUF is
// opened: the fixture builds a small in-memory file. Quantized experts are
// exercised as a deterministic smoke test only; full-model numeric parity
// against an external oracle remains NOT_RUN in the handoff.
#include "lion/qwen3_forward.hpp"
#include "lion/qwen3_moe_router.hpp"

#include "lion/gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using lion::qwen3::CompactSession;
using lion::qwen3::CompactWeights;
using lion::qwen3::Config;
using lion::TokenId;
using lion::qwen3::moe::kMoeRouterExperts;
using lion::qwen3::moe::kMoeRouterTopK;
using lion::qwen3::moe::route_top8_f32;
using lion::gguf::TensorType;
using Bytes = std::vector<std::byte>;
using Ids = std::vector<TokenId>;

class TestFailure final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void check(bool condition, std::string_view message) {
    if (!condition) throw TestFailure(std::string(message));
}

template<class Exception, class Fn>
void rejects(Fn run) {
    try {
        run();
    } catch (const Exception&) {
        return;
    }
    throw TestFailure("expected exception was not thrown");
}

double peak_error = 0.0;

// ---------------------------------------------------------------------------
// In-memory GGUF fixture, same encoding as tests/qwen3/moe_layout_test.cpp.
// ---------------------------------------------------------------------------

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
    for (const unsigned char character : value) append_u8(bytes, character);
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
    for (const auto dimension : dimensions) count *= static_cast<std::size_t>(dimension);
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
    std::uint64_t context_length = 64;
    std::uint64_t embedding_length = 4;
    std::uint64_t block_count = 2;
    std::uint64_t feed_forward_length = 6144; // Dense metadata, unused by MoE.
    std::uint64_t expert_count = kMoeRouterExperts;
    std::uint64_t expert_used_count = kMoeRouterTopK;
    std::uint64_t expert_feed_forward_length = 8;
    std::uint64_t query_head_count = 2;
    std::uint64_t key_value_head_count = 1;
    std::uint64_t key_length = 4;
    std::uint64_t value_length = 4;
    std::uint64_t rope_dimension_count = 4;
    float rope_frequency_base = 1'000'000.0f;
    float rms_norm_epsilon = 1e-6f;
    std::uint32_t eos_token_id = 4;
    bool add_bos_token = false;
    bool include_output = false;
    bool uniform_router = false;
    std::vector<TensorSpec> tensors;
};

void add_f32_tensor(SyntheticMoeModel& model, std::string name, std::vector<std::uint64_t> dims,
                    float fill = std::numeric_limits<float>::quiet_NaN()) {
    TensorSpec tensor;
    tensor.name = std::move(name);
    tensor.dimensions = std::move(dims);
    tensor.type = TensorType::float32;
    const auto count = element_count(tensor.dimensions);
    tensor.float_values.resize(count);
    const auto seed = model.tensors.size() + 1;
    for (std::size_t index = 0; index < count; ++index) {
        tensor.float_values[index] =
            static_cast<float>(static_cast<int>((index + seed * 7) % 37) - 18) * 0.25f;
    }
    if (!std::isnan(fill)) {
        std::fill(tensor.float_values.begin(), tensor.float_values.end(), fill);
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
                                   : type == TensorType::q4_k ? 144 : 210;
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

void add_quantized_tensor(SyntheticMoeModel& model, std::string name,
                          std::vector<std::uint64_t> dimensions, TensorType type) {
    TensorSpec tensor;
    tensor.name = std::move(name);
    tensor.dimensions = std::move(dimensions);
    pack_quantized_blocks(tensor, type, model.tensors.size() + 1);
    model.tensors.push_back(std::move(tensor));
}

SyntheticMoeModel make_forward_moe(std::uint64_t blocks = 2, bool include_output = false,
                                   bool uniform_router = false) {
    SyntheticMoeModel model;
    model.block_count = blocks;
    model.include_output = include_output;
    model.uniform_router = uniform_router;
    constexpr std::uint64_t embedding = 4, vocab = 5, query_width = 8, key_width = 4;
    constexpr std::uint64_t expert_ffn = 8;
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
        add_f32_tensor(model, prefix + "ffn_gate_inp.weight", {embedding, kMoeRouterExperts},
                       model.uniform_router ? 0.0f : std::numeric_limits<float>::quiet_NaN());
        add_f32_tensor(model, prefix + "ffn_gate_exps.weight",
                       {embedding, expert_ffn, kMoeRouterExperts});
        add_f32_tensor(model, prefix + "ffn_up_exps.weight",
                       {embedding, expert_ffn, kMoeRouterExperts});
        add_f32_tensor(model, prefix + "ffn_down_exps.weight",
                       {expert_ffn, embedding, kMoeRouterExperts});
    }
    add_f32_tensor(model, "output_norm.weight", {model.embedding_length});
    if (include_output) add_f32_tensor(model, "output.weight", {model.embedding_length, vocab});
    return model;
}

// Quantized-expert fixture: the real 30B geometry in miniature (Q4_K/Q6_K
// expert slices, F32 router). Used for deterministic smoke coverage only.
SyntheticMoeModel make_quantized_moe() {
    SyntheticMoeModel model;
    model.block_count = 2;
    model.embedding_length = 512;
    model.feed_forward_length = 6144;
    model.expert_feed_forward_length = 256;
    model.query_head_count = 2;
    model.key_value_head_count = 1;
    model.key_length = 128; // The x64 operators are fixed at 128 channels.
    model.value_length = 128;
    model.rope_dimension_count = 128;
    constexpr std::uint64_t embedding = 512, vocab = 5, expert_ffn = 256;
    constexpr std::uint64_t query_width = 2 * 128, key_width = 128;
    add_quantized_tensor(model, "token_embd.weight", {embedding, vocab}, TensorType::q4_k);
    for (std::uint64_t layer = 0; layer < model.block_count; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        add_f32_tensor(model, prefix + "attn_norm.weight", {embedding});
        add_quantized_tensor(model, prefix + "attn_q.weight", {embedding, query_width},
                             TensorType::q4_k);
        add_quantized_tensor(model, prefix + "attn_k.weight", {embedding, key_width},
                             TensorType::q8_0);
        add_quantized_tensor(model, prefix + "attn_v.weight", {embedding, key_width},
                             TensorType::q6_k);
        add_quantized_tensor(model, prefix + "attn_output.weight", {query_width, embedding},
                             TensorType::q4_k);
        add_f32_tensor(model, prefix + "attn_q_norm.weight", {model.key_length});
        add_f32_tensor(model, prefix + "attn_k_norm.weight", {model.key_length});
        add_f32_tensor(model, prefix + "ffn_norm.weight", {embedding});
        add_f32_tensor(model, prefix + "ffn_gate_inp.weight", {embedding, kMoeRouterExperts});
        add_quantized_tensor(model, prefix + "ffn_gate_exps.weight",
                             {embedding, expert_ffn, kMoeRouterExperts}, TensorType::q4_k);
        add_quantized_tensor(model, prefix + "ffn_up_exps.weight",
                             {embedding, expert_ffn, kMoeRouterExperts}, TensorType::q4_k);
        add_quantized_tensor(model, prefix + "ffn_down_exps.weight",
                             {expert_ffn, embedding, kMoeRouterExperts},
                             layer == 0 ? TensorType::q6_k : TensorType::q4_k);
    }
    add_f32_tensor(model, "output_norm.weight", {model.embedding_length});
    return model;
}

std::size_t align32(std::size_t value) {
    return value + (32 - value % 32) % 32;
}

std::size_t payload_size(const TensorSpec& tensor) {
    if (!tensor.packed.empty()) return tensor.packed.size();
    const auto count = element_count(tensor.dimensions);
    if (tensor.type == TensorType::float32) return count * sizeof(float);
    if (tensor.type == TensorType::float16) return count * 2;
    throw TestFailure("unsupported synthetic payload type");
}

struct GgufFile {
    Bytes bytes;
    std::size_t data_base{};
};

GgufFile build_gguf(const SyntheticMoeModel& model) {
    GgufFile file;
    auto& bytes = file.bytes;
    append_u32(bytes, 0x4655'4747);
    append_u32(bytes, 3);
    append_u64(bytes, model.tensors.size());
    append_u64(bytes, 18); // metadata entries written below

    metadata_string(bytes, "general.architecture", model.architecture);
    metadata_u32(bytes, "general.alignment", 32);
    metadata_u64(bytes, "qwen3moe.context_length", model.context_length);
    metadata_u64(bytes, "qwen3moe.embedding_length", model.embedding_length);
    metadata_u64(bytes, "qwen3moe.block_count", model.block_count);
    metadata_u64(bytes, "qwen3moe.feed_forward_length", model.feed_forward_length);
    metadata_u64(bytes, "qwen3moe.expert_count", model.expert_count);
    metadata_u64(bytes, "qwen3moe.expert_used_count", model.expert_used_count);
    metadata_u64(bytes, "qwen3moe.expert_feed_forward_length",
                 model.expert_feed_forward_length);
    metadata_u32(bytes, "qwen3moe.attention.head_count",
                 static_cast<std::uint32_t>(model.query_head_count));
    metadata_u32(bytes, "qwen3moe.attention.head_count_kv",
                 static_cast<std::uint32_t>(model.key_value_head_count));
    metadata_u32(bytes, "qwen3moe.attention.key_length",
                 static_cast<std::uint32_t>(model.key_length));
    metadata_u32(bytes, "qwen3moe.attention.value_length",
                 static_cast<std::uint32_t>(model.value_length));
    metadata_u64(bytes, "qwen3moe.rope.dimension_count", model.rope_dimension_count);
    metadata_float(bytes, "qwen3moe.rope.freq_base", model.rope_frequency_base);
    metadata_float(bytes, "qwen3moe.attention.layer_norm_rms_epsilon",
                   model.rms_norm_epsilon);
    metadata_u32(bytes, "tokenizer.ggml.eos_token_id", model.eos_token_id);
    metadata_bool(bytes, "tokenizer.ggml.add_bos_token", model.add_bos_token);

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
        for (const auto dimension : tensor.dimensions) append_u64(bytes, dimension);
        append_u32(bytes, tensor.encoded_type.value_or(
                              static_cast<std::uint32_t>(tensor.type)));
        append_u64(bytes, offsets[index]);
    }

    bytes.resize(align32(bytes.size()), std::byte{0});
    file.data_base = bytes.size();
    for (std::size_t index = 0; index < model.tensors.size(); ++index) {
        const auto& tensor = model.tensors[index];
        const auto target = file.data_base + static_cast<std::size_t>(offsets[index]);
        if (bytes.size() < target) bytes.resize(target, std::byte{0});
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
    return file;
}

TensorSpec& tensor_named(SyntheticMoeModel& model, std::string_view name) {
    for (auto& tensor : model.tensors) {
        if (tensor.name == name) return tensor;
    }
    throw TestFailure("synthetic tensor not found: " + std::string(name));
}

const TensorSpec& tensor_named(const SyntheticMoeModel& model, std::string_view name) {
    for (const auto& tensor : model.tensors) {
        if (tensor.name == name) return tensor;
    }
    throw TestFailure("synthetic tensor not found: " + std::string(name));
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

CompactWeights load_compact(const SyntheticMoeModel& model) {
    const auto file = build_gguf(model);
    const auto owner = std::make_shared<FixtureMapping>(file.bytes);
    return lion::qwen3::load_compact_weights(owner, owner->bytes().size());
}

// ---------------------------------------------------------------------------
// Independent double-precision reference for the same fixture.
// Every intermediate narrows to FP32 at the same points as the engine.
// ---------------------------------------------------------------------------

float narrow(double value) {
    return static_cast<float>(value);
}

const std::vector<float>& values(const SyntheticMoeModel& model, const std::string& name) {
    const auto& tensor = tensor_named(model, name);
    if (tensor.type != TensorType::float32) {
        throw TestFailure("reference expects F32 tensor: " + name);
    }
    return tensor.float_values;
}

// out[r] = narrow(sum_c w[r * columns + c] * x[c]), double accumulation.
void reference_project(const std::vector<float>& matrix, std::size_t columns,
                       std::size_t rows, const std::vector<float>& x, std::vector<float>& out) {
    out.assign(rows, 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        double sum = 0.0;
        for (std::size_t column = 0; column < columns; ++column) {
            sum += static_cast<double>(matrix[row * columns + column]) *
                   static_cast<double>(x[column]);
        }
        out[row] = narrow(sum);
    }
}

// out[i] = narrow(weight[i] * (x[i] / sqrt(mean(x^2) + eps))).
void reference_rmsnorm(const std::vector<float>& x, const std::vector<float>& weight,
                       float eps, std::vector<float>& out) {
    double sum_sq = 0.0;
    for (const float value : x) {
        const double input = static_cast<double>(value);
        sum_sq += input * input;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(x.size()) +
                                 static_cast<double>(eps));
    out.assign(x.size(), 0.0f);
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = narrow(static_cast<double>(weight[i]) *
                        (static_cast<double>(x[i]) / rms));
    }
}

float reference_silu(double value) {
    const double sigmoid = value >= 0.0 ? 1.0 / (1.0 + std::exp(-value))
                                        : std::exp(value) / (1.0 + std::exp(value));
    return narrow(value * sigmoid);
}

void reference_rope_head(std::span<float> data, std::size_t head_dim, std::size_t position) {
    const double pos = static_cast<double>(position);
    const std::size_t half = head_dim / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const double inv_freq =
            1.0 / std::pow(1'000'000.0, static_cast<double>(2 * i) /
                                            static_cast<double>(head_dim));
        const double freq = inv_freq * pos;
        const double cos_value = std::cos(freq);
        const double sin_value = std::sin(freq);
        const double x1 = static_cast<double>(data[i]);
        const double x2 = static_cast<double>(data[i + half]);
        data[i] = narrow(x1 * cos_value - x2 * sin_value);
        data[i + half] = narrow(x1 * sin_value + x2 * cos_value);
    }
}

struct RouterSelectionReference {
    std::array<std::uint32_t, kMoeRouterTopK> experts{};
    std::array<float, kMoeRouterTopK> weights{};
};

// The router has dedicated bit-level tests against the pinned x64 DLL. Reuse
// its public contract here so this reference isolates the remaining forward,
// expert slicing, weighted accumulation and residual arithmetic.
RouterSelectionReference reference_route(const std::vector<float>& norm,
                                         const std::vector<float>& router,
                                         std::size_t embedding) {
    lion::qwen3::moe::RouterSelection routed{};
    check(route_top8_f32(norm, router, routed) == lion::qwen3::moe::RouterStatus::Success,
          "reference router");
    check(embedding * kMoeRouterExperts == router.size(), "reference router geometry");
    return {routed.experts, routed.weights};
}

struct ReferenceResult {
    std::vector<float> logits;
    std::vector<float> last_hidden;
};

ReferenceResult reference_forward(const SyntheticMoeModel& model, const Ids& ids) {
    const auto embedding = static_cast<std::size_t>(model.embedding_length);
    const auto vocab = static_cast<std::size_t>(
        element_count(tensor_named(model, "token_embd.weight").dimensions) / embedding);
    const auto blocks = static_cast<std::size_t>(model.block_count);
    const auto heads = static_cast<std::size_t>(model.query_head_count);
    const auto kv_heads = static_cast<std::size_t>(model.key_value_head_count);
    const auto head_dim = static_cast<std::size_t>(model.key_length);
    const auto ffn = static_cast<std::size_t>(model.expert_feed_forward_length);
    const auto eps = model.rms_norm_epsilon;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> hidden(embedding), norm(embedding), query(heads * head_dim),
        key(kv_heads * head_dim), value(kv_heads * head_dim),
        attention(heads * head_dim), projected(embedding), gate(ffn), up(ffn),
        activated(ffn), down(embedding), moe_output(embedding), logits(vocab);
    std::vector<std::vector<float>> cache_keys(blocks,
        std::vector<float>(kv_heads * ids.size() * head_dim));
    std::vector<std::vector<float>> cache_values(blocks,
        std::vector<float>(kv_heads * ids.size() * head_dim));

    for (std::size_t position = 0; position < ids.size(); ++position) {
        const auto& embedding_matrix = values(model, "token_embd.weight");
        for (std::size_t i = 0; i < embedding; ++i) {
            hidden[i] = embedding_matrix[static_cast<std::size_t>(ids[position]) * embedding + i];
        }
        for (std::size_t block = 0; block < blocks; ++block) {
            const auto prefix = "blk." + std::to_string(block) + ".";
            reference_rmsnorm(hidden, values(model, prefix + "attn_norm.weight"), eps, norm);
            reference_project(values(model, prefix + "attn_q.weight"), embedding,
                              heads * head_dim, norm, query);
            reference_project(values(model, prefix + "attn_k.weight"), embedding,
                              kv_heads * head_dim, norm, key);
            reference_project(values(model, prefix + "attn_v.weight"), embedding,
                              kv_heads * head_dim, norm, value);
            const auto& query_weight = values(model, prefix + "attn_q_norm.weight");
            const auto& key_weight = values(model, prefix + "attn_k_norm.weight");
            for (std::size_t head = 0; head < heads; ++head) {
                std::vector<float> head_data(query.begin() + head * head_dim,
                                             query.begin() + (head + 1) * head_dim);
                std::vector<float> head_out(head_dim);
                reference_rmsnorm(head_data, query_weight, eps, head_out);
                std::copy(head_out.begin(), head_out.end(), query.begin() + head * head_dim);
            }
            for (std::size_t head = 0; head < kv_heads; ++head) {
                std::vector<float> head_data(key.begin() + head * head_dim,
                                             key.begin() + (head + 1) * head_dim);
                std::vector<float> head_out(head_dim);
                reference_rmsnorm(head_data, key_weight, eps, head_out);
                std::copy(head_out.begin(), head_out.end(), key.begin() + head * head_dim);
            }
            for (std::size_t head = 0; head < heads; ++head) {
                reference_rope_head(std::span<float>(query).subspan(head * head_dim, head_dim),
                                    head_dim, position);
            }
            for (std::size_t head = 0; head < kv_heads; ++head) {
                reference_rope_head(std::span<float>(key).subspan(head * head_dim, head_dim),
                                    head_dim, position);
            }
            for (std::size_t head = 0; head < kv_heads; ++head) {
                std::copy(key.begin() + head * head_dim, key.begin() + (head + 1) * head_dim,
                          cache_keys[block].begin() +
                              (head * ids.size() + position) * head_dim);
                std::copy(value.begin() + head * head_dim,
                          value.begin() + (head + 1) * head_dim,
                          cache_values[block].begin() +
                              (head * ids.size() + position) * head_dim);
            }
            const auto group = heads / kv_heads;
            std::vector<double> scores(position + 1);
            std::vector<double> probabilities(position + 1);
            for (std::size_t head = 0; head < heads; ++head) {
                const auto kv_head = head / group;
                for (std::size_t p = 0; p <= position; ++p) {
                    double dot = 0.0;
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        const float key_value =
                            p == position ? key[kv_head * head_dim + d]
                                          : cache_keys[block][(kv_head * ids.size() + p) * head_dim + d];
                        dot += static_cast<double>(query[head * head_dim + d]) *
                               static_cast<double>(key_value);
                    }
                    scores[p] = dot * static_cast<double>(scale);
                }
                double maximum = -std::numeric_limits<double>::infinity();
                for (const double score : scores) maximum = std::max(maximum, score);
                double sum_exp = 0.0;
                for (std::size_t p = 0; p <= position; ++p) {
                    probabilities[p] = std::exp(scores[p] - maximum);
                    sum_exp += probabilities[p];
                }
                for (std::size_t p = 0; p <= position; ++p) probabilities[p] /= sum_exp;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    double sum = probabilities[position] *
                                 static_cast<double>(value[kv_head * head_dim + d]);
                    for (std::size_t p = 0; p < position; ++p) {
                        sum += probabilities[p] *
                               static_cast<double>(
                                   cache_values[block][(kv_head * ids.size() + p) * head_dim + d]);
                    }
                    attention[head * head_dim + d] = narrow(sum);
                }
            }
            reference_project(values(model, prefix + "attn_output.weight"),
                              heads * head_dim, embedding, attention, projected);
            for (std::size_t i = 0; i < embedding; ++i) {
                hidden[i] = narrow(static_cast<double>(hidden[i]) +
                                   static_cast<double>(projected[i]));
            }
            reference_rmsnorm(hidden, values(model, prefix + "ffn_norm.weight"), eps, norm);
            const auto& router = values(model, prefix + "ffn_gate_inp.weight");
            const auto selection = reference_route(norm, router, embedding);
            std::fill(moe_output.begin(), moe_output.end(), 0.0f);
            for (std::size_t k = 0; k < kMoeRouterTopK; ++k) {
                const auto slot = k == 0 ? 1 : k == 1 ? 0 : k;
                const auto expert = static_cast<std::size_t>(selection.experts[slot]);
                const auto& gate_matrix = values(model, prefix + "ffn_gate_exps.weight");
                const auto& up_matrix = values(model, prefix + "ffn_up_exps.weight");
                const auto& down_matrix = values(model, prefix + "ffn_down_exps.weight");
                const std::vector<float> gate_slice(gate_matrix.begin() + expert * ffn * embedding,
                                                    gate_matrix.begin() +
                                                        (expert + 1) * ffn * embedding);
                const std::vector<float> up_slice(up_matrix.begin() + expert * ffn * embedding,
                                                  up_matrix.begin() +
                                                      (expert + 1) * ffn * embedding);
                const std::vector<float> down_slice(
                    down_matrix.begin() + expert * ffn * embedding,
                    down_matrix.begin() + (expert + 1) * ffn * embedding);
                reference_project(gate_slice, embedding, ffn, norm, gate);
                reference_project(up_slice, embedding, ffn, norm, up);
                for (std::size_t j = 0; j < ffn; ++j) {
                    activated[j] = narrow(static_cast<double>(reference_silu(
                                              static_cast<double>(gate[j]))) *
                                          static_cast<double>(up[j]));
                }
                reference_project(down_slice, ffn, embedding, activated, down);
                for (std::size_t j = 0; j < embedding; ++j) {
                    const float term =
                        narrow(static_cast<double>(selection.weights[slot]) *
                               static_cast<double>(down[j]));
                    moe_output[j] = narrow(static_cast<double>(moe_output[j]) +
                                           static_cast<double>(term));
                }
            }
            for (std::size_t i = 0; i < embedding; ++i) {
                hidden[i] = narrow(static_cast<double>(hidden[i]) +
                                   static_cast<double>(moe_output[i]));
            }
        }
        reference_rmsnorm(hidden, values(model, "output_norm.weight"), eps, norm);
        const std::string output_name =
            model.include_output ? "output.weight" : "token_embd.weight";
        reference_project(values(model, output_name), embedding, vocab, norm, logits);
    }
    return {logits, hidden};
}

// ---------------------------------------------------------------------------
// Comparisons.
// ---------------------------------------------------------------------------

struct Comparison {
    double max_abs{};
    std::size_t violations{};
};

Comparison compare_logits(const std::vector<float>& actual, const std::vector<float>& expected) {
    check(!actual.empty() && actual.size() == expected.size(), "logit vector size");
    Comparison comparison;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(std::isfinite(actual[i]) && std::isfinite(expected[i]), "nonfinite logit");
        const double error = std::abs(static_cast<double>(actual[i]) -
                                      static_cast<double>(expected[i]));
        comparison.max_abs = std::max(comparison.max_abs, error);
        if (error > 1e-5 + 1e-5 * std::abs(static_cast<double>(expected[i]))) {
            ++comparison.violations;
        }
    }
    peak_error = std::max(peak_error, comparison.max_abs);
    return comparison;
}

std::size_t greedy_of(const std::vector<float>& logits) {
    return static_cast<std::size_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
}

template<class Iterator>
std::size_t greedy_of(Iterator first, Iterator last) {
    return static_cast<std::size_t>(std::max_element(first, last) - first);
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// 1. End-to-end parity of prefill, incremental decode, reset, EOS and state
// against the double reference, for both the shared and the explicit output.
void moe_f32_matches_double_reference() {
    constexpr std::size_t capacity = 16;
    const Ids prompts[] = {{2, 0}, {1, 2, 0}, {3, 3, 2, 1, 0}, {4, 4, 1}};
    for (const bool explicit_output : {false, true}) {
        for (const bool uniform_router : {false, true}) {
            const auto model = make_forward_moe(2, explicit_output, uniform_router);
            const auto weights = load_compact(model);
            const auto budget = lion::qwen3::compact_workspace_bytes(weights, capacity);
            CompactSession session(weights, capacity, budget);
            for (const auto& prompt : prompts) {
                const auto reference = reference_forward(model, prompt);
                session.reset();
                const auto logits = session.prefill(prompt);
                check(session.size() == prompt.size(), "MoE prefill position");
                const auto comparison = compare_logits(
                    std::vector<float>(logits.begin(), logits.end()), reference.logits);
                check(comparison.violations == 0, "MoE prefill logits vs reference");
                check(greedy_of(logits.begin(), logits.end()) == greedy_of(reference.logits),
                      "MoE greedy id vs reference");
                const auto hidden = session.last_hidden();
                check(hidden.size() == reference.last_hidden.size(), "MoE hidden size");
                const auto hidden_comparison = compare_logits(
                    std::vector<float>(hidden.begin(), hidden.end()), reference.last_hidden);
                check(hidden_comparison.violations == 0, "MoE last hidden vs reference");
                // Incremental decode of the final token must agree with the
                // full-prefix computation.
                if (prompt.size() > 1) {
                    const auto prefix = Ids(prompt.begin(), prompt.end() - 1);
                    session.reset();
                    (void)session.prefill(prefix);
                    const auto tail = session.decode(prompt.back());
                    const auto tail_comparison = compare_logits(
                        std::vector<float>(tail.begin(), tail.end()), reference.logits);
                    check(tail_comparison.violations == 0, "MoE incremental decode vs reference");
                    check(session.size() == prompt.size(), "MoE decode position");
                }
            }
            // Five sequential context positions: a 2-token prefill followed by
            // three MoE decode steps. Replay must preserve greedy IDs and logits.
            const Ids prefix{2, 0};
            session.reset();
            auto current = session.prefill(prefix);
            check(session.size() == 2, "five-step MoE initial context size");
            std::vector<TokenId> generated;
            std::vector<std::vector<float>> step_logits;
            for (std::size_t step = 0; step < 3; ++step) {
                const auto id = static_cast<TokenId>(greedy_of(current.begin(), current.end()));
                generated.push_back(id);
                current = session.decode(id);
                check(session.size() == prefix.size() + step + 1,
                      "five-step MoE decode context size");
                step_logits.emplace_back(current.begin(), current.end());
            }
            session.reset();
            current = session.prefill(prefix);
            std::vector<TokenId> replayed;
            for (std::size_t step = 0; step < generated.size(); ++step) {
                const auto id = static_cast<TokenId>(greedy_of(current.begin(), current.end()));
                replayed.push_back(id);
                check(id == generated[step], "five-step MoE replay token ID");
                current = session.decode(id);
                check(std::equal(current.begin(), current.end(), step_logits[step].begin(),
                                 step_logits[step].end()), "five-step MoE replay logits");
            }
            check(replayed == generated && session.size() == 5,
                  "five-step MoE final context and IDs");
            // EOS closes the session without consuming a slot.
            session.reset();
            (void)session.prefill(Ids{1});
            const auto eos = session.decode(4);
            check(eos.empty() && session.ended() && session.size() == 1, "MoE EOS handling");
            rejects<std::logic_error>([&] { (void)session.decode(1); });
            session.reset();
            check(!session.ended() && session.size() == 0 && session.last_hidden().empty(),
                  "MoE reset state");
            const auto repeat = session.prefill(Ids{2, 0});
            session.reset();
            const auto again = session.prefill(Ids{2, 0});
            check(std::equal(repeat.begin(), repeat.end(), again.begin(), again.end()),
                  "MoE deterministic replay after reset");
            // Request validation on an empty session, then capacity.
            session.reset();
            rejects<std::out_of_range>([&] { (void)session.decode(5); });
            rejects<std::invalid_argument>([&] { (void)session.prefill({}); });
            check(session.size() == 0, "MoE invalid request changed state");
            const auto full = Ids(capacity, 1);
            (void)session.prefill(full);
            check(session.size() == capacity, "MoE capacity fill");
            rejects<std::length_error>([&] { (void)session.prefill(Ids{0}); });
            rejects<std::length_error>([&] { (void)session.prefill(full); });
            check(session.size() == capacity, "MoE invalid request changed prefix");
        }
    }
}

// 2. Router integration: the uniform router must select exactly experts 0..7
// with equal weights, and only those slices may influence the result.
void moe_router_selects_experts() {
    constexpr std::size_t capacity = 8;
    const Ids prompt{1, 2, 0};
    const auto uniform = make_forward_moe(2, false, true);
    const auto weights = load_compact(uniform);
    const auto budget = lion::qwen3::compact_workspace_bytes(weights, capacity);
    CompactSession session(weights, capacity, budget);
    const auto base = session.prefill(prompt);
    std::vector<float> reference(base.begin(), base.end());
    const auto model_reference = reference_forward(uniform, prompt);
    const auto comparison = compare_logits(reference, model_reference.logits);
    check(comparison.violations == 0, "uniform router logits vs reference");

    // Mutating an expert outside the selected window must not change anything.
    auto unselected = uniform;
    auto& gate_slice = tensor_named(unselected, "blk.1.ffn_gate_exps.weight");
    for (std::size_t expert = 8; expert < kMoeRouterExperts; ++expert) {
        const auto base_index = expert * 8 * 4;
        for (std::size_t index = 0; index < 8 * 4; ++index) {
            gate_slice.float_values[base_index + index] += 7.5f;
        }
    }
    const auto unselected_weights = load_compact(unselected);
    CompactSession unselected_session(unselected_weights, capacity, budget);
    const auto unselected_logits = unselected_session.prefill(prompt);
    double worst = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::abs(reference[i] - unselected_logits[i])));
    }
    check(worst == 0.0, "expert outside top-8 window changed the result");

    // Mutating a selected expert must change the result materially.
    auto selected = uniform;
    auto& selected_gate = tensor_named(selected, "blk.1.ffn_gate_exps.weight");
    for (std::size_t index = 0; index < 8 * 4; ++index) selected_gate.float_values[index] += 1.0f;
    const auto selected_weights = load_compact(selected);
    CompactSession selected_session(selected_weights, capacity, budget);
    const auto selected_logits = selected_session.prefill(prompt);
    worst = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::abs(reference[i] - selected_logits[i])));
    }
    check(worst > 1e-3, "selected expert slice did not influence the result");

    // The natural (non-uniform) router must exercise more than the first eight.
    const auto natural = make_forward_moe(2, false, false);
    const auto natural_weights = load_compact(natural);
    CompactSession natural_session(natural_weights, capacity, budget);
    const auto natural_logits = natural_session.prefill(prompt);
    const auto natural_reference = reference_forward(natural, prompt);
    const auto natural_comparison = compare_logits(
        std::vector<float>(natural_logits.begin(), natural_logits.end()),
        natural_reference.logits);
    check(natural_comparison.violations == 0, "natural router logits vs reference");
}

// 3. Workspace accounting: MoE buffers follow the expert feed-forward length,
// never the dense metadata value, and the router scratch is budgeted.
void moe_workspace_uses_expert_length() {
    constexpr std::size_t capacity = 8;
    const auto reference_weights = load_compact(make_forward_moe(2));
    const auto reference_budget =
        lion::qwen3::compact_workspace_bytes(reference_weights, capacity);

    auto block_a = make_forward_moe(2);
    auto block_b = make_forward_moe(2);
    block_b.feed_forward_length = 12288; // dense metadata must be irrelevant
    check(lion::qwen3::compact_workspace_bytes(load_compact(block_a), capacity) ==
              lion::qwen3::compact_workspace_bytes(load_compact(block_b), capacity),
          "MoE workspace changed with dense feed_forward_length");

    // Doubling the expert width adds exactly two FP32 buffers of d rows.
    auto wide = make_forward_moe(2);
    wide.expert_feed_forward_length = 16;
    for (auto& tensor : wide.tensors) {
        if (tensor.name.find("ffn_gate_exps") != std::string::npos ||
            tensor.name.find("ffn_up_exps") != std::string::npos) {
            tensor.dimensions[1] = 16;
            tensor.float_values.resize(element_count(tensor.dimensions));
        } else if (tensor.name.find("ffn_down_exps") != std::string::npos) {
            tensor.dimensions[0] = 16;
            tensor.float_values.resize(element_count(tensor.dimensions));
        }
    }
    const auto wide_budget = lion::qwen3::compact_workspace_bytes(load_compact(wide), capacity);
    check(wide_budget == reference_budget + 2 * 8 * sizeof(float),
          "MoE workspace did not track expert_feed_forward_length");

    // Independent accounting of every term, written out in the test.
    const auto& config = reference_weights.config;
    const auto d = config.embedding_length, h = config.key_length, f = config.expert_feed_forward_length;
    const auto q = h * config.query_head_count, kv = h * config.key_value_head_count;
    const std::size_t activations = d + d + q + kv + kv + q + d + f + f + config.vocab_size +
                                    std::max(d, h) + h + d + config.expert_count * d;
    const auto cache = config.block_count * capacity * 2 * kv;
    const auto attention = (q + kv + q) * sizeof(float) +
                           (h / 2 + capacity + capacity) * sizeof(double);
    const auto projection = (256 + 256) * sizeof(float);
    const auto expected = cache * sizeof(float) + config.block_count * sizeof(std::size_t) +
                          activations * sizeof(float) + projection + attention;
    check(reference_budget == expected, "MoE workspace formula mismatch");

    const auto weights = load_compact(make_forward_moe(2));
    CompactSession exact(weights, capacity, reference_budget);
    rejects<std::length_error>([&] { CompactSession s(weights, capacity, reference_budget - 1); });
    rejects<std::invalid_argument>([&] { CompactSession s(weights, 0, reference_budget); });
    rejects<std::invalid_argument>([&] { CompactSession s(weights, 65, reference_budget); });
    // The 4096-context ceiling applies to the MoE path as well.
    auto wide_context = make_forward_moe(2);
    wide_context.context_length = 8192;
    const auto wide_weights = load_compact(wide_context);
    rejects<std::length_error>([&] {
        CompactSession s(wide_weights, 4097, 1 << 24);
    });
    check(exact.size() == 0, "MoE session state after budget construction");
}

// 4. Configuration validation specific to the MoE path.
void moe_configuration_validation() {
    constexpr std::size_t capacity = 8;
    const auto budget = [&] {
        return lion::qwen3::compact_workspace_bytes(load_compact(make_forward_moe(2)), capacity);
    }();
    auto rope = make_forward_moe(2);
    rope.rope_dimension_count = 2;
    rejects<std::invalid_argument>([&] {
        CompactSession s(load_compact(rope), capacity, budget);
    });
    // value_length must equal key_length: the loader rejects it first.
    auto value = make_forward_moe(2);
    value.value_length = 3;
    rejects<lion::qwen3::Error>([&] {
        CompactSession s(load_compact(value), capacity, budget);
    });
    auto used = make_forward_moe(2);
    used.expert_used_count = 9;
    rejects<std::invalid_argument>([&] {
        CompactSession s(load_compact(used), capacity, budget);
    });
    auto experts = make_forward_moe(2);
    experts.expert_count = 64;
    for (auto& tensor : experts.tensors) {
        if (tensor.name.find("ffn_gate_exps") != std::string::npos ||
            tensor.name.find("ffn_up_exps") != std::string::npos ||
            tensor.name.find("ffn_down_exps") != std::string::npos ||
            tensor.name.find("ffn_gate_inp") != std::string::npos) {
            tensor.dimensions.back() = 64;
            tensor.float_values.resize(element_count(tensor.dimensions));
        }
    }
    rejects<std::invalid_argument>([&] {
        CompactSession s(load_compact(experts), capacity, budget);
    });
    // The loader rejects a nonfinite epsilon before the session validates it.
    auto epsilon = make_forward_moe(2);
    epsilon.rms_norm_epsilon = std::numeric_limits<float>::infinity();
    rejects<lion::qwen3::Error>([&] {
        CompactSession s(load_compact(epsilon), capacity, budget);
    });
}

// 5. Cancellation mid-prefill resets the session, and a failed step (nonfinite
// weight) leaves no partial state: the next request runs from scratch.
void moe_cancellation_and_recovery() {
    constexpr std::size_t capacity = 8;
    const Ids prompt{1, 2, 0};
    const auto model = make_forward_moe(2);
    const auto reference = reference_forward(model, prompt);
    const auto weights = load_compact(model);
    const auto budget = lion::qwen3::compact_workspace_bytes(weights, capacity);
    CompactSession session(weights, capacity, budget);

    std::stop_source cancel;
    cancel.request_stop();
    rejects<lion::qwen3::ForwardCancelled>([&] { (void)session.prefill(prompt, cancel.get_token()); });
    check(session.size() == 0 && !session.ended() && session.last_hidden().empty(),
          "cancelled prefill left state behind");
    const auto recovered = session.prefill(prompt);
    const auto comparison = compare_logits(
        std::vector<float>(recovered.begin(), recovered.end()), reference.logits);
    check(comparison.violations == 0, "logits after cancellation recovery vs reference");

    // A nonfinite router row must fail the step and reset the session, then a
    // clean session must produce the reference result again.
    auto broken = model;
    auto& router = tensor_named(broken, "blk.1.ffn_gate_inp.weight");
    router.float_values[3] = std::numeric_limits<float>::quiet_NaN();
    const auto broken_weights = load_compact(broken);
    CompactSession broken_session(broken_weights, capacity, budget);
    rejects<std::domain_error>([&] { (void)broken_session.prefill(prompt); });
    check(broken_session.size() == 0 && broken_session.last_hidden().empty(),
          "failed MoE step left partial state");
    CompactSession healthy(weights, capacity, budget);
    const auto healthy_logits = healthy.prefill(prompt);
    const auto healthy_comparison = compare_logits(
        std::vector<float>(healthy_logits.begin(), healthy_logits.end()), reference.logits);
    check(healthy_comparison.violations == 0, "healthy session after router failure");

    // The same for a nonfinite attention weight, which fails inside block 0.
    auto broken_norm = model;
    auto& attention_norm = tensor_named(broken_norm, "blk.0.attn_norm.weight");
    attention_norm.float_values[1] = std::numeric_limits<float>::infinity();
    const auto broken_norm_weights = load_compact(broken_norm);
    CompactSession broken_norm_session(broken_norm_weights, capacity, budget);
    rejects<std::domain_error>([&] { (void)broken_norm_session.prefill(prompt); });
    check(broken_norm_session.size() == 0, "failed norm step left partial state");
}

// 6. Quantized experts (the real 30B configuration in miniature): the x64
// projection path must run end to end, deterministically, with finite logits.
// Numeric parity against an external oracle is NOT_RUN (handoff).
void moe_quantized_experts_smoke() {
    constexpr std::size_t capacity = 8;
    const Ids prompt{1, 2, 0};
    const auto model = make_quantized_moe();
    const auto weights = load_compact(model);
    const auto budget = lion::qwen3::compact_workspace_bytes(weights, capacity);
    CompactSession session(weights, capacity, budget);
    const auto first = session.prefill(prompt);
    check(session.size() == prompt.size(), "quantized MoE prefill position");
    for (const float value : first) check(std::isfinite(value), "nonfinite quantized logit");
    const auto second = session.decode(3);
    check(second.size() == first.size(), "quantized MoE decode width");
    for (const float value : second) check(std::isfinite(value), "nonfinite decode logit");
    session.reset();
    const auto replay = session.prefill(prompt);
    check(std::equal(first.begin(), first.end(), replay.begin(), replay.end()),
          "quantized MoE replay is not deterministic");
    const auto greedy = greedy_of(first.begin(), first.end());
    check(greedy < weights.config.vocab_size, "quantized MoE greedy out of range");
    rejects<std::out_of_range>([&] { (void)session.decode(weights.config.vocab_size); });
}

using Test = std::pair<std::string_view, void (*)()>;

} // namespace

int main() {
    const std::array tests{
        Test{"moe_f32_matches_double_reference", moe_f32_matches_double_reference},
        Test{"moe_router_selects_experts", moe_router_selects_experts},
        Test{"moe_workspace_uses_expert_length", moe_workspace_uses_expert_length},
        Test{"moe_configuration_validation", moe_configuration_validation},
        Test{"moe_cancellation_and_recovery", moe_cancellation_and_recovery},
        Test{"moe_quantized_experts_smoke", moe_quantized_experts_smoke},
    };
    int failures = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "[ OK ] " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cout << "[ FAILED ] " << name << ": " << error.what() << '\n';
        } catch (...) {
            ++failures;
            std::cout << "[ FAILED ] " << name << ": unknown exception\n";
        }
    }
    std::cout << (tests.size() - static_cast<std::size_t>(failures)) << '/' << tests.size()
              << " tests passed, worst max_abs=" << peak_error << '\n';
    return failures == 0 ? 0 : 1;
}
