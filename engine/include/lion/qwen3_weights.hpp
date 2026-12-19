#pragma once

#include "lion/gguf.hpp"
#include "lion/tensor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace lion::qwen3 {

enum class Architecture {
    qwen3,
    qwen3moe,
};

struct Config {
    Architecture architecture{Architecture::qwen3};
    std::size_t context_length{};
    std::size_t embedding_length{};
    std::size_t block_count{};
    std::size_t feed_forward_length{};
    // Zero for dense qwen3; required for qwen3moe.
    std::size_t expert_count{};
    std::size_t expert_used_count{};
    std::size_t expert_feed_forward_length{};
    std::size_t query_head_count{};
    std::size_t key_value_head_count{};
    std::size_t key_length{};
    std::size_t value_length{}; // Equal to key_length for the Qwen3 CPU cache.
    std::size_t rope_dimension_count{};
    std::size_t vocab_size{};
    float rope_frequency_base{};
    float rms_norm_epsilon{};
    std::uint32_t eos_token_id{};
    bool add_bos_token{};
};

// Every tensor owns contiguous FP32 values. Dimensions and element order retain
// the GGUF layout: the first dimension is the fastest-varying one. No matrix is
// transposed, so Tensor::at must not be interpreted as a conventional C matrix
// accessor without adapting the indices to that layout.
struct LayerWeights {
    Tensor attention_norm;
    Tensor query;
    Tensor key;
    Tensor value;
    Tensor attention_output;
    Tensor query_norm;
    Tensor key_norm;
    Tensor ffn_norm;
    Tensor ffn_gate;
    Tensor ffn_up;
    Tensor ffn_down;
};

struct Weights {
    Config config;
    Tensor token_embedding;
    std::vector<LayerWeights> layers;
    Tensor final_norm;

    // Present only when output.weight exists in the file. Otherwise the output
    // projection shares token_embedding, regardless of tie_word_embeddings in
    // the original framework configuration.
    std::optional<Tensor> output;
    std::size_t fp32_bytes{};

    [[nodiscard]] bool has_explicit_output() const noexcept { return output.has_value(); }
    [[nodiscard]] const Tensor& output_weight() const noexcept {
        return output ? *output : token_embedding;
    }
};

// bytes() must remain immutable at the same address for this owner's lifetime.
// Implemented by the runtime's read-only file mapping and by in-memory fixtures.
class WeightMapping {
public:
    virtual ~WeightMapping() = default;
    [[nodiscard]] virtual std::span<const std::byte> bytes() const noexcept = 0;
};

struct CompactWeights;

// A copy retains the mapping, including when extracted from a temporary model.
// The first GGUF dimension is contiguous. Rank-one weights have one row;
// rows() flattens all axes after the first. A rank-three tensor is an expert
// stack along the last axis, and expert(e) returns a rank-two alias into the
// same mapped payload without copying weight bytes.
class CompactTensor final {
public:
    [[nodiscard]] gguf::TensorType type() const noexcept { return type_; }
    [[nodiscard]] std::size_t columns() const noexcept { return columns_; }
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t rank() const noexcept { return rank_; }
    [[nodiscard]] std::span<const std::size_t> shape() const noexcept {
        return {dimensions_.data(), rank_};
    }
    // Number of stacked experts for rank three; zero for dense tensors.
    [[nodiscard]] std::size_t expert_count() const noexcept {
        return rank_ == 3 ? dimensions_[2] : 0;
    }
    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
    [[nodiscard]] std::size_t byte_size() const noexcept { return row_bytes_ * rows_; }
    [[nodiscard]] std::size_t block_elements() const noexcept;

    // Borrowed until the last owner releases the mapping. encoded_payload()
    // exposes the whole encoded tensor in GGUF row order. Its bytes equal the
    // concatenation of every encoded_row(0..rows()-1).
    [[nodiscard]] std::span<const std::byte> encoded_row(std::size_t row) const &;
    std::span<const std::byte> encoded_row(std::size_t) const && = delete;
    [[nodiscard]] std::span<const std::byte> encoded_payload() const &;
    std::span<const std::byte> encoded_payload() const && = delete;

    // Zero-copy rank-two view of expert index in a rank-three stack. The view
    // retains the mapping and starts at offset() plus index times the encoded
    // byte size of one expert. Dense tensors, empty owners and out-of-range
    // indices are rejected.
    [[nodiscard]] CompactTensor expert(std::size_t index) const &;
    CompactTensor expert(std::size_t) const && = delete;

    // Read one or more whole blocks within a row into disjoint caller storage.
    // No heap scratch. F32/F16 accept any nonempty interval. Quantized scales
    // are checked on access, with the absolute GGUF offset on failure.
    void decode(std::size_t row, std::size_t first_column, std::span<float> output) const;

private:
    friend CompactWeights load_compact_weights(std::shared_ptr<const WeightMapping>, std::size_t);
    CompactTensor(std::shared_ptr<const std::byte> payload, const gguf::TensorDescriptor& tensor);

    std::shared_ptr<const std::byte> payload_;
    std::string name_;
    gguf::TensorType type_;
    std::size_t columns_, rows_, offset_, row_bytes_;
    std::size_t rank_{};
    std::array<std::size_t, 3> dimensions_{};
};

struct CompactLayerWeights {
    CompactTensor attention_norm, query, key, value, attention_output;
    CompactTensor query_norm, key_norm, ffn_norm, ffn_gate, ffn_up, ffn_down;
};

// Qwen3 MoE block: router ffn_gate_inp [embedding, expert_count] and stacked
// experts ffn_gate/up_exps [embedding, expert_ffn, expert_count] and
// ffn_down_exps [expert_ffn, embedding, expert_count]. The last axis is the
// expert index used by CompactTensor::expert.
struct CompactMoeLayerWeights {
    CompactTensor attention_norm, query, key, value, attention_output;
    CompactTensor query_norm, key_norm, ffn_norm;
    CompactTensor ffn_gate_inp;
    CompactTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
};

struct CompactWeights {
    Config config;
    CompactTensor token_embedding;
    std::vector<CompactLayerWeights> layers; // Dense qwen3 only.
    std::vector<CompactMoeLayerWeights> moe_layers; // qwen3moe only.
    CompactTensor final_norm;
    std::optional<CompactTensor> output;
    std::size_t mapped_bytes;   // Entire GGUF, including metadata and padding.
    std::size_t encoded_bytes;  // Sum of tensor payloads, shared output once.
    std::size_t fp32_bytes;     // Equivalent expanded size, never allocated here.

    [[nodiscard]] bool is_moe() const noexcept {
        return config.architecture == Architecture::qwen3moe;
    }
    [[nodiscard]] bool has_explicit_output() const noexcept { return output.has_value(); }
    [[nodiscard]] const CompactTensor& output_weight() const noexcept {
        return output ? *output : token_embedding;
    }
};

// Budget covers the complete mapped file. No caller-owned raw span is retained.
// Structural validation is eager for dense qwen3 and packed qwen3moe. Decoding
// is lazy, including Q6_K; MoE experts stay stacked and are not expanded.
[[nodiscard]] CompactWeights load_compact_weights(
    std::shared_ptr<const WeightMapping> mapping, std::size_t max_mapped_bytes);

enum class ErrorCode {
    missing_metadata,
    invalid_metadata_type,
    invalid_architecture,
    invalid_configuration,
    tensor_count_mismatch,
    missing_tensor,
    unexpected_tensor,
    invalid_tensor_shape,
    unsupported_tensor_type,
    arithmetic_overflow,
    memory_budget_exceeded,
    invalid_scale,
    dequantization_failed,
};

class Error final : public std::runtime_error {
public:
    Error(ErrorCode code, std::string context, const std::string& message,
          std::optional<std::size_t> offset = std::nullopt);

    [[nodiscard]] ErrorCode code() const noexcept { return code_; }
    [[nodiscard]] const std::string& context() const noexcept { return context_; }
    // Absolute GGUF byte offset for a decoder error, relative to the supplied span.
    [[nodiscard]] std::optional<std::size_t> offset() const noexcept { return offset_; }

private:
    ErrorCode code_;
    std::string context_;
    std::optional<std::size_t> offset_;
};

// Parses a complete Qwen3 GGUF from bytes and returns only owned FP32 weights.
// F32, F16, Q8_0, Q4_K and Q6_K can be mixed. F16 retains IEEE Inf/NaN encodings.
// A nonfinite block scale raises Error with tensor name and absolute byte offset.
// The input may be memory-mapped and only needs to live until this call returns.
//
// The loader requires the complete standard Qwen3 tensor set, rejects missing
// or unexpected names, validates every GGUF shape before allocating FP32
// storage, and honors an explicit output.weight before considering the shared
// embedding fallback. GGUF structural failures propagate as gguf::ParseError.
// max_fp32_bytes caps owned weight data only (shared output counts once).
// On Windows the loader also leaves 2 GiB of available physical RAM for the
// system and other resources, as measured just before materialization.
[[nodiscard]] Weights load_weights(
    std::span<const std::byte> bytes,
    std::size_t max_fp32_bytes = std::numeric_limits<std::size_t>::max());

} // namespace lion::qwen3
