#pragma once
#include "lion/q8_k_vec_dot.hpp"

#include "lion/qwen3_attention.hpp"
#include "lion/qwen3_projection.hpp"
#include "lion/qwen3_weights.hpp"
#include "lion/tokenizer.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <vector>

namespace lion::qwen3 {

// Only the final vocabulary projection changes. Attention and the KV cache
// always use the CPU. CUDA sessions are bound to the current SM 8.6 device.
enum class OutputBackend { cpu, cuda };
void require_output_backend(OutputBackend backend);
class CudaOutput;
class CompactCudaOutput;

class ForwardCancelled final : public std::runtime_error {
public:
    ForwardCancelled() : std::runtime_error("Qwen3 forward cancelled") {}
};

// Single stream. The caller owns the immutable weights for the whole session.
// Returned logits are borrowed until the next operation. Invalid requests leave
// the prefix intact. Cancellation or failure during computation resets it.
class Session final {
public:
    Session(const Weights& weights, std::size_t capacity,
            OutputBackend backend = OutputBackend::cpu);
    Session(const Weights&&, std::size_t, OutputBackend = OutputBackend::cpu) = delete;
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return position_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return cache_.capacity(); }
    [[nodiscard]] bool ended() const noexcept { return ended_; }
    [[nodiscard]] OutputBackend output_backend() const noexcept {
        return cuda_output_ ? OutputBackend::cuda : OutputBackend::cpu;
    }
    // Residual before final normalization, borrowed until the next operation.
    [[nodiscard]] std::span<const float> last_hidden() const noexcept {
        return std::span<const float>(hidden_).first(position_ ? hidden_.size() : 0);
    }
    void reset() noexcept;

    // Append a nonempty prompt chunk. EOS inside a prompt is ordinary input
    // (e.g. a previous chat turn). Only the last position projects logits.
    [[nodiscard]] std::span<const float> prefill(
        std::span<const TokenId> ids, std::stop_token stop = {});
    // Append one generated token. Generated EOS closes the session and returns
    // an empty span without consuming a cache slot, even at capacity.
    [[nodiscard]] std::span<const float> decode(TokenId id, std::stop_token stop = {});

private:
    void step(TokenId id, std::stop_token stop);

    const Weights& weights_;
    KVCache cache_;
    std::size_t position_ = 0;
    bool ended_ = false;
    std::vector<float> hidden_, norm_, query_, key_, value_, attention_;
    std::vector<float> projection_, gate_, up_, logits_;
    std::unique_ptr<CudaOutput> cuda_output_;
};

// Numeric workspace peak in bytes, including KV, lengths, activation buffers,
// projection tiles and the attention operator's transient scratch. Excludes
// weight descriptors, mapping and allocator overhead. Validates before sizing.
[[nodiscard]] std::size_t compact_workspace_bytes(const CompactWeights& weights,
                                                  std::size_t capacity);

// Forward and KV stay on CPU. By default the final projection uses CPU; an
// explicit CUDA request moves only final Q6_K x Q8_K logits to the GPU and
// never falls back. Snapshots descriptors (retaining mapped storage).
// Same prefix, EOS, borrowed result and failure semantics as Session.
// Cancellation is cooperative between layers and projection row batches, and
// around the blocking CUDA output projection.
class CompactSession final {
public:
    CompactSession(const CompactWeights& weights, std::size_t capacity,
                   std::size_t workspace_budget_bytes,
                   OutputBackend backend = OutputBackend::cpu);
    CompactSession(const CompactSession&) = delete;
    CompactSession& operator=(const CompactSession&) = delete;
    ~CompactSession();

    [[nodiscard]] std::size_t size() const noexcept { return position_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return cache_.capacity(); }
    [[nodiscard]] bool ended() const noexcept { return ended_; }
    [[nodiscard]] OutputBackend output_backend() const noexcept {
        return cuda_output_ ? OutputBackend::cuda : OutputBackend::cpu;
    }
    [[nodiscard]] std::span<const float> last_hidden() const noexcept {
        return std::span<const float>(hidden_).first(position_ ? hidden_.size() : 0);
    }
    void reset() noexcept;
    [[nodiscard]] std::span<const float> prefill(
        std::span<const TokenId> ids, std::stop_token stop = {});
    [[nodiscard]] std::span<const float> decode(TokenId id, std::stop_token stop = {});

private:
    void step(TokenId id, std::stop_token stop);
    void project(std::span<float> out, const CompactTensor& matrix,
                 std::span<const float> input, std::stop_token stop);
    void project_cuda_logits(std::span<float> out, std::span<const float> input,
                             std::stop_token stop);

    const CompactWeights weights_;
    std::unique_ptr<CompactCudaOutput> cuda_output_;
    KVCache cache_;
    ProjectionWorkspace workspace_;
    std::size_t position_ = 0;
    bool ended_ = false;
    std::vector<float> hidden_, norm_, query_, key_, value_, attention_;
    std::vector<float> projection_, gate_, up_, logits_, moe_output_, router_;
    std::vector<float> scales_, key_scales_;
    bool x64_quantized_ = false;
    std::vector<detail::Q8KBlock> packed_q8_;
};

} // namespace lion::qwen3
