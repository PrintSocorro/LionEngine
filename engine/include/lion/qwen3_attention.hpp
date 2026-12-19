#pragma once

#include <span>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lion::qwen3 {

// =====================================================================
// Attention Error Codes
// =====================================================================
enum class AttentionStatus : std::int32_t {
    Success = 0,
    InvalidArgument = -1,
    DimensionMismatch = -2,
    NonFiniteInput = -3,
    Overflow = -4,
    CacheCapacityExceeded = -5,
    InvalidPosition = -6,
};

// =====================================================================
// Result structure for diagnostics
// =====================================================================
struct AttentionResult {
    AttentionStatus status = AttentionStatus::Success;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    bool has_nan = false;
    bool has_inf = false;
};

// =====================================================================
// Tolerance Constants
// =====================================================================
// For attention operations (QK^T, softmax, weighted sum)
inline constexpr float kAbsTolAttentionF32 = 1e-5f;
inline constexpr float kRelTolAttentionF32 = 1e-4f;

// =====================================================================
// Q/K RMSNorm (per-head, applied before RoPE)
// =====================================================================
// Applies RMSNorm per head to Q and K tensors.
// Q shape: [num_heads, head_dim], K shape: [num_kv_heads, head_dim]
// q_weight: [head_dim] shared, [num_heads * head_dim] per head, or empty for identity
// k_weight: [head_dim] shared, [num_kv_heads * head_dim] per head, or empty for identity
// eps: finite positive constant for numerical stability
[[nodiscard]] AttentionStatus qk_rmsnorm_f32(
    std::span<float> q,           // [num_heads * head_dim] (in-place)
    std::span<float> k,           // [num_kv_heads * head_dim] (in-place)
    std::span<const float> q_weight,
    std::span<const float> k_weight,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    AttentionResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// RoPE (Rotary Positional Embedding) - NeoX Convention
// =====================================================================
// Applies RoPE in-place to Q and K tensors for a given position.
// Qwen3 uses per-head RoPE with base frequency 1,000,000 (NeoX convention).
// Rotation pairs: (i, i + head_dim/2) for i in [0, head_dim/2).
// Q shape: [num_heads, head_dim], K shape: [num_kv_heads, head_dim]
// head_dim must be even.
// position: absolute position in sequence (0-indexed)
[[nodiscard]] AttentionStatus apply_rope_f32(
    std::span<float> q,           // [num_heads * head_dim]
    std::span<float> k,           // [num_kv_heads * head_dim]
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    std::size_t position,
    AttentionResult* diagnostics = nullptr
);

// =====================================================================
// KV Cache
// =====================================================================
// Pre-allocated cache for keys and values.
// Shape: [num_layers, 2, num_kv_heads, max_seq_len, head_dim]
// Index 0 = keys, index 1 = values
struct KVCache {
    KVCache() = default;
    KVCache(std::size_t num_layers, std::size_t num_kv_heads,
            std::size_t max_seq_len, std::size_t head_dim);

    // Returns span for layer's keys: [num_kv_heads, max_seq_len, head_dim]
    [[nodiscard]] std::span<const float> keys(std::size_t layer) const noexcept;

    // Returns span for layer's values: [num_kv_heads, max_seq_len, head_dim]
    [[nodiscard]] std::span<const float> values(std::size_t layer) const noexcept;

    [[nodiscard]] std::size_t num_layers() const noexcept { return seq_lens_.size(); }
    [[nodiscard]] std::size_t num_kv_heads() const noexcept { return num_kv_heads_; }
    [[nodiscard]] std::size_t max_seq_len() const noexcept { return max_seq_len_; }
    [[nodiscard]] std::size_t head_dim() const noexcept { return head_dim_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return max_seq_len_; }

    // Invalid layer indices return zero or an empty span.
    [[nodiscard]] std::size_t sequence_length(std::size_t layer) const noexcept;
    void reset() noexcept;

private:
    friend AttentionStatus attention_step_f32(
        std::span<const float>, std::span<const float>, std::span<const float>,
        std::span<float>, KVCache&, std::size_t, std::size_t, std::size_t,
        std::size_t, std::size_t, float, AttentionResult*, bool);

    std::vector<std::size_t> seq_lens_;
    std::size_t num_kv_heads_ = 0;
    std::size_t max_seq_len_ = 0;
    std::size_t head_dim_ = 0;
    std::vector<float> data_;
};

// =====================================================================
// Grouped-Query Attention (Single Step)
// =====================================================================
// Computes one step of GQA with pre-allocated KV cache.
// Inputs (for a single token at position pos):
//   q: [num_heads, head_dim] - query for current token
//   k: [num_kv_heads, head_dim] - key for current token
//   v: [num_kv_heads, head_dim] - value for current token
//   cache: KV cache for this layer
//   layer: layer index
//   pos: next position in this layer (0-indexed, must equal sequence_length(layer))
//   scale: attention scale (typically 1/sqrt(head_dim))
// Output:
//   out: [num_heads, head_dim] - attention output
// Q and K must already be RMS-normalized and must not yet have RoPE applied.
// A successful step writes output and appends to the cache. A rejected step
// leaves both unchanged. Scratch allocation can throw before any writes.
// Diagnostics measure float rounding against the double intermediates.
[[nodiscard]] AttentionStatus attention_step_f32(
    std::span<const float> q,       // [num_heads * head_dim]
    std::span<const float> k,       // [num_kv_heads * head_dim]
    std::span<const float> v,       // [num_kv_heads * head_dim]
    std::span<float> out,           // [num_heads * head_dim]
    KVCache& cache,
    std::size_t layer,
    std::size_t pos,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float scale,
    AttentionResult* diagnostics = nullptr,
    bool x64_numeric = false
);

// =====================================================================
// Multi-Head Attention (Batched Prefill)
// =====================================================================
// Computes attention for a full sequence (prefill) without KV cache.
// Q and K must already be RMS-normalized and must not yet have RoPE applied.
// Inputs:
//   q: [seq_len, num_heads, head_dim]
//   k: [seq_len, num_kv_heads, head_dim]
//   v: [seq_len, num_kv_heads, head_dim]
//   out: [seq_len, num_heads, head_dim]
//   num_heads, num_kv_heads, head_dim, scale as above
//   is_causal: if true, apply causal mask
// Diagnostics: same as attention_step_f32
[[nodiscard]] AttentionStatus attention_prefill_f32(
    std::span<const float> q,       // [seq_len * num_heads * head_dim]
    std::span<const float> k,       // [seq_len * num_kv_heads * head_dim]
    std::span<const float> v,       // [seq_len * num_kv_heads * head_dim]
    std::span<float> out,           // [seq_len * num_heads * head_dim]
    std::size_t seq_len,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float scale,
    bool is_causal,
    AttentionResult* diagnostics = nullptr
);

} // namespace lion::qwen3
