#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace lion::qwen3::moe {

// Geometry frozen by the LE-005-E0 header inspection of the pinned
// Qwen3-30B-A3B Q4_K_M GGUF: each block carries a router tensor
// blk.N.ffn_gate_inp.weight of type F32 with shape [2048, 128], 128 experts,
// 8 experts per token. The expert feed-forward length (768) and the stacked
// expert tensors belong to E2/E3 and are intentionally absent here.
inline constexpr std::size_t kMoeRouterExperts = 128;
inline constexpr std::size_t kMoeRouterTopK = 8;

enum class RouterStatus : std::int32_t {
    Success = 0,
    InvalidArgument = -1,
    DimensionMismatch = -2,
    NonFiniteInput = -3,
};

// Selection after softmax, top-k and renormalization. Ordered by decreasing
// probability; equal probabilities choose the lower expert index, which keeps
// the choice deterministic until an external oracle fixes a different rule.
// Probabilities are FP32 and sum to 1 within a few ulps.
struct RouterSelection {
    std::array<std::uint32_t, kMoeRouterTopK> experts{};
    std::array<float, kMoeRouterTopK> weights{};
};

// 128 router logits for one token: logit[j] = dot(token, router[:, j]) with the
// weights stored row-major in the GGUF ne order ([embedding_length, 128]), so
// expert j owns a contiguous row of embedding_length floats. No allocation and
// no assumption about the embedding length beyond validation.
[[nodiscard]] RouterStatus router_logits_f32(
    std::span<const float> token,       // [embedding_length]
    std::span<const float> router,      // [embedding_length * kMoeRouterExperts]
    std::span<float> logits) noexcept;  // [kMoeRouterExperts]

// Complete per-block router step for one token: logits, FP32 softmax over the
// 128 logits, top-8 selection and renormalization of the 8 weights to sum 1.
// token/router entries and the produced logits must all be finite; NaN/Inf are
// rejected instead of masked. A rejected call zeroes the selection.
[[nodiscard]] RouterStatus route_top8_f32(
    std::span<const float> token,
    std::span<const float> router,
    RouterSelection& selection) noexcept;

} // namespace lion::qwen3::moe