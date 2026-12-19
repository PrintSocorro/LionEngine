#include "lion/qwen3_moe_router.hpp"

#include "softmax_x64.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace lion::qwen3::moe {

namespace {

// The pinned generic x64 ggml_vec_dot_f32 takes its scalar path: round each
// product to FP32, accumulate sequentially in FP64 and narrow once at the end.
// The old router instead accumulated every addition in FP32.
float dot_f32_x64(std::span<const float> x, std::span<const float> y) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        volatile float product = x[i] * y[i];
        sum += product;
    }
    return static_cast<float>(sum);
}

// Deterministic top-k with the tie rule "lower expert index wins": take the
// 8th largest probability as the threshold, put every strictly greater entry
// first (descending probability, equal values by ascending index), then fill
// the remaining slots with the lowest expert indices whose probability equals
// the threshold. 128 experts always yields 8 distinct entries, even when the
// tail probabilities underflow to zero; those entries carry weight 0.
void select_top_k(const std::array<float, kMoeRouterExperts>& probabilities,
                  RouterSelection& selection) noexcept {
    std::array<float, kMoeRouterExperts> sorted = probabilities;
    std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return b < a; });
    const float threshold = sorted[kMoeRouterTopK - 1];

    std::size_t slot = 0;
    std::array<float, kMoeRouterTopK> above{};
    std::array<std::uint32_t, kMoeRouterTopK> above_ids{};
    std::size_t above_count = 0;
    for (std::size_t j = 0; j < kMoeRouterExperts; ++j) {
        if (probabilities[j] > threshold) {
            above_ids[above_count] = static_cast<std::uint32_t>(j);
            above[above_count] = probabilities[j];
            ++above_count;
        }
    }
    for (std::size_t i = 1; i < above_count; ++i) {  // insertion, at most 8 items
        for (std::size_t j = i; j > 0 && above[j - 1] < above[j]; --j) {
            std::swap(above[j], above[j - 1]);
            std::swap(above_ids[j], above_ids[j - 1]);
        }
    }
    for (std::size_t i = 0; i < above_count; ++i) {
        selection.experts[slot] = above_ids[i];
        selection.weights[slot] = above[i];
        ++slot;
    }
    for (std::size_t j = 0; j < kMoeRouterExperts && slot < kMoeRouterTopK; ++j) {
        if (probabilities[j] == threshold) {
            selection.experts[slot] = static_cast<std::uint32_t>(j);
            selection.weights[slot] = probabilities[j];
            ++slot;
        }
    }
}

} // namespace

RouterStatus router_logits_f32(std::span<const float> token, std::span<const float> router,
                               std::span<float> logits) noexcept {
    if (token.empty() || logits.size() != kMoeRouterExperts ||
        router.size() != token.size() * kMoeRouterExperts) {
        return RouterStatus::InvalidArgument;
    }

    for (float value : token) {
        if (!std::isfinite(value)) return RouterStatus::NonFiniteInput;
    }
    for (float value : router) {
        if (!std::isfinite(value)) return RouterStatus::NonFiniteInput;
    }

    for (float& value : logits) value = 0.0f;
    for (std::size_t expert = 0; expert < kMoeRouterExperts; ++expert) {
        const std::size_t base = expert * token.size();
        const float sum = dot_f32_x64(token, router.subspan(base, token.size()));
        if (!std::isfinite(sum)) return RouterStatus::NonFiniteInput;
        logits[expert] = sum;
    }
    return RouterStatus::Success;
}

RouterStatus route_top8_f32(std::span<const float> token, std::span<const float> router,
                            RouterSelection& selection) noexcept {
    selection.experts.fill(0);
    selection.weights.fill(0.0f);
    if (token.empty() || router.size() != token.size() * kMoeRouterExperts) {
        return RouterStatus::InvalidArgument;
    }

    float logits[kMoeRouterExperts]{};
    const RouterStatus status = router_logits_f32(token, router, logits);
    if (status != RouterStatus::Success) return status;

    auto probabilities = std::to_array(logits);
    if (detail::softmax_x64_in_place(probabilities) != AttentionStatus::Success) {
        return RouterStatus::NonFiniteInput;
    }

    // GGML selects on the normalized FP32 probabilities. Keep the public
    // selection in descending order; the forward applies GGML's first-pair swap
    // where it affects floating-point accumulation.
    select_top_k(probabilities, selection);

    // ggml_sum_rows accumulates the eight selected FP32 weights in FP64, in the
    // order used downstream (second, first, then the remaining six), and narrows
    // the sum to FP32 before division.
    double total = 0.0;
    for (std::size_t k = 0; k < kMoeRouterTopK; ++k) {
        const std::size_t slot = k == 0 ? 1 : k == 1 ? 0 : k;
        total += selection.weights[slot];
    }
    const float window = static_cast<float>(total);
    if (!(window > 0.0f) || !std::isfinite(window)) return RouterStatus::NonFiniteInput;
    for (float& weight : selection.weights) weight /= window;
    return RouterStatus::Success;
}

} // namespace lion::qwen3::moe