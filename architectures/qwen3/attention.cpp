#include "lion/qwen3_attention.hpp"
#include "pv_x64.hpp"
#include "qk_x64.hpp"
#include "rope_x64.hpp"
#include "softmax_x64.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lion::qwen3 {

namespace {

// Measurement struct for numerical validation (noexcept-friendly)
struct Measurement {
    AttentionResult result{};
    bool nonfinite_input = false;
    bool overflow = false;

    float observe(float input) noexcept {
        const bool is_nan = std::isnan(input);
        const bool is_inf = std::isinf(input);
        nonfinite_input |= is_nan || is_inf;
        result.has_nan |= is_nan;
        result.has_inf |= is_inf;
        return input;
    }

    float narrow(double value) noexcept {
        constexpr double max_fp32 = std::numeric_limits<float>::max();
        if (std::isfinite(value) && std::abs(value) > max_fp32) {
            overflow = true;
            result.has_inf = true;
            return value < 0 ? -std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::infinity();
        }

        const float rounded = static_cast<float>(value);
        result.has_nan |= std::isnan(rounded);
        result.has_inf |= std::isinf(rounded);
        if (std::isfinite(value)) {
            const double error = std::abs(static_cast<double>(rounded) - value);
            result.max_abs_error = std::max(result.max_abs_error, error);
            if (value != 0.0) {
                result.max_rel_error = std::max(result.max_rel_error, error / std::abs(value));
            }
        }
        return rounded;
    }

    AttentionStatus finish(AttentionResult* output, AttentionStatus status = AttentionStatus::Success) noexcept {
        if (status == AttentionStatus::Success) {
            if (nonfinite_input) {
                status = AttentionStatus::NonFiniteInput;
            } else if (overflow) {
                status = AttentionStatus::Overflow;
            }
        }
        result.status = status;
        if (output) {
            *output = result;
        }
        return status;
    }
};

bool product_overflows(std::size_t left, std::size_t right) noexcept {
    return left != 0 && right > std::numeric_limits<std::size_t>::max() / left;
}

std::size_t checked_product(std::size_t left, std::size_t right) {
    if (product_overflows(left, right)) {
        throw std::length_error("KV cache dimensions overflow");
    }
    return left * right;
}

// RoPE frequency base for Qwen3
inline constexpr double kRopeBase = 1000000.0;

// Compute inverse frequencies for RoPE (NeoX convention)
void compute_inv_freq(std::vector<double>& inv_freq, std::size_t head_dim) {
    const std::size_t half_dim = head_dim / 2;
    inv_freq.resize(half_dim);
    for (std::size_t i = 0; i < half_dim; ++i) {
        inv_freq[i] = 1.0 / std::pow(kRopeBase, static_cast<double>(2 * i) / static_cast<double>(head_dim));
    }
}

// Apply RoPE to a single head's Q or K (NeoX convention: pairs are (i, i + half_dim))
void apply_rope_head(std::span<float> head_data, std::size_t head_dim,
                     std::size_t position, const std::vector<double>& inv_freq,
                     Measurement& measurement) {
    const double pos = static_cast<double>(position);
    const std::size_t half_dim = head_dim / 2;
    for (std::size_t i = 0; i < half_dim; ++i) {
        const double freq = inv_freq[i] * pos;
        const double cos_val = std::cos(freq);
        const double sin_val = std::sin(freq);

        const std::size_t idx1 = i;
        const std::size_t idx2 = i + half_dim;

        const double x1 = measurement.observe(head_data[idx1]);
        const double x2 = measurement.observe(head_data[idx2]);

        head_data[idx1] = measurement.narrow(x1 * cos_val - x2 * sin_val);
        head_data[idx2] = measurement.narrow(x1 * sin_val + x2 * cos_val);
    }
}

// RMSNorm per head (using double precision for stability)
void rmsnorm_head(std::span<float> head_data, std::span<const float> weight,
                  std::size_t head_dim, float eps, Measurement& measurement) {
    double sum_sq = 0.0;
    for (std::size_t d = 0; d < head_dim; ++d) {
        const double val = measurement.observe(head_data[d]);
        sum_sq += val * val;
    }

    const double rms = std::sqrt(sum_sq / static_cast<double>(head_dim) + static_cast<double>(eps));

    for (std::size_t d = 0; d < head_dim; ++d) {
        const double scale = weight.empty() ? 1.0 : measurement.observe(weight[d]);
        head_data[d] = measurement.narrow(scale * (static_cast<double>(head_data[d]) / rms));
    }
}

// Stable softmax over a row (in double precision)
void stable_softmax_double(std::span<const double> logits, std::vector<double>& out_probs) {
    const std::size_t n = logits.size();
    out_probs.resize(n);

    double max_val = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        max_val = std::max(max_val, logits[i]);
    }

    double sum_exp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double exp_val = std::exp(logits[i] - max_val);
        out_probs[i] = exp_val;
        sum_exp += exp_val;
    }

    if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
        for (std::size_t i = 0; i < n; ++i) {
            out_probs[i] /= sum_exp;
        }
    }
}

} // namespace

// =====================================================================
// KVCache Implementation
// =====================================================================

KVCache::KVCache(std::size_t num_layers, std::size_t num_kv_heads,
                 std::size_t max_seq_len, std::size_t head_dim)
    : num_kv_heads_(num_kv_heads), max_seq_len_(max_seq_len), head_dim_(head_dim) {
    if (num_layers == 0 || num_kv_heads == 0 || max_seq_len == 0 || head_dim == 0) {
        throw std::invalid_argument("KV cache dimensions must be positive");
    }
    const auto per_kind = checked_product(checked_product(num_kv_heads, max_seq_len), head_dim);
    data_.resize(checked_product(checked_product(num_layers, 2), per_kind));
    seq_lens_.resize(num_layers);
}

std::span<const float> KVCache::keys(std::size_t layer) const noexcept {
    if (layer >= num_layers()) return {};
    const auto per_kind = num_kv_heads_ * max_seq_len_ * head_dim_;
    return std::span(data_).subspan(layer * 2 * per_kind, per_kind);
}

std::span<const float> KVCache::values(std::size_t layer) const noexcept {
    if (layer >= num_layers()) return {};
    const auto per_kind = num_kv_heads_ * max_seq_len_ * head_dim_;
    return std::span(data_).subspan((layer * 2 + 1) * per_kind, per_kind);
}

std::size_t KVCache::sequence_length(std::size_t layer) const noexcept {
    return layer < num_layers() ? seq_lens_[layer] : 0;
}

void KVCache::reset() noexcept {
    std::fill(seq_lens_.begin(), seq_lens_.end(), 0);
}

AttentionStatus qk_rmsnorm_f32(
    std::span<float> q,
    std::span<float> k,
    std::span<const float> q_weight,
    std::span<const float> k_weight,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    AttentionResult* diagnostics) noexcept {

    Measurement measurement;

    if (head_dim == 0 || num_heads == 0 || num_kv_heads == 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (product_overflows(num_heads, head_dim) || product_overflows(num_kv_heads, head_dim)) {
        return measurement.finish(diagnostics, AttentionStatus::Overflow);
    }
    if (q.size() != num_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (k.size() != num_kv_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (!q_weight.empty() && q_weight.size() != head_dim && q_weight.size() != q.size()) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (!k_weight.empty() && k_weight.size() != head_dim && k_weight.size() != k.size()) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }

    // Check for non-finite inputs
    for (float val : q) measurement.observe(val);
    for (float val : k) measurement.observe(val);

    for (float val : q_weight) measurement.observe(val);
    for (float val : k_weight) measurement.observe(val);
    if (measurement.nonfinite_input) return measurement.finish(diagnostics);

    // Apply RMSNorm per head for Q
    for (std::size_t h = 0; h < num_heads; ++h) {
        std::span<float> head_q(q.data() + h * head_dim, head_dim);
        std::span<const float> head_w(q_weight.empty() ? std::span<const float>() :
                                     std::span<const float>(q_weight.data() + (q_weight.size() == head_dim ? 0 : h * head_dim), head_dim));
        rmsnorm_head(head_q, head_w, head_dim, eps, measurement);
    }

    // Apply RMSNorm per head for K
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
        std::span<float> head_k(k.data() + h * head_dim, head_dim);
        std::span<const float> head_w(k_weight.empty() ? std::span<const float>() :
                                     std::span<const float>(k_weight.data() + (k_weight.size() == head_dim ? 0 : h * head_dim), head_dim));
        rmsnorm_head(head_k, head_w, head_dim, eps, measurement);
    }

    return measurement.finish(diagnostics);
}

// =====================================================================
// apply_rope_f32 (NeoX Convention)
// =====================================================================

AttentionStatus apply_rope_f32(
    std::span<float> q,
    std::span<float> k,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    std::size_t position,
    AttentionResult* diagnostics) {

    Measurement measurement;

    if (head_dim % 2 != 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (product_overflows(num_heads, head_dim) || product_overflows(num_kv_heads, head_dim)) {
        return measurement.finish(diagnostics, AttentionStatus::Overflow);
    }
    if (q.size() != num_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (k.size() != num_kv_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (num_heads == 0 || num_kv_heads == 0 || head_dim == 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }

    // Check for non-finite inputs
    for (float val : q) measurement.observe(val);
    for (float val : k) measurement.observe(val);

    if (measurement.nonfinite_input) return measurement.finish(diagnostics);

    // Precompute inverse frequencies
    std::vector<double> inv_freq;
    compute_inv_freq(inv_freq, head_dim);

    // Apply RoPE to Q (NeoX convention)
    for (std::size_t h = 0; h < num_heads; ++h) {
        std::span<float> head_q(q.data() + h * head_dim, head_dim);
        apply_rope_head(head_q, head_dim, position, inv_freq, measurement);
    }

    // Apply RoPE to K
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
        std::span<float> head_k(k.data() + h * head_dim, head_dim);
        apply_rope_head(head_k, head_dim, position, inv_freq, measurement);
    }

    return measurement.finish(diagnostics);
}

// =====================================================================
// attention_step_f32
// =====================================================================

AttentionStatus attention_step_f32(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<float> out,
    KVCache& cache,
    std::size_t layer,
    std::size_t pos,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float scale,
    AttentionResult* diagnostics, bool x64_numeric) {

    Measurement measurement;

    // Validation
    if (head_dim % 2 != 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (num_heads == 0 || num_kv_heads == 0 || head_dim == 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (num_heads % num_kv_heads != 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (product_overflows(num_heads, head_dim) || product_overflows(num_kv_heads, head_dim)) {
        return measurement.finish(diagnostics, AttentionStatus::Overflow);
    }
    if (q.size() != num_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (k.size() != num_kv_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (v.size() != num_kv_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (out.size() != num_heads * head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (layer >= cache.num_layers()) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (cache.num_kv_heads() != num_kv_heads || cache.head_dim() != head_dim) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (pos >= cache.max_seq_len()) {
        return measurement.finish(diagnostics, AttentionStatus::CacheCapacityExceeded);
    }
    if (pos != cache.sequence_length(layer)) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidPosition);
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }

    // Check for non-finite inputs
    for (float val : q) measurement.observe(val);
    for (float val : k) measurement.observe(val);
    for (float val : v) measurement.observe(val);

    if (measurement.nonfinite_input) return measurement.finish(diagnostics);

    if (x64_numeric) {
        std::vector<float> q_rope(q.begin(), q.end()), k_rope(k.begin(), k.end());
        auto status = detail::apply_rope_x64(q_rope, k_rope, num_heads, num_kv_heads, head_dim, pos);
        if (status != AttentionStatus::Success) return status;
        const auto keys = cache.keys(layer), values = cache.values(layer);
        const auto stride = cache.max_seq_len() * head_dim;
        const auto group = num_heads / num_kv_heads;
        std::vector<float> scores(pos + 1), output(out.size());
        for (std::size_t head = 0; head < num_heads; ++head) {
            const auto kv_head = head / group;
            const auto offset = kv_head * stride;
            const auto current = kv_head * head_dim;
            const auto query = std::span(q_rope).subspan(head * head_dim, head_dim);
            for (std::size_t p = 0; p <= pos; ++p) {
                const auto key = p == pos
                    ? std::span<const float>(k_rope).subspan(current, head_dim)
                    : keys.subspan(offset + p * head_dim, head_dim);
                detail::QKScore score{};
                status = detail::qk_score_x64(query, key, scale, score);
                if (status != AttentionStatus::Success) return status;
                scores[p] = score.scaled;
            }
            status = detail::softmax_x64_in_place(scores);
            if (status != AttentionStatus::Success) return status;
            status = detail::pv_head_x64(scores, values.subspan(offset, pos * head_dim),
                                        v.subspan(current, head_dim),
                                        std::span(output).subspan(head * head_dim, head_dim));
            if (status != AttentionStatus::Success) return status;
        }
        const auto per_kind = keys.size();
        auto writable_keys = std::span(cache.data_).subspan(layer * 2 * per_kind, per_kind);
        auto writable_values = std::span(cache.data_).subspan((layer * 2 + 1) * per_kind, per_kind);
        for (std::size_t head = 0; head < num_kv_heads; ++head) {
            const auto offset = head * stride + pos * head_dim;
            std::ranges::copy(std::span(k_rope).subspan(head * head_dim, head_dim),
                              writable_keys.subspan(offset, head_dim).begin());
            std::ranges::copy(v.subspan(head * head_dim, head_dim),
                              writable_values.subspan(offset, head_dim).begin());
        }
        std::ranges::copy(output, out.begin());
        cache.seq_lens_[layer] = pos + 1;
        return measurement.finish(diagnostics);
    }



    // Precompute inverse frequencies for RoPE
    std::vector<double> inv_freq;
    compute_inv_freq(inv_freq, head_dim);

    // Apply RoPE to q and k (in-place on local copies)
    std::vector<float> q_rope(q.begin(), q.end());
    std::vector<float> k_rope(k.begin(), k.end());

    for (std::size_t h = 0; h < num_heads; ++h) {
        std::span<float> head_q(q_rope.data() + h * head_dim, head_dim);
        apply_rope_head(head_q, head_dim, pos, inv_freq, measurement);
    }
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
        std::span<float> head_k(k_rope.data() + h * head_dim, head_dim);
        apply_rope_head(head_k, head_dim, pos, inv_freq, measurement);
    }

    if (measurement.overflow) return measurement.finish(diagnostics);

    const auto cached_keys = cache.keys(layer);
    const auto cached_values = cache.values(layer);
    const auto kv_stride = cache.max_seq_len() * head_dim;
    const auto group_size = num_heads / num_kv_heads;
    std::vector<double> scores(pos + 1);
    std::vector<double> probabilities(pos + 1);
    std::vector<float> output(out.size());

    for (std::size_t head = 0; head < num_heads; ++head) {
        const auto kv_head = head / group_size;
        const auto cache_offset = kv_head * kv_stride;
        const auto token_offset = kv_head * head_dim;
        const auto query = std::span(q_rope).subspan(head * head_dim, head_dim);
        for (std::size_t p = 0; p <= pos; ++p) {
            const auto key = p == pos
                ? std::span<const float>(k_rope).subspan(token_offset, head_dim)
                : cached_keys.subspan(cache_offset + p * head_dim, head_dim);
            double dot = 0.0;
            for (std::size_t d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(query[d]) * key[d];
            }
            scores[p] = dot * static_cast<double>(scale);
        }
        stable_softmax_double(scores, probabilities);
        for (std::size_t d = 0; d < head_dim; ++d) {
            double sum = probabilities[pos] * v[token_offset + d];
            for (std::size_t p = 0; p < pos; ++p) {
                sum += probabilities[p] * cached_values[cache_offset + p * head_dim + d];
            }
            output[head * head_dim + d] = measurement.narrow(sum);
        }
    }
    const auto status = measurement.finish(diagnostics);
    if (status != AttentionStatus::Success) return status;

    const auto per_kind = cached_keys.size();
    auto keys = std::span(cache.data_).subspan(layer * 2 * per_kind, per_kind);
    auto values = std::span(cache.data_).subspan((layer * 2 + 1) * per_kind, per_kind);
    for (std::size_t head = 0; head < num_kv_heads; ++head) {
        const auto offset = head * kv_stride + pos * head_dim;
        std::ranges::copy(std::span(k_rope).subspan(head * head_dim, head_dim), keys.subspan(offset, head_dim).begin());
        std::ranges::copy(v.subspan(head * head_dim, head_dim), values.subspan(offset, head_dim).begin());
    }
    std::ranges::copy(output, out.begin());
    cache.seq_lens_[layer] = pos + 1;
    return status;
}

// =====================================================================
// attention_prefill_f32 (with is_causal support)
// =====================================================================

AttentionStatus attention_prefill_f32(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<float> out,
    std::size_t seq_len,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float scale,
    bool is_causal,
    AttentionResult* diagnostics) {

    Measurement measurement;

    // Validation
    if (head_dim % 2 != 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || seq_len == 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (num_heads % num_kv_heads != 0) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }
    if (product_overflows(num_heads, head_dim) || product_overflows(num_kv_heads, head_dim) ||
        product_overflows(seq_len, num_heads * head_dim) ||
        product_overflows(seq_len, num_kv_heads * head_dim)) {
        return measurement.finish(diagnostics, AttentionStatus::Overflow);
    }
    const std::size_t expected_q = seq_len * num_heads * head_dim;
    const std::size_t expected_kv = seq_len * num_kv_heads * head_dim;
    if (q.size() != expected_q) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (k.size() != expected_kv) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (v.size() != expected_kv) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (out.size() != expected_q) {
        return measurement.finish(diagnostics, AttentionStatus::DimensionMismatch);
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return measurement.finish(diagnostics, AttentionStatus::InvalidArgument);
    }

    // Check for non-finite inputs
    for (float val : q) measurement.observe(val);
    for (float val : k) measurement.observe(val);
    for (float val : v) measurement.observe(val);

    if (measurement.nonfinite_input) return measurement.finish(diagnostics);

    // Precompute inverse frequencies for RoPE
    std::vector<double> inv_freq;
    compute_inv_freq(inv_freq, head_dim);

    // Apply RoPE to all positions (NeoX convention)
    std::vector<float> q_rope(q.begin(), q.end());
    std::vector<float> k_rope(k.begin(), k.end());

    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        for (std::size_t h = 0; h < num_heads; ++h) {
            std::span<float> head_q(q_rope.data() + (pos * num_heads + h) * head_dim, head_dim);
            apply_rope_head(head_q, head_dim, pos, inv_freq, measurement);
        }
        for (std::size_t h = 0; h < num_kv_heads; ++h) {
            std::span<float> head_k(k_rope.data() + (pos * num_kv_heads + h) * head_dim, head_dim);
            apply_rope_head(head_k, head_dim, pos, inv_freq, measurement);
        }
    }

    if (measurement.overflow) return measurement.finish(diagnostics);

    // Grouped-query attention computation
    const std::size_t group_size = num_heads / num_kv_heads;
    std::vector<double> scores(seq_len);
    std::vector<double> probs(seq_len);
    std::vector<float> output(out.size());

    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        const std::size_t max_p = is_causal ? pos : (seq_len - 1);
        for (std::size_t h = 0; h < num_heads; ++h) {
            const std::size_t kv_head = h / group_size;
            const float* q_ptr = q_rope.data() + (pos * num_heads + h) * head_dim;

            // Compute attention scores (causal: only up to pos; non-causal: all positions)
            for (std::size_t p = 0; p <= max_p; ++p) {
                double sum = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    const float k_val = k_rope[(p * num_kv_heads + kv_head) * head_dim + d];
                    sum += static_cast<double>(q_ptr[d]) * static_cast<double>(k_val);
                }
                scores[p] = sum * static_cast<double>(scale);
            }

            // Softmax
            stable_softmax_double(std::span(scores).first(max_p + 1), probs);

            // Weighted sum of values
            float* out_ptr = output.data() + (pos * num_heads + h) * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                double sum = 0.0;
                for (std::size_t p = 0; p <= max_p; ++p) {
                    const float v_val = v[(p * num_kv_heads + kv_head) * head_dim + d];
                    sum += probs[p] * static_cast<double>(v_val);
                }
                out_ptr[d] = measurement.narrow(sum);
            }


        }
    }

    const auto status = measurement.finish(diagnostics);
    if (status == AttentionStatus::Success) std::ranges::copy(output, out.begin());
    return status;
}

} // namespace lion::qwen3
