#include "lion/qwen3_attention.hpp"
#include <gtest/gtest.h>
#include <vector>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <algorithm>

using namespace lion::qwen3;

namespace {

// =====================================================================
// Test Helpers
// =====================================================================

// Generate random float in range [min, max]
float rand_float(float min, float max) {
    static std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(min, max);
    return dist(gen);
}

// Fill span with random values
void fill_random(std::span<float> data, float min = -1.0f, float max = 1.0f) {
    for (float& v : data) v = rand_float(min, max);
}

// Compare two spans with absolute and relative tolerance
void expect_close(std::span<const float> a, std::span<const float> b,
                  float abs_tol = kAbsTolAttentionF32, float rel_tol = kRelTolAttentionF32) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        float diff = std::abs(a[i] - b[i]);
        float allowed = abs_tol + rel_tol * std::abs(b[i]);
        EXPECT_LE(diff, allowed) << "At index " << i << ": " << a[i] << " vs " << b[i];
    }
}

// Reference RoPE in double precision (NeoX convention)
std::vector<double> ref_rope(std::span<const float> x, std::size_t head_dim, std::size_t position) {
    constexpr double base = 1000000.0;
    std::vector<double> out(x.size());
    const std::size_t half_dim = head_dim / 2;
    for (std::size_t h = 0; h < x.size() / head_dim; ++h) {
        for (std::size_t i = 0; i < half_dim; ++i) {
            const double freq = std::pow(base, -static_cast<double>(2 * i) / static_cast<double>(head_dim)) * position;
            const double cos_val = std::cos(freq);
            const double sin_val = std::sin(freq);
            const std::size_t idx1 = h * head_dim + i;
            const std::size_t idx2 = h * head_dim + i + half_dim;
            const double x1 = static_cast<double>(x[idx1]);
            const double x2 = static_cast<double>(x[idx2]);
            out[idx1] = x1 * cos_val - x2 * sin_val;
            out[idx2] = x1 * sin_val + x2 * cos_val;
        }
    }
    return out;
}

// Apply RoPE inplace (NeoX convention) for reference
void apply_rope_inplace(std::span<float> q, std::span<float> k,
                        std::size_t num_heads, std::size_t num_kv_heads,
                        std::size_t head_dim, std::size_t position) {
    constexpr double base = 1000000.0;
    const std::size_t half_dim = head_dim / 2;
    for (std::size_t h = 0; h < num_heads; ++h) {
        for (std::size_t i = 0; i < half_dim; ++i) {
            const double freq = std::pow(base, -static_cast<double>(2 * i) / static_cast<double>(head_dim)) * position;
            const double cos_val = std::cos(freq);
            const double sin_val = std::sin(freq);
            const std::size_t idx1 = h * head_dim + i;
            const std::size_t idx2 = h * head_dim + i + half_dim;
            const float x1 = q[idx1];
            const float x2 = q[idx2];
            q[idx1] = static_cast<float>(x1 * cos_val - x2 * sin_val);
            q[idx2] = static_cast<float>(x1 * sin_val + x2 * cos_val);
        }
    }
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
        for (std::size_t i = 0; i < half_dim; ++i) {
            const double freq = std::pow(base, -static_cast<double>(2 * i) / static_cast<double>(head_dim)) * position;
            const double cos_val = std::cos(freq);
            const double sin_val = std::sin(freq);
            const std::size_t idx1 = h * head_dim + i;
            const std::size_t idx2 = h * head_dim + i + half_dim;
            const float x1 = k[idx1];
            const float x2 = k[idx2];
            k[idx1] = static_cast<float>(x1 * cos_val - x2 * sin_val);
            k[idx2] = static_cast<float>(x1 * sin_val + x2 * cos_val);
        }
    }
}

// Reference RMSNorm per head in double precision
void ref_rmsnorm_head(std::span<float> head_data, std::span<const float> weight,
                      std::size_t head_dim, float eps) {
    double sum_sq = 0.0;
    for (std::size_t d = 0; d < head_dim; ++d) {
        const double val = static_cast<double>(head_data[d]);
        sum_sq += val * val;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(head_dim) + static_cast<double>(eps));
    for (std::size_t d = 0; d < head_dim; ++d) {
        const double scale = weight.empty() ? 1.0 : static_cast<double>(weight[d]);
        head_data[d] = static_cast<float>(scale * (static_cast<double>(head_data[d]) / rms));
    }
}

std::vector<double> ref_qk_rmsnorm(std::span<const float> q,
                                   std::span<const float> k,
                                   std::span<const float> q_weight,
                                   std::span<const float> k_weight,
                                   std::size_t num_heads,
                                   std::size_t num_kv_heads,
                                   std::size_t head_dim,
                                   float eps) {
    std::vector<double> q_out(q.size());
    std::vector<double> k_out(k.size());

    for (std::size_t h = 0; h < num_heads; ++h) {
        std::span<const float> head_q(q.data() + h * head_dim, head_dim);
        std::span<const float> head_w(q_weight.empty() ? std::span<const float>() :
                                     std::span<const float>(q_weight.data() + h * head_dim, head_dim));
        std::vector<float> head_q_f32(head_q.begin(), head_q.end());
        ref_rmsnorm_head(head_q_f32, head_w, head_dim, eps);
        for (std::size_t d = 0; d < head_dim; ++d) {
            q_out[h * head_dim + d] = static_cast<double>(head_q_f32[d]);
        }
    }

    for (std::size_t h = 0; h < num_kv_heads; ++h) {
        std::span<const float> head_k(k.data() + h * head_dim, head_dim);
        std::span<const float> head_w(k_weight.empty() ? std::span<const float>() :
                                     std::span<const float>(k_weight.data() + h * head_dim, head_dim));
        std::vector<float> head_k_f32(head_k.begin(), head_k.end());
        ref_rmsnorm_head(head_k_f32, head_w, head_dim, eps);
        for (std::size_t d = 0; d < head_dim; ++d) {
            k_out[h * head_dim + d] = static_cast<double>(head_k_f32[d]);
        }
    }

    std::vector<double> out;
    out.reserve(q_out.size() + k_out.size());
    out.insert(out.end(), q_out.begin(), q_out.end());
    out.insert(out.end(), k_out.begin(), k_out.end());
    return out;
}

// Reference attention step in double precision (interleaved RoPE)
std::vector<double> ref_attention_step(std::span<const float> q,
                                       std::span<const float> k,
                                       std::span<const float> v,
                                       std::span<const float> cache_k,
                                       std::span<const float> cache_v,
                                       std::size_t pos,
                                       std::size_t num_heads,
                                       std::size_t num_kv_heads,
                                       std::size_t head_dim,
                                       std::size_t max_seq_len,
                                       float scale) {
    const std::size_t group_size = num_heads / num_kv_heads;
    std::vector<double> out(static_cast<std::size_t>(num_heads) * head_dim);

    // Build full K, V from cache up to pos (inclusive)
    std::vector<double> full_k(static_cast<std::size_t>(num_kv_heads) * (pos + 1) * head_dim);
    std::vector<double> full_v(static_cast<std::size_t>(num_kv_heads) * (pos + 1) * head_dim);

    for (std::size_t h = 0; h < num_kv_heads; ++h) {
        for (std::size_t p = 0; p <= pos; ++p) {
            const float* cache_k_ptr = cache_k.data() + (h * max_seq_len + p) * head_dim;
            const float* cache_v_ptr = cache_v.data() + (h * max_seq_len + p) * head_dim;
            double* full_k_ptr = full_k.data() + (h * (pos + 1) + p) * head_dim;
            double* full_v_ptr = full_v.data() + (h * (pos + 1) + p) * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                full_k_ptr[d] = static_cast<double>(cache_k_ptr[d]);
                full_v_ptr[d] = static_cast<double>(cache_v_ptr[d]);
            }
        }
    }

    // Apply RoPE to q for current position (matching implementation)
    std::vector<float> q_rope(q.begin(), q.end());
    apply_rope_inplace(q_rope, std::span<float>(), num_heads, 0, head_dim, pos);

    for (std::size_t h = 0; h < num_heads; ++h) {
        const std::size_t kv_head = h / group_size;
        const float* q_ptr = q_rope.data() + h * head_dim;
        const double* k_cache = full_k.data() + kv_head * (pos + 1) * head_dim;
        const double* v_cache = full_v.data() + kv_head * (pos + 1) * head_dim;

        std::vector<double> scores(pos + 1);
        for (std::size_t p = 0; p <= pos; ++p) {
            double sum = 0.0;
            for (std::size_t d = 0; d < head_dim; ++d) {
                sum += static_cast<double>(q_ptr[d]) * k_cache[p * head_dim + d];
            }
            scores[p] = sum * static_cast<double>(scale);
        }

        // Softmax
        double max_val = -std::numeric_limits<double>::infinity();
        for (double s : scores) max_val = std::max(max_val, s);
        double sum_exp = 0.0;
        for (std::size_t p = 0; p <= pos; ++p) {
            scores[p] = std::exp(scores[p] - max_val);
            sum_exp += scores[p];
        }
        for (std::size_t p = 0; p <= pos; ++p) {
            scores[p] /= sum_exp;
        }

        double* out_ptr = out.data() + h * head_dim;
        for (std::size_t d = 0; d < head_dim; ++d) {
            double sum = 0.0;
            for (std::size_t p = 0; p <= pos; ++p) {
                sum += scores[p] * v_cache[p * head_dim + d];
            }
            out_ptr[d] = sum;
        }
    }
    return out;
}

// Reference prefill in double precision (interleaved RoPE, causal or non-causal)
std::vector<double> ref_prefill(std::span<const float> q,
                                std::span<const float> k,
                                std::span<const float> v,
                                std::size_t seq_len,
                                std::size_t num_heads,
                                std::size_t num_kv_heads,
                                std::size_t head_dim,
                                float scale,
                                bool is_causal) {
    const std::size_t group_size = num_heads / num_kv_heads;
    std::vector<double> out(seq_len * num_heads * head_dim);

    // Apply RoPE to all positions (NeoX convention)
    std::vector<float> q_rope(q.begin(), q.end());
    std::vector<float> k_rope(k.begin(), k.end());
    constexpr double base = 1000000.0;
    const std::size_t half_dim = head_dim / 2;
    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        const double pos_d = static_cast<double>(pos);
        for (std::size_t h = 0; h < num_heads; ++h) {
            for (std::size_t i = 0; i < half_dim; ++i) {
                const double freq = std::pow(base, -static_cast<double>(2 * i) / static_cast<double>(head_dim)) * pos_d;
                const double cos_val = std::cos(freq);
                const double sin_val = std::sin(freq);
                const std::size_t idx1 = (pos * num_heads + h) * head_dim + i;
                const std::size_t idx2 = (pos * num_heads + h) * head_dim + i + half_dim;
                const float x1 = q_rope[idx1];
                const float x2 = q_rope[idx2];
                q_rope[idx1] = static_cast<float>(x1 * cos_val - x2 * sin_val);
                q_rope[idx2] = static_cast<float>(x1 * sin_val + x2 * cos_val);
            }
        }
        for (std::size_t h = 0; h < num_kv_heads; ++h) {
            for (std::size_t i = 0; i < half_dim; ++i) {
                const double freq = std::pow(base, -static_cast<double>(2 * i) / static_cast<double>(head_dim)) * pos_d;
                const double cos_val = std::cos(freq);
                const double sin_val = std::sin(freq);
                const std::size_t idx1 = (pos * num_kv_heads + h) * head_dim + i;
                const std::size_t idx2 = (pos * num_kv_heads + h) * head_dim + i + half_dim;
                const float x1 = k_rope[idx1];
                const float x2 = k_rope[idx2];
                k_rope[idx1] = static_cast<float>(x1 * cos_val - x2 * sin_val);
                k_rope[idx2] = static_cast<float>(x1 * sin_val + x2 * cos_val);
            }
        }
    }

    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        const std::size_t max_p = is_causal ? pos : (seq_len - 1);
        for (std::size_t h = 0; h < num_heads; ++h) {
            const std::size_t kv_head = h / group_size;
            const float* q_ptr = q_rope.data() + (pos * num_heads + h) * head_dim;

            std::vector<double> scores(max_p + 1);
            for (std::size_t p = 0; p <= max_p; ++p) {
                double sum = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    const float k_val = k_rope[(p * num_kv_heads + kv_head) * head_dim + d];
                    sum += static_cast<double>(q_ptr[d]) * static_cast<double>(k_val);
                }
                scores[p] = sum * static_cast<double>(scale);
            }

            double max_val = -std::numeric_limits<double>::infinity();
            for (double s : scores) max_val = std::max(max_val, s);
            double sum_exp = 0.0;
            for (std::size_t p = 0; p <= max_p; ++p) {
                scores[p] = std::exp(scores[p] - max_val);
                sum_exp += scores[p];
            }
            for (std::size_t p = 0; p <= max_p; ++p) {
                scores[p] /= sum_exp;
            }

            double* out_ptr = out.data() + (pos * num_heads + h) * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                double sum = 0.0;
                for (std::size_t p = 0; p <= max_p; ++p) {
                    const float v_val = v[(p * num_kv_heads + kv_head) * head_dim + d];
                    sum += scores[p] * static_cast<double>(v_val);
                }
                out_ptr[d] = sum;
            }
        }
    }
    return out;
}

// =====================================================================
// KVCache Tests
// =====================================================================

TEST(Qwen3AttentionTest, KVCache_Construction) {
    KVCache cache(2, 4, 128, 64);
    EXPECT_EQ(cache.num_layers(), 2u);
    EXPECT_EQ(cache.num_kv_heads(), 4u);
    EXPECT_EQ(cache.max_seq_len(), 128u);
    EXPECT_EQ(cache.head_dim(), 64u);
    EXPECT_EQ(cache.capacity(), 128u);
    EXPECT_EQ(cache.sequence_length(0), 0u);
    EXPECT_EQ(cache.sequence_length(1), 0u);
}

TEST(Qwen3AttentionTest, KVCache_KeysValuesSpans) {
    KVCache cache(1, 2, 4, 8);
    auto k = cache.keys(0);
    auto v = cache.values(0);
    EXPECT_EQ(k.size(), 2u * 4u * 8u);
    EXPECT_EQ(v.size(), 2u * 4u * 8u);
    for (float x : k) EXPECT_FLOAT_EQ(x, 0.0f);
    for (float x : v) EXPECT_FLOAT_EQ(x, 0.0f);
}

TEST(Qwen3AttentionTest, KVCache_LayerAccess) {
    KVCache cache(3, 2, 8, 16);
    auto k0 = cache.keys(0);
    auto k1 = cache.keys(1);
    auto k2 = cache.keys(2);
    EXPECT_EQ(k0.size(), k1.size());
    EXPECT_EQ(k1.size(), k2.size());
    EXPECT_NE(k0.data(), k1.data());
    EXPECT_NE(k1.data(), k2.data());
}

// =====================================================================
// Q/K RMSNorm Tests
// =====================================================================

TEST(Qwen3AttentionTest, QKRMSNorm_Basic) {
    const std::size_t num_heads = 4;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 8;
    const float eps = 1e-6f;

    std::vector<float> q(num_heads * head_dim);
    std::vector<float> k(num_kv_heads * head_dim);
    fill_random(q);
    fill_random(k);

    std::vector<float> q_copy = q;
    std::vector<float> k_copy = k;

    AttentionResult diag;
    AttentionStatus status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, eps, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref = ref_qk_rmsnorm(q_copy, k_copy, {}, {}, num_heads, num_kv_heads, head_dim, eps);
    for (std::size_t i = 0; i < q.size(); ++i) {
        EXPECT_NEAR(q[i], ref[i], kAbsTolAttentionF32);
    }
    for (std::size_t i = 0; i < k.size(); ++i) {
        EXPECT_NEAR(k[i], ref[q.size() + i], kAbsTolAttentionF32);
    }
}

TEST(Qwen3AttentionTest, QKRMSNorm_WithWeights) {
    const std::size_t num_heads = 2;
    const std::size_t num_kv_heads = 1;
    const std::size_t head_dim = 4;
    const float eps = 1e-6f;

    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> q_weight(num_heads * head_dim, 2.0f);
    std::vector<float> k_weight(num_kv_heads * head_dim, 0.5f);

    AttentionResult diag;
    AttentionStatus status = qk_rmsnorm_f32(q, k, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref = ref_qk_rmsnorm(std::span<const float>(q), std::span<const float>(k),
                              q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps);
    for (std::size_t i = 0; i < q.size(); ++i) {
        EXPECT_NEAR(q[i], ref[i], kAbsTolAttentionF32);
    }
    for (std::size_t i = 0; i < k.size(); ++i) {
        EXPECT_NEAR(k[i], ref[q.size() + i], kAbsTolAttentionF32);
    }
}

TEST(Qwen3AttentionTest, QKRMSNorm_EmptyWeight) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> q_weight; // empty = identity
    std::vector<float> k_weight; // empty = identity
    const float eps = 1e-6f;

    AttentionResult diag;
    AttentionStatus status = qk_rmsnorm_f32(q, k, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    // With empty weights, should be equivalent to no weights
    auto ref = ref_qk_rmsnorm(std::span<const float>(q), std::span<const float>(k),
                              {}, {}, num_heads, num_kv_heads, head_dim, eps);
    for (std::size_t i = 0; i < q.size(); ++i) {
        EXPECT_NEAR(q[i], ref[i], kAbsTolAttentionF32);
    }
}

TEST(Qwen3AttentionTest, QKRMSNorm_InvalidEps) {
    const std::size_t num_heads = 1, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(4), k(4);
    fill_random(q); fill_random(k);
    AttentionResult diag;

    AttentionStatus status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, 0.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);

    status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, -1.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);

    status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, std::numeric_limits<float>::quiet_NaN(), &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);
}

TEST(Qwen3AttentionTest, QKRMSNorm_DimensionMismatch) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(16), k(4); // q too large
    AttentionResult diag;

    AttentionStatus status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, 1e-6f, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);

    q.resize(8); k.resize(8); // k too large
    status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, 1e-6f, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);

    std::vector<float> q_weight(3); // weight wrong size
    status = qk_rmsnorm_f32(q, k, q_weight, {}, num_heads, num_kv_heads, head_dim, 1e-6f, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);
}

TEST(Qwen3AttentionTest, QKRMSNorm_NaNInput) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f,
                            5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {1.0f, 2.0f, 3.0f, 4.0f};
    AttentionResult diag;

    AttentionStatus status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, 1e-6f, &diag);
    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(Qwen3AttentionTest, QKRMSNorm_InfInput) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f,
                            5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {1.0f, std::numeric_limits<float>::infinity(), 3.0f, 4.0f};
    AttentionResult diag;

    AttentionStatus status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, 1e-6f, &diag);
    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
}

TEST(Qwen3AttentionTest, QKRMSNorm_NoDiagnostics) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(8, 1.0f), k(4, 1.0f);
    AttentionStatus status = qk_rmsnorm_f32(q, k, {}, {}, num_heads, num_kv_heads, head_dim, 1e-6f, nullptr);
    EXPECT_EQ(status, AttentionStatus::Success);
}

// =====================================================================
// RoPE Tests (Interleaved Convention)
// =====================================================================

TEST(Qwen3AttentionTest, RoPE_Basic) {
    const std::size_t num_heads = 4;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 8;
    const std::size_t position = 5;

    std::vector<float> q(num_heads * head_dim);
    std::vector<float> k(num_kv_heads * head_dim);
    fill_random(q);
    fill_random(k);

    std::vector<float> q_copy = q;
    std::vector<float> k_copy = k;

    AttentionResult diag;
    AttentionStatus status = apply_rope_f32(q, k, num_heads, num_kv_heads, head_dim, position, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref_q = ref_rope(q_copy, head_dim, position);
    auto ref_k = ref_rope(k_copy, head_dim, position);

    for (std::size_t i = 0; i < q.size(); ++i) {
        EXPECT_NEAR(q[i], ref_q[i], kAbsTolAttentionF32);
    }
    for (std::size_t i = 0; i < k.size(); ++i) {
        EXPECT_NEAR(k[i], ref_k[i], kAbsTolAttentionF32);
    }
    EXPECT_LE(diag.max_abs_error, kAbsTolAttentionF32);
    EXPECT_LE(diag.max_rel_error, kRelTolAttentionF32);
}

TEST(Qwen3AttentionTest, RoPE_PositionZero) {
    const std::size_t num_heads = 2;
    const std::size_t num_kv_heads = 1;
    const std::size_t head_dim = 4;
    const std::size_t position = 0;

    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {0.5f, 1.5f, 2.5f, 3.5f};

    AttentionResult diag;
    AttentionStatus status = apply_rope_f32(q, k, num_heads, num_kv_heads, head_dim, position, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    std::vector<float> expected_q = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> expected_k = {0.5f, 1.5f, 2.5f, 3.5f};
    expect_close(q, expected_q);
    expect_close(k, expected_k);
}

TEST(Qwen3AttentionTest, RoPE_OddHeadDim_Invalid) {
    std::vector<float> q(4), k(4);
    AttentionResult diag;
    AttentionStatus status = apply_rope_f32(q, k, 1, 1, 3, 0, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);
}

TEST(Qwen3AttentionTest, RoPE_DimensionMismatch) {
    std::vector<float> q(8), k(4);
    AttentionResult diag;
    AttentionStatus status = apply_rope_f32(q, k, 1, 1, 8, 0, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);
}

TEST(Qwen3AttentionTest, RoPE_NaNInput) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f,
                            5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {0.5f, 1.5f, 2.5f, 3.5f};

    AttentionResult diag;
    AttentionStatus status = apply_rope_f32(q, k, num_heads, num_kv_heads, head_dim, 0, &diag);

    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(Qwen3AttentionTest, RoPE_InfInput) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f,
                            5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {0.5f, std::numeric_limits<float>::infinity(), 2.5f, 3.5f};

    AttentionResult diag;
    AttentionStatus status = apply_rope_f32(q, k, num_heads, num_kv_heads, head_dim, 0, &diag);

    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
}

TEST(Qwen3AttentionTest, RoPE_NoDiagnostics) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(num_heads * head_dim, 1.0f);
    std::vector<float> k(num_kv_heads * head_dim, 0.5f);

    AttentionStatus status = apply_rope_f32(q, k, num_heads, num_kv_heads, head_dim, 5, nullptr);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_NE(q[0], 1.0f);
}

// =====================================================================
// Attention Step Tests
// =====================================================================

TEST(Qwen3AttentionTest, AttentionStep_Basic) {
    const std::size_t num_heads = 4;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 8;
    const std::size_t max_seq_len = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    KVCache cache(1, num_kv_heads, max_seq_len, head_dim);

    std::vector<float> q(num_heads * head_dim);
    std::vector<float> k(num_kv_heads * head_dim);
    std::vector<float> v(num_kv_heads * head_dim);
    std::vector<float> out(num_heads * head_dim);
    fill_random(q);
    fill_random(k);
    fill_random(v);

    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0,
                                                num_heads, num_kv_heads, head_dim, scale, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
    EXPECT_EQ(cache.sequence_length(0), 1u);

    // Note: Reference comparison would need RoPE applied to inputs first
    // We test equivalence with prefill instead
}

TEST(Qwen3AttentionTest, AttentionStep_MultiplePositions) {
    const std::size_t num_heads = 4;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 8;
    const std::size_t max_seq_len = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    KVCache cache(1, num_kv_heads, max_seq_len, head_dim);

    for (std::size_t pos = 0; pos < 5; ++pos) {
        std::vector<float> q(num_heads * head_dim);
        std::vector<float> k(num_kv_heads * head_dim);
        std::vector<float> v(num_kv_heads * head_dim);
        std::vector<float> out(num_heads * head_dim);
        fill_random(q);
        fill_random(k);
        fill_random(v);

        AttentionResult diag;
        AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, pos,
                                                    num_heads, num_kv_heads, head_dim, scale, &diag);

        EXPECT_EQ(status, AttentionStatus::Success);
        EXPECT_FALSE(diag.has_nan);
        EXPECT_FALSE(diag.has_inf);
        EXPECT_EQ(cache.sequence_length(0), pos + 1);
    }
}

TEST(Qwen3AttentionTest, AttentionStep_GroupedQuery) {
    const std::size_t num_heads = 8;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 16;
    const std::size_t max_seq_len = 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    KVCache cache(1, num_kv_heads, max_seq_len, head_dim);

    std::vector<float> q(num_heads * head_dim);
    std::vector<float> k(num_kv_heads * head_dim);
    std::vector<float> v(num_kv_heads * head_dim);
    std::vector<float> out(num_heads * head_dim);
    fill_random(q);
    fill_random(k);
    fill_random(v);

    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0,
                                                num_heads, num_kv_heads, head_dim, scale, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_EQ(cache.sequence_length(0), 1u);
}

TEST(Qwen3AttentionTest, AttentionStep_SingleHead) {
    const std::size_t num_heads = 1;
    const std::size_t num_kv_heads = 1;
    const std::size_t head_dim = 4;
    const std::size_t max_seq_len = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    KVCache cache(1, num_kv_heads, max_seq_len, head_dim);

    std::vector<float> q = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> k = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> v = {2.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> out(num_heads * head_dim);

    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0,
                                                num_heads, num_kv_heads, head_dim, scale, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_NEAR(out[0], 2.0f, kAbsTolAttentionF32);
    EXPECT_NEAR(out[1], 0.0f, kAbsTolAttentionF32);
    EXPECT_NEAR(out[2], 0.0f, kAbsTolAttentionF32);
    EXPECT_NEAR(out[3], 0.0f, kAbsTolAttentionF32);
}

TEST(Qwen3AttentionTest, AttentionStep_CacheCapacityExceeded) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4, max_seq_len = 2;
    KVCache cache(1, num_kv_heads, max_seq_len, head_dim);

    std::vector<float> q(num_heads * head_dim);
    std::vector<float> k(num_kv_heads * head_dim);
    std::vector<float> v(num_kv_heads * head_dim);
    std::vector<float> out(num_heads * head_dim);
    fill_random(q); fill_random(k); fill_random(v);

    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 2,
                                                num_heads, num_kv_heads, head_dim, 1.0f, &diag);

    EXPECT_EQ(status, AttentionStatus::CacheCapacityExceeded);
}

TEST(Qwen3AttentionTest, AttentionStep_InvalidLayer) {
    KVCache cache(1, 1, 8, 4);
    std::vector<float> q(4), k(4), v(4), out(4);
    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 1, 0, 1, 1, 4, 1.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);
}

TEST(Qwen3AttentionTest, AttentionStep_InvalidScale) {
    KVCache cache(1, 1, 8, 4);
    std::vector<float> q(4), k(4), v(4), out(4);
    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 4, 0.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);

    status = attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 4, -1.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);

    status = attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 4, std::numeric_limits<float>::quiet_NaN(), &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);
}

TEST(Qwen3AttentionTest, AttentionStep_DimensionMismatch) {
    KVCache cache(1, 2, 8, 4);
    std::vector<float> q(8), k(8), v(4), out(8);
    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0, 2, 2, 4, 1.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);
}

TEST(Qwen3AttentionTest, AttentionStep_NaNInput) {
    KVCache cache(1, 1, 8, 4);
    std::vector<float> q = {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
    std::vector<float> k = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> v = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> out(4);
    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 4, 1.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(Qwen3AttentionTest, AttentionStep_InfInput) {
    KVCache cache(1, 1, 8, 4);
    std::vector<float> q = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> k = {std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0.0f};
    std::vector<float> v = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> out(4);
    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 4, 1.0f, &diag);
    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
}

TEST(Qwen3AttentionTest, AttentionStep_NoDiagnostics) {
    KVCache cache(1, 1, 8, 4);
    std::vector<float> q(4, 1.0f), k(4, 0.5f), v(4, 2.0f), out(4);
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 4, 1.0f, nullptr);
    EXPECT_EQ(status, AttentionStatus::Success);
}

TEST(Qwen3AttentionTest, AttentionStep_IncrementalEquivalence) {
    const std::size_t num_heads = 4;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 8;
    const std::size_t max_seq_len = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const std::size_t seq_len = 4;
    std::vector<std::vector<float>> q_seq(seq_len), k_seq(seq_len), v_seq(seq_len);
    for (std::size_t i = 0; i < seq_len; ++i) {
        q_seq[i].resize(num_heads * head_dim);
        k_seq[i].resize(num_kv_heads * head_dim);
        v_seq[i].resize(num_kv_heads * head_dim);
        fill_random(q_seq[i]);
        fill_random(k_seq[i]);
        fill_random(v_seq[i]);
    }

    // Run incremental
    KVCache cache_inc(1, num_kv_heads, max_seq_len, head_dim);
    std::vector<std::vector<float>> out_inc(seq_len);
    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        out_inc[pos].resize(num_heads * head_dim);
        AttentionResult diag;
        AttentionStatus status = attention_step_f32(q_seq[pos], k_seq[pos], v_seq[pos], out_inc[pos],
                                                    cache_inc, 0, pos, num_heads, num_kv_heads, head_dim, scale, &diag);
        EXPECT_EQ(status, AttentionStatus::Success);
    }

    // Run prefill
    std::vector<float> q_all(seq_len * num_heads * head_dim);
    std::vector<float> k_all(seq_len * num_kv_heads * head_dim);
    std::vector<float> v_all(seq_len * num_kv_heads * head_dim);
    std::vector<float> out_prefill(seq_len * num_heads * head_dim);
    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        std::copy(q_seq[pos].begin(), q_seq[pos].end(), q_all.begin() + pos * num_heads * head_dim);
        std::copy(k_seq[pos].begin(), k_seq[pos].end(), k_all.begin() + pos * num_kv_heads * head_dim);
        std::copy(v_seq[pos].begin(), v_seq[pos].end(), v_all.begin() + pos * num_kv_heads * head_dim);
    }

    AttentionResult diag_prefill;
    AttentionStatus status = attention_prefill_f32(q_all, k_all, v_all, out_prefill,
                                                   seq_len, num_heads, num_kv_heads, head_dim, scale, true, &diag_prefill);
    EXPECT_EQ(status, AttentionStatus::Success);

    // Compare incremental vs prefill
    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        for (std::size_t i = 0; i < num_heads * head_dim; ++i) {
            const float inc = out_inc[pos][i];
            const float pre = out_prefill[pos * num_heads * head_dim + i];
            EXPECT_NEAR(inc, pre, kAbsTolAttentionF32 + kRelTolAttentionF32 * std::abs(pre))
                << "Mismatch at pos=" << pos << ", idx=" << i;
        }
    }
}

// =====================================================================
// Prefill Tests (with is_causal)
// =====================================================================

TEST(Qwen3AttentionTest, Prefill_Basic) {
    const std::size_t seq_len = 4;
    const std::size_t num_heads = 4;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q(seq_len * num_heads * head_dim);
    std::vector<float> k(seq_len * num_kv_heads * head_dim);
    std::vector<float> v(seq_len * num_kv_heads * head_dim);
    std::vector<float> out(seq_len * num_heads * head_dim);
    fill_random(q);
    fill_random(k);
    fill_random(v);

    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, scale, true, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref = ref_prefill(q, k, v, seq_len, num_heads, num_kv_heads, head_dim, scale, true);
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], ref[i], kAbsTolAttentionF32 + kRelTolAttentionF32 * std::abs(ref[i]));
    }
}

TEST(Qwen3AttentionTest, Prefill_NoCausal) {
    const std::size_t seq_len = 3;
    const std::size_t num_heads = 2;
    const std::size_t num_kv_heads = 1;
    const std::size_t head_dim = 4;
    const float scale = 1.0f;

    std::vector<float> q(seq_len * num_heads * head_dim, 1.0f);
    std::vector<float> k(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> v(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> out(seq_len * num_heads * head_dim);

    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, scale, false, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    // Without causal mask, all positions attend to all positions
    for (float val : out) {
        EXPECT_NEAR(val, 1.0f, 1e-4f);
    }
}

TEST(Qwen3AttentionTest, Prefill_CausalVsNonCausal) {
    // Test that causal vs non-causal produce different results
    // Use random data - RoPE will be applied, but causal and non-causal
    // should still produce different outputs at intermediate positions
    const std::size_t seq_len = 4;
    const std::size_t num_heads = 2;
    const std::size_t num_kv_heads = 1;
    const std::size_t head_dim = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q(seq_len * num_heads * head_dim);
    std::vector<float> k(seq_len * num_kv_heads * head_dim);
    std::vector<float> v(seq_len * num_kv_heads * head_dim);
    fill_random(q);
    fill_random(k);
    fill_random(v);

    std::vector<float> out_causal(seq_len * num_heads * head_dim);
    std::vector<float> out_noncausal(seq_len * num_heads * head_dim);

    AttentionResult diag1, diag2;
    attention_prefill_f32(q, k, v, out_causal, seq_len, num_heads, num_kv_heads, head_dim, scale, true, &diag1);
    attention_prefill_f32(q, k, v, out_noncausal, seq_len, num_heads, num_kv_heads, head_dim, scale, false, &diag2);

    // Check position 1 (where causal and non-causal differ)
    // They should produce different outputs
    const std::size_t pos1 = 1 * num_heads * head_dim;
    bool differs = false;
    for (std::size_t i = 0; i < num_heads * head_dim; ++i) {
        if (std::abs(out_causal[pos1 + i] - out_noncausal[pos1 + i]) > 1e-4f) {
            differs = true;
            break;
        }
    }
    EXPECT_TRUE(differs) << "Causal and non-causal should produce different outputs at position 1";
}

TEST(Qwen3AttentionTest, Prefill_GroupedQuery) {
    const std::size_t seq_len = 5;
    const std::size_t num_heads = 8;
    const std::size_t num_kv_heads = 2;
    const std::size_t head_dim = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q(seq_len * num_heads * head_dim);
    std::vector<float> k(seq_len * num_kv_heads * head_dim);
    std::vector<float> v(seq_len * num_kv_heads * head_dim);
    std::vector<float> out(seq_len * num_heads * head_dim);
    fill_random(q);
    fill_random(k);
    fill_random(v);

    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, scale, true, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);

    auto ref = ref_prefill(q, k, v, seq_len, num_heads, num_kv_heads, head_dim, scale, true);
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], ref[i], kAbsTolAttentionF32 + kRelTolAttentionF32 * std::abs(ref[i]));
    }
}

TEST(Qwen3AttentionTest, Prefill_SingleToken) {
    const std::size_t seq_len = 1;
    const std::size_t num_heads = 2;
    const std::size_t num_kv_heads = 1;
    const std::size_t head_dim = 4;
    const float scale = 1.0f;

    std::vector<float> q = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> k = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> v = {2.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> out(8);

    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, scale, true, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_NEAR(out[0], 2.0f, kAbsTolAttentionF32);
    EXPECT_NEAR(out[4], 2.0f, kAbsTolAttentionF32);
}

TEST(Qwen3AttentionTest, Prefill_DimensionMismatch) {
    std::vector<float> q(16), k(8), v(8), out(16);
    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, 2, 1, 1, 4, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);

    q.resize(8); // correct q
    status = attention_prefill_f32(q, k, v, out, 2, 2, 1, 4, 1.0f, true, &diag);
    // This one has correct sizes, test another mismatch
    std::vector<float> k_wrong(4);
    status = attention_prefill_f32(q, k_wrong, v, out, 2, 2, 1, 4, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);

    std::vector<float> v_wrong(4);
    status = attention_prefill_f32(q, k, v_wrong, out, 2, 2, 1, 4, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);

    std::vector<float> out_wrong(8);
    status = attention_prefill_f32(q, k, v, out_wrong, 2, 2, 1, 4, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::DimensionMismatch);
}

TEST(Qwen3AttentionTest, Prefill_InvalidArguments) {
    std::vector<float> q(16), k(8), v(8), out(16);
    AttentionResult diag;

    AttentionStatus status = attention_prefill_f32(q, k, v, out, 0, 2, 1, 4, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);

    status = attention_prefill_f32(q, k, v, out, 2, 2, 1, 4, 0.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);

    status = attention_prefill_f32(q, k, v, out, 2, 3, 2, 4, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::InvalidArgument);
}

TEST(Qwen3AttentionTest, Prefill_NaNInput) {
    const std::size_t seq_len = 2, num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(seq_len * num_heads * head_dim, 1.0f);
    std::vector<float> k(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> v(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> out(seq_len * num_heads * head_dim);
    q[0] = std::numeric_limits<float>::quiet_NaN();

    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(Qwen3AttentionTest, Prefill_InfInput) {
    const std::size_t seq_len = 2, num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(seq_len * num_heads * head_dim, 1.0f);
    std::vector<float> k(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> v(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> out(seq_len * num_heads * head_dim);
    k[0] = std::numeric_limits<float>::infinity();

    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, 1.0f, true, &diag);
    EXPECT_EQ(status, AttentionStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
}

TEST(Qwen3AttentionTest, Prefill_NoDiagnostics) {
    const std::size_t seq_len = 2, num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(seq_len * num_heads * head_dim, 1.0f);
    std::vector<float> k(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> v(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> out(seq_len * num_heads * head_dim);

    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, 1.0f, true, nullptr);
    EXPECT_EQ(status, AttentionStatus::Success);
}

// =====================================================================
// Numerical Stability Tests
// =====================================================================

TEST(Qwen3AttentionTest, AttentionStep_LargeValues) {
    const std::size_t num_heads = 2, num_kv_heads = 1, head_dim = 4, max_seq_len = 8;
    KVCache cache(1, num_kv_heads, max_seq_len, head_dim);

    std::vector<float> q = {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    std::vector<float> k = {10.0f, 10.0f, 10.0f, 10.0f};
    std::vector<float> v = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> out(8);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    AttentionResult diag;
    AttentionStatus status = attention_step_f32(q, k, v, out, cache, 0, 0, num_heads, num_kv_heads, head_dim, scale, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
}

TEST(Qwen3AttentionTest, Prefill_LargeValues) {
    const std::size_t seq_len = 3, num_heads = 2, num_kv_heads = 1, head_dim = 4;
    std::vector<float> q(seq_len * num_heads * head_dim, 10.0f);
    std::vector<float> k(seq_len * num_kv_heads * head_dim, 10.0f);
    std::vector<float> v(seq_len * num_kv_heads * head_dim, 1.0f);
    std::vector<float> out(seq_len * num_heads * head_dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    AttentionResult diag;
    AttentionStatus status = attention_prefill_f32(q, k, v, out, seq_len,
                                                   num_heads, num_kv_heads, head_dim, scale, true, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
}

TEST(Qwen3AttentionTest, RoPE_SubnormalValues) {
    const std::size_t num_heads = 1, num_kv_heads = 1, head_dim = 4;
    float min_normal = std::numeric_limits<float>::min();
    float subnormal = min_normal * 0.5f;

    std::vector<float> q = {subnormal, subnormal, subnormal, subnormal};
    std::vector<float> k = {subnormal, subnormal, subnormal, subnormal};

    AttentionResult diag;
    AttentionStatus status = apply_rope_f32(q, k, num_heads, num_kv_heads, head_dim, 10, &diag);

    EXPECT_EQ(status, AttentionStatus::Success);
}

// =====================================================================
// Tolerance Tests
// =====================================================================

TEST(Qwen3AttentionTest, Tolerances_ConstantsDefined) {
    EXPECT_GT(kAbsTolAttentionF32, 0.0f);
    EXPECT_GT(kRelTolAttentionF32, 0.0f);
}

} // namespace
TEST(Qwen3AttentionTest, QKRMSNorm_SharedWeights) {
    std::vector<float> q{3, 4, 3, 4}, k{3, 4};
    const std::vector<float> weight{2, 3};
    ASSERT_EQ(qk_rmsnorm_f32(q, k, weight, weight, 2, 1, 2, 1e-6f), AttentionStatus::Success);
    const auto rms = std::sqrt(12.5 + 1e-6);
    EXPECT_NEAR(q[0], 6.0 / rms, 1e-6);
    EXPECT_NEAR(q[1], 12.0 / rms, 1e-6);
    EXPECT_FLOAT_EQ(q[0], q[2]);
    EXPECT_FLOAT_EQ(q[1], q[3]);
    EXPECT_FLOAT_EQ(q[0], k[0]);
    EXPECT_FLOAT_EQ(q[1], k[1]);
}

TEST(Qwen3AttentionTest, AttentionStep_RejectsWithoutChangingCacheOrOutput) {
    KVCache cache(1, 1, 3, 2);
    const std::vector<float> q{1, 1}, k{1, 0}, v{2, 4};
    std::vector<float> out{123, 456};
    EXPECT_EQ(attention_step_f32(q, k, v, out, cache, 0, 1, 1, 1, 2, 1),
              AttentionStatus::InvalidPosition);
    EXPECT_EQ(cache.sequence_length(0), 0u);
    ASSERT_EQ(attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 2, 1),
              AttentionStatus::Success);
    const auto keys = std::vector<float>(cache.keys(0).begin(), cache.keys(0).end());
    const auto values = std::vector<float>(cache.values(0).begin(), cache.values(0).end());
    const auto output = out;
    const std::vector<float> invalid{std::numeric_limits<float>::infinity(), 1};
    EXPECT_EQ(attention_step_f32(q, k, invalid, out, cache, 0, 1, 1, 1, 2, 1),
              AttentionStatus::NonFiniteInput);
    EXPECT_EQ(attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 2, 1),
              AttentionStatus::InvalidPosition);
    EXPECT_EQ(cache.sequence_length(0), 1u);
    EXPECT_TRUE(std::ranges::equal(cache.keys(0), keys));
    EXPECT_TRUE(std::ranges::equal(cache.values(0), values));
    EXPECT_EQ(out, output);
    cache.reset();
    EXPECT_EQ(cache.sequence_length(0), 0u);
    EXPECT_EQ(attention_step_f32(q, k, v, out, cache, 0, 0, 1, 1, 2, 1),
              AttentionStatus::Success);
    EXPECT_EQ(out, v);
}

TEST(Qwen3AttentionTest, CacheAndAttentionRejectInvalidGeometry) {
    const auto large = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(KVCache(1, large, 2, 2), std::length_error);
    EXPECT_THROW(KVCache(1, 1, 0, 2), std::invalid_argument);
    KVCache cache(1, 2, 2, 2);
    EXPECT_TRUE(cache.keys(1).empty());
    EXPECT_TRUE(cache.values(1).empty());
    const std::vector<float> q{1, 1};
    std::vector<float> out(2);
    EXPECT_EQ(attention_step_f32(q, q, q, out, cache, 0, 0, 1, 1, 2, 1),
              AttentionStatus::DimensionMismatch);
    EXPECT_EQ(attention_step_f32(q, q, q, out, cache, 0, 0, large, 1, 2, 1),
              AttentionStatus::Overflow);
    EXPECT_EQ(attention_prefill_f32(q, q, q, out, large, 1, 1, 2, 1, true),
              AttentionStatus::Overflow);
}

TEST(Qwen3AttentionTest, X64Crosses256AndIncludesPendingValue) {
    constexpr std::size_t width = 128;
    KVCache cache(1, 1, 258, width);
    const std::vector<float> zeros(width);
    std::vector<float> value(width), out(width);
    // All scores are zero. Each channel tests a different region of the cache.
    for (std::size_t pos = 0; pos < 258; ++pos) {
        value[0] = pos == 0 ? 1.0f : 0.0f;
        value[1] = pos == 256 ? 2.0f : 0.0f;
        value[2] = pos == 257 ? 4.0f : 0.0f;
        ASSERT_EQ(attention_step_f32(zeros, zeros, value, out, cache, 0, pos, 1, 1,
                                     width, 1.0f, nullptr, true), AttentionStatus::Success);
        const float inv = static_cast<float>(1.0 / static_cast<double>(pos + 1));
        EXPECT_EQ(out[0], inv);
        EXPECT_EQ(out[1], pos >= 256 ? 2 * inv : 0.0f);
        EXPECT_EQ(out[2], pos == 257 ? 4 * inv : 0.0f);
        EXPECT_EQ(cache.sequence_length(0), pos + 1);
    }
    cache.reset();
    ASSERT_EQ(attention_step_f32(zeros, zeros, zeros, out, cache, 0, 0, 1, 1,
                                 width, 1.0f, nullptr, true), AttentionStatus::Success);
    EXPECT_EQ(out, zeros);
}
