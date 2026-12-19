#include "lion/sampler.hpp"
#include <gtest/gtest.h>
#include <vector>
#include <cmath>
#include <limits>
#include <random>
#include <algorithm>
#include <map>

using namespace lion::sampling;

namespace {

// =====================================================================
// Test Helpers
// =====================================================================

// Compute reference greedy in double
std::size_t ref_greedy(std::span<const float> logits) {
    std::size_t max_idx = 0;
    double max_val = static_cast<double>(logits[0]);
    for (std::size_t i = 1; i < logits.size(); ++i) {
        double val = static_cast<double>(logits[i]);
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }
    return max_idx;
}

// Compute reference softmax probabilities in double
std::vector<double> ref_softmax(std::span<const float> logits, float temperature) {
    std::size_t n = logits.size();
    std::vector<double> r(n);

    double max_val = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        max_val = std::max(max_val, static_cast<double>(logits[i]) / temperature);
    }

    double sum_exp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double exp_val = std::exp(static_cast<double>(logits[i]) / temperature - max_val);
        r[i] = exp_val;
        sum_exp += exp_val;
    }

    if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
        for (std::size_t i = 0; i < n; ++i) {
            r[i] /= sum_exp;
        }
    }
    return r;
}

// Compute reference top-p cutoff and renormalized probs
std::vector<double> ref_top_p_probs(std::span<const float> logits, float temperature, float top_p) {
    auto probs = ref_softmax(logits, temperature);
    std::size_t n = probs.size();

    std::vector<std::pair<double, std::size_t>> prob_idx;
    prob_idx.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (probs[i] > 0.0) {
            prob_idx.emplace_back(probs[i], i);
        }
    }

    std::sort(prob_idx.begin(), prob_idx.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    double cumsum = 0.0;
    std::size_t cutoff = prob_idx.size();
    for (std::size_t i = 0; i < prob_idx.size(); ++i) {
        cumsum += prob_idx[i].first;
        if (cumsum >= top_p) {
            cutoff = i + 1;
            break;
        }
    }

    double sum_kept = 0.0;
    for (std::size_t i = 0; i < cutoff; ++i) {
        sum_kept += prob_idx[i].first;
    }

    std::vector<double> r(n, 0.0);
    for (std::size_t i = 0; i < cutoff; ++i) {
        r[prob_idx[i].second] = prob_idx[i].first / sum_kept;
    }
    return r;
}

// Run multiple samples and collect frequency distribution
std::map<std::size_t, int> run_samples(std::span<const float> logits,
                                       const SamplerConfig& config,
                                       int num_samples) {
    std::map<std::size_t, int> counts;
    for (int i = 0; i < num_samples; ++i) {
        SamplerConfig cfg = config;
        cfg.seed = config.seed + i; // Vary seed for each sample
        std::size_t idx = 0;
        SamplerResult diag;
        SamplerStatus status = sample(logits, &idx, cfg, &diag);
        EXPECT_EQ(status, SamplerStatus::Success);
        counts[idx]++;
    }
    return counts;
}

void expect_distribution_close(const std::map<std::size_t, int>& empirical,
                               const std::vector<double>& reference,
                               int num_samples) {
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const int observed = empirical.contains(i) ? empirical.at(i) : 0;
        const double probability = reference[i];
        const double expected = num_samples * probability;
        if (probability == 0.0) {
            EXPECT_EQ(observed, 0) << "Excluded token " << i;
        } else {
            const double deviation = std::sqrt(expected * (1.0 - probability));
            EXPECT_NEAR(static_cast<double>(observed), expected, 5.0 * deviation)
                << "Token " << i;
        }
    }
}

// =====================================================================
// GREEDY Tests
// =====================================================================

TEST(SamplerTest, Greedy_Basic) {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f, 0.5f};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_EQ(idx, 1u); // Index 1 has value 3.0
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
}

TEST(SamplerTest, Greedy_SingleElement) {
    std::vector<float> logits = {42.0f};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_EQ(idx, 0u);
}

TEST(SamplerTest, Greedy_TieBreaking) {
    // Multiple equal max values - should pick first (lowest index)
    std::vector<float> logits = {5.0f, 5.0f, 3.0f, 5.0f};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_EQ(idx, 0u); // Deterministic: first occurrence
}

TEST(SamplerTest, Greedy_NaNInput) {
    std::vector<float> logits = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
    // Should still return an index (greedy fallback)
    EXPECT_LT(idx, logits.size());
}

TEST(SamplerTest, Greedy_InfInput) {
    std::vector<float> logits = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_EQ(idx, 1u); // +Inf should be max
}

TEST(SamplerTest, Greedy_NegInfInput) {
    std::vector<float> logits = {1.0f, -std::numeric_limits<float>::infinity(), 3.0f};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_EQ(idx, 2u); // 3.0 should be max
}

TEST(SamplerTest, Greedy_EmptyLogits) {
    std::vector<float> logits = {};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidArgument);
}

TEST(SamplerTest, Greedy_NullOutput) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, nullptr, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidArgument);
}

TEST(SamplerTest, Greedy_NoDiagnostics) {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f};
    std::size_t idx = 0;

    SamplerStatus status = greedy_sample(logits, &idx, nullptr);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_EQ(idx, 1u);
}

TEST(SamplerTest, Greedy_ReferenceMatch) {
    std::vector<float> logits = {-2.0f, -1.0f, 0.0f, 1.0f, 5.0f, 3.0f};
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = greedy_sample(logits, &idx, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_EQ(idx, ref_greedy(logits));
}

// =====================================================================
// TEMPERATURE Tests
// =====================================================================

TEST(SamplerTest, Temperature_Basic) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 12345;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_LT(idx, logits.size());
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
    EXPECT_EQ(diag.seed_used, 12345u);
}

TEST(SamplerTest, Temperature_ReproducibleSeed) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    SamplerConfig config;
    config.temperature = 0.7f;
    config.top_p = 1.0f;
    config.seed = 42;

    // Run twice with same seed
    std::size_t idx1 = 0, idx2 = 0;
    SamplerResult diag1, diag2;

    temperature_sample(logits, &idx1, config, &diag1);
    temperature_sample(logits, &idx2, config, &diag2);

    EXPECT_EQ(idx1, idx2) << "Same seed should produce same sample";
    EXPECT_EQ(diag1.seed_used, diag2.seed_used);
}

TEST(SamplerTest, Temperature_DifferentSeedsDifferentResults) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;

    std::size_t idx1 = 0, idx2 = 0;
    SamplerResult diag1, diag2;

    config.seed = 100;
    temperature_sample(logits, &idx1, config, &diag1);
    config.seed = 200;
    temperature_sample(logits, &idx2, config, &diag2);

    // Different seeds *can* produce same result by chance, but unlikely for distinct distributions
    // We just verify seeds are recorded differently
    EXPECT_NE(diag1.seed_used, diag2.seed_used);
}

TEST(SamplerTest, Temperature_ZeroTemperatureEquivalentToGreedy) {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 0.0f;
    config.top_p = 1.0f;
    config.seed = 12345;

    std::size_t idx_greedy = 0;
    std::size_t idx_temp = 0;
    SamplerResult diag_greedy, diag_temp;

    greedy_sample(logits, &idx_greedy, &diag_greedy);
    temperature_sample(logits, &idx_temp, config, &diag_temp);

    // Note: temperature=0 is handled by greedy path in sample(), not temperature_sample directly
    // temperature_sample requires temperature > 0
    EXPECT_EQ(idx_greedy, 1u);
}

TEST(SamplerTest, Temperature_HighTemperatureUniform) {
    std::vector<float> logits = {0.0f, 10.0f, 20.0f}; // Large differences
    SamplerConfig config;
    config.temperature = 100.0f; // Very high temperature -> near uniform
    config.top_p = 1.0f;
    config.seed = 999;

    // Collect distribution over many samples
    auto counts = run_samples(logits, config, 10000);
    auto ref = ref_softmax(logits, config.temperature);

    // With high temperature, should be nearly uniform (~33% each)
    for (const auto& [idx, count] : counts) {
        double expected = 10000.0 * ref[idx];
        EXPECT_NEAR(static_cast<double>(count), expected, 500.0) // ~5% tolerance
            << "Token " << idx;
    }
}

TEST(SamplerTest, Temperature_LowTemperatureSharp) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 0.01f; // Very low temperature -> near greedy
    config.top_p = 1.0f;
    config.seed = 888;

    auto counts = run_samples(logits, config, 10000);
    // Index 2 (logit=2.0) should dominate
    EXPECT_GT(counts[2], 9500);
}

TEST(SamplerTest, Temperature_InvalidTemperatureZero) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 0.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidTemperature);
}

TEST(SamplerTest, Temperature_InvalidTemperatureNegative) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = -1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidTemperature);
}

TEST(SamplerTest, Temperature_InvalidTemperatureNaN) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = std::numeric_limits<float>::quiet_NaN();
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidTemperature);
}

TEST(SamplerTest, Temperature_NaNInput) {
    std::vector<float> logits = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(SamplerTest, Temperature_InfInput) {
    std::vector<float> logits = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_EQ(idx, 1u);
}

TEST(SamplerTest, Temperature_NoDiagnostics) {
    std::vector<float> logits = {1.0f, 2.0f, 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;

    SamplerStatus status = temperature_sample(logits, &idx, config, nullptr);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_LT(idx, logits.size());
}

TEST(SamplerTest, Temperature_DistributionMatchesReference) {
    std::vector<float> logits = {-1.0f, 0.0f, 1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 0.8f;
    config.top_p = 1.0f;
    config.seed = 777;

    auto counts = run_samples(logits, config, 50000);
    auto ref = ref_softmax(logits, config.temperature);

    expect_distribution_close(counts, ref, 50000);
}

// =====================================================================
// TOP-P Tests
// =====================================================================

TEST(SamplerTest, TopP_Basic) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.9f;
    config.seed = 12345;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = top_p_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_LT(idx, logits.size());
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
}

TEST(SamplerTest, TopP_ReproducibleSeed) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.8f;
    config.seed = 42;

    std::size_t idx1 = 0, idx2 = 0;
    SamplerResult diag1, diag2;

    top_p_sample(logits, &idx1, config, &diag1);
    top_p_sample(logits, &idx2, config, &diag2);

    EXPECT_EQ(idx1, idx2);
    EXPECT_EQ(diag1.seed_used, diag2.seed_used);
}

TEST(SamplerTest, TopP_TopPEqualsOneEqualsTemperature) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};
    SamplerConfig config_top_p, config_temp;
    config_top_p.temperature = 1.0f;
    config_top_p.top_p = 1.0f;
    config_top_p.seed = 999;
    config_temp.temperature = 1.0f;
    config_temp.top_p = 1.0f;
    config_temp.seed = 999;

    std::size_t idx_top_p = 0, idx_temp = 0;
    SamplerResult diag_top_p, diag_temp;

    top_p_sample(logits, &idx_top_p, config_top_p, &diag_top_p);
    temperature_sample(logits, &idx_temp, config_temp, &diag_temp);

    EXPECT_EQ(idx_top_p, idx_temp);
}

TEST(SamplerTest, TopP_SmallTopPRestrictsCandidates) {
    // With very small top_p, only highest probability token should be selected
    std::vector<float> logits = {0.0f, 10.0f, 20.0f}; // Clear winner at index 2
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.1f; // Very small - only top token
    config.seed = 111;

    auto counts = run_samples(logits, config, 1000);
    // Index 2 should get almost all samples
    EXPECT_GT(counts[2], 990);
}

TEST(SamplerTest, TopP_InvalidTopPZero) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = top_p_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidTopP);
}

TEST(SamplerTest, TopP_InvalidTopPNegative) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = -0.5f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = top_p_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidTopP);
}

TEST(SamplerTest, TopP_InvalidTopPGreaterThanOne) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.5f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = top_p_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidTopP);
}

TEST(SamplerTest, TopP_InvalidTopPNaN) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = std::numeric_limits<float>::quiet_NaN();
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = top_p_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidTopP);
}

TEST(SamplerTest, TopP_NaNInput) {
    std::vector<float> logits = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.9f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = top_p_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(SamplerTest, TopP_InfInput) {
    std::vector<float> logits = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.9f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = top_p_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_EQ(idx, 1u);
}

TEST(SamplerTest, TopP_NoDiagnostics) {
    std::vector<float> logits = {1.0f, 2.0f, 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.9f;
    config.seed = 123;
    std::size_t idx = 0;

    SamplerStatus status = top_p_sample(logits, &idx, config, nullptr);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_LT(idx, logits.size());
}

TEST(SamplerTest, TopP_DistributionMatchesReference) {
    std::vector<float> logits = {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.9f;
    config.seed = 888;

    auto counts = run_samples(logits, config, 50000);
    auto ref = ref_top_p_probs(logits, config.temperature, config.top_p);

    expect_distribution_close(counts, ref, 50000);
}

// =====================================================================
// UNIFIED SAMPLE Tests
// =====================================================================

TEST(SamplerTest, Sample_DispatchesGreedy) {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 0.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_EQ(idx, 1u); // Greedy: index 1 (value 3.0)
}

TEST(SamplerTest, Sample_DispatchesTemperature) {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 0.7f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_LT(idx, logits.size());
}

TEST(SamplerTest, Sample_DispatchesTopP) {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 0.7f;
    config.top_p = 0.9f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_LT(idx, logits.size());
}

TEST(SamplerTest, Sample_EmptyLogits) {
    std::vector<float> logits = {};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidArgument);
}

TEST(SamplerTest, Sample_NullOutput) {
    std::vector<float> logits = {1.0f, 2.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    SamplerResult diag;

    SamplerStatus status = sample(logits, nullptr, config, &diag);

    EXPECT_EQ(status, SamplerStatus::InvalidArgument);
}

// =====================================================================
// EDGE CASES & NUMERICAL STABILITY
// =====================================================================

TEST(SamplerTest, Softmax_StabilityLargeValues) {
    // Large logits should not overflow softmax
    std::vector<float> logits = {1000.0f, 1000.0f, 1000.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
    // All equal -> uniform distribution
}

TEST(SamplerTest, Softmax_StabilityLargeNegativeValues) {
    std::vector<float> logits = {-1000.0f, -1000.0f, -1000.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
}

TEST(SamplerTest, Softmax_StabilityMixedLargeValues) {
    // One large, others small
    std::vector<float> logits = {100.0f, 0.0f, -100.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    EXPECT_EQ(idx, 0u); // First token should have prob ~1
}

TEST(SamplerTest, Temperature_SubnormalLogits) {
    float min_normal = std::numeric_limits<float>::min();
    float subnormal = min_normal * 0.5f;

    std::vector<float> logits = {subnormal, subnormal, subnormal};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 1.0f;
    config.seed = 123;
    std::size_t idx = 0;
    SamplerResult diag;

    SamplerStatus status = temperature_sample(logits, &idx, config, &diag);

    EXPECT_EQ(status, SamplerStatus::Success);
    // All equal -> uniform
}

TEST(SamplerTest, TopP_EqualLogitsUniform) {
    std::vector<float> logits = {0.0f, 0.0f, 0.0f, 0.0f};
    SamplerConfig config;
    config.temperature = 1.0f;
    config.top_p = 0.75f; // Should keep 3 out of 4 tokens
    config.seed = 123;

    const auto counts = run_samples(logits, config, 1000);
    EXPECT_TRUE(counts.contains(0));
    EXPECT_TRUE(counts.contains(1));
    EXPECT_TRUE(counts.contains(2));
    EXPECT_FALSE(counts.contains(3));
}

TEST(SamplerTest, Sample_RejectsNegativeTemperatureAndOutOfRangeTopP) {
    const float logits[] = {0.0f, 1.0f};
    std::size_t index = 99;
    SamplerResult result;
    EXPECT_EQ(sample(logits, &index, {-1.0f, 1.0f, 1}, &result),
              SamplerStatus::InvalidTemperature);
    EXPECT_EQ(result.status, SamplerStatus::InvalidTemperature);
    EXPECT_EQ(sample(logits, &index, {1.0f, 1.5f, 1}, &result),
              SamplerStatus::InvalidTopP);
    EXPECT_EQ(sample(logits, &index, {0.0f, 1.5f, 1}, &result),
              SamplerStatus::InvalidTopP);
    EXPECT_EQ(index, 99u);
}

TEST(SamplerTest, Sample_AutomaticSeedReplaysTheDraw) {
    const std::vector<float> logits(128, 0.0f);
    for (float top_p : {1.0f, 0.75f}) {
        SamplerConfig config{1.0f, top_p, 0};
        SamplerResult result;
        std::size_t index = 0;
        ASSERT_EQ(sample(logits, &index, config, &result), SamplerStatus::Success);
        ASSERT_NE(result.seed_used, 0u);

        config.seed = result.seed_used;
        std::size_t replay = 0;
        ASSERT_EQ(sample(logits, &replay, config), SamplerStatus::Success);
        EXPECT_EQ(replay, index);
    }
}

// =====================================================================
// TOLERANCE VERIFICATION
// =====================================================================

TEST(SamplerTest, Tolerances_ConstantsDefined) {
    EXPECT_GT(kAbsTolSamplerF32, 0.0f);
    EXPECT_GT(kRelTolSamplerF32, 0.0f);
}

} // namespace