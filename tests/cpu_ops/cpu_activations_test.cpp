#include "lion/cpu_activations.hpp"
#include <gtest/gtest.h>
#include <vector>
#include <cmath>
#include <limits>
#include <random>
#include <algorithm>

namespace {

using namespace lion::cpu;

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
void fill_random(std::span<float> data, float min = -10.0f, float max = 10.0f) {
    for (float& v : data) v = rand_float(min, max);
}

// Compare two spans with absolute and relative tolerance
void expect_close(std::span<const float> a, std::span<const float> b,
                  float abs_tol = lion::cpu::kAbsTolActivationF32, float rel_tol = lion::cpu::kRelTolActivationF32) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        float diff = std::abs(a[i] - b[i]);
        float allowed = abs_tol + rel_tol * std::abs(b[i]);
        EXPECT_LE(diff, allowed) << "At index " << i << ": " << a[i] << " vs " << b[i];
    }
}

// Compute reference SiLU in double
std::vector<double> ref_silu(std::span<const float> x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double input = static_cast<double>(x[i]);
        double sigmoid;
        if (input >= 0) {
            const double exp_neg = std::exp(-input);
            sigmoid = 1.0 / (1.0 + exp_neg);
        } else {
            const double exp_pos = std::exp(input);
            sigmoid = exp_pos / (1.0 + exp_pos);
        }
        r[i] = input * sigmoid;
    }
    return r;
}

// Compute reference softmax in double
std::vector<double> ref_softmax(std::span<const float> x) {
    std::size_t n = x.size();
    std::vector<double> r(n);

    // Find max
    double max_val = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        max_val = std::max(max_val, static_cast<double>(x[i]));
    }

    // Compute exp and sum
    double sum_exp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double exp_val = std::exp(static_cast<double>(x[i]) - max_val);
        r[i] = exp_val;
        sum_exp += exp_val;
    }

    // Normalize
    if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
        for (std::size_t i = 0; i < n; ++i) {
            r[i] /= sum_exp;
        }
    }
    return r;
}

// =====================================================================
// SiLU Tests
// =====================================================================

TEST(CpuActivationsTest, SiLU_Basic) {
    std::vector<float> x = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    std::vector<float> out(5);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref = ref_silu(x);
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolActivationF32);
    }
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolActivationF32);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolActivationF32);
}

TEST(CpuActivationsTest, SiLU_Random) {
    const std::size_t n = 1024;
    std::vector<float> x(n), out(n);
    fill_random(x, -10.0f, 10.0f);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    auto ref = ref_silu(x);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolActivationF32 + lion::cpu::kRelTolActivationF32 * std::abs(ref[i]));
    }
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolActivationF32);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolActivationF32);
}

TEST(CpuActivationsTest, SiLU_SingleElement) {
    std::vector<float> x = {1.0f};
    std::vector<float> out(1);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // SiLU(1) = 1 / (1 + exp(-1)) ≈ 0.7310585786
    EXPECT_NEAR(out[0], 0.7310585786f, lion::cpu::kAbsTolActivationF32);
}

TEST(CpuActivationsTest, SiLU_Zero) {
    std::vector<float> x = {0.0f};
    std::vector<float> out(1);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // SiLU(0) = 0
    EXPECT_NEAR(out[0], 0.0f, lion::cpu::kAbsTolActivationF32);
}

TEST(CpuActivationsTest, SiLU_NegativeLarge) {
    std::vector<float> x = {-100.0f, -50.0f, -20.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // For large negative x, SiLU(x) ≈ x * exp(x) ≈ 0
    for (float v : out) {
        EXPECT_NEAR(v, 0.0f, 1e-6f);
    }
}

TEST(CpuActivationsTest, SiLU_PositiveLarge) {
    std::vector<float> x = {100.0f, 50.0f, 20.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // For large positive x, SiLU(x) ≈ x
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], x[i], lion::cpu::kAbsTolActivationF32 + lion::cpu::kRelTolActivationF32 * x[i]);
    }
}

TEST(CpuActivationsTest, SiLU_NaNInput) {
    std::vector<float> x = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
    EXPECT_TRUE(std::isnan(out[1]));
}

TEST(CpuActivationsTest, SiLU_InfInput) {
    std::vector<float> x = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_TRUE(std::isinf(out[1]) && out[1] > 0);
}

TEST(CpuActivationsTest, SiLU_NegInfInput) {
    std::vector<float> x = {1.0f, -std::numeric_limits<float>::infinity(), 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_TRUE(std::isinf(out[1]) && out[1] < 0);
}

TEST(CpuActivationsTest, SiLU_DimensionMismatch) {
    std::vector<float> x = {1.0f, 2.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::DimensionMismatch);
}

TEST(CpuActivationsTest, SiLU_ZeroSize) {
    std::vector<float> x = {1.0f, 2.0f};
    std::vector<float> out(2);
    OpResult diag;

    CpuOpStatus status = silu_f32(std::span<float>(out.data(), 0), x, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = silu_f32(out, std::span<const float>(x.data(), 0), &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuActivationsTest, SiLU_InPlace) {
    std::vector<float> x = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    OpResult diag;

    CpuOpStatus status = silu_f32(x, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    auto ref = ref_silu(std::vector<float>{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f});
    for (std::size_t i = 0; i < x.size(); ++i) {
        EXPECT_NEAR(x[i], ref[i], lion::cpu::kAbsTolActivationF32);
    }
}

TEST(CpuActivationsTest, SiLU_RejectsPartialOverlap) {
    std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
    const std::span<float> buffer(values);
    OpResult diag;

    // out overlaps with x but not identical
    EXPECT_EQ(silu_f32(buffer.subspan(1, 2), buffer.first(2), &diag), CpuOpStatus::InvalidArgument);
    EXPECT_EQ(diag.status, CpuOpStatus::InvalidArgument);
    EXPECT_EQ(values, (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));
}

TEST(CpuActivationsTest, SiLU_NoDiagnostics) {
    std::vector<float> x = {1.0f, 2.0f};
    std::vector<float> out(2);

    CpuOpStatus status = silu_f32(out, x, nullptr);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_TRUE(std::isfinite(out[0]));
    EXPECT_TRUE(std::isfinite(out[1]));
}

// =====================================================================
// Softmax Tests
// =====================================================================

TEST(CpuActivationsTest, Softmax_Basic) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref = ref_softmax(x);
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolActivationF32);
    }

    // Sum should be 1.0
    float sum = 0.0f;
    for (float v : out) sum += v;
    EXPECT_NEAR(sum, 1.0f, 1e-5f);
}

TEST(CpuActivationsTest, Softmax_Random) {
    const std::size_t n = 256;
    std::vector<float> x(n), out(n);
    fill_random(x, -5.0f, 5.0f);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    auto ref = ref_softmax(x);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolActivationF32 + lion::cpu::kRelTolActivationF32 * std::abs(ref[i]));
    }

    // Sum should be 1.0
    float sum = 0.0f;
    for (float v : out) sum += v;
    EXPECT_NEAR(sum, 1.0f, 1e-4f);
}

TEST(CpuActivationsTest, Softmax_SingleElement) {
    std::vector<float> x = {5.0f};
    std::vector<float> out(1);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_NEAR(out[0], 1.0f, lion::cpu::kAbsTolActivationF32);
}

TEST(CpuActivationsTest, Softmax_EqualValues) {
    std::vector<float> x = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // All outputs should be 0.25
    for (float v : out) {
        EXPECT_NEAR(v, 0.25f, lion::cpu::kAbsTolActivationF32);
    }
}

TEST(CpuActivationsTest, Softmax_LargeValues_Stable) {
    // Test numerical stability with large values
    std::vector<float> x = {1000.0f, 1000.0f, 1000.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // All outputs should be ~1/3
    for (float v : out) {
        EXPECT_NEAR(v, 1.0f / 3.0f, 1e-3f);
    }
}

TEST(CpuActivationsTest, Softmax_LargeNegativeValues) {
    std::vector<float> x = {-1000.0f, -1000.0f, -1000.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // All outputs should be ~1/3
    for (float v : out) {
        EXPECT_NEAR(v, 1.0f / 3.0f, 1e-3f);
    }
}

TEST(CpuActivationsTest, Softmax_MixedLargeValues) {
    // One large, others small - large should get probability ~1
    std::vector<float> x = {100.0f, 0.0f, -100.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // First should be ~1, others ~0
    EXPECT_NEAR(out[0], 1.0f, 1e-5f);
    EXPECT_NEAR(out[1], 0.0f, 1e-5f);
    EXPECT_NEAR(out[2], 0.0f, 1e-5f);
}

TEST(CpuActivationsTest, Softmax_NaNInput) {
    std::vector<float> x = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(CpuActivationsTest, Softmax_InfInput) {
    std::vector<float> x = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_EQ(out, (std::vector<float>{0.0f, 0.0f, 0.0f}));
}

TEST(CpuActivationsTest, Softmax_NegInfInput) {
    std::vector<float> x = {1.0f, -std::numeric_limits<float>::infinity(), 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
}

TEST(CpuActivationsTest, Softmax_DimensionMismatch) {
    std::vector<float> x = {1.0f, 2.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::DimensionMismatch);
}

TEST(CpuActivationsTest, Softmax_ZeroSize) {
    std::vector<float> x = {1.0f, 2.0f};
    std::vector<float> out(2);
    OpResult diag;

    CpuOpStatus status = softmax_f32(std::span<float>(out.data(), 0), x, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = softmax_f32(out, std::span<const float>(x.data(), 0), &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuActivationsTest, Softmax_InPlace) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    OpResult diag;

    CpuOpStatus status = softmax_f32(x, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    auto ref = ref_softmax(std::vector<float>{1.0f, 2.0f, 3.0f});
    for (std::size_t i = 0; i < x.size(); ++i) {
        EXPECT_NEAR(x[i], ref[i], lion::cpu::kAbsTolActivationF32);
    }

    // Sum should be 1.0
    float sum = 0.0f;
    for (float v : x) sum += v;
    EXPECT_NEAR(sum, 1.0f, 1e-5f);
}

TEST(CpuActivationsTest, Softmax_RejectsPartialOverlap) {
    std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
    const std::span<float> buffer(values);
    OpResult diag;

    EXPECT_EQ(softmax_f32(buffer.subspan(1, 2), buffer.first(2), &diag), CpuOpStatus::InvalidArgument);
    EXPECT_EQ(diag.status, CpuOpStatus::InvalidArgument);
    EXPECT_EQ(values, (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));
}

TEST(CpuActivationsTest, Softmax_NoDiagnostics) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> out(3);

    CpuOpStatus status = softmax_f32(out, x, nullptr);

    EXPECT_EQ(status, CpuOpStatus::Success);
    for (float v : out) {
        EXPECT_TRUE(std::isfinite(v));
    }

    // Sum should be 1.0
    float sum = 0.0f;
    for (float v : out) sum += v;
    EXPECT_NEAR(sum, 1.0f, 1e-5f);
}

TEST(CpuActivationsTest, Softmax_SumEqualsOne) {
    // Verify sum of probabilities is exactly 1 for various inputs
    std::vector<std::vector<float>> test_cases = {
        {0.0f, 0.0f, 0.0f},
        {1.0f, 2.0f, 3.0f},
        {-1.0f, -2.0f, -3.0f},
        {10.0f, 20.0f, 30.0f},
        {-10.0f, 0.0f, 10.0f},
        {100.0f, 100.0f, 100.0f},
    };

    for (const auto& x : test_cases) {
        std::vector<float> out(x.size());
        OpResult diag;
        ASSERT_EQ(softmax_f32(out, x, &diag), CpuOpStatus::Success);

        float sum = 0.0f;
        for (float v : out) sum += v;
        EXPECT_NEAR(sum, 1.0f, 1e-4f) << "Failed for input: " << x[0];
    }
}

// =====================================================================
// Tolerance Verification Tests
// =====================================================================

TEST(CpuActivationsTest, Tolerances_ConstantsDefined) {
    EXPECT_GT(kAbsTolActivationF32, 0.0f);
    EXPECT_GT(kRelTolActivationF32, 0.0f);
    EXPECT_GE(kAbsTolActivationF32, kAbsTolF32);
    EXPECT_GE(kRelTolActivationF32, kRelTolF32);
}

// =====================================================================
// Edge Cases
// =====================================================================

TEST(CpuActivationsTest, SiLU_Subnormal) {
    float min_normal = std::numeric_limits<float>::min();
    float subnormal = min_normal * 0.5f;

    std::vector<float> x = {subnormal};
    std::vector<float> out(1);
    OpResult diag;

    CpuOpStatus status = silu_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // For very small x, SiLU(x) ≈ x * 0.5
    EXPECT_NEAR(out[0], subnormal * 0.5f, lion::cpu::kAbsTolActivationF32);
}

TEST(CpuActivationsTest, Softmax_Subnormal) {
    float min_normal = std::numeric_limits<float>::min();
    float subnormal = min_normal * 0.5f;

    std::vector<float> x = {subnormal, subnormal, subnormal};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = softmax_f32(out, x, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // All should be 1/3
    for (float v : out) {
        EXPECT_NEAR(v, 1.0f / 3.0f, lion::cpu::kAbsTolActivationF32);
    }
}
TEST(CpuActivationsTest, Softmax_IsInvariantUnderShift) {
    const std::vector<float> x{-2.0f, 0.0f, 3.5f};
    const std::vector<float> shifted{1022.0f, 1024.0f, 1027.5f};
    std::vector<float> base(x.size()), moved(x.size());
    ASSERT_EQ(softmax_f32(base, x), CpuOpStatus::Success);
    ASSERT_EQ(softmax_f32(moved, shifted), CpuOpStatus::Success);
    EXPECT_EQ(base, moved);
}

TEST(CpuActivationsTest, Softmax_RoundsOnlyFinalProbabilities) {
    const float smaller = -2.0f / 13.0f;
    const std::vector<float> x{0.0f, smaller};
    std::vector<float> out(x.size());
    OpResult diagnostics;
    ASSERT_EQ(softmax_f32(out, x, &diagnostics), CpuOpStatus::Success);
    const double exp_value = std::exp(static_cast<double>(smaller));
    const double p0 = 1.0 / (1.0 + exp_value);
    const double p1 = exp_value / (1.0 + exp_value);
    EXPECT_EQ(out[0], static_cast<float>(p0));
    EXPECT_EQ(out[1], static_cast<float>(p1));
    EXPECT_DOUBLE_EQ(diagnostics.max_abs_error,
                     std::max(std::abs(out[0] - p0), std::abs(out[1] - p1)));
}

} // namespace
