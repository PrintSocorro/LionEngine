#include "lion/cpu_ops.hpp"
#include <gtest/gtest.h>
#include <vector>
#include <cmath>
#include <limits>
#include <random>
#include <algorithm>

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
                  float abs_tol = lion::cpu::kAbsTolF32, float rel_tol = lion::cpu::kRelTolF32) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        float diff = std::abs(a[i] - b[i]);
        float allowed = abs_tol + rel_tol * std::abs(b[i]);
        EXPECT_LE(diff, allowed) << "At index " << i << ": " << a[i] << " vs " << b[i];
    }
}

// Compute reference add in double
std::vector<double> ref_add(std::span<const float> a, std::span<const float> b) {
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        r[i] = static_cast<double>(a[i]) + static_cast<double>(b[i]);
    }
    return r;
}

// Compute reference matmul in double (row-major, no transpose)
std::vector<double> ref_matmul(std::span<const float> a, std::span<const float> b,
                               std::size_t M, std::size_t N, std::size_t K) {
    std::vector<double> r(M * N, 0.0);
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                sum += static_cast<double>(a[i * K + k]) * static_cast<double>(b[k * N + j]);
            }
            r[i * N + j] = sum;
        }
    }
    return r;
}

// Compute reference RMSNorm in double
std::vector<double> ref_rmsnorm(std::span<const float> x, std::span<const float> weight, float eps) {
    std::size_t n = x.size();
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double xi = static_cast<double>(x[i]);
        sum_sq += xi * xi;
    }
    double rms = std::sqrt(sum_sq / n + static_cast<double>(eps));
    std::vector<double> r(n);
    for (std::size_t i = 0; i < n; ++i) {
        r[i] = static_cast<double>(weight[i]) * (static_cast<double>(x[i]) / rms);
    }
    return r;
}

// Helper to create a span with null data but non-zero size (for null pointer testing)
// =====================================================================
// ADD_F32 Tests
// =====================================================================

TEST(CpuOpsTest, Add_Basic) {

    std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> b = {0.5f, 1.5f, 2.5f, 3.5f};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref = ref_add(a, b);
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolF32);
    }
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolF32);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolF32);
}

TEST(CpuOpsTest, Add_Random) {
    const std::size_t n = 1024;
    std::vector<float> a(n), b(n), out(n);
    fill_random(a);
    fill_random(b);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    auto ref = ref_add(a, b);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolF32);
    }
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolF32);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolF32);
}

TEST(CpuOpsTest, Add_SingleElement) {
    std::vector<float> a = {3.14159f};
    std::vector<float> b = {2.71828f};
    std::vector<float> out(1);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_NEAR(out[0], 5.85987f, lion::cpu::kAbsTolF32);
}

TEST(CpuOpsTest, Add_NaNInput) {
    std::vector<float> a = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    std::vector<float> b = {0.5f, 1.5f, 2.5f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
    EXPECT_TRUE(std::isnan(out[1]));
}

TEST(CpuOpsTest, Add_InfInput) {
    std::vector<float> a = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    std::vector<float> b = {0.5f, 1.5f, 2.5f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_TRUE(std::isinf(out[1]));
}

TEST(CpuOpsTest, Add_NegInfInput) {
    std::vector<float> a = {1.0f, -std::numeric_limits<float>::infinity(), 3.0f};
    std::vector<float> b = {0.5f, 1.5f, 2.5f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_TRUE(std::isinf(out[1]) && out[1] < 0);
}

TEST(CpuOpsTest, Add_DimensionMismatch) {
    std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = {1.0f, 2.0f, 3.0f};
    std::vector<float> out(2);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::DimensionMismatch);
}

TEST(CpuOpsTest, Add_ZeroSize) {


    std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = {1.0f, 2.0f};
    std::vector<float> out(2);
    OpResult diag;

    // Zero-size spans (valid data but size 0) - should return InvalidArgument
    CpuOpStatus status = add_f32(std::span<float>(out.data(), 0), a, b, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = add_f32(out, std::span<const float>(a.data(), 0), b, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = add_f32(out, a, std::span<const float>(b.data(), 0), &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, Add_OverflowConversion) {
    // Values that sum to > FLT_MAX (~3.4e38) - use max float so 2*max overflows
    float max_finite = std::numeric_limits<float>::max();
    std::vector<float> a = {max_finite, max_finite};
    std::vector<float> b = {max_finite, max_finite};
    std::vector<float> out(2);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    // Finite inputs whose result exceeds FP32 return Overflow.
    EXPECT_EQ(status, CpuOpStatus::Overflow);
    EXPECT_TRUE(diag.has_inf);
    EXPECT_TRUE(std::isinf(out[0]) && out[0] > 0);
    EXPECT_TRUE(std::isinf(out[1]) && out[1] > 0);
}

TEST(CpuOpsTest, Add_NoDiagnostics) {


    std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = {3.0f, 4.0f};
    std::vector<float> out(2);

    CpuOpStatus status = add_f32(out, a, b, nullptr);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_FLOAT_EQ(out[0], 4.0f);
    EXPECT_FLOAT_EQ(out[1], 6.0f);
}

// =====================================================================
// MATMUL_F32 Tests
// =====================================================================

TEST(CpuOpsTest, MatMul_Basic2x2) {


    // A = [[1, 2], [3, 4]] (2x2)
    // B = [[5, 6], [7, 8]] (2x2)
    // C = A @ B^T = [[19, 22], [43, 50]]
    std::vector<float> a = {1, 2, 3, 4};
    std::vector<float> b = {5, 6, 7, 8};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    std::vector<float> expected = {19, 22, 43, 50};
    expect_close(out, expected, lion::cpu::kAbsTolMatmulF32, lion::cpu::kRelTolMatmulF32);
}

TEST(CpuOpsTest, MatMul_Rectangular) {


    // A = 2x3, B = 3x2 -> C = 2x2
    std::vector<float> a = {1, 2, 3, 4, 5, 6};
    std::vector<float> b = {7, 8, 9, 10, 11, 12};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 3, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);

    // Ref: [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
    //      [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
    std::vector<float> expected = {58, 64, 139, 154};
    expect_close(out, expected, lion::cpu::kAbsTolMatmulF32, lion::cpu::kRelTolMatmulF32);
}

TEST(CpuOpsTest, MatMul_Random) {
    const std::size_t M = 8, N = 6, K = 10;
    std::vector<float> a(M * K), b(K * N), out(M * N);
    fill_random(a);
    fill_random(b);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, M, N, K, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);

    auto ref = ref_matmul(a, b, M, N, K);
    for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolMatmulF32 + lion::cpu::kRelTolMatmulF32 * std::abs(ref[i]));
    }
    // Diagnostics computed on-the-fly may have slightly higher error due to accumulation order
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolMatmulF32 + 1e-2);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolMatmulF32 + 1e-1);
}

TEST(CpuOpsTest, MatMul_WithTransposeB) {


    // A = 2x3, B = 2x3 (so B^T = 3x2), C = 2x2
    std::vector<float> a = {1, 2, 3, 4, 5, 6};
    std::vector<float> b = {7, 8, 9, 10, 11, 12};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 3, a, 3, b, 3, true, 2, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);

    // A @ B where A=[2,3], B=[2,3] -> A @ B^T
    // Row 0: [1*7+2*8+3*9, 1*10+2*11+3*12] = [50, 68]
    // Row 1: [4*7+5*8+6*9, 4*10+5*11+6*12] = [122, 167]
    std::vector<float> expected = {50, 68, 122, 167};
    expect_close(out, expected, lion::cpu::kAbsTolMatmulF32, lion::cpu::kRelTolMatmulF32);
}

TEST(CpuOpsTest, MatMul_NaNInput) {


    std::vector<float> a = {1, std::numeric_limits<float>::quiet_NaN(), 3, 4};
    std::vector<float> b = {5, 6, 7, 8};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(CpuOpsTest, MatMul_InfInput) {


    std::vector<float> a = {1, 2, 3, 4};
    std::vector<float> b = {5, 6, std::numeric_limits<float>::infinity(), 8};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
}

TEST(CpuOpsTest, MatMul_Overflow) {


    // Large values that overflow in float
    std::vector<float> a = {1e20f, 1e20f, 1e20f, 1e20f};
    std::vector<float> b = {1e20f, 1e20f, 1e20f, 1e20f};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, b, &diag);

    // Finite inputs whose result exceeds FP32 return Overflow.
    EXPECT_EQ(status, CpuOpStatus::Overflow);
    EXPECT_TRUE(diag.has_inf);
}

TEST(CpuOpsTest, MatMul_DimensionMismatch) {


    std::vector<float> a = {1, 2, 3, 4}; // 2x2
    std::vector<float> b = {1, 2, 3};     // wrong size
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::DimensionMismatch);
}

TEST(CpuOpsTest, MatMul_InvalidLeadingDimension) {


    std::vector<float> a = {1, 2, 3, 4};
    std::vector<float> b = {5, 6, 7, 8};
    std::vector<float> out(4);
    OpResult diag;

    // lda < K
    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, 1, b, 2, false, 2, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    // ldb < N (trans_b=false)
    status = matmul_f32(out, 2, 2, 2, a, 2, b, 1, false, 2, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    // ldb < K (trans_b=true)
    status = matmul_f32(out, 2, 2, 2, a, 2, b, 1, true, 2, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    // ldc < N
    status = matmul_f32(out, 2, 2, 2, a, 2, b, 2, false, 1, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, MatMul_ZeroDimension) {


    std::vector<float> a(4), b(4), out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 0, 2, 2, a, b, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = matmul_f32(out, 2, 0, 2, a, b, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = matmul_f32(out, 2, 2, 0, a, b, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, MatMul_SpanSizeMismatch) {


    // a has size 4 but needs 2*2=4 for lda=2 - OK
    // b has size 3 but needs 2*2=4 for ldb=2 - mismatch
    std::vector<float> a = {1, 2, 3, 4};
    std::vector<float> b = {5, 6, 7}; // too small
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, b, &diag);
    EXPECT_EQ(status, CpuOpStatus::DimensionMismatch);
}

TEST(CpuOpsTest, MatMul_LdcGreaterThanN_DiagnosticsPerRow) {


    // M=2, N=2, K=2, ldc=4 (padding between rows)
    std::vector<float> a = {1, 2, 3, 4};
    std::vector<float> b = {5, 6, 7, 8};
    std::vector<float> out(2 * 4, 0.0f); // 2 rows, stride 4
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, 2, b, 2, false, 4, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);

    // Output should be: row 0: [19, 22, 0, 0], row 1: [43, 50, 0, 0]
    EXPECT_FLOAT_EQ(out[0], 19.0f);
    EXPECT_FLOAT_EQ(out[1], 22.0f);
    EXPECT_FLOAT_EQ(out[4], 43.0f); // second row starts at index 4 (ldc=4)
    EXPECT_FLOAT_EQ(out[5], 50.0f);

    // Diagnostics should only compare valid N elements per row, not padding
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolMatmulF32);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolMatmulF32);
}

TEST(CpuOpsTest, MatMul_OverflowConversion) {


    // Values that produce Inf on conversion
    std::vector<float> a = {1e20f, 1e20f, 1e20f, 1e20f};
    std::vector<float> b = {1e20f, 1e20f, 1e20f, 1e20f};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, 2, 2, 2, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Overflow);
    EXPECT_TRUE(diag.has_inf);
}

// =====================================================================
// RMSNORM_F32 Tests
// =====================================================================

TEST(CpuOpsTest, RMSNorm_Basic) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> out(4);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    auto ref = ref_rmsnorm(x, weight, 1e-6f);
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolF32);
    }
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolF32);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolF32);
}

TEST(CpuOpsTest, RMSNorm_WithWeight) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> weight = {2.0f, 0.5f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);

    auto ref = ref_rmsnorm(x, weight, 1e-6f);
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolF32);
    }
}

TEST(CpuOpsTest, RMSNorm_Random) {


    const std::size_t n = 256;
    std::vector<float> x(n), weight(n), out(n);
    fill_random(x, -5.0f, 5.0f);
    fill_random(weight, 0.1f, 2.0f);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);

    auto ref = ref_rmsnorm(x, weight, 1e-6f);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(out[i], ref[i], lion::cpu::kAbsTolF32 + lion::cpu::kRelTolF32 * std::abs(ref[i]));
    }
    EXPECT_LE(diag.max_abs_error, lion::cpu::kAbsTolF32);
    EXPECT_LE(diag.max_rel_error, lion::cpu::kRelTolF32);
}

TEST(CpuOpsTest, RMSNorm_SingleElement) {


    std::vector<float> x = {5.0f};
    std::vector<float> weight = {2.0f};
    std::vector<float> out(1);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // RMS = sqrt(25 + eps) = 5, out = 2 * (5/5) = 2
    EXPECT_NEAR(out[0], 2.0f, lion::cpu::kAbsTolF32);
}

TEST(CpuOpsTest, RMSNorm_NaNInput) {


    std::vector<float> x = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(CpuOpsTest, RMSNorm_InfInput) {


    std::vector<float> x = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_inf);
}

TEST(CpuOpsTest, RMSNorm_NaNWeight) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> weight = {1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::NonFiniteInput);
    EXPECT_TRUE(diag.has_nan);
}

TEST(CpuOpsTest, RMSNorm_ZeroEps) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 0.0f, &diag);

    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, RMSNorm_NegativeEps) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, -1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, RMSNorm_NaNEps) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, std::numeric_limits<float>::quiet_NaN(), &diag);

    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, RMSNorm_InfEps) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, std::numeric_limits<float>::infinity(), &diag);

    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, RMSNorm_DimensionMismatch) {


    std::vector<float> x = {1.0f, 2.0f};
    std::vector<float> weight = {1.0f, 2.0f, 3.0f};
    std::vector<float> out(2);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::DimensionMismatch);
}

TEST(CpuOpsTest, RMSNorm_ZeroSize) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    OpResult diag;

    // Zero-size spans
    CpuOpStatus status = rmsnorm_f32(std::span<float>(out.data(), 0), x, weight, 1e-6f, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = rmsnorm_f32(out, std::span<const float>(x.data(), 0), weight, 1e-6f, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);

    status = rmsnorm_f32(out, x, std::span<const float>(weight.data(), 0), 1e-6f, &diag);
    EXPECT_EQ(status, CpuOpStatus::InvalidArgument);
}

TEST(CpuOpsTest, RMSNorm_InPlace) {


    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> weight = {1.0f, 1.0f, 1.0f, 1.0f};
    OpResult diag;

    // In-place: x is both input and output
    CpuOpStatus status = rmsnorm_f32(x, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);

    auto ref = ref_rmsnorm(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, weight, 1e-6f);
    for (std::size_t i = 0; i < x.size(); ++i) {
        EXPECT_NEAR(x[i], ref[i], lion::cpu::kAbsTolF32);
    }
}

TEST(CpuOpsTest, RMSNorm_OverflowConversion) {
    // RMSNorm normalizes output (x/rms ≤ sqrt(n)), so output overflow is hard to trigger.
    // Test with large but finite values that stress the computation path.
    std::vector<float> x = {1e30f, 1e30f, 1e30f};
    std::vector<float> weight = {1e30f, 1e30f, 1e30f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    // Should succeed with finite output (normalized)
    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
    // Output should be ~weight since x/rms ≈ 1
    for (float v : out) {
        EXPECT_NEAR(v, 1e30f, 1e28f); // Allow some relative error
    }
}

TEST(CpuOpsTest, RMSNorm_NoDiagnostics) {


    std::vector<float> x = {1.0f, 2.0f};
    std::vector<float> weight = {1.0f, 1.0f};
    std::vector<float> out(2);

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, nullptr);

    EXPECT_EQ(status, CpuOpStatus::Success);
    EXPECT_TRUE(std::isfinite(out[0]));
    EXPECT_TRUE(std::isfinite(out[1]));
}

// =====================================================================
// Tolerance Verification Tests
// =====================================================================

TEST(CpuOpsTest, Tolerances_ConstantsDefined) {


    EXPECT_GT(kAbsTolF32, 0.0f);
    EXPECT_GT(kRelTolF32, 0.0f);
    EXPECT_GT(kAbsTolMatmulF32, 0.0f);
    EXPECT_GT(kRelTolMatmulF32, 0.0f);

    // Matmul tolerances should be >= element-wise tolerances
    EXPECT_GE(kAbsTolMatmulF32, kAbsTolF32);
    EXPECT_GE(kRelTolMatmulF32, kRelTolF32);
}

// =====================================================================
// Edge Cases: Large Values, Subnormals
// =====================================================================

TEST(CpuOpsTest, Add_Subnormal) {


    float min_normal = std::numeric_limits<float>::min(); // smallest normal
    float subnormal = min_normal * 0.5f;

    std::vector<float> a = {subnormal, subnormal};
    std::vector<float> b = {subnormal, subnormal};
    std::vector<float> out(2);
    OpResult diag;

    CpuOpStatus status = add_f32(out, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // Result should be min_normal (still normal)
    EXPECT_NEAR(out[0], min_normal, kAbsTolF32);
}

TEST(CpuOpsTest, MatMul_LargeAccumulation) {


    // Test accumulation of many small values
    const std::size_t M = 1, N = 1, K = 1000;
    std::vector<float> a(K, 0.001f);
    std::vector<float> b(K, 0.001f);
    std::vector<float> out(1);
    OpResult diag;

    CpuOpStatus status = matmul_f32(out, M, N, K, a, b, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // Sum of 1000 * 0.001 * 0.001 = 0.001
    EXPECT_NEAR(out[0], 0.001f, lion::cpu::kAbsTolMatmulF32);
}

TEST(CpuOpsTest, RMSNorm_ZeroInput) {


    std::vector<float> x = {0.0f, 0.0f, 0.0f};
    std::vector<float> weight = {1.0f, 2.0f, 3.0f};
    std::vector<float> out(3);
    OpResult diag;

    CpuOpStatus status = rmsnorm_f32(out, x, weight, 1e-6f, &diag);

    EXPECT_EQ(status, CpuOpStatus::Success);
    // All outputs should be 0 since x is all zeros
    for (float v : out) {
        EXPECT_NEAR(v, 0.0f, lion::cpu::kAbsTolF32);
    }
}
TEST(CpuOpsTest, Add_InPlaceMeasuresOriginalInputs) {
    std::vector<float> values{1.0f};
    const std::vector<float> half_ulp{std::ldexp(1.0f, -24)};
    OpResult diag;
    EXPECT_EQ(add_f32(values, values, half_ulp, &diag), CpuOpStatus::Success);
    EXPECT_EQ(values[0], 1.0f);
    EXPECT_DOUBLE_EQ(diag.max_abs_error, std::ldexp(1.0, -24));
}

TEST(CpuOpsTest, Add_RejectsPartialOverlap) {
    std::vector<float> values{1.0f, 2.0f, 3.0f};
    const std::vector<float> rhs{4.0f, 5.0f};
    const std::span<float> buffer(values);
    OpResult diag;
    EXPECT_EQ(add_f32(buffer.last(2), buffer.first(2), rhs, &diag),
              CpuOpStatus::InvalidArgument);
    EXPECT_EQ(diag.status, CpuOpStatus::InvalidArgument);
    EXPECT_EQ(values, (std::vector<float>{1.0f, 2.0f, 3.0f}));
}

TEST(CpuOpsTest, MatMul_IgnoresPaddingAndLeavesOutputPaddingUntouched) {
    const float padding = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> a{2.0f, 3.0f, padding, 5.0f, 7.0f};
    const std::vector<float> b{11.0f, padding, 13.0f};
    std::vector<float> out{0.0f, -1.0f, 0.0f};
    OpResult diag;
    EXPECT_EQ(matmul_f32(out, 2, 1, 2, a, 3, b, 2, false, 2, &diag), CpuOpStatus::Success);
    EXPECT_EQ(out, (std::vector<float>{61.0f, -1.0f, 146.0f}));
    EXPECT_FALSE(diag.has_nan);
}

TEST(CpuOpsTest, RMSNorm_InPlacePreservesRoundingDiagnostics) {
    std::vector<float> x{1.0f, 2.0f, 3.0f};
    const std::vector<float> weight{1.0f, 1.0f, 2.0f};
    std::vector<float> separate(x.size());
    OpResult in_place_diag;
    OpResult separate_diag;
    ASSERT_EQ(rmsnorm_f32(separate, x, weight, 1e-6f, &separate_diag), CpuOpStatus::Success);
    ASSERT_EQ(rmsnorm_f32(x, x, weight, 1e-6f, &in_place_diag), CpuOpStatus::Success);
    EXPECT_EQ(x, separate);
    EXPECT_DOUBLE_EQ(in_place_diag.max_abs_error, separate_diag.max_abs_error);
    EXPECT_DOUBLE_EQ(in_place_diag.max_rel_error, separate_diag.max_rel_error);
}
