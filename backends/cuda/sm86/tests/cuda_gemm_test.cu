#include "cuda_ops.hpp"

#include <gtest/gtest.h>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

namespace {

using lion::cuda::CudaOpStatus;
using lion::cuda::OpResult;

// CPU reference GEMM (row-major, FP32 accumulation)
void cpu_gemm_f16_f32_f16_ref(
    std::span<__half> c, std::size_t M, std::size_t N, std::size_t K,
    std::span<const __half> a, std::size_t lda,
    std::span<const __half> b, std::size_t ldb,
    bool trans_b,
    std::size_t ldc,
    float alpha, float beta
) {
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                float a_val = __half2float(a[m * lda + k]);
                float b_val = trans_b
                    ? __half2float(b[n * ldb + k])
                    : __half2float(b[k * ldb + n]);
                sum += a_val * b_val;
            }
            float c_old = __half2float(c[m * ldc + n]);
            c[m * ldc + n] = __float2half_rn(alpha * sum + beta * c_old);
        }
    }
}

// Compare two half arrays with tolerance
void compare_half_arrays(
    const char* name,
    std::span<const __half> gpu,
    std::span<const __half> cpu,
    float abs_tol, float rel_tol,
    OpResult* diag
) {
    EXPECT_EQ(gpu.size(), cpu.size());

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    bool has_nan = false, has_inf = false;

    for (std::size_t i = 0; i < gpu.size(); ++i) {
        float gpu_val = __half2float(gpu[i]);
        float cpu_val = __half2float(cpu[i]);

        if (std::isnan(gpu_val) || std::isnan(cpu_val)) has_nan = true;
        if (std::isinf(gpu_val) || std::isinf(cpu_val)) has_inf = true;
        if (!std::isfinite(gpu_val) || !std::isfinite(cpu_val)) continue;

        float abs_err = std::abs(gpu_val - cpu_val);
        float rel_err = (std::abs(cpu_val) > 1e-6f) ? abs_err / std::abs(cpu_val) : 0.0f;

        max_abs_err = std::max(max_abs_err, static_cast<double>(abs_err));
        max_rel_err = std::max(max_rel_err, static_cast<double>(rel_err));

        // FP32 accumulation order can put an exact result on opposite sides
        // of one FP16 rounding boundary. Allow the local FP16 output spacing.
        const int exponent = std::max(-14, std::ilogb(std::abs(cpu_val)));
        const float half_spacing = std::ldexp(1.0f, exponent - 10);
        EXPECT_LE(abs_err, std::max(abs_tol, half_spacing)) << name << " abs error at " << i
                                    << ": gpu=" << gpu_val << " cpu=" << cpu_val;
        if (std::abs(cpu_val) > 1e-6f) {
            EXPECT_LE(rel_err, rel_tol) << name << " rel error at " << i;
        }
    }

    EXPECT_FALSE(has_nan);
    EXPECT_FALSE(has_inf);

    if (diag) {
        diag->max_abs_error = max_abs_err;
        diag->max_rel_error = max_rel_err;
        diag->has_nan = has_nan;
        diag->has_inf = has_inf;
    }
}

// Test fixture for GEMM tests
class GemmTest : public ::testing::TestWithParam<std::tuple<std::size_t, std::size_t, std::size_t, bool>> {
protected:
    void SetUp() override {
        M = std::get<0>(GetParam());
        N = std::get<1>(GetParam());
        K = std::get<2>(GetParam());
        trans_b = std::get<3>(GetParam());

        lda = K;
        ldb = trans_b ? K : N;
        ldc = N;

        a.resize(M * lda);
        b.resize(trans_b ? N * ldb : K * ldb);
        c_gpu.resize(M * ldc);
        c_cpu.resize(M * ldc);

        std::mt19937 rng(42 + M + N * 100 + K * 10000);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        for (auto& v : a) v = __float2half_rn(dist(rng));
        for (auto& v : b) v = __float2half_rn(dist(rng));
        for (auto& v : c_gpu) v = __float2half_rn(dist(rng));
        c_cpu = c_gpu; // Same initial values

        // Allocate device memory
        lion::cuda::malloc_async(reinterpret_cast<void**>(&d_a), a.size() * sizeof(__half));
        lion::cuda::malloc_async(reinterpret_cast<void**>(&d_b), b.size() * sizeof(__half));
        lion::cuda::malloc_async(reinterpret_cast<void**>(&d_c), c_gpu.size() * sizeof(__half));

        lion::cuda::memcpy_async(d_a, a.data(), a.size() * sizeof(__half), cudaMemcpyHostToDevice);
        lion::cuda::memcpy_async(d_b, b.data(), b.size() * sizeof(__half), cudaMemcpyHostToDevice);
        lion::cuda::memcpy_async(d_c, c_gpu.data(), c_gpu.size() * sizeof(__half), cudaMemcpyHostToDevice);
    }

    void TearDown() override {
        lion::cuda::free_async(d_a);
        lion::cuda::free_async(d_b);
        lion::cuda::free_async(d_c);
    }

    std::size_t M, N, K;
    bool trans_b;
    std::size_t lda, ldb, ldc;
    std::vector<__half> a, b, c_gpu, c_cpu;
    __half *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
};

TEST_P(GemmTest, GemmF16F32F16) {
    OpResult diag;
    CudaOpStatus status = lion::cuda::gemm_f16_f32_f16(
        {d_c, M * ldc}, M, N, K,
        {d_a, M * lda}, lda,
        {d_b, trans_b ? N * ldb : K * ldb}, ldb,
        trans_b,
        ldc,
        1.0f, 0.0f, nullptr, &diag
    );
    ASSERT_EQ(status, CudaOpStatus::Success) << "CUDA GEMM failed: " << static_cast<int>(status);

    lion::cuda::memcpy_async(c_gpu.data(), d_c, c_gpu.size() * sizeof(__half), cudaMemcpyDeviceToHost);

    // CPU reference
    cpu_gemm_f16_f32_f16_ref(c_cpu, M, N, K, a, lda, b, ldb, trans_b, ldc, 1.0f, 0.0f);

    // Compare with tolerances for Tensor Core FP16
    compare_half_arrays("GEMM", c_gpu, c_cpu,
        lion::cuda::kAbsTolMatmulF16, lion::cuda::kRelTolMatmulF16, &diag);

    // Log diagnostics
    if (diag.max_abs_error > 0 || diag.max_rel_error > 0) {
        SCOPED_TRACE("Diagnostics");
        EXPECT_FALSE(diag.has_nan) << "NaN detected in output";
        EXPECT_FALSE(diag.has_inf) << "Inf detected in output";

        EXPECT_LE(diag.max_rel_error, lion::cuda::kRelTolMatmulF16);
    }
}

TEST_P(GemmTest, GemmF16F32F16AlphaBeta) {
    OpResult diag;
    const float alpha = 2.0f;
    const float beta = 0.5f;

    CudaOpStatus status = lion::cuda::gemm_f16_f32_f16(
        {d_c, M * ldc}, M, N, K,
        {d_a, M * lda}, lda,
        {d_b, trans_b ? N * ldb : K * ldb}, ldb,
        trans_b,
        ldc,
        alpha, beta, nullptr, &diag
    );
    ASSERT_EQ(status, CudaOpStatus::Success);

    lion::cuda::memcpy_async(c_gpu.data(), d_c, c_gpu.size() * sizeof(__half), cudaMemcpyDeviceToHost);

    // CPU reference
    cpu_gemm_f16_f32_f16_ref(c_cpu, M, N, K, a, lda, b, ldb, trans_b, ldc, alpha, beta);

    compare_half_arrays("GEMM alpha/beta", c_gpu, c_cpu,
        lion::cuda::kAbsTolMatmulF16, lion::cuda::kRelTolMatmulF16, &diag);

    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);
}

// Test sizes: (M, N, K, trans_b)
// Include small, medium, and large sizes, both transposed and not
INSTANTIATE_TEST_SUITE_P(
    GemmSizes,
    GemmTest,
    ::testing::Values(
        // Small square
        std::make_tuple(16, 16, 16, false),
        std::make_tuple(16, 16, 16, true),
        std::make_tuple(32, 32, 32, false),
        std::make_tuple(32, 32, 32, true),
        // Rectangular
        std::make_tuple(64, 128, 32, false),
        std::make_tuple(128, 64, 32, false),
        std::make_tuple(32, 64, 128, false),
        // Larger sizes (multiple tiles)
        std::make_tuple(64, 64, 64, false),
        std::make_tuple(128, 128, 64, false),
        std::make_tuple(256, 256, 128, false),
        // Transposed B
        std::make_tuple(64, 64, 64, true),
        std::make_tuple(128, 128, 64, true),
        // Non-multiples of 16 (tests boundary handling)
        std::make_tuple(17, 17, 17, false),
        std::make_tuple(33, 49, 25, false),
        std::make_tuple(50, 30, 40, true)
    )
);

// Batched GEMM test
TEST(CudaOpsTest, BatchedGemmF16F32F16) {
    OpResult diag;
    const std::size_t batch = 4, M = 17, N = 19, K = 33;
    const std::size_t stride_a = M * K + 1;
    const std::size_t stride_b = N * K + 3;
    const std::size_t stride_c = M * N + 5;

    std::vector<__half> h_a(batch * stride_a), h_b(batch * stride_b), h_c_gpu(batch * stride_c), h_c_cpu(batch * stride_c);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& v : h_a) v = __float2half_rn(dist(rng));
    for (auto& v : h_b) v = __float2half_rn(dist(rng));
    for (auto& v : h_c_gpu) v = __float2half_rn(dist(rng));
    h_c_cpu = h_c_gpu;

    __half *d_a, *d_b, *d_c;
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_a), h_a.size() * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_b), h_b.size() * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_c), h_c_gpu.size() * sizeof(__half));

    lion::cuda::memcpy_async(d_a, h_a.data(), h_a.size() * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_b, h_b.data(), h_b.size() * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_c, h_c_gpu.data(), h_c_gpu.size() * sizeof(__half), cudaMemcpyHostToDevice);

    CudaOpStatus status = lion::cuda::batched_gemm_f16_f32_f16(
        {d_c, batch * stride_c}, batch,
        M, N, K,
        {d_a, h_a.size()}, stride_a,
        {d_b, h_b.size()}, stride_b,
        stride_c,
        1.0f, 0.0f, nullptr, &diag
    );
    ASSERT_EQ(status, CudaOpStatus::Success);

    lion::cuda::memcpy_async(h_c_gpu.data(), d_c, h_c_gpu.size() * sizeof(__half), cudaMemcpyDeviceToHost);

    // CPU reference for each batch
    for (std::size_t b = 0; b < batch; ++b) {
        cpu_gemm_f16_f32_f16_ref(
            {h_c_cpu.data() + b * stride_c, M * N}, M, N, K,
            {h_a.data() + b * stride_a, M * K}, K,
            {h_b.data() + b * stride_b, N * K}, K,
            true, // B is [N, K] row-major, we want A * B^T
            N, 1.0f, 0.0f
        );
    }

    compare_half_arrays("Batched GEMM", h_c_gpu, h_c_cpu,
        lion::cuda::kAbsTolMatmulF16, lion::cuda::kRelTolMatmulF16, &diag);

    EXPECT_FALSE(diag.has_nan);
    EXPECT_FALSE(diag.has_inf);

    lion::cuda::free_async(d_a);
    lion::cuda::free_async(d_b);
    lion::cuda::free_async(d_c);
}

} // namespace