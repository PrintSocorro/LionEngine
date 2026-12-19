#include "cuda_ops.hpp"

#include <gtest/gtest.h>
#include <vector>
#include <random>
#include <cmath>

namespace {

using lion::cuda::CudaOpStatus;
using lion::cuda::OpResult;
using lion::cuda::DeviceInfo;

TEST(CudaOpsTest, SmokeDeviceQuery) {
    DeviceInfo info;
    OpResult diag;
    CudaOpStatus status = lion::cuda::query_device(0, &info);
    EXPECT_EQ(status, CudaOpStatus::Success);
    EXPECT_EQ(info.major, 8);
    EXPECT_EQ(info.minor, 6);
    EXPECT_GT(info.multi_processor_count, 0);
    EXPECT_GT(info.total_global_mem, 0);
}

TEST(CudaOpsTest, SmokeSetDevice) {
    OpResult diag;
    CudaOpStatus status = lion::cuda::set_device(0);
    EXPECT_EQ(status, CudaOpStatus::Success);
}

TEST(CudaOpsTest, SmokeMallocFree) {
    OpResult diag;
    void* ptr = nullptr;
    CudaOpStatus status = lion::cuda::malloc_async(&ptr, 1024);
    EXPECT_EQ(status, CudaOpStatus::Success);
    EXPECT_NE(ptr, nullptr);

    status = lion::cuda::free_async(ptr);
    EXPECT_EQ(status, CudaOpStatus::Success);
}

TEST(CudaOpsTest, AddF16Simple) {
    OpResult diag;
    const std::size_t n = 1024;

    std::vector<__half> h_a(n), h_b(n), h_out(n), h_expected(n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (std::size_t i = 0; i < n; ++i) {
        h_a[i] = __float2half_rn(dist(rng));
        h_b[i] = __float2half_rn(dist(rng));
        h_expected[i] = __hadd(h_a[i], h_b[i]);
    }

    __half *d_a, *d_b, *d_out;
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_a), n * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_b), n * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_out), n * sizeof(__half));

    lion::cuda::memcpy_async(d_a, h_a.data(), n * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_b, h_b.data(), n * sizeof(__half), cudaMemcpyHostToDevice);

    CudaOpStatus status = lion::cuda::add_f16(
        {d_out, n}, {d_a, n}, {d_b, n}, nullptr, &diag
    );
    EXPECT_EQ(status, CudaOpStatus::Success);

    lion::cuda::memcpy_async(h_out.data(), d_out, n * sizeof(__half), cudaMemcpyDeviceToHost);

    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(h_out[i], h_expected[i]) << "Mismatch at index " << i;
    }

    lion::cuda::free_async(d_a);
    lion::cuda::free_async(d_b);
    lion::cuda::free_async(d_out);
}

TEST(CudaOpsTest, SiLUF16Simple) {
    OpResult diag;
    const std::size_t n = 1024;

    std::vector<__half> h_x(n), h_out(n), h_expected(n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    for (std::size_t i = 0; i < n; ++i) {
        float x = dist(rng);
        h_x[i] = __float2half_rn(x);
        float sigmoid = 1.0f / (1.0f + expf(-x));
        h_expected[i] = __float2half_rn(x * sigmoid);
    }

    __half *d_x, *d_out;
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_x), n * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_out), n * sizeof(__half));

    lion::cuda::memcpy_async(d_x, h_x.data(), n * sizeof(__half), cudaMemcpyHostToDevice);

    CudaOpStatus status = lion::cuda::silu_f16(
        {d_out, n}, {d_x, n}, nullptr, &diag
    );
    EXPECT_EQ(status, CudaOpStatus::Success);

    lion::cuda::memcpy_async(h_out.data(), d_out, n * sizeof(__half), cudaMemcpyDeviceToHost);

    for (std::size_t i = 0; i < n; ++i) {
        float out_val = __half2float(h_out[i]);
        float exp_val = __half2float(h_expected[i]);
        // FP16 precision ~1/1024 ≈ 0.001; SiLU involves expf which adds error
        // Use 5e-3f (≈5 ULP) tolerance for FP16 transcendental
        EXPECT_NEAR(out_val, exp_val, 5e-3f) << "Mismatch at index " << i;
    }

    lion::cuda::free_async(d_x);
    lion::cuda::free_async(d_out);
}

TEST(CudaOpsTest, RMSNormF16Simple) {
    OpResult diag;
    const std::size_t n = 256;

    std::vector<__half> h_x(n), h_weight(n), h_out(n), h_expected(n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.1f, 2.0f);

    for (std::size_t i = 0; i < n; ++i) {
        h_x[i] = __float2half_rn(dist(rng));
        h_weight[i] = __float2half_rn(dist(rng));
    }

    // Compute expected on CPU
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        float val = __half2float(h_x[i]);
        sum_sq += static_cast<double>(val * val);
    }
    double rms = std::sqrt(sum_sq / static_cast<double>(n) + 1e-6);
    for (std::size_t i = 0; i < n; ++i) {
        float val = __half2float(h_x[i]);
        float w = __half2float(h_weight[i]);
        h_expected[i] = __float2half_rn(w * val / static_cast<float>(rms));
    }

    __half *d_x, *d_weight, *d_out;
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_x), n * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_weight), n * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_out), n * sizeof(__half));

    lion::cuda::memcpy_async(d_x, h_x.data(), n * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_weight, h_weight.data(), n * sizeof(__half), cudaMemcpyHostToDevice);

    CudaOpStatus status = lion::cuda::rmsnorm_f16(
        {d_out, n}, {d_x, n}, {d_weight, n}, 1e-6f, nullptr, &diag
    );
    EXPECT_EQ(status, CudaOpStatus::Success);

    lion::cuda::memcpy_async(h_out.data(), d_out, n * sizeof(__half), cudaMemcpyDeviceToHost);

    for (std::size_t i = 0; i < n; ++i) {
        float out_val = __half2float(h_out[i]);
        float exp_val = __half2float(h_expected[i]);
        EXPECT_NEAR(out_val, exp_val, 1e-3f) << "Mismatch at index " << i;
    }

    lion::cuda::free_async(d_x);
    lion::cuda::free_async(d_weight);
    lion::cuda::free_async(d_out);
}

TEST(CudaOpsTest, GEMVF16Simple) {
    OpResult diag;
    const std::size_t M = 16, K = 32;

    std::vector<__half> h_a(M * K), h_x(K), h_y(M), h_expected(M);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (std::size_t i = 0; i < M * K; ++i) {
        h_a[i] = __float2half_rn(dist(rng));
    }
    for (std::size_t i = 0; i < K; ++i) {
        h_x[i] = __float2half_rn(dist(rng));
    }
    for (std::size_t i = 0; i < M; ++i) {
        h_y[i] = __float2half_rn(0.0f);
    }

    // CPU reference: y = A * x
    for (std::size_t m = 0; m < M; ++m) {
        float sum = 0.0f;
        for (std::size_t k = 0; k < K; ++k) {
            sum += __half2float(h_a[m * K + k]) * __half2float(h_x[k]);
        }
        h_expected[m] = __float2half_rn(sum);
    }

    __half *d_a, *d_x, *d_y;
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_a), M * K * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_x), K * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_y), M * sizeof(__half));

    lion::cuda::memcpy_async(d_a, h_a.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_x, h_x.data(), K * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_y, h_y.data(), M * sizeof(__half), cudaMemcpyHostToDevice);

    const auto short_matrix = lion::cuda::gemv_f16_f32_f16(
        {d_y, M}, M, K, {d_a, M * K - 1}, K, {d_x, K}
    );
    EXPECT_EQ(short_matrix, CudaOpStatus::DimensionMismatch);

    const auto status = lion::cuda::gemv_f16_f32_f16(
        {d_y, M}, M, K, {d_a, M * K}, K, {d_x, K}, false, 1.0f, 0.0f, nullptr, &diag
    );
    ASSERT_EQ(status, CudaOpStatus::Success);

    lion::cuda::memcpy_async(h_y.data(), d_y, M * sizeof(__half), cudaMemcpyDeviceToHost);

    for (std::size_t i = 0; i < M; ++i) {
        float out_val = __half2float(h_y[i]);
        float exp_val = __half2float(h_expected[i]);
        EXPECT_NEAR(out_val, exp_val, 1e-3f) << "Mismatch at index " << i;
    }

    lion::cuda::free_async(d_a);
    lion::cuda::free_async(d_x);
    lion::cuda::free_async(d_y);
}

TEST(CudaOpsTest, RoPEInplaceF16Simple) {
    OpResult diag;
    const std::size_t seq_len = 4, num_heads = 8, head_dim = 64;
    const std::size_t half_dim = head_dim / 2;
    const std::size_t total = seq_len * num_heads * head_dim;

    std::vector<__half> h_q(total), h_k(total), h_cos(seq_len * half_dim), h_sin(seq_len * half_dim);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (std::size_t i = 0; i < total; ++i) {
        h_q[i] = __float2half_rn(dist(rng));
        h_k[i] = __float2half_rn(dist(rng));
    }
    for (std::size_t i = 0; i < seq_len * half_dim; ++i) {
        float angle = static_cast<float>(i) * 0.01f;
        h_cos[i] = __float2half_rn(cosf(angle));
        h_sin[i] = __float2half_rn(sinf(angle));
    }

    // CPU reference
    std::vector<__half> h_q_ref = h_q, h_k_ref = h_k;
    for (std::size_t s = 0; s < seq_len; ++s) {
        for (std::size_t h = 0; h < num_heads; ++h) {
            for (std::size_t d = 0; d < half_dim; ++d) {
                std::size_t cos_idx = s * half_dim + d;
                float cos_val = __half2float(h_cos[cos_idx]);
                float sin_val = __half2float(h_sin[cos_idx]);

                std::size_t base = s * num_heads * head_dim + h * head_dim;

                // q
                float q1 = __half2float(h_q_ref[base + d]);
                float q2 = __half2float(h_q_ref[base + d + half_dim]);
                h_q_ref[base + d] = __float2half_rn(q1 * cos_val - q2 * sin_val);
                h_q_ref[base + d + half_dim] = __float2half_rn(q1 * sin_val + q2 * cos_val);

                // k
                float k1 = __half2float(h_k_ref[base + d]);
                float k2 = __half2float(h_k_ref[base + d + half_dim]);
                h_k_ref[base + d] = __float2half_rn(k1 * cos_val - k2 * sin_val);
                h_k_ref[base + d + half_dim] = __float2half_rn(k1 * sin_val + k2 * cos_val);
            }
        }
    }

    __half *d_q, *d_k, *d_cos, *d_sin;
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_q), total * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_k), total * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_cos), seq_len * half_dim * sizeof(__half));
    lion::cuda::malloc_async(reinterpret_cast<void**>(&d_sin), seq_len * half_dim * sizeof(__half));

    lion::cuda::memcpy_async(d_q, h_q.data(), total * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_k, h_k.data(), total * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_cos, h_cos.data(), seq_len * half_dim * sizeof(__half), cudaMemcpyHostToDevice);
    lion::cuda::memcpy_async(d_sin, h_sin.data(), seq_len * half_dim * sizeof(__half), cudaMemcpyHostToDevice);

    CudaOpStatus status = lion::cuda::rope_inplace_f16(
        {d_q, total}, {d_k, total},
        {d_cos, seq_len * half_dim}, {d_sin, seq_len * half_dim},
        seq_len, num_heads, head_dim, 0, nullptr, &diag
    );
    EXPECT_EQ(status, CudaOpStatus::Success);

    lion::cuda::memcpy_async(h_q.data(), d_q, total * sizeof(__half), cudaMemcpyDeviceToHost);
    lion::cuda::memcpy_async(h_k.data(), d_k, total * sizeof(__half), cudaMemcpyDeviceToHost);

    for (std::size_t i = 0; i < total; ++i) {
        EXPECT_EQ(h_q[i], h_q_ref[i]) << "q mismatch at index " << i;
        EXPECT_EQ(h_k[i], h_k_ref[i]) << "k mismatch at index " << i;
    }

    lion::cuda::free_async(d_q);
    lion::cuda::free_async(d_k);
    lion::cuda::free_async(d_cos);
    lion::cuda::free_async(d_sin);
}

} // namespace