#pragma once

#include <span>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace lion::cuda {

// Error codes for CUDA operations
enum class CudaOpStatus : std::int32_t {
    Success = 0,
    InvalidArgument = -1,
    DimensionMismatch = -2,
    NonFiniteInput = -3,
    Overflow = -4,
    CudaError = -5,
    UnsupportedArchitecture = -6,
};

// Result structure for operations that need to report diagnostics
struct OpResult {
    CudaOpStatus status = CudaOpStatus::Success;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    bool has_nan = false;
    bool has_inf = false;
};

// =====================================================================
// Device Properties & Initialization
// =====================================================================
struct DeviceInfo {
    int major = 0;
    int minor = 0;
    int multi_processor_count = 0;
    std::size_t total_global_mem = 0;
    std::size_t shared_mem_per_block = 0;
    int max_threads_per_block = 0;
    int warp_size = 0;
};

[[nodiscard]] CudaOpStatus query_device(int device_id, DeviceInfo* info) noexcept;
[[nodiscard]] CudaOpStatus set_device(int device_id) noexcept;

// =====================================================================
// Memory Management
// =====================================================================
[[nodiscard]] CudaOpStatus malloc_async(void** ptr, std::size_t bytes, cudaStream_t stream = nullptr) noexcept;
[[nodiscard]] CudaOpStatus free_async(void* ptr, cudaStream_t stream = nullptr) noexcept;
[[nodiscard]] CudaOpStatus memcpy_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream = nullptr) noexcept;

// =====================================================================
// GEMM: C = alpha * A * B + beta * C (Row-Major)
// FP16 inputs, FP32 accumulation, FP16 output
// Uses Tensor Cores on SM 8.6 (Ampere)
// =====================================================================
// Shapes:
//   A: [M, K] (row-major, lda >= K)
//   B: [K, N] (row-major, ldb >= N) if !trans_b
//   B: [N, K] (row-major, ldb >= K) if trans_b
//   C: [M, N] (row-major, ldc >= N)
//   alpha, beta: scalars in FP32
// Output and input spans must not overlap. M, N, K > 0.
[[nodiscard]] CudaOpStatus gemm_f16_f32_f16(
    std::span<__half> c, std::size_t M, std::size_t N, std::size_t K,
    std::span<const __half> a, std::size_t lda,
    std::span<const __half> b, std::size_t ldb,
    bool trans_b,
    std::size_t ldc,
    float alpha = 1.0f, float beta = 0.0f,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// Convenience overload for standard row-major (no transpose, lda=K, ldb=N, ldc=N)
[[nodiscard]] CudaOpStatus gemm_f16_f32_f16(
    std::span<__half> c, std::size_t M, std::size_t N, std::size_t K,
    std::span<const __half> a,
    std::span<const __half> b,
    float alpha = 1.0f, float beta = 0.0f,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// GEMV: y = alpha * A * x + beta * y (Row-Major)
// FP16 inputs, FP32 accumulation, FP16 output
// Optimized for decode (M=1 or small M) on SM 8.6
// =====================================================================
// Shapes:
//   A: [M, K] (row-major, lda >= K)
//   x: [K] (if !trans_a) or [M] (if trans_a)
//   y: [M] (if !trans_a) or [K] (if trans_a)
//   alpha, beta: scalars in FP32
// Output and input spans must not overlap.
[[nodiscard]] CudaOpStatus gemv_f16_f32_f16(
    std::span<__half> y, std::size_t M, std::size_t K,
    std::span<const __half> a, std::size_t lda,
    std::span<const __half> x,
    bool trans_a = false,
    float alpha = 1.0f, float beta = 0.0f,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// Batched GEMM for Attention (Q * K^T)
// FP16 inputs, FP32 accumulation, FP16 output
// =====================================================================
// batch_count independent GEMMs: C[i] = A[i] * B[i]^T
//   A: [batch, M, K] (row-major per batch)
//   B: [batch, N, K] (row-major per batch)
//   C: [batch, M, N] (row-major per batch)
//   Strides: stride_a, stride_b, stride_c between batches
[[nodiscard]] CudaOpStatus batched_gemm_f16_f32_f16(
    std::span<__half> c, std::size_t batch_count,
    std::size_t M, std::size_t N, std::size_t K,
    std::span<const __half> a, std::size_t stride_a,
    std::span<const __half> b, std::size_t stride_b,
    std::size_t stride_c,
    float alpha = 1.0f, float beta = 0.0f,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// RMSNorm (Root Mean Square Normalization)
// FP16 input, FP32 accumulation, FP16 output
// =====================================================================
// out[i] = weight[i] * (x[i] / sqrt(mean(x^2) + eps))
// x: input array of length n (can be same as out for in-place)
// weight: scale array of length n, disjoint from out
// out: output array of length n
// eps: finite positive constant for numerical stability (typically 1e-6f)
[[nodiscard]] CudaOpStatus rmsnorm_f16(
    std::span<__half> out, std::span<const __half> x, std::span<const __half> weight,
    float eps,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// Element-wise Addition (FP16)
// =====================================================================
// out[i] = a[i] + b[i] for i in [0, n)
// Spans must be nonempty and equal in size.
[[nodiscard]] CudaOpStatus add_f16(
    std::span<__half> out,
    std::span<const __half> a,
    std::span<const __half> b,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// SiLU / Swish Activation (FP16)
// =====================================================================
// out[i] = x[i] * sigmoid(x[i])
[[nodiscard]] CudaOpStatus silu_f16(
    std::span<__half> out,
    std::span<const __half> x,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// RoPE (Rotary Positional Embedding) - In-place
// =====================================================================
// Applies RoPE to q and k tensors in-place
//   q: [num_heads, head_dim] or [seq_len, num_heads, head_dim]
//   k: [num_heads, head_dim] or [seq_len, num_heads, head_dim]
//   cos/sin: precomputed tables of size [max_seq_len, head_dim/2]
[[nodiscard]] CudaOpStatus rope_inplace_f16(
    std::span<__half> q, std::span<__half> k,
    std::span<const __half> cos, std::span<const __half> sin,
    std::size_t seq_len, std::size_t num_heads, std::size_t head_dim,
    std::size_t position_offset,
    cudaStream_t stream = nullptr,
    OpResult* diagnostics = nullptr
) noexcept;

// =====================================================================
// Tolerance Constants
// =====================================================================
// Recommended tolerances for FP16 (Tensor Core) vs FP32 reference
inline constexpr float kAbsTolF16 = 1e-3f;
inline constexpr float kRelTolF16 = 1e-2f;

// For operations with accumulation (matmul), slightly relaxed
inline constexpr float kAbsTolMatmulF16 = 5e-3f;
inline constexpr float kRelTolMatmulF16 = 5e-2f;

} // namespace lion::cuda