#include "cuda_ops.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <algorithm>

namespace lion::cuda {

using namespace nvcuda;

namespace {

// ---------------------------------------------------------------------
// Error checking helpers
// ---------------------------------------------------------------------
inline CudaOpStatus to_status(cudaError_t err) noexcept {
    switch (err) {
        case cudaSuccess: return CudaOpStatus::Success;
        case cudaErrorInvalidValue: return CudaOpStatus::InvalidArgument;
        case cudaErrorMisalignedAddress: return CudaOpStatus::DimensionMismatch;
        case cudaErrorMemoryAllocation: return CudaOpStatus::CudaError;
        default: return CudaOpStatus::CudaError;
    }
}

template <typename T>
inline bool check_span(const T& span, OpResult* diag) noexcept {
    if (span.empty()) {
        if (diag) diag->status = CudaOpStatus::InvalidArgument;
        return false;
    }
    return true;
}

template <typename T, typename U>
inline bool check_size_match(const T& a, const U& b, OpResult* diag) noexcept {
    if (a.size() != b.size()) {
        if (diag) diag->status = CudaOpStatus::DimensionMismatch;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------
// Tensor Core GEMM kernel (FP16, FP32 accumulation)
// ---------------------------------------------------------------------
// Uses WMMA (Warp Matrix Multiply Accumulate) API for Ampere SM 8.6
// Tile sizes: 16x16x16 (MMA_M x MMA_N x MMA_K)

constexpr int MMA_M = 16;
constexpr int MMA_N = 16;
constexpr int MMA_K = 16;

// Each block owns one 16x16 output tile. Stage both inputs so arbitrary
// leading dimensions and edge tiles still meet WMMA alignment requirements.
__global__ void gemm_f16_f32_f16_kernel(
    const __half* a, std::size_t lda, std::size_t stride_a,
    const __half* b, std::size_t ldb, std::size_t stride_b,
    __half* c, std::size_t ldc, std::size_t stride_c,
    std::size_t m, std::size_t n, std::size_t k,
    bool trans_b, float alpha, float beta
) {
    constexpr int tile_elements = MMA_M * MMA_N;
    __shared__ __align__(32) __half a_tile[MMA_M * MMA_K];
    __shared__ __align__(32) __half b_tile[MMA_K * MMA_N];
    __shared__ __align__(32) float c_tile[tile_elements];
    const auto row_start = static_cast<std::size_t>(blockIdx.y) * MMA_M;
    const auto col_start = static_cast<std::size_t>(blockIdx.x) * MMA_N;
    a += blockIdx.z * stride_a;
    b += blockIdx.z * stride_b;
    c += blockIdx.z * stride_c;

    wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    const auto zero = __float2half_rn(0.0f);

    for (std::size_t start = 0; start < k; start += MMA_K) {
        for (int index = threadIdx.x; index < MMA_M * MMA_K; index += warpSize) {
            const auto row = row_start + index / MMA_K;
            const auto inner = start + index % MMA_K;
            a_tile[index] = row < m && inner < k ? a[row * lda + inner] : zero;
        }
        for (int index = threadIdx.x; index < MMA_K * MMA_N; index += warpSize) {
            const auto inner = start + index / MMA_N;
            const auto col = col_start + index % MMA_N;
            b_tile[index] = inner < k && col < n
                ? b[trans_b ? col * ldb + inner : inner * ldb + col]
                : zero;
        }
        __syncwarp();
        wmma::load_matrix_sync(a_frag, a_tile, MMA_K);
        wmma::load_matrix_sync(b_frag, b_tile, MMA_N);
        wmma::mma_sync(accumulator, a_frag, b_frag, accumulator);
        __syncwarp();
    }

    wmma::store_matrix_sync(c_tile, accumulator, MMA_N, wmma::mem_row_major);
    __syncwarp();
    for (int index = threadIdx.x; index < tile_elements; index += warpSize) {
        const auto row = row_start + index / MMA_N;
        const auto col = col_start + index % MMA_N;
        if (row < m && col < n) {
            auto& output = c[row * ldc + col];
            const float previous = beta != 0.0f ? __half2float(output) : 0.0f;
            output = __float2half_rn(alpha * c_tile[index] + beta * previous);
        }
    }
}

bool extent_fits(std::size_t available, std::size_t count,
                 std::size_t stride, std::size_t width) noexcept {
    return width <= available && count - 1 <= (available - width) / stride;
}

constexpr std::size_t tile_count(std::size_t elements, std::size_t tile) noexcept {
    return 1 + (elements - 1) / tile;
}

// ---------------------------------------------------------------------
// GEMV kernel (FP16, FP32 accumulation)
// Optimized for small M (decode phase)
// ---------------------------------------------------------------------
__global__ void gemv_f16_f32_f16_kernel(
    const __half* __restrict__ a, std::size_t lda,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    std::size_t M, std::size_t K,
    float alpha, float beta,
    bool trans_a
) {
    const std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = blockDim.x * gridDim.x;

    if (!trans_a) {
        // y = alpha * A * x + beta * y, A is [M, K], x is [K], y is [M]
        for (std::size_t row = tid; row < M; row += stride) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                float a_val = __half2float(a[row * lda + k]);
                float x_val = __half2float(x[k]);
                sum += a_val * x_val;
            }
            float y_old = __half2float(y[row]);
            y[row] = __float2half_rn(alpha * sum + beta * y_old);
        }
    } else {
        // y = alpha * A^T * x + beta * y, A is [M, K], x is [M], y is [K]
        for (std::size_t col = tid; col < K; col += stride) {
            float sum = 0.0f;
            for (std::size_t row = 0; row < M; ++row) {
                float a_val = __half2float(a[row * lda + col]);
                float x_val = __half2float(x[row]);
                sum += a_val * x_val;
            }
            float y_old = __half2float(y[col]);
            y[col] = __float2half_rn(alpha * sum + beta * y_old);
        }
    }
}

// ---------------------------------------------------------------------
// RMSNorm kernel
// ---------------------------------------------------------------------
__global__ void rmsnorm_f16_kernel(
    __half* __restrict__ out,
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    float eps,
    std::size_t n
) {
    extern __shared__ float s_data[];

    const std::size_t tid = threadIdx.x;
    const std::size_t bid = blockIdx.x;
    const std::size_t stride = blockDim.x * gridDim.x;

    float sum_sq = 0.0f;
    for (std::size_t i = bid * blockDim.x + tid; i < n; i += stride) {
        float val = __half2float(x[i]);
        sum_sq += val * val;
    }

    s_data[tid] = sum_sq;
    __syncthreads();

    for (std::size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    float mean_sq = 0.0f;
    if (tid == 0) {
        mean_sq = s_data[0] / static_cast<float>(n);
        s_data[0] = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    float rms_scale = s_data[0];
    __syncthreads();

    for (std::size_t i = bid * blockDim.x + tid; i < n; i += stride) {
        float val = __half2float(x[i]);
        float w = __half2float(weight[i]);
        out[i] = __float2half_rn(w * val * rms_scale);
    }
}

// ---------------------------------------------------------------------
// Element-wise Add kernel
// ---------------------------------------------------------------------
__global__ void add_f16_kernel(
    __half* __restrict__ out,
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    std::size_t n
) {
    std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        out[i] = __hadd(a[i], b[i]);
    }
}

// ---------------------------------------------------------------------
// SiLU kernel
// ---------------------------------------------------------------------
__global__ void silu_f16_kernel(
    __half* __restrict__ out,
    const __half* __restrict__ x,
    std::size_t n
) {
    std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        float val = __half2float(x[i]);
        float sigmoid = 1.0f / (1.0f + expf(-val));
        out[i] = __float2half_rn(val * sigmoid);
    }
}

// ---------------------------------------------------------------------
// RoPE kernel
// ---------------------------------------------------------------------
__global__ void rope_inplace_f16_kernel(
    __half* __restrict__ q,
    __half* __restrict__ k,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    std::size_t seq_len,
    std::size_t num_heads,
    std::size_t head_dim,
    std::size_t position_offset
) {
    const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t half_dim = head_dim / 2;
    const std::size_t total_pairs = seq_len * num_heads * half_dim;

    if (idx >= total_pairs) return;

    const std::size_t seq_idx = idx / (num_heads * half_dim);
    const std::size_t head_idx = (idx % (num_heads * half_dim)) / half_dim;
    const std::size_t dim_idx = idx % half_dim;

    const std::size_t pos = position_offset + seq_idx;
    const std::size_t cos_idx = pos * half_dim + dim_idx;
    const std::size_t sin_idx = pos * half_dim + dim_idx;

    float cos_val = __half2float(cos[cos_idx]);
    float sin_val = __half2float(sin[sin_idx]);

    const std::size_t base = seq_idx * num_heads * head_dim + head_idx * head_dim;

    // q
    float q1 = __half2float(q[base + dim_idx]);
    float q2 = __half2float(q[base + dim_idx + half_dim]);
    q[base + dim_idx] = __float2half_rn(q1 * cos_val - q2 * sin_val);
    q[base + dim_idx + half_dim] = __float2half_rn(q1 * sin_val + q2 * cos_val);

    // k
    float k1 = __half2float(k[base + dim_idx]);
    float k2 = __half2float(k[base + dim_idx + half_dim]);
    k[base + dim_idx] = __float2half_rn(k1 * cos_val - k2 * sin_val);
    k[base + dim_idx + half_dim] = __float2half_rn(k1 * sin_val + k2 * cos_val);
}

} // namespace

// =====================================================================
// Public API Implementation
// =====================================================================

CudaOpStatus query_device(int device_id, DeviceInfo* info) noexcept {
    if (!info) return CudaOpStatus::InvalidArgument;

    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return to_status(err);

    info->major = prop.major;
    info->minor = prop.minor;
    info->multi_processor_count = prop.multiProcessorCount;
    info->total_global_mem = prop.totalGlobalMem;
    info->shared_mem_per_block = prop.sharedMemPerBlock;
    info->max_threads_per_block = prop.maxThreadsPerBlock;
    info->warp_size = prop.warpSize;

    return CudaOpStatus::Success;
}

CudaOpStatus set_device(int device_id) noexcept {
    return to_status(cudaSetDevice(device_id));
}

CudaOpStatus malloc_async(void** ptr, std::size_t bytes, cudaStream_t stream) noexcept {
    if (!ptr || bytes == 0) return CudaOpStatus::InvalidArgument;
    return to_status(cudaMallocAsync(ptr, bytes, stream));
}

CudaOpStatus free_async(void* ptr, cudaStream_t stream) noexcept {
    if (!ptr) return CudaOpStatus::InvalidArgument;
    return to_status(cudaFreeAsync(ptr, stream));
}

CudaOpStatus memcpy_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) noexcept {
    if (!dst || !src || bytes == 0) return CudaOpStatus::InvalidArgument;
    return to_status(cudaMemcpyAsync(dst, src, bytes, kind, stream));
}

CudaOpStatus gemm_f16_f32_f16(
    std::span<__half> c, std::size_t M, std::size_t N, std::size_t K,
    std::span<const __half> a, std::size_t lda,
    std::span<const __half> b, std::size_t ldb,
    bool trans_b,
    std::size_t ldc,
    float alpha, float beta,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    if (!check_span(a, diagnostics) || !check_span(b, diagnostics) || !check_span(c, diagnostics)) {
        return diagnostics ? diagnostics->status : CudaOpStatus::InvalidArgument;
    }
    if (M == 0 || N == 0 || K == 0) {
        if (diagnostics) diagnostics->status = CudaOpStatus::InvalidArgument;
        return CudaOpStatus::InvalidArgument;
    }
    if (lda < K || ldb < (trans_b ? K : N) || ldc < N) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }
    if (!extent_fits(a.size(), M, lda, K)
        || !extent_fits(b.size(), trans_b ? N : K, ldb, trans_b ? K : N)
        || !extent_fits(c.size(), M, ldc, N)
        || tile_count(N, MMA_N) > 2147483647u || tile_count(M, MMA_M) > 65535u) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }

    const dim3 grid(static_cast<unsigned>(tile_count(N, MMA_N)),
                    static_cast<unsigned>(tile_count(M, MMA_M)));
    gemm_f16_f32_f16_kernel<<<grid, 32, 0, stream>>>(
        a.data(), lda, 0, b.data(), ldb, 0, c.data(), ldc, 0,
        M, N, K, trans_b, alpha, beta
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return to_status(err);

    if (stream) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    return to_status(err);
}

CudaOpStatus gemm_f16_f32_f16(
    std::span<__half> c, std::size_t M, std::size_t N, std::size_t K,
    std::span<const __half> a,
    std::span<const __half> b,
    float alpha, float beta,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    return gemm_f16_f32_f16(c, M, N, K, a, K, b, N, false, N, alpha, beta, stream, diagnostics);
}

CudaOpStatus gemv_f16_f32_f16(
    std::span<__half> y, std::size_t M, std::size_t K,
    std::span<const __half> a, std::size_t lda,
    std::span<const __half> x,
    bool trans_a,
    float alpha, float beta,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    if (!check_span(a, diagnostics) || !check_span(x, diagnostics) || !check_span(y, diagnostics)) {
        return diagnostics ? diagnostics->status : CudaOpStatus::InvalidArgument;
    }
    if (M == 0 || K == 0) {
        if (diagnostics) diagnostics->status = CudaOpStatus::InvalidArgument;
        return CudaOpStatus::InvalidArgument;
    }
    const auto input_size = trans_a ? M : K;
    const auto output_size = trans_a ? K : M;
    if (lda < K || x.size() < input_size || y.size() < output_size
        || !extent_fits(a.size(), M, lda, K)) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }

    constexpr int block_size = 256;
    const auto grid_size = std::min<std::size_t>(1024, tile_count(output_size, block_size));
    gemv_f16_f32_f16_kernel<<<grid_size, block_size, 0, stream>>>(
        a.data(), lda, x.data(), y.data(), M, K, alpha, beta, trans_a
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return to_status(err);

    if (stream) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    return to_status(err);
}

CudaOpStatus batched_gemm_f16_f32_f16(
    std::span<__half> c, std::size_t batch_count,
    std::size_t M, std::size_t N, std::size_t K,
    std::span<const __half> a, std::size_t stride_a,
    std::span<const __half> b, std::size_t stride_b,
    std::size_t stride_c,
    float alpha, float beta,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    if (!check_span(a, diagnostics) || !check_span(b, diagnostics) || !check_span(c, diagnostics)) {
        return diagnostics ? diagnostics->status : CudaOpStatus::InvalidArgument;
    }
    if (batch_count == 0 || M == 0 || N == 0 || K == 0) {
        if (diagnostics) diagnostics->status = CudaOpStatus::InvalidArgument;
        return CudaOpStatus::InvalidArgument;
    }
    if (M > stride_a / K || N > stride_b / K || M > stride_c / N
        || !extent_fits(a.size(), batch_count, stride_a, M * K)
        || !extent_fits(b.size(), batch_count, stride_b, N * K)
        || !extent_fits(c.size(), batch_count, stride_c, M * N)
        || tile_count(N, MMA_N) > 2147483647u || tile_count(M, MMA_M) > 65535u
        || batch_count > 65535u) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }

    const dim3 grid(static_cast<unsigned>(tile_count(N, MMA_N)),
                    static_cast<unsigned>(tile_count(M, MMA_M)),
                    static_cast<unsigned>(batch_count));
    gemm_f16_f32_f16_kernel<<<grid, 32, 0, stream>>>(
        a.data(), K, stride_a, b.data(), K, stride_b, c.data(), N, stride_c,
        M, N, K, true, alpha, beta
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return to_status(err);

    if (stream) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    return to_status(err);
}

CudaOpStatus rmsnorm_f16(
    std::span<__half> out, std::span<const __half> x, std::span<const __half> weight,
    float eps,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    if (!check_span(x, diagnostics) || !check_span(weight, diagnostics) || !check_span(out, diagnostics)) {
        return diagnostics ? diagnostics->status : CudaOpStatus::InvalidArgument;
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        if (diagnostics) diagnostics->status = CudaOpStatus::InvalidArgument;
        return CudaOpStatus::InvalidArgument;
    }
    if (x.size() != weight.size() || x.size() != out.size()) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }

    const int block_size = 256;
    const int grid_size = 1; // Single block for now, handles any size with grid-stride loop
    const std::size_t shared_mem = block_size * sizeof(float);

    rmsnorm_f16_kernel<<<grid_size, block_size, shared_mem, stream>>>(
        out.data(), x.data(), weight.data(), eps, x.size()
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return to_status(err);

    if (stream) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    return to_status(err);
}

CudaOpStatus add_f16(
    std::span<__half> out,
    std::span<const __half> a,
    std::span<const __half> b,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    if (!check_span(a, diagnostics) || !check_span(b, diagnostics) || !check_span(out, diagnostics)) {
        return diagnostics ? diagnostics->status : CudaOpStatus::InvalidArgument;
    }
    if (!check_size_match(a, b, diagnostics) || !check_size_match(a, out, diagnostics)) {
        return diagnostics ? diagnostics->status : CudaOpStatus::DimensionMismatch;
    }

    const int block_size = 256;
    const int grid_size = (static_cast<int>(a.size()) + block_size - 1) / block_size;

    add_f16_kernel<<<grid_size, block_size, 0, stream>>>(
        out.data(), a.data(), b.data(), a.size()
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return to_status(err);

    if (stream) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    return to_status(err);
}

CudaOpStatus silu_f16(
    std::span<__half> out,
    std::span<const __half> x,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    if (!check_span(x, diagnostics) || !check_span(out, diagnostics)) {
        return diagnostics ? diagnostics->status : CudaOpStatus::InvalidArgument;
    }
    if (x.size() != out.size()) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }

    const int block_size = 256;
    const int grid_size = (static_cast<int>(x.size()) + block_size - 1) / block_size;

    silu_f16_kernel<<<grid_size, block_size, 0, stream>>>(
        out.data(), x.data(), x.size()
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return to_status(err);

    if (stream) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    return to_status(err);
}

CudaOpStatus rope_inplace_f16(
    std::span<__half> q, std::span<__half> k,
    std::span<const __half> cos, std::span<const __half> sin,
    std::size_t seq_len, std::size_t num_heads, std::size_t head_dim,
    std::size_t position_offset,
    cudaStream_t stream,
    OpResult* diagnostics
) noexcept {
    if (head_dim % 2 != 0) {
        if (diagnostics) diagnostics->status = CudaOpStatus::InvalidArgument;
        return CudaOpStatus::InvalidArgument;
    }
    const std::size_t half_dim = head_dim / 2;
    const std::size_t total_pairs = seq_len * num_heads * half_dim;

    if (q.size() < seq_len * num_heads * head_dim || k.size() < seq_len * num_heads * head_dim) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }
    if (cos.size() < (position_offset + seq_len) * half_dim || sin.size() < (position_offset + seq_len) * half_dim) {
        if (diagnostics) diagnostics->status = CudaOpStatus::DimensionMismatch;
        return CudaOpStatus::DimensionMismatch;
    }

    const int block_size = 256;
    const int grid_size = (static_cast<int>(total_pairs) + block_size - 1) / block_size;

    rope_inplace_f16_kernel<<<grid_size, block_size, 0, stream>>>(
        q.data(), k.data(), cos.data(), sin.data(),
        seq_len, num_heads, head_dim, position_offset
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return to_status(err);

    if (stream) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    return to_status(err);
}

} // namespace lion::cuda