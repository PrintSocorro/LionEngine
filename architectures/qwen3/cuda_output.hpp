#pragma once

// Private to forward.cpp in a CUDA-enabled build.
#include "cuda_ops.hpp"
#include "lion/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace lion::qwen3 {

namespace cuda_output_detail {
constexpr std::size_t reserve = 1ULL << 30;
constexpr bool fits(std::size_t available, std::size_t bytes) noexcept {
    return available >= reserve && bytes <= available - reserve;
}
constexpr bool valid_size(std::size_t rows, std::size_t cols) noexcept {
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(__half);
    return rows && cols && rows <= limit && cols <= limit - rows &&
           rows <= (limit - rows - cols) / cols;
}
static_assert(fits(reserve + 6, 6) && !fits(reserve + 5, 6) && !fits(0, 6));
static_assert(valid_size(151936, 1024) && !valid_size(0, 1) &&
              !valid_size(std::numeric_limits<std::size_t>::max(), 2) &&
              !valid_size(1ULL << 32, 1ULL << 32));
} // namespace cuda_output_detail

class CudaOutput final {
    static void check(cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA output ") + operation +
                                     ": " + cudaGetErrorString(status));
        }
    }

    // Independent owner so failures during allocation or upload unwind safely.
    struct Storage {
        int device = -1;
        cudaStream_t stream = nullptr;
        __half* data = nullptr;

        Storage() = default;
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;
        ~Storage() {
            if (!stream) return;
            int previous = -1;
            const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != device;
            if (restore) (void)cudaSetDevice(device);
            (void)cudaStreamSynchronize(stream);
            if (data) (void)cudaFree(data);
            (void)cudaStreamDestroy(stream);
            if (restore) (void)cudaSetDevice(previous);
        }
    };

    static std::size_t allocation_bytes(std::size_t rows, std::size_t cols) {
        if (!cuda_output_detail::valid_size(rows, cols)) {
            throw std::overflow_error("CUDA output projection size overflow");
        }
        return (rows * cols + cols + rows) * sizeof(__half);
    }

    static __half narrow(float value) {
        if (!std::isfinite(value) || std::abs(value) > 65504.f) {
            throw std::overflow_error("CUDA output weight or activation outside finite FP16 range");
        }
        return __float2half_rn(value);
    }

    void upload(__half* dst, std::span<const __half> src) {
        check(cudaMemcpyAsync(dst, src.data(), src.size_bytes(), cudaMemcpyHostToDevice,
                              storage_.stream), "upload");
        check(cudaStreamSynchronize(storage_.stream), "upload sync");
    }

    const std::size_t rows_, cols_;
    std::vector<__half> input_, output_;
    Storage storage_;

public:
    static void require_device() {
        int device;
        check(cudaGetDevice(&device), "unavailable (current device)");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, device), "device properties");
        if (properties.major != 8 || properties.minor != 6) {
            throw std::runtime_error("CUDA output requires an SM 8.6 device");
        }
    }

    // Session has already checked the GGUF [embedding, vocab] shape.
    // Each contiguous row is one token. The allocation holds [W | x | y].
    explicit CudaOutput(const Tensor& weight)
        : rows_(weight.shape()[1]), cols_(weight.shape()[0]) {
        const auto bytes = allocation_bytes(rows_, cols_);
        check(cudaGetDevice(&storage_.device), "get device");
        check(cudaStreamCreateWithFlags(&storage_.stream, cudaStreamNonBlocking), "create stream");
        std::size_t free_bytes{}, total{};
        check(cudaMemGetInfo(&free_bytes, &total), "query VRAM");
        if (!cuda_output_detail::fits(free_bytes, bytes)) {
            throw std::runtime_error("CUDA output insufficient VRAM: need " + std::to_string(bytes) +
                                     " bytes plus 1 GiB reserve, free " + std::to_string(free_bytes));
        }
        input_.resize(cols_);
        output_.resize(rows_);
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, bytes), "allocate projection");
        storage_.data = static_cast<__half*>(ptr);

        // Bound the temporary host copy to 4 MiB, even for the full vocabulary.
        const auto values = weight.values();
        std::vector<__half> chunk(std::min<std::size_t>(values.size(), 1U << 21));
        for (std::size_t offset = 0; offset < values.size();) {
            const auto n = std::min(chunk.size(), values.size() - offset);
            std::transform(values.data() + offset, values.data() + offset + n, chunk.data(), narrow);
            upload(storage_.data + offset, {chunk.data(), n});
            offset += n;
        }
    }

    void project(std::span<float> logits, std::span<const float> normalized) {
        if (normalized.size() != cols_ || logits.size() != rows_) {
            throw std::invalid_argument("CUDA output buffer shape mismatch");
        }
        int device;
        check(cudaGetDevice(&device), "get device");
        if (device != storage_.device) throw std::runtime_error("CUDA output device changed");

        auto* x = storage_.data + rows_ * cols_;
        auto* y = x + cols_;
        const auto y_bytes = rows_ * sizeof(__half);
        std::transform(normalized.begin(), normalized.end(), input_.begin(), narrow);
        upload(x, input_);
        // The current GEMV reads y even when beta is zero. Do not propagate
        // indeterminate values or a previous overflow through 0 * NaN.
        check(cudaMemsetAsync(y, 0, y_bytes, storage_.stream), "clear logits");
        const auto status = lion::cuda::gemv_f16_f32_f16(
            {y, rows_}, rows_, cols_, {storage_.data, rows_ * cols_}, cols_,
            {x, cols_}, false, 1.f, 0.f, storage_.stream);
        if (status != lion::cuda::CudaOpStatus::Success) {
            throw std::runtime_error("CUDA output GEMV failed, status " +
                                     std::to_string(static_cast<int>(status)));
        }
        check(cudaMemcpyAsync(output_.data(), y, y_bytes, cudaMemcpyDeviceToHost,
                              storage_.stream), "download logits");
        check(cudaStreamSynchronize(storage_.stream), "logit sync");
        for (std::size_t i = 0; i < rows_; ++i) {
            const float value = __half2float(output_[i]);
            if (!std::isfinite(value)) throw std::overflow_error("Nonfinite CUDA output logit");
            logits[i] = value;
        }
    }
};

} // namespace lion::qwen3
