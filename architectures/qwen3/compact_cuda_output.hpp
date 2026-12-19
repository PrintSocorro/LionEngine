#pragma once

// Private to forward.cpp in a CUDA-enabled build.
#include "cuda_output.hpp"
#include "q6_k_output.hpp"
#include "lion/q8_k_vec_dot.hpp"
#include "lion/qwen3_forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

namespace lion::qwen3 {

// Owns the device copy of one complete Q6_K output matrix and its reusable
// Q8_K input, FP32 logits and error scratch. The session owns this object and
// never falls back to CPU if construction or projection fails.
class CompactCudaOutput final {
    struct Layout {
        std::size_t weight_bytes{};
        std::size_t input_offset{};
        std::size_t input_bytes{};
        std::size_t output_offset{};
        std::size_t output_bytes{};
        std::size_t error_offset{};
        std::size_t total_bytes{};
    };

    static bool add(std::size_t a, std::size_t b, std::size_t& result) noexcept {
        constexpr auto maximum = std::numeric_limits<std::size_t>::max();
        if (b > maximum - a) return false;
        result = a + b;
        return true;
    }

    static bool align(std::size_t value, std::size_t alignment, std::size_t& result) noexcept {
        constexpr auto maximum = std::numeric_limits<std::size_t>::max();
        if (value > maximum - (alignment - 1)) return false;
        result = (value + alignment - 1) / alignment * alignment;
        return true;
    }

    static bool layout(std::size_t rows, std::size_t columns, Layout& result) noexcept {
        using detail::Q8KBlock;
        static_assert(sizeof(Q8KBlock) == detail::q8_k_bytes);
        if (!rows || !columns || columns % detail::q8_k_elements != 0) return false;
        const auto blocks = columns / detail::q8_k_elements;
        constexpr auto maximum = std::numeric_limits<std::size_t>::max();
        if (blocks > maximum / detail::q6_k_bytes ||
            blocks > maximum / detail::q8_k_bytes) return false;
        const auto row_bytes = blocks * detail::q6_k_bytes;
        if (rows > maximum / row_bytes) return false;
        result.weight_bytes = rows * row_bytes;
        result.input_bytes = blocks * detail::q8_k_bytes;
        if (rows > maximum / sizeof(float)) return false;
        result.output_bytes = rows * sizeof(float);
        std::size_t input_end{};
        std::size_t output_end{};
        if (!align(result.weight_bytes, 256, result.input_offset) ||
            !add(result.input_offset, result.input_bytes, input_end) ||
            !align(input_end, 256, result.output_offset) ||
            !add(result.output_offset, result.output_bytes, output_end) ||
            !align(output_end, 16, result.error_offset) ||
            !add(result.error_offset, sizeof(std::uint32_t), result.total_bytes)) return false;
        return result.total_bytes != 0;
    }

    static void check(cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA compact output ") + operation + ": " +
                                     cudaGetErrorString(status));
        }
    }

    struct Storage {
        int device = -1;
        cudaStream_t stream = nullptr;
        void* allocation = nullptr;

        Storage() = default;
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;
        ~Storage() {
            if (!stream && !allocation) return;
            int previous = -1;
            const bool restore = stream && cudaGetDevice(&previous) == cudaSuccess &&
                                 previous != device;
            if (restore) (void)cudaSetDevice(device);
            if (stream) (void)cudaStreamSynchronize(stream);
            if (allocation) (void)cudaFree(allocation);
            if (stream) (void)cudaStreamDestroy(stream);
            if (restore) (void)cudaSetDevice(previous);
        }
    };

    [[nodiscard]] std::byte* weights() const noexcept {
        return static_cast<std::byte*>(storage_.allocation);
    }
    [[nodiscard]] std::byte* input() const noexcept {
        return weights() + layout_.input_offset;
    }
    [[nodiscard]] float* output() const noexcept {
        return reinterpret_cast<float*>(weights() + layout_.output_offset);
    }
    [[nodiscard]] std::uint32_t* error() const noexcept {
        return reinterpret_cast<std::uint32_t*>(weights() + layout_.error_offset);
    }

    std::size_t rows_{};
    std::size_t columns_{};
    std::size_t blocks_{};
    Layout layout_{};
    Storage storage_;
    std::vector<float> host_logits_;

public:
    // Validates the complete Q6_K payload and the VRAM reserve before allocation.
    explicit CompactCudaOutput(const CompactTensor& weight) {
        if (weight.type() != gguf::TensorType::q6_k) {
            throw std::invalid_argument("Compact Qwen3 CUDA output requires Q6_K weights");
        }
        rows_ = weight.rows();
        columns_ = weight.columns();
        if (!rows_ || !columns_ || columns_ % detail::q8_k_elements != 0) {
            throw std::invalid_argument(
                "Compact Qwen3 CUDA output requires positive rows and columns divisible by 256");
        }
        if (!layout(rows_, columns_, layout_)) {
            throw std::overflow_error("Compact Qwen3 CUDA output size overflow");
        }
        blocks_ = columns_ / detail::q8_k_elements;
        const auto payload = weight.encoded_payload();
        if (payload.size() != layout_.weight_bytes) {
            throw std::invalid_argument("Compact Qwen3 CUDA output payload size mismatch");
        }
        host_logits_.resize(rows_);
        check(cudaGetDevice(&storage_.device), "get device");
        check(cudaStreamCreateWithFlags(&storage_.stream, cudaStreamNonBlocking), "create stream");
        std::size_t free_bytes{}, total_bytes{};
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "query VRAM");
        if (!cuda_output_detail::fits(free_bytes, layout_.total_bytes)) {
            throw std::runtime_error("CUDA compact output insufficient VRAM: need " +
                                     std::to_string(layout_.total_bytes) +
                                     " bytes plus 1 GiB reserve, free " +
                                     std::to_string(free_bytes));
        }
        void* allocation = nullptr;
        check(cudaMalloc(&allocation, layout_.total_bytes), "allocate buffers");
        storage_.allocation = allocation;
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "query VRAM after allocation");
        if (free_bytes < cuda_output_detail::reserve) {
            throw std::runtime_error("CUDA compact output left less than 1 GiB VRAM free");
        }
        check(cudaMemcpyAsync(weights(), payload.data(), layout_.weight_bytes,
                              cudaMemcpyHostToDevice, storage_.stream), "upload weights");
        check(cudaStreamSynchronize(storage_.stream), "upload sync");
    }

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t columns() const noexcept { return columns_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return layout_.total_bytes; }

    // Publishes logits only after a successful kernel, D2H copy and finiteness
    // check. On failure or cancellation logits stays untouched and the caller
    // discards the session prefix.
    void project(std::span<float> logits, std::span<const detail::Q8KBlock> packed,
                 std::stop_token stop) {
        if (logits.size() != rows_ || packed.size() != blocks_) {
            throw std::invalid_argument("CUDA compact output buffer shape mismatch");
        }
        if (stop.stop_requested()) throw ForwardCancelled();
        int device = -1;
        check(cudaGetDevice(&device), "get device");
        if (device != storage_.device) throw std::runtime_error("CUDA compact output device changed");
        check(cudaMemcpyAsync(input(), packed.data(), layout_.input_bytes,
                              cudaMemcpyHostToDevice, storage_.stream), "upload Q8_K");
        const auto status = lion::cuda::gemv_q6_k_q8_k_f32(
            {output(), rows_}, rows_, columns_,
            {weights(), layout_.weight_bytes},
            {input(), layout_.input_bytes},
            {error(), 1}, storage_.stream);
        if (status == lion::cuda::CudaOpStatus::NonFiniteInput) {
            throw std::runtime_error("CUDA compact output encountered a nonfinite weight scale, input scale or logit");
        }
        if (status != lion::cuda::CudaOpStatus::Success) {
            throw std::runtime_error("CUDA compact output GEMV failed, status " +
                                     std::to_string(static_cast<int>(status)));
        }
        check(cudaMemcpyAsync(host_logits_.data(), output(), layout_.output_bytes,
                              cudaMemcpyDeviceToHost, storage_.stream), "download logits");
        check(cudaStreamSynchronize(storage_.stream), "logit sync");
        if (stop.stop_requested()) throw ForwardCancelled();
        for (const float value : host_logits_) {
            if (!std::isfinite(value)) throw std::overflow_error("Nonfinite CUDA compact logit");
        }
        std::copy(host_logits_.begin(), host_logits_.end(), logits.begin());
    }
};

} // namespace lion::qwen3
