#pragma once

#include "cuda_ops.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace lion::cuda {

// Device-only row-major Q6_K [rows, columns] x packed Q8_K [columns].
// Each Q6_K block is 210 bytes / 256 weights; each Q8_K block is 292 bytes.
// The Q8_K layout is the one in lion/q8_k_vec_dot.hpp. The output is FP32.
// All spans point to disjoint device memory; sizes must be exact. The caller
// owns the allocations and stream. This call synchronizes its stream and
// returns NonFiniteInput for a nonfinite Q8 scale, Q6 scale, or output.
// On any failure the output span is undefined and must not be published.
[[nodiscard]] CudaOpStatus gemv_q6_k_q8_k_f32(
    std::span<float> output, std::size_t rows, std::size_t columns,
    std::span<const std::byte> weights_q6_k,
    std::span<const std::byte> input_q8_k,
    std::span<std::uint32_t> device_error,
    cudaStream_t stream = nullptr) noexcept;

} // namespace lion::cuda
