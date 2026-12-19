#include "q6_k_output.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace lion::cuda {
namespace {

constexpr std::size_t qk = 256;
constexpr std::size_t q6_bytes = 210;
constexpr std::size_t q8_bytes = 292;

__device__ std::uint16_t u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8);
}

__device__ float f32(const std::uint8_t* p) {
    const auto bits = static_cast<std::uint32_t>(p[0]) |
        (static_cast<std::uint32_t>(p[1]) << 8) |
        (static_cast<std::uint32_t>(p[2]) << 16) |
        (static_cast<std::uint32_t>(p[3]) << 24);
    return __uint_as_float(bits);
}

__device__ bool finite_half(std::uint16_t bits) {
    return (bits & 0x7c00U) != 0x7c00U;
}

// Match the finite half decoder used by the CPU Q6_K dot reference.
__device__ float half_f32(std::uint16_t bits) {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
    const auto exponent = (bits >> 10) & 0x1fU;
    const auto mantissa = bits & 0x03ffU;
    if (!exponent) {
        const float magnitude = ldexpf(static_cast<float>(mantissa), -24);
        return __uint_as_float(__float_as_uint(magnitude) | sign);
    }
    return __uint_as_float(sign |
        ((static_cast<std::uint32_t>(exponent) + 112U) << 23) |
        (static_cast<std::uint32_t>(mantissa) << 13));
}

__global__ void q6_q8_rows(const std::uint8_t* weights, const std::uint8_t* input,
                           float* output, std::size_t rows, std::size_t blocks,
                           std::uint32_t* error) {
    const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sums[8]{};
    float sum = 0.0F;
    const auto* row_weights = weights + row * blocks * q6_bytes;
    for (std::size_t block = 0; block < blocks; ++block) {
        const auto* w = row_weights + block * q6_bytes;
        const auto* x = input + block * q8_bytes;
        const float x_scale = f32(x);
        const auto scale_bits = u16(w + 208);
        if (!isfinite(x_scale) || !finite_half(scale_bits)) {
            atomicOr(error, 1U);
            return;
        }
        std::int8_t unpacked[qk];
        for (int half = 0; half < 2; ++half) {
            const auto* low = w + half * 64;
            const auto* high = w + 128 + half * 32;
            const int base = half * 128;
            for (int lane = 0; lane < 32; ++lane) {
                const auto low0 = low[lane];
                const auto low1 = low[lane + 32];
                const auto upper = high[lane];
                unpacked[base + lane] = static_cast<std::int8_t>(
                    ((low0 & 15U) | ((upper & 3U) << 4)) - 32);
                unpacked[base + 32 + lane] = static_cast<std::int8_t>(
                    ((low1 & 15U) | (((upper >> 2) & 3U) << 4)) - 32);
                unpacked[base + 64 + lane] = static_cast<std::int8_t>(
                    ((low0 >> 4) | (((upper >> 4) & 3U) << 4)) - 32);
                unpacked[base + 96 + lane] = static_cast<std::int8_t>(
                    ((low1 >> 4) | (((upper >> 6) & 3U) << 4)) - 32);
            }
        }
        std::int32_t lanes[8]{};
        int group = 0;
        for (int segment = 0; segment < 16; ++segment) {
            const int scale = static_cast<std::int8_t>(w[192 + segment]);
            for (int repeat = 0; repeat < 2; ++repeat, ++group) {
                const int base = group * 8;
                for (int lane = 0; lane < 8; ++lane) {
                    const int quant = static_cast<std::int8_t>(x[4 + base + lane]);
                    lanes[lane] += scale * quant * unpacked[base + lane];
                }
            }
        }
        const float scale = __fmul_rn(half_f32(scale_bits), x_scale);
        for (int lane = 0; lane < 8; ++lane) {
            sums[lane] = __fadd_rn(sums[lane],
                __fmul_rn(scale, static_cast<float>(lanes[lane])));
        }
    }
    for (const float lane : sums) sum = __fadd_rn(sum, lane);
    if (!isfinite(sum)) {
        atomicOr(error, 1U);
        return;
    }
    output[row] = sum;
}

bool overlaps(const void* a, std::size_t a_bytes, const void* b,
              std::size_t b_bytes) noexcept {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    if (a_bytes > std::numeric_limits<std::uintptr_t>::max() - x ||
        b_bytes > std::numeric_limits<std::uintptr_t>::max() - y) return true;
    return x < y + b_bytes && y < x + a_bytes;
}

} // namespace

CudaOpStatus gemv_q6_k_q8_k_f32(
    std::span<float> output, std::size_t rows, std::size_t columns,
    std::span<const std::byte> weights_q6_k,
    std::span<const std::byte> input_q8_k,
    std::span<std::uint32_t> device_error,
    cudaStream_t stream) noexcept {
    if (!output.data() || !weights_q6_k.data() || !input_q8_k.data() ||
        !device_error.data() || !rows || !columns || columns % qk) {
        return CudaOpStatus::InvalidArgument;
    }
    const auto blocks = columns / qk;
    if (blocks > std::numeric_limits<std::size_t>::max() / q6_bytes ||
        blocks > std::numeric_limits<std::size_t>::max() / q8_bytes ||
        rows > std::numeric_limits<std::size_t>::max() / (blocks * q6_bytes) ||
        rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) * 128) {
        return CudaOpStatus::Overflow;
    }
    const auto weight_bytes = rows * blocks * q6_bytes;
    const auto input_bytes = blocks * q8_bytes;
    if (output.size() != rows || weights_q6_k.size() != weight_bytes ||
        input_q8_k.size() != input_bytes || device_error.size() != 1) {
        return CudaOpStatus::DimensionMismatch;
    }
    if (overlaps(output.data(), output.size_bytes(), weights_q6_k.data(), weight_bytes) ||
        overlaps(output.data(), output.size_bytes(), input_q8_k.data(), input_bytes) ||
        overlaps(output.data(), output.size_bytes(), device_error.data(), sizeof(std::uint32_t)) ||
        overlaps(weights_q6_k.data(), weight_bytes, input_q8_k.data(), input_bytes) ||
        overlaps(weights_q6_k.data(), weight_bytes, device_error.data(), sizeof(std::uint32_t)) ||
        overlaps(input_q8_k.data(), input_bytes, device_error.data(), sizeof(std::uint32_t))) {
        return CudaOpStatus::InvalidArgument;
    }
    auto status = cudaMemsetAsync(device_error.data(), 0, sizeof(std::uint32_t), stream);
    if (status != cudaSuccess) return CudaOpStatus::CudaError;
    constexpr unsigned threads = 128;
    const auto grid = static_cast<unsigned>((rows + threads - 1) / threads);
    q6_q8_rows<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const std::uint8_t*>(weights_q6_k.data()),
        reinterpret_cast<const std::uint8_t*>(input_q8_k.data()),
        output.data(), rows, blocks, device_error.data());
    if (cudaGetLastError() != cudaSuccess) return CudaOpStatus::CudaError;
    std::uint32_t invalid = 0;
    status = cudaMemcpyAsync(&invalid, device_error.data(), sizeof(invalid),
                             cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
        return CudaOpStatus::CudaError;
    }
    return invalid ? CudaOpStatus::NonFiniteInput : CudaOpStatus::Success;
}

} // namespace lion::cuda
