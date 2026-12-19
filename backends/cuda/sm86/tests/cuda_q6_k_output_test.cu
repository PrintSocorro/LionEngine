#include "q6_k_output.hpp"
#include "lion/q8_k_vec_dot.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using lion::cuda::CudaOpStatus;
using lion::qwen3::detail::Q8KBlock;

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        if (cudaMalloc(&data_, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
    }
    ~DeviceBuffer() { if (data_) (void)cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    [[nodiscard]] void* get() const noexcept { return data_; }
private:
    void* data_ = nullptr;
};

void write_q6_block(std::byte* bytes, std::size_t row, std::size_t block,
                    std::uint16_t half_scale = 0x3c00U) {
    std::array<std::uint8_t, 256> quants{};
    for (std::size_t i = 0; i < quants.size(); ++i) {
        quants[i] = static_cast<std::uint8_t>((i * 7 + row * 11 + block * 5) % 64);
    }
    for (std::size_t half = 0; half < 2; ++half) {
        const auto base = half * 128;
        for (std::size_t lane = 0; lane < 32; ++lane) {
            const auto a = quants[base + lane];
            const auto b = quants[base + 32 + lane];
            const auto c = quants[base + 64 + lane];
            const auto d = quants[base + 96 + lane];
            bytes[half * 64 + lane] = static_cast<std::byte>((a & 15U) | ((c & 15U) << 4));
            bytes[half * 64 + lane + 32] = static_cast<std::byte>((b & 15U) | ((d & 15U) << 4));
            bytes[128 + half * 32 + lane] = static_cast<std::byte>(
                (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6));
        }
    }
    for (std::size_t group = 0; group < 16; ++group) {
        const auto scale = static_cast<std::int8_t>(static_cast<int>((group + row + block) % 7) - 3);
        bytes[192 + group] = static_cast<std::byte>(static_cast<std::uint8_t>(scale));
    }
    bytes[208] = static_cast<std::byte>(half_scale & 0xffU);
    bytes[209] = static_cast<std::byte>(half_scale >> 8);
}

std::vector<std::byte> weights(std::size_t rows, std::size_t blocks, bool subnormal = false) {
    std::vector<std::byte> result(rows * blocks * 210);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < blocks; ++block) {
            const auto half_scale = subnormal && row == 0 && block == 0
                ? std::uint16_t{0x0001U} : std::uint16_t{0x3c00U};
            write_q6_block(result.data() + (row * blocks + block) * 210,
                           row, block, half_scale);
        }
    }
    return result;
}

void compare_payload(const std::vector<std::byte>& raw, std::size_t rows,
                     std::size_t blocks, const std::vector<Q8KBlock>& packed) {
    std::vector<float> expected(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        ASSERT_TRUE(lion::qwen3::detail::dot_q6_k_q8_k(
            {raw.data() + row * blocks * 210, blocks * 210}, packed, expected[row]));
    }
    DeviceBuffer d_weight(raw.size()), d_input(packed.size() * sizeof(Q8KBlock));
    DeviceBuffer d_output(rows * sizeof(float)), d_error(sizeof(std::uint32_t));
    ASSERT_EQ(cudaMemcpy(d_weight.get(), raw.data(), raw.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_input.get(), packed.data(), packed.size() * sizeof(Q8KBlock),
                         cudaMemcpyHostToDevice), cudaSuccess);
    const auto status = lion::cuda::gemv_q6_k_q8_k_f32(
        {static_cast<float*>(d_output.get()), rows}, rows, blocks * 256,
        {static_cast<const std::byte*>(d_weight.get()), raw.size()},
        {static_cast<const std::byte*>(d_input.get()), packed.size() * sizeof(Q8KBlock)},
        {static_cast<std::uint32_t*>(d_error.get()), 1});
    ASSERT_EQ(status, CudaOpStatus::Success);
    std::vector<float> actual(rows);
    ASSERT_EQ(cudaMemcpy(actual.data(), d_output.get(), rows * sizeof(float),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    for (std::size_t row = 0; row < rows; ++row) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[row]),
                  std::bit_cast<std::uint32_t>(expected[row])) << "row=" << row;
    }
}

void compare(std::size_t rows, std::size_t blocks, bool subnormal = false) {
    const auto raw = weights(rows, blocks, subnormal);
    std::vector<float> activation(blocks * 256);
    for (std::size_t i = 0; i < activation.size(); ++i) {
        activation[i] = static_cast<float>(static_cast<int>(i % 37) - 18) * 0.03125F;
    }
    std::vector<Q8KBlock> packed(blocks);
    ASSERT_EQ(lion::qwen3::detail::quantize_q8_k(activation, packed),
              lion::qwen3::detail::Q8KStatus::success);
    compare_payload(raw, rows, blocks, packed);
}

TEST(CudaQ6KOutput, MatchesCpuSmallAndModelGeometry) {
    compare(1, 1);
    compare(3, 2);
    compare(257, 10);
}

TEST(CudaQ6KOutput, SubnormalScale) {
    compare(3, 2, true);
}

TEST(CudaQ6KOutput, ZeroScale) {
    auto raw = weights(3, 2);
    raw[208] = std::byte{0};
    raw[209] = std::byte{0};
    std::vector<float> activation(512, 0.125F);
    std::vector<Q8KBlock> packed(2);
    ASSERT_EQ(lion::qwen3::detail::quantize_q8_k(activation, packed),
              lion::qwen3::detail::Q8KStatus::success);
    compare_payload(raw, 3, 2, packed);
}

TEST(CudaQ6KOutput, RejectsInvalidGeometry) {
    const auto raw = weights(1, 1);
    const std::vector<Q8KBlock> packed(1);
    DeviceBuffer d_weight(raw.size()), d_input(sizeof(Q8KBlock));
    DeviceBuffer d_output(sizeof(float)), d_error(sizeof(std::uint32_t));
    const auto y = std::span<float>(static_cast<float*>(d_output.get()), 1);
    const auto w = std::span<const std::byte>(static_cast<const std::byte*>(d_weight.get()), raw.size());
    const auto x = std::span<const std::byte>(static_cast<const std::byte*>(d_input.get()), sizeof(Q8KBlock));
    const auto error = std::span<std::uint32_t>(static_cast<std::uint32_t*>(d_error.get()), 1);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(y, 0, 256, w, x, error), CudaOpStatus::InvalidArgument);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(y, 1, 255, w, x, error), CudaOpStatus::InvalidArgument);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(y, 1, 512, w, x, error), CudaOpStatus::DimensionMismatch);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(y, 1, 256, w.first(209), x, error),
              CudaOpStatus::DimensionMismatch);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(y, 1, 256, w, x.first(291), error),
              CudaOpStatus::DimensionMismatch);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(y, 1, 256, w, x, {}),
              CudaOpStatus::InvalidArgument);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(
        y, std::numeric_limits<std::size_t>::max(), 256, w, x, error),
        CudaOpStatus::Overflow);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(
        {static_cast<float*>(d_weight.get()), 1}, 1, 256, w, x, error),
        CudaOpStatus::InvalidArgument);
}

TEST(CudaQ6KOutput, RejectsNonfiniteScale) {
    auto raw = weights(1, 1);
    raw[208] = std::byte{0x00};
    raw[209] = std::byte{0x7c};
    std::vector<float> activation(256, 0.125F);
    std::array<Q8KBlock, 1> packed{};
    ASSERT_EQ(lion::qwen3::detail::quantize_q8_k(activation, packed),
              lion::qwen3::detail::Q8KStatus::success);
    DeviceBuffer d_weight(raw.size()), d_input(sizeof(Q8KBlock));
    DeviceBuffer d_output(sizeof(float)), d_error(sizeof(std::uint32_t));
    ASSERT_EQ(cudaMemcpy(d_weight.get(), raw.data(), raw.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_input.get(), packed.data(), sizeof(Q8KBlock), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(
        {static_cast<float*>(d_output.get()), 1}, 1, 256,
        {static_cast<const std::byte*>(d_weight.get()), raw.size()},
        {static_cast<const std::byte*>(d_input.get()), sizeof(Q8KBlock)},
        {static_cast<std::uint32_t*>(d_error.get()), 1}), CudaOpStatus::NonFiniteInput);
}

TEST(CudaQ6KOutput, RejectsNonfiniteInputScale) {
    const auto raw = weights(1, 1);
    std::array<Q8KBlock, 1> packed{};
    packed[0].d = std::numeric_limits<float>::quiet_NaN();
    DeviceBuffer d_weight(raw.size()), d_input(sizeof(Q8KBlock));
    DeviceBuffer d_output(sizeof(float)), d_error(sizeof(std::uint32_t));
    ASSERT_EQ(cudaMemcpy(d_weight.get(), raw.data(), raw.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_input.get(), packed.data(), sizeof(Q8KBlock), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(lion::cuda::gemv_q6_k_q8_k_f32(
        {static_cast<float*>(d_output.get()), 1}, 1, 256,
        {static_cast<const std::byte*>(d_weight.get()), raw.size()},
        {static_cast<const std::byte*>(d_input.get()), sizeof(Q8KBlock)},
        {static_cast<std::uint32_t*>(d_error.get()), 1}), CudaOpStatus::NonFiniteInput);
}

#ifdef LION_QWEN3_4B_MODEL_TEST
TEST(CudaQ6KOutput, RealModelFirstMiddleLastRows) {
    const wchar_t* path = _wgetenv(L"LION_QWEN3_4B_MODEL");
    ASSERT_NE(path, nullptr);
    const std::filesystem::path model(path);
    ASSERT_EQ(std::filesystem::file_size(model), 2'497'280'256ULL);
    constexpr std::size_t output_offset = 5'966'592;
    constexpr std::size_t row_bytes = 2560 / 256 * 210;
    constexpr std::array<std::size_t, 3> rows{0, 75'968, 151'935};
    std::ifstream file(model, std::ios::binary);
    ASSERT_TRUE(file.is_open());
    std::vector<std::byte> raw(rows.size() * row_bytes);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        file.seekg(static_cast<std::streamoff>(output_offset + rows[i] * row_bytes));
        ASSERT_TRUE(file.good());
        file.read(reinterpret_cast<char*>(raw.data() + i * row_bytes), row_bytes);
        ASSERT_EQ(file.gcount(), static_cast<std::streamsize>(row_bytes));
    }
    std::vector<float> activation(2560);
    for (std::size_t i = 0; i < activation.size(); ++i) {
        activation[i] = static_cast<float>(static_cast<int>(i % 37) - 18) * 0.03125F;
    }
    std::vector<Q8KBlock> packed(10);
    ASSERT_EQ(lion::qwen3::detail::quantize_q8_k(activation, packed),
              lion::qwen3::detail::Q8KStatus::success);
    compare_payload(raw, rows.size(), 10, packed);
}
#endif

} // namespace
