#include "softmax_x64.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>

namespace {
using lion::qwen3::AttentionStatus;
using lion::qwen3::detail::softmax_x64_in_place;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<std::size_t N>
void expect_bits(std::array<float, N> row, const std::uint32_t (&expected)[N]) {
    check(softmax_x64_in_place(row) == AttentionStatus::Success, "valid row");
    for (std::size_t i = 0; i < N; ++i) {
        check(std::bit_cast<std::uint32_t>(row[i]) == expected[i], "probability bits");
    }
}

void golden() {
    // ggml-cpu-x64 b13024, 256 columns padded with -infinity after the prefix.
    std::array<float, 17> inputs{};
    for (int i = 0; i < 17; ++i) {
        inputs[i] = static_cast<float>((i * 137 + 23) % 149 - 74) / 17.0f;
    }
    expect_bits(inputs, {
        0x3962906du, 0x38dfb274u, 0x3eacaa1au, 0x3e2a7ac1u, 0x3da8527bu,
        0x3d263132u, 0x3ca416d0u, 0x3c22033eu, 0x3b9ff666u, 0x3b1df02fu,
        0x3a9bf08du, 0x3a19f75fu, 0x39980496u, 0x39161821u, 0x389431deu,
        0x3e64c60au, 0x3de1e0ecu});
    expect_bits(std::array{inputs[0], inputs[1], inputs[2]},
                {0x3a27cbe5u, 0x39a5ac4eu, 0x3f7fc157u});
    // 257 visible keys, 512 columns in the same x64 graph.
    std::array<float, 257> extended{};
    for (int i = 0; i < 257; ++i) {
        extended[i] = static_cast<float>((i * 137 + 23) % 149 - 74) / 17.0f;
    }
    check(softmax_x64_in_place(extended) == AttentionStatus::Success, "extended row");
    constexpr int indices[]{0, 1, 2, 128, 254, 255, 256};
    constexpr std::uint32_t bits[]{0x37aeb3e0u, 0x372c7de9u, 0x3d05240cu, 0x3c11ff28u,
                                   0x3b20180cu, 0x3a9e116bu, 0x3a1c115bu};
    for (std::size_t j = 0; j < std::size(indices); ++j) {
        check(std::bit_cast<std::uint32_t>(extended[indices[j]]) == bits[j], "extended bits");
    }
    // Small products must round before the final addition in the exponential.
    expect_bits(std::array{0.0f, -85.42f, -85.79f, -86.16f, -86.53f},
                {0x3f800000u, 0x01d984a7u, 0x01963f32u, 0x014f8f8eu, 0x010f5ebau});
}

void limits() {
    constexpr float max = std::numeric_limits<float>::max();
    expect_bits(std::array{-max}, {0x3f800000u});
    expect_bits(std::array{max, -max, max}, {0x3f000000u, 0u, 0x3f000000u});
    std::array<float, 4096> full{};
    full.fill(-max);
    check(softmax_x64_in_place(full) == AttentionStatus::Success, "full row");
    for (float p : full) check(p == 1.0f / 4096, "uniform");
    std::array<float, 6> padded{7, 0, -103, -105, -1000, 8};
    check(softmax_x64_in_place(std::span(padded).subspan(1, 4)) == AttentionStatus::Success,
          "subspan");
    check(padded.front() == 7 && padded.back() == 8, "outside visible prefix");
    check(padded[1] == 1 && padded[2] == std::numeric_limits<float>::denorm_min() &&
          padded[3] == 0 && padded[4] == 0, "underflow");
}

void errors() {
    check(softmax_x64_in_place({}) == AttentionStatus::InvalidArgument, "empty");
    std::array<float, 4097> row{};
    row[0] = -4;
    const auto reject = [&](std::size_t n, AttentionStatus expected) {
        const auto copy = row;
        check(softmax_x64_in_place(std::span(row).first(n)) == expected, "error status");
        check(std::memcmp(copy.data(), row.data(), row.size() * sizeof(float)) == 0, "mutation");
    };
    reject(4097, AttentionStatus::DimensionMismatch);
    row[255] = std::numeric_limits<float>::infinity();
    reject(256, AttentionStatus::NonFiniteInput);
    row[255] = -row[255];
    reject(256, AttentionStatus::NonFiniteInput);
    row[0] = std::numeric_limits<float>::quiet_NaN();
    reject(1, AttentionStatus::NonFiniteInput);
}
} // namespace

int main() {
    try {
        golden();
        limits();
        errors();
        std::cout << "softmax x64: reference bits, limits and errors passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
