#include "rmsnorm_x64.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using lion::qwen3::detail::rmsnorm_rows_x64;
using Status = lion::cpu::CpuOpStatus;
constexpr float eps = 1e-6f;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void test_rounding() {
    constexpr std::array input{
        .001f, -2.35f, 13.77f, -.31f, 0.f, .0009f, -.00002f, .001f,
        10.16f, -.0002f, 1.009f, 100.1f};
    constexpr std::array scale{1.f, -.1f, 3.5f, -2.125f};
    // Generated independently with FP32 squares, FP64 mean and FP32 inverse.
    constexpr std::array<std::uint32_t, 12> heads{
        0x39161752, 0x3d09c768, 0x40dcc0d1, 0x3dc11c41,
        0, 0xbd98eeaf, 0xbd6de511, 0xbfe1ae73,
        0x3e4ecbc7, 0x34d56d2f, 0x3d8fc285, 0xc0874c4b};
    constexpr std::array<std::uint32_t, 12> residual{
        0x380f0735, 0x3c034b9d, 0x3fd25d72, 0x3cb805e5,
        0, 0xb64df5e5, 0xb6203107, 0xb897f7a8,
        0x3eb1636f, 0x35371376, 0x3df6a1fc, 0xc0e81da1};

    auto inplace = input;
    auto out = input;
    auto weights = input;
    for (std::size_t i = 0; i < input.size(); ++i) weights[i] = scale[i % scale.size()];
    require(rmsnorm_rows_x64(inplace, inplace, scale, 3, eps) == Status::Success, "heads");
    require(rmsnorm_rows_x64(out, input, weights, 1, eps) == Status::Success, "residual");
    for (std::size_t i = 0; i < input.size(); ++i) {
        require(std::bit_cast<std::uint32_t>(inplace[i]) == heads[i], "head bits");
        require(std::bit_cast<std::uint32_t>(out[i]) == residual[i], "residual bits");
    }
}

void test_errors() {
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto max = std::numeric_limits<float>::max();
    constexpr std::array input{0.f, 0.f, 2.f, 0.f};
    constexpr std::array w{1.f, 1.f};
    auto out = input;
    require(rmsnorm_rows_x64({}, {}, {}, 1, eps) == Status::InvalidArgument, "empty");
    require(rmsnorm_rows_x64(out, input, w, 0, eps) == Status::InvalidArgument, "zero rows");
    for (float e : {0.f, -eps, inf, nan}) {
        require(rmsnorm_rows_x64(out, input, w, 2, e) == Status::InvalidArgument, "epsilon");
    }
    require(rmsnorm_rows_x64(out, input, w, SIZE_MAX, eps) == Status::DimensionMismatch, "rows");
    require(rmsnorm_rows_x64(out, input, std::array{1.f, 2.f, 3.f}, 1, eps)
            == Status::DimensionMismatch, "width");
    require(rmsnorm_rows_x64(std::span(out).first(3), input, w, 2, eps)
            == Status::DimensionMismatch, "output");
    require(rmsnorm_rows_x64(out, input, std::span(out).last(2), 2, eps)
            == Status::InvalidArgument, "weights alias");
    require(rmsnorm_rows_x64(std::span(out).first(2), std::span(out).subspan(1, 2), w, 1, eps)
            == Status::InvalidArgument, "partial alias");
    require(rmsnorm_rows_x64(out, input, std::array{inf, 1.f}, 2, eps)
            == Status::NonFiniteInput, "weight infinity");
    require(out == input, "alias wrote output");
    out.fill(42.f);
    const auto saved = out;
    for (float v : {nan, inf, max}) {
        auto x = input;
        x.back() = v;
        require(rmsnorm_rows_x64(out, x, w, 2, eps)
                == (v == max ? Status::Overflow : Status::NonFiniteInput), "bad second row");
        require(out == saved, "partial output");
    }
    require(rmsnorm_rows_x64(out, input, std::array{max, 1.f}, 2, eps)
            == Status::Overflow && out == saved, "product overflow");
    require(rmsnorm_rows_x64(out, input, w, 2, eps) == Status::Success &&
            out[0] == 0.f && out[1] == 0.f && out[2] > 1.f, "reuse");
}
} // namespace

int main() try {
    test_rounding();
    test_errors();
    std::cout << "PASS: 12 head + 12 residual bits, validation and reuse\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
