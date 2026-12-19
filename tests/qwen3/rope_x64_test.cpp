#include "rope_x64.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using lion::qwen3::AttentionStatus;
using lion::qwen3::detail::apply_rope_x64;
using Data = std::array<float, 384>;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

Data fixture() {
    Data x{};
    for (int i = 0; i < 384; ++i) x[i] = static_cast<float>((37 * i + 13) % 211 - 105) / 32.f;
    return x;
}

void test_bits() {
    // Selected outputs from GGML b13024 generic CPU x64, ggml_rope_ext,
    // NeoX width 128, base 1e6, frequency and attention scales 1, no extension.
    constexpr std::array indices{0, 1, 21, 63, 64, 65, 85, 127, 131, 209, 298, 383};
    struct Case {
        std::size_t position;
        std::array<std::uint32_t, 12> bits;
    };
    constexpr Case cases[]{
        {1, {0xbebd7744, 0xbf8143ff, 0x3fcbbb8e, 0xc023fffa, 0xc04b7536, 0xbfb4df09,
             0x40471b2c, 0xbf8c001b, 0xbfed97f9, 0x3fb3bcdb, 0xbf980110, 0xbfe80022}},
        {5, {0xc00a7f3d, 0x3f641e4a, 0x3fba6ecf, 0xc023ffe4, 0x4016e998, 0x3fbed36c,
             0x404b4cae, 0xbf8c0085, 0x405cb9ec, 0x3fb18639, 0xbf980550, 0xbfe800ab}},
        {4095, {0xbf9b5423, 0xbe9ae09e, 0x3fc6e405, 0xc023a465, 0x403d8975, 0xbfdaead9,
                0x40485388, 0xbf8daa3a, 0xc0163395, 0xbf86ea74, 0xbf97b73b, 0xbfea219b}},
        {40959, {0xc0257f44, 0xbf593fd0, 0x3f0d225a, 0xc0203b58, 0x3ff1629a, 0xbfc1f889,
                 0x405cd9ce, 0xbf9c7bc2, 0x4019992e, 0x3f7d2f21, 0x3e855a77, 0xbffd09ea}},
    };
    for (const auto& test : cases) {
        auto x = fixture();
        require(apply_rope_x64(std::span(x).first(256), std::span(x).last(128),
                               2, 1, 128, test.position) == AttentionStatus::Success, "rotation");
        for (std::size_t j = 0; j < indices.size(); ++j) {
            require(std::bit_cast<std::uint32_t>(x[indices[j]]) == test.bits[j], "rotation bits");
        }
    }
}

void test_guards() {
    using S = AttentionStatus;
    auto x = fixture();
    auto q = std::span(x).first(256);
    auto k = std::span(x).last(128);
    require(apply_rope_x64(q, k, 2, 1, 128, 0) == S::Success && x == fixture(), "identity");
    require(apply_rope_x64(q, k, 2, 0, 128, 1) == S::InvalidArgument, "zero heads");
    require(apply_rope_x64(q, k, 3, 2, 128, 1) == S::InvalidArgument, "group ratio");
    require(apply_rope_x64(q, k, 2, 1, 64, 1) == S::InvalidArgument, "wrong profile");
    require(apply_rope_x64(q, k, SIZE_MAX, 1, 128, 1) == S::DimensionMismatch, "size wrap");
    require(apply_rope_x64(q, k.first(127), 2, 1, 128, 1) == S::DimensionMismatch, "short k");
    require(apply_rope_x64(q, std::span(x).subspan(255, 128), 2, 1, 128, 1)
            == S::InvalidArgument, "partial alias");
    require(apply_rope_x64(k, k, 1, 1, 128, 1) == S::InvalidArgument, "alias");
    require(apply_rope_x64(q, k, 2, 1, 128, (1u << 24) + 1) == S::InvalidPosition, "position");
    require(x == fixture(), "rejection changed data");
    for (float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        k.back() = bad;
        require(apply_rope_x64(q, k, 2, 1, 128, 5) == S::NonFiniteInput, "nonfinite");
        k.back() = fixture().back();
        require(x == fixture(), "partial write");
    }
    k[0] = k[64] = std::numeric_limits<float>::max();
    const auto before = x;
    require(apply_rope_x64(q, k, 2, 1, 128, 1) == S::Overflow && x == before, "overflow");
}
} // namespace

int main() try {
    test_bits();
    test_guards();
    std::cout << "PASS: 48 external patterns, identity and rejection checks\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
