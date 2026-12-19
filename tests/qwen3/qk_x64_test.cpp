#include "qk_x64.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>

namespace {
using lion::qwen3::AttentionStatus;
using lion::qwen3::detail::QKScore;
using lion::qwen3::detail::qk_score_x64;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void reference_pairs() {
    // ggml-cpu-x64 b13024, F32 mul_mat followed by scale, no model data.
    constexpr std::uint32_t raw[] = {
        0x41537dfbu, 0x41feef4eu, 0x4166cc2eu, 0xc0f7c924u,
        0x3fb9fb71u, 0x4056184eu, 0xc22d407cu, 0xc20f5754u};
    constexpr std::uint32_t scaled[] = {
        0x3f958c29u, 0x40344420u, 0x3fa332d3u, 0xbf2f3601u,
        0x3e03825fu, 0x3e976353u, 0xc07503e2u, 0xc04ab708u};
    std::array<float, 128> q{}, k{};
    const float scale = 1.0f / std::sqrt(128.0f);
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 128; ++i) {
            q[i] = static_cast<float>((i * 37 + 13) % 211 - 105) / 31.0f;
            k[i] = static_cast<float>((i * 73 + 29 * j) % 313 - 156) / 47.0f;
        }
        QKScore result{};
        check(qk_score_x64(q, k, scale, result) == AttentionStatus::Success, "pair");
        check(std::bit_cast<std::uint32_t>(result.raw) == raw[j], "raw bits");
        check(std::bit_cast<std::uint32_t>(result.scaled) == scaled[j], "scaled bits");
    }
}

void rounding() {
    std::array<float, 128> q{}, k{};
    QKScore result{};
    k.fill(1.0f);
    const auto expect = [&](float scale, float raw, float scaled) {
        check(qk_score_x64(q, k, scale, result) == AttentionStatus::Success, "rounding");
        check(result.raw == raw && result.scaled == scaled, "unexpected rounding boundary");
    };
    expect(0.5f, 0, 0);
    q = {0x1p24f, 1.0f, -0x1p24f};
    expect(0.5f, 1.0f, 0.5f); // FP32 accumulation loses the 1.
    q = {1.0f, 0x1p-24f};
    expect(1.5f, 1.0f, 1.5f); // Round to even before applying scale.
    q = {1.0f + 0x1p-23f, -1.0f};
    k[0] = 1.0f - 0x1p-23f;
    expect(1.0f, 0, 0); // A promoted product would leave -2^-46.
    q = {std::numeric_limits<float>::max()};
    k[0] = 1.0f;
    expect(1.0f, q[0], q[0]);
    q = {2.0f};
    check(qk_score_x64(q, q, 0.25f, result) == AttentionStatus::Success &&
          result.raw == 4.0f && result.scaled == 1.0f, "shared input");
}

void errors() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float max = std::numeric_limits<float>::max();
    std::array<float, 128> q{}, k{};
    const auto reject = [](std::span<const float> query, std::span<const float> key,
                           float scale, AttentionStatus expected) {
        QKScore result{7.0f, -2.0f};
        check(qk_score_x64(query, key, scale, result) == expected, "error status");
        check(result.raw == 7.0f && result.scaled == -2.0f, "output modified");
    };
    reject({}, k, 1, AttentionStatus::DimensionMismatch);
    reject(q, std::span(k).first(127), 1, AttentionStatus::DimensionMismatch);
    reject(std::array<float, 129>{}, k, 1, AttentionStatus::DimensionMismatch);
    reject(q, k, -0.0f, AttentionStatus::InvalidArgument);
    reject(q, k, -1, AttentionStatus::InvalidArgument);
    reject(q, k, nan, AttentionStatus::NonFiniteInput);
    reject(q, k, inf, AttentionStatus::NonFiniteInput);
    q.back() = -inf;
    reject(q, k, 1, AttentionStatus::NonFiniteInput);
    q.back() = 0;
    k.back() = nan;
    reject(q, k, 1, AttentionStatus::NonFiniteInput);
    q = {max, max};
    k = {2, -2};
    reject(q, k, 1, AttentionStatus::Overflow);
    k = {-1, -1};
    reject(q, k, 0.25f, AttentionStatus::Overflow);
    k = {1};
    reject(q, k, 2, AttentionStatus::Overflow);
}
} // namespace

int main() {
    try {
        reference_pairs();
        rounding();
        errors();
        std::cout << "QK x64: 8 reference pairs, rounding and failure boundaries passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
