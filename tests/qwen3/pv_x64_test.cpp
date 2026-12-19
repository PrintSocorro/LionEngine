#include "pv_x64.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using lion::qwen3::AttentionStatus;
using lion::qwen3::detail::pv_head_x64;
using Head = std::array<float, 128>;

void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

void reference(int count, const std::array<std::uint32_t, 12>& expected) {
    // Synthetic ggml-cpu-x64 b13024 mul_mat, zero probability after count.
    std::vector<float> values(128 * count), probabilities(count);
    for (int t = 0; t < count; ++t) {
        probabilities[t] = static_cast<float>(t + 1) / static_cast<float>(count * (count + 1) / 2);
        for (int i = 0; i < 128; ++i) {
            values[t * 128 + i] = static_cast<float>((i * 37 + t * 73 + 13) % 211 - 105) / 31.0f;
        }
    }
    const std::span<const float> rows(values);
    Head output{};
    check(pv_head_x64(probabilities, rows.first(rows.size() - 128), rows.last(128), output) ==
          AttentionStatus::Success, "reference status");
    constexpr int indices[]{0, 1, 2, 3, 4, 5, 6, 7, 31, 63, 95, 127};
    for (std::size_t j = 0; j < expected.size(); ++j) {
        check(std::bit_cast<std::uint32_t>(output[indices[j]]) == expected[j], "reference bits");
    }
}

void order_and_alias() {
    Head current{}, output{};
    std::array<float, 256> past{};
    // In channel 0, starting with current loses the small term even in FP64.
    // In channel 1, FP32 summation loses the middle term.
    past[0] = 0x1p64f;
    past[128] = -0x1p64f;
    current[0] = 2;
    past[1] = 0x1p26f;
    past[129] = 4;
    current[1] = -0x1p25f;
    const std::array p{0.25f, 0.25f, 0.5f};
    check(pv_head_x64(p, past, current, output) == AttentionStatus::Success, "ordered sum");
    check(output[0] == 1 && output[1] == 1, "sum precision or order");
    check(pv_head_x64(p, past, current, current) == AttentionStatus::Success &&
          current == output, "alias with current");
    check(pv_head_x64(std::array{1.0f}, {}, current, output) == AttentionStatus::Success &&
          output == current, "single token");
    past[255] = 3;
    check(pv_head_x64(std::array{0.0f, 1.0f, 0.0f}, past, current,
                      std::span(past).subspan(1, 128)) == AttentionStatus::Success &&
          past[128] == 3, "partial overlap with history");
    std::vector<float> history(4095 * 128);
    std::vector<float> weights(4096);
    history[256 * 128 + 1] = 9;
    weights[256] = 1;
    check(pv_head_x64(weights, history, current, output) == AttentionStatus::Success &&
          output[1] == 9, "full context, history after 256");
    Head shared{};
    shared[0] = 1;
    check(pv_head_x64(std::span(shared).first(1), {}, current, shared) ==
          AttentionStatus::Success && shared == current, "alias with probabilities");
}

void invalid_inputs() {
    using S = AttentionStatus;
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float max = std::numeric_limits<float>::max();
    Head current{}, past{};
    const auto reject = [&](std::span<const float> p, std::span<const float> history,
                            std::span<const float> v, S expected, std::size_t size = 128) {
        Head output;
        output.fill(-7.0f);
        const auto before = output;
        check(pv_head_x64(p, history, v, std::span(output).first(size)) == expected, "rejection");
        check(output == before, "modified on error");
    };
    const std::array one{1.0f};
    const std::array pair{1.0f, 0.0f};
    reject({}, {}, current, S::InvalidArgument);
    const std::vector<float> too_long(4097, 1.0f / 4097);
    const std::vector<float> too_many_values(4096 * 128);
    reject(too_long, too_many_values, current, S::DimensionMismatch);
    reject(one, past, current, S::DimensionMismatch);
    reject(pair, {}, current, S::DimensionMismatch);
    reject(one, {}, std::span(current).first(127), S::DimensionMismatch);
    reject(one, {}, current, S::DimensionMismatch, 127);
    reject(std::array{0.0f}, {}, current, S::InvalidArgument);
    reject(std::array{1.0f, -0.1f}, past, current, S::InvalidArgument);
    reject(std::array{1.1f}, {}, current, S::InvalidArgument);
    reject(std::array{nan}, {}, current, S::NonFiniteInput);
    reject(std::array{inf}, {}, current, S::NonFiniteInput);
    current.back() = -inf;
    reject(pair, past, current, S::NonFiniteInput);
    current.back() = max;
    past.back() = nan;
    reject(pair, past, current, S::NonFiniteInput);
    past.back() = max;
    reject(std::array{1.0f, 1.0f}, past, current, S::Overflow);
    Head output{};
    check(pv_head_x64(std::array{0.5f, 0.5f}, past, current, output) == S::Success &&
          output.back() == max, "largest finite result");
}
} // namespace

int main() {
    try {
        reference(6, {0x3ca39694u, 0x3f9b548du, 0xbf028e5du, 0x3f2efe09u, 0xbec88d92u, 0x3f4d459au,
                      0x3ebfe6d7u, 0xbec0b02cu, 0x3d90b668u, 0x3eaf62b4u, 0xbf2e995eu, 0xbf8778bau});
        reference(256, {0x3cc55371u, 0xbd65bf66u, 0x3d02021du, 0xbca1336eu, 0x3d5797e2u, 0xbcbc584bu,
                        0x3d0a7588u, 0xbc52a101u, 0x3cbba143u, 0x3d325f2bu, 0x3d11f961u, 0xbabd7437u});
        reference(257, {0x3cfd279cu, 0xbd2163d9u, 0x3d69797cu, 0xbd19b8dcu, 0x3d3212b5u, 0xbcb6c9b2u,
                        0x3d3154f0u, 0x3bccc163u, 0xb7f4dfd2u, 0x3d57e927u, 0x3cc78cf3u, 0x3ca25fdau});
        order_and_alias();
        invalid_inputs();
        std::cout << "PV x64 reference bits, order, alias and limits passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
