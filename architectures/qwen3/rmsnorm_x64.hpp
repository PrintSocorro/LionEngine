#pragma once

#include "lion/cpu_ops.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <span>

namespace lion::qwen3::detail {

// Diagnostic x64 arithmetic, separate from the double-precision reference.
// One residual row or one row per Q/K head. All rows share the same weights.
// Exact in-place operation is allowed. On error no output is committed.
[[nodiscard]] inline cpu::CpuOpStatus rmsnorm_rows_x64(
    std::span<float> out, std::span<const float> input,
    std::span<const float> weights, std::size_t rows, float epsilon) noexcept {
    using Status = cpu::CpuOpStatus;
    if (rows == 0 || input.empty() || weights.empty() ||
        !std::isfinite(epsilon) || epsilon <= 0.0f) {
        return Status::InvalidArgument;
    }
    const auto width = weights.size();
    if (input.size() != out.size() || input.size() % width != 0 ||
        input.size() / width != rows) {
        return Status::DimensionMismatch;
    }
    const auto overlaps = [out](std::span<const float> x) {
        const std::less<const float*> before;
        return before(out.data(), x.data() + x.size()) &&
               before(x.data(), out.data() + out.size());
    };
    if (overlaps(weights) || (input.data() != out.data() && overlaps(input))) {
        return Status::InvalidArgument;
    }
    for (float w : weights) {
        if (!std::isfinite(w)) return Status::NonFiniteInput;
    }

    // Validate all rows first, including products, without a temporary tensor.
    // Keep the square and both multiplies in FP32. Only the reduction is FP64.
    const auto pass = [&](bool write) {
        for (std::size_t base = 0; base < input.size(); base += width) {
            const auto row = input.subspan(base, width);
            double sum = 0.0;
            for (float v : row) {
                if (!std::isfinite(v)) return Status::NonFiniteInput;
                const float square = v * v;
                sum += square;
            }
            const float variance = static_cast<float>(sum / width) + epsilon;
            if (!std::isfinite(variance) || variance <= 0.0f) return Status::Overflow;
            const float inverse = 1.0f / std::sqrt(variance);
            for (std::size_t i = 0; i < width; ++i) {
                const float normalized = row[i] * inverse;
                const float result = normalized * weights[i];
                if (!std::isfinite(result)) return Status::Overflow;
                if (write) out[base + i] = result;
            }
        }
        return Status::Success;
    };
    const auto status = pass(false);
    return status == Status::Success ? pass(true) : status;
}

} // namespace lion::qwen3::detail
