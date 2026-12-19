#pragma once

#include "lion/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace lion::cpu::detail {

struct Measurement {
    OpResult result{};
    bool nonfinite_input = false;
    bool overflow = false;

    float observe(float input) noexcept {
        const bool is_nan = std::isnan(input);
        const bool is_inf = std::isinf(input);
        nonfinite_input |= is_nan || is_inf;
        result.has_nan |= is_nan;
        result.has_inf |= is_inf;
        return input;
    }

    float narrow(double value) noexcept {
        constexpr double max_fp32 = std::numeric_limits<float>::max();
        if (std::isfinite(value) && std::abs(value) > max_fp32) {
            overflow = true;
            result.has_inf = true;
            return value < 0 ? -std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::infinity();
        }

        const float rounded = static_cast<float>(value);
        result.has_nan |= std::isnan(rounded);
        result.has_inf |= std::isinf(rounded);
        if (std::isfinite(value)) {
            const double error = std::abs(static_cast<double>(rounded) - value);
            result.max_abs_error = std::max(result.max_abs_error, error);
            if (value != 0.0) {
                result.max_rel_error = std::max(result.max_rel_error, error / std::abs(value));
            }
        }
        return rounded;
    }

    CpuOpStatus finish(OpResult* output, CpuOpStatus status = CpuOpStatus::Success) noexcept {
        if (status == CpuOpStatus::Success) {
            if (nonfinite_input) {
                status = CpuOpStatus::NonFiniteInput;
            } else if (overflow) {
                status = CpuOpStatus::Overflow;
            }
        }
        result.status = status;
        if (output) {
            *output = result;
        }
        return status;
    }
};

inline bool overlaps(std::span<const float> a, std::span<const float> b) noexcept {
    const std::less<const float*> before{};
    return !a.empty() && !b.empty() &&
        before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

inline bool partial_overlap(std::span<const float> a, std::span<const float> b) noexcept {
    return a.data() != b.data() && overlaps(a, b);
}

} // namespace lion::cpu::detail
