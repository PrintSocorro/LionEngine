#include "lion/cpu_activations.hpp"
#include "cpu_op_details.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lion::cpu {

using detail::Measurement;
using detail::partial_overlap;

CpuOpStatus silu_f32(
    std::span<float> out,
    std::span<const float> x,
    OpResult* diagnostics
) noexcept {
    Measurement measurement;
    if (out.empty() || x.empty()) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }
    if (out.size() != x.size()) {
        return measurement.finish(diagnostics, CpuOpStatus::DimensionMismatch);
    }
    if (partial_overlap(out, x)) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }

    for (std::size_t i = 0; i < out.size(); ++i) {
        const double input = measurement.observe(x[i]);
        if (!std::isfinite(input)) {
            out[i] = static_cast<float>(input);
            continue;
        }
        // SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        // Compute sigmoid in a numerically stable way
        double sigmoid;
        if (input >= 0) {
            const double exp_neg = std::exp(-input);
            sigmoid = 1.0 / (1.0 + exp_neg);
        } else {
            const double exp_pos = std::exp(input);
            sigmoid = exp_pos / (1.0 + exp_pos);
        }
        out[i] = measurement.narrow(input * sigmoid);
    }
    return measurement.finish(diagnostics);
}

CpuOpStatus softmax_f32(
    std::span<float> out,
    std::span<const float> x,
    OpResult* diagnostics
) noexcept {
    Measurement measurement;
    if (out.empty() || x.empty()) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }
    if (out.size() != x.size()) {
        return measurement.finish(diagnostics, CpuOpStatus::DimensionMismatch);
    }
    if (partial_overlap(out, x)) {
        return measurement.finish(diagnostics, CpuOpStatus::InvalidArgument);
    }

    double max_value = -std::numeric_limits<double>::infinity();
    for (float input : x) {
        const double value = measurement.observe(input);
        max_value = std::max(max_value, value);
    }
    if (measurement.nonfinite_input) {
        return measurement.finish(diagnostics);
    }

    double denominator = 0.0;
    for (float input : x) {
        denominator += std::exp(static_cast<double>(input) - max_value);
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double numerator = std::exp(static_cast<double>(x[i]) - max_value);
        out[i] = measurement.narrow(numerator / denominator);
    }
    return measurement.finish(diagnostics);
}

} // namespace lion::cpu