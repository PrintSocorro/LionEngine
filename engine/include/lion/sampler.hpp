#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace lion::sampling {

enum class SamplerStatus : std::int32_t {
    Success = 0,
    InvalidArgument = -1,
    NonFiniteInput = -3,
    InvalidTemperature = -5,
    InvalidTopP = -6,
    AllocationFailure = -8,
    RandomDeviceFailure = -9,
};

struct SamplerResult {
    SamplerStatus status = SamplerStatus::Success;
    bool has_nan = false;
    bool has_inf = false;
    std::uint64_t seed_used = 0;
};

struct SamplerConfig {
    float temperature = 1.0f;
    float top_p = 1.0f;
    // Zero requests an automatic seed. Diagnostics report the actual seed.
    std::uint64_t seed = 0;
};

// Tolerances for FP32 probability comparisons against a double reference.
inline constexpr float kAbsTolSamplerF32 = 1e-5f;
inline constexpr float kRelTolSamplerF32 = 1e-4f;

// Greedy selects the first maximum. Nonfinite logits return NonFiniteInput
// and a fallback greedy index, ignoring NaNs unless all logits are NaN.
// Other failures leave out_index unchanged.
[[nodiscard]] SamplerStatus greedy_sample(
    std::span<const float> logits,
    std::size_t* out_index,
    SamplerResult* diagnostics = nullptr
) noexcept;

// Samples from softmax(logits / temperature), with finite temperature > 0.
// The same logits, configuration and seed reproduce a draw on the same build.
[[nodiscard]] SamplerStatus temperature_sample(
    std::span<const float> logits,
    std::size_t* out_index,
    const SamplerConfig& config,
    SamplerResult* diagnostics = nullptr
) noexcept;

// Keeps the shortest prefix whose probability reaches top_p, in (0, 1].
// Equal weights are ordered by ascending index. A top_p of 1 uses the
// same sampling order as temperature_sample.
[[nodiscard]] SamplerStatus top_p_sample(
    std::span<const float> logits,
    std::size_t* out_index,
    const SamplerConfig& config,
    SamplerResult* diagnostics = nullptr
) noexcept;

// Validates temperature and top_p. Zero temperature selects greedy.
[[nodiscard]] SamplerStatus sample(
    std::span<const float> logits,
    std::size_t* out_index,
    const SamplerConfig& config,
    SamplerResult* diagnostics = nullptr
) noexcept;

} // namespace lion::sampling
