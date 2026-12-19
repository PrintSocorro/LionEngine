#include "lion/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

namespace lion::sampling {
namespace {

struct Candidate {
    double weight;
    std::size_t index;
};

SamplerStatus finish(SamplerStatus status, SamplerResult* diagnostics,
                     SamplerResult result = {}) noexcept {
    if (diagnostics) {
        result.status = status;
        *diagnostics = result;
    }
    return status;
}

bool valid_top_p(float top_p) noexcept {
    return top_p > 0.0f && top_p <= 1.0f;
}

SamplerStatus sample_distribution(
    std::span<const float> logits, std::size_t* out_index,
    const SamplerConfig& config, SamplerResult* diagnostics
) noexcept {
    std::size_t max_index = 0;
    SamplerResult result;
    const auto status = greedy_sample(logits, &max_index, &result);
    if (status != SamplerStatus::Success) {
        *out_index = max_index;
        return finish(status, diagnostics, result);
    }

    std::vector<Candidate> candidates;
    try {
        candidates.reserve(logits.size());
    } catch (const std::bad_alloc&) {
        return finish(SamplerStatus::AllocationFailure, diagnostics);
    } catch (const std::length_error&) {
        return finish(SamplerStatus::AllocationFailure, diagnostics);
    }

    const double max_logit = logits[max_index];
    double total_weight = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double weight = std::exp((static_cast<double>(logits[i]) - max_logit)
                                       / config.temperature);
        if (weight > 0.0) {
            candidates.push_back({weight, i});
            total_weight += weight;
        }
    }

    std::size_t kept = candidates.size();
    if (config.top_p < 1.0f) {
        std::sort(candidates.begin(), candidates.end(), [](Candidate a, Candidate b) {
            return a.weight == b.weight ? a.index < b.index : a.weight > b.weight;
        });

        const double threshold = config.top_p * total_weight;
        kept = 0;
        total_weight = 0.0;
        do {
            total_weight += candidates[kept++].weight;
        } while (kept < candidates.size() && total_weight < threshold);
    }

    result.seed_used = config.seed;
    if (result.seed_used == 0) {
        try {
            result.seed_used = std::random_device{}();
        } catch (...) {
            return finish(SamplerStatus::RandomDeviceFailure, diagnostics);
        }
        // Keep zero reserved for requesting a seed.
        if (result.seed_used == 0) {
            result.seed_used = 1;
        }
    }

    std::mt19937_64 rng(result.seed_used);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double draw = uniform(rng) * total_weight;
    double cumulative = 0.0;
    for (std::size_t i = 0; i < kept; ++i) {
        cumulative += candidates[i].weight;
        if (draw < cumulative) {
            *out_index = candidates[i].index;
            return finish(SamplerStatus::Success, diagnostics, result);
        }
    }

    // Rounding can place the scaled draw at the upper endpoint.
    *out_index = candidates[kept - 1].index;
    return finish(SamplerStatus::Success, diagnostics, result);
}

} // namespace

SamplerStatus greedy_sample(
    std::span<const float> logits, std::size_t* out_index,
    SamplerResult* diagnostics
) noexcept {
    if (logits.empty() || !out_index) {
        return finish(SamplerStatus::InvalidArgument, diagnostics);
    }

    SamplerResult result;
    std::size_t max_index = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        if (std::isnan(logit)) {
            result.has_nan = true;
            continue;
        }
        result.has_inf |= std::isinf(logit);
        if (std::isnan(logits[max_index]) || logit > logits[max_index]) {
            max_index = i;
        }
    }
    *out_index = max_index;
    const auto status = result.has_nan || result.has_inf
        ? SamplerStatus::NonFiniteInput : SamplerStatus::Success;
    return finish(status, diagnostics, result);
}

SamplerStatus temperature_sample(
    std::span<const float> logits, std::size_t* out_index,
    const SamplerConfig& config, SamplerResult* diagnostics
) noexcept {
    return top_p_sample(logits, out_index, {config.temperature, 1.0f, config.seed}, diagnostics);
}

SamplerStatus top_p_sample(
    std::span<const float> logits, std::size_t* out_index,
    const SamplerConfig& config, SamplerResult* diagnostics
) noexcept {
    if (logits.empty() || !out_index) {
        return finish(SamplerStatus::InvalidArgument, diagnostics);
    }
    if (!std::isfinite(config.temperature) || config.temperature <= 0.0f) {
        return finish(SamplerStatus::InvalidTemperature, diagnostics);
    }
    if (!valid_top_p(config.top_p)) {
        return finish(SamplerStatus::InvalidTopP, diagnostics);
    }
    return sample_distribution(logits, out_index, config, diagnostics);
}

SamplerStatus sample(
    std::span<const float> logits, std::size_t* out_index,
    const SamplerConfig& config, SamplerResult* diagnostics
) noexcept {
    if (config.temperature == 0.0f) {
        if (!valid_top_p(config.top_p)) {
            return finish(SamplerStatus::InvalidTopP, diagnostics);
        }
        return greedy_sample(logits, out_index, diagnostics);
    }
    return top_p_sample(logits, out_index, config, diagnostics);
}

} // namespace lion::sampling
