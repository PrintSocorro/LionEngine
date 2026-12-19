#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>

namespace lion::server {

struct GenerationRequest {
    std::string prompt;
    std::size_t max_tokens = 128;
    double temperature = 0.0;
    double top_p = 1.0;
    std::uint64_t seed = 0;
};

struct GenerationToken {
    std::uint64_t id = 0;
    std::string text;
};

enum class FinishReason { length, eos, cancelled };

struct GenerationResult {
    FinishReason reason = FinishReason::length;
    std::size_t prompt_tokens = 0;
    std::size_t generated_tokens = 0;
    std::size_t decoded_tokens = 0;
    std::optional<double> ttft_ms;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double generation_ms = 0.0;
    std::size_t incomplete_bytes = 0;
};

using GenerationCallback = std::function<void(const GenerationToken&)>;

class GenerationService {
public:
    virtual ~GenerationService() = default;

    [[nodiscard]] virtual GenerationResult generate(const GenerationRequest& request,
                                                     std::stop_token stop,
                                                     const GenerationCallback& on_token) = 0;
};

} // namespace lion::server
