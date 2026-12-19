#pragma once

#include "lion/qwen3_forward.hpp"
#include "lion/sampler.hpp"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace lion::gguf { struct Header; }

namespace lion::runtime {

enum class DenseProfile { qwen3_0_6b, qwen3_4b, qwen3_moe };

// Checks parsed GGUF metadata and requested context for the pinned dense and
// Qwen3-30B-A3B MoE profiles. Does not validate tensor encodings or budget.
[[nodiscard]] DenseProfile inspect_dense_profile(const gguf::Header& header, std::size_t context);

// One Qwen3 user turn. Raw or preformatted prompts still go directly to generate().
[[nodiscard]] std::string qwen3_chat_prompt(std::string_view user, bool thinking = false);

struct GenerationOptions {
    std::size_t max_tokens = 128;
    sampling::SamplerConfig sampling{0.0f, 1.0f, 0};
    // Optional raw per-step logits sink; called before token selection.
    std::function<void(std::size_t, std::span<const float>)> on_logits;
};

struct TokenEvent {
    TokenId id;
    std::string text; // Owned UTF-8 delta. Empty while a code point is incomplete.
};

enum class FinishReason { length, eos, cancelled };

struct GenerationResult {
    FinishReason reason = FinishReason::length;
    std::size_t prompt_tokens = 0;
    std::size_t generated_tokens = 0;
    std::size_t decoded_tokens = 0;
    std::optional<double> ttft_ms;
    double prefill_ms = 0;
    double decode_ms = 0;
    double generation_ms = 0;
    std::size_t incomplete_bytes = 0;
};

using TokenCallback = std::function<void(const TokenEvent&)>;

// 0.6B uses expanded weights; 4B uses compact weights and retains a read-only
// mapping until destruction. Attention and KV stay on CPU; only the final
// vocabulary projection follows the backend (CPU by default, explicit CUDA
// without fallback). Construct, run and destroy on the worker thread. Never
// destroy during a call. All failures throw. Each call takes a complete UTF-8
// prompt and clears the cache on exit. Stop from any thread via a fresh
// std::stop_source per request.
class GenerationSession final {
public:
    GenerationSession(const std::filesystem::path& gguf,
                      const std::filesystem::path& tokenizer_dir,
                      std::size_t context = 4096,
                      qwen3::OutputBackend backend = qwen3::OutputBackend::cpu);
    GenerationSession(const GenerationSession&) = delete;
    GenerationSession& operator=(const GenerationSession&) = delete;

    [[nodiscard]] double load_ms() const noexcept { return load_ms_; }
    // Uses the same tokenizer and prompt limits as generate(), without changing KV.
    [[nodiscard]] std::vector<TokenId> tokenize(std::string_view prompt) const;
    void reset();
    // Callback runs inline once per non-EOS token. Copy before queuing.
    // Concurrent or recursive generate/reset calls throw std::logic_error.
    [[nodiscard]] GenerationResult generate(std::string_view prompt,
                                            const GenerationOptions& options,
                                            const TokenCallback& on_token,
                                            std::stop_token stop = {});

private:
    BpeTokenizer tokenizer_;
    // Only Session borrows expanded weights. CompactSession retains its mapping.
    std::optional<qwen3::Weights> weights_;
    std::variant<qwen3::Session, qwen3::CompactSession> session_;
    double load_ms_;
    std::atomic_flag busy_{};

    struct Start;
    GenerationSession(const std::filesystem::path&, const std::filesystem::path&,
                      std::size_t, qwen3::OutputBackend, Start);
};

} // namespace lion::runtime
