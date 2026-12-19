#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace lion {

using TokenId = std::uint32_t;

enum class BpeVariant {
    qwen2,
    qwen3,
};

struct SpecialToken {
    std::string text;
    TokenId id = 0;
};

class TokenizerError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Byte-level BPE for Qwen2/Qwen3 segments and raw Qwen3-0.6B text.
class BpeTokenizer {
public:
    BpeTokenizer(BpeTokenizer&&) noexcept;
    BpeTokenizer& operator=(BpeTokenizer&&) noexcept;
    ~BpeTokenizer();

    BpeTokenizer(const BpeTokenizer&) = delete;
    BpeTokenizer& operator=(const BpeTokenizer&) = delete;

    [[nodiscard]] static BpeTokenizer load(
        const std::filesystem::path& vocabulary_path,
        const std::filesystem::path& merges_path,
        BpeVariant variant,
        std::span<const SpecialToken> special_tokens = {});

    // The input must be valid UTF-8 and must contain exactly one BPE segment.
    // Missing vocabulary entries, malformed data, and invalid UTF-8 throw
    // TokenizerError in every build configuration.
    [[nodiscard]] std::vector<TokenId> encode_segment(std::string_view utf8_segment) const;

    // Windows Qwen3-0.6B text encoding. Recognizes configured added tokens by
    // exact match, then applies NFC and Qwen3 splitting to the ordinary text.
    // Requires valid UTF-8 and a qwen3 tokenizer. Adds no implicit tokens.
    [[nodiscard]] std::vector<TokenId> encode_text(std::string_view utf8_text) const;

    // Special tokens are accepted only by exact lookup, never discovered in a
    // regular segment. Their IDs must not collide with the BPE vocabulary.
    [[nodiscard]] TokenId encode_special(std::string_view exact_text) const;

    // Regular token bytes are joined before UTF-8 validation. Unknown IDs and
    // decoded byte sequences that are not valid UTF-8 throw TokenizerError.
    [[nodiscard]] std::string decode(std::span<const TokenId> ids) const;

    // Pass an initially empty carry per stream. Returns the maximal complete
    // UTF-8 prefix, retaining up to three unfinished bytes for the next ID.
    // Invalid sequences and unknown IDs throw without modifying carry.
    [[nodiscard]] std::string decode_piece(TokenId id, std::string& carry) const;

    [[nodiscard]] BpeVariant variant() const noexcept;

private:
    [[nodiscard]] std::string_view token_bytes(TokenId id) const;
    struct Impl;
    explicit BpeTokenizer(std::unique_ptr<Impl> impl) noexcept;

    std::unique_ptr<Impl> impl_;
};

} // namespace lion
