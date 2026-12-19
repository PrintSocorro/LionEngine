#pragma once

#include "lion/tokenizer.hpp"

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lion::detail {

struct Qwen3TextPiece {
    std::string text;
    TokenId added_id = 0;
    bool is_added = false;
};

// Splits exact added tokens first, then applies NFC and the pinned Qwen3
// expression to each ordinary chunk. The current NFC backend is Windows.
std::vector<Qwen3TextPiece> split_qwen3_text(
    std::string_view utf8_text,
    const std::unordered_map<std::string, TokenId>& added_tokens);

} // namespace lion::detail
