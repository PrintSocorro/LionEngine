#include "lion/tokenizer.hpp"

#include "qwen3_text.hpp"

#include <array>
#include <charconv>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lion {
namespace {

constexpr std::size_t max_tokenizer_file_size = 64 * 1024 * 1024;

struct Merge {
    TokenId result = 0;
    std::uint32_t rank = 0;
};

using MergeMap = std::unordered_map<std::uint64_t, Merge>;

std::string path_text(const std::filesystem::path& path) {
    const auto text = path.generic_u8string();
    return std::string(text.begin(), text.end());
}

std::string read_file(const std::filesystem::path& path, const char* kind) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw TokenizerError("cannot open " + std::string(kind) + " file: " + path_text(path));
    }

    const std::streamoff end = stream.tellg();
    if (end < 0) {
        throw TokenizerError("cannot determine " + std::string(kind) + " file size: " + path_text(path));
    }
    const auto size = static_cast<std::uint64_t>(end);
    if (size > max_tokenizer_file_size) {
        throw TokenizerError(std::string(kind) + " file exceeds the 64 MiB limit: " + path_text(path));
    }

    std::string contents(static_cast<std::size_t>(size), '\0');
    stream.seekg(0, std::ios::beg);
    if (!contents.empty()) {
        stream.read(contents.data(), static_cast<std::streamsize>(contents.size()));
        if (!stream || static_cast<std::size_t>(stream.gcount()) != contents.size()) {
            throw TokenizerError("cannot read complete " + std::string(kind) + " file: " + path_text(path));
        }
    }
    return contents;
}

void append_utf8(std::uint32_t codepoint, std::string& output) {
    if (codepoint <= 0x7f) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ff) {
        output.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
        output.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else {
        output.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
}

bool next_codepoint(std::string_view text, std::size_t& offset, std::uint32_t& codepoint) {
    if (offset >= text.size()) {
        return false;
    }

    const auto first = static_cast<unsigned char>(text[offset]);
    std::size_t length = 0;
    std::uint32_t minimum = 0;
    if (first <= 0x7f) {
        length = 1;
        codepoint = first;
    } else if ((first & 0xe0) == 0xc0) {
        length = 2;
        codepoint = first & 0x1f;
        minimum = 0x80;
    } else if ((first & 0xf0) == 0xe0) {
        length = 3;
        codepoint = first & 0x0f;
        minimum = 0x800;
    } else if ((first & 0xf8) == 0xf0) {
        length = 4;
        codepoint = first & 0x07;
        minimum = 0x10000;
    } else {
        return false;
    }

    if (text.size() - offset < length) {
        return false;
    }
    for (std::size_t index = 1; index < length; ++index) {
        const auto continuation = static_cast<unsigned char>(text[offset + index]);
        if ((continuation & 0xc0) != 0x80) {
            return false;
        }
        codepoint = (codepoint << 6) | (continuation & 0x3f);
    }

    if (codepoint < minimum || codepoint > 0x10ffff
        || (codepoint >= 0xd800 && codepoint <= 0xdfff)) {
        return false;
    }
    offset += length;
    return true;
}

bool is_valid_utf8(std::string_view text) {
    std::size_t offset = 0;
    while (offset < text.size()) {
        std::uint32_t codepoint = 0;
        if (!next_codepoint(text, offset, codepoint)) {
            return false;
        }
    }
    return true;
}

// GPT-2/Qwen2 byte-level BPE alphabet, Apache License 2.0.
// https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/tokenization_qwen2.py
std::array<std::uint32_t, 256> byte_codepoints() {
    std::array<std::uint32_t, 256> codepoints{};
    std::array<bool, 256> direct{};
    for (unsigned int byte = 0; byte < 256; ++byte) {
        direct[byte] = (byte >= 0x21 && byte <= 0x7e)
            || (byte >= 0xa1 && byte <= 0xac)
            || (byte >= 0xae && byte <= 0xff);
        if (direct[byte]) {
            codepoints[byte] = byte;
        }
    }

    std::uint32_t extra = 0;
    for (unsigned int byte = 0; byte < 256; ++byte) {
        if (!direct[byte]) {
            codepoints[byte] = 256 + extra;
            ++extra;
        }
    }
    return codepoints;
}

class VocabularyParser {
public:
    explicit VocabularyParser(std::string_view text) : text_(text) {}

    std::unordered_map<std::string, TokenId> parse() {
        std::unordered_map<std::string, TokenId> vocabulary;
        std::unordered_set<TokenId> ids;

        skip_whitespace();
        expect('{');
        skip_whitespace();
        if (consume('}')) {
            finish();
            return vocabulary;
        }

        while (true) {
            skip_whitespace();
            std::string token = parse_string();
            skip_whitespace();
            expect(':');
            skip_whitespace();
            const TokenId id = parse_id();

            if (token.empty()) {
                fail("empty vocabulary tokens are not supported");
            }
            if (!vocabulary.emplace(token, id).second) {
                fail("duplicate vocabulary token");
            }
            if (!ids.insert(id).second) {
                fail("duplicate vocabulary ID " + std::to_string(id));
            }

            skip_whitespace();
            if (consume('}')) {
                break;
            }
            expect(',');
        }

        finish();
        return vocabulary;
    }

private:
    [[noreturn]] void fail(const std::string& message) const {
        throw TokenizerError(
            "invalid vocabulary JSON at byte " + std::to_string(position_) + ": " + message);
    }

    void finish() {
        skip_whitespace();
        if (position_ != text_.size()) {
            fail("trailing content");
        }
    }

    void skip_whitespace() {
        while (position_ < text_.size()) {
            const char value = text_[position_];
            if (value != ' ' && value != '\t' && value != '\r' && value != '\n') {
                break;
            }
            ++position_;
        }
    }

    bool consume(char expected) {
        if (position_ < text_.size() && text_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char expected) {
        if (!consume(expected)) {
            fail(std::string("expected '") + expected + "'");
        }
    }

    std::uint32_t parse_hex4() {
        std::uint32_t value = 0;
        for (int count = 0; count < 4; ++count) {
            if (position_ >= text_.size()) {
                fail("truncated Unicode escape");
            }
            const char digit = text_[position_++];
            value <<= 4;
            if (digit >= '0' && digit <= '9') {
                value |= static_cast<std::uint32_t>(digit - '0');
            } else if (digit >= 'a' && digit <= 'f') {
                value |= static_cast<std::uint32_t>(digit - 'a' + 10);
            } else if (digit >= 'A' && digit <= 'F') {
                value |= static_cast<std::uint32_t>(digit - 'A' + 10);
            } else {
                fail("invalid Unicode escape");
            }
        }
        return value;
    }

    std::string parse_string() {
        expect('"');
        std::string output;
        while (position_ < text_.size()) {
            const auto value = static_cast<unsigned char>(text_[position_++]);
            if (value == '"') {
                return output;
            }
            if (value < 0x20) {
                fail("unescaped control character in string");
            }
            if (value != '\\') {
                output.push_back(static_cast<char>(value));
                continue;
            }

            if (position_ >= text_.size()) {
                fail("truncated escape");
            }
            const char escape = text_[position_++];
            switch (escape) {
            case '"': output.push_back('"'); break;
            case '\\': output.push_back('\\'); break;
            case '/': output.push_back('/'); break;
            case 'b': output.push_back('\b'); break;
            case 'f': output.push_back('\f'); break;
            case 'n': output.push_back('\n'); break;
            case 'r': output.push_back('\r'); break;
            case 't': output.push_back('\t'); break;
            case 'u': {
                std::uint32_t codepoint = parse_hex4();
                if (codepoint >= 0xd800 && codepoint <= 0xdbff) {
                    if (position_ + 2 > text_.size() || text_[position_] != '\\'
                        || text_[position_ + 1] != 'u') {
                        fail("high surrogate without a low surrogate");
                    }
                    position_ += 2;
                    const std::uint32_t low = parse_hex4();
                    if (low < 0xdc00 || low > 0xdfff) {
                        fail("invalid low surrogate");
                    }
                    codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
                } else if (codepoint >= 0xdc00 && codepoint <= 0xdfff) {
                    fail("unpaired low surrogate");
                }
                append_utf8(codepoint, output);
                break;
            }
            default:
                fail("invalid string escape");
            }
        }
        fail("unterminated string");
    }

    TokenId parse_id() {
        if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9') {
            fail("vocabulary IDs must be non-negative integers");
        }
        if (text_[position_] == '0' && position_ + 1 < text_.size()
            && text_[position_ + 1] >= '0' && text_[position_ + 1] <= '9') {
            fail("vocabulary IDs cannot contain leading zeros");
        }

        std::uint64_t value = 0;
        while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
            const auto digit = static_cast<std::uint32_t>(text_[position_] - '0');
            if (value > (std::numeric_limits<TokenId>::max() - digit) / 10ULL) {
                fail("vocabulary ID exceeds uint32");
            }
            value = value * 10 + digit;
            ++position_;
        }
        return static_cast<TokenId>(value);
    }

    std::string_view text_;
    std::size_t position_ = 0;
};

std::unordered_map<std::string, TokenId> parse_vocabulary(std::string_view text) {
    if (!is_valid_utf8(text)) {
        throw TokenizerError("vocabulary file is not valid UTF-8");
    }
    return VocabularyParser(text).parse();
}

bool is_ascii_space(char value) {
    return value == ' ' || value == '\t' || value == '\r' || value == '\n'
        || value == '\f' || value == '\v';
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && is_ascii_space(text.front())) {
        text.remove_prefix(1);
    }
    while (!text.empty() && is_ascii_space(text.back())) {
        text.remove_suffix(1);
    }
    return text;
}

std::uint64_t pair_key(TokenId first, TokenId second) {
    return (static_cast<std::uint64_t>(first) << 32) | second;
}

MergeMap parse_merges(
    std::string_view text,
    const std::unordered_map<std::string, TokenId>& vocabulary) {
    if (!is_valid_utf8(text)) {
        throw TokenizerError("merges file is not valid UTF-8");
    }

    MergeMap merges;
    bool header_seen = false;
    std::size_t line_number = 0;
    std::size_t offset = 0;
    while (offset < text.size()) {
        const std::size_t newline = text.find('\n', offset);
        const std::size_t end = newline == std::string_view::npos ? text.size() : newline;
        const std::string_view line = trim(text.substr(offset, end - offset));
        ++line_number;
        offset = newline == std::string_view::npos ? text.size() : newline + 1;
        if (line.empty()) {
            continue;
        }

        const auto line_error = [line_number](const std::string& message) {
            return TokenizerError(
                "invalid merges file at line " + std::to_string(line_number) + ": " + message);
        };

        if (line.starts_with("#version:")) {
            if (header_seen || !merges.empty()) {
                throw line_error("misplaced version header");
            }
            if (line != "#version: 0.2") {
                throw line_error("only BPE version 0.2 is supported");
            }
            header_seen = true;
            continue;
        }
        if (!header_seen) {
            throw line_error("missing #version: 0.2 header");
        }

        std::array<std::string_view, 3> pieces{};
        std::size_t piece_count = 0;
        std::size_t cursor = 0;
        while (cursor < line.size()) {
            while (cursor < line.size() && is_ascii_space(line[cursor])) {
                ++cursor;
            }
            if (cursor == line.size()) {
                break;
            }
            const std::size_t begin = cursor;
            while (cursor < line.size() && !is_ascii_space(line[cursor])) {
                ++cursor;
            }
            if (piece_count < pieces.size()) {
                pieces[piece_count] = line.substr(begin, cursor - begin);
            }
            ++piece_count;
        }
        if (piece_count != 2) {
            throw line_error("each merge must contain exactly two symbols");
        }

        const auto first = vocabulary.find(std::string(pieces[0]));
        const auto second = vocabulary.find(std::string(pieces[1]));
        if (first == vocabulary.end() || second == vocabulary.end()) {
            throw line_error("merge references a symbol missing from the vocabulary");
        }
        const std::string combined = first->first + second->first;
        const auto result = vocabulary.find(combined);
        if (result == vocabulary.end()) {
            throw line_error("merge result is missing from the vocabulary");
        }

        const std::uint64_t key = pair_key(first->second, second->second);
        if (merges.size() >= std::numeric_limits<std::uint32_t>::max()) {
            throw line_error("too many merge rules");
        }
        const Merge merge{result->second, static_cast<std::uint32_t>(merges.size())};
        if (!merges.emplace(key, merge).second) {
            throw line_error("duplicate merge pair");
        }
    }

    if (!header_seen) {
        throw TokenizerError("invalid merges file: missing #version: 0.2 header");
    }
    return merges;
}

void validate_variant(BpeVariant variant) {
    switch (variant) {
    case BpeVariant::qwen2:
    case BpeVariant::qwen3:
        return;
    }
    throw TokenizerError("unsupported BPE variant");
}

} // namespace

struct BpeTokenizer::Impl {
    BpeVariant variant = BpeVariant::qwen3;
    std::array<TokenId, 256> byte_ids{};
    std::unordered_map<TokenId, std::string> token_bytes;
    MergeMap merges;
    std::unordered_map<std::string, TokenId> special_ids;
    std::unordered_map<TokenId, std::string> special_texts;
};

BpeTokenizer::BpeTokenizer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
BpeTokenizer::BpeTokenizer(BpeTokenizer&&) noexcept = default;
BpeTokenizer& BpeTokenizer::operator=(BpeTokenizer&&) noexcept = default;
BpeTokenizer::~BpeTokenizer() = default;

BpeTokenizer BpeTokenizer::load(
    const std::filesystem::path& vocabulary_path,
    const std::filesystem::path& merges_path,
    BpeVariant variant,
    std::span<const SpecialToken> special_tokens) {
    validate_variant(variant);
    auto vocabulary = parse_vocabulary(read_file(vocabulary_path, "vocabulary"));

    const auto codepoints = byte_codepoints();
    std::unordered_map<std::uint32_t, unsigned char> byte_by_codepoint;
    byte_by_codepoint.reserve(256);
    for (unsigned int byte = 0; byte < 256; ++byte) {
        byte_by_codepoint.emplace(codepoints[byte], static_cast<unsigned char>(byte));
    }

    auto impl = std::make_unique<Impl>();
    impl->variant = variant;
    impl->token_bytes.reserve(vocabulary.size());
    for (const auto& [token, id] : vocabulary) {
        std::string bytes;
        std::size_t offset = 0;
        while (offset < token.size()) {
            std::uint32_t codepoint = 0;
            if (!next_codepoint(token, offset, codepoint)) {
                throw TokenizerError("vocabulary token is not valid UTF-8");
            }
            const auto byte = byte_by_codepoint.find(codepoint);
            if (byte == byte_by_codepoint.end()) {
                throw TokenizerError("vocabulary token contains a character outside the byte-level alphabet");
            }
            bytes.push_back(static_cast<char>(byte->second));
        }
        if (bytes.empty()) {
            throw TokenizerError("empty vocabulary tokens are not supported");
        }
        impl->token_bytes.emplace(id, std::move(bytes));
    }

    for (unsigned int byte = 0; byte < 256; ++byte) {
        std::string byte_token;
        append_utf8(codepoints[byte], byte_token);
        const auto token = vocabulary.find(byte_token);
        if (token == vocabulary.end()) {
            throw TokenizerError("vocabulary is missing byte token " + std::to_string(byte));
        }
        impl->byte_ids[byte] = token->second;
    }

    impl->merges = parse_merges(read_file(merges_path, "merges"), vocabulary);

    for (const auto& special : special_tokens) {
        if (special.text.empty() || !is_valid_utf8(special.text)) {
            throw TokenizerError("special tokens must be non-empty valid UTF-8");
        }
        if (impl->token_bytes.contains(special.id)) {
            throw TokenizerError("special token ID collides with the BPE vocabulary: "
                + std::to_string(special.id));
        }
        if (!impl->special_ids.emplace(special.text, special.id).second) {
            throw TokenizerError("duplicate special token text");
        }
        if (!impl->special_texts.emplace(special.id, special.text).second) {
            throw TokenizerError("duplicate special token ID " + std::to_string(special.id));
        }
    }

    return BpeTokenizer(std::move(impl));
}

std::vector<TokenId> BpeTokenizer::encode_segment(std::string_view utf8_segment) const {
    if (!impl_) {
        throw TokenizerError("cannot encode with an empty tokenizer");
    }
    if (!is_valid_utf8(utf8_segment)) {
        throw TokenizerError("input segment is not valid UTF-8");
    }

    std::vector<TokenId> word;
    word.reserve(utf8_segment.size());
    for (const unsigned char byte : utf8_segment) {
        word.push_back(impl_->byte_ids[byte]);
    }

    while (word.size() > 1) {
        const Merge* best_merge = nullptr;
        TokenId best_first = 0;
        TokenId best_second = 0;
        for (std::size_t index = 0; index + 1 < word.size(); ++index) {
            const auto candidate = impl_->merges.find(pair_key(word[index], word[index + 1]));
            if (candidate != impl_->merges.end()
                && (best_merge == nullptr || candidate->second.rank < best_merge->rank)) {
                best_merge = &candidate->second;
                best_first = word[index];
                best_second = word[index + 1];
            }
        }
        if (best_merge == nullptr) {
            break;
        }

        std::vector<TokenId> merged;
        merged.reserve(word.size());
        std::size_t index = 0;
        while (index < word.size()) {
            if (index + 1 < word.size() && word[index] == best_first && word[index + 1] == best_second) {
                merged.push_back(best_merge->result);
                index += 2;
            } else {
                merged.push_back(word[index]);
                ++index;
            }
        }
        word = std::move(merged);
    }

    return word;
}

std::vector<TokenId> BpeTokenizer::encode_text(std::string_view utf8_text) const {
    if (!impl_ || impl_->variant != BpeVariant::qwen3) {
        throw TokenizerError("raw text encoding requires a Qwen3 tokenizer");
    }
    if (!is_valid_utf8(utf8_text)) {
        throw TokenizerError("input text is not valid UTF-8");
    }

    std::vector<TokenId> ids;
    for (const auto& piece : detail::split_qwen3_text(utf8_text, impl_->special_ids)) {
        if (piece.is_added) {
            ids.push_back(piece.added_id);
        } else {
            const auto segment = encode_segment(piece.text);
            ids.insert(ids.end(), segment.begin(), segment.end());
        }
    }
    return ids;
}

TokenId BpeTokenizer::encode_special(std::string_view exact_text) const {
    if (!impl_) {
        throw TokenizerError("cannot encode with an empty tokenizer");
    }
    const auto token = impl_->special_ids.find(std::string(exact_text));
    if (token == impl_->special_ids.end()) {
        throw TokenizerError("unknown special token");
    }
    return token->second;
}

std::string_view BpeTokenizer::token_bytes(TokenId id) const {
    if (!impl_) {
        throw TokenizerError("cannot decode with an empty tokenizer");
    }
    const auto token = impl_->token_bytes.find(id);
    if (token != impl_->token_bytes.end()) return token->second;
    const auto special = impl_->special_texts.find(id);
    if (special != impl_->special_texts.end()) return special->second;
    throw TokenizerError("unknown token ID " + std::to_string(id));
}

std::string BpeTokenizer::decode_piece(TokenId id, std::string& carry) const {
    if (carry.size() > 3) throw TokenizerError("invalid UTF-8 carry");
    std::string bytes = carry;
    bytes += token_bytes(id);
    std::size_t pos = 0;
    while (pos < bytes.size()) {
        std::uint32_t cp{};
        if (next_codepoint(bytes, pos, cp)) continue;

        // Only a strict prefix of a legal multibyte sequence may be deferred.
        const auto lead = static_cast<unsigned char>(bytes[pos]);
        const auto left = bytes.size() - pos;
        if (lead < 0xc2 || lead > 0xf4 || left >= (lead < 0xe0 ? 2u : lead < 0xf0 ? 3u : 4u)) {
            throw TokenizerError("invalid UTF-8 in token stream");
        }
        for (std::size_t i = 1; i < left; ++i) {
            const auto b = static_cast<unsigned char>(bytes[pos + i]);
            if ((b & 0xc0) != 0x80 ||
                (i == 1 && ((lead == 0xe0 && b < 0xa0) || (lead == 0xed && b >= 0xa0) ||
                            (lead == 0xf0 && b < 0x90) || (lead == 0xf4 && b >= 0x90)))) {
                throw TokenizerError("invalid UTF-8 in token stream");
            }
        }
        break;
    }
    carry.assign(bytes, pos);
    bytes.resize(pos);
    return bytes;
}

std::string BpeTokenizer::decode(std::span<const TokenId> ids) const {
    if (!impl_) throw TokenizerError("cannot decode with an empty tokenizer");

    std::string bytes;
    bytes.reserve(ids.size());
    for (const TokenId id : ids) {
        bytes += token_bytes(id);
    }

    if (!is_valid_utf8(bytes)) {
        throw TokenizerError("decoded token bytes are not valid UTF-8");
    }
    return bytes;
}

BpeVariant BpeTokenizer::variant() const noexcept {
    return impl_ ? impl_->variant : BpeVariant::qwen3;
}

} // namespace lion
