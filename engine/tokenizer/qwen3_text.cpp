#include "qwen3_text.hpp"

#include "qwen3_unicode_tables.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lion::detail {
namespace {

#ifdef _WIN32

int checked_windows_length(std::size_t size, const char* operation) {
    if (size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw TokenizerError(std::string(operation) + " input exceeds the Windows API limit");
    }
    return static_cast<int>(size);
}

std::wstring utf8_to_wide(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    const int input_size = checked_windows_length(text.size(), "UTF-8");
    const int required = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), input_size, nullptr, 0);
    if (required <= 0) {
        throw TokenizerError(
            "input is not valid UTF-8; Windows conversion error " + std::to_string(GetLastError()));
    }

    std::wstring output(static_cast<std::size_t>(required), L'\0');
    const int written = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), input_size, output.data(), required);
    if (written != required) {
        throw TokenizerError(
            "input is not valid UTF-8; Windows conversion error " + std::to_string(GetLastError()));
    }
    return output;
}

std::string wide_to_utf8(std::wstring_view text) {
    if (text.empty()) {
        return {};
    }
    const int input_size = checked_windows_length(text.size(), "UTF-16");
    const int required = WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), input_size, nullptr, 0, nullptr, nullptr);
    if (required <= 0) {
        throw TokenizerError(
            "normalized text is not valid UTF-16; Windows conversion error "
            + std::to_string(GetLastError()));
    }

    std::string output(static_cast<std::size_t>(required), '\0');
    const int written = WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), input_size,
        output.data(), required, nullptr, nullptr);
    if (written != required) {
        throw TokenizerError(
            "normalized text is not valid UTF-16; Windows conversion error "
            + std::to_string(GetLastError()));
    }
    return output;
}

std::wstring normalize_windows(std::wstring_view input) {
    if (input.empty()) {
        return {};
    }
    const int input_size = checked_windows_length(input.size(), "NFC");
    int capacity = NormalizeString(NormalizationC, input.data(), input_size, nullptr, 0);
    if (capacity <= 0) {
        throw TokenizerError("NFC normalization failed; Windows error " + std::to_string(GetLastError()));
    }

    std::wstring output;
    for (;;) {
        output.resize(static_cast<std::size_t>(capacity));
        const int written = NormalizeString(
            NormalizationC, input.data(), input_size, output.data(), capacity);
        if (written > 0) {
            output.resize(static_cast<std::size_t>(written));
            return output;
        }
        const auto error = GetLastError();
        // The estimate can be low; Windows reports the new size as a negative value.
        if (error != ERROR_INSUFFICIENT_BUFFER || written >= -capacity ||
            written == std::numeric_limits<int>::min()) {
            throw TokenizerError("NFC normalization failed; Windows error " + std::to_string(error));
        }
        capacity = -written;
    }
}

std::wstring normalize_nfc(std::string_view text) {
    const auto wide = utf8_to_wide(text);
    std::wstring normalized;
    std::size_t start = 0;
    for (std::size_t offset = 0; offset < wide.size(); ++offset) {
        const auto first = static_cast<std::uint32_t>(wide[offset]);
        std::uint32_t cp = first;
        std::size_t width = 1;
        if (first >= 0xd800 && first <= 0xdbff) {
            const auto second = static_cast<std::uint32_t>(wide[offset + 1]);
            cp = 0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00);
            width = 2;
        }
        // Windows NFC rejects noncharacters. They have no decomposition and
        // form normalization boundaries, so preserve them between NFC chunks.
        if ((cp >= 0xfdd0 && cp <= 0xfdef) || (cp & 0xffff) >= 0xfffe) {
            normalized += normalize_windows(std::wstring_view(wide).substr(start, offset - start));
            normalized.append(wide, offset, width);
            start = offset + width;
        }
        offset += width - 1;
    }
    normalized += normalize_windows(std::wstring_view(wide).substr(start));
    return normalized;
}

#else

std::wstring normalize_nfc(std::string_view) {
    throw TokenizerError("Qwen3 raw-text NFC currently requires the Windows normalization backend");
}

std::string wide_to_utf8(std::wstring_view) {
    throw TokenizerError("Qwen3 raw-text encoding currently requires the Windows UTF-8 backend");
}

#endif

struct Codepoint {
    std::uint32_t value;
    std::size_t begin;
    std::size_t end;
};

std::vector<Codepoint> decode_wide(std::wstring_view text) {
    std::vector<Codepoint> codepoints;
    codepoints.reserve(text.size());
    std::size_t offset = 0;
    while (offset < text.size()) {
        const std::size_t begin = offset;
        const auto first = static_cast<std::uint16_t>(text[offset++]);
        std::uint32_t codepoint = first;
        if (first >= 0xd800 && first <= 0xdbff) {
            if (offset >= text.size()) {
                throw TokenizerError("normalized text ends with an unpaired high surrogate");
            }
            const auto second = static_cast<std::uint16_t>(text[offset++]);
            if (second < 0xdc00 || second > 0xdfff) {
                throw TokenizerError("normalized text contains an invalid surrogate pair");
            }
            codepoint = 0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00);
        } else if (first >= 0xdc00 && first <= 0xdfff) {
            throw TokenizerError("normalized text contains an unpaired low surrogate");
        }
        codepoints.push_back(Codepoint{codepoint, begin, offset});
    }
    return codepoints;
}

bool in_ranges(std::uint32_t codepoint, const UnicodeRange* ranges, std::size_t count) {
    std::size_t first = 0;
    std::size_t last = count;
    while (first < last) {
        const std::size_t middle = first + (last - first) / 2;
        if (codepoint < ranges[middle].first) {
            last = middle;
        } else if (codepoint > ranges[middle].last) {
            first = middle + 1;
        } else {
            return true;
        }
    }
    return false;
}

bool is_letter(std::uint32_t codepoint) {
    return in_ranges(
        codepoint, qwen3_letter_ranges.data(), qwen3_letter_ranges.size());
}

bool is_number(std::uint32_t codepoint) {
    return in_ranges(
        codepoint, qwen3_number_ranges.data(), qwen3_number_ranges.size());
}

bool is_whitespace(std::uint32_t codepoint) {
    return (codepoint >= 0x09 && codepoint <= 0x0d)
        || codepoint == 0x20
        || codepoint == 0x85
        || codepoint == 0xa0
        || codepoint == 0x1680
        || (codepoint >= 0x2000 && codepoint <= 0x200a)
        || codepoint == 0x2028
        || codepoint == 0x2029
        || codepoint == 0x202f
        || codepoint == 0x205f
        || codepoint == 0x3000;
}

bool is_symbol(std::uint32_t codepoint) {
    return !is_whitespace(codepoint) && !is_letter(codepoint) && !is_number(codepoint);
}

bool matches_contraction_letter(std::uint32_t codepoint, char lowercase) {
    const auto expected = static_cast<std::uint32_t>(lowercase);
    if (codepoint == expected || codepoint == expected - static_cast<std::uint32_t>('a' - 'A')) {
        return true;
    }
    // Unicode simple case folding also folds LATIN SMALL LETTER LONG S to s.
    return lowercase == 's' && codepoint == 0x17f;
}

std::size_t match_contraction(const std::vector<Codepoint>& text, std::size_t position) {
    if (text[position].value != '\'') {
        return 0;
    }
    static constexpr std::array<std::string_view, 7> suffixes{
        "s", "t", "re", "ve", "m", "ll", "d"};
    for (const auto suffix : suffixes) {
        if (text.size() - position < suffix.size() + 1) {
            continue;
        }
        bool matches = true;
        for (std::size_t index = 0; index < suffix.size(); ++index) {
            if (!matches_contraction_letter(text[position + 1 + index].value, suffix[index])) {
                matches = false;
                break;
            }
        }
        if (matches) {
            return suffix.size() + 1;
        }
    }
    return 0;
}

std::size_t match_letters(const std::vector<Codepoint>& text, std::size_t position) {
    std::size_t cursor = position;
    if (!is_letter(text[cursor].value)) {
        const std::uint32_t prefix = text[cursor].value;
        if (prefix == '\r' || prefix == '\n' || is_number(prefix)
            || cursor + 1 >= text.size() || !is_letter(text[cursor + 1].value)) {
            return 0;
        }
        ++cursor;
    }
    while (cursor < text.size() && is_letter(text[cursor].value)) {
        ++cursor;
    }
    return cursor - position;
}

std::size_t match_number(const std::vector<Codepoint>& text, std::size_t position) {
    return is_number(text[position].value) ? 1 : 0;
}

std::size_t match_symbols(const std::vector<Codepoint>& text, std::size_t position) {
    std::size_t cursor = position;
    if (text[cursor].value == ' ' && cursor + 1 < text.size()
        && is_symbol(text[cursor + 1].value)) {
        ++cursor;
    }
    if (cursor >= text.size() || !is_symbol(text[cursor].value)) {
        return 0;
    }
    while (cursor < text.size() && is_symbol(text[cursor].value)) {
        ++cursor;
    }
    while (cursor < text.size() && (text[cursor].value == '\r' || text[cursor].value == '\n')) {
        ++cursor;
    }
    return cursor - position;
}

std::size_t match_newlines(const std::vector<Codepoint>& text, std::size_t position) {
    if (!is_whitespace(text[position].value)) {
        return 0;
    }
    std::size_t end = position;
    while (end < text.size() && is_whitespace(text[end].value)) {
        ++end;
    }
    for (std::size_t cursor = end; cursor > position; --cursor) {
        if (text[cursor - 1].value == '\r' || text[cursor - 1].value == '\n') {
            return cursor - position;
        }
    }
    return 0;
}

std::size_t match_trailing_whitespace(const std::vector<Codepoint>& text, std::size_t position) {
    std::size_t end = position;
    while (end < text.size() && is_whitespace(text[end].value)) {
        ++end;
    }
    if (end == position) {
        return 0;
    }
    if (end == text.size()) {
        return end - position;
    }
    return end - position >= 2 ? end - position - 1 : 0;
}

std::size_t match_whitespace(const std::vector<Codepoint>& text, std::size_t position) {
    std::size_t end = position;
    while (end < text.size() && is_whitespace(text[end].value)) {
        ++end;
    }
    return end - position;
}

void append_plain_pieces(
    std::string_view plain,
    std::vector<Qwen3TextPiece>& output) {
    if (plain.empty()) {
        return;
    }
    const std::wstring normalized = normalize_nfc(plain);
    const auto codepoints = decode_wide(normalized);
    std::size_t position = 0;
    while (position < codepoints.size()) {
        const std::array<std::size_t, 7> lengths{
            match_contraction(codepoints, position),
            match_letters(codepoints, position),
            match_number(codepoints, position),
            match_symbols(codepoints, position),
            match_newlines(codepoints, position),
            match_trailing_whitespace(codepoints, position),
            match_whitespace(codepoints, position),
        };
        std::size_t length = 0;
        for (const std::size_t candidate : lengths) {
            if (candidate != 0) {
                length = candidate;
                break;
            }
        }
        if (length == 0) {
            throw TokenizerError(
                "Qwen3 pre-tokenizer could not cover codepoint U+"
                + std::to_string(codepoints[position].value));
        }
        const std::size_t begin = codepoints[position].begin;
        const std::size_t end = codepoints[position + length - 1].end;
        output.push_back(Qwen3TextPiece{
            wide_to_utf8(std::wstring_view(normalized).substr(begin, end - begin)), 0, false});
        position += length;
    }
}

} // namespace

std::vector<Qwen3TextPiece> split_qwen3_text(
    std::string_view utf8_text,
    const std::unordered_map<std::string, TokenId>& added_tokens) {
    std::vector<Qwen3TextPiece> output;
    std::size_t plain_begin = 0;
    std::size_t cursor = 0;
    while (cursor < utf8_text.size()) {
        auto match = added_tokens.end();
        for (auto token = added_tokens.begin(); token != added_tokens.end(); ++token) {
            if (utf8_text.substr(cursor).starts_with(token->first)
                && (match == added_tokens.end() || token->first.size() > match->first.size())) {
                match = token;
            }
        }
        if (match == added_tokens.end()) {
            ++cursor;
            continue;
        }

        append_plain_pieces(utf8_text.substr(plain_begin, cursor - plain_begin), output);
        output.push_back(Qwen3TextPiece{match->first, match->second, true});
        cursor += match->first.size();
        plain_begin = cursor;
    }
    append_plain_pieces(utf8_text.substr(plain_begin), output);
    return output;
}

} // namespace lion::detail
