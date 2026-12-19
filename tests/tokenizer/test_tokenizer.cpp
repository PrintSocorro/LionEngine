#include "lion/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using lion::BpeTokenizer;
using lion::BpeVariant;
using lion::SpecialToken;
using lion::TokenId;
using lion::TokenizerError;

class TestFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

std::size_t check_count = 0;

void check(bool condition, const std::string& message) {
    ++check_count;
    if (!condition) {
        throw TestFailure(message);
    }
}

template <typename Function>
void expect_tokenizer_error(Function&& function, const std::string& message) {
    ++check_count;
    try {
        function();
    } catch (const TokenizerError& error) {
        if (error.what() == nullptr || *error.what() == '\0') {
            throw TestFailure(message + ": empty error message");
        }
        return;
    } catch (const std::exception& error) {
        throw TestFailure(message + ": wrong exception type: " + error.what());
    }
    throw TestFailure(message + ": expected TokenizerError");
}

std::string read_binary(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw TestFailure("cannot read test file: " + path.string());
    }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

void write_binary(const std::filesystem::path& path, std::string_view contents) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw TestFailure("cannot write test file: " + path.string());
    }
    stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!stream) {
        throw TestFailure("cannot write complete test file: " + path.string());
    }
}

int hex_nibble(char value) {
    if (value >= '0' && value <= '9') {
        return value - '0';
    }
    if (value >= 'a' && value <= 'f') {
        return value - 'a' + 10;
    }
    if (value >= 'A' && value <= 'F') {
        return value - 'A' + 10;
    }
    return -1;
}

std::string from_hex(std::string_view text) {
    if (text == "-") {
        return {};
    }
    if (text.size() % 2 != 0) {
        throw TestFailure("odd-length hexadecimal test vector");
    }
    std::string output;
    output.reserve(text.size() / 2);
    for (std::size_t index = 0; index < text.size(); index += 2) {
        const int high = hex_nibble(text[index]);
        const int low = hex_nibble(text[index + 1]);
        if (high < 0 || low < 0) {
            throw TestFailure("invalid hexadecimal test vector");
        }
        output.push_back(static_cast<char>((high << 4) | low));
    }
    return output;
}

std::vector<TokenId> parse_ids(std::string_view text) {
    std::vector<TokenId> ids;
    if (text == "-") {
        return ids;
    }
    while (!text.empty()) {
        const std::size_t comma = text.find(',');
        const std::string_view part = text.substr(0, comma);
        TokenId id = 0;
        const auto result = std::from_chars(part.data(), part.data() + part.size(), id);
        if (part.empty() || result.ec != std::errc() || result.ptr != part.data() + part.size()) {
            throw TestFailure("invalid token ID in test vector");
        }
        ids.push_back(id);
        if (comma == std::string_view::npos) {
            break;
        }
        text.remove_prefix(comma + 1);
    }
    return ids;
}

std::string format_ids(const std::vector<TokenId>& ids) {
    std::string output = "[";
    for (std::size_t index = 0; index < ids.size(); ++index) {
        if (index != 0) {
            output += ",";
        }
        output += std::to_string(ids[index]);
    }
    return output + "]";
}

struct Vector {
    std::string name;
    std::string input;
    std::vector<TokenId> expected;
};

std::vector<Vector> load_vectors(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw TestFailure("cannot open vectors.tsv");
    }

    std::vector<Vector> vectors;
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line.starts_with('#')) {
            continue;
        }
        const std::size_t first_tab = line.find('\t');
        const std::size_t second_tab = first_tab == std::string::npos
            ? std::string::npos
            : line.find('\t', first_tab + 1);
        if (first_tab == std::string::npos || second_tab == std::string::npos
            || line.find('\t', second_tab + 1) != std::string::npos) {
            throw TestFailure("malformed vectors.tsv row");
        }
        vectors.push_back(Vector{
            line.substr(0, first_tab),
            from_hex(std::string_view(line).substr(first_tab + 1, second_tab - first_tab - 1)),
            parse_ids(std::string_view(line).substr(second_tab + 1)),
        });
    }
    return vectors;
}

class TempDirectory {
public:
    TempDirectory() {
        const auto ticks = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path()
            / ("lion_tokenizer_" + std::to_string(ticks) + "_" + std::to_string(std::random_device{}()));
        if (!std::filesystem::create_directories(path_)) {
            throw TestFailure("cannot create temporary test directory");
        }
    }

    ~TempDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path& path() const {
        return path_;
    }

private:
    std::filesystem::path path_;
};

template <std::size_t Columns, typename Function>
std::size_t visit_tsv(const std::filesystem::path& path, Function process) {
    std::ifstream stream(path);
    if (!stream) {
        throw TestFailure("cannot open " + path.filename().string());
    }
    std::size_t count = 0;
    for (std::string line; std::getline(stream, line);) {
        if (line.empty() || line.starts_with('#')) {
            continue;
        }
        std::string_view remaining = line;
        std::array<std::string_view, Columns> fields;
        for (std::size_t i = 0; i < Columns - 1; ++i) {
            const auto tab = remaining.find('\t');
            if (tab == std::string_view::npos) {
                throw TestFailure("short row in " + path.filename().string());
            }
            fields[i] = remaining.substr(0, tab);
            remaining.remove_prefix(tab + 1);
        }
        if (remaining.find('\t') != std::string_view::npos) {
            throw TestFailure("excess columns in " + path.filename().string());
        }
        fields.back() = remaining;
        process(fields);
        ++count;
    }
    if (!stream.eof()) {
        throw TestFailure("cannot read complete " + path.filename().string());
    }
    return count;
}

void test_qwen3_reference(const std::filesystem::path& fixtures, const std::filesystem::path& cache) {
    std::vector<SpecialToken> added;
    const auto added_count = visit_tsv<3>(fixtures / "qwen3_added_tokens.tsv", [&](const auto& fields) {
        const auto ids = parse_ids(fields[0]);
        check(ids.size() == 1, "one ID per added token");
        added.push_back({from_hex(fields[1]), ids.front()});
    });
    const auto tokenizer = BpeTokenizer::load(
        cache / "vocab.json", cache / "merges.txt", BpeVariant::qwen3, added);
    for (const auto& token : added) {
        check(tokenizer.encode_special(token.text) == token.id, "encode added token " + token.text);
        check(tokenizer.decode(std::span{&token.id, 1}) == token.text, "decode added token " + token.text);
    }

    struct Case {
        std::string normalized;
        std::vector<TokenId> ids;
        std::size_t segment_count = 0;
    };
    std::map<std::string, Case> cases;
    const auto segment_count = visit_tsv<5>(fixtures / "qwen3_segment_vectors.tsv", [&](const auto& fields) {
        const std::string name(fields[0]);
        auto& entry = cases[name];
        const std::string label = name + " segment " + std::string(fields[1]);
        check(fields[1] == std::to_string(entry.segment_count++), label + " index");
        const auto input = from_hex(fields[3]);
        std::vector<TokenId> actual;
        if (fields[2] == "bpe") {
            actual = tokenizer.encode_segment(input);
        } else if (fields[2] == "special") {
            actual.push_back(tokenizer.encode_special(input));
        } else {
            throw TestFailure(label + ": unknown segment kind");
        }
        const auto expected = parse_ids(fields[4]);
        check(actual == expected, label + ": expected " + format_ids(expected) + ", got " + format_ids(actual));
        check(tokenizer.decode(actual) == input, label + " decoded bytes");
        entry.normalized += input;
        entry.ids.insert(entry.ids.end(), actual.begin(), actual.end());
    });

    const auto case_count = visit_tsv<4>(fixtures / "qwen3_full_text_vectors.tsv", [&](const auto& fields) {
        const std::string name(fields[0]);
        const auto normalized = from_hex(fields[2]);
        const auto expected = parse_ids(fields[3]);
        const auto& entry = cases[name];
        check(entry.normalized == normalized, name + ": concatenated reference segments");
        check(entry.ids == expected, name + ": concatenated LionEngine IDs");
        check(tokenizer.decode(expected) == normalized, name + ": decoded reference IDs");
        const auto input = from_hex(fields[1]);
        const auto actual = tokenizer.encode_text(input);
        check(actual == expected, name + ": expected " + format_ids(expected) + ", got " + format_ids(actual));
        check(tokenizer.decode(actual) == normalized, name + ": raw text round trip to NFC");
        cases.erase(name);
    });
    check(cases.empty(), "all segment cases have a corresponding reference text");
    check(added_count == 26 && segment_count == 85 && case_count == 21, "pinned fixture coverage");

    for (const std::string_view input : {
        "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "<|im_start|>\xe2\x82"}) {
        expect_tokenizer_error([&] { (void)tokenizer.encode_text(input); }, "invalid UTF-8 raw text");
    }
    const auto qwen2 = BpeTokenizer::load(
        cache / "vocab.json", cache / "merges.txt", BpeVariant::qwen2);
    expect_tokenizer_error([&] { (void)qwen2.encode_text("test"); }, "raw Qwen2 text is unsupported");
    std::cout << "Qwen3: " << segment_count << " segments, " << added_count
              << " added tokens, " << case_count << " raw and reconstructed texts; "
              << check_count << " checks passed\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3) {
            test_qwen3_reference(argv[1], argv[2]);
            return 0;
        }
        if (argc > 3) {
            std::cerr << "usage: test_tokenizer [fixtures-directory [qwen3-cache-directory]]\n";
            return 2;
        }
        const std::filesystem::path fixtures = argc == 2
            ? std::filesystem::path(argv[1])
            : std::filesystem::path(__FILE__).parent_path() / "fixtures";
        const auto vocabulary_path = fixtures / "vocab.json";
        const auto merges_path = fixtures / "merges.txt";
        const auto vectors = load_vectors(fixtures / "vectors.tsv");
        check(vectors.size() == 17, "expected 17 reference vectors");

        for (const BpeVariant variant : {BpeVariant::qwen2, BpeVariant::qwen3}) {
            auto tokenizer = BpeTokenizer::load(vocabulary_path, merges_path, variant);
            check(tokenizer.variant() == variant, "variant was not preserved");
            for (const auto& vector : vectors) {
                const auto actual = tokenizer.encode_segment(vector.input);
                check(actual == vector.expected, vector.name + " encode: expected "
                    + format_ids(vector.expected) + ", got " + format_ids(actual));
                check(tokenizer.decode(actual) == vector.input, vector.name + " decode round trip");
                check(tokenizer.decode(vector.expected) == vector.input, vector.name + " reference decode");
            }
        }

        const std::array<SpecialToken, 2> specials{
            SpecialToken{"<|im_start|>", 1000},
            SpecialToken{"<|im_end|>", 1001},
        };
        auto tokenizer = BpeTokenizer::load(vocabulary_path, merges_path, BpeVariant::qwen3, specials);
        check(tokenizer.encode_special("<|im_start|>") == 1000, "special start ID");
        check(tokenizer.encode_special("<|im_end|>") == 1001, "special end ID");
        expect_tokenizer_error(
            [&] { (void)tokenizer.encode_special("<|missing|>"); }, "unknown special token");

        const std::array<TokenId, 3> mixed{1000, 261, 1001};
        check(tokenizer.decode(mixed) == "<|im_start|> ab<|im_end|>", "mixed special/BPE decode");
        const auto literal_special = tokenizer.encode_segment("<|im_start|>");
        check(std::find(literal_special.begin(), literal_special.end(), TokenId{1000}) == literal_special.end(),
            "regular segment must not auto-detect special tokens");
        check(tokenizer.decode(literal_special) == "<|im_start|>", "literal special-looking text round trip");

        const std::array<TokenId, 2> split_utf8{195, 169};
        check(tokenizer.decode(split_utf8) == std::string("\xc3\xa9", 2), "split UTF-8 decode");
        const std::array<TokenId, 0> no_ids{};
        check(tokenizer.decode(no_ids).empty(), "empty decode");
        const std::array<TokenId, 1> unknown_id{9999};
        expect_tokenizer_error([&] { (void)tokenizer.decode(unknown_id); }, "unknown decode ID");
        const std::array<TokenId, 1> invalid_byte{255};
        expect_tokenizer_error([&] { (void)tokenizer.decode(invalid_byte); }, "invalid decoded UTF-8");
        const std::array<TokenId, 1> incomplete_utf8{195};
        expect_tokenizer_error([&] { (void)tokenizer.decode(incomplete_utf8); }, "incomplete decoded UTF-8");

        const std::array<std::string, 3> invalid_inputs{
            std::string("\xc0\xaf", 2),
            std::string("\xf0\x9f\x98", 3),
            std::string("\xed\xa0\x80", 3),
        };
        for (const auto& input : invalid_inputs) {
            expect_tokenizer_error([&] { (void)tokenizer.encode_segment(input); }, "invalid UTF-8 input");
        }

        TempDirectory temporary;
        const auto bad_vocabulary_path = temporary.path() / "vocab.json";
        const auto bad_merges_path = temporary.path() / "merges.txt";
        const std::string valid_vocabulary = read_binary(vocabulary_path);
        const std::string valid_merges = read_binary(merges_path);
        const auto expect_bad_files = [&](std::string_view vocabulary, std::string_view merges,
                                          const std::string& message) {
            write_binary(bad_vocabulary_path, vocabulary);
            write_binary(bad_merges_path, merges);
            expect_tokenizer_error(
                [&] {
                    (void)BpeTokenizer::load(
                        bad_vocabulary_path, bad_merges_path, BpeVariant::qwen3);
                },
                message);
        };

        expect_bad_files("{", valid_merges, "truncated vocabulary JSON");
        expect_bad_files("{\"!\":33,}", valid_merges, "trailing JSON comma");
        expect_bad_files("{\"!\":33,\"!\":34}", valid_merges, "duplicate vocabulary token");
        expect_bad_files("{\"!\":33,\"\\\"\":33}", valid_merges, "duplicate vocabulary ID");
        expect_bad_files("{\"!\":-1}", valid_merges, "negative vocabulary ID");
        expect_bad_files("{\"!\":033}", valid_merges, "leading-zero vocabulary ID");
        expect_bad_files("{\"!\":4294967296}", valid_merges, "overflowing vocabulary ID");
        expect_bad_files("{\"\\uD800\":1}", valid_merges, "unpaired JSON surrogate");
        expect_bad_files("{}", valid_merges, "missing byte vocabulary");
        expect_bad_files(valid_vocabulary.substr(0, valid_vocabulary.size() / 2), valid_merges,
            "truncated vocabulary file");
        const std::string invalid_utf8_vocabulary = std::string("{\"", 2) + static_cast<char>(0xffu) + "\":33}";
        expect_bad_files(invalid_utf8_vocabulary, valid_merges, "invalid vocabulary UTF-8");

        const std::size_t insertion = valid_vocabulary.rfind("\n}");
        check(insertion != std::string::npos, "synthetic vocabulary layout");
        std::string non_byte_vocabulary = valid_vocabulary;
        non_byte_vocabulary.insert(insertion, ",\n  \"\\u4E2D\": 999");
        expect_bad_files(non_byte_vocabulary, valid_merges, "non-byte vocabulary token");

        expect_bad_files(valid_vocabulary, "", "empty merges file");
        expect_bad_files(valid_vocabulary, "a a\n", "missing merges header");
        expect_bad_files(valid_vocabulary, "#version: 0.1\na a\n", "unsupported merges version");
        expect_bad_files(valid_vocabulary, "#version: 0.2\na\n", "one-sided merge");
        expect_bad_files(valid_vocabulary, "#version: 0.2\na a a\n", "three-sided merge");
        expect_bad_files(valid_vocabulary, "#version: 0.2\na NOT_A_TOKEN\n", "unknown merge symbol");
        expect_bad_files(valid_vocabulary, "#version: 0.2\na c\n", "missing merge result");
        expect_bad_files(valid_vocabulary, "#version: 0.2\na a\na a\n", "duplicate merge pair");
        expect_bad_files(valid_vocabulary, "#version: 0.2\na a\n#version: 0.2\n", "duplicate header");
        const std::string invalid_utf8_merges = std::string("#version: 0.2\n") + static_cast<char>(0xffu) + "\n";
        expect_bad_files(valid_vocabulary, invalid_utf8_merges, "invalid merges UTF-8");

        write_binary(bad_vocabulary_path, valid_vocabulary);
        write_binary(bad_merges_path, "#version: 0.2\r\n\r\na a\r\n");
        auto crlf_tokenizer = BpeTokenizer::load(
            bad_vocabulary_path, bad_merges_path, BpeVariant::qwen3);
        check(crlf_tokenizer.encode_segment("aaa") == std::vector<TokenId>({256, 97}),
            "CRLF and blank merge lines");
        write_binary(bad_merges_path, "#version: 0.2\n");
        auto no_merge_tokenizer = BpeTokenizer::load(
            bad_vocabulary_path, bad_merges_path, BpeVariant::qwen3);
        check(no_merge_tokenizer.encode_segment("ab") == std::vector<TokenId>({97, 98}),
            "header-only merges file");

        expect_tokenizer_error(
            [&] {
                (void)BpeTokenizer::load(
                    temporary.path() / "missing.json", merges_path, BpeVariant::qwen3);
            },
            "missing vocabulary file");
        expect_tokenizer_error(
            [&] {
                (void)BpeTokenizer::load(
                    vocabulary_path, merges_path, static_cast<BpeVariant>(99));
            },
            "invalid BPE variant");

        const std::array<SpecialToken, 1> colliding_id{SpecialToken{"<x>", 97}};
        expect_tokenizer_error(
            [&] { (void)BpeTokenizer::load(vocabulary_path, merges_path, BpeVariant::qwen3, colliding_id); },
            "special/vocabulary ID collision");
        const std::array<SpecialToken, 1> empty_special{SpecialToken{"", 1000}};
        expect_tokenizer_error(
            [&] { (void)BpeTokenizer::load(vocabulary_path, merges_path, BpeVariant::qwen3, empty_special); },
            "empty special token");
        const std::array<SpecialToken, 1> invalid_special{SpecialToken{std::string(1, static_cast<char>(0xffu)), 1000}};
        expect_tokenizer_error(
            [&] { (void)BpeTokenizer::load(vocabulary_path, merges_path, BpeVariant::qwen3, invalid_special); },
            "invalid special token UTF-8");
        const std::array<SpecialToken, 2> duplicate_special_text{
            SpecialToken{"<x>", 1000}, SpecialToken{"<x>", 1001}};
        expect_tokenizer_error(
            [&] {
                (void)BpeTokenizer::load(
                    vocabulary_path, merges_path, BpeVariant::qwen3, duplicate_special_text);
            },
            "duplicate special token text");
        const std::array<SpecialToken, 2> duplicate_special_id{
            SpecialToken{"<x>", 1000}, SpecialToken{"<y>", 1000}};
        expect_tokenizer_error(
            [&] {
                (void)BpeTokenizer::load(
                    vocabulary_path, merges_path, BpeVariant::qwen3, duplicate_special_id);
            },
            "duplicate special token ID");

        std::cout << "tokenizer tests: " << check_count << " checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "tokenizer tests failed after " << check_count << " checks: " << error.what() << '\n';
        return 1;
    }
}
