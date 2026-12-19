#include "lion/server/json.hpp"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

namespace lion::server {
namespace {

constexpr int kMaxJsonDepth = 64;

bool valid_utf8(std::string_view text) {
    std::size_t index = 0;
    while (index < text.size()) {
        const auto first = static_cast<unsigned char>(text[index]);
        if (first <= 0x7f) {
            ++index;
            continue;
        }

        std::size_t length = 0;
        std::uint32_t code = 0;
        std::uint32_t minimum = 0;
        if (first >= 0xc2 && first <= 0xdf) {
            length = 2;
            code = first & 0x1f;
            minimum = 0x80;
        } else if (first >= 0xe0 && first <= 0xef) {
            length = 3;
            code = first & 0x0f;
            minimum = 0x800;
        } else if (first >= 0xf0 && first <= 0xf4) {
            length = 4;
            code = first & 0x07;
            minimum = 0x10000;
        } else {
            return false;
        }

        if (index + length > text.size()) return false;
        for (std::size_t offset = 1; offset < length; ++offset) {
            const auto continuation = static_cast<unsigned char>(text[index + offset]);
            if ((continuation & 0xc0) != 0x80) return false;
            code = (code << 6) | (continuation & 0x3f);
        }
        if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) {
            return false;
        }
        index += length;
    }
    return true;
}

void append_utf8(std::string& output, std::uint32_t code) {
    if (code <= 0x7f) {
        output.push_back(static_cast<char>(code));
    } else if (code <= 0x7ff) {
        output.push_back(static_cast<char>(0xc0 | (code >> 6)));
        output.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    } else if (code <= 0xffff) {
        output.push_back(static_cast<char>(0xe0 | (code >> 12)));
        output.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    } else {
        output.push_back(static_cast<char>(0xf0 | (code >> 18)));
        output.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    }
}

class Parser final {
public:
    explicit Parser(std::string_view input) : input_(input) {}

    JsonValue parse() {
        skip_whitespace();
        auto value = parse_value();
        skip_whitespace();
        if (position_ != input_.size()) fail("Unexpected trailing characters");
        return value;
    }

private:
    [[noreturn]] void fail(std::string_view message) const {
        throw JsonParseError(std::string(message), position_);
    }

    void skip_whitespace() noexcept {
        while (position_ < input_.size()) {
            const char current = input_[position_];
            if (current != ' ' && current != '\t' && current != '\r' && current != '\n') break;
            ++position_;
        }
    }

    bool consume(char expected) {
        if (position_ < input_.size() && input_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    JsonValue parse_value() {
        if (position_ >= input_.size()) fail("Expected a JSON value");
        switch (input_[position_]) {
        case 'n':
            return parse_literal("null", JsonValue(nullptr));
        case 't':
            return parse_literal("true", JsonValue(true));
        case 'f':
            return parse_literal("false", JsonValue(false));
        case '"':
            return JsonValue(parse_string());
        case '[':
            return parse_array();
        case '{':
            return parse_object();
        default:
            if (input_[position_] == '-' || (input_[position_] >= '0' && input_[position_] <= '9')) {
                return parse_number();
            }
            fail("Unexpected token");
        }
    }

    JsonValue parse_literal(std::string_view literal, JsonValue value) {
        if (input_.substr(position_, literal.size()) != literal) fail("Invalid literal");
        position_ += literal.size();
        return value;
    }

    JsonValue parse_array() {
        if (++depth_ > kMaxJsonDepth) fail("JSON nesting is too deep");
        consume('[');
        JsonArray values;
        skip_whitespace();
        if (consume(']')) {
            --depth_;
            return JsonValue(std::move(values));
        }

        while (true) {
            skip_whitespace();
            values.push_back(parse_value());
            skip_whitespace();
            if (consume(']')) break;
            if (!consume(',')) fail("Expected ',' or ']'");
        }
        --depth_;
        return JsonValue(std::move(values));
    }

    JsonValue parse_object() {
        if (++depth_ > kMaxJsonDepth) fail("JSON nesting is too deep");
        consume('{');
        JsonObject values;
        skip_whitespace();
        if (consume('}')) {
            --depth_;
            return JsonValue(std::move(values));
        }

        while (true) {
            skip_whitespace();
            if (position_ >= input_.size() || input_[position_] != '"') fail("Expected an object key");
            auto key = parse_string();
            skip_whitespace();
            if (!consume(':')) fail("Expected ':'");
            skip_whitespace();
            auto value = parse_value();
            if (!values.emplace(std::move(key), std::move(value)).second) {
                fail("Duplicate object key");
            }
            skip_whitespace();
            if (consume('}')) break;
            if (!consume(',')) fail("Expected ',' or '}'");
        }
        --depth_;
        return JsonValue(std::move(values));
    }

    std::uint32_t parse_hex_quad() {
        if (position_ + 4 > input_.size()) fail("Incomplete Unicode escape");
        std::uint32_t value = 0;
        for (int index = 0; index < 4; ++index) {
            const char current = input_[position_++];
            value <<= 4;
            if (current >= '0' && current <= '9') value |= static_cast<std::uint32_t>(current - '0');
            else if (current >= 'a' && current <= 'f') value |= static_cast<std::uint32_t>(current - 'a' + 10);
            else if (current >= 'A' && current <= 'F') value |= static_cast<std::uint32_t>(current - 'A' + 10);
            else fail("Invalid Unicode escape");
        }
        return value;
    }

    std::string parse_string() {
        if (!consume('"')) fail("Expected a string");
        std::string output;
        while (position_ < input_.size()) {
            const auto current = static_cast<unsigned char>(input_[position_]);
            if (current == '"') {
                ++position_;
                if (!valid_utf8(output)) fail("String is not valid UTF-8");
                return output;
            }
            if (current < 0x20) fail("Unescaped control character");
            if (current != '\\') {
                output.push_back(input_[position_++]);
                continue;
            }

            ++position_;
            if (position_ >= input_.size()) fail("Incomplete escape sequence");
            const char escaped = input_[position_++];
            switch (escaped) {
            case '"': output.push_back('"'); break;
            case '\\': output.push_back('\\'); break;
            case '/': output.push_back('/'); break;
            case 'b': output.push_back('\b'); break;
            case 'f': output.push_back('\f'); break;
            case 'n': output.push_back('\n'); break;
            case 'r': output.push_back('\r'); break;
            case 't': output.push_back('\t'); break;
            case 'u': {
                std::uint32_t code = parse_hex_quad();
                if (code >= 0xd800 && code <= 0xdbff) {
                    if (position_ + 2 > input_.size() || input_[position_] != '\\' ||
                        input_[position_ + 1] != 'u') {
                        fail("High surrogate without a low surrogate");
                    }
                    position_ += 2;
                    const std::uint32_t low = parse_hex_quad();
                    if (low < 0xdc00 || low > 0xdfff) fail("Invalid low surrogate");
                    code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                } else if (code >= 0xdc00 && code <= 0xdfff) {
                    fail("Unexpected low surrogate");
                }
                append_utf8(output, code);
                break;
            }
            default:
                fail("Invalid escape sequence");
            }
        }
        fail("Unterminated string");
    }

    JsonValue parse_number() {
        const std::size_t start = position_;
        consume('-');
        if (position_ >= input_.size()) fail("Incomplete number");
        if (consume('0')) {
            if (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') {
                fail("Leading zero in number");
            }
        } else {
            if (input_[position_] < '1' || input_[position_] > '9') fail("Invalid number");
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') {
                ++position_;
            }
        }

        bool fractional = false;
        bool exponential = false;
        if (consume('.')) {
            fractional = true;
            if (position_ >= input_.size() || input_[position_] < '0' || input_[position_] > '9') {
                fail("Invalid fractional number");
            }
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') {
                ++position_;
            }
        }
        if (position_ < input_.size() && (input_[position_] == 'e' || input_[position_] == 'E')) {
            exponential = true;
            ++position_;
            if (position_ < input_.size() && (input_[position_] == '+' || input_[position_] == '-')) {
                ++position_;
            }
            if (position_ >= input_.size() || input_[position_] < '0' || input_[position_] > '9') {
                fail("Invalid exponent");
            }
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') {
                ++position_;
            }
        }

        const std::string_view token = input_.substr(start, position_ - start);
        if (!fractional && !exponential) {
            if (token.front() == '-') {
                std::int64_t value{};
                const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
                if (parsed.ec != std::errc{}) fail("Integer is out of range");
                return JsonValue(value);
            }
            std::uint64_t value{};
            const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
            if (parsed.ec != std::errc{}) fail("Integer is out of range");
            return JsonValue(value);
        }

        double value{};
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
        if (parsed.ec != std::errc{} || !std::isfinite(value)) fail("Number is out of range");
        return JsonValue(value);
    }

    std::string_view input_;
    std::size_t position_ = 0;
    int depth_ = 0;
};

void dump_string(std::string_view input, std::string& output) {
    static constexpr char hex[] = "0123456789abcdef";
    output.push_back('"');
    for (const char current : input) {
        switch (current) {
        case '"': output += "\\\""; break;
        case '\\': output += "\\\\"; break;
        case '\b': output += "\\b"; break;
        case '\f': output += "\\f"; break;
        case '\n': output += "\\n"; break;
        case '\r': output += "\\r"; break;
        case '\t': output += "\\t"; break;
        default: {
            const auto byte = static_cast<unsigned char>(current);
            if (byte < 0x20) {
                output += "\\u00";
                output.push_back(hex[(byte >> 4) & 0x0f]);
                output.push_back(hex[byte & 0x0f]);
            } else {
                output.push_back(current);
            }
            break;
        }
        }
    }
    output.push_back('"');
}

void dump_value(const JsonValue& value, std::string& output) {
    struct Visitor {
        std::string& output;

        void operator()(std::nullptr_t) const { output += "null"; }
        void operator()(bool input) const { output += input ? "true" : "false"; }
        void operator()(std::int64_t input) const {
            char buffer[32];
            const auto result = std::to_chars(buffer, buffer + sizeof(buffer), input);
            output.append(buffer, result.ptr);
        }
        void operator()(std::uint64_t input) const {
            char buffer[32];
            const auto result = std::to_chars(buffer, buffer + sizeof(buffer), input);
            output.append(buffer, result.ptr);
        }
        void operator()(double input) const {
            if (!std::isfinite(input)) throw std::invalid_argument("JSON cannot contain a non-finite number");
            char buffer[64];
            const auto result = std::to_chars(buffer, buffer + sizeof(buffer), input);
            if (result.ec != std::errc{}) throw std::invalid_argument("Could not serialize JSON number");
            output.append(buffer, result.ptr);
        }
        void operator()(const std::string& input) const { dump_string(input, output); }
        void operator()(const JsonArray& input) const {
            output.push_back('[');
            bool first = true;
            for (const auto& item : input) {
                if (!first) output.push_back(',');
                first = false;
                dump_value(item, output);
            }
            output.push_back(']');
        }
        void operator()(const JsonObject& input) const {
            output.push_back('{');
            bool first = true;
            for (const auto& [key, item] : input) {
                if (!first) output.push_back(',');
                first = false;
                dump_string(key, output);
                output.push_back(':');
                dump_value(item, output);
            }
            output.push_back('}');
        }
    };

    std::visit(Visitor{output}, value.value);
}

} // namespace

JsonParseError::JsonParseError(std::string message, std::size_t offset)
    : std::runtime_error(std::move(message) + " at byte " + std::to_string(offset)), offset_(offset) {}

bool JsonValue::is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(value); }
bool JsonValue::is_bool() const noexcept { return std::holds_alternative<bool>(value); }
bool JsonValue::is_int64() const noexcept { return std::holds_alternative<std::int64_t>(value); }
bool JsonValue::is_uint64() const noexcept { return std::holds_alternative<std::uint64_t>(value); }
bool JsonValue::is_number() const noexcept {
    return is_int64() || is_uint64() || std::holds_alternative<double>(value);
}
bool JsonValue::is_string() const noexcept { return std::holds_alternative<std::string>(value); }
bool JsonValue::is_array() const noexcept { return std::holds_alternative<JsonArray>(value); }
bool JsonValue::is_object() const noexcept { return std::holds_alternative<JsonObject>(value); }

bool JsonValue::bool_value() const {
    if (!is_bool()) throw std::logic_error("JSON value is not a boolean");
    return std::get<bool>(value);
}

std::int64_t JsonValue::int64_value() const {
    if (!is_int64()) throw std::logic_error("JSON value is not a signed integer");
    return std::get<std::int64_t>(value);
}

std::uint64_t JsonValue::uint64_value() const {
    if (is_uint64()) return std::get<std::uint64_t>(value);
    if (is_int64()) {
        const auto signed_value = std::get<std::int64_t>(value);
        if (signed_value >= 0) return static_cast<std::uint64_t>(signed_value);
    }
    throw std::logic_error("JSON value is not an unsigned integer");
}

double JsonValue::number_value() const {
    if (is_int64()) return static_cast<double>(std::get<std::int64_t>(value));
    if (is_uint64()) return static_cast<double>(std::get<std::uint64_t>(value));
    if (std::holds_alternative<double>(value)) return std::get<double>(value);
    throw std::logic_error("JSON value is not a number");
}

const std::string& JsonValue::string_value() const {
    if (!is_string()) throw std::logic_error("JSON value is not a string");
    return std::get<std::string>(value);
}

const JsonArray& JsonValue::array_value() const {
    if (!is_array()) throw std::logic_error("JSON value is not an array");
    return std::get<JsonArray>(value);
}

const JsonObject& JsonValue::object_value() const {
    if (!is_object()) throw std::logic_error("JSON value is not an object");
    return std::get<JsonObject>(value);
}

const JsonValue* JsonValue::find(std::string_view key) const {
    if (!is_object()) return nullptr;
    const auto& object = std::get<JsonObject>(value);
    const auto found = object.find(key);
    return found == object.end() ? nullptr : &found->second;
}

std::string JsonValue::dump() const {
    std::string output;
    dump_value(*this, output);
    return output;
}

JsonValue parse_json(std::string_view input) { return Parser(input).parse(); }

std::string dump_json(const JsonValue& value) { return value.dump(); }

} // namespace lion::server
