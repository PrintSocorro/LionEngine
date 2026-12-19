#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace lion::server {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

struct JsonValue {
    using Storage = std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t, double,
                                 std::string, JsonArray, JsonObject>;

    Storage value;

    JsonValue() : value(nullptr) {}
    JsonValue(std::nullptr_t) : value(nullptr) {}
    JsonValue(bool input) : value(input) {}
    JsonValue(std::int64_t input) : value(input) {}
    JsonValue(int input) : value(static_cast<std::int64_t>(input)) {}
    JsonValue(unsigned int input) : value(static_cast<std::uint64_t>(input)) {}
    JsonValue(std::uint64_t input) : value(input) {}
    JsonValue(double input) : value(input) {}
    JsonValue(float input) : value(static_cast<double>(input)) {}
    JsonValue(std::string input) : value(std::move(input)) {}
    JsonValue(std::string_view input) : value(std::string(input)) {}
    JsonValue(const char* input) : value(std::string(input)) {}
    JsonValue(JsonArray input) : value(std::move(input)) {}
    JsonValue(JsonObject input) : value(std::move(input)) {}

    [[nodiscard]] bool is_null() const noexcept;
    [[nodiscard]] bool is_bool() const noexcept;
    [[nodiscard]] bool is_int64() const noexcept;
    [[nodiscard]] bool is_uint64() const noexcept;
    [[nodiscard]] bool is_number() const noexcept;
    [[nodiscard]] bool is_string() const noexcept;
    [[nodiscard]] bool is_array() const noexcept;
    [[nodiscard]] bool is_object() const noexcept;

    [[nodiscard]] bool bool_value() const;
    [[nodiscard]] std::int64_t int64_value() const;
    [[nodiscard]] std::uint64_t uint64_value() const;
    [[nodiscard]] double number_value() const;
    [[nodiscard]] const std::string& string_value() const;
    [[nodiscard]] const JsonArray& array_value() const;
    [[nodiscard]] const JsonObject& object_value() const;

    [[nodiscard]] const JsonValue* find(std::string_view key) const;
    [[nodiscard]] std::string dump() const;
};

class JsonParseError : public std::runtime_error {
public:
    JsonParseError(std::string message, std::size_t offset);

    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }

private:
    std::size_t offset_;
};

[[nodiscard]] JsonValue parse_json(std::string_view input);
[[nodiscard]] std::string dump_json(const JsonValue& value);

} // namespace lion::server
