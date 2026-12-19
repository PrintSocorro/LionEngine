#include "lion/server/api.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lion::server {
namespace {

constexpr std::size_t kMaxMessages = 256;
constexpr std::size_t kMaxPromptBytes = 65536;
constexpr std::size_t kMaxTokens = 4096;

class ApiFailure final : public std::runtime_error {
public:
    ApiFailure(int status, std::string message, std::string type, std::string param = {},
               std::string code = {})
        : std::runtime_error(std::move(message)), status_(status), type_(std::move(type)),
          param_(std::move(param)), code_(std::move(code)) {}

    [[nodiscard]] int status() const noexcept { return status_; }
    [[nodiscard]] const std::string& type() const noexcept { return type_; }
    [[nodiscard]] const std::string& param() const noexcept { return param_; }
    [[nodiscard]] const std::string& code() const noexcept { return code_; }

private:
    int status_;
    std::string type_;
    std::string param_;
    std::string code_;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

struct ParsedChatRequest {
    std::string model;
    bool stream = false;
    bool include_usage = false;
    std::size_t max_tokens = 128;
    double temperature = 0.0;
    double top_p = 1.0;
    std::uint64_t seed = 0;
    std::string prompt;
    std::string request_id;
};

JsonValue error_body(std::string message, std::string type, std::string param = {},
                     std::string code = {}) {
    JsonObject error;
    error.emplace("message", JsonValue(std::move(message)));
    error.emplace("type", JsonValue(std::move(type)));
    error.emplace("param", param.empty() ? JsonValue(nullptr) : JsonValue(std::move(param)));
    error.emplace("code", code.empty() ? JsonValue(nullptr) : JsonValue(std::move(code)));
    JsonObject body;
    body.emplace("error", JsonValue(std::move(error)));
    return JsonValue(std::move(body));
}

bool send_failure(ResponseWriter& writer, const ApiFailure& failure) {
    return writer.send_json(failure.status(),
                             error_body(failure.what(), failure.type(), failure.param(), failure.code()));
}

bool valid_request_id(std::string_view value) {
    if (value.empty() || value.size() > 128) return false;
    for (const char current : value) {
        const auto byte = static_cast<unsigned char>(current);
        const bool alpha = (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z');
        const bool digit = byte >= '0' && byte <= '9';
        if (!alpha && !digit && current != '-' && current != '_' && current != '.' && current != ':') {
            return false;
        }
    }
    return true;
}

bool contains_reserved_token(std::string_view content, bool assistant_message) {
    static constexpr std::array<std::string_view, 3> structural = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    };
    if (std::any_of(structural.begin(), structural.end(), [content](std::string_view token) {
            return content.find(token) != std::string_view::npos;
        })) {
        return true;
    }
    if (assistant_message) return false;

    static constexpr std::array<std::string_view, 26> reserved = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
        "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
        "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
        "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "<think>", "</think>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>",
    };
    return std::any_of(reserved.begin(), reserved.end(), [content](std::string_view token) {
        return content.find(token) != std::string_view::npos;
    });
}

void reject_unsupported(const JsonValue& root, std::string_view field) {
    if (root.find(field) != nullptr) {
        throw ApiFailure(400, "Field is not supported by the local API", "invalid_request_error",
                         std::string(field), "unsupported_parameter");
    }
}

std::uint64_t read_unsigned(const JsonValue& value, std::string_view field) {
    if (value.is_uint64()) return value.uint64_value();
    if (value.is_int64() && value.int64_value() >= 0) {
        return static_cast<std::uint64_t>(value.int64_value());
    }
    throw ApiFailure(400, "Field must be a non-negative integer", "invalid_request_error",
                     std::string(field), "invalid_integer");
}

double read_number(const JsonValue& value, std::string_view field) {
    if (!value.is_number()) {
        throw ApiFailure(400, "Field must be a number", "invalid_request_error",
                         std::string(field), "invalid_number");
    }
    const double number = value.number_value();
    if (!std::isfinite(number)) {
        throw ApiFailure(400, "Field must be finite", "invalid_request_error",
                         std::string(field), "invalid_number");
    }
    return number;
}

std::string build_prompt(const std::vector<ChatMessage>& messages) {
    std::string prompt;
    for (const auto& message : messages) {
        prompt += "<|im_start|>";
        prompt += message.role;
        prompt += "\n";
        prompt += message.content;
        prompt += "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    return prompt;
}

ParsedChatRequest parse_chat_request(const JsonValue& root, const std::string& configured_model) {
    if (!root.is_object()) {
        throw ApiFailure(400, "Request body must be a JSON object", "invalid_request_error",
                         "body", "invalid_object");
    }

    ParsedChatRequest parsed;
    parsed.model = configured_model;
    if (const auto* model = root.find("model"); model != nullptr) {
        if (!model->is_string()) {
            throw ApiFailure(400, "Field must be a string", "invalid_request_error", "model",
                             "invalid_type");
        }
        parsed.model = model->string_value();
    }
    if (parsed.model != configured_model) {
        throw ApiFailure(404, "The requested model is not loaded", "invalid_request_error", "model",
                         "model_not_found");
    }

    const auto* messages_value = root.find("messages");
    if (messages_value == nullptr || !messages_value->is_array()) {
        throw ApiFailure(400, "Field must be an array", "invalid_request_error", "messages",
                         "invalid_type");
    }
    const auto& messages = messages_value->array_value();
    if (messages.empty() || messages.size() > kMaxMessages) {
        throw ApiFailure(400, "Field must contain between 1 and 256 messages", "invalid_request_error",
                         "messages", "invalid_size");
    }

    std::vector<ChatMessage> parsed_messages;
    parsed_messages.reserve(messages.size());
    for (const auto& message : messages) {
        if (!message.is_object()) {
            throw ApiFailure(400, "Each message must be an object", "invalid_request_error",
                             "messages", "invalid_message");
        }
        const auto* role = message.find("role");
        const auto* content = message.find("content");
        if (role == nullptr || !role->is_string() || content == nullptr || !content->is_string()) {
            throw ApiFailure(400, "Each message needs string role and content fields",
                             "invalid_request_error", "messages", "invalid_message");
        }
        const auto& role_text = role->string_value();
        if (role_text != "system" && role_text != "developer" && role_text != "user" &&
            role_text != "assistant" && role_text != "tool") {
            throw ApiFailure(400, "Message role is not supported", "invalid_request_error",
                             "messages", "invalid_role");
        }
        const auto& content_text = content->string_value();
        if (contains_reserved_token(content_text, role_text == "assistant")) {
            throw ApiFailure(400, "Message content contains a reserved model control token",
                             "invalid_request_error", "messages", "reserved_token");
        }
        parsed_messages.push_back({role_text, content_text});
    }
    parsed.prompt = build_prompt(parsed_messages);
    if (parsed.prompt.empty() || parsed.prompt.size() > kMaxPromptBytes) {
        throw ApiFailure(400, "Prompt must contain between 1 and 65536 UTF-8 bytes",
                         "invalid_request_error", "messages", "prompt_too_large");
    }

    if (const auto* stream = root.find("stream"); stream != nullptr) {
        if (!stream->is_bool()) {
            throw ApiFailure(400, "Field must be a boolean", "invalid_request_error", "stream",
                             "invalid_type");
        }
        parsed.stream = stream->bool_value();
    }
    if (const auto* options = root.find("stream_options"); options != nullptr) {
        if (!options->is_object()) {
            throw ApiFailure(400, "Field must be an object", "invalid_request_error",
                             "stream_options", "invalid_type");
        }
        if (const auto* include_usage = options->find("include_usage"); include_usage != nullptr) {
            if (!include_usage->is_bool()) {
                throw ApiFailure(400, "Field must be a boolean", "invalid_request_error",
                                 "stream_options.include_usage", "invalid_type");
            }
            parsed.include_usage = include_usage->bool_value();
        }
    }

    const JsonValue* max_tokens = root.find("max_tokens");
    const JsonValue* max_completion_tokens = root.find("max_completion_tokens");
    if (max_tokens != nullptr && max_completion_tokens != nullptr) {
        throw ApiFailure(400, "Use only one token limit field", "invalid_request_error",
                         "max_tokens", "ambiguous_parameter");
    }
    const JsonValue* selected_token_limit = max_tokens != nullptr ? max_tokens : max_completion_tokens;
    if (selected_token_limit != nullptr) {
        const auto field = max_tokens != nullptr ? "max_tokens" : "max_completion_tokens";
        const auto count = read_unsigned(*selected_token_limit, field);
        if (count == 0 || count > kMaxTokens) {
            throw ApiFailure(400, "Field must be between 1 and 4096", "invalid_request_error", field,
                             "invalid_size");
        }
        parsed.max_tokens = static_cast<std::size_t>(count);
    }

    if (const auto* temperature = root.find("temperature"); temperature != nullptr) {
        parsed.temperature = read_number(*temperature, "temperature");
        if (parsed.temperature < 0.0 || parsed.temperature > 2.0) {
            throw ApiFailure(400, "Field must be between 0 and 2", "invalid_request_error",
                             "temperature", "invalid_range");
        }
    }
    if (const auto* top_p = root.find("top_p"); top_p != nullptr) {
        parsed.top_p = read_number(*top_p, "top_p");
        if (parsed.top_p <= 0.0 || parsed.top_p > 1.0) {
            throw ApiFailure(400, "Field must be greater than 0 and at most 1",
                             "invalid_request_error", "top_p", "invalid_range");
        }
    }
    if (const auto* seed = root.find("seed"); seed != nullptr) {
        parsed.seed = read_unsigned(*seed, "seed");
    }
    if (const auto* count = root.find("n"); count != nullptr) {
        if (read_unsigned(*count, "n") != 1) {
            throw ApiFailure(400, "Only one completion is supported", "invalid_request_error", "n",
                             "unsupported_value");
        }
    }
    if (const auto* tools = root.find("tools"); tools != nullptr &&
        !(tools->is_array() && tools->array_value().empty())) {
        throw ApiFailure(400, "Tool calling is not supported by the local API", "invalid_request_error",
                         "tools", "unsupported_parameter");
    }
    if (const auto* functions = root.find("functions"); functions != nullptr &&
        !(functions->is_array() && functions->array_value().empty())) {
        throw ApiFailure(400, "Function calling is not supported by the local API",
                         "invalid_request_error", "functions", "unsupported_parameter");
    }
    if (const auto* tool_choice = root.find("tool_choice"); tool_choice != nullptr &&
        !(tool_choice->is_string() && tool_choice->string_value() == "none")) {
        throw ApiFailure(400, "Tool choice is not supported by the local API", "invalid_request_error",
                         "tool_choice", "unsupported_parameter");
    }
    reject_unsupported(root, "function_call");
    reject_unsupported(root, "response_format");
    reject_unsupported(root, "prediction");
    reject_unsupported(root, "logprobs");
    reject_unsupported(root, "top_logprobs");
    reject_unsupported(root, "logit_bias");
    reject_unsupported(root, "frequency_penalty");
    reject_unsupported(root, "presence_penalty");
    reject_unsupported(root, "parallel_tool_calls");
    reject_unsupported(root, "reasoning_effort");
    reject_unsupported(root, "verbosity");
    if (root.find("stop") != nullptr) {
        throw ApiFailure(400, "Stop sequences are not supported yet", "invalid_request_error", "stop",
                         "unsupported_parameter");
    }
    if (const auto* request_id = root.find("request_id"); request_id != nullptr) {
        if (!request_id->is_string() || !valid_request_id(request_id->string_value())) {
            throw ApiFailure(400, "Field must be a valid request identifier", "invalid_request_error",
                             "request_id", "invalid_request_id");
        }
        parsed.request_id = request_id->string_value();
    }
    return parsed;
}

std::int64_t unix_time() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string finish_reason(FinishReason reason) {
    switch (reason) {
    case FinishReason::length: return "length";
    case FinishReason::eos: return "stop";
    case FinishReason::cancelled: return "stop";
    }
    return "stop";
}

JsonValue usage_object(const GenerationResult& result) {
    JsonObject usage;
    usage.emplace("prompt_tokens", JsonValue(static_cast<std::int64_t>(result.prompt_tokens)));
    usage.emplace("completion_tokens", JsonValue(static_cast<std::int64_t>(result.generated_tokens)));
    usage.emplace("total_tokens",
                  JsonValue(static_cast<std::int64_t>(result.prompt_tokens + result.generated_tokens)));
    return JsonValue(std::move(usage));
}

JsonValue stream_chunk(const std::string& id, const std::string& model, std::int64_t created,
                       const std::string* content, const std::string* role,
                       bool include_usage = false, const std::string* final_reason = nullptr,
                       const GenerationResult* usage = nullptr) {
    JsonObject delta;
    if (role != nullptr) delta.emplace("role", JsonValue(*role));
    if (content != nullptr) delta.emplace("content", JsonValue(*content));

    JsonObject choice;
    choice.emplace("index", JsonValue(0));
    choice.emplace("delta", JsonValue(std::move(delta)));
    choice.emplace("finish_reason",
                   final_reason == nullptr ? JsonValue(nullptr) : JsonValue(*final_reason));

    JsonArray choices;
    choices.emplace_back(JsonValue(std::move(choice)));
    JsonObject root;
    root.emplace("id", JsonValue(id));
    root.emplace("object", JsonValue("chat.completion.chunk"));
    root.emplace("created", JsonValue(created));
    root.emplace("model", JsonValue(model));
    root.emplace("choices", JsonValue(std::move(choices)));
    if (usage != nullptr) {
        root.emplace("usage", usage_object(*usage));
    } else if (include_usage) {
        root.emplace("usage", JsonValue(nullptr));
    }
    return JsonValue(std::move(root));
}

JsonValue stream_usage_chunk(const std::string& id, const std::string& model, std::int64_t created,
                             const GenerationResult& usage) {
    JsonObject root;
    root.emplace("id", JsonValue(id));
    root.emplace("object", JsonValue("chat.completion.chunk"));
    root.emplace("created", JsonValue(created));
    root.emplace("model", JsonValue(model));
    root.emplace("choices", JsonValue(JsonArray{}));
    root.emplace("usage", usage_object(usage));
    return JsonValue(std::move(root));
}

JsonValue completion_body(const std::string& id, const std::string& model, std::int64_t created,
                          const std::string& content, const GenerationResult& result) {
    JsonObject message;
    message.emplace("role", JsonValue("assistant"));
    message.emplace("content", JsonValue(content));

    JsonObject choice;
    choice.emplace("index", JsonValue(0));
    choice.emplace("message", JsonValue(std::move(message)));
    choice.emplace("finish_reason", JsonValue(finish_reason(result.reason)));

    JsonArray choices;
    choices.emplace_back(JsonValue(std::move(choice)));
    JsonObject root;
    root.emplace("id", JsonValue(id));
    root.emplace("object", JsonValue("chat.completion"));
    root.emplace("created", JsonValue(created));
    root.emplace("model", JsonValue(model));
    root.emplace("choices", JsonValue(std::move(choices)));
    root.emplace("usage", usage_object(result));
    return JsonValue(std::move(root));
}

std::string make_request_id() {
    static std::atomic<std::uint64_t> sequence{0};
    const auto tick = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto count = sequence.fetch_add(1, std::memory_order_relaxed);
    constexpr char hex[] = "0123456789abcdef";
    std::string id = "chatcmpl-";
    for (int shift = 60; shift >= 0; shift -= 4) id.push_back(hex[(tick >> shift) & 0x0f]);
    id.push_back('-');
    for (int shift = 60; shift >= 0; shift -= 4) id.push_back(hex[(count >> shift) & 0x0f]);
    return id;
}

enum class StreamEventKind { token, final_result, error, done };

struct StreamEvent {
    StreamEventKind kind = StreamEventKind::token;
    std::string text;
    GenerationResult result;
};

class StreamEventQueue final {
public:
    bool push(StreamEvent event) {
        std::lock_guard lock(mutex_);
        if (closed_) return false;
        events_.push_back(std::move(event));
        condition_.notify_one();
        return true;
    }

    void close() {
        std::lock_guard lock(mutex_);
        closed_ = true;
        condition_.notify_all();
    }

    bool closed() const {
        std::lock_guard lock(mutex_);
        return closed_;
    }

    std::optional<StreamEvent> pop_for(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        if (events_.empty() && !closed_) {
            condition_.wait_for(lock, timeout, [this] { return !events_.empty() || closed_; });
        }
        if (events_.empty()) return std::nullopt;
        auto event = std::move(events_.front());
        events_.pop_front();
        return event;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<StreamEvent> events_;
    bool closed_ = false;
};

} // namespace

struct ChatApi::Impl {
    explicit Impl(std::shared_ptr<GenerationService> input_service, std::string input_model_id)
        : service(std::move(input_service)), model_id(std::move(input_model_id)) {
        if (!service) throw std::invalid_argument("Generation service is required");
        if (model_id.empty()) throw std::invalid_argument("Model id is required");
    }

    std::string register_request(const std::shared_ptr<std::stop_source>& source,
                                 const std::string& requested_id) {
        std::lock_guard lock(requests_mutex);
        const auto id = requested_id.empty() ? make_request_id() : requested_id;
        if (!requests.emplace(id, source).second) {
            throw ApiFailure(409, "Request identifier is already active", "invalid_request_error",
                             "request_id", "request_id_in_use");
        }
        return id;
    }

    void unregister_request(const std::string& id) {
        std::lock_guard lock(requests_mutex);
        requests.erase(id);
    }

    bool cancel_request(const std::string& id) {
        std::shared_ptr<std::stop_source> source;
        {
            std::lock_guard lock(requests_mutex);
            const auto found = requests.find(id);
            if (found == requests.end()) return false;
            source = found->second;
        }
        source->request_stop();
        return true;
    }

    std::shared_ptr<GenerationService> service;
    std::string model_id;
    std::mutex requests_mutex;
    std::unordered_map<std::string, std::shared_ptr<std::stop_source>> requests;
};

ChatApi::ChatApi(std::shared_ptr<GenerationService> service, std::string model_id)
    : impl_(std::make_unique<Impl>(std::move(service), std::move(model_id))) {}

ChatApi::~ChatApi() = default;

void ChatApi::handle_models(ResponseWriter& writer) const {
    JsonObject model;
    model.emplace("id", JsonValue(impl_->model_id));
    model.emplace("object", JsonValue("model"));
    model.emplace("created", JsonValue(0));
    model.emplace("owned_by", JsonValue("local"));

    JsonArray data;
    data.emplace_back(JsonValue(std::move(model)));
    JsonObject body;
    body.emplace("object", JsonValue("list"));
    body.emplace("data", JsonValue(std::move(data)));
    (void)writer.send_json(200, JsonValue(std::move(body)));
}

void ChatApi::handle_cancel(const HttpRequest& request, ResponseWriter& writer) {
    try {
        const auto root = parse_json(request.body);
        if (!root.is_object()) {
            throw ApiFailure(400, "Request body must be a JSON object", "invalid_request_error",
                             "body", "invalid_object");
        }
        const auto* id = root.find("request_id");
        if (id == nullptr || !id->is_string() || !valid_request_id(id->string_value())) {
            throw ApiFailure(400, "Field must be a valid request identifier", "invalid_request_error",
                             "request_id", "invalid_request_id");
        }
        const bool cancelled = impl_->cancel_request(id->string_value());
        JsonObject body;
        body.emplace("request_id", JsonValue(id->string_value()));
        body.emplace("cancelled", JsonValue(cancelled));
        (void)writer.send_json(cancelled ? 200 : 404, JsonValue(std::move(body)));
    } catch (const JsonParseError&) {
        send_failure(writer,
                     ApiFailure(400, "Request body is not valid JSON", "invalid_request_error",
                                "body", "invalid_json"));
    } catch (const ApiFailure& failure) {
        send_failure(writer, failure);
    }
}

void ChatApi::handle_chat(const HttpRequest& request, ResponseWriter& writer) {
    ParsedChatRequest parsed;
    try {
        parsed = parse_chat_request(parse_json(request.body), impl_->model_id);
    } catch (const JsonParseError&) {
        send_failure(writer,
                     ApiFailure(400, "Request body is not valid JSON", "invalid_request_error",
                                "body", "invalid_json"));
        return;
    } catch (const ApiFailure& failure) {
        send_failure(writer, failure);
        return;
    }

    if (const auto header = request.headers.find("x-request-id"); header != request.headers.end()) {
        if (!valid_request_id(header->second)) {
            send_failure(writer,
                         ApiFailure(400, "Header must contain a valid request identifier",
                                    "invalid_request_error", "X-Request-ID", "invalid_request_id"));
            return;
        }
        if (!parsed.request_id.empty() && parsed.request_id != header->second) {
            send_failure(writer,
                         ApiFailure(400, "Request identifier fields do not match", "invalid_request_error",
                                    "X-Request-ID", "request_id_mismatch"));
            return;
        }
        parsed.request_id = header->second;
    }

    auto stop_source = std::make_shared<std::stop_source>();
    std::string request_id;
    try {
        request_id = impl_->register_request(stop_source, parsed.request_id);
    } catch (const ApiFailure& failure) {
        send_failure(writer, failure);
        return;
    }
    const auto created = unix_time();

    GenerationRequest generation_request;
    generation_request.prompt = parsed.prompt;
    generation_request.max_tokens = parsed.max_tokens;
    generation_request.temperature = parsed.temperature;
    generation_request.top_p = parsed.top_p;
    generation_request.seed = parsed.seed;

    if (parsed.stream) {
        if (!writer.begin_sse()) {
            impl_->unregister_request(request_id);
            return;
        }

        StreamEventQueue queue;
        std::atomic<bool> writer_alive{true};
        std::thread writer_thread([&] {
            const std::string role = "assistant";
            if (!writer.write_event(stream_chunk(request_id, impl_->model_id, created, nullptr, &role,
                                                parsed.include_usage)
                                         .dump())) {
                stop_source->request_stop();
                writer_alive.store(false, std::memory_order_release);
                queue.close();
                return;
            }

            auto next_heartbeat = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (true) {
                auto event = queue.pop_for(std::chrono::milliseconds(20));
                if (!event) {
                    if (queue.closed()) break;
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= next_heartbeat) {
                        if (!writer.write_comment("keep-alive")) {
                            stop_source->request_stop();
                            break;
                        }
                        next_heartbeat = now + std::chrono::seconds(1);
                    }
                    if (!writer.client_connected()) {
                        stop_source->request_stop();
                        break;
                    }
                    continue;
                }

                bool sent = true;
                if (event->kind == StreamEventKind::token) {
                    sent = writer.write_event(stream_chunk(request_id, impl_->model_id, created,
                                                           &event->text, nullptr,
                                                           parsed.include_usage)
                                                 .dump());
                } else if (event->kind == StreamEventKind::final_result) {
                    const auto reason = finish_reason(event->result.reason);
                    sent = writer.write_event(
                        stream_chunk(request_id, impl_->model_id, created, nullptr, nullptr,
                                     parsed.include_usage, &reason,
                                     parsed.include_usage ? nullptr : &event->result)
                            .dump());
                    if (sent && parsed.include_usage) {
                        sent = writer.write_event(
                            stream_usage_chunk(request_id, impl_->model_id, created, event->result)
                                .dump());
                    }
                } else if (event->kind == StreamEventKind::error) {
                    sent = writer.write_event(event->text);
                } else if (event->kind == StreamEventKind::done) {
                    (void)writer.write_event("[DONE]");
                    break;
                }
                if (!sent) {
                    stop_source->request_stop();
                    break;
                }
            }
            writer_alive.store(false, std::memory_order_release);
            queue.close();
        });

        GenerationResult result;
        bool generation_failed = false;
        std::string failure_payload;
        try {
            result = impl_->service->generate(
                generation_request, stop_source->get_token(), [&](const GenerationToken& token) {
                    if (!token.text.empty() && writer_alive.load(std::memory_order_acquire)) {
                        StreamEvent event;
                        event.kind = StreamEventKind::token;
                        event.text = token.text;
                        queue.push(std::move(event));
                    }
                });
        } catch (const std::length_error&) {
            generation_failed = true;
            failure_payload = error_body("Prompt and generation exceed the model context",
                                         "invalid_request_error", "", "context_length_exceeded")
                                  .dump();
        } catch (const std::invalid_argument&) {
            generation_failed = true;
            failure_payload = error_body("Generation parameters are invalid", "invalid_request_error",
                                         "", "invalid_generation_parameters")
                                  .dump();
        } catch (const std::exception&) {
            generation_failed = true;
            failure_payload = error_body("Generation failed", "server_error", "", "generation_failed")
                                  .dump();
        }
        if (generation_failed && writer_alive.load(std::memory_order_acquire)) {
            StreamEvent event;
            event.kind = StreamEventKind::error;
            event.text = std::move(failure_payload);
            queue.push(std::move(event));
            StreamEvent done;
            done.kind = StreamEventKind::done;
            queue.push(std::move(done));
        }

        if (!generation_failed && writer_alive.load(std::memory_order_acquire)) {
            StreamEvent final_event;
            final_event.kind = StreamEventKind::final_result;
            final_event.result = result;
            queue.push(std::move(final_event));
            StreamEvent done;
            done.kind = StreamEventKind::done;
            queue.push(std::move(done));
        }
        queue.close();
        writer_thread.join();
        impl_->unregister_request(request_id);
        return;
    }

    std::string content;
    std::atomic<bool> generation_done{false};
    std::thread monitor([&] {
        while (!generation_done.load(std::memory_order_acquire)) {
            if (!writer.client_connected()) {
                stop_source->request_stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });

    GenerationResult result;
    try {
        result = impl_->service->generate(
            generation_request, stop_source->get_token(), [&](const GenerationToken& token) {
                content += token.text;
            });
    } catch (const std::length_error&) {
        generation_done.store(true, std::memory_order_release);
        monitor.join();
        impl_->unregister_request(request_id);
        send_failure(writer,
                     ApiFailure(400, "Prompt and generation exceed the model context",
                                "invalid_request_error", "", "context_length_exceeded"));
        return;
    } catch (const std::invalid_argument&) {
        generation_done.store(true, std::memory_order_release);
        monitor.join();
        impl_->unregister_request(request_id);
        send_failure(writer,
                     ApiFailure(400, "Generation parameters are invalid", "invalid_request_error", "",
                                "invalid_generation_parameters"));
        return;
    } catch (const std::exception&) {
        generation_done.store(true, std::memory_order_release);
        monitor.join();
        impl_->unregister_request(request_id);
        send_failure(writer,
                     ApiFailure(500, "Generation failed", "server_error", "", "generation_failed"));
        return;
    }

    generation_done.store(true, std::memory_order_release);
    monitor.join();
    impl_->unregister_request(request_id);
    if (!writer.client_connected()) return;
    (void)writer.send_json(200, completion_body(request_id, impl_->model_id, created, content, result));
}

} // namespace lion::server
