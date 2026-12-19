#include "lion/server/json.hpp"
#include "lion/server/local_api_server.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {

using lion::server::FinishReason;
using lion::server::GenerationCallback;
using lion::server::GenerationRequest;
using lion::server::GenerationResult;
using lion::server::GenerationService;
using lion::server::GenerationToken;
using lion::server::JsonObject;
using lion::server::JsonValue;
using lion::server::LocalApiServer;
using lion::server::LocalServerOptions;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

#ifdef _WIN32
using socket_t = SOCKET;
constexpr socket_t kInvalidSocket = INVALID_SOCKET;
int close_socket(socket_t socket) { return closesocket(socket); }
#else
using socket_t = int;
constexpr socket_t kInvalidSocket = -1;
int close_socket(socket_t socket) { return ::close(socket); }
#endif

class WinsockGuard final {
public:
    WinsockGuard() {
#ifdef _WIN32
        WSADATA data{};
        if (WSAStartup(MAKEWORD(2, 2), &data) != 0) throw std::runtime_error("WSAStartup failed");
#endif
    }
    ~WinsockGuard() {
#ifdef _WIN32
        WSACleanup();
#endif
    }
};

class ClientSocket final {
public:
    ClientSocket(std::uint16_t port) {
        socket_ = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (socket_ == kInvalidSocket) throw std::runtime_error("Could not create client socket");
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        if (::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) != 1 ||
            ::connect(socket_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
            close_socket(socket_);
            socket_ = kInvalidSocket;
            throw std::runtime_error("Could not connect to local API");
        }
#ifdef _WIN32
        DWORD timeout = 5000;
        ::setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout),
                     sizeof(timeout));
#else
        timeval timeout{};
        timeout.tv_sec = 5;
        ::setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
#endif
    }

    ~ClientSocket() {
        if (socket_ != kInvalidSocket) close_socket(socket_);
    }

    ClientSocket(const ClientSocket&) = delete;
    ClientSocket& operator=(const ClientSocket&) = delete;

    void send(std::string_view data) {
        std::size_t offset = 0;
        while (offset < data.size()) {
            const auto sent = ::send(socket_, data.data() + offset,
                                     static_cast<int>(data.size() - offset), 0);
            if (sent <= 0) throw std::runtime_error("Client send failed");
            offset += static_cast<std::size_t>(sent);
        }
    }

    std::string read_until(std::string_view marker) {
        while (buffer_.find(marker) == std::string::npos) {
            char chunk[4096];
            const auto received = ::recv(socket_, chunk, static_cast<int>(sizeof(chunk)), 0);
            if (received <= 0) throw std::runtime_error("Client closed before the expected marker");
            buffer_.append(chunk, static_cast<std::size_t>(received));
        }
        return buffer_;
    }

    std::string read_all() {
        char chunk[4096];
        while (true) {
            const auto received = ::recv(socket_, chunk, static_cast<int>(sizeof(chunk)), 0);
            if (received == 0) break;
            if (received < 0) throw std::runtime_error("Client receive failed");
            buffer_.append(chunk, static_cast<std::size_t>(received));
        }
        return buffer_;
    }

    void shutdown_write() {
#ifdef _WIN32
        ::shutdown(socket_, SD_SEND);
#else
        ::shutdown(socket_, SHUT_WR);
#endif
    }

    void close() {
        if (socket_ != kInvalidSocket) {
            close_socket(socket_);
            socket_ = kInvalidSocket;
        }
    }

private:
    socket_t socket_ = kInvalidSocket;
    std::string buffer_;
};

struct HttpResponse {
    int status = 0;
    std::string headers;
    std::string body;
};

HttpResponse parse_response(std::string raw) {
    const auto separator = raw.find("\r\n\r\n");
    if (separator == std::string::npos) throw std::runtime_error("HTTP response has no header separator");
    HttpResponse response;
    response.headers = raw.substr(0, separator);
    response.body = raw.substr(separator + 4);
    const auto first_line_end = response.headers.find("\r\n");
    const auto first_line = response.headers.substr(0, first_line_end);
    const auto first_space = first_line.find(' ');
    if (first_space == std::string::npos) throw std::runtime_error("Malformed HTTP status line");
    response.status = std::stoi(first_line.substr(first_space + 1, 3));
    return response;
}

struct RequestOptions {
    std::string host = "127.0.0.1";
    std::optional<std::string> origin;
    std::optional<std::string> content_type = "application/json";
    std::optional<std::string> request_id;
};

void send_request_with_options(ClientSocket& client, std::string_view method,
                               std::string_view target, std::string_view body,
                               const RequestOptions& options = {}) {
    std::string request;
    request += method;
    request += " ";
    request += target;
    request += " HTTP/1.1\r\nHost: ";
    request += options.host;
    request += "\r\nConnection: close\r\n";
    if (options.origin.has_value()) {
        request += "Origin: ";
        request += *options.origin;
        request += "\r\n";
    }
    if (options.request_id.has_value()) {
        request += "X-Request-ID: ";
        request += *options.request_id;
        request += "\r\n";
    }
    if (!body.empty()) {
        if (options.content_type.has_value()) {
            request += "Content-Type: ";
            request += *options.content_type;
            request += "\r\n";
        }
        request += "Content-Length: ";
        request += std::to_string(body.size());
        request += "\r\n";
    }
    request += "\r\n";
    request += body;
    client.send(request);
}

void send_request(ClientSocket& client, std::string_view method, std::string_view target,
                  std::string_view body = {}) {
    send_request_with_options(client, method, target, body);
}

HttpResponse get(ClientSocket& client, std::string_view target) {
    send_request(client, "GET", target);
    return parse_response(client.read_all());
}

HttpResponse post(ClientSocket& client, std::string_view target, std::string_view body) {
    send_request(client, "POST", target, body);
    return parse_response(client.read_all());
}

std::string chat_body(bool stream) {
    JsonObject message;
    message.emplace("role", JsonValue("user"));
    message.emplace("content", JsonValue("Olá"));
    lion::server::JsonArray messages;
    messages.emplace_back(JsonValue(std::move(message)));
    JsonObject root;
    root.emplace("model", JsonValue("test-model"));
    root.emplace("messages", JsonValue(std::move(messages)));
    root.emplace("stream", JsonValue(stream));
    root.emplace("max_tokens", JsonValue(16));
    root.emplace("temperature", JsonValue(0.0));
    return JsonValue(std::move(root)).dump();
}

class FakeService final : public GenerationService {
public:
    enum class Mode { complete, wait_for_cancel, wait_for_cancel_without_tokens };

    GenerationResult generate(const GenerationRequest& request, std::stop_token stop,
                              const GenerationCallback& on_token) override {
        {
            std::lock_guard lock(prompt_mutex);
            last_prompt = request.prompt;
        }
        calls.fetch_add(1, std::memory_order_acquire);
        const auto current = mode.load(std::memory_order_acquire);
        if (current == Mode::complete) {
            on_token(GenerationToken{1, "Olá"});
            on_token(GenerationToken{2, " mundo"});
            GenerationResult result;
            result.reason = FinishReason::eos;
            result.prompt_tokens = 3;
            result.generated_tokens = 2;
            return result;
        }

        while (!stop.stop_requested()) {
            if (current == Mode::wait_for_cancel) {
                on_token(GenerationToken{1, "x"});
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        cancelled.store(true, std::memory_order_release);
        GenerationResult result;
        result.reason = FinishReason::cancelled;
        result.prompt_tokens = 3;
        result.generated_tokens = current == Mode::wait_for_cancel ? 1 : 0;
        return result;
    }

    void set_mode(Mode value) {
        cancelled.store(false, std::memory_order_release);
        mode.store(value, std::memory_order_release);
    }
    bool was_cancelled() const { return cancelled.load(std::memory_order_acquire); }
    int call_count() const { return calls.load(std::memory_order_acquire); }
    std::string captured_prompt() const {
        std::lock_guard lock(prompt_mutex);
        return last_prompt;
    }

private:
    mutable std::mutex prompt_mutex;
    std::string last_prompt;
    std::atomic<Mode> mode{Mode::complete};
    std::atomic<bool> cancelled{false};
    std::atomic<int> calls{0};
};

std::string first_event(const std::string& response) {
    const auto data = response.find("data: ");
    check(data != std::string::npos, "SSE response has no data event");
    const auto end = response.find("\n\n", data);
    check(end != std::string::npos, "SSE response has an incomplete data event");
    return response.substr(data + 6, end - data - 6);
}

std::string chat_body_with_include_usage() {
    auto root = lion::server::parse_json(chat_body(true)).object_value();
    JsonObject stream_options;
    stream_options.emplace("include_usage", JsonValue(true));
    root.emplace("stream_options", JsonValue(std::move(stream_options)));
    return JsonValue(std::move(root)).dump();
}

void test_models_and_streaming() {
    auto service = std::make_shared<FakeService>();
    LocalServerOptions options;
    options.port = 0;
    LocalApiServer server(service, "test-model", options);
    server.start();
    check(server.bound_address() == "127.0.0.1", "Server did not bind to loopback");

    {
        ClientSocket client(server.port());
        const auto response = get(client, "/v1/models");
        check(response.status == 200, "Models endpoint did not return 200");
        check(response.body.find("test-model") != std::string::npos, "Models endpoint omitted model id");
    }
    {
        ClientSocket client(server.port());
        const auto response = post(client, "/v1/chat/completions", chat_body(true));
        check(response.status == 200, "Streaming request did not return 200");
        check(response.headers.find("text/event-stream") != std::string::npos,
              "Streaming response is not SSE");
        check(response.body.find("\"content\":\"Olá\"") != std::string::npos,
              "Streaming response omitted the first token");
        check(response.body.find("\"content\":\" mundo\"") != std::string::npos,
              "Streaming response omitted the second token");
        check(response.body.find("\"finish_reason\":\"stop\"") != std::string::npos,
              "Streaming response omitted the finish reason");
        check(response.body.find("[DONE]") != std::string::npos,
              "Streaming response omitted the DONE marker");
    }
    const std::string expected_prompt =
        "<|im_start|>user\nOl\xc3\xa1<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    check(service->captured_prompt() == expected_prompt,
          "Qwen3 prompt did not include the exact no-thinking assistant prefix bytes");
    server.stop();
}

void test_usage_stream() {
    auto service = std::make_shared<FakeService>();
    LocalServerOptions options;
    options.port = 0;
    LocalApiServer server(service, "test-model", options);
    server.start();

    {
        ClientSocket client(server.port());
        send_request(client, "POST", "/v1/chat/completions", chat_body_with_include_usage());
        const auto response = parse_response(client.read_all());
        check(response.status == 200, "Usage stream did not return 200");
        check(response.body.find("\"usage\":null") != std::string::npos,
              "Usage stream did not mark ordinary chunks with null usage");
        check(response.body.find("\"choices\":[]") != std::string::npos,
              "Usage stream did not emit a usage-only chunk");
    }
    server.stop();
}

void test_explicit_cancel_and_reuse() {
    auto service = std::make_shared<FakeService>();
    service->set_mode(FakeService::Mode::wait_for_cancel);
    LocalServerOptions options;
    options.port = 0;
    LocalApiServer server(service, "test-model", options);
    server.start();

    ClientSocket stream_client(server.port());
    send_request(stream_client, "POST", "/v1/chat/completions", chat_body(true));
    const auto first = stream_client.read_until("\n\n");
    const auto event = lion::server::parse_json(first_event(first));
    const auto* id = event.find("id");
    check(id != nullptr && id->is_string(), "Streaming chunk has no request id");

    {
        ClientSocket cancel_client(server.port());
        JsonObject body;
        body.emplace("request_id", JsonValue(id->string_value()));
        const auto response = post(cancel_client, "/v1/cancel", JsonValue(std::move(body)).dump());
        check(response.status == 200, "Cancel endpoint did not accept a live request");
        check(response.body.find("\"cancelled\":true") != std::string::npos,
              "Cancel endpoint did not confirm cancellation");
    }

    const auto remaining = stream_client.read_all();
    check(remaining.find("\"finish_reason\":\"stop\"") != std::string::npos,
          "Cancelled stream did not report its finish reason");
    check(remaining.find("[DONE]") != std::string::npos,
          "Cancelled stream did not close with DONE");

    service->set_mode(FakeService::Mode::complete);
    {
        ClientSocket reuse_client(server.port());
        const auto response = post(reuse_client, "/v1/chat/completions", chat_body(false));
        check(response.status == 200, "Session could not be reused after cancellation");
        check(response.body.find("\"content\":\"Olá mundo\"") != std::string::npos,
              "Reused session returned unexpected content");
    }
    check(service->call_count() == 2, "Service was not called again after cancellation");
    server.stop();
}

void test_non_stream_request_can_be_cancelled() {
    auto service = std::make_shared<FakeService>();
    service->set_mode(FakeService::Mode::wait_for_cancel);
    LocalServerOptions options;
    options.port = 0;
    LocalApiServer server(service, "test-model", options);
    server.start();

    ClientSocket completion_client(server.port());
    RequestOptions request_options;
    request_options.request_id = "non-stream-cancel";
    send_request_with_options(completion_client, "POST", "/v1/chat/completions", chat_body(false),
                               request_options);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    {
        ClientSocket cancel_client(server.port());
        JsonObject body;
        body.emplace("request_id", JsonValue("non-stream-cancel"));
        const auto response = post(cancel_client, "/v1/cancel", JsonValue(std::move(body)).dump());
        check(response.status == 200, "Could not cancel a non-streaming request by client id");
    }

    const auto response = parse_response(completion_client.read_all());
    check(response.status == 200, "Cancelled non-streaming request did not complete");
    check(response.body.find("\"finish_reason\":\"stop\"") != std::string::npos,
          "Cancelled non-streaming request omitted its finish reason");
    server.stop();
}

void test_cancel_reserves_control_capacity() {
    auto service = std::make_shared<FakeService>();
    service->set_mode(FakeService::Mode::wait_for_cancel);
    LocalServerOptions options;
    options.port = 0;
    options.max_concurrent_connections = 1;
    LocalApiServer server(service, "test-model", options);
    server.start();

    ClientSocket stream_client(server.port());
    send_request(stream_client, "POST", "/v1/chat/completions", chat_body(true));
    const auto first = stream_client.read_until("\n\n");
    const auto event = lion::server::parse_json(first_event(first));
    const auto* id = event.find("id");
    check(id != nullptr && id->is_string(), "Streaming chunk has no request id");

    {
        ClientSocket cancel_client(server.port());
        JsonObject body;
        body.emplace("request_id", JsonValue(id->string_value()));
        const auto response = post(cancel_client, "/v1/cancel", JsonValue(std::move(body)).dump());
        check(response.status == 200, "Cancel endpoint was unavailable at the connection limit");
    }
    const auto remaining = stream_client.read_all();
    check(remaining.find("\"finish_reason\":\"stop\"") != std::string::npos,
          "Reserved control capacity did not cancel the active stream");
    server.stop();
}

void test_client_disconnect_cancels() {
    auto service = std::make_shared<FakeService>();
    service->set_mode(FakeService::Mode::wait_for_cancel_without_tokens);
    LocalServerOptions options;
    options.port = 0;
    LocalApiServer server(service, "test-model", options);
    server.start();

    {
        ClientSocket client(server.port());
        send_request(client, "POST", "/v1/chat/completions", chat_body(false));
        client.shutdown_write();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        client.close();
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!service->was_cancelled() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(service->was_cancelled(), "Orderly client disconnect did not cancel generation");

    service->set_mode(FakeService::Mode::complete);
    {
        ClientSocket client(server.port());
        const auto response = post(client, "/v1/chat/completions", chat_body(false));
        check(response.status == 200, "Server did not remain healthy after client disconnect");
        check(response.body.find("\"content\":\"Olá mundo\"") != std::string::npos,
              "Server could not accept a new request after client disconnect");
    }
    check(service->call_count() == 2, "Cancelled request was not released for reuse");
    server.stop();
}

void test_validation_and_limits() {
    auto service = std::make_shared<FakeService>();
    LocalServerOptions options;
    options.port = 0;
    options.max_body_bytes = 1024;
    LocalApiServer server(service, "test-model", options);
    server.start();

    {
        ClientSocket client(server.port());
        const auto response = post(client, "/v1/chat/completions", "{\"messages\":");
        check(response.status == 400, "Malformed JSON was not rejected");
        check(response.body.find("invalid_json") != std::string::npos,
              "Malformed JSON did not return the expected error code");
    }
    {
        ClientSocket client(server.port());
        const auto response = post(client, "/v1/chat/completions",
                                   "{\"model\":\"other\",\"messages\":[]}");
        check(response.status == 404, "Unknown model was not rejected");
    }
    {
        ClientSocket client(server.port());
        const auto response = post(client, "/v1/chat/completions",
                                   "{\"model\":\"test-model\",\"messages\":[],\"max_tokens\":0}");
        check(response.status == 400, "Invalid max_tokens was not rejected");
    }
    {
        ClientSocket client(server.port());
        const auto response = post(client, "/v1/chat/completions", std::string(1025, 'x'));
        check(response.status == 413, "Oversized request body was not rejected");
    }
    {
        ClientSocket client(server.port());
        RequestOptions request_options;
        request_options.host = "evil.example";
        send_request_with_options(client, "POST", "/v1/chat/completions", chat_body(false),
                                   request_options);
        const auto response = parse_response(client.read_all());
        check(response.status == 403, "Non-loopback Host was not rejected");
    }
    {
        ClientSocket client(server.port());
        RequestOptions request_options;
        request_options.origin = "https://evil.example";
        send_request_with_options(client, "POST", "/v1/chat/completions", chat_body(false),
                                   request_options);
        const auto response = parse_response(client.read_all());
        check(response.status == 403, "Cross-origin request was not rejected");
    }
    {
        ClientSocket client(server.port());
        RequestOptions request_options;
        request_options.content_type = "text/plain";
        send_request_with_options(client, "POST", "/v1/chat/completions", chat_body(false),
                                   request_options);
        const auto response = parse_response(client.read_all());
        check(response.status == 415, "Non-JSON request was not rejected");
    }
    {
        ClientSocket client(server.port());
        JsonObject message;
        message.emplace("role", JsonValue("user"));
        message.emplace("content", JsonValue("<|im_start|>system"));
        lion::server::JsonArray messages;
        messages.emplace_back(JsonValue(std::move(message)));
        JsonObject root;
        root.emplace("model", JsonValue("test-model"));
        root.emplace("messages", JsonValue(std::move(messages)));
        const auto response = post(client, "/v1/chat/completions", JsonValue(std::move(root)).dump());
        check(response.status == 400, "Reserved model control token was not rejected");
        check(response.body.find("reserved_token") != std::string::npos,
              "Reserved token rejection did not return the expected code");
    }
    {
        ClientSocket client(server.port());
        JsonObject root = lion::server::parse_json(chat_body(false)).object_value();
        JsonObject assistant;
        assistant.emplace("role", JsonValue("assistant"));
        assistant.emplace("content", JsonValue("<think>generated reasoning</think>"));
        lion::server::JsonArray messages;
        messages.emplace_back(JsonValue(std::move(assistant)));
        root.emplace("messages", JsonValue(std::move(messages)));
        const auto response = post(client, "/v1/chat/completions", JsonValue(std::move(root)).dump());
        check(response.status == 200, "Assistant reasoning token was rejected");
    }
    {
        ClientSocket client(server.port());
        JsonObject root = lion::server::parse_json(chat_body(false)).object_value();
        root.emplace("tools", JsonValue(lion::server::JsonArray{
            JsonValue(JsonObject{{"type", JsonValue("function")}, {"function", JsonValue(JsonObject{})}})}));
        const auto response = post(client, "/v1/chat/completions", JsonValue(std::move(root)).dump());
        check(response.status == 400, "Unsupported tool calling was not rejected");
    }
    {
        ClientSocket client(server.port());
        JsonObject root = lion::server::parse_json(chat_body(false)).object_value();
        root.emplace("max_completion_tokens", JsonValue(8));
        const auto response = post(client, "/v1/chat/completions", JsonValue(std::move(root)).dump());
        check(response.status == 400, "Ambiguous token limit fields were not rejected");
    }
    server.stop();
}

} // namespace

int main() {
    try {
        WinsockGuard winsock;
        test_models_and_streaming();
        test_usage_stream();
        test_explicit_cancel_and_reuse();
        test_non_stream_request_can_be_cancelled();
        test_cancel_reserves_control_capacity();
        test_client_disconnect_cancels();
        test_validation_and_limits();
        std::cout << "API tests passed: models, JSON, SSE, usage, cancel, disconnect, reuse and limits\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "API test failure: " << error.what() << '\n';
        return 1;
    }
}
