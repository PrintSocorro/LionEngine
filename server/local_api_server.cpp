#include "lion/server/local_api_server.hpp"

#include "lion/server/api.hpp"
#include "lion/server/json.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lion::server {
namespace {

#ifdef _WIN32
using socket_t = SOCKET;
constexpr socket_t kInvalidSocket = INVALID_SOCKET;

int close_socket(socket_t socket) { return closesocket(socket); }
void shutdown_socket(socket_t socket) { ::shutdown(socket, SD_BOTH); }
int socket_error() { return WSAGetLastError(); }
bool would_block(int error) { return error == WSAEWOULDBLOCK || error == WSAEINPROGRESS; }
bool interrupted_error(int error) { return error == WSAEINTR; }
bool timed_out_error(int error) { return error == WSAETIMEDOUT; }
#else
using socket_t = int;
constexpr socket_t kInvalidSocket = -1;

int close_socket(socket_t socket) { return ::close(socket); }
void shutdown_socket(socket_t socket) { ::shutdown(socket, SHUT_RDWR); }
int socket_error() { return errno; }
bool would_block(int error) { return error == EAGAIN || error == EWOULDBLOCK; }
bool interrupted_error(int error) { return error == EINTR; }
bool timed_out_error(int error) { return error == EAGAIN || error == EWOULDBLOCK; }
#endif

class WinsockSession final {
public:
    WinsockSession() {
#ifdef _WIN32
        WSADATA data{};
        started_ = WSAStartup(MAKEWORD(2, 2), &data) == 0;
#endif
    }

    ~WinsockSession() {
#ifdef _WIN32
        if (started_) WSACleanup();
#endif
    }

    WinsockSession(const WinsockSession&) = delete;
    WinsockSession& operator=(const WinsockSession&) = delete;

    void require() const {
#ifdef _WIN32
        if (!started_) throw std::runtime_error("Could not initialize Windows sockets");
#endif
    }

private:
#ifdef _WIN32
    bool started_ = false;
#endif
};

bool send_all(socket_t socket, std::string_view data) {
    std::size_t offset = 0;
    while (offset < data.size()) {
        const auto remaining = data.size() - offset;
        const auto chunk = static_cast<int>(std::min<std::size_t>(remaining, 64 * 1024));
        const auto sent = ::send(socket, data.data() + offset, chunk, 0);
        if (sent > 0) {
            offset += static_cast<std::size_t>(sent);
            continue;
        }
        if (sent < 0 && interrupted_error(socket_error())) continue;
        return false;
    }
    return true;
}

void set_socket_timeout(socket_t socket, int milliseconds) {
#ifdef _WIN32
    DWORD timeout = static_cast<DWORD>(milliseconds);
    ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
    ::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
#else
    timeval timeout{};
    timeout.tv_sec = milliseconds / 1000;
    timeout.tv_usec = (milliseconds % 1000) * 1000;
    ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    ::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
#endif
}

std::string status_text(int status) {
    switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Content Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default: return "Error";
    }
}

class SocketWriter final : public ResponseWriter {
public:
    explicit SocketWriter(socket_t socket) : socket_(socket) {}

    bool send_json(int status, const JsonValue& body) override {
        const auto content = body.dump();
        std::string response = "HTTP/1.1 ";
        response += std::to_string(status);
        response.push_back(' ');
        response += status_text(status);
        response += "\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: ";
        response += std::to_string(content.size());
        response += "\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n";
        response += content;
        const bool sent = send_all(socket_, response);
        if (!sent) disconnected_.store(true, std::memory_order_release);
        return sent;
    }

    bool begin_sse() override {
        if (sse_started_) return true;
        static constexpr std::string_view headers =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "X-Accel-Buffering: no\r\n"
            "X-Content-Type-Options: nosniff\r\n\r\n";
        const bool sent = send_all(socket_, headers);
        if (!sent) {
            disconnected_.store(true, std::memory_order_release);
            return false;
        }
        sse_started_ = true;
        return true;
    }

    bool write_event(std::string_view data) override {
        if (!sse_started_ || disconnected_.load(std::memory_order_acquire)) return false;
        std::string event = "data: ";
        event += data;
        event += "\n\n";
        const bool sent = send_all(socket_, event);
        if (!sent) disconnected_.store(true, std::memory_order_release);
        return sent;
    }

    bool write_comment(std::string_view comment) override {
        if (!sse_started_ || disconnected_.load(std::memory_order_acquire)) return false;
        std::string event = ": ";
        event += comment;
        event += "\n\n";
        const bool sent = send_all(socket_, event);
        if (!sent) disconnected_.store(true, std::memory_order_release);
        return sent;
    }

    bool client_connected() const override {
        if (disconnected_.load(std::memory_order_acquire)) return false;
        fd_set readable;
        FD_ZERO(&readable);
        FD_SET(socket_, &readable);
        timeval timeout{};
        const auto selected = ::select(socket_ + 1, &readable, nullptr, nullptr, &timeout);
        if (selected == 0) return true;
        if (selected < 0) return interrupted_error(socket_error());
        char byte{};
        const auto received = ::recv(socket_, &byte, 1, MSG_PEEK);
        if (received > 0) return true;
        if (received == 0) return false;
        const int error = socket_error();
        return would_block(error) || interrupted_error(error);
    }

private:
    socket_t socket_;
    bool sse_started_ = false;
    std::atomic<bool> disconnected_{false};
};

class HttpReadError final : public std::runtime_error {
public:
    HttpReadError(int status, std::string message)
        : std::runtime_error(std::move(message)), status_(status) {}

    [[nodiscard]] int status() const noexcept { return status_; }

private:
    int status_;
};

std::string lowercase(std::string value) {
    for (char& current : value) {
        if (current >= 'A' && current <= 'Z') current = static_cast<char>(current - 'A' + 'a');
    }
    return value;
}

std::string trim(std::string_view value) {
    std::size_t begin = 0;
    while (begin < value.size() && (value[begin] == ' ' || value[begin] == '\t')) ++begin;
    std::size_t end = value.size();
    while (end > begin && (value[end - 1] == ' ' || value[end - 1] == '\t')) --end;
    return std::string(value.substr(begin, end - begin));
}

HttpRequest read_request(socket_t socket, const LocalServerOptions& options) {
    std::string buffer;
    std::size_t header_end = std::string::npos;
    char chunk[8192];
    while (true) {
        header_end = buffer.find("\r\n\r\n");
        if (header_end != std::string::npos) break;
        if (buffer.size() > options.max_header_bytes) {
            throw HttpReadError(431, "Request headers are too large");
        }
        const auto received = ::recv(socket, chunk, static_cast<int>(sizeof(chunk)), 0);
        if (received > 0) {
            buffer.append(chunk, static_cast<std::size_t>(received));
            continue;
        }
        if (received == 0) throw HttpReadError(400, "Connection closed before the request was complete");
        const int error = socket_error();
        if (interrupted_error(error)) continue;
        if (timed_out_error(error)) throw HttpReadError(408, "Request timed out");
        throw HttpReadError(400, "Could not read the request");
    }

    if (header_end > options.max_header_bytes) {
        throw HttpReadError(431, "Request headers are too large");
    }
    const auto header_text = buffer.substr(0, header_end);
    const auto body_start = header_end + 4;

    std::size_t line_start = 0;
    std::vector<std::string_view> lines;
    while (line_start <= header_text.size()) {
        const auto line_end = header_text.find("\r\n", line_start);
        if (line_end == std::string::npos) {
            lines.emplace_back(std::string_view(header_text).substr(line_start));
            break;
        }
        lines.emplace_back(std::string_view(header_text).substr(line_start, line_end - line_start));
        line_start = line_end + 2;
    }
    if (lines.empty()) throw HttpReadError(400, "Request line is missing");

    const auto& request_line = lines.front();
    const auto first_space = request_line.find(' ');
    const auto second_space = first_space == std::string_view::npos
                                  ? std::string_view::npos
                                  : request_line.find(' ', first_space + 1);
    if (first_space == std::string_view::npos || second_space == std::string_view::npos ||
        request_line.find(' ', second_space + 1) != std::string_view::npos) {
        throw HttpReadError(400, "Malformed request line");
    }
    const auto method = std::string(request_line.substr(0, first_space));
    const auto target = std::string(request_line.substr(first_space + 1, second_space - first_space - 1));
    const auto version = request_line.substr(second_space + 1);
    if (method.empty() || target.empty() || target.size() > 2048 ||
        (version != "HTTP/1.1" && version != "HTTP/1.0")) {
        throw HttpReadError(400, "Malformed request line");
    }

    HttpRequest request;
    request.method = method;
    request.target = target;
    if (lines.size() > 65) throw HttpReadError(431, "Too many request headers");
    for (std::size_t index = 1; index < lines.size(); ++index) {
        const auto& line = lines[index];
        if (line.empty()) continue;
        const auto colon = line.find(':');
        if (colon == std::string_view::npos) throw HttpReadError(400, "Malformed request header");
        const auto name = lowercase(trim(line.substr(0, colon)));
        const auto value = trim(line.substr(colon + 1));
        if (name.empty()) throw HttpReadError(400, "Malformed request header");
        if (!request.headers.emplace(std::move(name), std::move(value)).second) {
            throw HttpReadError(400, "Duplicate request header");
        }
    }

    if (const auto transfer = request.headers.find("transfer-encoding"); transfer != request.headers.end()) {
        if (!transfer->second.empty()) {
            throw HttpReadError(501, "Chunked request bodies are not supported");
        }
    }
    std::size_t content_length = 0;
    if (const auto length = request.headers.find("content-length"); length != request.headers.end()) {
        if (length->second.empty()) throw HttpReadError(400, "Invalid Content-Length");
        for (const char current : length->second) {
            if (current < '0' || current > '9') throw HttpReadError(400, "Invalid Content-Length");
            const auto digit = static_cast<std::size_t>(current - '0');
            if (content_length > (std::numeric_limits<std::size_t>::max() - digit) / 10) {
                throw HttpReadError(413, "Request body is too large");
            }
            content_length = content_length * 10 + digit;
        }
        if (content_length > options.max_body_bytes) {
            throw HttpReadError(413, "Request body is too large");
        }
    }

    while (buffer.size() < body_start + content_length) {
        const auto received = ::recv(socket, chunk, static_cast<int>(sizeof(chunk)), 0);
        if (received > 0) {
            buffer.append(chunk, static_cast<std::size_t>(received));
            if (buffer.size() > body_start + options.max_body_bytes) {
                throw HttpReadError(413, "Request body is too large");
            }
            continue;
        }
        if (received == 0) throw HttpReadError(400, "Connection closed before the request body was complete");
        const int error = socket_error();
        if (interrupted_error(error)) continue;
        if (timed_out_error(error)) throw HttpReadError(408, "Request timed out");
        throw HttpReadError(400, "Could not read the request body");
    }
    request.body = buffer.substr(body_start, content_length);
    return request;
}

std::string request_path(const HttpRequest& request) {
    const auto query = request.target.find('?');
    return query == std::string::npos ? request.target : request.target.substr(0, query);
}

bool valid_local_host(std::string_view host, std::uint16_t port) {
    std::string_view host_only = host;
    std::string_view port_text;
    const auto colon = host.rfind(':');
    if (colon != std::string_view::npos) {
        host_only = host.substr(0, colon);
        port_text = host.substr(colon + 1);
        if (port_text.empty()) return false;
        std::uint32_t parsed_port = 0;
        for (const char current : port_text) {
            if (current < '0' || current > '9') return false;
            parsed_port = parsed_port * 10 + static_cast<std::uint32_t>(current - '0');
            if (parsed_port > 65535) return false;
        }
        if (parsed_port != port) return false;
    }
    const auto normalized_host = lowercase(std::string(host_only));
    return normalized_host == "127.0.0.1" || normalized_host == "localhost";
}

bool valid_local_origin(std::string_view origin, std::uint16_t port) {
    constexpr std::string_view prefix = "http://";
    if (!origin.starts_with(prefix)) return false;
    return valid_local_host(origin.substr(prefix.size()), port);
}

bool is_json_content_type(std::string_view value) {
    const auto separator = value.find(';');
    const auto media_type = trim(separator == std::string_view::npos ? value : value.substr(0, separator));
    return lowercase(media_type) == "application/json";
}

JsonValue http_error_body(std::string message, std::string type, std::string code) {
    JsonObject error;
    error.emplace("message", JsonValue(std::move(message)));
    error.emplace("type", JsonValue(std::move(type)));
    error.emplace("param", JsonValue(nullptr));
    error.emplace("code", JsonValue(std::move(code)));
    JsonObject body;
    body.emplace("error", JsonValue(std::move(error)));
    return JsonValue(std::move(body));
}

} // namespace

struct LocalApiServer::Impl {
    enum class ConnectionClass { pending, normal, control };

    Impl(std::shared_ptr<GenerationService> service, std::string model_id,
         LocalServerOptions input_options)
        : api(std::move(service), std::move(model_id)), options(input_options) {
        if (options.max_body_bytes == 0 || options.max_header_bytes == 0 ||
            options.max_concurrent_connections == 0 ||
            options.max_concurrent_connections == std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("Server limits must be greater than zero");
        }
    }

    void start() {
        std::lock_guard lock(lifecycle_mutex);
        if (started.load(std::memory_order_acquire)) {
            throw std::logic_error("Local API server is already running");
        }
        winsock = std::make_unique<WinsockSession>();
        winsock->require();

        listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listener == kInvalidSocket) throw std::runtime_error("Could not create the server socket");
        int enabled = 1;
        ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR,
                     reinterpret_cast<const char*>(&enabled), sizeof(enabled));

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(options.port);
        if (::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) != 1) {
            close_socket(listener);
            listener = kInvalidSocket;
            throw std::runtime_error("Could not configure the loopback address");
        }
        if (::bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
            ::listen(listener, 16) != 0) {
            close_socket(listener);
            listener = kInvalidSocket;
            throw std::runtime_error("Could not bind the server to 127.0.0.1");
        }

        sockaddr_in bound{};
        socklen_t bound_size = sizeof(bound);
        if (::getsockname(listener, reinterpret_cast<sockaddr*>(&bound), &bound_size) != 0) {
            close_socket(listener);
            listener = kInvalidSocket;
            throw std::runtime_error("Could not read the server port");
        }
        bound_port.store(ntohs(bound.sin_port), std::memory_order_release);
        stopping.store(false, std::memory_order_release);
        started.store(true, std::memory_order_release);
        accept_thread = std::thread([this] { accept_loop(); });
    }

    void stop() {
        std::lock_guard lock(lifecycle_mutex);
        if (!started.load(std::memory_order_acquire)) return;
        stopping.store(true, std::memory_order_release);
        {
            std::lock_guard sockets_lock(sockets_mutex);
            for (const auto socket : active_sockets) shutdown_socket(socket);
        }
        if (accept_thread.joinable()) accept_thread.join();
        if (listener != kInvalidSocket) {
            close_socket(listener);
            listener = kInvalidSocket;
        }
        for (auto& thread : connection_threads) {
            if (thread.joinable()) thread.join();
        }
        connection_threads.clear();
        {
            std::lock_guard lock(completed_mutex);
            completed_connection_threads.clear();
        }
        active_sockets.clear();
        connection_classes.clear();
        normal_connections = 0;
        control_connections = 0;
        winsock.reset();
        started.store(false, std::memory_order_release);
    }

    bool register_socket(socket_t socket) {
        std::lock_guard lock(sockets_mutex);
        if (stopping.load(std::memory_order_acquire) ||
            active_sockets.size() >= options.max_concurrent_connections + 1) {
            return false;
        }
        active_sockets.insert(socket);
        connection_classes.emplace(socket, ConnectionClass::pending);
        return true;
    }

    bool classify_socket(socket_t socket, bool control) {
        std::lock_guard lock(sockets_mutex);
        const auto found = connection_classes.find(socket);
        if (found == connection_classes.end() || found->second != ConnectionClass::pending) return false;
        if (control) {
            if (control_connections >= 1) return false;
            found->second = ConnectionClass::control;
            ++control_connections;
        } else {
            if (normal_connections >= options.max_concurrent_connections) return false;
            found->second = ConnectionClass::normal;
            ++normal_connections;
        }
        return true;
    }

    void unregister_socket(socket_t socket) {
        std::lock_guard lock(sockets_mutex);
        active_sockets.erase(socket);
        const auto found = connection_classes.find(socket);
        if (found == connection_classes.end()) return;
        if (found->second == ConnectionClass::normal) {
            --normal_connections;
        } else if (found->second == ConnectionClass::control) {
            --control_connections;
        }
        connection_classes.erase(found);
    }

    void reap_completed_connections() {
        std::lock_guard lock(completed_mutex);
        for (auto thread = connection_threads.begin(); thread != connection_threads.end();) {
            const auto id = thread->get_id();
            if (completed_connection_threads.erase(id) == 0) {
                ++thread;
                continue;
            }
            thread->join();
            thread = connection_threads.erase(thread);
        }
    }

    void accept_loop() {
        while (!stopping.load(std::memory_order_acquire)) {
            reap_completed_connections();
            fd_set readable;
            FD_ZERO(&readable);
            FD_SET(listener, &readable);
            timeval timeout{};
            timeout.tv_sec = 0;
            timeout.tv_usec = 100000;
            const auto selected = ::select(listener + 1, &readable, nullptr, nullptr, &timeout);
            if (selected < 0) {
                if (interrupted_error(socket_error())) continue;
                break;
            }
            if (selected == 0) continue;
            const auto connection = ::accept(listener, nullptr, nullptr);
            if (connection == kInvalidSocket) {
                if (interrupted_error(socket_error()) || would_block(socket_error())) continue;
                break;
            }
            if (stopping.load(std::memory_order_acquire)) {
                close_socket(connection);
                break;
            }
            set_socket_timeout(connection, 5000);
            if (!register_socket(connection)) {
                SocketWriter writer(connection);
                writer.send_json(503, http_error_body("Too many local connections", "server_error",
                                                      "too_many_connections"));
                close_socket(connection);
                continue;
            }
            try {
                connection_threads.emplace_back([this, connection] {
                    handle_connection(connection);
                    std::lock_guard lock(completed_mutex);
                    completed_connection_threads.insert(std::this_thread::get_id());
                });
            } catch (const std::exception&) {
                unregister_socket(connection);
                close_socket(connection);
            }
        }
    }

    void handle_connection(socket_t connection) {
        try {
            const auto request = read_request(connection, options);
            SocketWriter writer(connection);
            const auto port = bound_port.load(std::memory_order_acquire);
            const auto path = request_path(request);
            const auto host = request.headers.find("host");
            if (host == request.headers.end() || !valid_local_host(host->second, port)) {
                writer.send_json(403, http_error_body("Host is not an allowed loopback host",
                                                      "invalid_request_error", "invalid_host"));
            } else if (const auto origin = request.headers.find("origin");
                       origin != request.headers.end() &&
                       !valid_local_origin(origin->second, port)) {
                writer.send_json(403, http_error_body("Origin is not allowed", "invalid_request_error",
                                                      "invalid_origin"));
            } else if (request.method == "POST" &&
                       (!request.headers.contains("content-type") ||
                        !is_json_content_type(request.headers.find("content-type")->second))) {
                writer.send_json(415, http_error_body("Content-Type must be application/json",
                                                      "invalid_request_error",
                                                      "unsupported_media_type"));
            } else {
                const auto control = request.method == "POST" && path == "/v1/cancel";
                if (!classify_socket(connection, control)) {
                    writer.send_json(503, http_error_body("Too many local connections", "server_error",
                                                          "too_many_connections"));
                } else if (request.method == "GET" && path == "/v1/models") {
                    api.handle_models(writer);
                } else if (request.method == "POST" && path == "/v1/chat/completions") {
                    api.handle_chat(request, writer);
                } else if (request.method == "POST" && path == "/v1/cancel") {
                    api.handle_cancel(request, writer);
                } else if (request.method == "GET" && path == "/health") {
                    JsonObject body;
                    body.emplace("status", JsonValue("ok"));
                    writer.send_json(200, JsonValue(std::move(body)));
                } else if (request.method == "GET" || request.method == "POST") {
                    writer.send_json(404, http_error_body("Endpoint not found", "invalid_request_error",
                                                          "not_found"));
                } else {
                    writer.send_json(405, http_error_body("Method not allowed", "invalid_request_error",
                                                          "method_not_allowed"));
                }
            }
        } catch (const HttpReadError& error) {
            SocketWriter writer(connection);
            writer.send_json(error.status(), http_error_body(error.what(), "invalid_request_error",
                                                             "invalid_request"));
        } catch (const std::exception&) {
            SocketWriter writer(connection);
            writer.send_json(500, http_error_body("Internal server error", "server_error",
                                                  "internal_error"));
        }
        unregister_socket(connection);
        close_socket(connection);
    }

    ChatApi api;
    LocalServerOptions options;
    std::unique_ptr<WinsockSession> winsock;
    socket_t listener = kInvalidSocket;
    std::atomic<std::uint16_t> bound_port{0};
    std::atomic<bool> started{false};
    std::atomic<bool> stopping{false};
    std::mutex lifecycle_mutex;
    std::mutex sockets_mutex;
    std::unordered_set<socket_t> active_sockets;
    std::unordered_map<socket_t, ConnectionClass> connection_classes;
    std::size_t normal_connections = 0;
    std::size_t control_connections = 0;
    std::vector<std::thread> connection_threads;
    std::mutex completed_mutex;
    std::unordered_set<std::thread::id> completed_connection_threads;
    std::thread accept_thread;
};

LocalApiServer::LocalApiServer(std::shared_ptr<GenerationService> service, std::string model_id,
                               LocalServerOptions options)
    : impl_(std::make_unique<Impl>(std::move(service), std::move(model_id), options)) {}

LocalApiServer::~LocalApiServer() { impl_->stop(); }

void LocalApiServer::start() { impl_->start(); }

void LocalApiServer::stop() { impl_->stop(); }

std::uint16_t LocalApiServer::port() const noexcept {
    return impl_->bound_port.load(std::memory_order_acquire);
}

std::string LocalApiServer::bound_address() const { return "127.0.0.1"; }

} // namespace lion::server
