#pragma once

#include "lion/server/generation_service.hpp"
#include "lion/server/json.hpp"

#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace lion::server {

struct HttpRequest {
    std::string method;
    std::string target;
    std::map<std::string, std::string, std::less<>> headers;
    std::string body;
};

class ResponseWriter {
public:
    virtual ~ResponseWriter() = default;

    [[nodiscard]] virtual bool send_json(int status, const JsonValue& body) = 0;
    [[nodiscard]] virtual bool begin_sse() = 0;
    [[nodiscard]] virtual bool write_event(std::string_view data) = 0;
    [[nodiscard]] virtual bool write_comment(std::string_view comment) = 0;
    [[nodiscard]] virtual bool client_connected() const = 0;
};

class ChatApi {
public:
    ChatApi(std::shared_ptr<GenerationService> service, std::string model_id);
    ~ChatApi();

    ChatApi(const ChatApi&) = delete;
    ChatApi& operator=(const ChatApi&) = delete;

    void handle_models(ResponseWriter& writer) const;
    void handle_chat(const HttpRequest& request, ResponseWriter& writer);
    void handle_cancel(const HttpRequest& request, ResponseWriter& writer);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lion::server
