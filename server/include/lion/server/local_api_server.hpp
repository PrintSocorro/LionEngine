#pragma once

#include "lion/server/generation_service.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace lion::server {

struct LocalServerOptions {
    std::uint16_t port = 8080;
    std::size_t max_body_bytes = 1024 * 1024;
    std::size_t max_header_bytes = 32 * 1024;
    std::size_t max_concurrent_connections = 32;
};

class LocalApiServer {
public:
    LocalApiServer(std::shared_ptr<GenerationService> service,
                   std::string model_id,
                   LocalServerOptions options = {});
    ~LocalApiServer();

    LocalApiServer(const LocalApiServer&) = delete;
    LocalApiServer& operator=(const LocalApiServer&) = delete;

    void start();
    void stop();

    [[nodiscard]] std::uint16_t port() const noexcept;
    [[nodiscard]] std::string bound_address() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lion::server
