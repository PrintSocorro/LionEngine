#include "lion/server/local_api_server.hpp"
#include "lion/server/runtime_service.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};

void request_stop(int) { g_stop.store(true, std::memory_order_release); }

void print_usage() {
    std::cout
        << "Usage: lion_server --gguf <model.gguf> --tokenizer-dir <dir> "
           "[--port <1-65535>] [--context <1-4096>] [--model-id <name>]\n"
        << "The server listens only on 127.0.0.1 and does not start without explicit model paths.\n";
}

std::uint16_t parse_port(const std::wstring& value) {
    std::size_t consumed = 0;
    const auto parsed = std::stoull(value, &consumed);
    if (consumed != value.size() || parsed == 0 || parsed > 65535) {
        throw std::invalid_argument("Port must be between 1 and 65535");
    }
    return static_cast<std::uint16_t>(parsed);
}

std::size_t parse_context(const std::wstring& value) {
    std::size_t consumed = 0;
    const auto parsed = std::stoull(value, &consumed);
    if (consumed != value.size() || parsed == 0 || parsed > 4096) {
        throw std::invalid_argument("Context must be between 1 and 4096");
    }
    return static_cast<std::size_t>(parsed);
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        std::filesystem::path model_path;
        std::filesystem::path tokenizer_dir;
        std::uint16_t port = 8080;
        std::size_t context = 4096;
        std::string model_id = "lionengine-local";

        for (int index = 1; index < argc; ++index) {
            const std::wstring argument = argv[index];
            if (argument == L"--help" || argument == L"-h") {
                print_usage();
                return 0;
            }
            if (index + 1 >= argc) throw std::invalid_argument("Missing value for option");
            const std::wstring value = argv[++index];
            if (argument == L"--gguf") {
                model_path = std::filesystem::path(value);
            } else if (argument == L"--tokenizer-dir") {
                tokenizer_dir = std::filesystem::path(value);
            } else if (argument == L"--port") {
                port = parse_port(value);
            } else if (argument == L"--context") {
                context = parse_context(value);
            } else if (argument == L"--model-id") {
                model_id = std::filesystem::path(value).string();
            } else {
                throw std::invalid_argument("Unknown option");
            }
        }

        if (model_path.empty() || tokenizer_dir.empty()) {
            print_usage();
            return 2;
        }

        lion::server::RuntimeServiceConfig runtime_config;
        runtime_config.model_path = std::move(model_path);
        runtime_config.tokenizer_dir = std::move(tokenizer_dir);
        runtime_config.context = context;
        auto service = lion::server::make_runtime_service(runtime_config);

        lion::server::LocalServerOptions server_options;
        server_options.port = port;
        lion::server::LocalApiServer server(std::move(service), model_id, server_options);
        server.start();
        std::signal(SIGINT, request_stop);
        std::signal(SIGTERM, request_stop);
        std::cout << "LionEngine API listening on http://127.0.0.1:" << server.port() << '\n';
        std::cout.flush();

        while (!g_stop.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        server.stop();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "lion_server: " << error.what() << '\n';
        return 1;
    }
}
