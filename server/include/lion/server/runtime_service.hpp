#pragma once

#include "lion/server/generation_service.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>

namespace lion::server {

struct RuntimeServiceConfig {
    std::filesystem::path model_path;
    std::filesystem::path tokenizer_dir;
    std::size_t context = 4096;
};

[[nodiscard]] std::unique_ptr<GenerationService>
make_runtime_service(const RuntimeServiceConfig& config);

} // namespace lion::server
