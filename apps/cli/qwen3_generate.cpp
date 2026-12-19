#include "lion/generation.hpp"
#include "token_id_trace.hpp"
#include "logit_dump.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <windows.h>
#include <psapi.h>

namespace {
namespace fs = std::filesystem;
constexpr std::size_t context_limit = 4096;

std::size_t token_limit(std::wstring_view text) {
    if (text.empty() || text.size() > 4 ||
        text.find_first_not_of(L"0123456789") != text.npos) {
        throw std::invalid_argument("MAX_TOKENS must be an integer from 1 to 4096");
    }
    std::size_t count = 0;
    for (wchar_t digit : text) count = count * 10 + (digit - L'0');
    if (count == 0 || count > context_limit) {
        throw std::invalid_argument("MAX_TOKENS must be an integer from 1 to 4096");
    }
    return count;
}

std::string read_prompt(const fs::path& path) {
    const auto bytes = fs::file_size(path);
    if (bytes > 1024 * 1024) throw std::length_error("Prompt file exceeds 1 MiB");
    std::string text(static_cast<std::size_t>(bytes), '\0');
    std::ifstream file(path, std::ios::binary);
    if (!file.read(text.data(), static_cast<std::streamsize>(bytes))) throw std::runtime_error("Cannot read prompt file");
    if (text.starts_with("\xef\xbb\xbf")) text.erase(0, 3);
    return text;
}

} // namespace

int generate_qwen3(const fs::path& model, const fs::path& tokenizer_dir,
                   const fs::path& prompt, const wchar_t* max_tokens, bool cuda_output,
                   bool token_ids_stderr, const fs::path& logits_path) {
    try {
        using lion::qwen3::OutputBackend;
        const auto selected_backend = cuda_output ? OutputBackend::cuda : OutputBackend::cpu;
        lion::qwen3::require_output_backend(selected_backend);
        const auto count = token_limit(max_tokens);
        const auto text = read_prompt(prompt);
        lion::runtime::GenerationSession session(model, tokenizer_dir, context_limit, selected_backend);
        lion::runtime::GenerationOptions options;
        options.max_tokens = count;
        std::ofstream logits_file;
        std::unique_ptr<lion::cli::LogitDumpWriter> logits_writer;
        if (!logits_path.empty()) {
            logits_file = lion::cli::open_new_logits_file(logits_path);
            logits_writer = std::make_unique<lion::cli::LogitDumpWriter>(logits_file);
            options.on_logits = [&logits_writer](std::size_t step, std::span<const float> values) {
                (*logits_writer)(step, values);
            };
        }
        std::size_t token_index = 0;
        (void)session.generate(text, options, [&token_index, token_ids_stderr](const lion::runtime::TokenEvent& event) {
            if (token_ids_stderr) {
                std::cerr << lion::cli::format_token_id_record(token_index,
                    static_cast<std::int64_t>(event.id)) << '\n';
            }
            ++token_index;
            std::cout << event.text << std::flush;
        });
        if (logits_file.is_open()) {
            logits_file.flush();
            if (!logits_file) throw std::runtime_error("Failed flushing raw logits output");
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Qwen3 generation failed: " << e.what() << '\n';
        return 1;
    }
}

int preflight_qwen3(const fs::path& model, const fs::path& tokenizer_dir, std::size_t context) {
    try {
        MEMORYSTATUSEX before{}; before.dwLength = sizeof(before);
        if (!GlobalMemoryStatusEx(&before)) throw std::runtime_error("GlobalMemoryStatusEx before load failed");
        const auto model_size = fs::file_size(model);
        lion::runtime::GenerationSession session(model, tokenizer_dir, context,
                                                   lion::qwen3::OutputBackend::cpu);
        MEMORYSTATUSEX after{}; after.dwLength = sizeof(after);
        if (!GlobalMemoryStatusEx(&after)) throw std::runtime_error("GlobalMemoryStatusEx after load failed");
        PROCESS_MEMORY_COUNTERS_EX counters{};
        counters.cb = sizeof(counters);
        if (!GetProcessMemoryInfo(GetCurrentProcess(),
                reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)))
            throw std::runtime_error("GetProcessMemoryInfo failed");
        std::cout << "preflight_only=true\nmodel_path=" << model.string()
                  << "\nmodel_size_bytes=" << model_size
                  << "\nprofile=validated_by_loader\ncontext=" << context
                  << "\navail_phys_before_bytes=" << before.ullAvailPhys
                  << "\navail_phys_after_bytes=" << after.ullAvailPhys
                  << "\nprivate_bytes=" << counters.PrivateUsage
                  << "\nworking_set_bytes=" << counters.WorkingSetSize
                  << "\npeak_working_set_bytes=" << counters.PeakWorkingSetSize
                  << "\npagefile_usage_bytes=" << counters.PagefileUsage
                  << "\npeak_pagefile_usage_bytes=" << counters.PeakPagefileUsage
                  << "\nload_ms=" << session.load_ms() << "\nforward_executed=false\n";
        if (after.ullAvailPhys < 4ULL * 1024 * 1024 * 1024) {
            std::cerr << "Preflight gate failed: less than 4 GiB physical memory available after load\n";
            return 3;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Qwen3 preflight failed: " << e.what() << '\n';
        return 1;
    }
}
