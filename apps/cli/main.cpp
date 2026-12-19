#include <array>
#include <iostream>
#include <numeric>
#include <filesystem>
#include <string_view>
#include "token_id_trace.hpp"

#ifdef _WIN32
int generate_qwen3(const std::filesystem::path& model, const std::filesystem::path& tokenizer,
                   const std::filesystem::path& prompt, const wchar_t* max_tokens,
                   bool cuda_output, bool token_ids_stderr, const std::filesystem::path& logits_path);
int preflight_qwen3(const std::filesystem::path& model, const std::filesystem::path& tokenizer,
                    std::size_t context);

int wmain(int argc, wchar_t* argv[]) {
    if (argc == 4 && std::filesystem::path(argv[1]) == "--preflight-only")
        return preflight_qwen3(argv[2], argv[3], 4096);
    if (argc >= 6 && argc <= 11 && std::filesystem::path(argv[1]) == "--generate") {
        try {
            bool cuda = false, ids = false;
            std::filesystem::path logits;
            bool backend_seen = false, logits_seen = false;
            for (int i = 6; i < argc;) {
                const std::wstring_view arg(argv[i]);
                if (arg == L"--backend" && i + 1 < argc && !backend_seen) {
                    const std::wstring_view value(argv[i + 1]);
                    if (value != L"cpu" && value != L"cuda") throw std::invalid_argument("backend");
                    cuda = value == L"cuda"; backend_seen = true; i += 2;
                } else if (arg == L"--token-ids-stderr" && !ids) { ids = true; ++i; }
                else if (arg == L"--logits-f32" && i + 1 < argc && !logits_seen) {
                    logits = argv[i + 1]; logits_seen = true; i += 2;
                } else throw std::invalid_argument("option");
            }
            return generate_qwen3(argv[2], argv[3], argv[4], argv[5], cuda, ids, logits);
        } catch (const std::invalid_argument&) {
            std::cerr << "Invalid generation option; use --backend cpu|cuda, --token-ids-stderr, --logits-f32 FILE.\n";
            return 2;
        }
    }
#else
int main(int argc, char* argv[]) {
#endif
    if (argc == 1 || (argc == 2 && std::filesystem::path(argv[1]) == "--help")) {
        std::cout << "Usage: lion_cli [--version | --self-test | --help]\n";
#ifdef _WIN32
        std::cout << "       lion_cli --generate MODEL.gguf TOKENIZER_DIR PROMPT_UTF8_FILE MAX_TOKENS"
                     " [--backend cpu|cuda] [--token-ids-stderr] [--logits-f32 FILE]\n"
                     "       Backend selects output projection only (default cpu).\n";
        std::cout << "       lion_cli --preflight-only MODEL.gguf TOKENIZER_DIR (context 4096, CPU, no forward)\n";
#endif
        return 0;
    }

    if (argc == 2 && std::filesystem::path(argv[1]) == "--version") {
        std::cout << "LionEngine 0.1.0\n";
        return 0;
    }

    if (argc == 2 && std::filesystem::path(argv[1]) == "--self-test") {
        const std::array lhs{2, -3, 5};
        const std::array rhs{7, 2, -1};
        const int result = std::inner_product(lhs.begin(), lhs.end(), rhs.begin(), 0);
        if (result != 3) {
            std::cerr << "CPU smoke test failed: expected 3, got " << result << '\n';
            return 1;
        }

        std::cout << "CPU smoke test passed\n";
        return 0;
    }

    std::cerr << "Unknown arguments. Use --help.\n";
    return 2;
}
