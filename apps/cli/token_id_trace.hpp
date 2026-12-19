#pragma once

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace lion::cli {
struct GenerationFlags { bool cuda_output = false; bool token_ids_stderr = false; };

inline GenerationFlags parse_generation_flags(int argc, wchar_t* argv[], int first = 6) {
    GenerationFlags flags;
    bool backend_seen = false;
    for (int i = first; i < argc;) {
        const std::wstring_view option(argv[i]);
        if (option == L"--backend" && i + 1 < argc && !backend_seen) {
            const std::wstring_view value(argv[i + 1]);
            if (value != L"cpu" && value != L"cuda") throw std::invalid_argument("invalid backend");
            flags.cuda_output = value == L"cuda";
            backend_seen = true;
            i += 2;
        } else if (option == L"--token-ids-stderr" && !flags.token_ids_stderr) {
            flags.token_ids_stderr = true;
            ++i;
        } else {
            throw std::invalid_argument("invalid or duplicate generation option");
        }
    }
    return flags;
}

inline std::string format_token_id_record(std::size_t index, std::int64_t id) {
    std::ostringstream out;
    out << "TOKEN_ID index=" << index << " id=" << id;
    return out.str();
}
} // namespace lion::cli
