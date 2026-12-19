#include "../../apps/cli/token_id_trace.hpp"

#include <array>
#include <iostream>
#include <stdexcept>

int main() {
    if (lion::cli::format_token_id_record(7, 123) != "TOKEN_ID index=7 id=123") return 1;
    wchar_t a[] = L"--backend", b[] = L"cpu", c[] = L"--token-ids-stderr";
    wchar_t* args[] = {a, b, c};
    auto parsed = lion::cli::parse_generation_flags(3, args, 0);
    if (parsed.cuda_output || !parsed.token_ids_stderr) return 2;
    wchar_t d[] = L"cuda";
    wchar_t* duplicate[] = {a, b, a, d};
    try { (void)lion::cli::parse_generation_flags(4, duplicate, 0); return 3; }
    catch (const std::invalid_argument&) {}
    std::cout << "token_id_trace_test passed\n";
}
