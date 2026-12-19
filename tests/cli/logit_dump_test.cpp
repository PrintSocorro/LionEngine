#include "../../apps/cli/logit_dump.hpp"
#include <array>
#include <sstream>
#include <cstring>
#include <stdexcept>
#include <streambuf>
int main() {
    const std::array<float, 4> values{1.0f, -2.0f, 0.5f, 8.0f};
    std::ostringstream out(std::ios::binary);
    lion::cli::LogitDumpWriter writer(out);
    writer(0, values); writer(1, std::array<float, 4>{9, 8, 7, 6});
    writer(2, values); // Includes the final decision vector even if it selects EOS.
    const auto bytes = out.str();
    const auto expected_size = 3 * values.size() * sizeof(float);
    if (writer.steps() != 3 || bytes.size() != expected_size) return 1;
    if (std::memcmp(bytes.data(), values.data(), values.size() * sizeof(float)) != 0) return 2;
    if (std::memcmp(bytes.data() + values.size() * sizeof(float),
                    std::array<float, 4>{9, 8, 7, 6}.data(), values.size() * sizeof(float)) != 0) return 3;
    try { writer(4, values); return 4; } catch (const std::runtime_error&) {}
    struct FailBuf : std::streambuf { std::streamsize xsputn(const char*, std::streamsize) override { return 0; } };
    FailBuf fail_buf; std::ostream failed(&fail_buf);
    try { lion::cli::write_raw_logits(failed, values); return 5; } catch (const std::runtime_error&) {}
    return 0;
}
