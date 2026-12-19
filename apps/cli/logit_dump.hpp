#pragma once
#include <cstddef>
#include <fstream>
#include <span>
#include <stdexcept>
#include <ostream>
#include <filesystem>

namespace lion::cli {
inline void write_raw_logits(std::ostream& out, std::span<const float> logits) {
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(logits.size_bytes()));
    if (!out) throw std::runtime_error("Failed writing raw logits");
}

class LogitDumpWriter {
public:
    explicit LogitDumpWriter(std::ostream& out) : out_(out) {}
    void operator()(std::size_t step, std::span<const float> logits) {
        if (step != next_step_) throw std::runtime_error("Nonsequential logits step");
        if (vocab_ && logits.size() != vocab_) throw std::runtime_error("Logits vocabulary size changed");
        if (!vocab_) vocab_ = logits.size();
        write_raw_logits(out_, logits);
        ++next_step_;
    }
    [[nodiscard]] std::size_t steps() const noexcept { return next_step_; }
private:
    std::ostream& out_;
    std::size_t next_step_ = 0, vocab_ = 0;
};

inline std::ofstream open_new_logits_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (std::filesystem::exists(path, ec) || ec)
        throw std::runtime_error("Logits output exists or cannot be checked; refusing overwrite");
    std::ofstream file(path, std::ios::binary | std::ios::out);
    if (!file) throw std::runtime_error("Cannot create logits output file");
    return file;
}

}
