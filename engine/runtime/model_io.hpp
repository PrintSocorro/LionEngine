#pragma once

#include "lion/qwen3_weights.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace lion::runtime::detail {

[[nodiscard]] std::size_t checked_file_size(std::int64_t size,
                                             std::uint64_t max_bytes = (4ULL << 30));

// Borrowed bytes are valid only while this read-only view and file lock live.
class MappedModel final : public qwen3::WeightMapping {
public:
    explicit MappedModel(const std::filesystem::path& path,
                         std::uint64_t max_bytes = (4ULL << 30));
    MappedModel(const MappedModel&) = delete;
    MappedModel& operator=(const MappedModel&) = delete;

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept override {
        return {view_.get(), size_};
    }

private:
    struct Close { void operator()(void* handle) const noexcept; };
    struct Unmap { void operator()(const std::byte* address) const noexcept; };
    std::unique_ptr<void, Close> file_;
    std::unique_ptr<const std::byte, Unmap> view_;
    std::size_t size_{};
};

struct AvailableMemory {
    std::uint64_t physical;
    std::uint64_t commit;
};

// The loader checks the exact expanded size against this limit before
// allocating the first tensor. Mapped pages cost RAM but no private commit.
[[nodiscard]] std::size_t fp32_budget(AvailableMemory free, std::uint64_t file_bytes,
                                      std::uint64_t kv_bytes, std::uint64_t parser_bytes);
[[nodiscard]] std::uint64_t kv_size(std::uint64_t layers, std::uint64_t heads,
                                    std::uint64_t width, std::size_t context);

} // namespace lion::runtime::detail
