#pragma once

#include <cstddef>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

namespace lion {

// Owns a contiguous, row-major FP32 buffer. Copies are deep; moves transfer
// ownership. A moved-from tensor may only be assigned to or destroyed.
//
// Shape contract:
// - An empty shape is a rank-zero scalar with numel() == 1 and accepts no indices.
// - A shape containing any zero dimension is empty with numel() == 0. Its full
//   shape is retained, and every index is rejected even when other dimensions
//   are nonzero. Empty shapes do not overflow merely because other dimensions
//   are large.
// - All other shapes require both the element count and byte size to fit in
//   std::size_t. Validation finishes before the FP32 buffer is allocated.
class Tensor final {
public:
    using Shape = std::vector<std::size_t>;
    using Indices = std::span<const std::size_t>;

    explicit Tensor(Shape shape);
    Tensor(Shape shape, std::span<const float> values);
    Tensor(Shape shape, std::initializer_list<float> values)
        : Tensor(std::move(shape), std::span<const float>(values.begin(), values.size())) {}

    Tensor(const Tensor&) = default;
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) noexcept = default;
    ~Tensor() = default;

    [[nodiscard]] std::span<const std::size_t> shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t rank() const noexcept { return shape_.size(); }
    [[nodiscard]] std::size_t numel() const noexcept { return numel_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return numel_ * sizeof(float); }

    [[nodiscard]] float* data() noexcept { return data_.data(); }
    [[nodiscard]] const float* data() const noexcept { return data_.data(); }
    [[nodiscard]] std::span<float> values() noexcept { return {data_.data(), data_.size()}; }
    [[nodiscard]] std::span<const float> values() const noexcept {
        return {data_.data(), data_.size()};
    }

    void fill(float value) noexcept;

    // Returns a row-major linear offset. Throws std::invalid_argument when the
    // index rank differs from the shape rank, and std::out_of_range when an
    // index is outside its dimension or the tensor is empty.
    [[nodiscard]] std::size_t offset(Indices indices) const;
    [[nodiscard]] std::size_t offset(std::initializer_list<std::size_t> indices) const {
        return offset(Indices(indices.begin(), indices.size()));
    }

    [[nodiscard]] float& at(Indices indices) { return data_[offset(indices)]; }
    [[nodiscard]] const float& at(Indices indices) const { return data_[offset(indices)]; }
    [[nodiscard]] float& at(std::initializer_list<std::size_t> indices) {
        return data_[offset(indices)];
    }
    [[nodiscard]] const float& at(std::initializer_list<std::size_t> indices) const {
        return data_[offset(indices)];
    }

    // Checked linear access complements multidimensional indexing.
    [[nodiscard]] float& at(std::size_t index);
    [[nodiscard]] const float& at(std::size_t index) const;

private:
    [[nodiscard]] static std::size_t checked_numel(std::span<const std::size_t> shape);
    void allocate();

    Shape shape_;
    std::size_t numel_;
    std::vector<float> data_;
};

} // namespace lion
