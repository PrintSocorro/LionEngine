#include "lion/tensor.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace lion {

Tensor::Tensor(Shape shape)
    : shape_(std::move(shape)), numel_(checked_numel(shape_)) {
    allocate();
}

Tensor::Tensor(Shape shape, std::span<const float> values)
    : shape_(std::move(shape)), numel_(checked_numel(shape_)) {
    if (values.size() != numel_) {
        throw std::invalid_argument("tensor value count must equal numel");
    }
    allocate();
    std::copy(values.begin(), values.end(), data_.begin());
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this == &other) {
        return *this;
    }

    Tensor copy(other);
    shape_.swap(copy.shape_);
    data_.swap(copy.data_);
    std::swap(numel_, copy.numel_);
    return *this;
}

std::size_t Tensor::checked_numel(std::span<const std::size_t> shape) {
    if (std::find(shape.begin(), shape.end(), std::size_t{0}) != shape.end()) {
        return 0;
    }

    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    std::size_t count = 1;
    for (const auto dimension : shape) {
        if (count > max_size / dimension) {
            throw std::overflow_error("tensor element count overflows size_t");
        }
        count *= dimension;
    }
    return count;
}

void Tensor::allocate() {
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    if (numel_ > max_size / sizeof(float)) {
        throw std::overflow_error("tensor byte size overflows size_t");
    }
    if (numel_ > data_.max_size()) {
        throw std::length_error("tensor exceeds the FP32 allocator's maximum size");
    }
    data_.resize(numel_);
}

void Tensor::fill(float value) noexcept {
    std::fill(data_.begin(), data_.end(), value);
}

std::size_t Tensor::offset(Indices indices) const {
    if (indices.size() != shape_.size()) {
        throw std::invalid_argument("tensor index rank must match shape rank");
    }
    if (numel_ == 0) {
        throw std::out_of_range("cannot index an empty tensor");
    }

    // For nonempty tensors, checked_numel proves that every valid partial
    // row-major offset is below numel_, so this arithmetic cannot overflow.
    std::size_t result = 0;
    for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
        if (indices[axis] >= shape_[axis]) {
            throw std::out_of_range("tensor index exceeds its dimension");
        }
        result = result * shape_[axis] + indices[axis];
    }
    return result;
}

float& Tensor::at(std::size_t index) {
    if (index >= numel_) {
        throw std::out_of_range("linear tensor index exceeds numel");
    }
    return data_[index];
}

const float& Tensor::at(std::size_t index) const {
    if (index >= numel_) {
        throw std::out_of_range("linear tensor index exceeds numel");
    }
    return data_[index];
}

} // namespace lion
