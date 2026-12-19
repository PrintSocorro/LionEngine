#pragma once

#include "lion/quantization.hpp"

#include <cstddef>
#include <limits>

namespace lion::quantization::detail {

[[nodiscard]] constexpr bool checked_q6_k_element_count(
    std::size_t block_count, std::size_t& element_count) noexcept {
    if (block_count > std::numeric_limits<std::size_t>::max() /
                          q6_k_block_elements) {
        return false;
    }
    element_count = block_count * q6_k_block_elements;
    return true;
}

} // namespace lion::quantization::detail
