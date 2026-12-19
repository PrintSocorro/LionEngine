#include "lion/qwen3_projection.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace lion::qwen3 {
namespace {

std::size_t checked_float_bytes(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::overflow_error("Qwen3 projection workspace size overflows");
    }
    return count * sizeof(float);
}

} // namespace

ProjectionWorkspace::ProjectionWorkspace(std::size_t max_output_rows,
                                         std::size_t decode_tile_elements,
                                         std::size_t memory_budget_bytes) {
    if (max_output_rows == 0 || decode_tile_elements == 0) {
        throw std::invalid_argument("Qwen3 projection workspace capacities must be nonzero");
    }
    const auto result_bytes = checked_float_bytes(max_output_rows);
    const auto decoded_bytes = checked_float_bytes(decode_tile_elements);
    if (decoded_bytes > std::numeric_limits<std::size_t>::max() - result_bytes) {
        throw std::overflow_error("Qwen3 projection workspace total size overflows");
    }
    const auto required = result_bytes + decoded_bytes;
    if (required > memory_budget_bytes) {
        throw std::length_error("Qwen3 projection workspace exceeds its byte budget");
    }
    if (max_output_rows > result_.max_size() ||
        decode_tile_elements > decoded_.max_size()) {
        throw std::length_error("Qwen3 projection workspace exceeds vector capacity");
    }

    result_.resize(max_output_rows);
    decoded_.resize(decode_tile_elements);
    buffer_bytes_ = required;
}

void project_rows_f32(const CompactTensor& matrix,
                      std::size_t first_row,
                      std::span<const float> input,
                      std::span<float> output,
                      ProjectionWorkspace& workspace) {
    if (input.size() != matrix.columns()) {
        throw std::invalid_argument("Qwen3 projection input width must equal matrix columns");
    }
    if (output.empty()) {
        throw std::invalid_argument("Qwen3 projection must select at least one output row");
    }
    if (first_row > matrix.rows() || output.size() > matrix.rows() - first_row) {
        throw std::out_of_range("Qwen3 projection row range is outside matrix");
    }
    if (output.size() > workspace.result_.size()) {
        throw std::length_error("Qwen3 projection output exceeds workspace row capacity");
    }
    if (matrix.columns() == 0 || matrix.block_elements() == 0) {
        throw std::invalid_argument("Qwen3 projection requires a nonempty matrix row");
    }

    for (const float value : input) {
        if (!std::isfinite(value)) {
            throw std::domain_error("Qwen3 projection input contains NaN or infinity");
        }
    }

    const auto block = matrix.block_elements();
    const auto aligned_capacity = workspace.decoded_.size() - workspace.decoded_.size() % block;
    if (aligned_capacity < block) {
        throw std::length_error("Qwen3 projection decode tile cannot hold one complete block");
    }
    const auto tile_capacity = std::min(aligned_capacity, matrix.columns());
    if (tile_capacity % block != 0) {
        throw std::invalid_argument("Qwen3 matrix row ends with a partial encoded block");
    }

    for (std::size_t selected = 0; selected < output.size(); ++selected) {
        double sum = 0.0;
        for (std::size_t first_column = 0; first_column < matrix.columns();) {
            const auto count = std::min(tile_capacity, matrix.columns() - first_column);
            auto decoded = std::span<float>(workspace.decoded_.data(), count);
            matrix.decode(first_row + selected, first_column, decoded);
            for (std::size_t column = 0; column < count; ++column) {
                const float weight = decoded[column];
                if (!std::isfinite(weight)) {
                    throw std::domain_error("Qwen3 projection matrix contains NaN or infinity");
                }
                sum += static_cast<double>(weight) * static_cast<double>(input[first_column + column]);
                if (!std::isfinite(sum)) {
                    throw std::overflow_error("Qwen3 projection accumulator overflowed");
                }
            }
            first_column += count;
        }

        constexpr double max_float = static_cast<double>(std::numeric_limits<float>::max());
        if (sum > max_float || sum < -max_float) {
            throw std::overflow_error("Qwen3 projection result does not fit FP32");
        }
        const float rounded = static_cast<float>(sum);
        if (!std::isfinite(rounded)) {
            throw std::overflow_error("Qwen3 projection result does not fit FP32");
        }
        workspace.result_[selected] = rounded;
    }

    std::memmove(output.data(), workspace.result_.data(), output.size_bytes());
}

} // namespace lion::qwen3
