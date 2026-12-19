#pragma once

#include "lion/qwen3_weights.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace lion::qwen3 {

// Reusable storage for one block-decode tile and the selected output rows.
// The constructor accounts both arrays against memory_budget_bytes; projection
// successful projection path performs no heap allocation. Error paths propagate
// standard or decoder exceptions. A workspace is not safe for concurrent
// calls. Construct it once and reuse it across matrices with compatible sizes.
class ProjectionWorkspace final {
public:
    ProjectionWorkspace(std::size_t max_output_rows,
                        std::size_t decode_tile_elements,
                        std::size_t memory_budget_bytes);

    [[nodiscard]] std::size_t buffer_bytes() const noexcept { return buffer_bytes_; }
    [[nodiscard]] std::size_t output_capacity() const noexcept { return result_.size(); }
    [[nodiscard]] std::size_t decode_capacity() const noexcept { return decoded_.size(); }

private:
    friend void project_rows_f32(const CompactTensor&, std::size_t,
                                 std::span<const float>, std::span<float>,
                                 ProjectionWorkspace&);

    std::vector<float> decoded_;
    std::vector<float> result_;
    std::size_t buffer_bytes_{};
};

// Computes y[r] = sum_c decode(matrix, first_row + r, c) * input[c] for a
// contiguous row range. CompactTensor::columns() is the contiguous GGUF axis.
// Each row is decoded in tiles into workspace storage, so the matrix is never
// expanded. F32/F16 may use arbitrary tile lengths; quantized tiles are rounded
// down to complete GGUF blocks. Accumulation uses double over decoded FP32
// weights and FP32 input, then rounds once to FP32.
//
// input.size() must equal matrix.columns(); output must be nonempty and fit in
// [first_row, rows). Input and output may overlap because output is committed
// only after all input has been consumed. Invalid/non-finite values and FP32
// result overflow throw before caller output is modified. Decoder exceptions
// propagate unchanged and also leave caller output untouched.
//
// Workspace capacity/budget errors throw std::length_error or
// std::overflow_error. Shape/range errors throw std::invalid_argument or
// std::out_of_range. No exception is swallowed.
void project_rows_f32(const CompactTensor& matrix,
                      std::size_t first_row,
                      std::span<const float> input,
                      std::span<float> output,
                      ProjectionWorkspace& workspace);

inline constexpr float kProjectionAbsTolF32 = 1.0e-4f;
inline constexpr float kProjectionRelTolF32 = 1.0e-4f;

} // namespace lion::qwen3
