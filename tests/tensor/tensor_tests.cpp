#include "lion/tensor.hpp"

#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

class TestFailure final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void check(bool condition, std::string_view message) {
    if (!condition) {
        throw TestFailure(std::string(message));
    }
}

template <typename Exception, typename Function>
void expect_throw(Function&& function, std::string_view message) {
    try {
        std::forward<Function>(function)();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string(message) + ": wrong exception: " + error.what());
    } catch (...) {
        throw TestFailure(std::string(message) + ": wrong non-standard exception");
    }
    throw TestFailure(std::string(message) + ": no exception");
}

void scalar_contract() {
    lion::Tensor tensor(lion::Tensor::Shape{});
    check(tensor.rank() == 0, "scalar rank");
    check(tensor.shape().empty(), "scalar shape");
    check(tensor.numel() == 1, "scalar numel");
    check(tensor.size_bytes() == sizeof(float), "scalar byte size");
    check(tensor.offset({}) == 0, "scalar offset");
    check(tensor.at({}) == 0.0f, "scalar zero initialization");

    tensor.at({}) = 3.25f;
    const auto& const_tensor = tensor;
    check(const_tensor.at({}) == 3.25f, "scalar value");
    check(const_tensor.at(std::size_t{0}) == 3.25f, "scalar linear access");
    expect_throw<std::invalid_argument>([&] { (void)tensor.offset({0}); },
                                        "scalar rejects an index");
    expect_throw<std::out_of_range>([&] { (void)tensor.at(std::size_t{1}); },
                                    "scalar linear bounds");
}

void values_and_contiguous_layout() {
    constexpr std::array input{0.0f, 1.5f, -2.0f, 4.25f, 8.0f, -16.5f};
    lion::Tensor tensor(lion::Tensor::Shape{2, 3}, std::span<const float>(input));

    check(tensor.rank() == 2, "matrix rank");
    check(tensor.numel() == input.size(), "matrix numel");
    check(tensor.size_bytes() == input.size() * sizeof(float), "matrix byte size");
    check(tensor.shape()[0] == 2 && tensor.shape()[1] == 3, "matrix dimensions");
    check(tensor.values().data() == tensor.data(), "span aliases owned storage");

    for (std::size_t index = 0; index < input.size(); ++index) {
        check(tensor.values()[index] == input[index], "stored value");
        check(&tensor.values()[index] == tensor.data() + index, "contiguous address");
    }

    check(tensor.offset({1, 2}) == 5, "row-major offset");
    check(tensor.at({1, 2}) == -16.5f, "multidimensional read");
    tensor.at({0, 1}) = 7.75f;
    check(tensor.data()[1] == 7.75f, "multidimensional write");

    tensor.fill(-0.5f);
    for (const float value : tensor.values()) {
        check(value == -0.5f, "fill value");
    }
}

void higher_rank_indexing() {
    std::array<float, 24> input{};
    for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<float>(index) + 0.125f;
    }

    lion::Tensor tensor(lion::Tensor::Shape{2, 3, 4}, std::span<const float>(input));
    check(tensor.offset({0, 0, 0}) == 0, "first 3D offset");
    check(tensor.offset({1, 2, 3}) == 23, "last 3D offset");
    check(tensor.at({1, 2, 3}) == 23.125f, "3D value");
    check(tensor.at({0, 1, 0}) == 4.125f, "intermediate 3D value");
}

void empty_tensor_contract() {
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    lion::Tensor tensor(lion::Tensor::Shape{max_size, 0, max_size});

    check(tensor.rank() == 3, "empty tensor retains rank");
    check(tensor.shape()[0] == max_size && tensor.shape()[1] == 0 &&
              tensor.shape()[2] == max_size,
          "empty tensor retains dimensions");
    check(tensor.numel() == 0, "empty tensor numel");
    check(tensor.size_bytes() == 0, "empty tensor byte size");
    check(tensor.values().empty(), "empty tensor span");
    expect_throw<std::out_of_range>([&] { (void)tensor.at({0, 0, 0}); },
                                    "empty tensor rejects indices");
    expect_throw<std::out_of_range>([&] { (void)tensor.at(std::size_t{0}); },
                                    "empty tensor rejects linear indices");
    expect_throw<std::invalid_argument>([&] { (void)tensor.at({}); },
                                        "empty tensor still validates rank");
}

void invalid_indices() {
    lion::Tensor tensor(lion::Tensor::Shape{2, 3});
    expect_throw<std::invalid_argument>([&] { (void)tensor.at({1}); },
                                        "missing index");
    expect_throw<std::invalid_argument>([&] { (void)tensor.at({0, 0, 0}); },
                                        "extra index");
    expect_throw<std::out_of_range>([&] { (void)tensor.at({2, 0}); },
                                    "first dimension bound");
    expect_throw<std::out_of_range>([&] { (void)tensor.at({0, 3}); },
                                    "second dimension bound");
    expect_throw<std::out_of_range>(
        [&] { (void)tensor.at({0, std::numeric_limits<std::size_t>::max()}); },
        "large index bound");
    expect_throw<std::out_of_range>([&] { (void)tensor.at(std::size_t{6}); },
                                    "linear index bound");
}

void invalid_value_counts() {
    constexpr std::array too_few{1.0f, 2.0f, 3.0f};
    constexpr std::array too_many{1.0f, 2.0f};
    expect_throw<std::invalid_argument>(
        [&] {
            lion::Tensor tensor(lion::Tensor::Shape{2, 2}, std::span<const float>(too_few));
            (void)tensor;
        },
        "too few initial values");
    expect_throw<std::invalid_argument>(
        [&] {
            lion::Tensor tensor(lion::Tensor::Shape{}, std::span<const float>(too_many));
            (void)tensor;
        },
        "too many scalar values");
    expect_throw<std::invalid_argument>(
        [&] {
            lion::Tensor tensor(lion::Tensor::Shape{2, 0}, std::span<const float>(too_many));
            (void)tensor;
        },
        "values supplied to empty tensor");
}

void size_overflow_is_rejected() {
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    expect_throw<std::overflow_error>(
        [] {
            lion::Tensor tensor(lion::Tensor::Shape{max_size, 2});
            (void)tensor;
        },
        "element count overflow");
    expect_throw<std::overflow_error>(
        [] {
            lion::Tensor tensor(lion::Tensor::Shape{max_size / sizeof(float) + 1});
            (void)tensor;
        },
        "byte size overflow");
}

void copy_and_move_ownership() {
    lion::Tensor original(lion::Tensor::Shape{3}, {1.0f, 2.0f, 3.0f});
    lion::Tensor copy(original);
    check(copy.data() != original.data(), "copy owns distinct storage");
    check(copy.shape().data() != original.shape().data(), "copy owns distinct shape storage");

    original.at(1) = 9.0f;
    check(copy.at(1) == 2.0f, "copy is independent");

    lion::Tensor assigned(lion::Tensor::Shape{1});
    assigned = original;
    check(assigned.data() != original.data(), "copy assignment owns distinct storage");
    check(assigned.at(1) == 9.0f, "copy assignment value");
    assigned.at(1) = 4.0f;
    check(original.at(1) == 9.0f, "copy assignment independence");

    assigned = assigned;
    check(assigned.at(1) == 4.0f, "self copy assignment");

    lion::Tensor moved(std::move(assigned));
    check(moved.numel() == 3 && moved.at(1) == 4.0f, "move construction");

    lion::Tensor move_assigned(lion::Tensor::Shape{});
    move_assigned = std::move(moved);
    check(move_assigned.rank() == 1 && move_assigned.at(2) == 3.0f, "move assignment");
}

using Test = std::pair<std::string_view, void (*)()>;

} // namespace

int main() {
    const std::array tests{
        Test{"scalar_contract", scalar_contract},
        Test{"values_and_contiguous_layout", values_and_contiguous_layout},
        Test{"higher_rank_indexing", higher_rank_indexing},
        Test{"empty_tensor_contract", empty_tensor_contract},
        Test{"invalid_indices", invalid_indices},
        Test{"invalid_value_counts", invalid_value_counts},
        Test{"size_overflow_is_rejected", size_overflow_is_rejected},
        Test{"copy_and_move_ownership", copy_and_move_ownership},
    };

    int failures = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "[ OK ] " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[ FAILED ] " << name << ": " << error.what() << '\n';
        } catch (...) {
            ++failures;
            std::cerr << "[ FAILED ] " << name << ": unknown exception\n";
        }
    }

    std::cout << (tests.size() - static_cast<std::size_t>(failures)) << '/' << tests.size()
              << " tests passed\n";
    return failures == 0 ? 0 : 1;
}
