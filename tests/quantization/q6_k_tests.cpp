#include "lion/quantization.hpp"

#include "../../engine/quantization/q6_k_layout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using lion::quantization::DecodeError;
using lion::quantization::ErrorCode;
using lion::quantization::q6_k_block_bytes;
using lion::quantization::q6_k_block_elements;
using Bytes = std::vector<std::byte>;

class TestFailure final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct Test {
    std::string_view name;
    void (*function)();
};

void check(bool condition, std::string_view message) {
    if (!condition) {
        throw TestFailure(std::string(message));
    }
}

void append_u16_le(Bytes& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::byte>(value & 0xff));
    bytes.push_back(static_cast<std::byte>((value >> 8) & 0xff));
}

[[nodiscard]] Bytes raw_pattern_block(
    std::uint16_t super_scale = 0x3c00,
    std::uint8_t low_quants = 0xf0,
    std::uint8_t high_quants = 0xe4) {
    Bytes bytes(q6_k_block_bytes, std::byte{0});
    std::fill_n(bytes.begin(), 128, static_cast<std::byte>(low_quants));
    std::fill_n(bytes.begin() + 128, 64, static_cast<std::byte>(high_quants));
    for (std::size_t group = 0; group < 16; ++group) {
        bytes[192 + group] = static_cast<std::byte>(group + 1);
    }
    bytes[208] = static_cast<std::byte>(super_scale & 0xff);
    bytes[209] = static_cast<std::byte>((super_scale >> 8) & 0xff);
    return bytes;
}

[[nodiscard]] std::vector<float> decode(const Bytes& bytes) {
    std::vector<float> output(
        bytes.size() / q6_k_block_bytes * q6_k_block_elements);
    const auto written = lion::quantization::dequantize_q6_k(bytes, output);
    check(written == output.size(), "decoded Q6_K element count differs");
    return output;
}

void expect_error(
    ErrorCode expected_code,
    std::size_t expected_offset,
    std::span<const std::byte> bytes,
    std::span<float> output,
    std::string_view message) {
    try {
        (void)lion::quantization::dequantize_q6_k(bytes, output);
    } catch (const DecodeError& error) {
        if (error.code() != expected_code) {
            throw TestFailure(std::string(message) + ": unexpected error code");
        }
        if (error.offset() != expected_offset) {
            throw TestFailure(std::string(message) + ": unexpected error offset");
        }
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string(message) + ": unexpected exception: " + error.what());
    }
    throw TestFailure(std::string(message) + ": no exception");
}

void check_all_equal(std::span<const float> values, float expected, std::string_view message) {
    for (const float value : values) {
        check(value == expected, message);
    }
}

void pinned_layout_and_all_sixteen_scales() {
    const auto bytes = raw_pattern_block();
    check(bytes.size() == 210, "Q6_K block is 210 bytes");

    const auto values = decode(bytes);
    constexpr std::array<int, 16> quants{
        -32, -32, -16, -16, 15, 15, 31, 31,
        -32, -32, -16, -16, 15, 15, 31, 31,
    };
    for (std::size_t index = 0; index < q6_k_block_elements; ++index) {
        const auto group = index / 16;
        const float expected = static_cast<float>(group + 1) *
                               static_cast<float>(quants[group]);
        check(values[index] == expected, "packed Q6_K lane or group scale differs");
    }

    // Independent fixed points cover each packed lane and both 128-value halves.
    check(values[0] == -32.0F, "first low-nibble lane");
    check(values[32] == -48.0F, "second low-nibble lane");
    check(values[64] == 75.0F, "first high-nibble lane");
    check(values[96] == 217.0F, "upper two-bit lane");
    check(values[128] == -288.0F, "second packed half starts at group eight");
    check(values[255] == 496.0F, "last group and lane");
}

void signed_scale_and_quant_extremes() {
    auto bytes = raw_pattern_block(0x3c00, 0xff, 0xff);
    bytes[192] = std::byte{0x80}; // signed scale -128
    bytes[193] = std::byte{0x7f}; // signed scale +127
    const auto maximum = decode(bytes);
    check(maximum[0] == -3968.0F, "signed scale -128 and quant +31");
    check(maximum[16] == 3937.0F, "signed scale +127 and quant +31");

    auto minimum_bytes = raw_pattern_block(0x3c00, 0x00, 0x00);
    minimum_bytes[192] = std::byte{1};
    const auto minimum = decode(minimum_bytes);
    check(minimum[0] == -32.0F, "quant lower endpoint -32");
}

void multiple_blocks_have_independent_scale_and_parameters() {
    Bytes bytes = raw_pattern_block();
    auto second = raw_pattern_block(0xc000, 0x00, 0x00);
    second[192] = std::byte{3};
    second[207] = std::byte{0xff}; // signed scale -1
    bytes.insert(bytes.end(), second.begin(), second.end());

    const auto values = decode(bytes);
    check(values.size() == 512, "two blocks decode to 512 values");
    check(values[0] == -32.0F, "first block retains its scale");
    check(values[256] == 192.0F, "second block uses its own scale");
    check(values[511] == -64.0F, "last group uses second block signed scale");
}

void binary16_scale_edges() {
    const auto subnormal = decode(raw_pattern_block(0x0001));
    check(subnormal[0] == -std::ldexp(1.0F, -19), "smallest subnormal binary16 scale");

    const auto negative_zero = decode(raw_pattern_block(0x8000, 0xff, 0xff));
    check(negative_zero[0] == 0.0F && std::signbit(negative_zero[0]),
          "negative zero scale preserves signed zero");

    const auto negative = decode(raw_pattern_block(0xc000));
    check(negative[0] == 64.0F, "negative finite super-block scale");
}

void invalid_binary16_scales_are_rejected_without_writes() {
    constexpr std::array<std::uint16_t, 4> invalid{0x7c00, 0xfc00, 0x7e00, 0xffff};
    std::array<float, q6_k_block_elements> output{};
    output.fill(19.25F);
    for (const auto scale : invalid) {
        auto bytes = raw_pattern_block(scale);
        expect_error(ErrorCode::invalid_scale, 208, bytes, output, "invalid Q6_K scale");
        check_all_equal(output, 19.25F, "invalid scale changed output");
    }

    Bytes two_blocks = raw_pattern_block();
    const auto bad_second = raw_pattern_block(0x7c00);
    two_blocks.insert(two_blocks.end(), bad_second.begin(), bad_second.end());
    std::array<float, 2 * q6_k_block_elements> two_block_output{};
    two_block_output.fill(-3.0F);
    expect_error(ErrorCode::invalid_scale, q6_k_block_bytes + 208,
                 two_blocks, two_block_output, "invalid second block scale");
    check_all_equal(two_block_output, -3.0F, "later invalid block caused partial output");
}

void incomplete_blocks_are_rejected_without_writes() {
    constexpr std::array<std::size_t, 8> sizes{1, 2, 127, 209, 211, 319, 419, 421};
    for (const auto size : sizes) {
        const Bytes bytes(size, std::byte{0});
        const auto offset = size / q6_k_block_bytes * q6_k_block_bytes;
        std::array<float, 2 * q6_k_block_elements> output{};
        output.fill(4.5F);
        expect_error(ErrorCode::truncated_block, offset, bytes, output,
                     "incomplete Q6_K block");
        check_all_equal(output, 4.5F, "truncated input changed output");
    }
}

void output_capacity_is_checked_before_writing() {
    const auto bytes = raw_pattern_block();
    std::array<float, q6_k_block_elements - 1> small{};
    small.fill(6.0F);
    expect_error(ErrorCode::output_too_small, 0, bytes, small, "undersized Q6_K output");
    check_all_equal(small, 6.0F, "undersized output changed");

    std::array<float, q6_k_block_elements + 3> larger{};
    larger.fill(6.0F);
    const auto written = lion::quantization::dequantize_q6_k(bytes, larger);
    check(written == q6_k_block_elements, "Q6_K write count");
    check_all_equal(std::span<const float>(larger).last(3), 6.0F,
                    "Q6_K decoder modified output tail");
}

void empty_input_is_valid_and_unchanged() {
    const Bytes bytes;
    std::array<float, 3> output{1.0F, 2.0F, 3.0F};
    check(lion::quantization::dequantize_q6_k(bytes, output) == 0,
          "empty Q6_K input writes zero values");
    check(output == std::array<float, 3>{1.0F, 2.0F, 3.0F},
          "empty input changed output");
}

void overlapping_buffers_are_rejected() {
    std::array<float, q6_k_block_elements> shared{};
    const auto bytes = std::as_bytes(std::span<float>(shared)).first(q6_k_block_bytes);
    expect_error(ErrorCode::overlapping_buffers, 0, bytes, shared,
                 "overlapping Q6_K input and output");
}

void decoded_element_count_overflow_is_checked() {
    std::size_t result = 123;
    const auto too_many = std::numeric_limits<std::size_t>::max() /
                              q6_k_block_elements + 1;
    check(!lion::quantization::detail::checked_q6_k_element_count(too_many, result),
          "Q6_K decoded size overflow was accepted");
    check(result == 123, "failed size check changed its output value");
    check(lion::quantization::detail::checked_q6_k_element_count(2, result) && result == 512,
          "valid Q6_K element count was rejected");
}

bool write_fixture(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Cannot open " << path.string() << '\n';
        return false;
    }
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!file) {
        std::cerr << "Cannot write " << path.string() << '\n';
        return false;
    }
    return true;
}

bool write_fixtures(const std::filesystem::path& directory) {
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) {
        std::cerr << "Cannot create " << directory.string() << ": " << error.message() << '\n';
        return false;
    }
    const auto single = raw_pattern_block();
    Bytes multiple = single;
    const auto second = raw_pattern_block(0xc000, 0x00, 0x00);
    multiple.insert(multiple.end(), second.begin(), second.end());
    const auto invalid = raw_pattern_block(0x7c00);
    const bool ok = write_fixture(directory / "q6_k_single.bin", single) &&
                    write_fixture(directory / "q6_k_multi.bin", multiple) &&
                    write_fixture(directory / "q6_k_invalid_scale.bin", invalid);
    if (ok) {
        std::cout << "Fixtures written: single=" << single.size()
                  << " bytes, multi=" << multiple.size()
                  << " bytes, invalid=" << invalid.size() << " bytes\n";
    }
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 1 && !(argc == 3 && std::string_view(argv[1]) == "--write-fixtures")) {
        std::cerr << "Usage: q6_k_tests [--write-fixtures DIRECTORY]\n";
        return 2;
    }

    const std::array tests{
        Test{"pinned_layout_and_all_sixteen_scales", pinned_layout_and_all_sixteen_scales},
        Test{"signed_scale_and_quant_extremes", signed_scale_and_quant_extremes},
        Test{"multiple_blocks_have_independent_scale_and_parameters",
             multiple_blocks_have_independent_scale_and_parameters},
        Test{"binary16_scale_edges", binary16_scale_edges},
        Test{"invalid_binary16_scales_are_rejected_without_writes",
             invalid_binary16_scales_are_rejected_without_writes},
        Test{"incomplete_blocks_are_rejected_without_writes",
             incomplete_blocks_are_rejected_without_writes},
        Test{"output_capacity_is_checked_before_writing", output_capacity_is_checked_before_writing},
        Test{"empty_input_is_valid_and_unchanged", empty_input_is_valid_and_unchanged},
        Test{"overlapping_buffers_are_rejected", overlapping_buffers_are_rejected},
        Test{"decoded_element_count_overflow_is_checked", decoded_element_count_overflow_is_checked},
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
    if (failures != 0) {
        return 1;
    }
    if (argc == 3 && !write_fixtures(argv[2])) {
        std::cerr << "Fixture write failed\n";
        return 1;
    }
    return 0;
}
