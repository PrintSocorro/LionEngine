#include "lion/quantization.hpp"

#include "fixtures.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using lion::quantization::DecodeError;
using lion::quantization::ErrorCode;
using lion::quantization::q8_0_block_bytes;
using lion::quantization::q8_0_block_elements;
using namespace lion::quantization::test_fixtures;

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

[[nodiscard]] std::vector<float> decode(const Bytes& bytes) {
    std::vector<float> output(
        bytes.size() / q8_0_block_bytes * q8_0_block_elements);
    const auto written = lion::quantization::dequantize_q8_0(bytes, output);
    check(written == output.size(), "decoded element count differs");
    return output;
}

void check_all_equal(std::span<const float> values, float expected, std::string_view message) {
    for (const float value : values) {
        check(value == expected, message);
    }
}

void expect_error(
    ErrorCode expected_code,
    std::size_t expected_offset,
    std::span<const std::byte> bytes,
    std::span<float> output,
    std::string_view message) {
    try {
        (void)lion::quantization::dequantize_q8_0(bytes, output);
    } catch (const DecodeError& error) {
        if (error.code() != expected_code) {
            throw TestFailure(
                std::string(message) + ": wrong error code " +
                std::to_string(static_cast<unsigned>(error.code())) + ": " + error.what());
        }
        if (error.offset() != expected_offset) {
            throw TestFailure(
                std::string(message) + ": wrong error offset " +
                std::to_string(error.offset()));
        }
        return;
    } catch (const std::exception& error) {
        throw TestFailure(std::string(message) + ": wrong exception: " + error.what());
    }
    throw TestFailure(std::string(message) + ": no exception");
}

void single_block_values() {
    const auto bytes = single_block();
    check(bytes.size() == q8_0_block_bytes, "fixture block size");

    const auto values = decode(bytes);
    check(values.size() == q8_0_block_elements, "decoded block size");
    for (std::size_t index = 0; index < values.size(); ++index) {
        const auto expected = static_cast<float>(static_cast<int>(index) - 16);
        check(values[index] == expected, "unit scale value differs");
    }
}

void pinned_little_endian_layout() {
    // Binary16 0x3c00 is 1.0 on bytes {0x00, 0x3c}; the remaining 32 bytes are
    // two's-complement quants in file order.
    const std::array<std::uint8_t, q8_0_block_bytes> raw{
        0x00, 0x3c,
        0x7f, 0x80, 0x40, 0xc0, 0x01, 0xff, 0x00, 0x02,
        0xfe, 0x03, 0xfd, 0x04, 0xfc, 0x05, 0xfb, 0x06,
        0xfa, 0x07, 0xf9, 0x08, 0xf8, 0x09, 0xf7, 0x0a,
        0xf6, 0x0b, 0xf5, 0x0c, 0xf4, 0x0d, 0xf3, 0x0e,
    };
    const std::array<float, q8_0_block_elements> expected{
        127.0F, -128.0F, 64.0F, -64.0F, 1.0F, -1.0F, 0.0F, 2.0F,
        -2.0F, 3.0F, -3.0F, 4.0F, -4.0F, 5.0F, -5.0F, 6.0F,
        -6.0F, 7.0F, -7.0F, 8.0F, -8.0F, 9.0F, -9.0F, 10.0F,
        -10.0F, 11.0F, -11.0F, 12.0F, -12.0F, 13.0F, -13.0F, 14.0F,
    };

    Bytes bytes;
    for (const auto value : raw) {
        bytes.push_back(static_cast<std::byte>(value));
    }

    const auto values = decode(bytes);
    for (std::size_t index = 0; index < expected.size(); ++index) {
        check(values[index] == expected[index], "pinned layout value differs");
    }

    const auto fixture = single_block();
    check(std::to_integer<std::uint8_t>(fixture[0]) == 0x00, "scale low byte");
    check(std::to_integer<std::uint8_t>(fixture[1]) == 0x3c, "scale high byte");
}

void multiple_blocks_keep_independent_scales() {
    const auto bytes = multi_block();
    check(bytes.size() == 3 * q8_0_block_bytes, "multi-block fixture size");

    const auto values = decode(bytes);
    check(values.size() == 3 * q8_0_block_elements, "multi-block element count");

    const std::array<float, 3> scales{1.0F, 0.5F, -2.0F};
    for (std::size_t block = 0; block < scales.size(); ++block) {
        for (std::size_t element = 0; element < q8_0_block_elements; ++element) {
            const auto bits = std::to_integer<std::uint8_t>(
                bytes[block * q8_0_block_bytes + 2 + element]);
            const auto quant = static_cast<std::int8_t>(bits);
            const auto expected = scales[block] * static_cast<float>(quant);
            check(values[block * q8_0_block_elements + element] == expected,
                  "multi-block value differs");
        }
    }
}

void binary16_scale_edges() {
    const auto subnormal = decode(subnormal_block());
    const float smallest = std::ldexp(1.0F, -24);
    for (std::size_t index = 0; index < subnormal.size(); ++index) {
        const float expected = (index % 2 == 0) ? 127.0F * smallest : -128.0F * smallest;
        check(subnormal[index] == expected, "smallest subnormal scale value differs");
    }

    std::array<std::int8_t, q8_0_block_elements> alternating{};
    for (std::size_t index = 0; index < alternating.size(); ++index) {
        alternating[index] = (index % 2 == 0) ? std::int8_t{1} : std::int8_t{-1};
    }

    Bytes blocks;
    append_block(blocks, half_largest_finite, alternating);
    const auto largest = decode(blocks);
    for (std::size_t index = 0; index < largest.size(); ++index) {
        const float expected = (index % 2 == 0) ? 65504.0F : -65504.0F;
        check(largest[index] == expected, "largest finite scale value differs");
    }
}

void signed_zero_scales() {
    std::array<std::int8_t, q8_0_block_elements> positive{};
    std::array<std::int8_t, q8_0_block_elements> negative{};
    positive.fill(5);
    negative.fill(-5);

    Bytes blocks;
    append_block(blocks, half_positive_zero, positive);
    append_block(blocks, half_positive_zero, negative);
    append_block(blocks, half_negative_zero, positive);
    append_block(blocks, half_negative_zero, negative);

    const auto values = decode(blocks);
    check(values.size() == 4 * q8_0_block_elements, "signed zero element count");

    for (std::size_t index = 0; index < q8_0_block_elements; ++index) {
        check(values[index] == 0.0F, "positive zero value");
        check(!std::signbit(values[index]), "positive zero sign");

        check(values[q8_0_block_elements + index] == 0.0F, "positive zero negative quant");
        check(std::signbit(values[q8_0_block_elements + index]), "negative zero sign");

        check(values[2 * q8_0_block_elements + index] == 0.0F, "negative zero positive quant");
        check(std::signbit(values[2 * q8_0_block_elements + index]), "negative zero sign");

        check(values[3 * q8_0_block_elements + index] == 0.0F, "negative zero negative quant");
        check(!std::signbit(values[3 * q8_0_block_elements + index]), "positive zero from two negatives");
    }
}

void invalid_scales_are_rejected() {
    std::array<std::int8_t, q8_0_block_elements> quants{};
    quants.fill(1);

    const std::array<std::uint16_t, 5> invalid_scales{
        half_positive_infinity,
        half_negative_infinity,
        half_nan,
        0x7fff,
        0xfe00,
    };

    for (const auto scale : invalid_scales) {
        Bytes bytes;
        append_block(bytes, scale, quants);

        std::array<float, q8_0_block_elements> output{};
        output.fill(7.5F);
        expect_error(ErrorCode::invalid_scale, 0, bytes, output, "invalid scale");
        check_all_equal(output, 7.5F, "invalid scale modified output");
    }

    auto blocks = single_block();
    append_block(blocks, half_positive_infinity, quants);

    std::vector<float> output(2 * q8_0_block_elements, 7.5F);
    expect_error(ErrorCode::invalid_scale, q8_0_block_bytes,
                 blocks, output, "invalid second scale");
    check_all_equal(output, 7.5F, "invalid second scale modified output");
}

void truncated_blocks_are_rejected() {
    const std::array<std::size_t, 5> sizes{1, 2, 33, 35, 67};
    for (const auto size : sizes) {
        const Bytes bytes(size, std::byte{0});
        const auto offset = size / q8_0_block_bytes * q8_0_block_bytes;

        std::vector<float> output(2 * q8_0_block_elements, 7.5F);
        expect_error(ErrorCode::truncated_block, offset, bytes, output,
                     "truncated block");
        check_all_equal(output, 7.5F, "truncated input modified output");
    }

    const Bytes two_blocks(2 * q8_0_block_bytes, std::byte{0});
    const auto values = decode(two_blocks);
    check(values.size() == 2 * q8_0_block_elements, "complete blocks rejected");
    check_all_equal(values, 0.0F, "zero scale values");
}

void empty_input_decodes_nothing() {
    const Bytes empty;
    std::array<float, 4> output{1.0F, 2.0F, 3.0F, 4.0F};

    const auto written = lion::quantization::dequantize_q8_0(empty, output);
    check(written == 0, "empty input element count");
    check(output[0] == 1.0F && output[1] == 2.0F && output[2] == 3.0F && output[3] == 4.0F,
          "empty input modified output");
}

void output_capacity_is_checked_before_writing() {
    const auto bytes = multi_block();
    constexpr std::size_t expected_elements = 3 * q8_0_block_elements;

    std::vector<float> small(expected_elements - 1, 7.5F);
    expect_error(ErrorCode::output_too_small, 0, bytes, small,
                 "undersized output");
    check_all_equal(small, 7.5F, "undersized output was modified");

    std::array<float, expected_elements> exact{};
    exact.fill(7.5F);
    const auto written = lion::quantization::dequantize_q8_0(bytes, exact);
    check(written == expected_elements, "exact output count");

    const std::array<float, 3> scales{1.0F, 0.5F, -2.0F};
    for (std::size_t block = 0; block < scales.size(); ++block) {
        for (std::size_t element = 0; element < q8_0_block_elements; ++element) {
            const auto bits = std::to_integer<std::uint8_t>(
                bytes[block * q8_0_block_bytes + 2 + element]);
            const auto quant = static_cast<std::int8_t>(bits);
            const auto expected = scales[block] * static_cast<float>(quant);
            check(exact[block * q8_0_block_elements + element] == expected,
                  "exact output value differs");
        }
    }

    std::array<float, expected_elements + 4> larger{};
    larger.fill(7.5F);
    const auto larger_written = lion::quantization::dequantize_q8_0(bytes, larger);
    check(larger_written == expected_elements, "larger output count");
    for (std::size_t index = expected_elements; index < larger.size(); ++index) {
        check(larger[index] == 7.5F, "larger output tail was modified");
    }
}

void overlapping_output_is_rejected_before_writing() {
    const auto fixture = single_block();
    std::array<float, q8_0_block_elements * 2> storage{};
    auto output = std::span{storage};
    auto bytes = std::as_writable_bytes(output);
    auto overlapping = bytes.subspan(sizeof(float), fixture.size());
    std::ranges::copy(fixture, overlapping.begin());
    const Bytes original(bytes.begin(), bytes.end());
    expect_error(ErrorCode::overlapping_buffers, 0, overlapping, output, "overlapping output");
    check(std::ranges::equal(bytes, original), "overlapping output was modified");

    auto tail = bytes.subspan(q8_0_block_elements * sizeof(float), fixture.size());
    std::ranges::copy(fixture, tail.begin());
    const auto count = lion::quantization::dequantize_q8_0(tail, output);
    check(count == q8_0_block_elements && output.front() == -16.0F,
          "input in unwritten output tail must be accepted");
    check(std::ranges::equal(tail, fixture), "input in unwritten output tail was overwritten");
}

bool write_fixture(const std::filesystem::path& path, const Bytes& bytes) {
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

    const auto single = single_block();
    const auto multiple = multi_block();
    const auto subnormal = subnormal_block();
    const auto invalid = invalid_scale_block();
    const bool ok =
        write_fixture(directory / "q8_0_single_block.bin", single) &&
        write_fixture(directory / "q8_0_multi_block.bin", multiple) &&
        write_fixture(directory / "q8_0_subnormal_scale.bin", subnormal) &&
        write_fixture(directory / "q8_0_invalid_scale.bin", invalid);
    if (ok) {
        std::cout << "Fixtures written: single=" << single.size()
                  << " bytes, multi=" << multiple.size()
                  << " bytes, subnormal=" << subnormal.size()
                  << " bytes, invalid=" << invalid.size() << " bytes\n";
    }
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 1 && !(argc == 3 && std::string_view(argv[1]) == "--write-fixtures")) {
        std::cerr << "Usage: q8_0_tests [--write-fixtures DIRECTORY]\n";
        return 2;
    }

    const std::array tests{
        Test{"single_block_values", single_block_values},
        Test{"pinned_little_endian_layout", pinned_little_endian_layout},
        Test{"multiple_blocks_keep_independent_scales", multiple_blocks_keep_independent_scales},
        Test{"binary16_scale_edges", binary16_scale_edges},
        Test{"signed_zero_scales", signed_zero_scales},
        Test{"invalid_scales_are_rejected", invalid_scales_are_rejected},
        Test{"truncated_blocks_are_rejected", truncated_blocks_are_rejected},
        Test{"empty_input_decodes_nothing", empty_input_decodes_nothing},
        Test{"output_capacity_is_checked_before_writing", output_capacity_is_checked_before_writing},
        Test{"overlapping_output_is_rejected_before_writing", overlapping_output_is_rejected_before_writing},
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
