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
#include <vector>

namespace {

using lion::quantization::DecodeError;
using lion::quantization::ErrorCode;
using lion::quantization::q4_k_block_bytes;
using lion::quantization::q4_k_block_elements;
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
        bytes.size() / q4_k_block_bytes * q4_k_block_elements);
    const auto written = lion::quantization::dequantize_q4_k(bytes, output);
    check(written == output.size(), "decoded element count differs");
    return output;
}

void check_all_equal(std::span<const float> values, float expected, std::string_view message) {
    for (const float value : values) {
        check(value == expected, message);
    }
}

[[nodiscard]] float expected_value(
    const Q4KBlock& block, float d, float dmin, std::size_t element) {
    const auto group = element / q4_k_group_elements;
    return d * static_cast<float>(block.scales[group]) *
               static_cast<float>(block.quants[element]) -
           dmin * static_cast<float>(block.mins[group]);
}

void check_block_values(
    std::span<const float> values,
    const Q4KBlock& block,
    float d,
    float dmin,
    std::size_t element_offset,
    std::string_view message) {
    for (std::size_t element = 0; element < q4_k_block_elements; ++element) {
        check(values[element_offset + element] ==
                  expected_value(block, d, dmin, element),
              message);
    }
}

void expect_error(
    ErrorCode expected_code,
    std::size_t expected_offset,
    std::span<const std::byte> bytes,
    std::span<float> output,
    std::string_view message) {
    try {
        (void)lion::quantization::dequantize_q4_k(bytes, output);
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

void single_block_groups_and_offsets() {
    Q4KBlock block{};
    block.d = half_one;
    block.dmin = half_half;
    block.scales = {1, 2, 3, 4, 5, 6, 7, 8};
    block.mins = {8, 7, 6, 5, 4, 3, 2, 1};
    for (std::size_t element = 0; element < q4_k_block_elements; ++element) {
        block.quants[element] = static_cast<std::uint8_t>(element % 16);
    }

    Bytes bytes;
    append_q4_k_block(bytes, block);
    check(bytes.size() == q4_k_block_bytes, "fixture block size");

    const auto values = decode(bytes);
    check(values.size() == q4_k_block_elements, "decoded block size");
    check_block_values(values, block, 1.0F, 0.5F, 0, "group value differs");

    for (std::size_t group = 0; group < q4_k_groups; ++group) {
        const auto first = values[group * q4_k_group_elements];
        const auto expected = -0.5F * static_cast<float>(block.mins[group]);
        check(first == expected, "group start uses the wrong scale or minimum");
    }
}

void pinned_little_endian_layout() {
    // Binary16 0x3c00 is 1.0 and 0x3800 is 0.5 on little-endian bytes. The
    // next 12 bytes pack the eight scale and minimum values of the fixture
    // block; the high two bits of groups 4..7 live in bytes 0..7.
    const std::array<std::uint8_t, 16> header{
        0x00, 0x3c, 0x00, 0x38,
        0x41, 0x82, 0xc3, 0xc4,
        0x48, 0x87, 0xc6, 0xc5,
        0x85, 0x96, 0xa7, 0xff,
    };

    Bytes bytes;
    for (const auto value : header) {
        bytes.push_back(static_cast<std::byte>(value));
    }
    for (std::size_t index = 0; index < q4_k_quant_bytes; ++index) {
        const auto low = index % 16;
        const auto high = (index + 1) % 16;
        bytes.push_back(static_cast<std::byte>(low | (high << 4)));
    }
    check(bytes.size() == q4_k_block_bytes, "pinned block size");

    const auto fixture = q4_k_single_block();
    check(fixture.size() == q4_k_block_bytes, "single fixture block size");
    check(std::ranges::equal(std::span{bytes}.first(16),
                             std::span{fixture}.first(16)),
          "packed scale and minimum bytes differ from the fixture");

    const auto values = decode(bytes);
    check(values[0] == -4.0F, "pinned element 0");
    check(values[1] == -3.0F, "pinned element 1");
    check(values[31] == 11.0F, "pinned element 31");
    check(values[32] == -1.5F, "pinned element 32");
    check(values[33] == 0.5F, "pinned element 33");
    check(values[63] == -3.5F, "pinned element 63");
    check(values[64] == -3.0F, "pinned element 64");
    check(values[96] == 1.5F, "pinned element 96");
    check(values[128] == -12.0F, "pinned element 128");
    check(values[160] == 17.5F, "pinned element 160");
    check(values[192] == -29.0F, "pinned element 192");
    check(values[224] == 31.5F, "pinned element 224");
    check(values[255] == -31.5F, "pinned element 255");
}

void scale_and_min_high_bits_are_preserved() {
    Q4KBlock block{};
    block.d = half_one;
    block.dmin = half_one;
    block.scales = {0, 1, 2, 3, 0x10, 0x20, 0x30, 0x3f};
    block.mins = {0x3f, 0x30, 0x20, 0x10, 0x13, 0x22, 0x31, 0x3f};
    block.quants.fill(1);

    Bytes bytes;
    append_q4_k_block(bytes, block);

    const std::array<std::uint8_t, 12> expected_packed{
        0x40, 0x81, 0xc2, 0xc3,
        0x7f, 0xb0, 0xe0, 0xd0,
        0x30, 0x20, 0x10, 0xff,
    };
    for (std::size_t index = 0; index < expected_packed.size(); ++index) {
        check(std::to_integer<std::uint8_t>(bytes[4 + index]) == expected_packed[index],
              "packed high scale or minimum bits differ");
    }

    const auto values = decode(bytes);
    check_block_values(values, block, 1.0F, 1.0F, 0, "six-bit group value differs");
    check(values[4 * q4_k_group_elements] == -3.0F, "group 4 high scale bits");
    check(values[5 * q4_k_group_elements] == -2.0F, "group 5 high scale bits");
    check(values[6 * q4_k_group_elements] == -1.0F, "group 6 high scale bits");
    check(values[7 * q4_k_group_elements] == 0.0F, "group 7 high scale bits");
}

void low_and_high_nibble_ordering() {
    Q4KBlock block{};
    block.d = half_one;
    block.dmin = half_positive_zero;
    block.scales.fill(1);
    block.mins.fill(0);
    for (std::size_t chunk = 0; chunk < 4; ++chunk) {
        for (std::size_t element = 0; element < q4_k_group_elements; ++element) {
            const auto nibble = static_cast<std::uint8_t>(element % 16);
            block.quants[chunk * 2 * q4_k_group_elements + element] = nibble;
            block.quants[chunk * 2 * q4_k_group_elements +
                        q4_k_group_elements + element] =
                static_cast<std::uint8_t>(15 - nibble);
        }
    }

    Bytes bytes;
    append_q4_k_block(bytes, block);
    for (std::size_t chunk = 0; chunk < 4; ++chunk) {
        for (std::size_t element = 0; element < q4_k_group_elements; ++element) {
            const auto nibble = static_cast<std::uint8_t>(element % 16);
            const auto expected = static_cast<std::uint8_t>(
                nibble | (static_cast<std::uint8_t>(15 - nibble) << 4));
            check(std::to_integer<std::uint8_t>(
                      bytes[16 + chunk * q4_k_group_elements + element]) == expected,
                  "packed low and high nibbles differ");
        }
    }

    const auto values = decode(bytes);
    check_block_values(values, block, 1.0F, 0.0F, 0, "nibble value differs");
    check(values[0] == 0.0F, "first low nibble");
    check(values[32] == 15.0F, "first high nibble");
    check(values[1] == 1.0F, "second low nibble");
    check(values[33] == 14.0F, "second high nibble");
    check(values[64] == 0.0F, "second chunk low nibble");
    check(values[96] == 15.0F, "second chunk high nibble");
}

void multiple_blocks_keep_independent_parameters() {
    const auto blocks = q4_k_multi_params();
    const auto bytes = q4_k_multi_block();
    check(bytes.size() == blocks.size() * q4_k_block_bytes, "multi-block fixture size");

    const auto values = decode(bytes);
    check(values.size() == blocks.size() * q4_k_block_elements,
          "multi-block element count");

    const std::array<float, 3> scales{1.0F, 0.5F, -2.0F};
    const std::array<float, 3> minimums{0.5F, 1.0F, 0.0F};
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        check_block_values(values, blocks[block], scales[block], minimums[block],
                           block * q4_k_block_elements,
                           "multi-block value differs");
    }
}

void binary16_scale_edges() {
    Q4KBlock block{};
    block.d = half_smallest_subnormal;
    block.dmin = half_smallest_subnormal;
    block.scales = {1, 2, 3, 4, 5, 6, 7, 8};
    block.mins = {8, 7, 6, 5, 4, 3, 2, 1};
    for (std::size_t element = 0; element < q4_k_block_elements; ++element) {
        block.quants[element] = static_cast<std::uint8_t>(element % 16);
    }

    Bytes subnormal_bytes;
    append_q4_k_block(subnormal_bytes, block);
    const auto subnormal = decode(subnormal_bytes);

    const float smallest = std::ldexp(1.0F, -24);
    check_block_values(subnormal, block, smallest, smallest, 0,
                       "smallest subnormal scale value differs");

    Q4KBlock largest = block;
    largest.d = half_largest_finite;
    largest.dmin = half_largest_finite;

    Bytes largest_bytes;
    append_q4_k_block(largest_bytes, largest);
    const auto largest_values = decode(largest_bytes);
    check_block_values(largest_values, largest, 65504.0F, 65504.0F, 0,
                       "largest finite scale value differs");
}

void invalid_scales_are_rejected() {
    const auto base = q4_k_single_params();
    const std::array<std::uint16_t, 5> invalid_scales{
        half_positive_infinity,
        half_negative_infinity,
        half_nan,
        0x7fff,
        0xfe00,
    };

    for (const auto scale : invalid_scales) {
        auto invalid_d = base;
        invalid_d.d = scale;
        Bytes d_bytes;
        append_q4_k_block(d_bytes, invalid_d);

        std::array<float, q4_k_block_elements> output{};
        output.fill(7.5F);
        expect_error(ErrorCode::invalid_scale, 0, d_bytes, output,
                     "invalid d scale");
        check_all_equal(output, 7.5F, "invalid d scale modified output");

        auto invalid_dmin = base;
        invalid_dmin.dmin = scale;
        Bytes dmin_bytes;
        append_q4_k_block(dmin_bytes, invalid_dmin);

        output.fill(7.5F);
        expect_error(ErrorCode::invalid_scale, 2, dmin_bytes, output,
                     "invalid dmin scale");
        check_all_equal(output, 7.5F, "invalid dmin scale modified output");
    }

    Bytes blocks;
    append_q4_k_block(blocks, base);
    auto invalid_second = base;
    invalid_second.d = half_nan;
    append_q4_k_block(blocks, invalid_second);

    std::vector<float> output(2 * q4_k_block_elements, 7.5F);
    expect_error(ErrorCode::invalid_scale, q4_k_block_bytes, blocks, output,
                 "invalid second d scale");
    check_all_equal(output, 7.5F, "invalid second d scale modified output");

    const auto valid = q4_k_single_block();
    Bytes second_dmin(valid.begin(), valid.end());
    auto invalid_dmin_second = base;
    invalid_dmin_second.dmin = half_positive_infinity;
    append_q4_k_block(second_dmin, invalid_dmin_second);

    expect_error(ErrorCode::invalid_scale, q4_k_block_bytes + 2,
                 second_dmin, output, "invalid second dmin scale");
    check_all_equal(output, 7.5F, "invalid second dmin scale modified output");
}

void truncated_blocks_are_rejected() {
    const std::array<std::size_t, 8> sizes{1, 2, 3, 4, 143, 145, 287, 289};
    for (const auto size : sizes) {
        const Bytes bytes(size, std::byte{0});
        const auto offset = size / q4_k_block_bytes * q4_k_block_bytes;

        std::vector<float> output(2 * q4_k_block_elements, 7.5F);
        expect_error(ErrorCode::truncated_block, offset, bytes, output,
                     "truncated block");
        check_all_equal(output, 7.5F, "truncated input modified output");
    }

    const Bytes two_blocks(2 * q4_k_block_bytes, std::byte{0});
    const auto values = decode(two_blocks);
    check(values.size() == 2 * q4_k_block_elements, "complete blocks rejected");
    check_all_equal(values, 0.0F, "zero scale values");
}

void empty_input_decodes_nothing() {
    const Bytes empty;
    std::array<float, 4> output{1.0F, 2.0F, 3.0F, 4.0F};

    const auto written = lion::quantization::dequantize_q4_k(empty, output);
    check(written == 0, "empty input element count");
    check(output[0] == 1.0F && output[1] == 2.0F && output[2] == 3.0F && output[3] == 4.0F,
          "empty input modified output");
}

void output_capacity_is_checked_before_writing() {
    const auto blocks = q4_k_multi_params();
    const auto bytes = q4_k_multi_block();
    constexpr std::size_t expected_elements = 3 * q4_k_block_elements;

    std::vector<float> small(expected_elements - 1, 7.5F);
    expect_error(ErrorCode::output_too_small, 0, bytes, small,
                 "undersized output");
    check_all_equal(small, 7.5F, "undersized output was modified");

    std::array<float, expected_elements> exact{};
    exact.fill(7.5F);
    const auto written = lion::quantization::dequantize_q4_k(bytes, exact);
    check(written == expected_elements, "exact output count");

    const std::array<float, 3> scales{1.0F, 0.5F, -2.0F};
    const std::array<float, 3> minimums{0.5F, 1.0F, 0.0F};
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        check_block_values(exact, blocks[block], scales[block], minimums[block],
                           block * q4_k_block_elements,
                           "exact output value differs");
    }

    std::array<float, expected_elements + 4> larger{};
    larger.fill(7.5F);
    const auto larger_written = lion::quantization::dequantize_q4_k(bytes, larger);
    check(larger_written == expected_elements, "larger output count");
    for (std::size_t index = expected_elements; index < larger.size(); ++index) {
        check(larger[index] == 7.5F, "larger output tail was modified");
    }
}

void overlapping_output_is_rejected_before_writing() {
    const auto fixture = q4_k_single_block();
    std::array<float, q4_k_block_elements * 2> storage{};
    auto output = std::span{storage};
    auto bytes = std::as_writable_bytes(output);
    auto overlapping = bytes.subspan(sizeof(float), fixture.size());
    std::ranges::copy(fixture, overlapping.begin());
    const Bytes original(bytes.begin(), bytes.end());
    expect_error(ErrorCode::overlapping_buffers, 0, overlapping, output,
                 "overlapping output");
    check(std::ranges::equal(bytes, original), "overlapping output was modified");

    auto tail = bytes.subspan(q4_k_block_elements * sizeof(float), fixture.size());
    std::ranges::copy(fixture, tail.begin());
    const auto count = lion::quantization::dequantize_q4_k(tail, output);
    check(count == q4_k_block_elements && output.front() == -4.0F,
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

    const auto single = q4_k_single_block();
    const auto multiple = q4_k_multi_block();
    const auto subnormal = q4_k_subnormal_block();
    const auto invalid = q4_k_invalid_dmin_block();
    const bool ok =
        write_fixture(directory / "q4_k_single_block.bin", single) &&
        write_fixture(directory / "q4_k_multi_block.bin", multiple) &&
        write_fixture(directory / "q4_k_subnormal_scale.bin", subnormal) &&
        write_fixture(directory / "q4_k_invalid_dmin.bin", invalid);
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
        std::cerr << "Usage: q4_k_tests [--write-fixtures DIRECTORY]\n";
        return 2;
    }

    const std::array tests{
        Test{"single_block_groups_and_offsets", single_block_groups_and_offsets},
        Test{"pinned_little_endian_layout", pinned_little_endian_layout},
        Test{"scale_and_min_high_bits_are_preserved", scale_and_min_high_bits_are_preserved},
        Test{"low_and_high_nibble_ordering", low_and_high_nibble_ordering},
        Test{"multiple_blocks_keep_independent_parameters", multiple_blocks_keep_independent_parameters},
        Test{"binary16_scale_edges", binary16_scale_edges},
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
