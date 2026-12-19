#define NOMINMAX
#include <windows.h>
#include <ggml-cpu.h>

#include "swiglu_x64.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using lion::qwen3::detail::SwiGLUStatus;
using lion::qwen3::detail::swiglu_x64_f32_in_place;

[[noreturn]] void fail(const char* message) { throw std::runtime_error(message); }
void check(bool condition, const char* message) { if (!condition) fail(message); }

struct GgmlReference {
    HMODULE base{};
    HMODULE cpu{};
    decltype(&ggml_init) init{};
    decltype(&ggml_free) free_context{};
    decltype(&ggml_new_tensor_1d) new_tensor{};
    decltype(&ggml_new_graph_custom) new_graph{};
    decltype(&ggml_swiglu_split) swiglu{};
    decltype(&ggml_build_forward_expand) build_forward{};
    decltype(&ggml_graph_plan) plan_graph{};
    decltype(&ggml_graph_compute) compute_graph{};
    decltype(&ggml_cpu_init) initialize{};

    template<class T>
    static T symbol(HMODULE module, const char* name) {
        const auto address = module ? GetProcAddress(module, name) : nullptr;
        check(address != nullptr, name);
        return std::bit_cast<T>(address);
    }

    explicit GgmlReference(const std::wstring& directory) {
        check(SetDllDirectoryW(directory.c_str()) != 0, "SetDllDirectoryW failed");
        base = LoadLibraryExW((directory + L"\\ggml-base.dll").c_str(), nullptr, 0);
        cpu = LoadLibraryExW((directory + L"\\ggml-cpu-x64.dll").c_str(), nullptr, 0);
        check(base != nullptr && cpu != nullptr, "could not load pinned GGML DLLs");

        init = symbol<decltype(init)>(base, "ggml_init");
        free_context = symbol<decltype(free_context)>(base, "ggml_free");
        new_tensor = symbol<decltype(new_tensor)>(base, "ggml_new_tensor_1d");
        new_graph = symbol<decltype(new_graph)>(base, "ggml_new_graph_custom");
        swiglu = symbol<decltype(swiglu)>(base, "ggml_swiglu_split");
        build_forward = symbol<decltype(build_forward)>(base, "ggml_build_forward_expand");
        plan_graph = symbol<decltype(plan_graph)>(cpu, "ggml_graph_plan");
        compute_graph = symbol<decltype(compute_graph)>(cpu, "ggml_graph_compute");
        initialize = symbol<decltype(initialize)>(cpu, "ggml_cpu_init");
        initialize();
    }

    ~GgmlReference() {
        if (cpu) FreeLibrary(cpu);
        if (base) FreeLibrary(base);
    }

    GgmlReference(const GgmlReference&) = delete;
    GgmlReference& operator=(const GgmlReference&) = delete;
};

struct TraceNode {
    std::string name;
    std::vector<float> values;
};

[[nodiscard]] std::vector<TraceNode> read_layer_zero_trace(
    const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    check(input.good(), "could not open captured node trace");
    std::vector<TraceNode> nodes;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream header(line);
        std::size_t position = 0;
        int layer = -1;
        std::string name;
        std::size_t count = 0;
        check(static_cast<bool>(header >> position >> layer >> name >> count),
              "malformed captured node header");
        if (position == 0 && layer == 0) {
            TraceNode node{name, std::vector<float>(count)};
            input.read(reinterpret_cast<char*>(node.values.data()),
                       static_cast<std::streamsize>(count * sizeof(float)));
            check(input.good(), "truncated captured node values");
            nodes.push_back(std::move(node));
        } else {
            input.seekg(static_cast<std::streamoff>(count * sizeof(float)),
                        std::ios::cur);
            check(input.good(), "truncated captured node trace");
        }
    }
    check(!nodes.empty(), "capture has no position-0, layer-0 nodes");
    return nodes;
}

[[nodiscard]] TraceNode& node(std::vector<TraceNode>& nodes,
                              const std::string& name) {
    for (auto& item : nodes) if (item.name == name) return item;
    fail("required node missing from capture");
}

[[nodiscard]] const TraceNode& node(const std::vector<TraceNode>& nodes,
                                    const std::string& name) {
    for (const auto& item : nodes) if (item.name == name) return item;
    fail("required node missing from capture");
}

[[nodiscard]] bool same_bytes(const TraceNode& lhs, const TraceNode& rhs) {
    return lhs.values.size() == rhs.values.size() &&
        std::memcmp(lhs.values.data(), rhs.values.data(),
                    lhs.values.size() * sizeof(float)) == 0;
}

[[nodiscard]] std::size_t differing_values(const TraceNode& lhs,
                                           const TraceNode& rhs) {
    check(lhs.values.size() == rhs.values.size(), "captured node size mismatch");
    std::size_t different = 0;
    for (std::size_t i = 0; i < lhs.values.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(lhs.values[i]) !=
            std::bit_cast<std::uint32_t>(rhs.values[i])) ++different;
    }
    return different;
}

struct SwiGLUGraph {
    GgmlReference& dll;
    ggml_context* context{};
    ggml_cgraph* graph{};
    ggml_tensor* gate{};
    ggml_tensor* up{};
    ggml_tensor* output{};
    std::vector<std::uint8_t> work;

    SwiGLUGraph(GgmlReference& reference, std::size_t size) : dll(reference) {
        check(size > 0 && size <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()),
              "invalid test shape");
        context = dll.init({2U << 20, nullptr, false});
        check(context != nullptr, "ggml_init failed");
        graph = dll.new_graph(context, 32, false);
        gate = dll.new_tensor(context, GGML_TYPE_F32, static_cast<int64_t>(size));
        up = dll.new_tensor(context, GGML_TYPE_F32, static_cast<int64_t>(size));
        output = dll.swiglu(context, gate, up);
        check(graph && gate && up && output, "failed to create SwiGLU graph");
        dll.build_forward(graph, output);
    }

    ~SwiGLUGraph() { if (context) dll.free_context(context); }

    [[nodiscard]] std::vector<float> evaluate(std::span<const float> x,
                                              std::span<const float> g) {
        check(x.size() == g.size() && x.size() == static_cast<std::size_t>(gate->ne[0]),
              "reference input shape mismatch");
        std::memcpy(gate->data, x.data(), x.size_bytes());
        std::memcpy(up->data, g.data(), g.size_bytes());
        auto plan = dll.plan_graph(graph, 1, nullptr);
        work.resize(plan.work_size);
        plan.work_data = work.empty() ? nullptr : work.data();
        check(dll.compute_graph(graph, &plan) == GGML_STATUS_SUCCESS,
              "ggml_graph_compute failed");
        const auto* values = static_cast<const float*>(output->data);
        return {values, values + x.size()};
    }
};

void compare_captured_cases(GgmlReference& reference,
                            const std::filesystem::path& rms_output,
                            std::size_t& checks) {
    for (const char* label : {"A", "B", "C"}) {
        auto only = read_layer_zero_trace(rms_output / (std::string("only") + label) /
                                          "data.bin");
        auto mix = read_layer_zero_trace(rms_output / (std::string("mix") + label) /
                                         "data.bin");
        check(only.size() == mix.size(), "only/mix node count mismatch");
        std::size_t first_difference = only.size();
        for (std::size_t i = 0; i < only.size(); ++i) {
            check(only[i].name == mix[i].name, "only/mix node order mismatch");
            if (first_difference == only.size() && !same_bytes(only[i], mix[i])) {
                first_difference = i;
            }
        }
        check(first_difference < only.size(), "expected baseline SwiGLU mismatch absent");
        check(only[first_difference].name == "swiglu",
              "first only/mix mismatch is not SwiGLU in this capture variant");

        const auto& captured_gate = node(only, "gate");
        const auto& captured_up = node(only, "up");
        const auto& captured_mix_gate = node(mix, "gate");
        const auto& captured_mix_up = node(mix, "up");
        check(same_bytes(captured_gate, captured_mix_gate) &&
                  same_bytes(captured_up, captured_mix_up),
              "gate/up differ before the first SwiGLU mismatch");
        SwiGLUGraph graph(reference, captured_gate.values.size());
        auto dll_output = graph.evaluate(captured_gate.values, captured_up.values);
        check(std::memcmp(dll_output.data(), node(mix, "swiglu").values.data(),
                          dll_output.size() * sizeof(float)) == 0,
              "captured MIX SwiGLU does not match pinned DLL on recorded inputs");

        auto local_output = captured_gate.values;
        check(swiglu_x64_f32_in_place(local_output, captured_up.values) ==
                  SwiGLUStatus::success,
              "local SwiGLU failed on captured model inputs");
        check(std::memcmp(local_output.data(), dll_output.data(),
                          dll_output.size() * sizeof(float)) == 0,
              "local SwiGLU differs from pinned DLL on captured model inputs");

        auto corrected = only;
        node(corrected, "swiglu").values = node(mix, "swiglu").values;
        std::size_t next_difference = corrected.size();
        for (std::size_t i = first_difference + 1; i < corrected.size(); ++i) {
            if (!same_bytes(corrected[i], mix[i])) {
                next_difference = i;
                break;
            }
        }
        check(next_difference < corrected.size(), "expected downstream difference absent");
        std::cout << "Case " << label << ": pos=0 layer=0 (first block), first="
                  << only[first_difference].name << " baseline_different_values="
                  << differing_values(only[first_difference], mix[first_difference])
                  << " corrected=byte-identical next=" << corrected[next_difference].name
                  << " next_different_values="
                  << differing_values(corrected[next_difference], mix[next_difference])
                  << '\n';
        checks += 3;
    }
}

struct CapturedModelSwiGLU {
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> output;
};

[[nodiscard]] std::map<std::size_t, CapturedModelSwiGLU> read_model_swiglu_nodes(
    const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    check(input.good(), "could not open direct oracle node trace");
    std::map<std::size_t, CapturedModelSwiGLU> positions;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream header(line);
        std::size_t position = 0;
        int layer = -1;
        std::string name;
        std::size_t count = 0;
        check(static_cast<bool>(header >> position >> layer >> name >> count),
              "malformed direct oracle node header");
        if (layer == 0 && (name == "gate" || name == "up" || name == "swiglu")) {
            auto& capture = positions[position];
            auto* destination = name == "gate" ? &capture.gate
                : name == "up" ? &capture.up : &capture.output;
            check(destination->empty(), "duplicate direct oracle SwiGLU node");
            destination->resize(count);
            input.read(reinterpret_cast<char*>(destination->data()),
                       static_cast<std::streamsize>(count * sizeof(float)));
            check(input.good(), "truncated direct oracle node values");
        } else {
            input.seekg(static_cast<std::streamoff>(count * sizeof(float)),
                        std::ios::cur);
            check(input.good(), "truncated direct oracle node trace");
        }
    }
    check(!positions.empty(), "direct oracle trace has no layer-0 SwiGLU nodes");
    return positions;
}

void compare_all_model_positions(GgmlReference& reference,
                                 const std::filesystem::path& pv_output,
                                 std::size_t& checks) {
    std::size_t position_count = 0;
    std::size_t value_count = 0;
    for (const char* label : {"A", "B", "C"}) {
        const auto positions = read_model_swiglu_nodes(
            pv_output / (std::string("oracle") + label) / "data.bin");
        for (const auto& [position, capture] : positions) {
            check(capture.gate.size() == 9728 && capture.up.size() == 9728 &&
                      capture.output.size() == 9728,
                  "unexpected Qwen3 4B layer-0 SwiGLU width");
            SwiGLUGraph graph(reference, capture.gate.size());
            const auto dll_output = graph.evaluate(capture.gate, capture.up);
            check(std::memcmp(dll_output.data(), capture.output.data(),
                              capture.output.size() * sizeof(float)) == 0,
                  "captured direct oracle output differs from pinned DLL");
            auto local_output = capture.gate;
            check(swiglu_x64_f32_in_place(local_output, capture.up) ==
                      SwiGLUStatus::success,
                  "local SwiGLU failed on direct oracle model input");
            check(std::memcmp(local_output.data(), capture.output.data(),
                              capture.output.size() * sizeof(float)) == 0,
                  "local SwiGLU differs from direct oracle model output");
            ++position_count;
            value_count += capture.output.size();
            checks += 3;
            (void)position;
        }
    }
    check(position_count == 15 && value_count == 145920,
          "unexpected direct oracle case/position coverage");
    std::cout << "Direct oracle captures: " << position_count << " positions, "
              << value_count << " values, byte-identical to pinned DLL and local SwiGLU\n";
}

[[nodiscard]] std::vector<float> make_gate(std::size_t size) {
    constexpr std::array<float, 16> edge{
        -100.0f, -90.0f, -40.0f, -16.5f, -1.0f, -0.0f, 0.0f, 1.0f,
        2.0f, 10.0f, 20.0f, 40.0f, 80.0f, 90.0f, 100.0f, 0.125f};
    std::vector<float> result(size);
    for (std::size_t i = 0; i < size; ++i) {
        const float t = static_cast<float>(i);
        result[i] = i < edge.size()
            ? edge[i]
            : std::sin(t * 0.0137f) * (0.25f + static_cast<float>(i % 31) * 0.75f);
    }
    return result;
}

[[nodiscard]] std::vector<float> make_up(std::size_t size) {
    std::vector<float> result(size);
    for (std::size_t i = 0; i < size; ++i) {
        const float t = static_cast<float>(i);
        result[i] = std::cos(t * 0.0091f) * (0.5f + static_cast<float>(i % 19) * 0.125f);
    }
    return result;
}

int wmain(int argc, wchar_t** argv) try {
    check(argc == 4,
          "usage: swiglu_x64_test <reference-dir> <rms-out-dir> <pv-out-dir>");
    GgmlReference reference(argv[1]);
    std::size_t checks = 0;

    for (const std::size_t size : {1U, 7U, 8U, 9U, 16U, 9728U}) {
        auto gate = make_gate(size);
        const auto original = gate;
        const auto up = make_up(size);
        SwiGLUGraph graph(reference, size);
        const auto expected = graph.evaluate(original, up);
        check(swiglu_x64_f32_in_place(gate, up) == SwiGLUStatus::success,
              "local SwiGLU failed");
        if (std::memcmp(gate.data(), expected.data(), gate.size() * sizeof(float)) != 0) {
            for (std::size_t i = 0; i < gate.size(); ++i) {
                if (std::bit_cast<std::uint32_t>(gate[i]) !=
                    std::bit_cast<std::uint32_t>(expected[i])) {
                    std::cerr << "Mismatch size=" << size << " index=" << i
                              << " gate=" << original[i] << " up=" << up[i]
                              << " local=" << gate[i] << " dll=" << expected[i]
                              << " local_bits=0x" << std::hex
                              << std::bit_cast<std::uint32_t>(gate[i])
                              << " dll_bits=0x"
                              << std::bit_cast<std::uint32_t>(expected[i])
                              << std::dec << '\n';
                    break;
                }
            }
            fail("local SwiGLU differs from pinned GGML output");
        }
        ++checks;
    }

    compare_captured_cases(reference, argv[2], checks);
    compare_all_model_positions(reference, argv[3], checks);

    {
        std::array<float, 3> gate{1.0f, 2.0f, 3.0f};
        std::array<float, 2> up{4.0f, 5.0f};
        const auto before = gate;
        check(swiglu_x64_f32_in_place(gate, up) == SwiGLUStatus::invalid_shape && gate == before,
              "shape error must preserve the input");
        ++checks;
    }
    {
        std::array<float, 8> gate{1, 2, 3, 4, 5, 6, 7, 8};
        auto up = gate;
        SwiGLUGraph graph(reference, gate.size());
        const auto expected = graph.evaluate(gate, up);
        check(swiglu_x64_f32_in_place(gate, gate) == SwiGLUStatus::success,
              "exact alias should be accepted");
        check(std::memcmp(gate.data(), expected.data(), gate.size() * sizeof(float)) == 0,
              "exact alias output differs from GGML");
        ++checks;
    }
    {
        std::array<float, 10> storage{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const auto before = storage;
        check(swiglu_x64_f32_in_place(std::span(storage).first(8),
                                      std::span<const float>(storage).subspan(1, 8)) ==
                  SwiGLUStatus::partial_overlap && storage == before,
              "partial overlap must be rejected without writes");
        ++checks;
    }
    {
        std::array<float, 8> gate{1, 2, 3, 4, 5, 6, 7, 8};
        std::array<float, 8> up{1, 1, 1, 1, 1, 1, 1, 1};
        gate[3] = std::numeric_limits<float>::quiet_NaN();
        const auto invalid = gate;
        check(swiglu_x64_f32_in_place(gate, up) == SwiGLUStatus::non_finite_input &&
                  std::memcmp(gate.data(), invalid.data(), sizeof(gate)) == 0,
              "NaN input must be rejected without writes");
        ++checks;
    }
    {
        std::array<float, 8> gate{1, 2, 3, 4, 5, 6, 7, 8};
        std::array<float, 8> up{1, 1, 1, 1, 1, 1, 1, 1};
        gate[5] = std::numeric_limits<float>::infinity();
        const auto before = gate;
        check(swiglu_x64_f32_in_place(gate, up) == SwiGLUStatus::non_finite_input &&
                  std::memcmp(gate.data(), before.data(), sizeof(gate)) == 0,
              "infinite input must be rejected without writes");
        ++checks;
    }
    {
        std::array<float, 8> gate{20, 20, 20, 20, 20, 20, 20, 20};
        std::array<float, 8> up{};
        up.fill(std::numeric_limits<float>::max());
        const auto before = gate;
        check(swiglu_x64_f32_in_place(gate, up) == SwiGLUStatus::overflow && gate == before,
              "overflow must be rejected without writes");
        ++checks;
    }

    std::cout << "PASS " << checks << "/" << checks
              << " checks; SwiGLU output bit-identical to pinned llama.cpp x64" << std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << std::endl;
    return 1;
}
