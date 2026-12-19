#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "lion/qwen3_forward.hpp"
#include "lion/sampler.hpp"

#ifdef LION_QWEN3_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace lion::qwen3;
using lion::Tensor;
using lion::TokenId;
using Ids = std::vector<TokenId>;
namespace fs = std::filesystem;

// Stricter regression bounds for the pinned CPU fixture after the first
// comparison (initial bounds and measurements in LE-002-D).
constexpr double abs_tol = 2e-4;
constexpr double rel_tol = 1e-5;
constexpr double rms_tol = 5e-5;
// Fixed before the first SM 8.6 comparison. The GEMV rounds both its input
// activation and its final output to FP16, accumulating products in FP32.
constexpr double cuda_abs_tol = 0.02;
constexpr double cuda_rel_tol = 0.001;
constexpr double cuda_rms_tol = 0.005;
constexpr std::size_t vocab = 151936;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Exception, class Fn>
void rejects(Fn run) {
    try { run(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("Expected exception missing");
}

void synthetic();

Weights load_real(const fs::path& path) {
    constexpr std::size_t bytes = 1'509'347'424;
    require(fs::file_size(path) == bytes, "Unexpected checkpoint size");
    MEMORYSTATUSEX memory{sizeof(memory)};
    require(GlobalMemoryStatusEx(&memory) && memory.ullAvailPhys >= 6'000'000'000ULL,
            "Need 6 GB free RAM for GGUF + FP32 + headroom");
    std::ifstream file(path, std::ios::binary);
    std::vector<std::byte> buffer(bytes);
    require(bool(file.read(reinterpret_cast<char*>(buffer.data()), bytes)), "Cannot read GGUF");
    return load_weights(buffer);
}

std::string join(const Ids& prefix) {
    std::string s;
    for (auto id : prefix) {
        if (!s.empty()) s += ',';
        s += std::to_string(id);
    }
    return s;
}

void compare(const fs::path& model, const fs::path& ref, const fs::path& dir,
             const fs::path& tokenizer_dir) {
    const Ids prompts[] = {{785, 3974, 13876, 38835}, {9707}, {785, 6722, 315, 9625, 374}};
    const char* const text[] = {"The quick brown fox", "Hello", "The capital of France is"};
    const char* const completions[] = {" jumps over the lazy dog", " Answer! I'm a", " Paris. The capital of"};
    std::optional<lion::BpeTokenizer> tokenizer;
    if (!tokenizer_dir.empty()) {
        tokenizer.emplace(lion::BpeTokenizer::load(tokenizer_dir / "vocab.json",
            tokenizer_dir / "merges.txt", lion::BpeVariant::qwen3));
    }
    std::ifstream rows(ref / "logits.tsv");
    std::ifstream expected(ref / "logits.f32", std::ios::binary);
    std::string line;
    require(bool(std::getline(rows, line)) && line ==
            "prompt\tstep\tinput_ids\tgreedy_id\tmax_full_prefix_difference", "Invalid TSV");
    require(fs::file_size(ref / "logits.f32") == 15 * vocab * sizeof(float), "Bad logits size");
    fs::create_directories(dir);
    std::ofstream out(dir / "native.f32", std::ios::binary);
    std::ofstream report(dir / "native.tsv");
    require(out && report, "Cannot create native outputs");
    report << "prompt\tstep\tinput_ids\tgreedy_id\tref_id\tmax_abs\trmse\tviolations\n"
           << std::setprecision(10);
    const auto w = load_real(model);
    require(w.config.vocab_size == vocab && !w.config.add_bos_token, "Wrong model");
    Session session(w, 128);
    std::vector<float> target(vocab);
    std::size_t matches = 0, violations = 0;
    double peak = 0, worst_rms = 0;
    for (std::size_t p = 0; p < std::size(prompts); ++p) {
        session.reset();
        auto prefix = tokenizer ? tokenizer->encode_text(text[p]) : prompts[p];
        require(prefix == prompts[p], "Unexpected prompt IDs");
        Ids generated;
        for (std::size_t step = 0; step < 5; ++step) {
            require(bool(std::getline(rows, line)), "Missing TSV row");
            std::istringstream fields(line);
            std::size_t rp, rs, ref_id;
            std::string ids;
            double delta;
            require((fields >> rp >> rs >> ids >> ref_id >> delta) &&
                    rp == p && rs == step && ids == join(prefix), "Prefix mismatch");
            require(bool(expected.read(reinterpret_cast<char*>(target.data()), vocab * sizeof(float))),
                    "Short reference");
            require(static_cast<std::size_t>(std::max_element(target.begin(), target.end())
                    - target.begin()) == ref_id, "Inconsistent reference");
            const auto logits = step ? session.decode(prefix.back()) : session.prefill(prefix);
            require(logits.size() == vocab && session.size() == prefix.size(), "Bad session state");
            std::size_t greedy = 0;
            require(lion::sampling::greedy_sample(logits, &greedy) ==
                    lion::sampling::SamplerStatus::Success, "Greedy failed");
            double max_abs = 0, squared = 0;
            std::size_t bad = 0;
            for (std::size_t i = 0; i < vocab; ++i) {
                require(std::isfinite(logits[i]) && std::isfinite(target[i]), "NaN/Inf");
                const double error = std::abs(static_cast<double>(logits[i]) - target[i]);
                max_abs = std::max(max_abs, error);
                squared += error * error;
                if (error > abs_tol + rel_tol * std::abs(target[i])) ++bad;
            }
            const double rms = std::sqrt(squared / vocab);
            peak = std::max(peak, max_abs);
            worst_rms = std::max(worst_rms, rms);
            violations += bad;
            matches += greedy == ref_id;
            generated.push_back(static_cast<TokenId>(greedy));
            out.write(reinterpret_cast<const char*>(logits.data()), vocab * sizeof(float));
            report << p << '\t' << step << '\t' << ids << '\t' << greedy << '\t' << ref_id
                   << '\t' << max_abs << '\t' << rms << '\t' << bad << std::endl;
            std::cout << p << '/' << step << " greedy=" << greedy << " max_abs=" << max_abs
                      << " rmse=" << rms << " bad=" << bad << std::endl;
            // Keep prefixes aligned even on a mismatch, then fail the overall test.
            prefix.push_back(static_cast<TokenId>(ref_id));
        }
        if (tokenizer) {
            const auto completion = tokenizer->decode(generated);
            std::cout << text[p] << completion << std::endl;
            require(completion == completions[p], "Unexpected decoded completion");
        }
    }
    require(rows.eof() || rows.peek() == EOF, "Extra TSV rows");
    out.close();
    report.close();
    require(out && report, "Output write failed");
    std::cout << std::setprecision(10) << "greedy=" << matches << "/15 max_abs=" << peak
              << " worst_rmse=" << worst_rms << " bad=" << violations << std::endl;
    require(matches == 15 && !violations && worst_rms <= rms_tol, "Reference mismatch");
}

Weights tiny() {
    const Tensor ones({2}, {1, 1});
    const Tensor identity({2, 2}, {1, 0, 0, 1});
    const Tensor zeros({2, 2}, {0, 0, 0, 0});
    // Q=K=0 gives uniform attention. V and O are identity. Zero MLP.
    LayerWeights l{ones, zeros, zeros, identity, identity, ones, ones, ones,
                   zeros, zeros, zeros};
    Config c{Architecture::qwen3, 8, 2, 1, 2, 0, 0, 0, 1, 1, 2, 2, 2, 3,
             1'000'000.f, 0.5f, 2, false};
    return {c, Tensor({2, 3}, {1, 0, 0, 1, -1, 0}), {l}, ones, std::nullopt, 0};
}

void synthetic() {
    const auto w = tiny();
    rejects<std::invalid_argument>([&] { Session s(w, 1, static_cast<OutputBackend>(99)); });
    rejects<std::invalid_argument>([&] { Session s(w, 0); });
    rejects<std::invalid_argument>([&] { Session s(w, 9); });
    auto incompatible = [&](auto change) {
        auto b = w;
        change(b);
        // A cache allocated before validation would fail for the wrong reason.
        b.config.context_length = std::numeric_limits<std::size_t>::max();
        rejects<std::invalid_argument>([&] { Session s(b, b.config.context_length); });
    };
    incompatible([](Weights& b) { b.config.value_length = 4; });
    incompatible([](Weights& b) { b.config.rope_dimension_count = 1; });
    incompatible([](Weights& b) { b.config.rope_frequency_base = 10000; });
    incompatible([](Weights& b) { b.config.key_value_head_count = 0; });
    incompatible([](Weights& b) { b.config.key_value_head_count = 2; });
    incompatible([](Weights& b) { b.config.rms_norm_epsilon = std::numeric_limits<float>::infinity(); });
    incompatible([](Weights& b) { b.config.eos_token_id = 3; });
    incompatible([](Weights& b) { b.layers.clear(); });
    incompatible([](Weights& b) { b.layers[0].ffn_up = Tensor({1, 4}); });
    incompatible([](Weights& b) { b.output = Tensor({3, 2}); });
    auto huge = w;
    huge.config.query_head_count = std::numeric_limits<std::size_t>::max();
    rejects<std::overflow_error>([&] { Session s(huge, 1); });

    Session s(w, 3);
    require(s.output_backend() == OutputBackend::cpu, "Changed default backend");
    rejects<std::invalid_argument>([&] { (void)s.prefill({}); });
    const auto first = s.prefill(Ids{0});
    require(first.size() == 3 && std::abs(first[0] - 2 / std::sqrt(2.5)) < 1e-6 &&
            first[1] == 0 && first[2] == -first[0], "Tied embedding logits");
    rejects<std::out_of_range>([&] { (void)s.prefill(Ids{1, 3}); });
    rejects<std::out_of_range>([&] { (void)s.decode(std::numeric_limits<TokenId>::max()); });
    rejects<std::length_error>([&] { (void)s.prefill(Ids{1, 0, 1}); });
    require(s.size() == 1 && !s.ended(), "Invalid request changed state");
    const auto second = s.decode(1);
    require(std::abs(second[0] - 0.5 / std::sqrt(1.75)) < 1e-6 &&
            std::abs(second[1] - 1.5 / std::sqrt(1.75)) < 1e-6, "KV reuse");
    Session whole(w, 3);
    require(std::ranges::equal(whole.prefill(Ids{0, 1}), second), "Split prefill");
    require(std::ranges::equal(whole.prefill(Ids{0}), s.decode(0)), "Append chunk");
    rejects<std::length_error>([&] { (void)s.decode(0); });
    require(s.decode(2).empty() && s.ended() && s.size() == s.capacity(), "EOS at capacity");
    rejects<std::logic_error>([&] { (void)s.decode(0); });
    rejects<std::logic_error>([&] { (void)s.prefill(Ids{0}); });
    s.reset();
    require(!s.ended() && s.size() == 0, "Reset after EOS");
    (void)s.prefill(Ids{2, 0});
    require(!s.ended() && s.size() == 2, "EOS in prompt");
    std::stop_source cancel;
    cancel.request_stop();
    rejects<ForwardCancelled>([&] { (void)s.decode(1, cancel.get_token()); });
    whole.reset();
    require(s.size() == 0 && std::ranges::equal(s.prefill(Ids{0, 1}), whole.prefill(Ids{0, 1})),
            "Cancel recovery");

    // An asymmetric down projection routes SiLU(x)*x into coordinate 1.
    auto mlp = w;
    auto& layer = mlp.layers.front();
    layer.ffn_gate = layer.value;
    layer.ffn_up = layer.value;
    layer.ffn_down = Tensor({2, 2}, {0, 0, 1, 0});
    Session gated(mlp, 1);
    const auto result = gated.decode(0);
    const double x = 2 / std::sqrt(2.5);
    const double y = x * x / (1 + std::exp(-x));
    require(std::abs(result[1] - y / std::sqrt(2.5 + y * y / 2)) < 1e-6, "Gated MLP");

    auto broken = w;
    broken.output = Tensor({2, 3}, {0, 1, 1, 0, 1, 1});
    broken.token_embedding.data()[2] = std::numeric_limits<float>::quiet_NaN();
    Session recover(broken, 2);
    rejects<std::runtime_error>([&] { (void)recover.prefill(Ids{0, 1}); });
    require(recover.size() == 0 && recover.decode(0)[0] == 0, "Failure recovery and explicit output");
}

// Two GQA layers, wider Q than embedding, mixed types and a partial last
// logits batch. Serialize an actual small GGUF for both weight loaders.
struct Fixture final : WeightMapping {
    using Bytes = std::vector<std::byte>;
    Bytes data;
    std::span<const std::byte> bytes() const noexcept override { return data; }

    explicit Fixture(bool separate, bool bad_embedding = false, bool bad_down = false) {
        using Type = lion::gguf::TensorType;
        using Meta = lion::gguf::MetadataType;
        auto put = [](Bytes& dest, auto value) {
            const auto bytes = std::as_bytes(std::span(&value, 1));
            dest.insert(dest.end(), bytes.begin(), bytes.end());
        };
        auto text = [&](std::string_view s) {
            put(data, std::uint64_t(s.size()));
            for (char ch : s) data.push_back(static_cast<std::byte>(ch));
        };
        auto field = [&](std::string_view name, auto value) {
            text(name);
            put(data, std::is_floating_point_v<decltype(value)> ? Meta::float32 : Meta::uint32);
            put(data, value);
        };
        put(data, 0x46554747u);
        put(data, 3u);
        put(data, separate ? 25ull : 24ull);
        put(data, 13ull);
        text("general.architecture");
        put(data, Meta::string);
        text("qwen3");
        field("qwen3.context_length", 8192u);
        field("qwen3.embedding_length", 32u);
        field("qwen3.block_count", 2u);
        field("qwen3.feed_forward_length", 256u);
        field("qwen3.attention.head_count", 4u);
        field("qwen3.attention.head_count_kv", 2u);
        field("qwen3.attention.key_length", 16u);
        field("qwen3.attention.value_length", 16u);
        field("qwen3.rope.freq_base", 1'000'000.0f);
        field("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
        field("tokenizer.ggml.eos_token_id", 258u);
        text("tokenizer.ggml.add_bos_token");
        put(data, Meta::boolean);
        put(data, std::uint8_t{0});

        Bytes payload;
        auto align = [](Bytes& b) { b.resize((b.size() + 31) / 32 * 32); };
        std::uint32_t seed = 37;
        auto random = [&] { seed = 1664525u * seed + 1013904223u; return std::byte(seed >> 24); };
        auto tensor = [&](std::string_view name, std::uint64_t cols, std::uint64_t rows = 1,
                          Type type = Type::float32) {
            align(payload);
            text(name);
            put(data, rows == 1 ? 1u : 2u);
            put(data, cols);
            if (rows != 1) put(data, rows);
            put(data, type);
            put(data, std::uint64_t(payload.size()));
            for (std::size_t r = 0; r < rows; ++r) {
                switch (type) {
                case Type::float32:
                    for (std::size_t i = 0; i < cols; ++i) {
                        const float x = static_cast<float>(std::to_integer<int>(random()) - 128);
                        put(payload, (rows == 1 ? 1.0f : 0.0f) + x / 1024.0f);
                    }
                    break;
                case Type::float16:
                    for (std::size_t i = 0; i < cols; ++i) {
                        put(payload, std::uint16_t(0x2800u + std::to_integer<unsigned>(random()) * 8));
                    }
                    break;
                case Type::q8_0:
                    put(payload, std::uint16_t(bad_embedding && r == 1 && name == "token_embd.weight"
                                                 ? 0x7c00 : 0x1400));
                    for (int i = 0; i < 32; ++i) payload.push_back(random());
                    break;
                case Type::q4_k:
                    put(payload, std::uint16_t{0x2000});
                    put(payload, std::uint16_t{0x2000});
                    payload.insert(payload.end(), 4, std::byte{1});
                    payload.insert(payload.end(), 4, std::byte{7});
                    payload.insert(payload.end(), 4, std::byte{0x71});
                    for (int i = 0; i < 128; ++i) payload.push_back(random());
                    break;
                case Type::q6_k:
                    for (int i = 0; i < 192; ++i) payload.push_back(random());
                    payload.insert(payload.end(), 16, std::byte{1});
                    put(payload, std::uint16_t(bad_down && r == 31 ? 0x7e00 : 0x1800));
                    break;
                }
            }
        };
        tensor("token_embd.weight", 32, 259, Type::q8_0);
        for (int i = 0; i < 2; ++i) {
            const auto p = "blk." + std::to_string(i) + ".";
            tensor(p + "attn_norm.weight", 32);
            tensor(p + "attn_q.weight", 32, 64, Type::q8_0);
            tensor(p + "attn_k.weight", 32, 32);
            tensor(p + "attn_v.weight", 32, 32, Type::float16);
            tensor(p + "attn_output.weight", 64, 32);
            tensor(p + "attn_q_norm.weight", 16);
            tensor(p + "attn_k_norm.weight", 16);
            tensor(p + "ffn_norm.weight", 32);
            tensor(p + "ffn_gate.weight", 32, 256, Type::q8_0);
            tensor(p + "ffn_up.weight", 32, 256);
            tensor(p + "ffn_down.weight", 256, 32, i ? Type::q6_k : Type::q4_k);
        }
        tensor("output_norm.weight", 32);
        if (separate) tensor("output.weight", 32, 259);
        align(data);
        data.insert(data.end(), payload.begin(), payload.end());
    }
};

// Small Q6_K-output fixture for the compact CUDA path. Embedding width 256 is
// one Q8_K block; the other dimensions stay small so CPU/CUDA integration can
// be checked without the 4B checkpoint.
struct Q6KFixture final : WeightMapping {
    using Bytes = std::vector<std::byte>;
    Bytes data;
    std::span<const std::byte> bytes() const noexcept override { return data; }

    explicit Q6KFixture(bool bad_scale = false) {
        using Type = lion::gguf::TensorType;
        using Meta = lion::gguf::MetadataType;
        auto put = [](Bytes& dest, auto value) {
            const auto bytes = std::as_bytes(std::span(&value, 1));
            dest.insert(dest.end(), bytes.begin(), bytes.end());
        };
        auto text = [&](std::string_view s) {
            put(data, std::uint64_t(s.size()));
            for (char ch : s) data.push_back(static_cast<std::byte>(ch));
        };
        auto field = [&](std::string_view name, auto value) {
            text(name);
            put(data, std::is_floating_point_v<decltype(value)> ? Meta::float32 : Meta::uint32);
            put(data, value);
        };
        put(data, 0x46554747u);
        put(data, 3u);
        put(data, 14ull);
        put(data, 13ull);
        text("general.architecture");
        put(data, Meta::string);
        text("qwen3");
        field("qwen3.context_length", 8192u);
        field("qwen3.embedding_length", 256u);
        field("qwen3.block_count", 1u);
        field("qwen3.feed_forward_length", 256u);
        field("qwen3.attention.head_count", 2u);
        field("qwen3.attention.head_count_kv", 1u);
        field("qwen3.attention.key_length", 16u);
        field("qwen3.attention.value_length", 16u);
        field("qwen3.rope.freq_base", 1'000'000.0f);
        field("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
        field("tokenizer.ggml.eos_token_id", 6u);
        text("tokenizer.ggml.add_bos_token");
        put(data, Meta::boolean);
        put(data, std::uint8_t{0});

        Bytes payload;
        auto align = [](Bytes& b) { b.resize((b.size() + 31) / 32 * 32); };
        std::uint32_t seed = 37;
        auto random = [&] {
            seed = 1664525u * seed + 1013904223u;
            return std::byte(seed >> 24);
        };
        auto tensor = [&](std::string_view name, std::uint64_t cols, std::uint64_t rows,
                          Type type) {
            align(payload);
            text(name);
            put(data, rows == 1 ? 1u : 2u);
            put(data, cols);
            if (rows != 1) put(data, rows);
            put(data, type);
            put(data, std::uint64_t(payload.size()));
            if (type == Type::float32) {
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t i = 0; i < cols; ++i) {
                        const float x = static_cast<float>(std::to_integer<int>(random()) - 128);
                        put(payload, (rows == 1 ? 1.0f : 0.0f) + x / 1024.0f);
                    }
                }
            } else {
                for (std::size_t r = 0; r < rows; ++r) {
                    std::array<std::uint8_t, 210> block{};
                    std::array<std::uint8_t, 256> quants{};
                    for (std::size_t i = 0; i < quants.size(); ++i) {
                        quants[i] = static_cast<std::uint8_t>((i * 7 + r * 11) % 64);
                    }
                    for (std::size_t half = 0; half < 2; ++half) {
                        const auto base = half * 128;
                        for (std::size_t lane = 0; lane < 32; ++lane) {
                            const auto a = quants[base + lane];
                            const auto b = quants[base + 32 + lane];
                            const auto c = quants[base + 64 + lane];
                            const auto d = quants[base + 96 + lane];
                            block[half * 64 + lane] =
                                static_cast<std::uint8_t>((a & 15U) | ((c & 15U) << 4));
                            block[half * 64 + lane + 32] =
                                static_cast<std::uint8_t>((b & 15U) | ((d & 15U) << 4));
                            block[128 + half * 32 + lane] = static_cast<std::uint8_t>(
                                (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6));
                        }
                    }
                    for (std::size_t group = 0; group < 16; ++group) {
                        const auto scale = static_cast<int>((group + r) % 7) - 3;
                        block[192 + group] = static_cast<std::uint8_t>(static_cast<std::int8_t>(scale));
                    }
                    const std::uint16_t half_scale =
                        bad_scale && r == 5 ? 0x7e00u : 0x3c00u;
                    block[208] = static_cast<std::uint8_t>(half_scale & 0xffU);
                    block[209] = static_cast<std::uint8_t>(half_scale >> 8);
                    payload.insert(payload.end(),
                                   reinterpret_cast<const std::byte*>(block.data()),
                                   reinterpret_cast<const std::byte*>(block.data() + block.size()));
                }
            }
        };
        tensor("token_embd.weight", 256, 7, Type::float32);
        tensor("blk.0.attn_norm.weight", 256, 1, Type::float32);
        tensor("blk.0.attn_q.weight", 256, 32, Type::float32);
        tensor("blk.0.attn_k.weight", 256, 16, Type::float32);
        tensor("blk.0.attn_v.weight", 256, 16, Type::float32);
        tensor("blk.0.attn_output.weight", 32, 256, Type::float32);
        tensor("blk.0.attn_q_norm.weight", 16, 1, Type::float32);
        tensor("blk.0.attn_k_norm.weight", 16, 1, Type::float32);
        tensor("blk.0.ffn_norm.weight", 256, 1, Type::float32);
        tensor("blk.0.ffn_gate.weight", 256, 256, Type::float32);
        tensor("blk.0.ffn_up.weight", 256, 256, Type::float32);
        tensor("blk.0.ffn_down.weight", 256, 256, Type::float32);
        tensor("output_norm.weight", 256, 1, Type::float32);
        tensor("output.weight", 256, 7, Type::q6_k);
        align(data);
        data.insert(data.end(), payload.begin(), payload.end());
    }
};

void compact_synthetic() {
    double peak = 0;
    auto compare_values = [&](std::span<const float> actual, std::span<const float> expected) {
        require(!actual.empty() && actual.size() == expected.size(), "Compact vector size");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(expected[i]) && std::isfinite(actual[i]), "Nonfinite compact state");
            const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
            peak = std::max(peak, error);
            require(error <= 1e-5 + 1e-5 * std::abs(expected[i]), "Compact FP32 mismatch");
        }
        require(std::ranges::max_element(actual) - actual.begin() ==
                std::ranges::max_element(expected) - expected.begin(), "Compact argmax");
    };
    constexpr std::size_t limit = 1 << 20;
    for (bool separate : {false, true}) {
        auto file = std::make_shared<Fixture>(separate);
        std::weak_ptr<const WeightMapping> lifetime = file;
        const auto w = load_weights(file->bytes(), limit);
        Session ref(w, 4);
        {
            const auto bytes = compact_workspace_bytes(load_compact_weights(file, limit), 4);
            // KV + activations + projection + attention + cache lengths, in bytes.
            require(bytes == (512 + 1107 + 512 + 160) * sizeof(float) +
                    16 * sizeof(double) + 2 * sizeof(std::size_t), "Compact budget accounting");
            CompactSession s(load_compact_weights(file, limit), 4, bytes);
            file.reset();
            require(!lifetime.expired() && s.last_hidden().empty(), "Compact ownership");
            auto match = [&](auto actual, auto expected) {
                require(s.size() == ref.size() && s.ended() == ref.ended(), "Compact state");
                compare_values(actual, expected);
                compare_values(s.last_hidden(), ref.last_hidden());
            };
            match(s.prefill(Ids{2, 0}), ref.prefill(Ids{2, 0}));
            const auto incremental = s.decode(1);
            const auto* logits = incremental.data();
            match(incremental, ref.decode(1));
            const std::vector<float> expected(incremental.begin(), incremental.end());
            rejects<std::out_of_range>([&] { (void)s.decode(259); });
            rejects<std::length_error>([&] { (void)s.prefill(Ids{1, 2}); });
            rejects<std::invalid_argument>([&] { (void)s.prefill({}); });
            require(s.size() == 3, "Bad request changed prefix");
            match(s.decode(257), ref.decode(257));
            require(s.decode(258).empty() && s.ended() && s.size() == 4, "Compact EOS");
            rejects<std::logic_error>([&] { (void)s.decode(1); });
            s.reset();
            require(!s.ended() && s.size() == 0 && s.last_hidden().empty(), "Compact reset");
            (void)s.prefill(Ids{258, 0});
            std::stop_source cancel;
            cancel.request_stop();
            rejects<ForwardCancelled>([&] { (void)s.decode(1, cancel.get_token()); });
            require(!s.ended() && !s.size() && s.last_hidden().empty(), "Compact cancellation");
            ref.reset();
            const auto chunk = s.prefill(Ids{2, 0, 1});
            require(chunk.data() == logits, "Logits buffer not reused");
            match(chunk, ref.prefill(Ids{2, 0, 1}));
            compare_values(chunk, expected);
        }
        require(lifetime.expired(), "Compact mapping leaked");
    }

    auto w = load_compact_weights(std::make_shared<Fixture>(false), limit);
    const auto bytes = compact_workspace_bytes(w, 4);
    rejects<std::length_error>([&] { CompactSession s(w, 4, bytes - 1); });
    rejects<std::invalid_argument>([&] {
        CompactSession s(w, 4, bytes, static_cast<OutputBackend>(99));
    });
    rejects<std::invalid_argument>([&] { CompactSession s(w, 0, limit); });
    rejects<std::length_error>([&] { CompactSession s(w, 4097, 1 << 24); });
    w.config.query_head_count = std::numeric_limits<std::size_t>::max() - 1;
    rejects<std::overflow_error>([&] { CompactSession s(w, 4, limit); });
    w.config.query_head_count = 4;
    w.layers.back().ffn_down = w.layers.front().ffn_up;
    rejects<std::invalid_argument>([&] { CompactSession s(w, 4, 0); });

    CompactSession retry(load_compact_weights(std::make_shared<Fixture>(true, true), limit), 4, bytes);
    rejects<Error>([&] { (void)retry.prefill(Ids{0, 1}); });
    require(!retry.size() && retry.decode(0).size() == 259, "Compact error recovery");
    CompactSession broken(load_compact_weights(std::make_shared<Fixture>(true, false, true), limit),
                          4, bytes);
    rejects<Error>([&] { (void)broken.decode(0); });
    require(!broken.size() && broken.last_hidden().empty(), "Partial layer state after error");
    std::cout << "Compact synthetic hidden/logits max_abs=" << peak << std::endl;
}

void cuda_synthetic() {
    const auto w = tiny();
    Session s(w, 3, OutputBackend::cuda);
    require(s.output_backend() == OutputBackend::cuda, "Unexpected CPU fallback");
    const auto first = s.prefill(Ids{0});
    require(first.size() == 3 && std::abs(first[0] - 2 / std::sqrt(2.5)) < 0.001 &&
            first[1] == 0 && first[2] == -first[0], "CUDA tied projection");
    const auto second = s.decode(1);
    const std::vector<float> saved(second.begin(), second.end());
    s.reset();
    require(std::ranges::equal(s.prefill(Ids{0, 1}), saved), "CUDA cache reset and reuse");
    std::stop_source cancel;
    cancel.request_stop();
    rejects<ForwardCancelled>([&] { (void)s.decode(0, cancel.get_token()); });
    require(s.size() == 0 && std::ranges::equal(s.prefill(Ids{0, 1}), saved), "CUDA cancellation");
    require(s.decode(2).empty() && s.ended(), "CUDA EOS");

    auto bad = tiny();
    bad.output = Tensor({2, 3}, {65504.f, 0, 0, 1, 0, 0});
    Session recover(bad, 2, OutputBackend::cuda);
    rejects<std::overflow_error>([&] { (void)recover.decode(0); });
    require(recover.size() == 0 && recover.decode(1)[0] == 0, "CUDA overflow recovery");
    auto outside = tiny();
    outside.output = Tensor({2, 3}, {0, 1, 1, 0, 0, 65536.f});
    rejects<std::overflow_error>([&] { Session invalid(outside, 1, OutputBackend::cuda); });
    outside.output->data()[5] = std::numeric_limits<float>::quiet_NaN();
    rejects<std::overflow_error>([&] { Session invalid(outside, 1, OutputBackend::cuda); });
    auto huge = tiny();
    huge.config.query_head_count = std::numeric_limits<std::size_t>::max();
    rejects<std::overflow_error>([&] { Session invalid(huge, 1, OutputBackend::cuda); });
}

void compact_cuda_synthetic() {
    constexpr std::size_t limit = 1 << 20;
    auto file = std::make_shared<Q6KFixture>();
    const auto w = load_compact_weights(file, limit);
    const auto cpu_bytes = compact_workspace_bytes(w, 4);
    const auto rows = w.output_weight().rows();
    const auto columns = w.config.embedding_length;
    const auto packed_bytes = (columns / detail::q8_k_elements) * sizeof(detail::Q8KBlock);
    const auto staging = rows * sizeof(float) + packed_bytes;

    rejects<std::length_error>([&] {
        CompactSession s(w, 4, cpu_bytes, OutputBackend::cuda);
    });
    rejects<std::length_error>([&] {
        CompactSession s(w, 4, cpu_bytes + staging - 1, OutputBackend::cuda);
    });
    CompactSession gpu(w, 4, cpu_bytes + staging, OutputBackend::cuda);
    require(gpu.output_backend() == OutputBackend::cuda, "Compact CUDA fallback");
    CompactSession ref(w, 4, cpu_bytes);

    auto expected_logits = [&] {
        const auto hidden = ref.last_hidden();
        require(hidden.size() == columns, "Compact CUDA hidden size");
        std::vector<float> gamma(columns);
        w.final_norm.decode(0, 0, gamma);
        double sum_sq = 0.0;
        for (float value : hidden) {
            const double v = value;
            sum_sq += v * v;
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(columns) +
                                     static_cast<double>(w.config.rms_norm_epsilon));
        std::vector<float> norm(columns);
        for (std::size_t i = 0; i < columns; ++i) {
            norm[i] = static_cast<float>(static_cast<double>(gamma[i]) *
                                         (static_cast<double>(hidden[i]) / rms));
        }
        std::vector<detail::Q8KBlock> packed(columns / detail::q8_k_elements);
        require(detail::quantize_q8_k(norm, packed) == detail::Q8KStatus::success,
                "Compact CUDA reference packing");
        std::vector<float> expected(rows);
        for (std::size_t row = 0; row < rows; ++row) {
            require(detail::dot_q6_k_q8_k(w.output_weight().encoded_row(row), packed,
                                          expected[row]), "Compact CUDA reference dot");
        }
        return expected;
    };
    double peak = 0.0;
    auto match = [&](std::span<const float> actual) {
        const auto expected = expected_logits();
        require(actual.size() == expected.size(), "Compact CUDA logits size");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(actual[i]) && std::isfinite(expected[i]),
                    "Nonfinite compact CUDA logit");
            const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
            peak = std::max(peak, error);
            require(error <= 2e-4 + 1e-5 * std::abs(static_cast<double>(expected[i])),
                    "Compact CUDA Q6_K mismatch");
        }
        const auto actual_max = std::ranges::max_element(actual) - actual.begin();
        require(actual_max == std::ranges::max_element(expected) - expected.begin(),
                "Compact CUDA argmax");
    };

    const Ids first_ids{0, 1};
    const auto first = gpu.prefill(first_ids);
    (void)ref.prefill(first_ids);
    require(gpu.size() == 2 && ref.size() == 2 && gpu.output_backend() == OutputBackend::cuda,
            "Compact CUDA prefill state");
    match(first);
    const std::vector<float> saved(first.begin(), first.end());
    const auto* logits_ptr = first.data();

    gpu.reset();
    ref.reset();
    const auto repeated = gpu.prefill(first_ids);
    (void)ref.prefill(first_ids);
    require(std::ranges::equal(repeated, saved), "Compact CUDA reset/reuse");
    require(repeated.data() == logits_ptr, "Compact CUDA logits buffer reuse");
    match(repeated);

    const auto next = gpu.decode(2);
    (void)ref.decode(2);
    match(next);
    rejects<std::out_of_range>([&] { (void)gpu.decode(7); });
    rejects<std::invalid_argument>([&] { (void)gpu.prefill({}); });
    require(gpu.size() == 3 && gpu.output_backend() == OutputBackend::cuda,
            "Invalid request changed compact CUDA state");

    std::stop_source cancel;
    cancel.request_stop();
    rejects<ForwardCancelled>([&] { (void)gpu.decode(0, cancel.get_token()); });
    require(gpu.size() == 0 && !gpu.ended() && gpu.last_hidden().empty() &&
            gpu.output_backend() == OutputBackend::cuda, "Compact CUDA cancellation");
    ref.reset();
    const auto after_cancel = gpu.prefill(Ids{3, 4});
    (void)ref.prefill(Ids{3, 4});
    match(after_cancel);

    require(gpu.decode(w.config.eos_token_id).empty() && gpu.ended(), "Compact CUDA EOS");
    require(ref.decode(w.config.eos_token_id).empty() && ref.ended(), "Compact CPU EOS");
    rejects<std::logic_error>([&] { (void)gpu.decode(0); });
    gpu.reset();
    ref.reset();
    require(!gpu.ended() && gpu.size() == 0, "Compact CUDA reset after EOS");
    const auto after_eos = gpu.decode(5);
    (void)ref.decode(5);
    match(after_eos);

    auto bad_file = std::make_shared<Q6KFixture>(true);
    const auto bad_w = load_compact_weights(bad_file, limit);
    const auto bad_bytes = compact_workspace_bytes(bad_w, 2);
    CompactSession bad(bad_w, 2, bad_bytes + 4096, OutputBackend::cuda);
    rejects<std::runtime_error>([&] { (void)bad.prefill(Ids{0}); });
    require(bad.size() == 0 && !bad.ended() && bad.output_backend() == OutputBackend::cuda,
            "Compact CUDA failure recovery state");
    rejects<std::runtime_error>([&] { (void)bad.decode(0); });
    require(bad.output_backend() == OutputBackend::cuda, "Compact CUDA silently fell back");

    auto float_file = std::make_shared<Fixture>(true);
    const auto float_w = load_compact_weights(float_file, limit);
    const auto float_bytes = compact_workspace_bytes(float_w, 4);
    rejects<std::invalid_argument>([&] {
        CompactSession s(float_w, 4, float_bytes + 4096, OutputBackend::cuda);
    });
    std::cout << "Compact CUDA synthetic rows=" << rows << " peak=" << peak << std::endl;
}

void compare_cuda(const fs::path& path) {
    const auto w = load_real(path);
    require(w.config.vocab_size == vocab && w.has_explicit_output(), "Wrong CUDA fixture");
    Session cpu(w, 128, OutputBackend::cpu);
    Session gpu(w, 128, OutputBackend::cuda);
    const Ids prompts[] = {{785, 3974, 13876, 38835}, {9707}, {785, 6722, 315, 9625, 374}};
    std::size_t matches = 0, violations = 0, compared = 0;
    double peak = 0, worst_rms = 0;
    std::cout << std::setprecision(10);
    for (std::size_t p = 0; p < std::size(prompts); ++p) {
        cpu.reset();
        gpu.reset();
        TokenId next{};
        for (std::size_t step = 0; step < 5; ++step) {
            const auto target = step ? cpu.decode(next) : cpu.prefill(prompts[p]);
            const auto actual = step ? gpu.decode(next) : gpu.prefill(prompts[p]);
            require(target.size() == vocab && actual.size() == vocab &&
                    cpu.size() == gpu.size(), "Invalid CPU/CUDA session state");
            double maximum = 0, squares = 0;
            std::size_t bad = 0;
            for (std::size_t i = 0; i < vocab; ++i) {
                require(std::isfinite(target[i]) && std::isfinite(actual[i]), "Nonfinite logits");
                const double error = std::abs(static_cast<double>(target[i]) - actual[i]);
                maximum = std::max(maximum, error);
                squares += error * error;
                bad += error > cuda_abs_tol + cuda_rel_tol * std::abs(target[i]);
            }
            const double rms = std::sqrt(squares / vocab);
            peak = std::max(peak, maximum);
            worst_rms = std::max(worst_rms, rms);
            violations += bad;
            compared += vocab;
            std::size_t a{}, b{};
            using lion::sampling::greedy_sample;
            using lion::sampling::SamplerStatus;
            require(greedy_sample(target, &a) == SamplerStatus::Success &&
                    greedy_sample(actual, &b) == SamplerStatus::Success, "CPU/CUDA greedy failed");
            matches += a == b;
            next = static_cast<TokenId>(a); // keep the same prefix even on divergence
            std::cout << p << '/' << step << (step ? " decode" : " prefill")
                      << " cpu=" << a << " cuda=" << b << " max_abs=" << maximum
                      << " rmse=" << rms << " bad=" << bad << std::endl;
        }
    }
    std::cout << "CPU/CUDA logits=" << compared << " greedy=" << matches << "/15 max_abs="
              << peak << " worst_rmse=" << worst_rms << " bad=" << violations << std::endl;
    require(matches == 15 && !violations && worst_rms <= cuda_rms_tol, "CPU/CUDA mismatch");
}

class FileMapping final : public WeightMapping {
    struct Close {
        void operator()(void* handle) const noexcept {
            if (handle && handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
        }
    };
    struct Unmap {
        void operator()(const std::byte* view) const noexcept {
            if (view) UnmapViewOfFile(view);
        }
    };
public:
    explicit FileMapping(const fs::path& path) {
        std::unique_ptr<void, Close> file;
        file.reset(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
        require(file.get() && file.get() != INVALID_HANDLE_VALUE, "Cannot open compact model");
        LARGE_INTEGER size{};
        require(GetFileSizeEx(file.get(), &size) && size.QuadPart > 0, "Cannot size compact model");
        size_ = static_cast<std::size_t>(size.QuadPart);
        std::unique_ptr<void, Close> mapping;
        mapping.reset(CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr));
        require(mapping.get() != nullptr, "Cannot map compact model");
        view_.reset(static_cast<const std::byte*>(
            MapViewOfFile(mapping.get(), FILE_MAP_READ, 0, 0, size_)));
        require(view_.get() != nullptr, "Cannot view compact model");
        mapping_ = std::move(mapping);
        file_ = std::move(file);
    }
    std::span<const std::byte> bytes() const noexcept override {
        return {view_.get(), size_};
    }
private:
    std::unique_ptr<const std::byte, Unmap> view_;
    std::unique_ptr<void, Close> mapping_;
    std::unique_ptr<void, Close> file_;
    std::size_t size_ = 0;
};

struct OracleRow {
    TokenId input = 0;
    TokenId greedy = 0;
    bool eos = false;
};

struct OracleCase {
    std::string name;
    std::vector<TokenId> prompt;
    std::vector<OracleRow> rows;
    std::vector<float> reference;
};

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream input(line);
    std::string field;
    while (std::getline(input, field, '\t')) fields.push_back(field);
    return fields;
}

TokenId parse_token(const std::string& text) {
    return static_cast<TokenId>(std::stoull(text));
}

OracleCase read_oracle_case(const fs::path& dir, const std::string& name) {
    OracleCase result;
    result.name = name;
    std::ifstream tsv(dir / (name + ".tsv"));
    require(tsv.is_open(), "Cannot open oracle TSV");
    std::string line;
    require(bool(std::getline(tsv, line)), "Missing oracle metadata");
    const auto meta = split_tabs(line);
    require(meta.size() >= 4 && meta[0] == "prompt_tokens" && meta[2] == "eos_id",
            "Invalid oracle metadata");
    const auto prompt_tokens = std::stoull(meta[1]);
    require(bool(std::getline(tsv, line)), "Missing oracle input IDs");
    const auto ids = split_tabs(line);
    require(ids.size() == 2 && ids[0] == "input_ids", "Invalid oracle input IDs");
    std::istringstream id_stream(ids[1]);
    std::string id_text;
    while (std::getline(id_stream, id_text, ',')) result.prompt.push_back(parse_token(id_text));
    require(result.prompt.size() == prompt_tokens, "Oracle prompt token count");
    require(bool(std::getline(tsv, line)) &&
            (line == "step\tinput_id\tgreedy_id\tpiece\tis_eos" ||
             line == "step\tinput_id\tgreedy_id\tpiece\tis_eos\tmax_full_prefix_difference"),
            "Invalid oracle header");
    while (std::getline(tsv, line)) {
        const auto fields = split_tabs(line);
        require(fields.size() >= 5 && std::stoull(fields[0]) == result.rows.size(),
                "Invalid oracle row");
        const auto eos = std::stoul(fields[4]);
        require(eos <= 1, "Invalid oracle EOS flag");
        result.rows.push_back({parse_token(fields[1]), parse_token(fields[2]), eos != 0});
    }
    require(!result.rows.empty(), "Empty oracle case");
    const auto logits_path = dir / (name + ".f32");
    require(fs::file_size(logits_path) == result.rows.size() * vocab * sizeof(float),
            "Invalid oracle logits size");
    result.reference.resize(result.rows.size() * vocab);
    std::ifstream logits(logits_path, std::ios::binary);
    require(logits.is_open(), "Cannot open oracle logits");
    logits.read(reinterpret_cast<char*>(result.reference.data()),
                static_cast<std::streamsize>(result.reference.size() * sizeof(float)));
    require(logits.good(), "Cannot read oracle logits");
    return result;
}

void compact_cuda_oracle(const fs::path& model, const fs::path& oracle_dir,
                         const fs::path& out_dir) {
    std::vector<OracleCase> cases;
    for (const char* name : {"hello", "math"}) cases.push_back(read_oracle_case(oracle_dir, name));
    if (!out_dir.empty()) fs::create_directories(out_dir);
    auto mapping = std::make_shared<FileMapping>(model);
    const auto weights = load_compact_weights(mapping, 4ULL << 30);
    require(weights.config.vocab_size == vocab, "Wrong compact oracle fixture");
    constexpr std::size_t capacity = 512;
    const auto workspace = compact_workspace_bytes(weights, capacity);
    const auto budget = workspace + (8ULL << 20);
#ifdef LION_QWEN3_TEST_CUDA
    auto vram_free = [] {
        require(cudaFree(nullptr) == cudaSuccess, "CUDA context initialization failed");
        std::size_t free_bytes = 0, total_bytes = 0;
        require(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess,
                "CUDA VRAM query failed");
        return free_bytes;
    };
    const auto vram_baseline = vram_free();
    std::size_t vram_allocated = 0;
    {
        CompactSession probe(weights, capacity, budget, OutputBackend::cuda);
        require(probe.output_backend() == OutputBackend::cuda, "Compact CUDA probe fallback");
        vram_allocated = vram_free();
        require(vram_allocated + (300ULL << 20) <= vram_baseline,
                "Compact CUDA weight allocation missing");
    }
    const auto vram_released = vram_free();
    std::cout << "Compact CUDA RAII vram_baseline=" << vram_baseline
              << " vram_allocated=" << vram_allocated << " delta="
              << (vram_baseline - vram_allocated) << " vram_released=" << vram_released
              << std::endl;
    require(vram_released + (32ULL << 20) >= vram_baseline,
            "Compact CUDA VRAM leak after session destruction");
#endif
    double overall_max = 0.0, worst_rms = 0.0;
    std::size_t rows_checked = 0;
    std::vector<float> first_row;
    std::cout << std::setprecision(10);
    {
    CompactSession session(weights, capacity, budget, OutputBackend::cuda);
    require(session.output_backend() == OutputBackend::cuda, "Unexpected compact CPU fallback");
    for (const auto& c : cases) {
        session.reset();
        require(!session.ended() && session.size() == 0 && session.output_backend() == OutputBackend::cuda,
                "Compact CUDA oracle reset");
        std::ofstream native;
        if (!out_dir.empty()) {
            native.open(out_dir / (c.name + ".f32"), std::ios::binary | std::ios::trunc);
            require(native.is_open(), "Cannot create native oracle logits");
        }
        for (std::size_t step = 0; step < c.rows.size(); ++step) {
            std::span<const float> logits;
            if (step == 0) {
                require(c.rows[0].input == c.prompt.back(), "Oracle prompt boundary");
                logits = session.prefill(c.prompt);
            } else {
                require(c.rows[step].input == c.rows[step - 1].greedy, "Oracle input continuity");
                require(c.rows[step - 1].greedy != 151645, "Oracle decoded after EOS");
                logits = session.decode(c.rows[step - 1].greedy);
            }
            require(logits.size() == vocab && session.size() == c.prompt.size() + step,
                    "Compact CUDA oracle session state");
            if (c.name == "hello" && step == 0) {
                first_row.assign(logits.begin(), logits.end());
                require(session.output_backend() == OutputBackend::cuda, "Compact CUDA oracle backend");
            }
            double max_abs_row = 0.0, squared = 0.0;
            std::size_t bad = 0;
            const auto* expected = c.reference.data() + step * vocab;
            for (std::size_t i = 0; i < vocab; ++i) {
                const double reference = expected[i];
                const double actual = logits[i];
                require(std::isfinite(reference) && std::isfinite(actual),
                        "Nonfinite compact CUDA oracle logit");
                const double error = std::abs(actual - reference);
                max_abs_row = std::max(max_abs_row, error);
                squared += error * error;
                if (error > abs_tol + rel_tol * std::abs(reference)) ++bad;
            }
            const double rms = std::sqrt(squared / static_cast<double>(vocab));
            std::size_t greedy = 0;
            require(lion::sampling::greedy_sample(logits, &greedy) ==
                    lion::sampling::SamplerStatus::Success, "Compact CUDA oracle greedy failed");
            require(greedy == c.rows[step].greedy, "Compact CUDA oracle greedy ID mismatch");
            require(static_cast<std::size_t>(std::ranges::max_element(logits.begin(), logits.end()) -
                                             logits.begin()) == c.rows[step].greedy,
                    "Compact CUDA oracle argmax mismatch");
            require(bad == 0, "Compact CUDA oracle tolerance violation");
            require(rms <= rms_tol, "Compact CUDA oracle RMSE violation");
            overall_max = std::max(overall_max, max_abs_row);
            worst_rms = std::max(worst_rms, rms);
            ++rows_checked;
            if (native) {
                native.write(reinterpret_cast<const char*>(logits.data()),
                             static_cast<std::streamsize>(logits.size() * sizeof(float)));
            }
            std::cout << c.name << '/' << step << " ids=" << (c.prompt.size() + step)
                      << " max_abs=" << max_abs_row << " rmse=" << rms
                      << " greedy=" << greedy << (c.rows[step].eos ? " EOS" : "") << std::endl;
        }
        require(c.rows.back().eos, "Oracle final step is not EOS");
        require(session.decode(c.rows.back().greedy).empty() && session.ended(),
                "Compact CUDA oracle EOS");
        rejects<std::logic_error>([&] { (void)session.decode(0); });
        if (native) {
            native.flush();
            require(native.good(), "Cannot flush native oracle logits");
        }
    }
    session.reset();
    const auto repeated = session.prefill(cases[0].prompt);
    require(std::ranges::equal(repeated, first_row), "Compact CUDA oracle reset/reuse");
    require(rows_checked == 8, "Oracle row count");
    }
#ifdef LION_QWEN3_TEST_CUDA
    const auto vram_after_run = vram_free();
    std::cout << "Compact CUDA RAII after run vram_free=" << vram_after_run << std::endl;
    require(vram_after_run + (32ULL << 20) >= vram_baseline,
            "Compact CUDA VRAM leak after oracle run");
#endif
    std::cout << "Compact CUDA oracle passed: cases=2 rows=" << rows_checked
              << " max_abs=" << overall_max << " worst_rmse=" << worst_rms
              << " violations=0 argmax/IDs/EOS matched" << std::endl;
}

struct MoeReplay {
    std::vector<float> logits;
    std::vector<TokenId> greedy;
};

void preflight_moe_memory(std::uint64_t mapped, std::uint64_t required,
                          const char* phase) {
    constexpr std::uint64_t system_reserve = 2ULL << 30;
    MEMORYSTATUSEX memory{sizeof(memory)};
    require(GlobalMemoryStatusEx(&memory), "MoE preflight memory query failed");
    const auto after_mapping = memory.ullAvailPhys > mapped ? memory.ullAvailPhys - mapped : 0;
    const auto private_free = std::min<std::uint64_t>(after_mapping, memory.ullAvailPageFile);
    require(required <= std::numeric_limits<std::uint64_t>::max() - system_reserve,
            "MoE preflight size overflow");
    const auto total = required + system_reserve;
    std::cout << "MoE preflight phase=" << phase
              << " free_physical=" << memory.ullAvailPhys
              << " free_commit=" << memory.ullAvailPageFile
              << " mapped=" << mapped << " required_with_system_reserve=" << total
              << " private_free_after_mapping=" << private_free << std::endl;
    require(private_free >= total, "MoE preflight insufficient memory; refusing model execution");
}

MoeReplay run_moe_replay(CompactSession& session, const OracleCase& c,
                         OutputBackend backend, const fs::path& output) {
    require(session.output_backend() == backend, "MoE replay backend mismatch");
    std::ofstream native(output, std::ios::binary | std::ios::trunc);
    require(native.is_open(), "Cannot create MoE replay logits");
    MoeReplay result;
    result.logits.resize(c.rows.size() * vocab);
    result.greedy.reserve(c.rows.size());
    const auto label = backend == OutputBackend::cuda ? "cuda" : "cpu";
    for (std::size_t step = 0; step < c.rows.size(); ++step) {
        std::span<const float> logits;
        if (step == 0) {
            require(c.rows[0].input == c.prompt.back(), "MoE oracle prompt boundary");
            logits = session.prefill(c.prompt);
        } else {
            require(c.rows[step].input == c.rows[step - 1].greedy,
                    "MoE oracle input continuity");
            logits = session.decode(c.rows[step - 1].greedy);
        }
        require(logits.size() == vocab && session.size() == c.prompt.size() + step,
                "MoE replay session state");
        require(!session.ended() && !c.rows[step].eos, "Unexpected EOS in five-step MoE replay");
        native.write(reinterpret_cast<const char*>(logits.data()),
                     static_cast<std::streamsize>(logits.size() * sizeof(float)));
        require(native.good(), "Cannot write MoE replay logits");
        std::copy(logits.begin(), logits.end(), result.logits.begin() + step * vocab);
        const auto nonfinite = std::ranges::count_if(logits, [](float value) {
            return !std::isfinite(value);
        });
        require(nonfinite == 0, "Nonfinite MoE replay logit");
        std::size_t greedy = 0;
        require(lion::sampling::greedy_sample(logits, &greedy) ==
                lion::sampling::SamplerStatus::Success, "MoE replay greedy failed");
        require(greedy == static_cast<std::size_t>(std::ranges::max_element(logits) - logits.begin()),
                "MoE replay argmax mismatch");
        result.greedy.push_back(static_cast<TokenId>(greedy));
        std::cout << label << " step=" << step << " input_id=" << c.rows[step].input
                  << " argmax=" << greedy << " oracle_id=" << c.rows[step].greedy
                  << " eos=0 nonfinite=0" << std::endl;
    }
    native.flush();
    require(native.good(), "Cannot flush MoE replay logits");
    const auto eos = session.decode(151645);
    require(eos.empty() && session.ended(), "MoE replay EOS handling failed");
    std::cout << label << " EOS decode accepted after five measured steps" << std::endl;
    return result;
}

struct LogitError {
    double max_abs = 0.0;
    double squared = 0.0;
    std::size_t values = 0;
    std::size_t violations = 0;
    std::size_t nonfinite = 0;

    double rmse() const { return values ? std::sqrt(squared / values) : 0.0; }
};

LogitError logit_error(std::span<const float> actual, std::span<const float> reference) {
    require(actual.size() == reference.size() && actual.size() == vocab,
            "MoE comparison shape mismatch");
    LogitError result;
    for (std::size_t i = 0; i < vocab; ++i) {
        ++result.values;
        if (!std::isfinite(actual[i]) || !std::isfinite(reference[i])) {
            ++result.nonfinite;
            ++result.violations;
            continue;
        }
        const double error = std::abs(static_cast<double>(actual[i]) - reference[i]);
        result.max_abs = std::max(result.max_abs, error);
        result.squared += error * error;
        if (error > abs_tol + rel_tol * std::abs(reference[i])) ++result.violations;
    }
    return result;
}

void merge_error(LogitError& total, const LogitError& row) {
    total.max_abs = std::max(total.max_abs, row.max_abs);
    total.squared += row.squared;
    total.values += row.values;
    total.violations += row.violations;
    total.nonfinite += row.nonfinite;
}

void print_moe_error(const LogitError& error, const char* comparison, std::size_t step) {
    std::cout << "compare=" << comparison << " step=" << step
              << " max_abs=" << error.max_abs << " rmse=" << error.rmse()
              << " violations=" << error.violations << " nonfinite=" << error.nonfinite
              << " tolerance=2e-4+1e-5*abs(reference) rms_tolerance=5e-5" << std::endl;
}

void compact_moe_output_cuda(const fs::path& model, const fs::path& oracle_dir,
                             const fs::path& out_dir) {
#ifndef LION_QWEN3_TEST_CUDA
    require(false, "MoE CUDA output replay requires a CUDA build");
#else
    constexpr std::uint64_t expected_model_bytes = 18'556'686'240ULL;
    constexpr std::size_t capacity = 512;
    const auto mapped = fs::file_size(model);
    require(mapped == expected_model_bytes, "Unexpected MoE GGUF size");
    preflight_moe_memory(mapped, 256ULL * std::min<std::uint64_t>(mapped, 8ULL << 20),
                         "header");
    auto mapping = std::make_shared<FileMapping>(model);
    const auto weights = load_compact_weights(mapping, 32ULL << 30);
    require(weights.is_moe() && weights.config.block_count == 48 &&
            weights.config.embedding_length == 2048 && weights.config.expert_count == 128 &&
            weights.config.expert_used_count == 8 && weights.config.expert_feed_forward_length == 768,
            "Unexpected MoE geometry");
    require(weights.has_explicit_output() &&
            weights.output_weight().type() == lion::gguf::TensorType::q6_k &&
            weights.output_weight().rows() == vocab && weights.output_weight().columns() == 2048,
            "MoE output.weight is not the supported Q6_K matrix");
    const auto workspace = compact_workspace_bytes(weights, capacity);
    const auto staging = vocab * sizeof(float);
    constexpr std::size_t scratch = 16ULL << 20;
    require(workspace <= std::numeric_limits<std::size_t>::max() - staging - scratch,
            "MoE workspace overflow");
    const auto budget = workspace + staging + scratch;
    preflight_moe_memory(mapped, budget, "cpu_and_cuda_sessions");

    const auto c = read_oracle_case(oracle_dir, "fox");
    require(c.prompt == Ids{785, 3974, 13876, 38835, 319} && c.rows.size() == 5,
            "Unexpected five-step MoE oracle");
    fs::create_directories(out_dir);

    MoeReplay cpu;
    {
        CompactSession session(weights, capacity, budget, OutputBackend::cpu);
        cpu = run_moe_replay(session, c, OutputBackend::cpu, out_dir / "cpu.f32");
    }

    auto vram_free = [] {
        require(cudaFree(nullptr) == cudaSuccess, "CUDA context initialization failed");
        std::size_t free_bytes = 0, total_bytes = 0;
        require(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess,
                "MoE CUDA VRAM query failed");
        return free_bytes;
    };
    const auto vram_baseline = vram_free();
    std::size_t vram_allocated = 0;
    std::size_t vram_after_run = 0;
    MoeReplay cuda;
    {
        CompactSession session(weights, capacity, budget, OutputBackend::cuda);
        require(session.output_backend() == OutputBackend::cuda, "MoE CUDA silently fell back");
        vram_allocated = vram_free();
        require(vram_allocated + weights.output_weight().encoded_payload().size() <= vram_baseline,
                "MoE CUDA output allocation missing");
        cuda = run_moe_replay(session, c, OutputBackend::cuda, out_dir / "cuda.f32");
        vram_after_run = vram_free();
    }
    const auto vram_released = vram_free();
    require(vram_released + (32ULL << 20) >= vram_baseline,
            "MoE CUDA VRAM leak after session destruction");
    std::cout << "MoE CUDA VRAM baseline_free=" << vram_baseline
              << " allocated_free=" << vram_allocated
              << " allocation_delta=" << (vram_baseline - vram_allocated)
              << " after_run_free=" << vram_after_run
              << " released_free=" << vram_released
              << " release_delta=" << (vram_baseline - vram_released) << std::endl;

    // This cut gates only output.weight CPU x CUDA. External numeric parity is
    // printed with the same approved tolerance but remains a separate E gate.
    std::ofstream comparison(out_dir / "comparison.tsv", std::ios::trunc);
    require(comparison.is_open(), "Cannot create MoE comparison TSV");
    comparison << "step\tinput_id\toracle_id\tcpu_id\tcuda_id\teos\t"
                  "cpu_cuda_max_abs\tcpu_cuda_rmse\tcpu_cuda_violations\t"
                  "cpu_oracle_max_abs\tcpu_oracle_rmse\tcpu_oracle_violations\t"
                  "cuda_oracle_max_abs\tcuda_oracle_rmse\tcuda_oracle_violations\tnonfinite\n";
    comparison << std::setprecision(10);
    LogitError total_cpu_cuda, total_cpu_oracle, total_cuda_oracle;
    for (std::size_t step = 0; step < c.rows.size(); ++step) {
        const auto cpu_row = std::span(cpu.logits).subspan(step * vocab, vocab);
        const auto cuda_row = std::span(cuda.logits).subspan(step * vocab, vocab);
        const auto oracle_row = std::span(c.reference).subspan(step * vocab, vocab);
        const auto cpu_cuda = logit_error(cuda_row, cpu_row);
        const auto cpu_oracle = logit_error(cpu_row, oracle_row);
        const auto cuda_oracle = logit_error(cuda_row, oracle_row);
        print_moe_error(cpu_cuda, "cpu_cuda_gate", step);
        print_moe_error(cpu_oracle, "cpu_oracle_diagnostic", step);
        print_moe_error(cuda_oracle, "cuda_oracle_diagnostic", step);
        comparison << step << '\t' << c.rows[step].input << '\t' << c.rows[step].greedy
                   << '\t' << cpu.greedy[step] << '\t' << cuda.greedy[step] << "\t0\t"
                   << cpu_cuda.max_abs << '\t' << cpu_cuda.rmse() << '\t' << cpu_cuda.violations << '\t'
                   << cpu_oracle.max_abs << '\t' << cpu_oracle.rmse() << '\t' << cpu_oracle.violations << '\t'
                   << cuda_oracle.max_abs << '\t' << cuda_oracle.rmse() << '\t' << cuda_oracle.violations
                   << '\t' << (cpu_cuda.nonfinite + cpu_oracle.nonfinite + cuda_oracle.nonfinite) << '\n';
        require(cpu_cuda.nonfinite == 0 && cpu_cuda.violations == 0 && cpu_cuda.rmse() <= rms_tol,
                "MoE CPU x CUDA logits exceed the approved compact-output tolerance");
        require(cpu.greedy[step] == c.rows[step].greedy &&
                cuda.greedy[step] == c.rows[step].greedy,
                "MoE replay greedy ID differs from fixed oracle");
        merge_error(total_cpu_cuda, cpu_cuda);
        merge_error(total_cpu_oracle, cpu_oracle);
        merge_error(total_cuda_oracle, cuda_oracle);
    }
    comparison.flush();
    require(comparison.good(), "Cannot flush MoE comparison TSV");
    const bool external_numeric_pass =
        total_cpu_oracle.violations == 0 && total_cpu_oracle.nonfinite == 0 &&
        total_cpu_oracle.rmse() <= rms_tol && total_cuda_oracle.violations == 0 &&
        total_cuda_oracle.nonfinite == 0 && total_cuda_oracle.rmse() <= rms_tol;
    std::cout << std::setprecision(10)
              << "E-CUDA-output passed: steps=5 logits=" << total_cpu_cuda.values
              << " cpu_cuda_max_abs=" << total_cpu_cuda.max_abs
              << " cpu_cuda_rmse=" << total_cpu_cuda.rmse()
              << " cpu_oracle_max_abs=" << total_cpu_oracle.max_abs
              << " cpu_oracle_rmse=" << total_cpu_oracle.rmse()
              << " cuda_oracle_max_abs=" << total_cuda_oracle.max_abs
              << " cuda_oracle_rmse=" << total_cuda_oracle.rmse()
              << " cpu_cuda_violations=0 nonfinite=0 argmax/IDs/EOS matched"
              << " external_oracle_numeric_pass=" << (external_numeric_pass ? 1 : 0)
              << " scope=output.weight_only_not_experts_router_attention_KV" << std::endl;
#endif
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        synthetic();
        compact_synthetic();
        std::cout << "Synthetic tests passed" << std::endl;
        if (argc == 2 && std::wstring_view(argv[1]) == L"--expect-no-cuda") {
            const auto w = tiny();
            rejects<std::runtime_error>([&] { Session s(w, 1, OutputBackend::cuda); });
            auto compact_file = std::make_shared<Q6KFixture>();
            const auto compact = load_compact_weights(compact_file, 1 << 20);
            const auto bytes = compact_workspace_bytes(compact, 4);
            rejects<std::runtime_error>([&] {
                CompactSession s(compact, 4, bytes + 4096, OutputBackend::cuda);
            });
            std::cout << "CUDA unavailable as expected\n";
        } else if ((argc == 2 || argc == 3) && std::wstring_view(argv[1]) == L"--cuda") {
            cuda_synthetic();
            compact_cuda_synthetic();
            std::cout << "CUDA synthetic tests passed" << std::endl;
            if (argc == 3) compare_cuda(argv[2]);
        } else if ((argc == 4 || argc == 5) &&
                   std::wstring_view(argv[1]) == L"--compact-cuda") {
            compact_cuda_oracle(argv[2], argv[3],
                                argc == 5 ? fs::path(argv[4]) : fs::path());
        } else if (argc == 5 && std::wstring_view(argv[1]) == L"--moe-output-cuda") {
            compact_moe_output_cuda(argv[2], argv[3], argv[4]);
        } else if (argc == 4 || argc == 5) {
            compare(argv[1], argv[2], argv[3], argc == 5 ? argv[4] : L"");
        } else {
            require(argc == 1, "Usage: forward_test [--cuda [model.gguf] | --expect-no-cuda | "
                               "--compact-cuda model.gguf oracle_dir [output_dir] | "
                               "--moe-output-cuda model.gguf oracle_dir output_dir | "
                               "model.gguf reference_dir output_dir [tokenizer_dir]]");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
