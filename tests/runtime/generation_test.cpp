#include "lion/generation.hpp"
#include "lion/gguf.hpp"
#include "../../engine/runtime/model_io.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace lion::runtime;
using lion::TokenId;
using Path = std::filesystem::path;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<class Error, class F>
void rejects(F&& f) {
    try { f(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected exception was not raised");
}

// Metadata only. No checkpoint, descriptors or materialized weights.
void dense_profiles() {
    using namespace lion::gguf;
    Header h;
    h.version = 3;
    auto set = [&](const std::string& key, MetadataScalar value) {
        for (auto& entry : h.metadata) {
            if (entry.key == key) {
                entry.value = std::move(value);
                return;
            }
        }
        h.metadata.push_back({key, std::move(value)});
    };
    set("general.architecture", std::string{"qwen3"});
    set("qwen3.context_length", 40960u);
    set("qwen3.block_count", 28u);
    set("qwen3.embedding_length", 1024u);
    set("qwen3.feed_forward_length", 3072u);
    set("qwen3.attention.head_count", 16u);
    set("qwen3.attention.head_count_kv", 8u);
    set("qwen3.attention.key_length", 128u);
    set("qwen3.attention.value_length", 128u);
    set("qwen3.rope.freq_base", 1000000.0f);
    set("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    set("tokenizer.ggml.model", std::string{"gpt2"});
    set("tokenizer.ggml.pre", std::string{"qwen2"});
    set("tokenizer.ggml.add_bos_token", false);
    set("tokenizer.ggml.bos_token_id", 151643u);
    set("tokenizer.ggml.eos_token_id", 151645u);

    const auto inspect = [&](std::size_t context = 4096) { return inspect_dense_profile(h, context); };
    rejects<std::invalid_argument>([&] { (void)inspect(); }); // Missing vocabulary
    MetadataArray tokens{MetadataType::string, {}};
    tokens.values.resize(151936, std::string{"x"});
    tokens.values[9707] = std::string{"Hello"};
    tokens.values[785] = std::string{"The"};
    tokens.values[3974] = std::string{"\xC4\xA0" "quick"};
    tokens.values[13876] = std::string{"\xC4\xA0" "brown"};
    tokens.values[38835] = std::string{"\xC4\xA0" "fox"};
    const char* added[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
        "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
        "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
        "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
        "<think>", "</think>",
    };
    for (std::size_t i = 0; i < std::size(added); ++i) tokens.values[151643 + i] = std::string{added[i]};
    h.metadata.push_back({"tokenizer.ggml.tokens", std::move(tokens)});
    check(inspect() == DenseProfile::qwen3_0_6b, "0.6B profile");
    auto& vocab = std::get<MetadataArray>(h.metadata.back().value);
    vocab.values.pop_back();
    rejects<std::invalid_argument>([&] { (void)inspect(); });
    vocab.values.emplace_back(std::string{"x"});
    std::swap(vocab.values[785], vocab.values[9707]);
    rejects<std::invalid_argument>([&] { (void)inspect(); });
    std::swap(vocab.values[785], vocab.values[9707]);
    std::swap(vocab.values[151644], vocab.values[151645]);
    rejects<std::invalid_argument>([&] { (void)inspect(); });
    std::swap(vocab.values[151644], vocab.values[151645]);

    set("qwen3.block_count", std::uint64_t{36});
    rejects<std::invalid_argument>([&] { (void)inspect(); }); // Mixed geometry
    set("qwen3.embedding_length", 2560u);
    set("qwen3.feed_forward_length", 9728u);
    set("qwen3.attention.head_count", 32u);
    set("qwen3.rope.dimension_count", 128u);
    set("tokenizer.ggml.add_eos_token", false);
    check(inspect() == DenseProfile::qwen3_4b && inspect(1) == DenseProfile::qwen3_4b, "4B profile");
    rejects<std::invalid_argument>([&] { (void)inspect(0); });
    rejects<std::invalid_argument>([&] { (void)inspect(4097); });
    set("qwen3.context_length", 64u);
    rejects<std::length_error>([&] { (void)inspect(65); });
    check(inspect(64) == DenseProfile::qwen3_4b, "GGUF context boundary");

    const auto incompatible = [&](const std::string& key, MetadataScalar bad) {
        for (auto& entry : h.metadata) {
            if (entry.key != key) continue;
            auto saved = std::move(entry.value);
            entry.value = std::move(bad);
            rejects<std::invalid_argument>([&] { (void)inspect(64); });
            entry.value = std::move(saved);
            return;
        }
        throw std::runtime_error("Missing fixture key: " + key);
    };
    incompatible("general.architecture", std::string{"qwen3moe"});
    incompatible("qwen3.block_count", std::uint64_t{0x100000024ULL});
    incompatible("qwen3.embedding_length", 2560.0f);
    incompatible("qwen3.attention.head_count_kv", 4u);
    incompatible("qwen3.attention.key_length", 64u);
    incompatible("qwen3.attention.value_length", 64u);
    incompatible("qwen3.rope.dimension_count", 64u);
    incompatible("qwen3.rope.freq_base", std::numeric_limits<float>::infinity());
    incompatible("qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
    incompatible("tokenizer.ggml.pre", std::string{"other"});
    incompatible("tokenizer.ggml.model", std::string{"llama"});
    incompatible("tokenizer.ggml.add_bos_token", true);
    incompatible("tokenizer.ggml.add_eos_token", true);
    incompatible("tokenizer.ggml.bos_token_id", 0u);
    incompatible("tokenizer.ggml.eos_token_id", 151643u);
    incompatible("tokenizer.ggml.tokens", 151936u);
    set("qwen3.expert_count", 128u);
    rejects<std::invalid_argument>([&] { (void)inspect(64); });
    set("general.architecture", std::string{"qwen3moe"});
    set("qwen3moe.context_length", 40960u);
    set("qwen3moe.block_count", 48u);
    set("qwen3moe.embedding_length", 2048u);
    set("qwen3moe.feed_forward_length", 6144u);
    set("qwen3moe.expert_count", 128u);
    set("qwen3moe.expert_used_count", 8u);
    set("qwen3moe.expert_feed_forward_length", 768u);
    set("qwen3moe.attention.head_count", 32u);
    set("qwen3moe.attention.head_count_kv", 4u);
    set("qwen3moe.attention.key_length", 128u);
    set("qwen3moe.attention.value_length", 128u);
    set("qwen3moe.rope.dimension_count", 128u);
    set("qwen3moe.rope.freq_base", 1000000.0f);
    set("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    check(inspect(4096) == DenseProfile::qwen3_moe, "pinned MoE profile");
    set("qwen3moe.expert_used_count", 9u);
    rejects<std::invalid_argument>([&] { (void)inspect(4096); });
    std::cout << "Dense 0.6B/4B metadata, context and incompatibility checks passed\n";
}

void memory_limits() {
    using namespace lion::runtime::detail;
    constexpr auto mib = 1ULL << 20;
    constexpr auto limit = 4096 * mib;
    constexpr auto reserve = 2048 * mib;
    constexpr auto scratch = 16 * mib;
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    rejects<std::length_error>([] { (void)checked_file_size(-1); });
    rejects<std::length_error>([] { (void)checked_file_size(0); });
    check(checked_file_size(limit) == limit, "4 GiB GGUF boundary");
    rejects<std::length_error>([] { (void)checked_file_size(limit + 1); });
    check(checked_file_size(18'556'686'240LL, 32ULL << 30) == 18'556'686'240ULL,
          "bounded MoE GGUF file boundary");
    rejects<std::length_error>([] { (void)checked_file_size((32LL << 30) + 1, 32ULL << 30); });

    const auto kv = kv_size(28, 8, 128, 4096);
    check(kv == 896 * mib && kv_size(36, 8, 128, 4096) == 1152 * mib, "KV bytes");
    rejects<std::invalid_argument>([] { (void)kv_size(28, 8, 128, 0); });
    rejects<std::overflow_error>([] { (void)kv_size(max, 8, 128, 1); });
    rejects<std::overflow_error>([] { (void)kv_size(28, 8, 128, max); });

    constexpr auto file = 1509347424ULL;
    constexpr auto fp32 = 3006529536ULL;
    constexpr auto parser = 160 * mib;
    const auto commit = reserve + kv + scratch + parser + fp32;
    const auto ram = file + commit;
    check(fp32_budget({ram, commit}, file, kv, parser) == fp32, "Exact load budget");
    check(fp32_budget({ram - 1, max}, file, kv, parser) == fp32 - 1, "RAM boundary");
    check(fp32_budget({max, commit - 1}, file, kv, parser) == fp32 - 1, "Commit boundary");
    check(fp32_budget({max, max}, file, kv, parser) == limit, "FP32 ceiling");
    check(fp32_budget({ram - fp32, max}, file, kv, parser) == 0, "No FP32 budget");
    rejects<std::runtime_error>([&] { (void)fp32_budget({file - 1, max}, file, kv, parser); });
    rejects<std::runtime_error>([&] { (void)fp32_budget({max, reserve - 1}, file, kv, parser); });
    rejects<std::runtime_error>([&] { (void)fp32_budget({ram - fp32 - 1, max}, file, kv, parser); });
    rejects<std::runtime_error>([&] { (void)fp32_budget({max, max}, file, max, parser); });
    rejects<std::runtime_error>([&] { (void)fp32_budget({max, max}, file, kv, max); });
    std::cout << "File, RAM, commit, FP32, parser, KV and scratch boundaries passed\n";
}

void mapping() {
    using lion::runtime::detail::MappedModel;
    static_assert(!std::is_copy_constructible_v<MappedModel>);
    const auto dir = std::filesystem::temp_directory_path() /
        ("lion-model-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto path = dir / L"modelo-\u00e7.gguf";
    check(std::filesystem::create_directory(dir), "Create mapping fixture directory");
    struct Cleanup {
        const Path& path;
        const Path& dir;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
            std::filesystem::remove(dir, ignored);
        }
    } cleanup{path, dir};

    rejects<std::system_error>([&] { MappedModel missing(path); });
    { std::ofstream empty(path, std::ios::binary); }
    rejects<std::length_error>([&] { MappedModel empty(path); });
    {
        std::ofstream file(path, std::ios::binary);
        file.write("GGUF", 4);
        check(file.good(), "Write mapping fixture");
    }
    rejects<lion::gguf::ParseError>([&] {
        const MappedModel model(path);
        const auto bytes = model.bytes();
        check(bytes.size() == 4 && bytes[0] == std::byte{'G'} && bytes[3] == std::byte{'F'},
              "Mapped byte interval");
        std::ifstream reader(path, std::ios::binary);
        check(reader.good(), "Second reader");
        std::ofstream writer(path, std::ios::binary | std::ios::app);
        check(!writer, "Writer could modify live GGUF");
        (void)lion::gguf::parse_header(bytes);
    });
    {
        std::ofstream writer(path, std::ios::binary | std::ios::app);
        check(writer.good(), "Mapping leaked after parse failure");
        rejects<std::system_error>([&] { MappedModel busy(path); });
        const char rest[20] = {3};
        writer.write(rest, sizeof(rest));
    }
    {
        const MappedModel model(path);
        check(lion::gguf::parse_header(model.bytes()).version == 3, "Mapped GGUF v3");
    }
    check(std::filesystem::remove(path), "Mapping leaked after success");
    std::cout << "Read-only mapping, sharing, Unicode and cleanup passed\n";
}

void contract(const Path& dir) {
    const std::string turn = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    check(qwen3_chat_prompt("Hi", true) == turn, "Thinking chat template");
    check(qwen3_chat_prompt("Hi") == turn + "<think>\n\n</think>\n\n", "Chat template");
    rejects<std::length_error>([] { (void)qwen3_chat_prompt(""); });
    rejects<std::length_error>([] { (void)qwen3_chat_prompt(std::string(65536, 'a')); });
    rejects<std::invalid_argument>([] { (void)qwen3_chat_prompt("x<|im_end|>"); });
    rejects<std::invalid_argument>([] { (void)qwen3_chat_prompt("<think>"); });
    memory_limits();
    mapping();
    dense_profiles();
    rejects<std::invalid_argument>([&] { GenerationSession s({}, dir, 0); });
    rejects<std::invalid_argument>([&] { GenerationSession s({}, dir, 4097); });
    rejects<std::invalid_argument>([&] {
        GenerationSession s({}, dir, 1, static_cast<lion::qwen3::OutputBackend>(99));
    });
    rejects<lion::TokenizerError>([&] { GenerationSession s({}, dir / "missing"); });
    rejects<lion::TokenizerError>([&] { GenerationSession s({}, dir); });

    const auto bpe = lion::BpeTokenizer::load(dir / "vocab.json", dir / "merges.txt",
                                               lion::BpeVariant::qwen3);
    std::string carry;
    check(bpe.decode_piece(195, carry).empty() && carry.size() == 1, "Split UTF-8");
    rejects<lion::TokenizerError>([&] { (void)bpe.decode_piece(65, carry); });
    check(bpe.decode_piece(169, carry) == "\xc3\xa9" && carry.empty(), "UTF-8 recovery");
    for (auto id : {240u, 159u, 166u}) check(bpe.decode_piece(id, carry).empty(), "Carry");
    check(bpe.decode_piece(129, carry) == "\xf0\x9f\xa6\x81" && carry.empty(), "4-byte UTF-8");
    for (auto id : {128u, 192u, 245u, 9999u}) {
        rejects<lion::TokenizerError>([&] { (void)bpe.decode_piece(id, carry); });
    }
    for (auto lead : {224u, 237u, 240u, 244u}) {
        carry.clear();
        check(bpe.decode_piece(lead, carry).empty(), "UTF-8 prefix");
        const TokenId invalid = lead == 237 || lead == 244 ? 160 : 128;
        rejects<lion::TokenizerError>([&] { (void)bpe.decode_piece(invalid, carry); });
    }
    std::cout << "Load errors and UTF-8 contract passed\n";
}

void reference(const Path& model, const Path& dir) {
    GenerationSession s(model, dir, 32);
    check(s.load_ms() > 0, "Load time");
    std::cout << "load_ms=" << s.load_ms() << std::endl;
    GenerationOptions options{5};
    const auto discard = [](const TokenEvent&) {};
    rejects<std::invalid_argument>([&] { (void)s.generate("Hello", options, {}); });
    rejects<std::length_error>([&] { (void)s.generate("", options, discard); });
    rejects<std::length_error>([&] { (void)s.generate(std::string(65537, 'a'), options, discard); });
    rejects<lion::TokenizerError>([&] { (void)s.generate("\xff", options, discard); });
    for (std::size_t n : {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
        rejects<std::invalid_argument>([&] { (void)s.generate("Hello", {n}, discard); });
    }
    rejects<std::length_error>([&] { (void)s.generate("Hello world", {32}, discard); });
    for (auto cfg : {lion::sampling::SamplerConfig{-1, 1}, {0, 0},
                     {std::numeric_limits<float>::infinity(), 1},
                     {0, std::numeric_limits<float>::quiet_NaN()}}) {
        rejects<std::invalid_argument>([&] { (void)s.generate("Hello", {1, cfg}, discard); });
    }

    std::stop_source stopped;
    stopped.request_stop();
    const auto pre = s.generate("Hello", options, discard, stopped.get_token());
    check(pre.reason == FinishReason::cancelled && !pre.ttft_ms && !pre.generated_tokens &&
          !pre.prompt_tokens, "Already stopped");

    // Start a separate control thread while the worker is inside the callback.
    // The callback cannot return before request_stop, regardless of scheduling.
    std::stop_source source;
    std::size_t seen = 0;
    const auto cancelled = s.generate("Hello", options, [&](const TokenEvent& e) {
        check(++seen == 1 && e.id == 21806 && e.text == " Answer", "Unexpected first token");
        rejects<std::logic_error>([&] { (void)s.generate("Hello", options, discard); });
        bool busy = false;
        std::jthread control([&] {
            try { s.reset(); } catch (const std::logic_error&) { busy = true; }
            source.request_stop();
        });
        control.join();
        check(busy, "Concurrent reset was accepted");
    }, source.get_token());
    check(cancelled.reason == FinishReason::cancelled && cancelled.generated_tokens == 1 &&
          seen == 1 && !cancelled.decoded_tokens && cancelled.ttft_ms, "Thread cancellation");

    // Reuse immediately, including after an exception thrown by a consumer.
    struct ConsumerError {};
    rejects<ConsumerError>([&] {
        (void)s.generate("Hello", options, [](const TokenEvent&) { throw ConsumerError{}; });
    });

    std::stop_source interrupt;
    std::jthread other([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        interrupt.request_stop();
    });
    const auto partial = s.generate("The quick brown fox", options, discard, interrupt.get_token());
    other.join();
    check(partial.reason == FinishReason::cancelled && !partial.generated_tokens &&
          !partial.ttft_ms, "Cancellation before first event");
    std::cout << "cancel_ms=" << partial.generation_ms << " prompt_tokens=" << partial.prompt_tokens
              << " callback/exception/busy checks passed" << std::endl;

    // Pinned CPU greedy IDs from qwen3-f16-cpu/logits.tsv.
    struct Case {
        const char* prompt;
        std::size_t tokens;
        std::vector<TokenId> ids;
        const char* text;
    };
    const Case cases[] = {
        {"Hello", 1, {21806, 0, 358, 2776, 264}, " Answer! I'm a"},
        {"The quick brown fox", 4, {34208, 916, 279, 15678, 5562}, " jumps over the lazy dog"},
        {"The capital of France is", 5, {12095, 13, 576, 6722, 315}, " Paris. The capital of"},
    };
    for (const auto& c : cases) {
        std::vector<TokenId> ids;
        std::string text;
        std::stop_source fresh;
        const auto r = s.generate(c.prompt, options, [&](const TokenEvent& e) {
            ids.push_back(e.id);
            text += e.text;
        }, fresh.get_token());
        check(ids == c.ids && text == c.text && r.reason == FinishReason::length &&
              r.prompt_tokens == c.tokens && r.generated_tokens == 5 &&
              r.decoded_tokens == 4 && r.incomplete_bytes == 0, "Greedy stream mismatch");
        check(r.ttft_ms && *r.ttft_ms >= r.prefill_ms && r.prefill_ms > 0 &&
              r.decode_ms > 0 && r.generation_ms >= *r.ttft_ms + r.decode_ms, "Timing");
        std::cout << "prompt_tokens=" << r.prompt_tokens << " ttft_ms=" << *r.ttft_ms
                  << " prefill_ms=" << r.prefill_ms << " decode_ms=" << r.decode_ms
                  << " generation_ms=" << r.generation_ms << std::endl;
    }
    s.reset();
    const auto chat = s.generate("<|im_start|>assistant\n", {1}, discard);
    check(chat.prompt_tokens == 3 && chat.generated_tokens == 1 && !chat.decoded_tokens,
          "Chat marker or single-token budget");
    std::cout << "Reference passed: 15/15 IDs, 3/3 strings, chat marker" << std::endl;
}

// External x64 greedy cases, same GGUF and FP32 KV. No teacher forcing.
void compact_reference(const Path& model, const Path& dir,
                       lion::qwen3::OutputBackend backend) {
    GenerationSession s(model, dir, 512, backend);
    const auto prompt = qwen3_chat_prompt("Responda somente: Ol\xc3\xa1, mundo!");
    const std::vector<TokenId> expected{151644, 872, 198, 1061, 618, 3235, 1757, 6817, 25,
        11959, 1953, 11, 28352, 0, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271};
    check(s.tokenize(prompt) == expected, "Chat token IDs");
    const auto discard = [](const TokenEvent&) {};
    rejects<std::length_error>([&] { (void)s.generate(prompt, {491}, discard); });
    rejects<lion::TokenizerError>([&] { (void)s.tokenize("\xff"); });
    std::stop_source interrupt;
    std::jthread control([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        interrupt.request_stop();
    });
    const auto partial = s.generate(prompt, {8}, discard, interrupt.get_token());
    control.join();
    check(partial.reason == FinishReason::cancelled && !partial.generated_tokens &&
          !partial.ttft_ms, "Compact prefill cancellation");
    std::cout << "cancel_ms=" << partial.generation_ms << std::endl;

    std::stop_source stop;
    const auto cancelled = s.generate("The quick", {3}, [&](const TokenEvent& e) {
        check(e.id == 13876 && e.text == " brown", "Compact first token");
        rejects<std::logic_error>([&] { s.reset(); });
        std::jthread cancel([&] { stop.request_stop(); });
    }, stop.get_token());
    check(cancelled.reason == FinishReason::cancelled && cancelled.generated_tokens == 1 &&
          !cancelled.decoded_tokens, "Compact callback cancellation");

    std::vector<TokenId> ids;
    std::string text;
    const auto r = s.generate(prompt, {24}, [&](const TokenEvent& e) {
        ids.push_back(e.id);
        text += e.text;
    });
    check(ids == std::vector<TokenId>{42719, 1953, 11, 28352, 0} && text == "Ol\xc3\xa1, mundo!",
          "Compact stream after cancellation");
    check(r.reason == FinishReason::eos && r.prompt_tokens == expected.size() &&
          r.generated_tokens == 5 && r.decoded_tokens == 5 && !r.incomplete_bytes,
          "Compact EOS must not be emitted");
    check(s.load_ms() > 0 && r.ttft_ms && *r.ttft_ms >= r.prefill_ms && r.prefill_ms > 0 &&
          r.decode_ms > 0, "Compact telemetry");
    const auto label = backend == lion::qwen3::OutputBackend::cuda ? "CUDA" : "CPU";
    std::cout << "4B chat (" << label << "): 23 input IDs, 5 events, EOS, reuse passed. load_ms="
              << s.load_ms() << " ttft_ms=" << *r.ttft_ms << " decode_ms=" << r.decode_ms
              << std::endl;
}

void compact_long(const Path& model, const Path& dir) {
    GenerationSession s(model, dir, 512);
    std::string prompt = "The quick brown fox";
    for (int i = 1; i < 64; ++i) prompt += " The quick brown fox";
    prompt += " jumps";
    std::vector<TokenId> ids;
    std::string text;
    const auto r = s.generate(prompt, {3}, [&](const TokenEvent& e) {
        ids.push_back(e.id);
        text += e.text;
    });
    check(ids == std::vector<TokenId>{916, 279, 15678} && text == " over the lazy",
          "Compact long greedy IDs");
    check(r.reason == FinishReason::length && r.prompt_tokens == 257 &&
          r.generated_tokens == 3 && r.decoded_tokens == 2 && !r.incomplete_bytes,
          "Compact long context");
    std::cout << "4B long: 257 prompt, 2 decode, 3/3 IDs passed" << std::endl;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc == 2) contract(argv[1]);
        else if (argc == 3) reference(argv[1], argv[2]);
        else if (argc == 4 && std::wstring_view(argv[1]) == L"--4b")
            compact_reference(argv[2], argv[3], lion::qwen3::OutputBackend::cpu);
        else if (argc == 4 && std::wstring_view(argv[1]) == L"--4b-cuda")
            compact_reference(argv[2], argv[3], lion::qwen3::OutputBackend::cuda);
        else if (argc == 4 && std::wstring_view(argv[1]) == L"--4b-long") compact_long(argv[2], argv[3]);
        else throw std::invalid_argument("Expected fixtures or GGUF and tokenizer directory");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
