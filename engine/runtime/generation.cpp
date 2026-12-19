#include "lion/generation.hpp"
#include "lion/gguf.hpp"
#include "model_io.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace lion::runtime {
namespace {

using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;

double elapsed(Clock::time_point start) noexcept {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr std::uint64_t model_limit = 4ULL << 30;
constexpr std::uint64_t moe_model_limit = 32ULL << 30;
constexpr std::uint64_t system_reserve = 2ULL << 30;
constexpr std::uint64_t scratch = 16ULL << 20; // Forward, sampler and CUDA upload staging
constexpr std::size_t header_limit = 8ULL << 20; // Both pinned GGUF headers are under 6 MiB.

[[noreturn]] void io_error(const char* operation) {
    const auto code = GetLastError();
    throw std::system_error(static_cast<int>(code), std::system_category(), operation);
}

detail::AvailableMemory available_memory() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) io_error("Cannot query memory for Qwen3");
    return {m.ullAvailPhys, m.ullAvailPageFile};
}

std::uint64_t subtract(std::uint64_t available, std::uint64_t bytes, const char* resource) {
    if (bytes > available) {
        throw std::runtime_error(std::string("Insufficient Qwen3 memory for ") + resource +
            ": need " + std::to_string(bytes) + " bytes, remaining " + std::to_string(available) +
            ". Reduce context or free memory");
    }
    return available - bytes;
}

std::uint64_t private_capacity(detail::AvailableMemory free, std::uint64_t mapped) {
    const auto ram = subtract(free.physical, mapped, "GGUF mapped pages");
    return subtract(std::min(ram, free.commit), system_reserve, "system reserve");
}

} // namespace

namespace detail {

void MappedModel::Close::operator()(void* handle) const noexcept { CloseHandle(handle); }
void MappedModel::Unmap::operator()(const std::byte* address) const noexcept { UnmapViewOfFile(address); }

std::size_t checked_file_size(std::int64_t size, std::uint64_t max_bytes) {
    if (size <= 0 || static_cast<std::uint64_t>(size) > max_bytes) {
        throw std::length_error("Invalid GGUF file size for selected profile");
    }
    return static_cast<std::size_t>(size);
}

MappedModel::MappedModel(const Path& path, std::uint64_t max_bytes) {
    const auto file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) io_error("Cannot open GGUF for reading");
    file_.reset(file); // Deny writers and deletion until after the view is unmapped.
    if (GetFileType(file) != FILE_TYPE_DISK) throw std::invalid_argument("Expected a GGUF disk file");
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size)) io_error("Cannot query GGUF file size");
    size_ = checked_file_size(size.QuadPart, max_bytes);
    // Guard the first parse even for arrays of one-byte values expanded to
    // variants. Bound the parser's input as well as the mapped file size.
    const auto prefix = std::min(size_, header_limit);
    (void)subtract(private_capacity(available_memory(), size_), 256ULL * prefix, "GGUF header");
    std::unique_ptr<void, Close> mapping(CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr));
    if (!mapping) io_error("Cannot create read-only GGUF mapping");
    view_.reset(static_cast<const std::byte*>(MapViewOfFile(mapping.get(), FILE_MAP_READ, 0, 0, size_)));
    if (!view_) io_error("Cannot map GGUF view");
    // Windows retains the mapping for the lifetime of the view.
}

std::uint64_t kv_size(std::uint64_t layers, std::uint64_t heads, std::uint64_t width,
                      std::size_t context) {
    std::uint64_t bytes = 2 * sizeof(float);
    for (const auto factor : {layers, heads, width, static_cast<std::uint64_t>(context)}) {
        if (!factor) throw std::invalid_argument("Empty Qwen3 KV dimension");
        if (factor > std::numeric_limits<std::uint64_t>::max() / bytes) {
            throw std::overflow_error("Qwen3 KV size exceeds uint64");
        }
        bytes *= factor;
    }
    return bytes;
}

std::size_t fp32_budget(AvailableMemory free, std::uint64_t file_bytes,
                        std::uint64_t kv_bytes, std::uint64_t parser_bytes) {
    // Deliberately reserve the cache even though it is created after unmapping.
    auto remaining = private_capacity(free, file_bytes);
    remaining = subtract(remaining, parser_bytes, "GGUF parser");
    remaining = subtract(remaining, kv_bytes, "KV cache");
    remaining = subtract(remaining, scratch, "session scratch");
    return static_cast<std::size_t>(std::min(remaining, model_limit));
}

} // namespace detail

namespace {

// The two pinned dense checkpoints use the same byte-level BPE and added
// tokens. Match the GGUF table against the sidecar contract, not the filename.
constexpr std::size_t vocabulary_size = 151936;
constexpr TokenId first_added = 151643;
constexpr TokenId eos_id = first_added + 2; // <|im_end|>, verified against both GGUF profiles.
constexpr TokenId hello = 9707;
constexpr std::array<TokenId, 4> fox{785, 3974, 13876, 38835};
constexpr std::string_view markers[] = {
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
    "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
    "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
};
static_assert(first_added + std::size(markers) <= vocabulary_size);

void check_prompt_size(std::string_view text) {
    if (text.empty() || text.size() > 65536) throw std::length_error("Expected 1 to 65536 prompt bytes");
}

void check_context(std::size_t context) {
    if (!context || context > 4096) throw std::invalid_argument("Context must be in [1, 4096]");
}

const gguf::MetadataValue* find_field(const gguf::Header& header, std::string_view key) {
    for (const auto& entry : header.metadata) {
        if (entry.key == key) return &entry.value;
    }
    return nullptr;
}

template<class T>
const T& field(const gguf::Header& header, std::string_view key) {
    const auto* scalar = std::get_if<gguf::MetadataScalar>(find_field(header, key));
    if (const auto* value = std::get_if<T>(scalar)) return *value;
    throw std::invalid_argument("Missing or invalid Qwen3 metadata: " + std::string(key));
}

std::uint64_t count(const gguf::Header& header, std::string_view key) {
    const auto* scalar = std::get_if<gguf::MetadataScalar>(find_field(header, key));
    if (const auto* value = std::get_if<std::uint64_t>(scalar)) return *value;
    return field<std::uint32_t>(header, key);
}

void check_tokenizer(const gguf::Header& header) {
    if (field<std::string>(header, "tokenizer.ggml.model") != "gpt2" ||
        field<std::string>(header, "tokenizer.ggml.pre") != "qwen2" ||
        field<bool>(header, "tokenizer.ggml.add_bos_token") ||
        (find_field(header, "tokenizer.ggml.add_eos_token") &&
         field<bool>(header, "tokenizer.ggml.add_eos_token")) ||
        count(header, "tokenizer.ggml.bos_token_id") != first_added ||
        count(header, "tokenizer.ggml.eos_token_id") != eos_id) {
        throw std::invalid_argument("Incompatible Qwen3 tokenizer, BOS or EOS");
    }
    const auto* tokens = std::get_if<gguf::MetadataArray>(find_field(header, "tokenizer.ggml.tokens"));
    if (!tokens || tokens->element_type != gguf::MetadataType::string ||
        tokens->values.size() != vocabulary_size) {
        throw std::invalid_argument("Incompatible Qwen3 vocabulary size or type");
    }
    const auto expect = [&](std::size_t id, std::string_view expected) {
        const auto* text = std::get_if<std::string>(&tokens->values.at(id));
        if (!text || *text != expected) {
            throw std::invalid_argument("Incompatible Qwen3 vocabulary at ID " + std::to_string(id));
        }
    };
    // Same probes as the external BPE. U+0120 encodes a leading space.
    expect(hello, "Hello");
    expect(fox[0], "The");
    expect(fox[1], "\xC4\xA0" "quick");
    expect(fox[2], "\xC4\xA0" "brown");
    expect(fox[3], "\xC4\xA0" "fox");
    for (std::size_t i = 0; i < std::size(markers); ++i) {
        expect(first_added + i, markers[i]);
    }
}

BpeTokenizer load_tokenizer(const Path& dir, std::size_t context, qwen3::OutputBackend backend) {
    check_context(context);
    qwen3::require_output_backend(backend);
    std::array<SpecialToken, std::size(markers)> added;
    for (std::size_t i = 0; i < added.size(); ++i) {
        added[i] = {std::string(markers[i]), first_added + static_cast<TokenId>(i)};
    }
    auto tokenizer = BpeTokenizer::load(dir / "vocab.json", dir / "merges.txt",
                                        BpeVariant::qwen3, added);
    if (tokenizer.encode_text("The quick brown fox") != std::vector<TokenId>(fox.begin(), fox.end())
        || tokenizer.encode_text("Hello") != std::vector<TokenId>{hello}) {
        throw TokenizerError("Expected the pinned dense Qwen3 vocabulary and merges");
    }
    return tokenizer;
}

struct LoadPlan {
    DenseProfile profile;
    std::uint64_t kv;
    std::uint64_t parser;
};

LoadPlan inspect_model(std::span<const std::byte> bytes, std::size_t context) {
    const auto prefix = bytes.first(std::min(bytes.size(), header_limit));
    const auto header = [&] {
        try {
            return gguf::parse_header(prefix);
        } catch (const gguf::ParseError& error) {
            if (prefix.size() < bytes.size() && error.code() == gguf::ErrorCode::truncated) {
                throw std::length_error("Truncated GGUF metadata or header exceeds 8 MiB");
            }
            throw;
        }
    }();
    const auto architecture = field<std::string>(header, "general.architecture");
    const auto profile = inspect_dense_profile(header, context);
    const auto blocks = count(header, architecture + ".block_count");
    if (architecture == "qwen3" && header.tensor_count > 11 * blocks + 3)
        throw std::invalid_argument("Too many tensors for dense Qwen3");
    if (architecture == "qwen3moe" && header.tensor_count > 12 * blocks + 3)
        throw std::invalid_argument("Too many tensors for Qwen3 MoE");
    // The loader reparses this same read-only header. Reserve its metadata
    // and descriptor storage, including vector growth and temporary strings.
    // Flat arrays contain at most one entry per byte of the bounded prefix.
    std::uint64_t entries = header.metadata.size();
    for (const auto& entry : header.metadata) {
        if (const auto* array = std::get_if<gguf::MetadataArray>(&entry.value)) {
            entries += array->values.size();
        }
    }
    const auto kv = detail::kv_size(blocks,
        count(header, architecture + ".attention.head_count_kv"),
        count(header, architecture + ".attention.key_length"), context);
    return {profile, kv, (32ULL << 20) + 256 * entries};
}

using Forward = std::variant<qwen3::Session, qwen3::CompactSession>;

Forward load_model(const Path& path, std::size_t context, qwen3::OutputBackend backend,
                   std::optional<qwen3::Weights>& expanded) {
    auto model = std::make_shared<detail::MappedModel>(path, moe_model_limit);
    const auto bytes = model->bytes();
    const auto plan = inspect_model(bytes, context);
    if (plan.profile != DenseProfile::qwen3_moe && bytes.size() > model_limit)
        throw std::length_error("Dense Qwen3 GGUF exceeds 4 GiB limit");
    const auto kv = plan.kv;
    const auto limit = detail::fp32_budget(available_memory(), bytes.size(), kv, plan.parser);
    const auto check_vocab = [](const auto& weights) {
        if (weights.config.vocab_size != vocabulary_size) {
            throw std::invalid_argument("Qwen3 embedding row count does not match tokenizer vocabulary size");
        }
    };
    if (plan.profile == DenseProfile::qwen3_4b || plan.profile == DenseProfile::qwen3_moe) {
        const auto compact = qwen3::load_compact_weights(model,
            plan.profile == DenseProfile::qwen3_moe ? moe_model_limit : model_limit);
        check_vocab(compact);
        // Recheck after parsing. The mapped file remains live. CompactSession
        // validates its complete workspace and CUDA host staging against this
        // budget.
        const auto budget = subtract(private_capacity(available_memory(), bytes.size()),
                                     scratch, "compact session reserve");
        return Forward(std::in_place_type<qwen3::CompactSession>, compact, context, budget, backend);
    }

    expanded.emplace([&] {
        // load_weights validates all shapes and sums expanded FP32 bytes
        // (shared output once) against this ceiling before allocating.
        try {
            return qwen3::load_weights(bytes, limit);
        } catch (const qwen3::Error& error) {
            if (error.code() != qwen3::ErrorCode::memory_budget_exceeded) throw;
            throw qwen3::Error(error.code(), error.context(), std::string(error.what()) +
                " (mapped=" + std::to_string(bytes.size()) + ", parser=" + std::to_string(plan.parser) +
                ", KV=" + std::to_string(kv) + ", scratch=" + std::to_string(scratch) +
                "). Reduce context or free memory");
        } catch (const gguf::ParseError& error) {
            // The parser reports the offset of the rejected little-endian
            // GGML type. Keep the original error code and offset for callers.
            std::uint32_t type{};
            if (error.code() != gguf::ErrorCode::unsupported_tensor_type ||
                error.offset() > bytes.size() || bytes.size() - error.offset() < sizeof(type)) throw;
            std::memcpy(&type, bytes.data() + error.offset(), sizeof(type));
            constexpr std::uint32_t ggml_q6_k = 14;
            if (type != ggml_q6_k) throw;
            throw gguf::ParseError(error.code(), error.offset(), "Unsupported Qwen3 tensor type Q6_K");
        }
    }());
    check_vocab(*expanded);
    model.reset(); // The FP32 weights no longer need the mapping.
    const auto remaining = subtract(private_capacity(available_memory(), 0), kv, "KV cache");
    (void)subtract(remaining, scratch, "session scratch");
    return Forward(std::in_place_type<qwen3::Session>, *expanded, context, backend);
}

// Do not hold a mutex across application code. Even recursive calls fail fast.
class Request final {
public:
    Request(std::atomic_flag& busy, Forward& session) : busy_(busy), session_(session) {
        if (busy_.test_and_set(std::memory_order_acquire)) {
            throw std::logic_error("GenerationSession is busy");
        }
    }
    ~Request() {
        std::visit([](auto& engine) { engine.reset(); }, session_);
        busy_.clear(std::memory_order_release);
    }
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
private:
    std::atomic_flag& busy_;
    Forward& session_;
};

TokenId select_token(std::span<const float> logits, sampling::SamplerConfig config,
                     std::size_t step) {
    // The sampler uses one fresh generator per call. Advance nonzero seeds
    // without wrapping into the reserved automatic-seed value.
    if (config.seed) {
        const auto remaining = std::numeric_limits<std::uint64_t>::max() - config.seed;
        config.seed = step > remaining ? step - remaining : config.seed + step;
    }
    std::size_t selected{};
    const auto status = sampling::sample(logits, &selected, config);
    if (status != sampling::SamplerStatus::Success) {
        throw std::runtime_error("Qwen3 sampling failed, status " + std::to_string(static_cast<int>(status)));
    }
    return static_cast<TokenId>(selected);
}

} // namespace

DenseProfile inspect_dense_profile(const gguf::Header& header, std::size_t context) {
    check_context(context);
    const auto architecture = field<std::string>(header, "general.architecture");
    if (architecture == "qwen3moe") {
        const auto blocks = count(header, "qwen3moe.block_count");
        const auto width = count(header, "qwen3moe.embedding_length");
        const auto ffn = count(header, "qwen3moe.feed_forward_length");
        const auto experts = count(header, "qwen3moe.expert_count");
        const auto used = count(header, "qwen3moe.expert_used_count");
        const auto expert_ffn = count(header, "qwen3moe.expert_feed_forward_length");
        const auto heads = count(header, "qwen3moe.attention.head_count");
        if (context > count(header, "qwen3moe.context_length"))
            throw std::length_error("Context exceeds Qwen3 MoE capacity");
        if (blocks != 48 || width != 2048 || ffn != 6144 || experts != 128 || used != 8 ||
            expert_ffn != 768 || heads != 32 ||
            count(header, "qwen3moe.attention.head_count_kv") != 4 ||
            count(header, "qwen3moe.attention.key_length") != 128 ||
            count(header, "qwen3moe.attention.value_length") != 128 ||
            (find_field(header, "qwen3moe.rope.dimension_count") &&
             count(header, "qwen3moe.rope.dimension_count") != 128) ||
            field<float>(header, "qwen3moe.rope.freq_base") != 1000000.0f ||
            field<float>(header, "qwen3moe.attention.layer_norm_rms_epsilon") != 1e-6f) {
            throw std::invalid_argument("Incompatible Qwen3 MoE geometry (expected pinned 30B-A3B)");
        }
        check_tokenizer(header);
        return DenseProfile::qwen3_moe;
    }
    if (architecture != "qwen3" ||
        find_field(header, "qwen3.expert_count") || find_field(header, "qwen3.expert_used_count")) {
        throw std::invalid_argument("Expected a dense Qwen3 GGUF");
    }
    if (context > count(header, "qwen3.context_length")) {
        throw std::length_error("Context exceeds model capacity");
    }
    const auto blocks = count(header, "qwen3.block_count");
    const auto width = count(header, "qwen3.embedding_length");
    const auto ffn = count(header, "qwen3.feed_forward_length");
    const auto heads = count(header, "qwen3.attention.head_count");
    const bool is_0_6b = blocks == 28 && width == 1024 && ffn == 3072 && heads == 16;
    const bool is_4b = blocks == 36 && width == 2560 && ffn == 9728 && heads == 32;
    if ((!is_0_6b && !is_4b) || count(header, "qwen3.attention.head_count_kv") != 8 ||
        count(header, "qwen3.attention.key_length") != 128 ||
        count(header, "qwen3.attention.value_length") != 128 ||
        (find_field(header, "qwen3.rope.dimension_count") &&
         count(header, "qwen3.rope.dimension_count") != 128) ||
        field<float>(header, "qwen3.rope.freq_base") != 1000000.0f ||
        field<float>(header, "qwen3.attention.layer_norm_rms_epsilon") != 1e-6f) {
        throw std::invalid_argument("Incompatible Qwen3 geometry or normalization (expected 0.6B or 4B)");
    }
    check_tokenizer(header);
    if (is_0_6b || is_4b) return is_0_6b ? DenseProfile::qwen3_0_6b : DenseProfile::qwen3_4b;
    throw std::invalid_argument("Incompatible Qwen3 geometry or normalization (expected 0.6B or 4B)");
}

struct GenerationSession::Start {
    Clock::time_point time = Clock::now();
};

GenerationSession::GenerationSession(const Path& model, const Path& dir, std::size_t context,
                                     qwen3::OutputBackend backend)
    : GenerationSession(model, dir, context, backend, Start{}) {}

GenerationSession::GenerationSession(const Path& model, const Path& dir, std::size_t context,
                                     qwen3::OutputBackend backend, Start start)
    : tokenizer_(load_tokenizer(dir, context, backend)),
      session_(load_model(model, context, backend, weights_)),
      load_ms_(elapsed(start.time)) {}

std::string qwen3_chat_prompt(std::string_view user, bool thinking) {
    check_prompt_size(user);
    for (auto marker : markers) {
        if (user.find(marker) != user.npos) throw std::invalid_argument("Reserved Qwen3 chat marker");
    }
    std::string prompt = "<|im_start|>user\n";
    prompt += user;
    prompt += "<|im_end|>\n<|im_start|>assistant\n";
    if (!thinking) prompt += "<think>\n\n</think>\n\n";
    check_prompt_size(prompt);
    return prompt;
}

std::vector<TokenId> GenerationSession::tokenize(std::string_view prompt) const {
    check_prompt_size(prompt);
    return tokenizer_.encode_text(prompt);
}

void GenerationSession::reset() {
    Request lock(busy_, session_);
}

GenerationResult GenerationSession::generate(std::string_view prompt, const GenerationOptions& options,
                                             const TokenCallback& on_token, std::stop_token stop) {
    Request lock(busy_, session_);
    const auto start = Clock::now();
    const auto count = options.max_tokens;
    const auto config = options.sampling;
    if (!on_token) throw std::invalid_argument("Missing token callback");
    const auto capacity = std::visit([](const auto& engine) { return engine.capacity(); }, session_);
    if (!count || count > capacity) throw std::invalid_argument("Invalid max_tokens");
    if (!std::isfinite(config.temperature) || config.temperature < 0 ||
        !(config.top_p > 0 && config.top_p <= 1)) {
        throw std::invalid_argument("Expected finite temperature >= 0 and top_p in (0, 1]");
    }
    check_prompt_size(prompt);

    GenerationResult result;
    std::string carry;
    const auto finish = [&](FinishReason reason) {
        result.reason = reason;
        result.incomplete_bytes = carry.size();
        result.generation_ms = elapsed(start);
        return result;
    };
    if (stop.stop_requested()) return finish(FinishReason::cancelled);
    const auto ids = tokenizer_.encode_text(prompt);
    result.prompt_tokens = ids.size();
    if (stop.stop_requested()) return finish(FinishReason::cancelled);
    if (ids.empty() || ids.size() > capacity - (count - 1)) {
        throw std::length_error("Prompt and generation exceed context");
    }

    TokenId previous{};
    for (std::size_t i = 0; i < count; ++i) {
        std::span<const float> logits;
        const auto begin = Clock::now();
        try {
            if (i == 0) {
                logits = std::visit([&](auto& engine) { return engine.prefill(ids, stop); }, session_);
                result.prefill_ms = elapsed(begin);
            } else {
                logits = std::visit([&](auto& engine) { return engine.decode(previous, stop); }, session_);
                result.decode_ms += elapsed(begin);
                ++result.decoded_tokens;
            }
        } catch (const qwen3::ForwardCancelled&) {
            return finish(FinishReason::cancelled);
        }
        if (options.on_logits) options.on_logits(i, logits);
        const auto id = select_token(logits, config, i);
        if (stop.stop_requested()) return finish(FinishReason::cancelled);
        if (id == eos_id) return finish(FinishReason::eos);
        const TokenEvent event{id, tokenizer_.decode_piece(id, carry)};
        if (!i) result.ttft_ms = elapsed(start);
        on_token(event);
        ++result.generated_tokens;
        if (stop.stop_requested()) return finish(FinishReason::cancelled);
        previous = id;
    }
    return finish(FinishReason::length);
}

} // namespace lion::runtime
