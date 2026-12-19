#include "lion/qwen3_forward.hpp"
#include "rmsnorm_x64.hpp"
#include "swiglu_x64.hpp"

#include "lion/cpu_activations.hpp"
#include "lion/cpu_ops.hpp"
#include "lion/qwen3_moe_router.hpp"

#ifndef LION_QWEN3_CUDA
#define LION_QWEN3_CUDA 0
#endif

#if LION_QWEN3_CUDA
#include "compact_cuda_output.hpp"
#include "cuda_output.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <string>

namespace lion::qwen3 {

#if !LION_QWEN3_CUDA
class CudaOutput {};
class CompactCudaOutput {};
#endif

void require_output_backend(OutputBackend backend) {
    switch (backend) {
    case OutputBackend::cpu:
        return;
    case OutputBackend::cuda:
#if LION_QWEN3_CUDA
        CudaOutput::require_device();
        return;
#else
        throw std::runtime_error("CUDA output unavailable: this build has no CUDA projection");
#endif
    }
    throw std::invalid_argument("Unknown Qwen3 output backend");
}

namespace {

std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error("Qwen3 dimension overflow");
    }
    return a * b;
}

void check_shape(const Tensor& t, std::initializer_list<std::size_t> dims) {
    if (!std::ranges::equal(t.shape(), dims)) {
        throw std::invalid_argument("Qwen3 weight shape mismatch");
    }
    std::size_t count = 1;
    for (auto dim : dims) count = product(count, dim);
    if (t.values().size() != count) {
        throw std::invalid_argument("Qwen3 weight storage mismatch");
    }
}

void check_shape(const CompactTensor& t, std::initializer_list<std::size_t> dims) {
    if (t.columns() != *dims.begin() || t.rows() != (dims.size() == 1 ? 1 : dims.begin()[1])) {
        throw std::invalid_argument("Compact Qwen3 weight shape mismatch");
    }
    (void)t.encoded_row(0); // Reject moved-from views before any cache allocation.
}

// Rank-three expert stack in GGUF ne order [first, second, expert_count]:
// the first axis is contiguous, rows() flattens second and experts, and
// expert(e) addresses the slice by index along the last axis.
void check_expert_stack(const CompactTensor& t, std::size_t first, std::size_t second,
                         std::size_t experts) {
    if (t.rank() != 3 || t.expert_count() != experts || t.columns() != first ||
        t.rows() != product(second, experts)) {
        throw std::invalid_argument("Compact Qwen3 MoE weight shape mismatch");
    }
    (void)t.encoded_row(0); // Reject moved-from views before any cache allocation.
}

// Checks shared by every architecture: capacity, head geometry, K/V widths,
// full-head RoPE and vocabulary limits.
void validate_config(const Config& c, std::size_t capacity) {
    if (!capacity || capacity > c.context_length || !c.block_count ||
        !c.query_head_count || !c.key_value_head_count ||
        c.query_head_count % c.key_value_head_count || !c.key_length || c.key_length % 2 ||
        c.eos_token_id >= c.vocab_size || c.vocab_size - 1 > std::numeric_limits<TokenId>::max() ||
        !std::isfinite(c.rms_norm_epsilon) || c.rms_norm_epsilon <= 0.0f) {
        throw std::invalid_argument("Invalid Qwen3 session configuration or capacity");
    }
    if (c.value_length != c.key_length) {
        throw std::invalid_argument("Qwen3 CPU attention requires equal K/V widths");
    }
    if (c.rope_dimension_count != c.key_length || c.rope_frequency_base != 1'000'000.0f) {
        throw std::invalid_argument("Qwen3 CPU requires full-head RoPE with base 1000000");
    }
}

// qwen3moe: attention identical to dense, feed-forward replaced by the router
// and the stacked experts. The dense feed_forward_length metadata (6144 in the
// pinned GGUF) describes an FFN no block carries and is deliberately unused.
void validate_moe_shapes(const CompactWeights& w) {
    const auto& c = w.config;
    const auto d = c.embedding_length, h = c.key_length, f = c.expert_feed_forward_length;
    if (!d || !f || c.expert_count != moe::kMoeRouterExperts ||
        c.expert_used_count != moe::kMoeRouterTopK || c.block_count != w.moe_layers.size()) {
        throw std::invalid_argument("Invalid Qwen3 session configuration or capacity");
    }
    const auto q = product(h, c.query_head_count);
    const auto kv = product(h, c.key_value_head_count);
    check_shape(w.token_embedding, {d, c.vocab_size});
    check_shape(w.final_norm, {d});
    if (w.output) check_shape(*w.output, {d, c.vocab_size});
    for (const auto& l : w.moe_layers) {
        check_shape(l.attention_norm, {d});
        check_shape(l.query, {d, q});
        check_shape(l.key, {d, kv});
        check_shape(l.value, {d, kv});
        check_shape(l.attention_output, {q, d});
        check_shape(l.query_norm, {h});
        check_shape(l.key_norm, {h});
        check_shape(l.ffn_norm, {d});
        check_shape(l.ffn_gate_inp, {d, c.expert_count});
        check_expert_stack(l.ffn_gate_exps, d, f, c.expert_count);
        check_expert_stack(l.ffn_up_exps, d, f, c.expert_count);
        check_expert_stack(l.ffn_down_exps, f, d, c.expert_count);
    }
}

template<class Model>
void validate_shapes(const Model& w, std::size_t capacity) {
    const auto& c = w.config;
    validate_config(c, capacity);
    if constexpr (requires { w.is_moe(); }) {
        if (w.is_moe()) {
            validate_moe_shapes(w);
            return;
        }
    }
    const auto d = c.embedding_length, h = c.key_length, f = c.feed_forward_length;
    if (!d || !f || c.block_count != w.layers.size()) {
        throw std::invalid_argument("Invalid Qwen3 session configuration or capacity");
    }
    const auto q = product(h, c.query_head_count);
    const auto kv = product(h, c.key_value_head_count);
    check_shape(w.token_embedding, {d, c.vocab_size});
    check_shape(w.final_norm, {d});
    if (w.output) check_shape(*w.output, {d, c.vocab_size});
    for (const auto& l : w.layers) {
        check_shape(l.attention_norm, {d});
        check_shape(l.query, {d, q});
        check_shape(l.key, {d, kv});
        check_shape(l.value, {d, kv});
        check_shape(l.attention_output, {q, d});
        check_shape(l.query_norm, {h});
        check_shape(l.key_norm, {h});
        check_shape(l.ffn_norm, {d});
        check_shape(l.ffn_gate, {d, f});
        check_shape(l.ffn_up, {d, f});
        check_shape(l.ffn_down, {f, d});
    }
}

KVCache make_cache(const Weights& w, std::size_t capacity, OutputBackend backend) {
    require_output_backend(backend);
    validate_shapes(w, capacity);
    const auto& c = w.config;
    const auto h = c.key_length;
    return KVCache(c.block_count, c.key_value_head_count, capacity, h);
}

void check_stop(std::stop_token stop) {
    if (stop.stop_requested()) throw ForwardCancelled();
}

void check(cpu::CpuOpStatus status) {
    if (status != cpu::CpuOpStatus::Success) throw std::runtime_error("Qwen3 CPU operator failed");
}

// GGUF [input, output] has contiguous input coordinates, unlike Tensor::at.
// Accumulate in double like the CPU reference matmul. Avoid per-element
// diagnostics on this path and check every projected result instead.
void project(std::span<float> out, const Tensor& w, std::span<const float> x) {
    const float* row = w.data();
    const float* src = x.data();
    const auto n = x.size();
    for (float& y : out) {
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) sum += static_cast<double>(row[i]) * src[i];
        if (!std::isfinite(sum) || std::abs(sum) > std::numeric_limits<float>::max()) {
            throw std::runtime_error("Qwen3 projection outside finite FP32 range");
        }
        y = static_cast<float>(sum);
        row += n;
    }
}

} // namespace

Session::Session(const Weights& w, std::size_t capacity, OutputBackend backend)
    : weights_(w), cache_(make_cache(w, capacity, backend)),
      hidden_(w.config.embedding_length), norm_(hidden_.size()),
      query_(w.config.query_head_count * w.config.key_length),
      key_(w.config.key_value_head_count * w.config.key_length),
      value_(key_.size()), attention_(query_.size()), projection_(hidden_.size()),
      gate_(w.config.feed_forward_length), up_(gate_.size()), logits_(w.config.vocab_size) {
#if LION_QWEN3_CUDA
    if (backend == OutputBackend::cuda) {
        cuda_output_ = std::make_unique<CudaOutput>(w.output_weight());
    }
#endif
}

Session::~Session() = default;

void Session::reset() noexcept {
    cache_.reset();
    position_ = 0;
    ended_ = false;
}

void Session::step(TokenId id, std::stop_token stop) {
    const auto& c = weights_.config;
    const auto offset = static_cast<std::size_t>(id) * c.embedding_length;
    std::copy_n(weights_.token_embedding.data() + offset, hidden_.size(), hidden_.data());
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.key_length));
    for (std::size_t i = 0; i < c.block_count; ++i) {
        check_stop(stop);
        const auto& l = weights_.layers[i];
        check(cpu::rmsnorm_f32(norm_, hidden_, l.attention_norm.values(), c.rms_norm_epsilon));
        project(query_, l.query, norm_);
        project(key_, l.key, norm_);
        project(value_, l.value, norm_);
        if (qk_rmsnorm_f32(query_, key_, l.query_norm.values(), l.key_norm.values(),
                           c.query_head_count, c.key_value_head_count, c.key_length,
                           c.rms_norm_epsilon) != AttentionStatus::Success) {
            throw std::runtime_error("Qwen3 Q/K normalization failed");
        }
        if (attention_step_f32(query_, key_, value_, attention_, cache_, i, position_,
                               c.query_head_count, c.key_value_head_count, c.key_length,
                               scale) != AttentionStatus::Success) {
            throw std::runtime_error("Qwen3 attention failed");
        }
        project(projection_, l.attention_output, attention_);
        check(cpu::add_f32(hidden_, hidden_, projection_));

        check(cpu::rmsnorm_f32(norm_, hidden_, l.ffn_norm.values(), c.rms_norm_epsilon));
        project(gate_, l.ffn_gate, norm_);
        project(up_, l.ffn_up, norm_);
        check(cpu::silu_f32(gate_, gate_));
        for (std::size_t j = 0; j < gate_.size(); ++j) gate_[j] *= up_[j];
        project(projection_, l.ffn_down, gate_);
        check(cpu::add_f32(hidden_, hidden_, projection_));
    }
    ++position_;
}

std::span<const float> Session::prefill(std::span<const TokenId> ids, std::stop_token stop) {
    if (ended_) throw std::logic_error("Qwen3 session ended");
    if (ids.empty()) throw std::invalid_argument("Empty Qwen3 prompt");
    if (ids.size() > capacity() - position_) throw std::length_error("Qwen3 context full");
    for (auto id : ids) {
        if (id >= weights_.config.vocab_size) throw std::out_of_range("Invalid Qwen3 token");
    }
    try {
        for (auto id : ids) step(id, stop);
        check_stop(stop);
        check(cpu::rmsnorm_f32(norm_, hidden_, weights_.final_norm.values(),
                               weights_.config.rms_norm_epsilon));
#if LION_QWEN3_CUDA
        if (cuda_output_) {
            cuda_output_->project(logits_, norm_);
        } else
#endif
        {
            project(logits_, weights_.output_weight(), norm_);
        }
        check_stop(stop);
        return logits_;
    } catch (...) {
        // Some layers may already have appended K/V for the current token.
        reset();
        throw;
    }
}

std::span<const float> Session::decode(TokenId id, std::stop_token stop) {
    if (ended_) throw std::logic_error("Qwen3 session ended");
    if (id == weights_.config.eos_token_id) {
        ended_ = true;
        return {};
    }
    return prefill({&id, 1}, stop);
}

namespace {
constexpr std::size_t batch_rows = 256;
constexpr std::size_t tile_elements = 256;
constexpr std::size_t projection_bytes = (batch_rows + tile_elements) * sizeof(float);

// Feed-forward width of the session buffers: dense blocks use the dense FFN
// length, MoE blocks the expert length (768 in the pinned GGUF).
std::size_t ffn_length(const CompactWeights& w) {
    return w.is_moe() ? w.config.expert_feed_forward_length : w.config.feed_forward_length;
}

bool uses_q8(const CompactWeights& w) {
    const auto quantized = [](const CompactTensor& t) {
        return t.type() == gguf::TensorType::q4_k || t.type() == gguf::TensorType::q6_k;
    };
    if (w.is_moe()) {
        for (const auto& l : w.moe_layers) {
            if (quantized(l.query) || quantized(l.key) || quantized(l.value) ||
                quantized(l.attention_output) || quantized(l.ffn_gate_exps) ||
                quantized(l.ffn_up_exps) || quantized(l.ffn_down_exps)) return true;
        }
        return false;
    }
    const auto& c = w.config;
    if (c.block_count != 36 || c.embedding_length != 2560 || c.key_length != 128 ||
        c.query_head_count != 32 || c.key_value_head_count != 8 ||
        c.feed_forward_length != 9728) return false;
    if (quantized(w.output_weight())) return true;
    for (const auto& l : w.layers) {
        if (quantized(l.query) || quantized(l.key) || quantized(l.value) ||
            quantized(l.attention_output) || quantized(l.ffn_gate) ||
            quantized(l.ffn_up) || quantized(l.ffn_down)) return true;
    }
    return false;
}

std::size_t checked_sum(std::initializer_list<std::size_t> terms) {
    std::size_t total = 0;
    for (auto term : terms) {
        if (term > std::numeric_limits<std::size_t>::max() - total) {
            throw std::overflow_error("Compact Qwen3 workspace size overflow");
        }
        total += term;
    }
    return total;
}

const CompactWeights& prepare_compact(const CompactWeights& w, std::size_t capacity,
                                      std::size_t budget, OutputBackend backend) {
    const auto required = compact_workspace_bytes(w, capacity);
    if (required > budget) {
        throw std::length_error("Compact Qwen3 workspace requires " + std::to_string(required) +
                                " bytes, budget is " + std::to_string(budget));
    }
    require_output_backend(backend);
    if (backend == OutputBackend::cuda) {
        const auto& output = w.output_weight();
        if (output.rows() > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::overflow_error("Compact Qwen3 CUDA host staging size overflow");
        }
        auto staging = output.rows() * sizeof(float);
        if (!uses_q8(w)) {
            const auto max_input = std::max({w.config.embedding_length,
                w.config.query_head_count * w.config.key_length,
                w.config.key_value_head_count * w.config.key_length,
                w.config.feed_forward_length});
            const auto packed = ((max_input + detail::q8_k_elements - 1) / detail::q8_k_elements) *
                                sizeof(detail::Q8KBlock);
            if (packed > std::numeric_limits<std::size_t>::max() - staging) {
                throw std::overflow_error("Compact Qwen3 CUDA host staging size overflow");
            }
            staging += packed;
        }
        if (staging > budget - required) {
            throw std::length_error("Compact Qwen3 CUDA host staging requires " +
                                    std::to_string(staging) + " additional bytes, remaining " +
                                    std::to_string(budget - required));
        }
    }
    return w;
}

std::unique_ptr<CompactCudaOutput> make_compact_cuda_output(OutputBackend backend,
                                                           const CompactWeights& w) {
    if (backend == OutputBackend::cpu) return nullptr;
    if (backend == OutputBackend::cuda) {
#if LION_QWEN3_CUDA
        return std::make_unique<CompactCudaOutput>(w.output_weight());
#else
        throw std::runtime_error("CUDA output unavailable: this build has no CUDA projection");
#endif
    }
    throw std::invalid_argument("Unknown Qwen3 output backend");
}

std::span<const float> read_vector(const CompactTensor& tensor, std::size_t row,
                                   std::span<float> scratch) {
    auto out = scratch.first(tensor.columns());
    tensor.decode(row, 0, out);
    for (float x : out) {
        if (!std::isfinite(x)) throw std::domain_error("Nonfinite Qwen3 weight vector");
    }
    return out;
}

// Decode every encoded row of one MoE matrix (router) into caller storage in
// GGUF row order, rejecting nonfinite values. route_top8_f32 consumes the
// whole [embedding_length * expert_count] span, one row per expert.
std::span<const float> read_matrix(const CompactTensor& tensor, std::span<float> scratch) {
    const auto columns = tensor.columns();
    if (scratch.size() != tensor.rows() * columns) {
        throw std::invalid_argument("Qwen3 MoE matrix scratch size mismatch");
    }
    for (std::size_t row = 0; row < tensor.rows(); ++row) {
        tensor.decode(row, 0, scratch.subspan(row * columns, columns));
    }
    for (float x : scratch) {
        if (!std::isfinite(x)) throw std::domain_error("Nonfinite Qwen3 MoE router");
    }
    return scratch;
}
} // namespace

std::size_t compact_workspace_bytes(const CompactWeights& w, std::size_t capacity) {
    validate_shapes(w, capacity);
    if (capacity > 4096) throw std::length_error("Compact Qwen3 context exceeds 4096");
    const auto& c = w.config;
    const auto d = c.embedding_length, h = c.key_length, f = ffn_length(w);
    const auto q = product(c.query_head_count, h);
    const auto kv = product(c.key_value_head_count, h);
    const auto cache = product(product(c.block_count, capacity), product(2, kv));
    // activations: hidden, norm, query, key, value, attention, projection, gate,
    // up, logits, scale scratch and key scale scratch. MoE adds the weighted
    // expert accumulator and the decoded router matrix, one row per expert.
    const auto moe_output = w.is_moe() ? d : 0;
    const auto router = w.is_moe() ? product(c.expert_count, d) : 0;
    const auto activations = checked_sum({d, d, q, kv, kv, q, d, f,
                                          f, c.vocab_size, std::max(d, h), h, moe_output, router});
    // attention_step_f32: rotated Q/K, output, inverse frequencies and two score arrays.
    const auto attention = checked_sum({product(checked_sum({q, kv, q}), sizeof(float)),
        product(checked_sum({h / 2, capacity, capacity}), sizeof(double))});
    const auto max_input = std::max({d, q, kv, f});
    const auto packed = uses_q8(w)
        ? product((max_input + 255) / 256, sizeof(detail::Q8KBlock)) : 0;
    return checked_sum({product(cache, sizeof(float)), product(c.block_count, sizeof(std::size_t)),
                        product(activations, sizeof(float)), projection_bytes, attention, packed});
}

CompactSession::CompactSession(const CompactWeights& w, std::size_t capacity,
                               std::size_t workspace_budget_bytes, OutputBackend backend)
    : weights_(prepare_compact(w, capacity, workspace_budget_bytes, backend)),
      cuda_output_(make_compact_cuda_output(backend, weights_)),
      cache_(w.config.block_count, w.config.key_value_head_count, capacity, w.config.key_length),
      workspace_(batch_rows, tile_elements, projection_bytes),
      hidden_(w.config.embedding_length), norm_(hidden_.size()),
      query_(w.config.query_head_count * w.config.key_length),
      key_(w.config.key_value_head_count * w.config.key_length),
      value_(key_.size()), attention_(query_.size()), projection_(hidden_.size()),
      gate_(ffn_length(w)), up_(gate_.size()), logits_(w.config.vocab_size),
      moe_output_(w.is_moe() ? hidden_.size() : 0),
      router_(w.is_moe() ? product(w.config.expert_count, hidden_.size()) : 0),
      scales_(std::max(hidden_.size(), w.config.key_length)), key_scales_(w.config.key_length),
      x64_quantized_(uses_q8(w)), packed_q8_(x64_quantized_ || backend == OutputBackend::cuda ?
          (std::max({w.config.embedding_length,
          w.config.query_head_count * w.config.key_length,
          w.config.key_value_head_count * w.config.key_length,
          ffn_length(w)}) + 255) / 256 : 0) {}

CompactSession::~CompactSession() = default;

void CompactSession::project(std::span<float> out, const CompactTensor& matrix,
                             std::span<const float> input, std::stop_token stop) {
    if (x64_quantized_ && (matrix.type() == gguf::TensorType::q4_k ||
        matrix.type() == gguf::TensorType::q6_k)) {
        if (input.size() != matrix.columns() || out.size() != matrix.rows() ||
            input.empty() || input.size() % detail::q8_k_elements != 0 ||
            input.size() / detail::q8_k_elements > packed_q8_.size()) {
            throw std::invalid_argument("Qwen3 Q8_K projection shape mismatch");
        }
        auto packed = std::span(packed_q8_).first(input.size() / detail::q8_k_elements);
        if (detail::quantize_q8_k(input, packed) != detail::Q8KStatus::success)
            throw std::runtime_error("Qwen3 Q8_K packing failed");
        const auto dot = matrix.type() == gguf::TensorType::q4_k
            ? detail::dot_q4_k_q8_k : detail::dot_q6_k_q8_k;
        for (std::size_t row = 0; row < out.size(); ++row) {
            check_stop(stop);
            if (!dot(matrix.encoded_row(row), packed, out[row]))
                throw std::runtime_error("Qwen3 quantized dot failed");
        }
        return;
    }
    for (std::size_t first = 0; first < out.size();) {
        check_stop(stop);
        const auto count = std::min(workspace_.output_capacity(), out.size() - first);
        project_rows_f32(matrix, first, input, out.subspan(first, count), workspace_);
        first += count;
    }
}

void CompactSession::project_cuda_logits(std::span<float> out, std::span<const float> input,
                                         std::stop_token stop) {
#if LION_QWEN3_CUDA
    if (!cuda_output_) throw std::logic_error("Missing compact CUDA output");
    if (input.empty() || input.size() % detail::q8_k_elements != 0 ||
        input.size() / detail::q8_k_elements > packed_q8_.size() ||
        out.size() != cuda_output_->rows()) {
        throw std::invalid_argument("Qwen3 CUDA output shape mismatch");
    }
    const auto packed = std::span(packed_q8_).first(input.size() / detail::q8_k_elements);
    check_stop(stop);
    if (detail::quantize_q8_k(input, packed) != detail::Q8KStatus::success) {
        throw std::runtime_error("Qwen3 Q8_K packing failed");
    }
    cuda_output_->project(out, packed, stop);
#else
    (void)out;
    (void)input;
    (void)stop;
    throw std::logic_error("CUDA output unavailable in this build");
#endif
}

void CompactSession::reset() noexcept {
    cache_.reset();
    position_ = 0;
    ended_ = false;
}

void CompactSession::step(TokenId id, std::stop_token stop) {
    check_stop(stop);
    const auto& c = weights_.config;
    read_vector(weights_.token_embedding, id, hidden_);
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.key_length));
    // Attention and the first residual are identical for dense and MoE blocks;
    // only the feed-forward differs, so the shared part runs over either view.
    const auto attention_pass = [&](const auto& layer, std::size_t block) {
        const auto attn_weights = read_vector(layer.attention_norm, 0, scales_);
        if (x64_quantized_) check(detail::rmsnorm_rows_x64(norm_, hidden_, attn_weights, 1,
                                                          c.rms_norm_epsilon));
        else check(cpu::rmsnorm_f32(norm_, hidden_, attn_weights, c.rms_norm_epsilon));
        project(query_, layer.query, norm_, stop);
        project(key_, layer.key, norm_, stop);
        project(value_, layer.value, norm_, stop);
        const auto q_weights = read_vector(layer.query_norm, 0, scales_);
        const auto k_weights = read_vector(layer.key_norm, 0, key_scales_);
        const bool qk_ok = x64_quantized_
            ? detail::rmsnorm_rows_x64(query_, query_, q_weights, c.query_head_count,
                                       c.rms_norm_epsilon) == cpu::CpuOpStatus::Success &&
              detail::rmsnorm_rows_x64(key_, key_, k_weights, c.key_value_head_count,
                                       c.rms_norm_epsilon) == cpu::CpuOpStatus::Success
            : qk_rmsnorm_f32(query_, key_, q_weights, k_weights, c.query_head_count,
                             c.key_value_head_count, c.key_length,
                             c.rms_norm_epsilon) == AttentionStatus::Success;
        if (!qk_ok) {
            throw std::runtime_error("Qwen3 Q/K normalization failed");
        }
        if (attention_step_f32(query_, key_, value_, attention_, cache_, block, position_,
                               c.query_head_count, c.key_value_head_count, c.key_length,
                               scale, nullptr, x64_quantized_) != AttentionStatus::Success) {
            throw std::runtime_error("Qwen3 attention failed");
        }
        project(projection_, layer.attention_output, attention_, stop);
        check(cpu::add_f32(hidden_, hidden_, projection_));
    };
    for (std::size_t i = 0; i < c.block_count; ++i) {
        check_stop(stop);
        if (weights_.is_moe()) {
            const auto& l = weights_.moe_layers[i];
            attention_pass(l, i);
            const auto ffn_weights = read_vector(l.ffn_norm, 0, scales_);
            if (x64_quantized_) check(detail::rmsnorm_rows_x64(norm_, hidden_, ffn_weights, 1,
                                                              c.rms_norm_epsilon));
            else check(cpu::rmsnorm_f32(norm_, hidden_, ffn_weights, c.rms_norm_epsilon));
            moe::RouterSelection selection;
            const auto router = read_matrix(l.ffn_gate_inp, router_);
            if (moe::route_top8_f32(std::span<const float>(norm_), router, selection) !=
                moe::RouterStatus::Success) {
                throw std::runtime_error("Qwen3 MoE routing failed");
            }
            std::fill(moe_output_.begin(), moe_output_.end(), 0.0f);
            for (std::size_t k = 0; k < moe::kMoeRouterTopK; ++k) {
                check_stop(stop);
                // ggml_compute_forward_top_k_f32 swaps the first two selected
                // experts. Addition is associative mathematically, not in FP32.
                const auto slot = k == 0 ? 1 : k == 1 ? 0 : k;
                const auto expert = selection.experts[slot];
                project(gate_, l.ffn_gate_exps.expert(expert), norm_, stop);
                project(up_, l.ffn_up_exps.expert(expert), norm_, stop);
                if (x64_quantized_) {
                    if (detail::swiglu_x64_f32_in_place(gate_, up_) != detail::SwiGLUStatus::success)
                        throw std::runtime_error("Qwen3 SwiGLU failed");
                } else {
                    check(cpu::silu_f32(gate_, gate_));
                    for (std::size_t j = 0; j < gate_.size(); ++j) gate_[j] *= up_[j];
                }
                project(projection_, l.ffn_down_exps.expert(expert), gate_, stop);
                const auto weight = selection.weights[slot];
                for (std::size_t j = 0; j < projection_.size(); ++j) {
                    // GGML materializes the weighted tensor before adding it;
                    // do not contract the multiply and accumulation into FMA.
                    volatile float weighted = weight * projection_[j];
                    moe_output_[j] += weighted;
                }
            }
            check(cpu::add_f32(hidden_, hidden_, moe_output_));
            continue;
        }
        const auto& l = weights_.layers[i];
        attention_pass(l, i);
        const auto ffn_weights = read_vector(l.ffn_norm, 0, scales_);
        if (x64_quantized_) check(detail::rmsnorm_rows_x64(norm_, hidden_, ffn_weights, 1,
                                                          c.rms_norm_epsilon));
        else check(cpu::rmsnorm_f32(norm_, hidden_, ffn_weights, c.rms_norm_epsilon));
        project(gate_, l.ffn_gate, norm_, stop);
        project(up_, l.ffn_up, norm_, stop);
        if (x64_quantized_) {
            if (detail::swiglu_x64_f32_in_place(gate_, up_) != detail::SwiGLUStatus::success)
                throw std::runtime_error("Qwen3 SwiGLU failed");
        } else {
            check(cpu::silu_f32(gate_, gate_));
            for (std::size_t j = 0; j < gate_.size(); ++j) gate_[j] *= up_[j];
        }
        project(projection_, l.ffn_down, gate_, stop);
        check(cpu::add_f32(hidden_, hidden_, projection_));
    }
    ++position_;
}

std::span<const float> CompactSession::prefill(std::span<const TokenId> ids, std::stop_token stop) {
    if (ended_) throw std::logic_error("Qwen3 session ended");
    if (ids.empty()) throw std::invalid_argument("Empty Qwen3 prompt");
    if (ids.size() > capacity() - position_) throw std::length_error("Qwen3 context full");
    for (auto id : ids) {
        if (id >= weights_.config.vocab_size) throw std::out_of_range("Invalid Qwen3 token");
    }
    try {
        for (auto id : ids) step(id, stop);
        check_stop(stop);
        const auto final_weights = read_vector(weights_.final_norm, 0, scales_);
        if (x64_quantized_) check(detail::rmsnorm_rows_x64(norm_, hidden_, final_weights, 1,
                                                          weights_.config.rms_norm_epsilon));
        else check(cpu::rmsnorm_f32(norm_, hidden_, final_weights,
                                   weights_.config.rms_norm_epsilon));
        if (cuda_output_) {
            project_cuda_logits(logits_, norm_, stop);
        } else {
            project(logits_, weights_.output_weight(), norm_, stop);
        }
        check_stop(stop);
        return logits_;
    } catch (...) {
        reset();
        throw;
    }
}

std::span<const float> CompactSession::decode(TokenId id, std::stop_token stop) {
    if (ended_) throw std::logic_error("Qwen3 session ended");
    if (id == weights_.config.eos_token_id) {
        ended_ = true;
        return {};
    }
    return prefill({&id, 1}, stop);
}

} // namespace lion::qwen3
