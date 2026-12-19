// E1 synthetic tests for the pure Qwen3 MoE router (top-8 over 128 experts).
// No GGUF is loaded and no inference runs here; fixtures are generated in code.
#include "lion/qwen3_moe_router.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using lion::qwen3::moe::RouterStatus;
using lion::qwen3::moe::RouterSelection;
using lion::qwen3::moe::kMoeRouterExperts;
using lion::qwen3::moe::kMoeRouterTopK;
using lion::qwen3::moe::route_top8_f32;
using lion::qwen3::moe::router_logits_f32;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Deterministic generator: values in [-1, 1), bitwise repeatable everywhere.
struct Lcg {
    std::uint64_t state = 0x243F6A8885A308D3u;
    std::uint32_t next_u24() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 40);  // 24 bits
    }
    float next_symmetric() { return static_cast<float>(next_u24()) / 8388608.0f - 1.0f; }
};

// Double-precision reference of the same contract: softmax, top-8, ties to the
// lower index, renormalized. Used only to detect selection mistakes, never to
// require bit equality.
void reference_route(const std::vector<float>& token, const std::vector<float>& router,
                     std::array<std::uint32_t, kMoeRouterTopK>& experts,
                     std::array<double, kMoeRouterTopK>& weights) {
    std::array<double, kMoeRouterExperts> logits{};
    for (std::size_t j = 0; j < kMoeRouterExperts; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < token.size(); ++i) sum += static_cast<double>(token[i]) * router[j * token.size() + i];
        logits[j] = sum;
    }
    double maximum = logits[0];
    for (double value : logits) maximum = std::max(maximum, value);
    std::array<double, kMoeRouterExperts> probs{};
    double total = 0.0;
    for (std::size_t j = 0; j < kMoeRouterExperts; ++j) {
        probs[j] = std::exp(logits[j] - maximum);
        total += probs[j];
    }
    experts.fill(0);
    weights.fill(0.0);
    std::array<double, kMoeRouterExperts> sorted = probs;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>{});
    const double threshold = sorted[kMoeRouterTopK - 1];
    std::size_t slot = 0;
    for (std::size_t j = 0; j < kMoeRouterExperts; ++j) {
        if (probs[j] > threshold) {
            std::size_t back = slot++;
            while (back > 0 && weights[back - 1] < probs[j]) {
                experts[back] = experts[back - 1];
                weights[back] = weights[back - 1];
                --back;
            }
            experts[back] = static_cast<std::uint32_t>(j);
            weights[back] = probs[j];
        }
    }
    for (std::size_t j = 0; j < kMoeRouterExperts && slot < kMoeRouterTopK; ++j) {
        if (probs[j] == threshold) {
            experts[slot] = static_cast<std::uint32_t>(j);
            weights[slot] = probs[j];
            ++slot;
        }
    }
    double window = 0.0;
    for (double weight : weights) window += weight;
    if (window > 0.0) for (double& weight : weights) weight /= window;
}

float selection_error(const RouterSelection& got, const std::array<std::uint32_t, kMoeRouterTopK>& want,
                      const std::array<double, kMoeRouterTopK>& want_w) {
    float worst = 0.0f;
    for (std::size_t slot = 0; slot < kMoeRouterTopK; ++slot) {
        check(got.experts[slot] == want[slot], "selected expert order");
        const double delta = std::fabs(static_cast<double>(got.weights[slot]) - want_w[slot]);
        const double span = std::max(1.0, std::fabs(want_w[slot]));
        worst = std::max(worst, static_cast<float>(delta / span));
    }
    return worst;
}

// Build a router whose expert j row is the basis vector (logit_j = x[j] for
// j < dim) and every remaining row a quiet value that never reaches the top-8.
std::vector<float> basis_router(std::size_t dim, const std::vector<float>& x, float quiet) {
    std::vector<float> router(dim * kMoeRouterExperts, 0.0f);
    for (std::size_t j = dim; j < kMoeRouterExperts; ++j) {
        for (std::size_t i = 0; i < dim; ++i) router[j * dim + i] = -quiet;
    }
    for (std::size_t j = 0; j < dim && j < kMoeRouterExperts; ++j) router[j * dim + j] = x[j];
    return router;
}

void basis_and_order() {
    {
        const std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};
        const auto router = basis_router(x.size(), x, 100.0f);
        RouterSelection selection{};
        check(route_top8_f32(x, router, selection) == RouterStatus::Success, "basis route");
        check(selection.experts[0] == 3 && selection.experts[1] == 2 &&
                  selection.experts[2] == 1 && selection.experts[3] == 0,
              "basis order follows descending logits");
        for (std::size_t slot = 1; slot < kMoeRouterTopK; ++slot) {
            check(selection.weights[slot - 1] >= selection.weights[slot], "weights descending");
        }
    }
}

void uniform_ties() {
    const std::size_t dim = 8;
    std::vector<float> x(dim, 1.0f);
    std::vector<float> router(dim * kMoeRouterExperts, 1.0f);  // every logit identical
    RouterSelection selection{};
    check(route_top8_f32(x, router, selection) == RouterStatus::Success, "uniform route");
    for (std::size_t slot = 0; slot < kMoeRouterTopK; ++slot) {
        check(selection.experts[slot] == slot, "uniform tie keeps the lower expert index");
        check(selection.weights[slot] == 0.125f, "uniform weight is exactly 1/8");
    }
}

void partial_tie() {
    // Experts 5 and 2 hold exactly the same top logit; 2 must come first.
    const std::size_t dim = 4;
    const std::vector<float> x{1.5f, -0.5f, 2.0f, 1.0f};
    const std::vector<float> row{0.25f, 0.25f, 0.25f, 0.25f};
    std::vector<float> router(dim * kMoeRouterExperts, -2.0f);
    router[5 * dim + 0] = row[0];
    router[5 * dim + 1] = row[1];
    router[5 * dim + 2] = row[2];
    router[5 * dim + 3] = row[3];
    router[2 * dim + 0] = row[0];
    router[2 * dim + 1] = row[1];
    router[2 * dim + 2] = row[2];
    router[2 * dim + 3] = row[3];
    RouterSelection selection{};
    check(route_top8_f32(x, router, selection) == RouterStatus::Success, "partial tie route");
    check(selection.experts[0] == 2 && selection.experts[1] == 5, "pair tie resolves to lower index");
}

void dominant_expert() {
    const std::size_t dim = 16;
    const std::vector<float> x(dim, 0.5f);  // fixed positive vector, logit 5 = 800
    std::vector<float> router(dim * kMoeRouterExperts, 0.0f);
    for (std::size_t i = 0; i < dim; ++i) router[5 * dim + i] = 100.0f;
    RouterSelection selection{};
    check(route_top8_f32(x, router, selection) == RouterStatus::Success, "dominant route");
    check(selection.experts[0] == 5, "dominant expert wins position 0");
    check(selection.weights[0] > 0.9999f, "dominant expert takes almost all weight");
    check(selection.weights[0] <= 1.0f, "weight never exceeds 1");
}

void rejects_non_finite() {
    const std::size_t dim = 8;
    const std::vector<float> good_x(dim, 0.5f);
    const auto good_router = basis_router(dim, good_x, 10.0f);

    std::vector<float> x = good_x;
    x[3] = std::numeric_limits<float>::quiet_NaN();
    RouterSelection selection{};
    check(route_top8_f32(x, good_router, selection) == RouterStatus::NonFiniteInput, "NaN token");
    check(std::bit_cast<std::uint32_t>(selection.weights[0]) == 0, "rejected selection stays zero");

    x = good_x;
    x[3] = std::numeric_limits<float>::infinity();
    check(route_top8_f32(x, good_router, selection) == RouterStatus::NonFiniteInput, "Inf token");

    std::vector<float> router = good_router;
    router[7] = std::numeric_limits<float>::infinity();
    check(route_top8_f32(good_x, router, selection) == RouterStatus::NonFiniteInput, "Inf router");

    // Finite but enormous weights overflow the logit and must be rejected too.
    const std::vector<float> big_x{1e30f};
    const std::vector<float> big_router(kMoeRouterExperts, 1e30f);
    check(route_top8_f32(big_x, big_router, selection) == RouterStatus::NonFiniteInput,
          "logit overflow");
}

void rejects_dimensions() {
    const std::size_t dim = 4;
    const std::vector<float> x(dim, 1.0f);
    const auto router = basis_router(dim, x, 10.0f);
    RouterSelection selection{};
    std::vector<float> logits(kMoeRouterExperts - 1);
    check(router_logits_f32(x, router, logits) == RouterStatus::InvalidArgument,
          "short logits span");
    check(router_logits_f32(std::span<const float>{}, router, logits) == RouterStatus::InvalidArgument,
          "empty token");
    check(route_top8_f32(x, std::span<const float>(router).first(router.size() - 1), selection) ==
              RouterStatus::InvalidArgument,
          "router smaller than dim * experts");
}

void random_contract_sweep(std::uint32_t cases) {
    std::array<std::uint32_t, kMoeRouterTopK> want_experts{};
    std::array<double, kMoeRouterTopK> want_weights{};
    double worst_rel = 0.0;
    float worst_sum_delta = 0.0f;
    Lcg rng;
    for (std::uint32_t case_index = 0; case_index < cases; ++case_index) {
        const std::size_t dim = 2048;  // frozen geometry of the target block width
        std::vector<float> x(dim);
        for (float& value : x) value = rng.next_symmetric();
        std::vector<float> router(dim * kMoeRouterExperts);
        for (float& value : router) value = rng.next_symmetric() * 0.05f;
        RouterSelection selection{};
        check(route_top8_f32(x, router, selection) == RouterStatus::Success, "random route");
        reference_route(x, router, want_experts, want_weights);
        worst_rel = std::max(worst_rel, static_cast<double>(selection_error(selection, want_experts, want_weights)));
        float sum = 0.0f;
        for (float weight : selection.weights) sum += weight;
        worst_sum_delta = std::max(worst_sum_delta, std::fabs(sum - 1.0f));
        std::vector<std::uint32_t> ids(selection.experts.begin(), selection.experts.end());
        std::vector<std::uint32_t> unique = ids;
        std::sort(unique.begin(), unique.end());
        check(std::adjacent_find(unique.begin(), unique.end()) == unique.end(), "experts distinct");
    }
    std::printf("random sweep: cases=%u worst_rel_error=%.3e worst_sum_delta=%.3e\n", cases, worst_rel,
                worst_sum_delta);
    check(worst_rel < 1e-5, "random selection matches the double reference");
    check(worst_sum_delta < 1e-6f, "renormalized weights sum to 1");
}

void determinism_bits() {
    Lcg rng;
    const std::size_t dim = 2048;
    std::vector<float> x(dim);
    for (float& value : x) value = rng.next_symmetric();
    std::vector<float> router(dim * kMoeRouterExperts);
    for (float& value : router) value = rng.next_symmetric();
    RouterSelection first{}, second{};
    check(route_top8_f32(x, router, first) == RouterStatus::Success, "determinism first");
    check(route_top8_f32(x, router, second) == RouterStatus::Success, "determinism second");
    for (std::size_t slot = 0; slot < kMoeRouterTopK; ++slot) {
        check(std::bit_cast<std::uint32_t>(first.weights[slot]) ==
                  std::bit_cast<std::uint32_t>(second.weights[slot]),
              "bitwise repeatability");
    }
}

void x64_golden() {
    // Captured from ggml-cpu-x64.dll b13024 through ggml_get_type_traits_cpu(
    // GGML_TYPE_F32)->vec_dot, followed by the pinned softmax/top-k/renorm.
    // Three nontrivial 2048-wide rows exercise accumulation; the remaining
    // zero rows also cover the equal-probability tie path.
    constexpr std::size_t dim = 2048;
    Lcg rng;
    std::vector<float> x(dim);
    for (float& value : x) value = rng.next_symmetric();
    std::vector<float> router(dim * kMoeRouterExperts, 0.0f);
    for (std::size_t expert = 0; expert < 3; ++expert) {
        for (std::size_t i = 0; i < dim; ++i) {
            router[expert * dim + i] = rng.next_symmetric() * 0.05f;
        }
    }

    std::array<float, kMoeRouterExperts> logits{};
    check(router_logits_f32(x, router, logits) == RouterStatus::Success, "x64 golden logits");
    constexpr std::uint32_t expected_bits[]{0xbf965fb9u, 0x3c887a2bu, 0xbfa8a9bau};
    for (std::size_t expert = 0; expert < kMoeRouterExperts; ++expert) {
        const auto expected = expert < 3 ? expected_bits[expert] : 0u;
        check(std::bit_cast<std::uint32_t>(logits[expert]) == expected,
              "x64 FP32-product/FP64-accumulation bits");
    }

    RouterSelection selection{};
    check(route_top8_f32(x, router, selection) == RouterStatus::Success, "x64 golden route");
    constexpr std::array<std::uint32_t, kMoeRouterTopK> expected_experts{1, 3, 4, 5, 6, 7, 8, 9};
    constexpr std::array<std::uint32_t, kMoeRouterTopK> expected_weights{
        0x3e01e0aau, 0x3dff76abu, 0x3dff76abu, 0x3dff76abu,
        0x3dff76abu, 0x3dff76abu, 0x3dff76abu, 0x3dff76abu};
    for (std::size_t slot = 0; slot < kMoeRouterTopK; ++slot) {
        check(selection.experts[slot] == expected_experts[slot], "x64 golden expert");
        check(std::bit_cast<std::uint32_t>(selection.weights[slot]) == expected_weights[slot],
              "x64 softmax/top-k/renormalization bits");
    }
}

void throughput() {
    Lcg rng;
    const std::size_t dim = 2048;
    std::vector<float> x(dim);
    for (float& value : x) value = rng.next_symmetric();
    std::vector<float> router(dim * kMoeRouterExperts);
    for (float& value : router) value = rng.next_symmetric() * 0.05f;
    RouterSelection selection{};
    constexpr int warmup = 200;
    constexpr int iterations = 20000;
    for (int i = 0; i < warmup; ++i) (void)route_top8_f32(x, router, selection);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) (void)route_top8_f32(x, router, selection);
    const auto stop = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / iterations;
    std::printf("throughput: dim=%zu calls=%d mean=%.0f ns/call (128 x %zu MACs + softmax)\n", dim,
                iterations, ns, dim);
}

} // namespace

int main() {
    try {
        basis_and_order();
        uniform_ties();
        partial_tie();
        dominant_expert();
        rejects_non_finite();
        rejects_dimensions();
        determinism_bits();
        x64_golden();
        random_contract_sweep(200);
        throughput();
        std::printf("qwen3 moe router e1: synthetic contract tests passed\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}