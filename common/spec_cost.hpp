// spec_cost.hpp — cost-model-driven speculative depth choice for llama.cpp.
//
// Shape ported from Strata (github.com/Niko1221/Strata, MIT), engine/src/spec/controller.cpp
// and engine/include/strata/spec/controller.hpp @ commit 1503ce9f (2026-12-19):
//   * step_ms(k) verify-cost model: dense term + MoE distinct-expert term + sync + drafting  (controller.cpp:8-18)
//   * choose() maximizing expected-committed-tokens / step-ms, with the min-gain off-switch:
//     if the best candidate cannot beat plain decoding by min_gain, speculate nothing        (controller.cpp:36-55)
//   * observe(): per-position EMA of acceptance, plus the pull-toward-deeper rule so the window
//     can grow when everything drafted was accepted                                          (controller.cpp:57-71)
//
// What is NOT ported: Strata's calibration numbers. Their dense_ms / dense_ratio / distinct_ratio /
// priors were measured on x86 desktops with GPU-attached tiers; Strata has no linux-aarch64 engine
// at all (terminal/strata_control/targets.py:25-31) and no ARM big.LITTLE measurement anywhere in
// the repo (docs/llama-cpp/strata-portability.md section 0, R2). Every default here is either
// structurally neutral (flat ratios, prior 0.5) or absent (uncalibrated -> static passthrough).
//
// CPU-only specialization (strata-portability.md R2 sketch, step 1): hit_rate is fixed to 0 —
// there is no VRAM expert tier on this machine, so the MoE term is cpu_all_miss_ms * U(n) *
// (1 + extra_use_cost * (n/U(n) - 1)) with no hit-rate discount.
//
// Bounded-failure contract (lead directive): an uncalibrated controller returns k = -1 and the
// caller keeps its existing static/adaptive width; a calibrated controller whose best candidate
// cannot beat baseline * (1 + min_gain) returns k = 0 (speculate nothing this round), which the
// draft loop handles as a plain decode block. Neither path can be worse than the static behavior
// it replaces, because it does not replace it until calibrated, and when calibrated it can only
// choose "nothing" over "something that does not pay".
#pragma once

#include <array>
#include <string>
#include <vector>

// Internal ceiling on the depth the controller reasons about. The caller's [n_min, n_max] window
// may exceed this; candidates above it are not considered (the static/adaptive path still can).
constexpr int SPEC_COST_K_MAX = 16;

namespace spec_cost_detail {

// Flat ratio table. The ratios MULTIPLY their terms, so "no information" must mean 1.0 — a
// zero default silently deletes the dense and MoE costs of a verify round and prices it at
// sync_ms alone (0 by default), which makes the baseline rate +inf and pins choose() at k = 0
// forever. std::array value-initialises to 0.0 and has no "fill with 1" initialiser, hence
// this helper. Kept as a free function so spec_cost_model stays an aggregate.
inline std::array<double, SPEC_COST_K_MAX + 1> flat_ratios(void) {
    std::array<double, SPEC_COST_K_MAX + 1> r;
    r.fill(1.0);
    return r;
}

}  // namespace spec_cost_detail

struct spec_cost_model {
    // one-token dense (non-expert) verify pass, ms
    double dense_ms = 0.0;
    // verify cost multiplier by number of verified tokens n = k+1 (index n-1); 1.0 = flat
    std::array<double, SPEC_COST_K_MAX + 1> dense_ratio = spec_cost_detail::flat_ratios();
    // single-token all-experts-miss CPU pass, ms (the MoE floor term)
    double cpu_all_miss_ms = 0.0;
    // distinct experts touched by n tokens, in units of one token's experts (index n-1); 1.0 = flat
    std::array<double, SPEC_COST_K_MAX + 1> distinct_ratio = spec_cost_detail::flat_ratios();
    // cost of each extra token routed to an already-missed expert, fraction of one read
    double extra_use_cost = 0.0;
    // fixed per-step synchronization overhead, ms
    double sync_ms = 0.0;
    // per drafted token (draft-model forward), ms
    double draft_ms = 0.0;

    // hit_rate is structurally 0 on this machine (no VRAM expert tier); not a field on purpose.

    // Verify + draft cost for a round that drafts k tokens (verifies n = k+1). Out-of-range k is
    // clamped; ratios past the array are the last entry (flat tail).
    double step_ms(int k) const;
};

struct spec_depth_choice {
    int    k = -1;              // drafted tokens; 0 = speculate nothing; -1 = passthrough (uncalibrated)
    double expected_tokens = 1.0;
    double rate = 0.0;          // expected tokens per ms
};

class spec_depth_controller {
public:
    // min_gain: fraction by which the best candidate must beat plain decoding to speculate at all
    //           (Strata's plan constant, 5% — a policy knob, not a hardware calibration).
    // ema:      per-position acceptance learning rate (Strata's 0.05).
    explicit spec_depth_controller(spec_cost_model cost = {}, double min_gain = 0.05, double ema = 0.05);

    // Read calibration from LLAMA_SPEC_COST_* environment variables. Required: DENSE_MS,
    // CPU_ALL_MISS_MS, DRAFT_MS. Optional (defaults shown): DENSE_RATIOS / DISTINCT_RATIOS
    // (comma lists, flat 1.0 when absent), EXTRA_USE_COST (0), SYNC_MS (0), MIN_GAIN (0.05),
    // EMA (0.05). Missing required -> uncalibrated (static passthrough), never a guess.
    static spec_depth_controller from_env();

    bool calibrated() const { return calibrated_; }

    // Best depth for this round in [k_min, k_max] (clamped to [1, SPEC_COST_K_MAX]), or 0 when
    // speculating cannot pay, or -1 when uncalibrated (caller keeps its static width).
    spec_depth_choice choose(int k_min, int k_max) const;

    // Feed one verification round: k tokens were drafted, `accepted` of them matched (a prefix).
    void observe(int k, int accepted);

    double per_pos_acceptance(int i) const { return (i >= 0 && i < SPEC_COST_K_MAX) ? per_pos_[i] : 0.0; }
    const spec_cost_model & cost() const { return cost_; }

private:
    static double expected_tokens(const std::array<double, SPEC_COST_K_MAX> & p, int k);

    spec_cost_model cost_;
    double min_gain_;
    double ema_;
    bool   calibrated_ = false;
    // per-position conditional acceptance; prior 0.5 (neutral — Strata's 0.86 prior is their
    // measurement on their hardware and is deliberately not carried over)
    std::array<double, SPEC_COST_K_MAX> per_pos_;
};
