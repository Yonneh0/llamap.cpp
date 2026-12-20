// spec_cost.cpp — see spec_cost.hpp for provenance and the bounded-failure contract.
#include "spec_cost.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

double spec_cost_model::step_ms(int k) const {
    const int n = std::clamp(k + 1, 1, SPEC_COST_K_MAX + 1);
    // dense term: one-token pass scaled by the verified-token count
    const int ri = std::min(n - 1, SPEC_COST_K_MAX);
    const double dense = dense_ms * dense_ratio[ri];
    // MoE term (hit_rate structurally 0 on CPU-only): distinct experts grow as U(n); each extra
    // token routed to a missed expert adds a fraction of a read. U measured in units of one
    // token's experts — same shape as Strata controller.cpp:11-15, no shared numbers.
    const int  di = std::min(n - 1, SPEC_COST_K_MAX);
    const double u = std::max(1e-9, distinct_ratio[di]);
    const double uses_per_expert = (double) n / u;
    const double cpu = cpu_all_miss_ms * u * (1.0 + extra_use_cost * (uses_per_expert - 1.0));
    const double draft = (double) std::max(0, k) * draft_ms;
    return dense + cpu + sync_ms + draft;
}

spec_depth_controller::spec_depth_controller(spec_cost_model cost, double min_gain, double ema)
    : cost_(cost), min_gain_(min_gain), ema_(ema) {
    per_pos_.fill(0.5);
    // calibrated iff the cost anchors that make step_ms meaningful are present
    calibrated_ = cost_.dense_ms > 0.0 && cost_.cpu_all_miss_ms > 0.0 && cost_.draft_ms > 0.0;
}

namespace {
bool env_double(const char * name, double & out) {
    const char * s = std::getenv(name);
    if (s == nullptr || *s == '\0') { return false; }
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s) { return false; }
    out = v;
    return true;
}
void env_ratio_list(const char * name, std::array<double, SPEC_COST_K_MAX + 1> & out) {
    const char * s = std::getenv(name);
    if (s == nullptr || *s == '\0') { return; }   // keep the flat 1.0 defaults
    out.fill(1.0);
    size_t i = 0;
    const char * p = s;
    while (*p != '\0' && i < out.size()) {
        char * end = nullptr;
        const double v = std::strtod(p, &end);
        if (end == p) { break; }
        if (v > 0.0) { out[i++] = v; }
        p = end;
        while (*p == ',' || *p == ' ') { ++p; }
    }
}
}  // namespace

spec_depth_controller spec_depth_controller::from_env() {
    spec_cost_model m;
    double min_gain = 0.05, ema = 0.05;
    const bool has_dense = env_double("LLAMA_SPEC_COST_DENSE_MS", m.dense_ms);
    const bool has_miss  = env_double("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", m.cpu_all_miss_ms);
    const bool has_draft = env_double("LLAMA_SPEC_COST_DRAFT_MS", m.draft_ms);
    env_double("LLAMA_SPEC_COST_EXTRA_USE_COST", m.extra_use_cost);
    env_double("LLAMA_SPEC_COST_SYNC_MS", m.sync_ms);
    env_double("LLAMA_SPEC_COST_MIN_GAIN", min_gain);
    env_double("LLAMA_SPEC_COST_EMA", ema);
    env_ratio_list("LLAMA_SPEC_COST_DENSE_RATIOS", m.dense_ratio);
    env_ratio_list("LLAMA_SPEC_COST_DISTINCT_RATIOS", m.distinct_ratio);
    if (!has_dense || !has_miss || !has_draft) {
        return spec_depth_controller(spec_cost_model{}, min_gain, ema);  // uncalibrated passthrough
    }
    return spec_depth_controller(m, min_gain, ema);
}

double spec_depth_controller::expected_tokens(const std::array<double, SPEC_COST_K_MAX> & p, int k) {
    // Strata controller.cpp:27-34 shape: the verify pass always commits one token; each further
    // position contributes the running product of its (conditional) acceptance.
    double e = 1.0, run = 1.0;
    for (int i = 0; i < k; ++i) {
        run *= p[i];
        e += run;
    }
    return e;
}

spec_depth_choice spec_depth_controller::choose(int k_min, int k_max) const {
    spec_depth_choice none;
    none.k = -1;                      // passthrough: caller keeps its static/adaptive width
    if (!calibrated_) { return none; }

    const int lo = std::max(1, std::min(k_min, SPEC_COST_K_MAX));
    const int hi = std::max(lo, std::min(k_max, SPEC_COST_K_MAX));

    // baseline: plain decoding (k = 0)
    const double base_rate = 1.0 / cost_.step_ms(0);
    spec_depth_choice best;
    best.k = 0;
    best.expected_tokens = 1.0;
    best.rate = base_rate;

    auto consider = [&](int k) {
        const double rate = expected_tokens(per_pos_, k) / cost_.step_ms(k);
        if (rate > best.rate) {
            best.k = k;
            best.expected_tokens = expected_tokens(per_pos_, k);
            best.rate = rate;
        }
    };
    for (int k = lo; k <= hi; ++k) { consider(k); }

    // min-gain off-switch (Strata controller.cpp:49-53): speculate nothing unless it pays.
    if (best.k != 0 && best.rate < base_rate * (1.0 + min_gain_)) {
        spec_depth_choice off;
        off.k = 0;
        off.expected_tokens = 1.0;
        off.rate = base_rate;
        return off;
    }
    return best;
}

void spec_depth_controller::observe(int k, int accepted) {
    if (k <= 0) { return; }
    accepted = std::clamp(accepted, 0, k);
    // positions 0..accepted-1 were accepted given their prefix; position `accepted` (if drafted)
    // was rejected — same observation model as Strata controller.cpp:57-66.
    const int seen = std::min(k, accepted + 1);
    for (int i = 0; i < seen && i < SPEC_COST_K_MAX; ++i) {
        const double hit = (i < accepted) ? 1.0 : 0.0;
        per_pos_[i] += ema_ * (hit - per_pos_[i]);
    }
    // pull-toward-deeper (Strata controller.cpp:67-70): everything drafted was accepted, so the
    // never-tested positions beyond the window keep their prior forever unless pulled toward the
    // deepest observed rate.
    if (accepted == k && k < SPEC_COST_K_MAX) {
        for (int i = k; i < SPEC_COST_K_MAX; ++i) {
            per_pos_[i] += ema_ * (per_pos_[std::max(0, k - 1)] - per_pos_[i]);
        }
    }
}
