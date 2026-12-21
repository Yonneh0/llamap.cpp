// test-spec-cost.cpp — unit tests for the Strata cost-model depth controller (common/spec_cost).
//
// WHY THIS FILE EXISTS
// The controller decides, every speculative round, how many tokens to draft. It was benchmarked
// first and tested never — and the first test written found that the model was structurally
// broken: `spec_cost_model`'s ratio arrays are value-initialised, so `dense_ratio{}` and
// `distinct_ratio{}` default to **0.0**, not the "1.0 = flat" the header claims. Consequences of
// the default path (calibrated via DENSE_MS/CPU_ALL_MISS_MS/DRAFT_MS, ratios left unset — the
// documented minimal calibration):
//   * dense term = dense_ms * 0 = 0            -> the dense cost of verifying disappears
//   * distinct_ratio = 0 -> u = 1e-9           -> uses_per_expert = n / 1e-9
//   * with extra_use_cost = 0, cpu term ~ 0    -> step_ms(0) = sync_ms
//   * sync_ms defaults to 0 -> step_ms(0) = 0  -> base_rate = 1/0 = +inf
// and `choose()` can never beat +inf, so it returns k = 0 (speculate nothing) forever. A
// calibrated controller that always answers "do not speculate" is indistinguishable from an
// off switch, which is exactly why the first on-box A/B measured nothing: there was nothing to
// measure. Every case below is a behaviour the depth search depends on, pinned as an assertion.
//
// This test compiles with only the C++ standard library (spec_cost.cpp includes nothing else), so
// the cost model is verifiable with no model file, no GPU and no backend — which is the whole
// reason the bug survived to hardware.
#include "spec_cost.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_failed = 0;
int g_checks = 0;

void report(const char * file, int line, const std::string & what) {
    ++g_failed;
    printf("FAIL %s:%d  %s\n", file, line, what.c_str());
}

#define CHECK(cond) \
    do { ++g_checks; if (!(cond)) { report(__FILE__, __LINE__, #cond); } } while (0)
#define CHECK_EQ_INT(actual, expect) \
    do { ++g_checks; \
        const long long _a = (actual), _e = (expect); \
        if (_a != _e) { \
            report(__FILE__, __LINE__, \
                   std::string(#actual) + " == " + #expect + "  (got " + std::to_string(_a) + \
                   ", want " + std::to_string(_e) + ")"); \
        } } while (0)
#define CHECK_NEAR(actual, expect, eps) \
    do { ++g_checks; \
        const double _a = (actual), _e = (expect); \
        if (!std::isfinite(_a) || std::fabs(_a - _e) > (eps)) { \
            report(__FILE__, __LINE__, \
                   std::string(#actual) + " ~= " + #expect + "  (got " + std::to_string(_a) + \
                   ", want " + std::to_string(_e) + ")"); \
        } } while (0)

// setenv/unsetenv are not portable; the controller reads plain environment variables.
void env_set(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

void env_clear_all(void) {
    const char * names[] = {
        "LLAMA_SPEC_COST_DENSE_MS", "LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "LLAMA_SPEC_COST_DRAFT_MS",
        "LLAMA_SPEC_COST_DENSE_RATIOS", "LLAMA_SPEC_COST_DISTINCT_RATIOS",
        "LLAMA_SPEC_COST_EXTRA_USE_COST", "LLAMA_SPEC_COST_SYNC_MS", "LLAMA_SPEC_COST_MIN_GAIN",
        "LLAMA_SPEC_COST_EMA",
    };
    for (const char * n : names) { env_set(n, ""); }
}

void case_uncalibrated_passthrough(void) {
    printf("case: uncalibrated -> passthrough (k = -1), never a guess\n");
    env_clear_all();
    const spec_depth_controller c = spec_depth_controller::from_env();
    CHECK(!c.calibrated());
    CHECK_EQ_INT(c.choose(1, 8).k, -1);
    CHECK_EQ_INT(c.choose(4, 4).k, -1);
    // passthrough must survive being fed observations: it is the static path, not a zero model
    const_cast<spec_depth_controller &>(c).observe(4, 4);
    CHECK_EQ_INT(c.choose(1, 8).k, -1);
}

void case_minimal_calibration_is_flat(void) {
    printf("case: minimal calibration (three anchors, no ratio lists) means FLAT ratios\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    const spec_depth_controller c = spec_depth_controller::from_env();
    CHECK(c.calibrated());

    // the regression that started this file
    CHECK_NEAR(c.cost().dense_ratio[0], 1.0, 1e-12);
    CHECK_NEAR(c.cost().dense_ratio[SPEC_COST_K_MAX], 1.0, 1e-12);
    CHECK_NEAR(c.cost().distinct_ratio[0], 1.0, 1e-12);

    // flat ratios + extra_use_cost 0 -> every verified-token count costs the same dense+cpu term,
    // so step_ms(k) = dense + cpu_all_miss + sync + k * draft. If this drifts the search is
    // optimising a different function from the one documented in the header.
    CHECK_NEAR(c.cost().step_ms(0), 11.0, 1e-9);
    CHECK_NEAR(c.cost().step_ms(1), 12.0, 1e-9);
    CHECK_NEAR(c.cost().step_ms(5), 16.0, 1e-9);

    // and a positive, finite baseline is what makes choose() able to answer anything but 0
    CHECK(c.cost().step_ms(0) > 0.0);
    CHECK(std::isfinite(c.cost().step_ms(0)));

    // with the neutral 0.5 prior, E[tokens] grows with k while step_ms grows linearly, so a
    // profitable depth must exist: k = 1 gives 1.5/12 = 0.125 against 1/11 = 0.0909 baseline.
    const spec_depth_choice ch = c.choose(1, 8);
    CHECK(ch.k >= 1);
    CHECK(ch.rate > 1.0 / c.cost().step_ms(0));
}

void case_flat_zero_acceptance_never_speculates(void) {
    printf("case: drafts that are never accepted must not be paid for (min-gain off switch)\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    spec_depth_controller c = spec_depth_controller::from_env();
    // teach it 0% acceptance at every position; then any k > 0 costs more than it commits
    for (int round = 0; round < 200; ++round) { c.observe(1, 0); }
    // Only position 0 is ever tested by observe(1, 0): position i is conditional on i-1 having
    // been accepted, which never happens, so the deeper priors correctly stay neutral. Pinning
    // that explicitly — a learner that overwrote untested positions would be inventing data.
    CHECK(c.per_pos_acceptance(0) < 0.1);
    CHECK(c.per_pos_acceptance(1) > 0.4 && c.per_pos_acceptance(1) < 0.6);
    CHECK(c.per_pos_acceptance(5) > 0.4 && c.per_pos_acceptance(5) < 0.6);
    CHECK_EQ_INT(c.choose(1, 8).k, 0);
}

void case_draft_cost_dominates(void) {
    printf("case: an expensive draft model must collapse depth, not widen it\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "20");   // drafting costs more than a verify pass
    const spec_depth_controller c = spec_depth_controller::from_env();
    CHECK_EQ_INT(c.choose(1, 8).k, 0);
}

void case_env_ratio_lists(void) {
    printf("case: DENSE_RATIOS / DISTINCT_RATIOS parse, index by verified-token count, tail flat\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "0");    // isolate the dense term
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    env_set("LLAMA_SPEC_COST_DENSE_RATIOS",   "1.0, 2.0, 4.0");
    const spec_depth_controller c = spec_depth_controller::from_env();
    CHECK(c.calibrated());
    CHECK_NEAR(c.cost().dense_ratio[0], 1.0, 1e-12);
    CHECK_NEAR(c.cost().dense_ratio[1], 2.0, 1e-12);
    CHECK_NEAR(c.cost().dense_ratio[2], 4.0, 1e-12);
    CHECK_NEAR(c.cost().dense_ratio[3], 1.0, 1e-12);   // unspecified entries stay flat
    // k drafts -> n = k + 1 verified tokens -> index n - 1
    CHECK_NEAR(c.cost().step_ms(0), 10.0, 1e-9);
    CHECK_NEAR(c.cost().step_ms(1), 21.0, 1e-9);       // 10*2.0 + 1*draft
    CHECK_NEAR(c.cost().step_ms(2), 42.0, 1e-9);       // 10*4.0 + 2*draft
    CHECK_NEAR(c.cost().step_ms(9), 19.0, 1e-9);       // past the list: flat tail 10 + 9*draft
}

void case_moe_term_shape(void) {
    printf("case: distinct-ratio term grows with tokens and with extra_use_cost\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "0");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "100");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "0");
    env_set("LLAMA_SPEC_COST_DISTINCT_RATIOS", "1.0,2.0,3.0");
    const spec_depth_controller flat = spec_depth_controller::from_env();
    // a zero dense term is a legitimate pure-MoE model and must still be calibrated
    CHECK(flat.calibrated());
    // cpu = miss * U * (1 + extra * (n/U - 1)); extra = 0 -> miss * U
    CHECK_NEAR(flat.cost().step_ms(0), 100.0, 1e-9);
    CHECK_NEAR(flat.cost().step_ms(1), 200.0, 1e-9);
    CHECK_NEAR(flat.cost().step_ms(2), 300.0, 1e-9);
    // with extra use cost, sharing an expert adds a fraction of a read per extra use
    env_set("LLAMA_SPEC_COST_EXTRA_USE_COST", "0.5");
    const spec_depth_controller shared = spec_depth_controller::from_env();
    // n = 3, U = 3 -> uses/expert = 1 -> same as flat
    CHECK_NEAR(shared.cost().step_ms(2), 300.0, 1e-9);
    // n = 2, U = 2 -> 1.0; force n > U with a flat distinct list to see the extra term
    env_set("LLAMA_SPEC_COST_DISTINCT_RATIOS", "1.0");
    const spec_depth_controller one = spec_depth_controller::from_env();
    // n = 3, U = 1 -> uses = 3 -> 100 * 1 * (1 + 0.5 * 2) = 200
    CHECK_NEAR(one.cost().step_ms(2), 200.0, 1e-9);
}

void case_monotonic_step_cost(void) {
    printf("case: step_ms must not decrease with depth (the search scans k upward)\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    const spec_depth_controller c = spec_depth_controller::from_env();
    double prev = -1.0;
    for (int k = 0; k <= SPEC_COST_K_MAX; ++k) {
        const double s = c.cost().step_ms(k);
        CHECK(s >= prev);
        CHECK(std::isfinite(s) && s > 0.0);
        prev = s;
    }
}

void case_window_clamping(void) {
    printf("case: the [k_min, k_max] window is clamped to [1, SPEC_COST_K_MAX], never out of range\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    const spec_depth_controller c = spec_depth_controller::from_env();
    // a window entirely above the internal ceiling must still answer in range (or 0/-1)
    const spec_depth_choice hi = c.choose(20, 30);
    CHECK(hi.k == 0 || hi.k == -1 || (hi.k >= 1 && hi.k <= SPEC_COST_K_MAX));
    // a nonsensical window must not read out of bounds
    const spec_depth_choice lo = c.choose(-5, -1);
    CHECK(lo.k == 0 || lo.k == -1 || (lo.k >= 1 && lo.k <= SPEC_COST_K_MAX));
    // a single-point window is honoured when it pays: k = 4 here
    const spec_depth_choice one = c.choose(4, 4);
    CHECK(one.k == 0 || one.k == 4);
    // k = SPEC_COST_K_MAX must be reachable and not read past per_pos_
    const spec_depth_choice maxk = c.choose(SPEC_COST_K_MAX, SPEC_COST_K_MAX);
    CHECK(maxk.k == 0 || maxk.k == SPEC_COST_K_MAX);
}

void case_observe_learning_is_bounded(void) {
    printf("case: per-position acceptance stays in [0, 1] under any observation sequence\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    spec_depth_controller c = spec_depth_controller::from_env();
    // accepted > k (possible if a caller counts the target's own token) must be clamped, not
    // indexed out of range
    c.observe(1, 5);
    c.observe(0, 3);
    c.observe(SPEC_COST_K_MAX, SPEC_COST_K_MAX);
    c.observe(SPEC_COST_K_MAX + 4, SPEC_COST_K_MAX + 4);
    for (int i = 0; i < SPEC_COST_K_MAX; ++i) {
        const double p = c.per_pos_acceptance(i);
        CHECK(std::isfinite(p));
        CHECK(p >= 0.0 && p <= 1.0);
    }
    // out-of-range reads report 0 rather than reading past the array
    CHECK_NEAR(c.per_pos_acceptance(-1), 0.0, 1e-12);
    CHECK_NEAR(c.per_pos_acceptance(SPEC_COST_K_MAX), 0.0, 1e-12);
}

void case_acceptance_moves_the_choice(void) {
    printf("case: better acceptance must be able to raise depth (pull-toward-deeper)\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    spec_depth_controller c = spec_depth_controller::from_env();
    const int shallow = c.choose(1, 8).k;
    for (int round = 0; round < 400; ++round) { c.observe(8, 8); }   // always fully accepted
    const int deep = c.choose(1, 8).k;
    CHECK(deep >= shallow);
    CHECK(deep >= 4);
}

void case_invalid_env_is_not_calibration(void) {
    printf("case: garbage calibration input must yield passthrough, not a zero/inf model\n");
    const char * junk[] = { "nan", "inf", "-1", "abc" };
    for (const char * v : junk) {
        env_clear_all();
        env_set("LLAMA_SPEC_COST_DENSE_MS",       v);
        env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
        env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
        const spec_depth_controller c = spec_depth_controller::from_env();
        CHECK(!c.calibrated());
        CHECK_EQ_INT(c.choose(1, 8).k, -1);
    }
    // a junk entry inside an otherwise valid ratio list must not poison the array
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "1");
    env_set("LLAMA_SPEC_COST_DENSE_RATIOS",   "1.0,inf,nan,0.0");
    const spec_depth_controller c = spec_depth_controller::from_env();
    for (int i = 0; i <= SPEC_COST_K_MAX; ++i) {
        CHECK(std::isfinite(c.cost().dense_ratio[i]));
        CHECK(c.cost().dense_ratio[i] > 0.0);
    }
    CHECK(c.cost().step_ms(0) > 0.0);
}

void case_min_gain_is_a_policy_knob(void) {
    printf("case: LLAMA_SPEC_COST_MIN_GAIN trades eagerness for certainty\n");
    env_clear_all();
    env_set("LLAMA_SPEC_COST_DENSE_MS",       "10");
    env_set("LLAMA_SPEC_COST_CPU_ALL_MISS_MS", "1");
    env_set("LLAMA_SPEC_COST_DRAFT_MS",        "8");   // marginal: a little better than baseline
    env_set("LLAMA_SPEC_COST_MIN_GAIN",        "0");
    const int eager = spec_depth_controller::from_env().choose(1, 8).k;
    env_set("LLAMA_SPEC_COST_MIN_GAIN",        "10");  // require 10x improvement
    const int picky = spec_depth_controller::from_env().choose(1, 8).k;
    CHECK(eager >= picky);
    CHECK_EQ_INT(picky, 0);
}

}  // namespace

int main(void) {
    case_uncalibrated_passthrough();
    case_minimal_calibration_is_flat();
    case_flat_zero_acceptance_never_speculates();
    case_draft_cost_dominates();
    case_env_ratio_lists();
    case_moe_term_shape();
    case_monotonic_step_cost();
    case_window_clamping();
    case_observe_learning_is_bounded();
    case_acceptance_moves_the_choice();
    case_invalid_env_is_not_calibration();
    case_min_gain_is_a_policy_knob();

    if (g_failed != 0) {
        printf("test-spec-cost: %d of %d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    printf("test-spec-cost: all %d checks passed\n", g_checks);
    return 0;
}
