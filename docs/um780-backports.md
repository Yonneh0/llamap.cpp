# UM780 speculative-decoding backports — environment, method, results, references

Status: **complete, deployed** on the reference machine (2026-12-09).
This document is the proof record for the two backported optimizations carried by
`feat/perf-telemetry` and `feat/adaptive-spec-width` in this fork. Every number
below was measured on the hardware and software stack listed in §2, with the
methodology in §5, on the dates shown. No numbers are extrapolated.

---

## 0. TL;DR

| Metric (V100 + Qwen4-35B-A3B UD-Q4_K_XL + DFlash2 Q4_K_M drafter) | static n_max=3 | static n_max=7 | **adaptive (shipped)** |
|---|---|---|---|
| Essay decode, 3.6K prompt → 1024 gen | 85–92 t/s | 62–70 t/s | **88.8–93.1 t/s** |
| Math (~192 gen) | 171.4 t/s (AL 3.85) | **240.7 t/s (AL 7.52)** | 215.7 t/s (AL 6.56) |
| Prose (~192 gen) | 102.7 t/s | 78.0 t/s | **103.5 t/s** |
| Code (~192 gen) | 130.4 t/s | **146.6 t/s** | 125.4–145.0 t/s (2 runs) |
| Real-workload pain point (mixed traffic, n_max=7 era) | — | 40 t/s reported by user | width now follows acceptance per content |

Adaptive width = EMA-gated draft block, `--spec-draft-adaptive`, recommended with
`--spec-draft-n-max 7 --spec-draft-n-min 3`. The trade is explicit: it gives up
~10% of the static-n7 math peak (EMA convergence from preceding low-acceptance
traffic) to erase the static-n7 prose collapse (78.0 → 103.5 t/s). For mixed
traffic — the actual failure mode (40 t/s reported under static n_max=7) — that
is the right trade; for pure-math workloads static n_max=7 remains king. Quality
gates (needle retrieval, agentic tool-call parity) pass on all three configs.
Details §3–§6.

---

## 1. Tree and branch layout

Provenance note (2026-12-19): the original proof record below was written against the
research tree based on upstream `master` @ `a105b1924` ("qwen4exp : MTP eh_proj as one
matmul over all streams and tokens", #33702, 2026-12-05); that lineage is kept as the
historical original proof. The shipped backport series sits on upstream `master` @
`3740a6b60`, linear: `cb19d2d35` (per-request perf summary) -> `ad404400a` (adaptive
draft width) -> `603107556` (this record; pre-rebase hashes, preserved by the
pre-sync-* tags). The branch/hashes in the table below describe the historical
research tree:

| Branch | Tip | Base | Content |
|---|---|---|---|
| `dflash2-qwen4` | `a64a7caf7177e9e5bd1c55d4748faefe205136b4` | master `a105b1924` | 9 commits: DFlash2 support for Qwen4-35B-A3B (rebased/adapted from PR #33695; conversion of the RadixArk DFlash2 checkpoint, target-layer-capture scoping, feature-source plumbing) |
| `feat/perf-telemetry` | `2a22c587c0736e8039039163e890587a83078fa0` | +1 commit | one-line per-request perf summary in `server-context.cpp` `print_timings()` |
| `feat/adaptive-spec-width` | `17d09d8a033d608b648481f15de4f3062fa3964d` | +1 commit | acceptance-EMA adaptive draft width for DFlash2 + `--spec-draft-adaptive` |

This fork is a personal research tree. Nothing here has been submitted as a PR,
comment, or issue anywhere.

---

## 2. Environment (verified on the machine, 2026-12-09)

### Hardware — host "UM780"

| Component | Detail |
|---|---|
| CPU | AMD Ryzen 7 7840HS w/ Radeon 780M (8C/16T), 16 logical CPUs visible to OS |
| RAM | 32 GiB (30 GiB usable per `free`) |
| GPU | Tesla V100-SXM2-32GB (board `Tesla PG500-216`), compute capability **7.0 (sm_70)**, 32768 MiB |
| GPU driver | 580.196.07 |

### Software

| Component | Version |
|---|---|
| OS | Ubuntu 26.10, kernel 7.3.0-15-generic |
| CUDA toolkit | 12.9.2 (`/usr/local/cuda-12.9`) |
| Compiler | GCC 14.4.0 |
| CMake | 4.3.4 |

### Build (reproduce exactly)

```sh
cmake llama.cpp -B llama.cpp/build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="70"
cmake --build llama.cpp/build-cuda --config Release -j --target llama-server
```

(`CMAKE_BUILD_TYPE=Release`, GGML default options otherwise; BLAS off. Note the
`llama-server` binary must not be running while linking — stop the service first.)

### Models

| Role | File | Size |
|---|---|---|
| Target | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (+ `-00002-`) | 24,719,106,144 B + 11,520,258,240 B |
| Drafter | `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (RadixArk DFlash2 checkpoint, converted with this tree's `convert` scripts - see commits `ec6b4ca5a`, `263d5a192`, `243040a2f`; those commits are from the original drafter-conversion work and are absent from the shipped lineage - the drafter GGUF is a build artifact) | 240,356,608 B |

### Production service invocation (the exact binary config all numbers below used)

```
llama-server --model <UD-Q4_K_XL shard 1> --model-draft <DFlash2-Q4_K_M.gguf>
  --spec-type draft-dflash2
  --spec-draft-n-max 7 --spec-draft-n-min 3 --spec-draft-adaptive   # adaptive arm
  --jinja --n-gpu-layers 999 --flash-attn on --kv-unified
  --kv-unified-per-slot 262144 --parallel 1
  --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 4096
  --cache-idle-slots --load-mode mmap --lazy-mode on
  --override-tensor per_layer_token_embd=CPU
  --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0.0 --alias Qwen4-35B-A3B
  --host 0.0.0.0 --port 8080 --metrics --slots
```

Sampling is the production one (temp 1.0, top-k 20, top-p 0.95) — acceptance
ratios below are under this sampling, not greedy.

---

## 3. Change 1 — per-request perf telemetry (`2a22c587c`)

**What:** 22 lines in `tools/server/server-context.cpp`, inside `print_timings()`,
emitting one line per completed request from the existing `server_slot_stats`
fields (`n_prompt_processed`, `n_gen`, `n_draft_tokens`, `n_draft_accepted`,
`n_draft_verif_steps`). No new instrumentation, no hot-path cost.

**Verbatim output from the reference machine:**

```
[perf] prompt=3654 (+13 cached) prefill=2022.9 t/s | gen=1024 decode=88.8 t/s | spec acc=2.08 (530/1473 drafted, 492 rounds) | total=13323.2 ms
[perf] prompt=47 (+13 cached) prefill=237.4 t/s | gen=184 decode=169.0 t/s | spec acc=3.81 (135/144 drafted, 48 rounds) | total=1281.0 ms
```

**Overhead:** structurally zero — the line is emitted inside `print_timings()`
after generation completes; nothing was added to the decode hot path. Observed
88.9 t/s on the telemetry build, inside the 85–92 t/s band measured on the
pre-telemetry static-n3 build. (No isolated A/B was run; the structural
argument is the guarantee.)

**Why:** per-request A/B without external tooling; the `drafted/rounds` figure is
what made the adaptive-width tuning in §4 measurable (7.0 drafted/round static →
~1.7 on prose under adaptive).

---

## 4. Change 2 — adaptive draft width (`17d09d8a0`)

**Mechanism** (all in `common/speculative.cpp` + `common/common.h` + `common/arg.cpp`):

1. Base `common_speculative_impl` gains `acc_len_ema` (double, init −1) and
   `note_acceptance()`: EMA with α = 0.25, updated at the single choke point
   `common_speculative_accept()` where the server reports accepted drafts per
   verification round.
2. `adaptive_n_draft(n_min, n_max)` = `clamp(round(ema + 1), max(n_min,1), n_max)`;
   before the first observation it returns the static `n_max` (optimistic cold start).
3. DFlash2 `draft()` uses that instead of the static `params.n_max` for its noise
   block size (`n_block_tokens = n_draft + 1`). Per-sequence block sizes were
   already supported by the batch builder, so no structural change was needed.
4. New flag `--spec-draft-adaptive` / `--no-spec-draft-adaptive`
   (env `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`), default off. State lives in the impl
   (persists across requests; not part of slot state serialization — re-learns
   after a slot restore).

**Why `max(n_min,1)` as floor matters:** measured prose sweet spot on this model
is width 3 (§6.2). Running with `--spec-draft-n-min 3` pins the floor there while
math/code content rides up toward `n_max`. Without the floor, prose EMA settles
at width ~2 and essay decode drops to 81.9–87.7 t/s (measured, same build).

**Interaction with existing DFlash2 gating:** the per-position probability
cut (`--spec-draft-p-min`, lattice-walk early exit) is untouched and orthogonal;
this change sizes the *block*, p_min trims *within* the block.

**Upstream alignment (independent convergence):**

- ggml-org/llama.cpp **issue #34109** (2026-12-08) requests exactly this for the
  DFlash family, with matching field data: at `--spec-draft-n-max 7` on an M5 Pro,
  Qwen4-35B-A3B prose ran *slower than without speculation* (227/1981 drafted
  tokens accepted, mean accepted length 1.8). Their local prototype reports prose
  43→53 and ~62 t/s; ours, on different hardware/quant/sampling: prose domain
  78.0 → 103.5 t/s and essay decode 62–70 → 88.8–93.1 t/s vs static n_max=7.
- A contributor comment on that issue describes the same direction (moving average
  of accepted lengths + per-token confidence, planned integration with "ANS").
  If/when that lands upstream, this branch rebases onto it.
- Earlier art: discussion #23738 (adaptive width for MTP).

---

## 5. Benchmark methodology (as run)

- **Long-gen probe** (`deep_probe2.py`, included in `docs/um780-bench/`):
  ~3.6K-token long-form essay prompt, `max_tokens=1024`, JSON out with
  `decode_tps`, accepted-length (AL), acceptance ratio, `finish` reason.
  Only `finish=length` runs counted (full 1024 generated). ≥2 reps per config.
- **Quality gate** (`qwen4_verify.py`, included): 17K-token needle retrieval at
  q25/q75 depths (needle `ZEBRAFISH-42-UM780`), an agentic tool-call parity
  check, then three ~192-generation domains (math / code / prose) reporting
  t/s + AL + acceptance. ~35 s total. Run after every build/deploy.
- **Prefill** figures: server-side prompt-eval timing at 17K (verify gate) and
  at ~144K context (single confirmation runs only, per protocol).
- All numbers: this machine, §2 stack, production sampling (§2 service line),
  server warm (model resident), single client.
- Static-baseline cells in §6.3 (n3/n7) were measured 2026-12-09 on the **same
  binary** as the adaptive runs (service variants without
  `--spec-draft-adaptive`), single run per config; the code domain showed ±15%
  run-to-run spread across repeated adaptive runs. §6.1 sweep numbers predate
  the two backport commits (same tree; flag-off behavior is identical).

---

## 6. Results

### 6.1 Static width sweep (baseline, 1024-gen essay probe, short ctx)

| `--spec-draft-n-max` | decode t/s |
|---|---|
| 3 | 85–92 |
| 4 | 80–81 |
| 5 | 71–78 |
| 7 | 62–70 |

Monotonic decay past 3: per-position live acceptance under n_max=7 was
60/36/21/13/9/6/4 % (positions 1→7) — deep positions are dead weight on prose.

### 6.2 Adaptive vs static (essay probe, 1024 gen, 2 reps each)

| Config | decode t/s | AL |
|---|---|---|
| static n=3 | 88.9 | 2.08 |
| adaptive, floor unset | 87.7 / 81.9 | 1.81 / 1.66 |
| **adaptive + `n_min 3` (shipped)** | **93.1 / 90.4 / 88.8** | **2.21 / 2.11 / 2.10** |

Drafted-per-round collapsed 7.0 → 1.6–1.8 on prose automatically (server `[perf]`
lines), while domain runs held 6+ on math.

### 6.3 Quality-gate domains (~192 gen each) — all three configs, 2026-12-09, same binary

| Domain | static n=3 | static n=7 | **adaptive (shipped)** |
|---|---|---|---|
| math | 171.4 t/s (AL 3.85) | **240.7 t/s (AL 7.52)** | 215.7 t/s (AL 6.56) |
| code | 130.4 t/s (AL 2.94) | **146.6 t/s (AL 4.55)** | 125.4–145.0 t/s (2 runs, AL 3.0–3.9) |
| prose | 102.7 t/s (AL 2.30) | 78.0 t/s (AL 2.38, acc 0.20) | **103.5 t/s (AL 2.39)** |

Needle q25/q75 + agentic parity: **PASS on all three configs** (measured
2026-12-09). Reading: static n7 peaks on math/code but collapses on prose
(0.20 acceptance — most of its 7-token block is thrown away); static n3 is
balanced; adaptive matches n3 on prose while retaining ~90% of n7's math peak.

### 6.4 Prefill

| Context | t/s |
|---|---|
| ~3.6K (probe prompts) | 1866–2023 |
| ~17K (verify gate) | 2013–2065 |
| ~144K | ~1120 (decay is attention-bound, §7.3) |

### 6.5 Deep context (single confirmation runs, 144K)

| Config | decode t/s |
|---|---|
| n_max=7 | 53–59 |
| n_max=3 | ~64.7 |

Consistent with §6.1: narrower wins at depth. Adaptive inherits this via the floor.

---

## 7. Negative results & rejected ideas (measured, do not retry as-is)

### 7.1 q4_0 KV cache — slower at all depths; SealKV-style codecs closed
Measured 2026-12-09 on this V100: 47.8 vs 59.2 t/s (q8_0) at ~144K, and
69.3/70.5/71.3 vs 97.4/97.5/96.9 t/s on the 256-gen greedy probe at short
context. The low-bit path is fused, not naive: templated fattn-vec q4_0 cases
exist for D=64/128/256 with the K-side dequant fused into the QK dot
(`fattn-common.cuh:953`) and on-the-fly V dequant (`:977`). The loss on sm_70
is ALU-bound 4-bit unpack against V100's ample bandwidth — q8_0 wins in both
context regimes. A true SealKV-style trellis codec would be a new kernel family
plus a re-quantization pipeline with no evidence it wins on Volta; not pursued.
Staged variant `q4kv.service` kept as a monument only; do not ship.

### 7.2 Wide static blocks on mixed traffic
n_max=7 was the reported 40 t/s real-workload pain point. Adaptive replaces it.

### 7.3 Prefill GEMM / cuBLAS tuning — no-op, closed with source evidence
- Model GEMMs are Q4_K via MMQ; on sm_70 activations are pinned to Q8_1 —
  `GGML_CUDA_MMQ_PREC=q4` requires Blackwell FP4 (`ggml_cuda_mmq_get_prec_src1`,
  `ggml/src/ggml-cuda/mmq.cu:128`). No precision/speed knob exists for this path.
- `GGML_CUDA_CUBLAS_COMPUTE_TYPE` only affects F16/BF16/F32-source GEMMs — a
  negligible slice of a Q4_K_XL model; large batches already force F32 compute
  on Volta+ (`ggml/src/ggml-cuda/ggml-cuda.cu:2150`).
- The 144K prefill decay (2024→1120 t/s) is quadratic KV scanning in attention,
  not GEMM; `--flash-attn on` is already active.
- VRAM headroom at steady state ≈ 4 GiB (28.6/32 GiB used) argues against wider
  ubuffers anyway.
- All modern GEMM tuning surfaces (bf16 MMA, W4A4/W4A8, cp.async, L2 hints) are
  sm_80+. Revisit only if the model moves off Q4_K MMQ or the GPU changes.

### 7.4 Graph-captured speculative rounds — closed, already in place (measured 2026-12-09)
seppia reports eager 520–760 µs/step vs 225–325 µs graphed. Upstream llama.cpp
already graph-captures decode on this hardware: the arch gate disables graphs
only below Volta (`ggml-cuda.cu:3539`, `GGML_CUDA_CC_VOLTA = 700`), V100 is
sm_70, and service logs confirm live capture under adaptive width
(`graphs reused = 227`, `graph reallocs = 0 / 0`, shapes 3–7 cached).
Controlled A/B, same 256-gen greedy probe, 2 runs each, same server state:
- `GGML_CUDA_DISABLE_GRAPHS=1`: 94.3 / 95.0 t/s
- graphs on (production): 97.4 / 97.5 t/s

Graphs are worth ~3% here, and that value is already captured. The remaining
idea — fusing draft+verify into one graph — is bounded by one launch overhead
per ~20 ms speculative round (<1%) and requires cross-model graph surgery;
closed as not worth it. `GGML_CUDA_GRAPH_OPT=1` (graph-level stream/fusion
opt-in, `ggml-cuda.cu:3659`) was A/B-tested anyway: 96.4/96.7/96.9 vs
97.4/97.5/96.9 t/s baseline — no effect on this workload; remains off.

### 7.5 Suffix/ngram self-speculative drafters — measured, rejected
The tree ships 13 speculative types including the ngram family (keys-only
self-speculation, suffix/prompt-lookup style). Measured 2026-12-09 on the
reference probe:
- `ngram-cache` alone (no DFlash): 58.9 / 51.5 t/s, acceptance 1.29–2.66 —
  barely above the 40.8 t/s no-spec baseline.
- `draft-dflash2` + `ngram-cache` combined: 78.5 / 58.2 t/s — a regression vs
  DFlash2 alone (97); logs show only `draft-dflash2` registered; the
  regression's root cause was not investigated because the recommendation is
  unchanged either way.
Conclusion: fresh-prose/agentic workloads starve ngram drafters; DFlash2 stays
the sole drafter. Do not stack.

### 7.6 sm_70 tuning-surface inventory (V100 kernel-tuning assessment)
Surfaces scanned and dispositioned: MMQ/cuBLAS GEMM paths — arch-gated, no
tunable precision on Volta (§7.3); KV-cache quantization types — q8_0 optimal
on this hardware (§7.1); CUDA-graph path — active by default, ~3% measured
worth, `GGML_CUDA_GRAPH_OPT` no-effect (§7.4); flash-attention kernel choice —
decode vec kernels are live on Volta (`fattn.cu:306`), MLA/beam variants are
not this arch's path; spec width — covered by the adaptive change (§4).
Residual V100 headroom is <1% and architectural (draft+verify graph fusion),
not knob-shaped. Assessment closed.

### 7.7 Not yet attempted (ranked candidates for future work)
1. PR #33537 (slice output rows in draft graphs): −86% draft compute buffer,
   identical outputs — memory win, low priority on 32 GiB.

---

## 8. Reproduction

```sh
# build (§2 commands), then serve (§2 service line) ...

# long-gen probe (needs the server on :8080)
python3 docs/um780-bench/deep_probe2.py        # JSON per run: decode_tps, al, acc, finish

# quality gate + domain throughput
python3 docs/um780-bench/qwen4_verify.py       # needles, agentic, math/code/prose t/s + AL
```

A/B protocol used for every decision above: 2× `deep_probe2` (count only
`finish=length`), then `qwen4_verify` as the regression gate; deep-context probes
single-run only. Server restart between config changes (`switch.sh <variant>`
on the reference box swaps the systemd unit and polls `/health`).

Expected values on this hardware: §6 tables ±5%. Different GPU/arch will shift
everything (see §7.3) — treat this document as reference-machine truth, not a
cross-platform prediction.

---

## 9. References

1. DFlash2 support PR (basis of `dflash2-qwen4`, rebased): https://github.com/ggml-org/llama.cpp/pull/33695
2. Adaptive draft-length request for the DFlash family (independent convergence, field data cited in §4): https://github.com/ggml-org/llama.cpp/issues/34109
3. Earlier adaptive-width discussion (MTP): https://github.com/ggml-org/llama.cpp/discussions/23738
4. Draft-graph buffer-size PR (future candidate, §7.7): https://github.com/ggml-org/llama.cpp/pull/33537
5. "seppia" — internal reference inference stack (not public). Source of the three
   technique families backported/adapted here: graph-captured speculative rounds
   (verified already in place upstream on this hardware, §7.4), confidence- and
   acceptance-gated verify width (§4), one-line per-request perf telemetry (§3).
   Its SEAL/KV low-bit findings were independently re-verified negative on this
   hardware (§7.1).
6. Upstream master base commit: `a105b1924` (#33702, 2026-12-05) - historical original-proof base; the shipped backport series is based on `3740a6b60` (see the provenance note in section 1).