# Vision

**Status:** directional and expected to shift. This is a high-level guide to
what `vein` is for, not a fixed roadmap or a promise to build every item. The
measured evidence and kill criteria decide what survives.

## Short version

`vein` is a Blood-native inference engineering repo with two measured targets:
AMD Strix Halo (`gfx1151`) with **Vulkan/RADV and ROCm/HIP backends**, and
**Apple Silicon (macOS Metal)**. It is a measurement-first home for
model-specific kernels, static graphs, and serving primitives that beat pinned
baselines only where real, end-to-end headroom exists.

The name is intentional: a vein carries flow through the system. Here it is the
path from measured hardware behavior to a Blood inference engine.

## North-star question

Where can model-specific Blood code beat the pinned baselines by at least 1.5x
end-to-end — on Vulkan/RADV or ROCm/HIP for Strix Halo, or on Metal for Apple
Silicon — without changing model quality? And can an automated search find the
kernels that get there?

The baseline is the fastest pinned engine running the same model file on the same
machine: Gufo on Strix Halo and llama.cpp on Apple Silicon. The goals, current
numbers and next experiments are in [`docs/research.md`](docs/research.md).

If the answer is "nowhere on this stack," the repo should say so and keep the
measurement harness. A measured "do not build" is a valid outcome.

## What the repo is for

- A Blood lab for GGUF geometry, roofline ceilings, kernel traces, prefix reuse,
  and quality-parity gates.
- The home for model-specific Vulkan, ROCm/HIP, and Metal experiments in
  Blood, including the macOS Gemma-4-26B-A4B, Qwen3.6-35B-A3B, and DFlash
  engines documented in `docs/mac.md`.
- A place where one set of model shapes, quant formats, and parity tests can be
  evaluated against more than one backend.
- The candidate side of the benchmark loop; pinned evidence and baseline
  controls remain in the separate `ai-inference-bench` repo.

## What it is not

- Not a general-purpose inference framework.
- Not a wholesale replacement for llama.cpp or its production server.
- Not a Python or C++ harness project. Harness, probes, parsers, and ledger
  reduction stay in Blood; external engines remain pinned controls.
- Not a reason to rebuild continuous batching or prefix caching that the
  baseline already delivers, unless a residual gain clears the gate.
- Not a production deployment path without standalone checks and explicit
  approval.

## Operating principles

1. **Measure before building.** Roofline, memcpy ceilings, dispatch traces, and
   kernel-shape losses come first. A microbenchmark is not an end-to-end win.
2. **Go where the headroom is.** Phase 0 says dense decode is already near the
   memory ceiling and baseline llama-server already shares prefixes across
   slots and turns. The open raw gap is hybrid MoE prefill compute; priorities
   should follow that evidence and shift when new evidence arrives.
3. **Both backends, one contract.** Vulkan/RADV is the stable baseline path;
   ROCm/HIP is a first-class alternative path where it exposes a better kernel
   or placement. Shared Blood types, test prompts, quantization definitions,
   and quality gates apply to both. Record the backend for every number; never
   compare silently across backends.
4. **Blood all the way down.** Owned memory, explicit effects, executable tests,
   and native compilation are part of the method, not just the language choice.
5. **Quality parity before any win claim.** Greedy equivalence where claimed,
   needle retrieval, and calibrated KL/perplexity come before speed headlines.
6. **Isolated measurements.** Live `halo-box` is read-only during experiments.
   Candidate servers run on separate ports and are cleaned up.

## Direction from evidence

- **Now:** Blood measurement harness, GGUF geometry, log/trace reducers,
  Vulkan copy probe, prefix-cache probe, and the pinned Phase 0 ledger.
- **Lead:** automated kernel search behind a sealed verifier, using real kernels
  from the hybrid MoE prefill path as targets.
- **Strix Halo prefill:** level with Gufo 0.44.0 at 4,096 tokens on ROCm/HIP, and
  behind the newer 0.45.0 at 1,024. Faster dense and MoE
  kernels alone can't reach 1.5x; the rest of the pass has to shrink too. The
  dense Qwen3.8 control must not regress.
- **Later, only if a kernel win exists:** static graph specialization, packed
  quant layouts, or a narrow serving component. Packed formats require the
  quality gate. Speculative decode is matching baseline parity, not new
  headroom.
- **Backend choice:** per kernel and per model, based on measured throughput
  and parity on this machine, not on API preference. A Vulkan win is not a ROCm
  win until both are measured on the same contract.
- **macOS Metal (second measured platform):** the Metal engine targets Apple
  Silicon decode, prefill, and speculative decoding with the same
  measurement-first and quality-parity rules. Current evidence lives in
  `docs/mac.md` (Gemma-4-26B-A4B Q4_0 and Qwen3.6-35B-A3B IQ4_XS versus
  llama.cpp, MLX, and oMLX); keep the Strix Halo direction above intact.

## How this document shifts

This file should be rewritten when the measurements change the thesis, for
example if ROCm/HIP opens a different kernel path, if a hybrid kernel hits the
roofline, or if the baseline moves. Keep the Strix Halo evidence in the dated
experiments under `experiments/` in `ai-inference-bench`; keep the macOS Metal
evidence and measurements in `docs/mac.md`; keep the high-level direction here.

## Landscape check — 2026-12-28

Pinned summary: `docs/strix-halo-landscape-2026-q4.md` in `ai-inference-bench`
(source: the Q4 2026 Strix Halo engine overview at
<https://cc-bjojac.github.io/strixhalo-overview/>). It lists 20+ overfit
engines, nearly all HIP-first, with Qwen4-35B-A3B leaders reporting 3.3–4.2k
PP and ~130–197 TG using custom quants and drafting. Only two Vulkan-tagged
engines appear (llama.cpp-family forks), and the one with both backends
measured favors ROCm on prefill. This reinforces the Phase 0 conclusion:
decode is bandwidth-bound, prefill is the only large open axis, and the target
bar is high. Keep Vulkan/RADV as the kernel lab, but treat ROCm/HIP as a
first-class path for any prefill win claim.
