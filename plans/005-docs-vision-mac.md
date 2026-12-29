# Plan 005: Align VISION/README/BACKLOG with the macOS Metal engine

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git status --short -- VISION.md README.md BACKLOG.md docs/mac.md`
> and `git diff --stat 9f0d37f..HEAD -- VISION.md README.md BACKLOG.md docs/mac.md`.
> These docs have uncommitted changes at planning time; compare the "Current
> state" excerpts against the live working tree. On a mismatch, treat it as a
> STOP condition.

## Status

- **Priority**: P3
- **Effort**: S
- **Risk**: LOW
- **Depends on**: none
- **Category**: docs
- **Planned at**: commit `9f0d37f`, 2026-12-29 (dirty worktree)

## Why this matters

The repository now contains a substantial macOS Metal inference engine
(`docs/mac.md`, `gemma4.blood`, `qwen.blood`, `dflash.blood`,
`shaders/mac/*.metal`), and the user's stated goal was to make vein the
fastest inference engine for Mac. But the intent docs contradict that work:

- `VISION.md` never mentions macOS, Metal, Apple, Gemma-4, or Qwen3.6; its
  short version says vein is for AMD Strix Halo (`gfx1151`) with Vulkan/RADV
  and ROCm/HIP backends only, and its north-star question is limited to
  Vulkan/ROCm.
- `README.md:9-10` says "See VISION.md for the vision covering both
  Vulkan/RADV and ROCm/HIP paths" despite adding the Mac engine at `README.md:4-5`.
- `docs/mac.md:480` says "Remaining work is tracked in [BACKLOG.md](../BACKLOG.md)",
  but `BACKLOG.md` has no macOS Metal engine section or items (its `dflash`
  mentions are the Vulkan/Gufo DFlash2 work, not the Mac DFlash draft model).

An agent or contributor reading `VISION.md`/`BACKLOG.md` gets the wrong scope
and no pointer to open Mac work. This plan adds macOS Metal as a second
platform in the vision and records the Mac follow-ups in the backlog without
discarding the existing Strix Halo direction.

## Current state

Files in scope:

- `VISION.md` — currently Strix Halo/Vulkan/ROCm only (84 lines).
- `README.md` — line 4-5 mentions macOS Metal engine; line 9-10 says VISION
  covers only Vulkan/ROCm; line 44 lists `docs/mac.md`, `BACKLOG.md`,
  `VISION.md`, `upstream/`.
- `BACKLOG.md` — engineering backlog; no Mac section.
- `docs/mac.md` — Mac engine notes; line 480 points remaining work to BACKLOG.

Exact excerpts:

- `VISION.md:8-16`:
  ```markdown
  ## Short version

  `vein` is a Blood-native inference engineering repo for AMD Strix Halo
  (`gfx1151`) targeting **both Vulkan/RADV and ROCm/HIP backends**: a
  measurement-first home for model-specific kernels, static graphs, and serving
  primitives that beat the pinned llama.cpp/HaloBox/Gufo/Strata baselines only
  where real, end-to-end headroom exists.

  The name is intentional: a vein carries flow through the system. Here it is the
  path from measured hardware behavior to a Blood inference engine.

  ## North-star question

  Where can model-specific Blood code beat the pinned baselines by at least 1.5x
  end-to-end, on Vulkan or ROCm/HIP, without changing model quality?
  ```
- `VISION.md:21-30`:
  ```markdown
  ## What the repo is for

  - A Blood lab for GGUF geometry, roofline ceilings, kernel traces, prefix reuse,
    and quality-parity gates.
  - The home for model-specific Vulkan and ROCm/HIP experiments in Blood.
  - A place where one set of model shapes, quant formats, and parity tests can be
    evaluated against more than one backend.
  - The candidate side of the benchmark loop; pinned evidence and baseline
    controls remain in the separate `ai-inference-bench` repo.
  ```
- `VISION.md:70-83` ("Direction from evidence" / "How this document shifts"):
  lists Strix Halo backends and experiments only.
- `README.md:4-11`:
  ```markdown
  Phase 0 measurement harness, plus the macOS Metal engine
  ([docs/mac.md](docs/mac.md)). The recorded evidence, logs, conclusions, and
  kill criteria for the phase-0 work live in the separate `ai-inference-bench`
  repo, in the phase-0 experiment (`20261223-strix-halo-vulkan-phase0/`).

  See [VISION.md](VISION.md) for the vision covering both Vulkan/RADV and
  ROCm/HIP paths. It is expected to shift with measurements; the dated evidence
  and kill criteria stay in `ai-inference-bench`. Open work is tracked in
  [BACKLOG.md](BACKLOG.md).
  ```
- `docs/mac.md:480`:
  ```markdown
    template. Remaining work is tracked in [BACKLOG.md](../BACKLOG.md).
  ```
- `BACKLOG.md:1-10`:
  ```markdown
  # Engineering backlog

  Remaining items from the 2026-12-27/28 codebase audit after the cleanup
  batches. Ordered by expected value. This is a working list, not a commitment;
  measure before claiming a win and keep the GPU-free `just ci` gate green.

  ## Open items
  ```

Verified Mac engine facts to cite (from `docs/mac.md`, do not invent new
numbers):

- Gemma-4-26B-A4B Q4_0: **48.7 t/s decode** (GPU 50.7 t/s), **pp512 1027 t/s**
  on this M5; llama.cpp 41.6 t/s / 961 t/s; oMLX 48.4 t/s / 1051 avg (1167
  warmed); mlx-lm 47.1 t/s / 1040 (`docs/mac.md:120-140`).
- Qwen3.6-35B-A3B UD-IQ4_XS: **53.1 t/s decode**, **pp512 936.6 t/s** vs
  llama.cpp 42.0 t/s / 877.7 t/s (`docs/mac.md:318-340`).
- Mac commands/docs live in `docs/mac.md`; engine files are `gemma4.blood`,
  `qwen.blood`, `dflash.blood`, `metal.blood`, `shaders/mac/*.metal`.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Gate | `just check` | exit 0 (`blood check`, lint, etc.) |
| VM tests | `just test` | all pass (docs-only change should not alter) |
| Whitespace | `git diff --check` | exit 0 |
| Presence check | `grep -in "macos\\|metal\\|apple" VISION.md` | non-empty |
| Backlog anchor | `grep -n "macOS Metal" BACKLOG.md docs/mac.md README.md` | matches in all three |

## Scope

**In scope** (the only files you should modify):
- `VISION.md`
- `README.md`
- `BACKLOG.md`
- `docs/mac.md` (only the "Remaining work" link line / any wording needed to
  match the new backlog section)

**Out of scope** (do NOT touch):
- Any code or shader files; this is docs-only.
- Rewriting the Strix Halo/Vulkan/ROCm vision or deleting its measurements.
- Changing `docs/mac.md` benchmark numbers or claims.
- `plans/*` other than updating your status row.

## Git workflow

- Branch: `advisor/005-docs-vision-mac`.
- Do not commit, push, or open a PR unless the operator explicitly instructed
  it. If commits are authorized, match `git log --oneline -5` style, e.g.
  `docs: add macOS Metal engine to vision and backlog`.

## Steps

### Step 1: Add macOS Metal to `VISION.md`

Keep the existing Strix Halo direction intact and add macOS Metal as a second
platform. Suggested edits (match the file's existing concise prose style):

1. `Short version` (`VISION.md:8-16`): change the opening sentence to cover
   both platforms, e.g.:
   ```markdown
   `vein` is a Blood-native inference engineering repo with two measured
   targets: AMD Strix Halo (`gfx1151`) with **Vulkan/RADV and ROCm/HIP
   backends**, and **Apple Silicon (macOS Metal)**. It is a measurement-first
   home for model-specific kernels, static graphs, and serving primitives that
   beat pinned baselines only where real, end-to-end headroom exists.
   ```
2. `North-star question` (`VISION.md:18-23`): include both:
   ```markdown
   Where can model-specific Blood code beat the pinned baselines by at least
   1.5x end-to-end — on Vulkan/RADV or ROCm/HIP for Strix Halo, or on Metal
   for Apple Silicon — without changing model quality?
   ```
   Keep the existing "If the answer is nowhere..." paragraph.
3. `What the repo is for` (`VISION.md:25-34`): update the second bullet to
   "The home for model-specific Vulkan, ROCm/HIP, and Metal experiments in
   Blood." Optionally add a bullet citing the Mac engines and `docs/mac.md`
   (Gemma-4-26B-A4B, Qwen3.6-35B-A3B, DFlash speculative decode).
4. `Direction from evidence` (`VISION.md:70-83`): add a short Mac subsection
   after the Strix Halo bullets:
   - macOS Metal is the second measured platform; current engine evidence is
     in `docs/mac.md` (Gemma-4 Q4_0 and Qwen3.6 IQ4_XS decode/prefill vs
     llama.cpp/MLX/oMLX).
   - Keep the existing quality-parity / measured-evidence principles; no new
     claims beyond `docs/mac.md`.
5. `How this document shifts` (`VISION.md:84-91`): mention `docs/mac.md` as the
   dated Mac evidence location alongside `ai-inference-bench` experiments.
6. Do not remove the Strix Halo landscape check section (`VISION.md:93+`);
   leave it intact.

**Verify**: `grep -in "macos\|metal\|apple" VISION.md` returns non-empty
matches; `just check` exits 0.

### Step 2: Update `README.md` vision pointer

At `README.md:9-10`, change:

```markdown
See [VISION.md](VISION.md) for the vision covering both Vulkan/RADV and
ROCm/HIP paths.
```

to mention the macOS Metal engine too, e.g.:

```markdown
See [VISION.md](VISION.md) for the vision covering the Strix Halo
(Vulkan/RADV and ROCm/HIP) and macOS Metal paths.
```

Do not change the rest of the README table/commands.

**Verify**: `grep -n "macOS Metal" README.md` finds the line.

### Step 3: Add a macOS Metal section to `BACKLOG.md`

Add a new section near the top of `## Open items` (e.g., after item 1 or as
item 13 under `### Open items`, whichever reads cleanly; keep existing item
numbers stable). Use a clear heading:

```markdown
### 13. macOS Metal engine follow-ups

Open items from the Mac engine work; measurements and architecture are in
[`docs/mac.md`](docs/mac.md). Keep the GPU-free `just ci` gate green.

- **Gemma-4 pp512 gap vs oMLX:** vein is at ~1027 t/s vs oMLX 1051 avg
  (1167 warmed); dense/MoE kernels are near the fp16 TensorOps limit. Closing
  the gap needs a repacked MoE layout with 16-byte vector loads or a NAX-style
  register-fragment loader (do not re-try 48/64-token MoE tiles; measured
  slower).
- **Qwen3.6 comparison with MLX/oMLX:** the matching
  `mlx-community/Qwen3.6-35B-A3B-4bit` download previously stalled; benchmark
  it against `vein qwen` once available.
- **Serving completeness:** Mac servers are loopback-only, single-connection,
  and non-streaming on `/completion`; add streaming completions or concurrency
  only if needed for a concrete workload.
- **HTTP error semantics / context bounds:** tracked by the current advisor
  plans (malformed requests return JSON 400; over-long prompts fail cleanly
  before GPU work).
```

Adjust wording if the advisor plans have already landed (check `plans/README.md`
status); do not claim unfinished work is done. Do not renumber or edit the
existing Strix Halo items.

**Verify**: `grep -n "macOS Metal" BACKLOG.md` finds the new section.

### Step 4: Fix the `docs/mac.md` backlog pointer

At `docs/mac.md:480`, update the link text/anchor to point at the new backlog
section, e.g.:

```markdown
  template. Remaining work is tracked in
  [BACKLOG.md](../BACKLOG.md#13-macos-metal-engine-follow-ups).
```

If the heading number differs, use the actual anchor (GitHub anchors lowercase,
spaces to hyphens, punctuation dropped). Ensure the anchor matches the heading
you added in Step 3.

**Verify**: `grep -n "Remaining work is tracked" -A 1 docs/mac.md` shows the
updated link; heading anchor matches `grep -n "macOS Metal engine follow-ups" BACKLOG.md`.

### Step 5: Run docs checks

```sh
just check
just test
git diff --check
```
Expected: all exit 0; only the four docs files modified.

## Test plan

- Docs-only change; no new code tests.
- Verify presence with:
  - `grep -in "macos\|metal\|apple" VISION.md` (non-empty)
  - `grep -n "macOS Metal" README.md BACKLOG.md docs/mac.md`
  - `git diff --check` exits 0
  - `just check` and `just test` still pass.

## Done criteria

ALL must hold:

- [ ] `VISION.md` mentions macOS Metal as a second measured platform and keeps
      the Strix Halo/Vulkan/ROCm content
- [ ] `README.md` vision pointer mentions macOS Metal
- [ ] `BACKLOG.md` has a macOS Metal engine follow-ups section with the items
      above
- [ ] `docs/mac.md:480` link points to the new backlog section (anchor matches)
- [ ] `just check` exits 0; `just test` exits 0; `git diff --check` exits 0
- [ ] Only `VISION.md`, `README.md`, `BACKLOG.md`, `docs/mac.md` modified
- [ ] `plans/README.md` status row updated

## STOP conditions

Stop and report back (do not improvise) if:

- The code/docs at the locations in "Current state" don't match the excerpts
  (working tree drifted).
- `docs/mac.md` no longer says remaining work is tracked in `BACKLOG.md`
  (wording changed); report rather than inventing a new pointer.
- You are tempted to delete or rewrite the Strix Halo vision/landscape
  sections; this plan only adds the Mac platform.
- A benchmark number in `docs/mac.md` is missing/contradictory; do not invent
  a new number — report it.

## Maintenance notes

- When Mac engine milestones land, update `docs/mac.md` and the Mac backlog
  section together so the evidence and open items stay in sync.
- If the Strix Halo and Mac work ever split into separate docs, keep
  `VISION.md` as the single entry point pointing to both.
