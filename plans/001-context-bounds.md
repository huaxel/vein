# Plan 001: Enforce context-window bounds in Qwen and Gemma4 paths

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git status --short -- qwen.blood gemma4.blood dflash.blood main.blood docs/mac.md`
> and `git diff --stat 9f0d37f..HEAD -- qwen.blood gemma4.blood dflash.blood main.blood docs/mac.md`.
> The Mac engine files have uncommitted/untracked changes at planning time, so
> `git diff` against HEAD is not sufficient: compare the "Current state"
> excerpts against the live working-tree files. On a mismatch, treat it as a
> STOP condition.

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: MED
- **Depends on**: none
- **Category**: bug (correctness/safety)
- **Planned at**: commit `9f0d37f`, 2026-12-29 (dirty worktree)

## Why this matters

Qwen text/chat/server generation and Gemma4 DFlash speculative paths do not
check that the prompt fits in the engine's KV cache (`max_ctx`). The GPU
kernels index KV and prefill buffers by position; a prompt longer than
`max_ctx` writes past the end of Metal buffers instead of returning a clean
error. This is reachable from normal use: `qwen text` defaults to `max_ctx=512`
and `qwen serve` defaults to `1024`; a long chat prompt or `gemma4 spec-text`
prompt over 2048 tokens triggers it. `gemma4 prefill-bench`/`profile`/`debug`
hardcode `g4_load(..., 512u64)` while accepting an arbitrary-length IDs file,
so even a 513-token prompt overflows those commands.

After this plan, every path either runs with `pos0 + n_tokens <= max_ctx`
(prefill/logits) or fails early with `std.Malformed` before touching the GPU
(generation/speculative paths that need room to decode).

## Current state

Files in scope:

- `qwen.blood` — Qwen3.6 engine, prefill, generation, server (3270 lines).
- `gemma4.blood` — Gemma-4 engine, prefill/batch, text/chat/stream/server (2686 lines).
- `dflash.blood` — Gemma-4 DFlash speculative decode paths (1080 lines).
- `main.blood` — CLI argument wiring and error reporting.
- `docs/mac.md` — Mac engine notes/commands; update only if behavior docs change.

Relevant live excerpts:

- `qwen.blood:794-810` allocates buffers sized by `max_ctx`:
  ```blood
  let pre_ids = metal_buf_new(ctx, max_ctx * 4u64)?
  ...
  let pre_h_all = metal_buf_new(ctx, max_ctx * n_embd * 4u64)?
  ...
  let mtp_kv_k = metal_buf_new(ctx, cfg.n_head_kv * max_ctx * cfg.head_dim * 2u64)?
  let mtp_kv_v = metal_buf_new(ctx, cfg.n_head_kv * max_ctx * cfg.head_dim * 2u64)?
  ```
  and per-layer full-attention KV buffers around `qwen.blood:820-830` use
  `cfg.n_head_kv * max_ctx * cfg.head_dim * 2u64` bytes (f16).
- `qwen.blood:1369-1395` `q_prefill` has no bounds check:
  ```blood
  pub fn q_prefill(mut e: QEngine, ids: [u32], base_pos: u64) -> () ... {
      let n = ids.len()
      if n == 0u64 { return () }
      ...
      let i: u64 = 0
      while i < n {
          metal_write_u32(e.pre_ids, i * 4u64, ids[i])
          i += 1u64
      }
      let done: u64 = 0
      while done < n {
          let left = n - done
          let chunk = if left < 512u64 { left } else { 512u64 }
          q_prefill_chunk(mut e, base_pos + done, done, chunk, false)?
          done += chunk
      }
  }
  ```
- `qwen.blood:1396` `q_prefill_chunk` writes KV at `base_pos + row`; no check.
- `qwen.blood:1067` `q_forward(mut e, token, pos)` writes KV at `pos`; no
  check (`qwen.blood:1157-1163` passes `pos` and `e.max_ctx` into kernels).
- `qwen.blood:1605` `q_mtp_kv_fill` writes MTP KV at `base_pos + j`; no check.
- `qwen.blood:1894` `q_verify_batch` writes verify KV at `base_pos + i`; no check.
- `qwen.blood:2170-2185` `qwen_generate`:
  ```blood
  pub fn qwen_generate(mut e: QEngine, ids: [u32], n_gen: u64, ...) ... {
      let out_ids: Vec<u32> = Vec.new()
      q_reset(mut e)?
      MetalSys.vm_cmd_begin(e.ctx.h)
      q_prefill(mut e, ids[..], 0u64)?
      q_sync(mut e)?
      let pos0 = ids.len()
      ...
      let pos = pos0 - 1u64
  ```
  It does not reject empty `ids` (underflows `pos0 - 1`) or `ids.len() >= e.max_ctx`.
- `qwen.blood:2335-2345` `qwen_generate_text`, `2664-2672`
  `qwen_generate_text_sampled`, `2681-2692` `qwen_stream_generate` all tokenize
  and call generation/prefill with no `max_ctx` check:
  ```blood
  let ids = lbt.tokenize_text(st, text[..], false, true)?
  if ids.len() == 0u64 { fail std.Malformed { at: 52_101u64 } }
  let r = qwen_generate(mut e, ids[..], n_gen, true, eos.to_u32())?
  ```
  (`qwen_stream_generate` does `q_reset` + `q_prefill` directly at
  `qwen.blood:2686-2690`.)
- `qwen.blood:2419-2460` `qwen_prefill_bench` / `qwen_prefill_profile` take
  `max_ctx` from CLI and call `q_prefill` directly with no guard.
- `gemma4.blood:488-494` KV buffers allocated with `max_ctx`:
  ```blood
  let bytes = cfg.n_head_kv[il2] * max_ctx * cfg.head_dim[il2] * 2u64
  kv_k.push(metal_buf_new(ctx, bytes)?)
  kv_v.push(metal_buf_new(ctx, bytes)?)
  ```
- `gemma4.blood:1494` `g4_prefill(mut e, tokens, n_tokens, pos0, max_layers, dump_dir)`
  and `gemma4.blood:1747` `g4_batch(mut e, tokens, n_tokens, pos0, tap_layers, ...)`
  have no `pos0 + n_tokens <= e.max_ctx` guard; `g4_forward` (`gemma4.blood:568`)
  has no `pos < e.max_ctx` guard.
- `gemma4.blood:2180-2185` plain `gemma4_generate_text` **does** guard:
  ```blood
  let N = ids.len()
  if N >= e.max_ctx { fail std.Malformed { at: 40_002u64 } }
  ```
  Same guard exists in `gemma4_generate_text_sampled` (`2268`) and
  `gemma4_stream_generate` (`2319`).
- `dflash.blood:462-483` `gemma4_spec` only checks `ids.len() == 0`, hardcodes
  `let max_ctx: u64 = 2048u64`, then sets `let n_prompt = ids.len() - 1u64` and
  calls `g4_batch(mut e, ids[..], n_prompt, 0u64, ...)` (`dflash.blood:495`).
- `dflash.blood:705-730` `gemma4_spec_run` and `865-895`
  `gemma4_spec_run_sampled` only check `ids.len() == 0`; both set
  `let max_ctx = e.max_ctx`, `let n_prompt = ids.len() - 1u64`, then prefill
  with `g4_batch(..., n_prompt, 0u64, ...)` (`dflash.blood:731`, `892`).
- `gemma4.blood:2066-2068` `gemma4_prefill_bench`, `2102-2104`
  `gemma4_prefill_profile`, `2156-2158` `gemma4_prefill_debug` hardcode
  `g4_load(model_path, shader_path, 512u64)?` while reading an arbitrary IDs
  file:
  ```blood
  let ids = g4_read_ids(ids_path)?
  let e = g4_load(model_path, shader_path, 512u64)?
  ```
- `main.blood:570-620` wires `gemma4 prefill-bench`/`prefill-profile`/`prefill-debug`
  with no `max_ctx` argument; `main.blood:858-890` wires Qwen `prefill-bench`/
  `prefill-profile` with an optional `ctx` argument.

Conventions:

- Failures use `fail std.Malformed { at: <unique_u64_site> }`. CLI wrappers in
  `main.blood` catch `std.Malformed` and print `metal_last_error()`; existing
  site numbers in this area: `40_001`..`40_011`, `40_300`..`40_405`,
  `50_101`..`50_356`, `52_100`..`52_451`. Pick unused site numbers (e.g.
  `40_020`..`40_029`, `50_360`..`50_369`, `52_460`..`52_469`) so failures are
  identifiable.
- Bounds semantics:
  - Prefill/logits paths (write KV positions `pos0..pos0+n-1`) are valid when
    `pos0 + n <= max_ctx`.
  - Generation paths that will decode at least one step need at least one
    free position: reject `ids.len() >= max_ctx` (matching existing Gemma4
    `if N >= e.max_ctx`), and reject empty IDs where generation would underflow
    `pos0 - 1`.
- `docs/mac.md` documents defaults (`gemma4` text/chat max_ctx 512, `serve`
  1024, `spec-text`/`spec-chat` 2048; `qwen` text/chat 512, `serve` 1024).
  Keep command signatures unchanged in this plan.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Build | `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` | `ok: built phase0.main -> /tmp/vein`, exit 0 |
| GPU-free gate | `just check` | exit 0; `blood check` ok, lint no new warnings/errors, `git diff --check` clean |
| VM tests | `just test` | `ok listed=0 picked=51 ... passed=51 failed=0` (count may rise if tests are added elsewhere) |
| Native tests | `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` | all pass |
| Models | `G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf \| head -n 1)`; `Q=$(ls ~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \| head -n 1)` | both paths exist on this Mac |

## Scope

**In scope** (the only files you should modify):
- `qwen.blood`
- `gemma4.blood`
- `dflash.blood`
- `main.blood` (only if you add an optional `max_ctx` argument; auto-sizing in
  `gemma4_prefill_bench/profile/debug` requires no CLI change)
- `docs/mac.md` (only if command behavior/notes change)

**Out of scope** (do NOT touch):
- `shaders/mac/*.metal` — no kernel changes needed; bounds are host-side.
- `qwen.blood` / `gemma4.blood` HTTP server error handling (plan 002); do not
  refactor HTTP/SSE helpers here.
- `gemma4.blood` text/chat prefill performance (plan 004); do not switch
  `g4_batch` to `g4_prefill` here.
- `shared/*` tokenizer/template/sampler code, `phase0_tests.blood` (unless you
  add a small pure helper test; not required).
- Vulkan/gufo_host files.

## Git workflow

- Branch: `advisor/001-context-bounds` (repo branch convention observed:
  `main`; feature branch prefix `advisor/` per improve workflow).
- Do not commit, push, or open a PR unless the operator explicitly instructed
  it. If commits are authorized, match the repo's message style observed in
  `git log --oneline -5` (e.g. `tokenizer: release ids if mask allocation fails`).

## Steps

### Step 1: Add low-level Qwen bounds guards

In `qwen.blood`:

1. `q_prefill` (`qwen.blood:1369`): after `let n = ids.len()`, add:
   ```blood
   if base_pos + n > e.max_ctx { fail std.Malformed { at: 52_460u64 } }
   ```
   Keep `if n == 0u64 { return () }` before or after (after is fine; with
   `base_pos > e.max_ctx` and `n == 0` returning early is harmless).
2. `q_prefill_chunk` (`qwen.blood:1396`): add a defensive guard at the top:
   ```blood
   if base_pos + t > e.max_ctx { fail std.Malformed { at: 52_461u64 } }
   ```
3. `q_forward` (`qwen.blood:1067`): after the signature, add:
   ```blood
   if pos >= e.max_ctx { fail std.Malformed { at: 52_462u64 } }
   ```
4. `q_mtp_kv_fill` (`qwen.blood:1605`): after `let n = ids.len()`, add:
   ```blood
   if base_pos + n > e.max_ctx { fail std.Malformed { at: 52_463u64 } }
   ```
5. `q_verify_batch` (`qwen.blood:1894`): add at top:
   ```blood
   if base_pos + ids.len() > e.max_ctx { fail std.Malformed { at: 52_464u64 } }
   ```
6. Also check `q_mtp_draft_step` / `q_mtp_draft_chain` if they accept a `pos`
   directly (grep `pub fn q_mtp_draft`); if so, add
   `if pos >= e.max_ctx { fail std.Malformed { at: 52_465u64 } }`. They are
   normally called with positions already bounded by the MTP loop; the guard
   is defense in depth.

**Verify**: `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` → `ok: built phase0.main -> /tmp/vein`.

### Step 2: Add Qwen generation entry guards

In `qwen.blood`:

1. `qwen_generate` (`2170`): after signature, before `q_reset`:
   ```blood
   if ids.len() == 0u64 { fail std.Malformed { at: 52_466u64 } }
   if ids.len() >= e.max_ctx { fail std.Malformed { at: 52_467u64 } }
   ```
2. `qwen_generate_sampled` (`2506`): same two guards (use sites `52_468`/`52_469`).
3. `qwen_generate_text` (`2335`): after tokenize and existing empty check, add:
   ```blood
   if ids.len() >= e.max_ctx { fail std.Malformed { at: 52_470u64 } }
   ```
4. `qwen_generate_text_sampled` (`2664`): same after empty check (site `52_471`).
5. `qwen_stream_generate` (`2681`): same after empty check, before `q_reset`
   (site `52_472`).
6. `qwen_logits` / `qwen_debug` / `qwen_prefill_bench` / `qwen_prefill_profile`:
   rely on the low-level `q_prefill` guard; no extra entry guard needed (they
   allow `ids.len() <= max_ctx`). If `qwen_debug` calls `q_prefill` and then
   `q_forward` beyond max_ctx, the `q_forward` guard covers it.

**Verify**: build as in Step 1; run a normal short Qwen generation to confirm
no regression:
```sh
Q=$(ls ~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf | head -n 1)
/tmp/vein qwen gen "$Q" /tmp/qids32.u32 8 shaders/mac/qwen.metal 512 | head -n 1
```
Expected: a line starting `generated:` with token IDs, exit 0.

### Step 3: Add low-level Gemma4 bounds guards

In `gemma4.blood`:

1. `g4_batch` (`1747`): after `let N = n_tokens`:
   ```blood
   if pos0 + N > e.max_ctx { fail std.Malformed { at: 40_020u64 } }
   ```
2. `g4_prefill` (`1494`): after `let N = n_tokens` (or after signature using
   `n_tokens`):
   ```blood
   if pos0 + n_tokens > e.max_ctx { fail std.Malformed { at: 40_021u64 } }
   ```
3. `g4_forward` (`568`): after signature:
   ```blood
   if pos >= e.max_ctx { fail std.Malformed { at: 40_022u64 } }
   ```
4. `g4_load` (`306`): optionally reject `max_ctx == 0u64` with
   `fail std.Malformed { at: 40_023u64 }`; check existing callers never pass 0
   (`main.blood` defaults 512/1024/2048). Only add if you verify callers; otherwise
   skip.

**Verify**: build; then confirm 512-token prefill still succeeds with
`max_ctx=512` (prefill allows `pos0 + n == max_ctx`):
```sh
G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf | head -n 1)
/tmp/vein gemma4 prefill "$G4" /tmp/ids512.u32 /tmp/vcheck512.f32 shaders/mac/gemma4.metal 512 0
```
Expected: exit 0 (writes `/tmp/vcheck512.f32`). If it fails, STOP: the guard
boundary is wrong (`<=` must be allowed for prefill).

### Step 4: Add Gemma4 DFlash prompt guards

In `dflash.blood`:

1. `gemma4_spec` (`462`): after `ids.len() == 0` check and before
   `let max_ctx: u64 = 2048u64` / `g4_load`:
   ```blood
   if ids.len() >= 2048u64 { fail std.Malformed { at: 50_360u64 } }
   ```
   (or move the check after `let max_ctx` and use `ids.len() >= max_ctx`).
2. `gemma4_spec_run` (`705`): after `ids.len() == 0` check and before
   `n_prompt`/buffer allocation:
   ```blood
   if ids.len() >= e.max_ctx { fail std.Malformed { at: 50_361u64 } }
   ```
3. `gemma4_spec_run_sampled` (`865`): same (site `50_362u64`).

**Verify**: build; confirm a normal spec call still works on a short prompt
(requires draft model):
```sh
D4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/dflash-gemma-4-26B-A4B-it-Q8_0.gguf | head -n 1)
/tmp/vein gemma4 spec "$G4" "$D4" /tmp/ids32.u32 4 3 shaders/mac/gemma4.metal shaders/mac/dflash.metal | head -n 1
```
Expected: `generated: ...`, exit 0. (If `/tmp/ids32.u32` or draft model is
missing, STOP and report; do not create a fake model.)

### Step 5: Remove hardcoded `max_ctx=512` from Gemma prefill helpers

In `gemma4.blood`:

1. `gemma4_prefill_bench` (`2066-2068`), `gemma4_prefill_profile` (`2102-2104`),
   `gemma4_prefill_debug` (`2156-2158`): after `let ids = g4_read_ids(ids_path)?`,
   derive a safe context size before `g4_load`:
   ```blood
   let ctx = if ids.len() + 1u64 > 512u64 { ids.len() + 1u64 } else { 512u64 }
   let e = g4_load(model_path, shader_path, ctx)?
   ```
   (For `gemma4_prefill_debug`, keep `max_ctx` local name if clearer.)
   Rationale: these are prefill-only commands with no user `max_ctx` argument;
   auto-sizing preserves existing behavior for prompts <=511 tokens and makes
   >512-token prompts safe instead of overflowing. Note `prefill-bench` with
   `ids512` now loads `max_ctx=513`; `g4_prefill` with 512 tokens still uses
   the same kernels and timing.
2. `gemma4_prefill` (`1980`) already accepts `max_ctx`; the low-level `g4_prefill`
   guard now rejects `N > max_ctx` cleanly. No change needed.
3. Qwen `qwen_prefill_bench`/`qwen_prefill_profile` already accept `max_ctx`
   from CLI (`main.blood:858-890`, default 512); the low-level `q_prefill`
   guard rejects `ids.len() > max_ctx` cleanly. No CLI change needed. Update
   `docs/mac.md` Commands/Notes only if you want to mention passing a larger
   `max_ctx` for >512-token `qwen prefill-bench`/`profile` prompts.

**Verify**: build; then:
```sh
G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf | head -n 1)
/tmp/vein gemma4 prefill-bench "$G4" /tmp/ids512.u32 shaders/mac/gemma4.metal 0 1
```
Expected: `n_tokens=512 prefill_ms=... tps=...`, exit 0.

### Step 6: Verify clean failure on over-long prompts

Create over-long inputs without modifying repo files:
```sh
python3 - <<'PY'
from pathlib import Path
base = list(Path('/tmp/ids32.u32').read_bytes())
# 32 tokens * 19 = 608 tokens
Path('/tmp/ids600.u32').write_bytes(base * 19)
# 32 tokens * 65 = 2080 tokens (over spec's 2048)
Path('/tmp/ids2080.u32').write_bytes(base * 65)
# 513 tokens for prefill-bench auto-size check
Path('/tmp/ids513.u32').write_bytes((base * 17)[:513 * 4])
PY
Q=$(ls ~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf | head -n 1)
G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf | head -n 1)
D4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/dflash-gemma-4-26B-A4B-it-Q8_0.gguf | head -n 1)
```
Run each and confirm **nonzero exit, `std.Malformed` in stderr/output, no
segfault/Metal command-buffer crash**:

1. Qwen prefill over bound:
   `/tmp/vein qwen logits "$Q" /tmp/ids600.u32 /tmp/oq.f32 shaders/mac/qwen.metal 512`
   → fails with `blood failure: std.Malformed` (not crash).
2. Qwen generation over bound: create a long prompt file:
   `python3 -c 'print("hello world " * 400)' > /tmp/longq.txt`
   `/tmp/vein qwen text "$Q" /tmp/longq.txt 2 shaders/mac/qwen.metal 512`
   → fails with `std.Malformed` before generation (no `generated` output).
3. Gemma4 prefill over bound:
   `/tmp/vein gemma4 prefill "$G4" /tmp/ids600.u32 /tmp/og.f32 shaders/mac/gemma4.metal 512 0`
   → fails with `std.Malformed`.
4. Gemma4 spec over bound:
   `/tmp/vein gemma4 spec "$G4" "$D4" /tmp/ids2080.u32 4 3 shaders/mac/gemma4.metal shaders/mac/dflash.metal`
   → fails with `std.Malformed`.
5. Gemma4 prefill-bench auto-size:
   `/tmp/vein gemma4 prefill-bench "$G4" /tmp/ids513.u32 shaders/mac/gemma4.metal 0 1`
   → succeeds (exit 0, `n_tokens=513`), because auto-size uses `max_ctx=514`.

If any over-long command crashes (signal / Metal error / `std.IoError`), STOP
and report: a low-level guard is missing or the boundary is wrong.

## Test plan

- No new GPU unit tests are required; the bounds are host-side guards whose
  verification is the CLI matrix in Step 6.
- Keep existing tests green: `just test` (51 VM tests) and native tests.
- Optional pure helper test: if you extract a small helper like
  `ctx_allows(pos0, n, max_ctx) -> bool` into a shared/root file, add a VM test
  in `phase0_tests.blood` covering `pos0 + n == max_ctx` (true) and
  `pos0 + n == max_ctx + 1` (false). Do not extract if it adds files beyond
  scope.

## Done criteria

ALL must hold:

- [ ] `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` exits 0
- [ ] `just check` exits 0
- [ ] `just test` exits 0 (51/51 or more)
- [ ] `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` exits 0
- [ ] `grep -n "if base_pos + n > e.max_ctx" qwen.blood` finds the `q_prefill` guard; `grep -n "if pos0 + N > e.max_ctx" gemma4.blood` finds the `g4_batch` guard; `grep -n "ids.len() >= e.max_ctx" dflash.blood` finds the spec guards
- [ ] All Step 6 over-long commands fail cleanly with `std.Malformed`; short prompt checks in Steps 2-5 succeed
- [ ] No files outside the in-scope list are modified (`git status --short`)
- [ ] `plans/README.md` status row updated

## STOP conditions

Stop and report back (do not improvise) if:

- The code at the locations in "Current state" doesn't match the excerpts
  (the working tree has drifted since this plan was written).
- A step's verification fails twice after a reasonable fix attempt.
- The fix appears to require touching an out-of-scope file (e.g. shaders or
  `shared/*`).
- A normal existing command now fails because of the new guards — in particular
  `gemma4 prefill` with 512 tokens and `max_ctx=512`, or `qwen prefill-bench`
  with `ids512` and `max_ctx=1024`.
- The models or fixture IDs (`/tmp/ids32.u32`, `/tmp/ids512.u32`) are missing
  when you reach the live verification steps; report the missing prerequisite
  instead of substituting a different model or skipping the check.

## Maintenance notes

- Any new generation entry point (for Qwen, Gemma4, or a new model engine) must
  either call the guarded low-level prefill/forward functions or add the same
  `ids.len() >= max_ctx` check before GPU work.
- `gemma4_prefill_bench`/`profile`/`debug` now size `max_ctx` from the input
  file; if you later add a user `max_ctx` argument, keep the guard
  `pos0 + n <= max_ctx` in `g4_prefill`.
- The CLI still reports bounds failures as `std.Malformed` with an empty
  `metal_last_error()` message (site number is visible). If clearer messages
  are wanted later, add a dedicated error type/message mapping in
  `main.blood` rather than embedding text in `at` values.
