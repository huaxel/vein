# Plan 004: Use last-row head for Gemma4 text/chat/server prompt prefill

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git status --short -- gemma4.blood` and
> `git diff --stat 9f0d37f..HEAD -- gemma4.blood`. The file has uncommitted
> changes at planning time; compare the "Current state" excerpts against the
> live working tree. On a mismatch, treat it as a STOP condition.

## Status

- **Priority**: P2
- **Effort**: S
- **Risk**: MED (numerical path change; greedy output parity must be checked)
- **Depends on**: none
- **Category**: perf
- **Planned at**: commit `9f0d37f`, 2026-12-29 (dirty worktree)

## Why this matters

`gemma4_generate_text`, `gemma4_generate_text_sampled`, and
`gemma4_stream_generate` (used by `gemma4 text`, `gemma4 chat`, and the
Gemma4 HTTP server) run prompt prefill with `g4_batch(..., want_logits=true)`
and allocate `logits_all = N * n_vocab * 4` bytes (and `argmax_all`). For a
512-token prompt that is a **~512 MB** allocation; for the server's default
1024-token context it is **~1 GB**. `g4_batch` also runs the full-vocab Q4_0
head GEMM over **all N prompt rows** (`gemma4.blood:1925-1936`, grid y =
`ceil(N/32)`), even though generation only needs the last prompt token's
logits/argmax. The Q4_0 head weights are ~415 MB and are re-read
`ceil(N/32)` times (e.g. 16× = ~6.6 GB at N=512, ~13 GB at N=1024), adding
tens to ~100 ms of wasted work per prompt plus large transient memory
pressure on a 32 GB M5.

`g4_prefill` (`gemma4.blood:1494-1690`) already runs the batched prompt
through the same layers, writes the KV cache, and computes the head **only for
the last token** (`p_head_q4_softcap` at `gemma4.blood:1684-1688` into
`e.logits`). `g4_argmax` (`gemma4.blood:551-562`) encodes the argmax into
`e.am_out`. Switching these three text/chat/stream functions to
`g4_prefill` + `g4_argmax` removes the all-row head GEMM and the
`N * n_vocab` buffer while preserving generation behavior.

## Current state

File in scope: `gemma4.blood`.

Exact current code (working tree):

- `gemma4.blood:2180-2228` `gemma4_generate_text`:
  ```blood
  pub fn gemma4_generate_text(mut e: G4Engine, st: u64, text: str, n_gen: u64, add_special: bool) -> QGenText needs { MetalSys, std.Unsafe, lbt.CAlloc } fails { std.Malformed } {
      let ids = lbt.tokenize_text(st, text[..], add_special, true)?
      if ids.len() == 0u64 { fail std.Malformed { at: 40_001u64 } }
      let N = ids.len()
      if N >= e.max_ctx { fail std.Malformed { at: 40_002u64 } }
      let cfg = e.cfg
      let feats = metal_buf_new(e.ctx, 16u64)?
      let logits_all = metal_buf_new(e.ctx, N * cfg.n_vocab * 4u64)?
      let argmax_all = metal_buf_new(e.ctx, N * 4u64)?
      MetalSys.vm_cmd_begin(e.ctx.h)
      g4_batch(mut e, ids[..], N, 0u64, [], feats, logits_all, argmax_all, true)?
      let _ = MetalSys.vm_cmd_commit(e.ctx.h)
      let rc = MetalSys.vm_cmd_wait(e.ctx.h)
      if rc != 0i32 { fail std.Malformed { at: 40_003u64 } }
      let tok0 = metal_read_u32(argmax_all, (N - 1u64) * 4u64)
      metal_buf_free(feats)
      metal_buf_free(logits_all)
      metal_buf_free(argmax_all)
      let out_ids: Vec<u32> = Vec.new()
      out_ids.push(tok0)
      ...
  ```
- `gemma4.blood:2264-2285` `gemma4_generate_text_sampled`: same
  `feats` / `logits_all` / `argmax_all` + `g4_batch(..., true)` block; then:
  ```blood
  let cur0 = q_sample_next(mut mut_work, logits_all.ptr + (N - 1u64) * cfg.n_vocab * 4u64, cfg.n_vocab, sp, rng)?
  ```
- `gemma4.blood:2315-2335` `gemma4_stream_generate`: same block, with:
  ```blood
  if sp.temperature > 0.0f32 {
      ...
      let cur0 = q_sample_next(mut mut_work, logits_all.ptr + (N - 1u64) * cfg.n_vocab * 4u64, cfg.n_vocab, sp, rng)?
      ...
  } else {
      ...
      let tok0 = metal_read_u32(argmax_all, (N - 1u64) * 4u64)
      ...
  }
  ```
- `gemma4.blood:1494` `g4_prefill(mut e, tokens, n_tokens, pos0, max_layers, dump_dir)`
  — writes KV cache and last-row logits into `e.logits`. End of function
  (`gemma4.blood:1684-1688`):
  ```blood
  // head for the last token only (xn already output-normed)
  let last_off = (N - 1u64) * n_embd * 4u64
  let head_q4_row = (n_embd / 32u64) * 18u64
  let hcap = g4_params([cfg.n_vocab.to_u32(), n_embd.to_u32(), head_q4_row.to_u32(), std.f32.to_bits(cfg.softcap)])
  let h_gx = ((cfg.n_vocab + 3u64) / 4u64).to_u32()
  g4_dispatch(mut e, e.p_head_q4_softcap, [e.head_q4.h, xn.h, e.logits.h], [0u64, last_off, 0u64], h_gx, 1u32, 1u32, 128u32, 1u32, 1u32, hcap[..])?
  ```
- `gemma4.blood:551-562`:
  ```blood
  /// Encode the GPU argmax over the logits buffer; read `e.am_out` after the
  /// command buffer completes.
  pub fn g4_argmax(mut e: G4Engine) -> () needs { MetalSys } fails { std.Malformed } {
      let n = e.cfg.n_vocab
      let chunk = (n + 255u64) / 256u64
      let p = g4_params([n.to_u32(), chunk.to_u32()])
      g4_dispatch(mut e, e.p_argmax_partial, [e.logits.h, e.am_vals.h, e.am_idxs.h], [0u64, 0u64, 0u64], 256u32, 1u32, 1u32, 256u32, 1u32, 1u32, p[..])?
      let fp = g4_params([256u32, 0u32])
      g4_dispatch(mut e, e.p_argmax_final, [e.am_vals.h, e.am_idxs.h, e.am_out.h], [0u64, 0u64, 0u64], 1u32, 1u32, 1u32, 256u32, 1u32, 1u32, fp[..])?
  }
  ```
- `g4_prefill` and `g4_argmax` do not begin/commit/wait command buffers; the
  existing decode loop (`gemma4.blood:2200-2215`) shows the expected
  begin/commit/wait pattern.
- `gemma4_prefill` (`gemma4.blood:1980-1990`) already uses `g4_prefill` for
  last-row logits and has been verified against llama.cpp (`docs/mac.md:89-173`).

Constraints / conventions:

- `gemma4_generate_text` and `gemma4_generate_text_sampled` keep the existing
  `if N >= e.max_ctx` guard (plan 001 may add low-level guards too).
- `g4_prefill` takes `max_layers: u64` (0 = all layers) and `dump_dir: str`
  (pass `""` to disable dumps).
- Greedy outputs must match the pre-change baseline on the test prompts below;
  sampled outputs should remain deterministic for the same seed and
  streaming/non-streaming must agree.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Build | `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` | `ok: built phase0.main -> /tmp/vein`, exit 0 |
| GPU-free gate | `just check` | exit 0, no new lint findings |
| VM tests | `just test` | all pass |
| Native tests | `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` | all pass |
| Model | `G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf \| head -n 1)` | exists on this Mac |
| Draft model (for spec check) | `D4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/dflash-gemma-4-26B-A4B-it-Q8_0.gguf \| head -n 1)` | exists on this Mac |

## Scope

**In scope** (the only file you should modify):
- `gemma4.blood` (only `gemma4_generate_text`,
  `gemma4_generate_text_sampled`, `gemma4_stream_generate`)

**Out of scope** (do NOT touch):
- `g4_batch` itself — DFlash verification needs all-row logits and tap
  features (`dflash.blood` calls it). Do not change its signature/behavior.
- `g4_prefill` — already does last-row head; do not alter its kernel path or
  add tap features here.
- `dflash.blood`, `qwen.blood`, shaders, `main.blood`, docs.
- Bounds guards (plan 001) — keep existing guards; do not remove them.

## Git workflow

- Branch: `advisor/004-gemma4-last-row-head`.
- Do not commit, push, or open a PR unless the operator explicitly instructed
  it. If commits are authorized, match `git log --oneline -5` style, e.g.
  `gemma4: use last-row head for text prompt prefill`.

## Steps

### Step 0: Capture baseline outputs before editing

Build the current tree and save greedy outputs to `/tmp` for comparison:

```sh
PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein
G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf | head -n 1)
/tmp/vein gemma4 chat "$G4" /tmp/chat_fr.json 16 > /tmp/g4_base_chat.txt 2>/tmp/g4_base_chat.err
cat /tmp/g4_base_chat.txt; echo
printf 'The capital of France is' > /tmp/g4_short.txt
/tmp/vein gemma4 text "$G4" /tmp/g4_short.txt 16 > /tmp/g4_base_text.txt 2>/tmp/g4_base_text.err
cat /tmp/g4_base_text.txt; echo
```
Expected baseline (from prior verification): chat prints
`The capital of France is **Paris**.`; text prints a continuation starting with
` Paris` (exact baseline is whatever the current binary prints — save it).
If `/tmp/chat_fr.json` is missing, STOP and report; do not synthesize a
different prompt.

### Step 1: Rewrite `gemma4_generate_text` prefill

Replace the `feats`/`logits_all`/`argmax_all` block (`gemma4.blood:2185-2198`)
with:

```blood
    MetalSys.vm_cmd_begin(e.ctx.h)
    g4_prefill(mut e, ids[..], N, 0u64, 0u64, "")?
    g4_argmax(mut e)?
    let _ = MetalSys.vm_cmd_commit(e.ctx.h)
    let rc = MetalSys.vm_cmd_wait(e.ctx.h)
    if rc != 0i32 { fail std.Malformed { at: 40_003u64 } }
    let tok0 = metal_read_u32(e.am_out, 0u64)
```

Remove the `let cfg = e.cfg` line if it is no longer used later in the
function (check with `grep -n "cfg\."` inside the function; the decode loop
uses `e.cfg`/`e.max_ctx`, not local `cfg`).

**Verify**: build succeeds. Do not run generation until Steps 2-3 are done.

### Step 2: Rewrite `gemma4_generate_text_sampled` prefill

Replace the same block (`gemma4.blood:2269-2282`) with:

```blood
    MetalSys.vm_cmd_begin(e.ctx.h)
    g4_prefill(mut e, ids[..], N, 0u64, 0u64, "")?
    let _ = MetalSys.vm_cmd_commit(e.ctx.h)
    let rc = MetalSys.vm_cmd_wait(e.ctx.h)
    if rc != 0i32 { fail std.Malformed { at: 40_402u64 } }
```

Then replace the `cur0` line that reads `logits_all.ptr + (N - 1u64) * ...`
with:

```blood
    let cur0 = q_sample_next(mut mut_work, e.logits.ptr, e.cfg.n_vocab, sp, rng)?
```

Remove `feats`/`logits_all`/`argmax_all` allocations and their
`metal_buf_free` calls. Remove local `let cfg = e.cfg` if unused.

**Verify**: build succeeds.

### Step 3: Rewrite `gemma4_stream_generate` prefill

Replace the same block (`gemma4.blood:2320-2334`) with:

```blood
    MetalSys.vm_cmd_begin(e.ctx.h)
    g4_prefill(mut e, ids[..], N, 0u64, 0u64, "")?
    if sp.temperature <= 0.0f32 {
        g4_argmax(mut e)?
    }
    let _ = MetalSys.vm_cmd_commit(e.ctx.h)
    let rc = MetalSys.vm_cmd_wait(e.ctx.h)
    if rc != 0i32 { fail std.Malformed { at: 40_302u64 } }
```

Then:
- In the sampled branch (`sp.temperature > 0.0f32`), replace the `logits_all`
  pointer expression with `e.logits.ptr`:
  ```blood
  let cur0 = q_sample_next(mut mut_work, e.logits.ptr, e.cfg.n_vocab, sp, rng)?
  ```
- In the greedy branch (`else`), replace
  `let tok0 = metal_read_u32(argmax_all, (N - 1u64) * 4u64)` with
  `let tok0 = metal_read_u32(e.am_out, 0u64)`.
- Remove `feats`/`logits_all`/`argmax_all` allocations and frees; remove
  unused local `cfg`.

**Verify**: build succeeds. Then check the old all-row path is gone from the
three functions:

```sh
sed -n '2180,2395p' gemma4.blood | grep -n "logits_all\|argmax_all\|g4_batch"
```
Expected: **no output**. (If line numbers shift, grep the function bodies by
name or use `awk`; the intent is no `logits_all`/`argmax_all`/`g4_batch` in
`gemma4_generate_text`, `gemma4_generate_text_sampled`,
`gemma4_stream_generate`.)

### Step 4: Verify output parity and performance

Run the same commands as Step 0 and compare:

```sh
G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf | head -n 1)
/tmp/vein gemma4 chat "$G4" /tmp/chat_fr.json 16 > /tmp/g4_new_chat.txt 2>/tmp/g4_new_chat.err
/tmp/vein gemma4 text "$G4" /tmp/g4_short.txt 16 > /tmp/g4_new_text.txt 2>/tmp/g4_new_text.err
diff -u /tmp/g4_base_chat.txt /tmp/g4_new_chat.txt
diff -u /tmp/g4_base_text.txt /tmp/g4_new_text.txt
```
Expected: both diffs empty (greedy outputs unchanged). If a greedy output
differs, STOP and report the diff and logits/top-1 check; do not accept a
behavioral regression. (If you need to check whether a token flip is only a
near-tie, run `gemma4 prefill` vs `llama_ref` as in `docs/mac.md` and report
numbers rather than silently changing expected outputs.)

Check spec path still works (it uses `g4_batch`, not these functions, but it
shares `e.logits`/KV state; make sure nothing regressed):

```sh
D4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/dflash-gemma-4-26B-A4B-it-Q8_0.gguf | head -n 1)
/tmp/vein gemma4 spec-chat "$G4" "$D4" /tmp/chat_fr.json 8 3 shaders/mac/gemma4.metal shaders/mac/dflash.metal | head -n 1
```
Expected: generated text starting `The capital of France is` (same as before;
compare to `/tmp/g4_base_chat.txt` prefix if desired).

Check streaming server parity on a short request (if server testing is
available; otherwise rely on the existing server test script if present):

```sh
G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf | head -n 1)
/tmp/vein gemma4 serve "$G4" 18766 1024 shaders/mac/gemma4.metal >/tmp/g4srv.out 2>&1 &
GPID=$!
for i in $(seq 1 60); do curl -sf http://127.0.0.1:18766/health >/dev/null && break; sleep 1; done
cat > /tmp/g4req.json <<'EOF'
{"messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16}
EOF
cat > /tmp/g4req_s.json <<'EOF'
{"messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"stream":true}
EOF
curl -s -X POST http://127.0.0.1:18766/v1/chat/completions -H 'Content-Type: application/json' --data-binary @/tmp/g4req.json > /tmp/g4srv.json
curl -s -X POST http://127.0.0.1:18766/v1/chat/completions -H 'Content-Type: application/json' --data-binary @/tmp/g4req_s.json > /tmp/g4srv.sse
kill $GPID; wait $GPID 2>/dev/null || true
```
Expected: non-stream JSON content equals concatenated SSE `delta.content`
pieces; and greedy content matches CLI chat/text output for the same prompt.

Optional timing evidence (for the summary, not a hard gate): run a long prompt
(create ~400-token prompt text with `python3 -c 'print("word "*400)' > /tmp/g4_long.txt`)
and compare `/usr/bin/time -p /tmp/vein gemma4 text "$G4" /tmp/g4_long.txt 2`
before/after; the after time should be lower and peak memory smaller (no
`N*n_vocab*4` buffer). Report measured numbers if you run it.

### Step 5: Run the gate

```sh
just check
just test
PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native
git diff --check
```
Expected: all exit 0; no new lint findings; no files outside `gemma4.blood`
modified.

## Test plan

- No new unit tests (GPU engine path); existing `just test`/native tests must
  pass.
- Manual regression matrix in Step 4: greedy `gemma4 chat` and `gemma4 text`
  outputs byte-identical to the pre-change baseline; `gemma4 spec-chat` still
  works; server streaming/non-streaming parity; `grep` confirms no all-row
  head buffers in the three functions.

## Done criteria

ALL must hold:

- [ ] `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` exits 0
- [ ] `just check` exits 0 with no new lint findings
- [ ] `just test` exits 0
- [ ] `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` exits 0
- [ ] `grep -n "logits_all\|argmax_all" gemma4.blood` shows matches only in `g4_batch`/DFlash paths, not in `gemma4_generate_text`, `gemma4_generate_text_sampled`, `gemma4_stream_generate`
- [ ] `diff /tmp/g4_base_chat.txt /tmp/g4_new_chat.txt` and text diff are empty
- [ ] Server non-stream content equals concatenated SSE deltas; spec-chat still produces output
- [ ] Only `gemma4.blood` modified (`git status --short`)
- [ ] `git diff --check` exits 0
- [ ] `plans/README.md` status row updated

## STOP conditions

Stop and report back (do not improvise) if:

- The code at the locations in "Current state" doesn't match the excerpts
  (working tree drifted).
- A greedy `gemma4 chat`/`gemma4 text` output differs from the Step 0 baseline
  and is not explained by a near-tie; report the diff and top-1/logit evidence
  instead of accepting it.
- `g4_prefill` + `g4_argmax` in one command buffer produces a Metal command
  buffer error or wrong `e.am_out` (e.g. because `g4_prefill` needs a wait
  before argmax); report it rather than changing `g4_prefill` internals.
- The fix appears to require touching `g4_batch`, `dflash.blood`, or shaders.
- The model or `/tmp/chat_fr.json` is missing; report the prerequisite instead
  of substituting inputs.

## Maintenance notes

- `gemma4_generate_text*` now depend on `g4_prefill` leaving last-row logits in
  `e.logits`; if `g4_prefill`'s head kernel changes, re-verify this path.
- `g4_batch` still computes all-row logits for DFlash verification; do not
  remove that capability.
- A future optimization could make `g4_prefill` accept tap layers so DFlash
  prompt prefill can also use it (currently DFlash uses `g4_batch` with
  `want_logits=false` and the 32-token dense tile; see `plans/README.md`
  direction notes).
