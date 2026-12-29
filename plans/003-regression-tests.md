# Plan 003: Add regression tests for Gemma4 template/tokenizer and sampler distributions

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git status --short -- phase0_tests.blood shared/chat_template.blood shared/tokenizer.blood shared/sampler_llama.blood qwen.blood`
> and `git diff --stat 9f0d37f..HEAD -- phase0_tests.blood shared/chat_template.blood shared/tokenizer.blood shared/sampler_llama.blood qwen.blood`.
> The Mac engine/template/tokenizer/sampler files have uncommitted changes at
> planning time; compare the "Current state" excerpts against the live working
> tree. On a mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: S
- **Risk**: LOW
- **Depends on**: none
- **Category**: tests
- **Planned at**: commit `9f0d37f`, 2026-12-29 (dirty worktree)

## Why this matters

The new end-to-end Mac features are large and currently verified only by
manual shell/curl checks that are not in the repo:

- Gemma4 chat template + tool declarations/calls/responses (`shared/chat_template.blood:1247-1478`,
  ~230 lines) have **no** automated test. `phase0_tests.blood:704-739` only
  covers `chat_qwen4_json`.
- Gemma4 tokenizer mode (`shared/tokenizer.blood:1075-1145, 1606-1640`, plus
  `shared/tokenizer_gguf.blood:13-70`) has **no** test. The native tokenizer
  tests at `phase0_tests.blood:741-855` only exercise Qwen4 BPE.
- `lbs.probs_raw_ws` (`shared/sampler_llama.blood:774-846`) and the
  speculative sampling helpers `q_sample_dense` / `q_residual_sample`
  (`qwen.blood:3007-3059`) have no tests, despite being the basis for sampled
  MTP/DFlash acceptance.
- `q_gen_sample` defaults/parsing (`qwen.blood:2998-3005`) have no tests.

A regression in any of these would pass `just check`/`just test` and silently
change tool-call formatting, Gemma4 tokenization/detokenization, or sampled
speculative outputs. These functions are pure Blood and can be covered by
GPU-free VM/native tests in `phase0_tests.blood`.

## Current state

Files in scope:

- `phase0_tests.blood` — root unit tests (VM + `@tag("native")` tests).
- `shared/chat_template.blood`, `shared/tokenizer.blood`,
  `shared/sampler_llama.blood`, `qwen.blood` — **read-only** references for
  this plan; do not change production code.

Existing test patterns in `phase0_tests.blood`:

- Qwen4 chat template test at `704-739`:
  ```blood
  test "chat template renders qwen4 prompt and rejects conflicting thinking" {
      let body = std.bytes.of_str("{\"messages\":[...]}")
      let s = chat_qwen4_json(body[..])?
      assert s == "..."
      ...
  }
  ```
- Native tokenizer test at `741-762`:
  ```blood
  @tag("native")
  test "native tokenizer BPE whole-word and merges" {
      provide { std.Unsafe, lbt.CAlloc } {
          let toks = ["a", "b", "c", "ab", "abc"]
          let mrg = ["a b", "ab c"]
          let ty = [1i64, 1i64, 1i64, 1i64, 1i64]
          let st = lbt.create(toks[..], mrg[..], ty[..], false, true, 0xFFFF_FFFFu64, 0xFFFF_FFFFu64, false, false)?
          defer lbt.destroy(st)
          let whole = lbt.tokenize_text(st, std.bytes.of_str("abc")[..], false, false)?
          assert whole.len() == 1u64
          ...
      }
  }
  ```
- Sampler native test at `826-860` uses `provide { std.Unsafe, lbt.CAlloc, lbs.CAlloc, lbs.LibM }`
  and raw `lbs.CAlloc.malloc` buffers:
  ```blood
  let p = lbs.CAlloc.malloc(28u64)
  defer lbs.CAlloc.free(p)
  let lp = std.ffi.MutPtr<f32>.from_raw(p)
  lp.write_at(i, a[i])
  let r1 = lbs.rng_new(1u32)?
  defer lbs.rng_free(r1)
  assert lbs.sample_raw(p, 7u64, 1.0f32, 0i32, 1.0f32, 0.0f32, r1)? == 6u32
  ```

Relevant production code to test (read-only):

- `shared/chat_template.blood:1247-1478`:
  - `chat_gemma4_json(body)` parses JSON then calls `chat_gemma4_root(root)`.
  - For `{"messages":[{"role":"user","content":"Hi"}]}` (default
    `add_generation_prompt=true`, `enable_thinking=false`, no tools) it returns
    exactly:
    `<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<|channel|>`
  - Tool call formatting (`g4_fmt_tool_call`): an assistant message with
    `tool_calls: [{"id":"c1","function":{"name":"get_weather","arguments":{"city":"Paris","unit":"c"}}}]`
    emits:
    `<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,unit:<|"|>c<|"|>}<tool_call|>`
  - Tool response formatting (`g4_fmt_tool_response`): role `tool` with
    `tool_call_id: "c1"`, `content: "sunny"` emits a
    `<|tool_response>response:get_weather{...}<tool_response|>` block.
  - Tool declarations (`g4_fmt_decl`): a `tools` entry with function
    `get_weather`, description `Get weather`, parameters `{type:object,
    properties:{city:{type:string,description:City name}}, required:[city]}`
    emits a `<|tool>declaration:get_weather{...}<tool|>` block.
- `shared/tokenizer.blood:1075-1145`: `set_gemma(st)` sets `S_MODE=1`;
  `gemma_tokenize` splits into newline runs vs non-newline chunks, maps spaces
  to `▁` (UTF-8 `E2 96 81`), runs `bpe_word`, and falls back to `<0xXX>` byte
  tokens when a byte has no token.
- `shared/tokenizer.blood:1606-1640`: in Gemma4 mode `token_piece` returns
  special tokens literally, decodes `<0xXX>` to raw bytes, and unescapes `▁`
  back to ASCII space.
- `shared/sampler_llama.blood:774-846`:
  `probs_raw_ws(mut w, logits_ptr, n, temp, top_k, top_p, min_p, out_ptr)`
  zeroes `out_ptr[0..n]`, writes a one-hot argmax for `temp <= 0`, otherwise
  applies `top_k_apply` / `top_p_apply` / `min_p_apply` / `temp_apply` (same
  order as `sample_select`) and writes normalized softmax probabilities for
  surviving candidates.
- `qwen.blood:3007-3059`: `q_sample_dense(ptr, n, rng)` samples a categorical
  from an f32 probability array; `q_residual_sample(p_ptr, q_ptr, out_ptr, n, rng)`
  writes `max(0, p-q)` to `out_ptr` and samples from it, falling back to `p`
  if residual mass is zero.
- `qwen.blood:2990-3005`: `GenSample` fields and `q_gen_sample(root)` defaults
  (`temperature=0.0`, `top_p=0.95`, `top_k=40`, `min_p=0.0`, `seed=0xBEEF`).

Note: plan 002 moves `GenSample`, `q_gen_sample`, `q_sample_dense`,
`q_residual_sample` from `qwen.blood` into `serve_common.blood` (same
`phase0` namespace, same names). Tests should call the symbols by name; they
will resolve either way. If plan 002 has landed, call sites are unchanged.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| GPU-free gate | `just check` | exit 0; no new lint warnings/errors |
| VM tests | `just test` | all pass; new non-native tests included |
| Native tests | `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` | all pass; new Gemma4 tokenizer test included |
| Whitespace | `git diff --check` | exit 0 |

## Scope

**In scope** (the only file you should modify):
- `phase0_tests.blood`

**Out of scope** (do NOT touch):
- `shared/chat_template.blood`, `shared/tokenizer.blood`,
  `shared/sampler_llama.blood`, `qwen.blood`, `gemma4.blood`, `dflash.blood`
  — production code is read-only for this plan. If a new test fails because of
  a real production bug, STOP and report the failing assertion; do not change
  production code to make the test pass.
- `docs/mac.md`, `plans/*` other than updating your status row.

## Git workflow

- Branch: `advisor/003-regression-tests`.
- Do not commit, push, or open a PR unless the operator explicitly instructed
  it. If commits are authorized, match `git log --oneline -5` style, e.g.
  `tests: cover gemma4 template and tokenizer`.

## Steps

### Step 1: Add VM test for Gemma4 chat template and tools

Append a test to `phase0_tests.blood` (near the existing `chat template renders
qwen4 prompt...` test at `704`):

```blood
test "chat template renders gemma4 prompt and tools" {
    let body = std.bytes.of_str("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}")
    let s = chat_gemma4_json(body[..])?
    assert s == "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<|channel|>"

    // System turn + assistant tool call + tool response + tools declaration.
    let tools_body = std.bytes.of_str("{\"messages\":[{\"role\":\"system\",\"content\":\"Be helpful.\"},{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"unit\":\"c\"}}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"sunny\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"City name\"}},\"required\":[\"city\"]}}}],\"add_generation_prompt\":false}")
    let t = chat_gemma4_json(tools_body[..])?
    let _decl = t.split_once("<|tool>declaration:get_weather{")?
    let _city = t.split_once("city")?
    let _close = t.split_once("<tool|>")?
    let _call = t.split_once("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,unit:<|\"|>c<|\"|>}<tool_call|>")?
    let _resp = t.split_once("<|tool_response>response:get_weather{")?
    let _sunny = t.split_once("sunny")?

    // Empty/invalid messages fail as malformed.
    let bad = std.bytes.of_str("{\"messages\":\"not-a-list\"}")
    let outcome = try {
        let _ = chat_gemma4_json(bad[..])?
        "ok"
    } catch {
        std.Malformed { .. } => "malformed",
    }
    assert outcome == "malformed"
}
```

If exact substrings differ because the template uses a slightly different
canonical spelling, **STOP** and report the actual output; do not weaken the
test to `len() > 0` (that would repeat the current coverage gap). The
expected call/response/declaration forms above come from the existing verified
Gemma4 template behavior.

**Verify**: `just test` → all pass; new test listed/executed. If it fails,
report the diff instead of editing production code.

### Step 2: Add native test for Gemma4 tokenizer mode

Append an `@tag("native")` test to `phase0_tests.blood` near the existing
native tokenizer tests:

```blood
@tag("native")
test "native tokenizer gemma4 spm split, byte fallback and detok" {
    provide { std.Unsafe, lbt.CAlloc } {
        let toks = ["a", "b", "ab", "▁", "<0x0A>"]
        let mrg = ["a b"]
        let ty = [1i64, 1i64, 1i64, 1i64, 1i64]
        let st = lbt.create(toks[..], mrg[..], ty[..], false, false, 0xFFFF_FFFFu64, 0xFFFF_FFFFu64, false, false)?
        defer lbt.destroy(st)
        lbt.set_gemma(st)

        let ab = lbt.tokenize_text(st, std.bytes.of_str("ab")[..], false, false)?
        assert ab.len() == 1u64 && ab[0] == 2u32

        // "ab ab" -> space becomes U+2581; merge "a b" produces "ab";
        // remaining tokens are "▁", "a", "b".
        let spaced = lbt.tokenize_text(st, std.bytes.of_str("ab ab")[..], false, false)?
        assert spaced.len() == 4u64
        assert spaced[0] == 2u32 && spaced[1] == 3u32 && spaced[2] == 0u32 && spaced[3] == 1u32

        // Newline run falls back to <0x0A>; detok restores raw bytes.
        let nl = lbt.tokenize_text(st, std.bytes.of_str("ab\nab")[..], false, false)?
        assert nl.len() == 3u64
        assert nl[0] == 2u32 && nl[1] == 4u32 && nl[2] == 2u32
        let raw = lbt.detokenize(st, nl[..], false)
        assert std.bytes.to_str(raw[..])? == "ab\nab"

        // U+2581 in a token is unescaped back to a space on detok.
        let out: Vec<u8> = Vec.new()
        lbt.token_piece(st, 3u32, mut out, false)
        assert std.bytes.to_str(out[..])? == " "

        // Special tokens still split before Gemma4 chunking.
        let toks2 = ["<s>", "a", "▁"]
        let ty2 = [3i64, 1i64, 1i64]
        let mrg2: Vec<str> = Vec.new()
        let st2 = lbt.create(toks2[..], mrg2[..], ty2[..], false, false, 0xFFFF_FFFFu64, 0xFFFF_FFFFu64, false, false)?
        defer lbt.destroy(st2)
        lbt.set_gemma(st2)
        let sp = lbt.tokenize_text(st2, std.bytes.of_str("<s>a")[..], false, true)?
        assert sp.len() == 2u64 && sp[0] == 0u32 && sp[1] == 1u32
    }
}
```

If `std.bytes.to_str(raw[..])?` has a different signature in this Blood
version, use the pattern from the existing native test at
`phase0_tests.blood:780-785` (`let out: Vec<u8> = Vec.new(); ...;
std.bytes.to_str(out[..])?`). Do not change production tokenizer code if an
assertion fails; STOP and report the actual token IDs/bytes.

**Verify**: `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` → all pass, including the new Gemma4 test.

### Step 3: Add VM/native test for sampler distributions and residual sampling

Append a test (not native-tagged; VM can run `lbs` via `provide`) to
`phase0_tests.blood`:

```blood
test "sampler probabilities and speculative residual sampling" {
    provide { std.Unsafe, lbs.CAlloc, lbs.LibM } {
        let n = 3u64
        let lp = lbs.CAlloc.malloc(n * 4u64)
        let op = lbs.CAlloc.malloc(n * 4u64)
        defer lbs.CAlloc.free(lp)
        defer lbs.CAlloc.free(op)
        let lm = std.ffi.MutPtr<f32>.from_raw(lp)
        let om = std.ffi.MutPtr<f32>.from_raw(op)
        let rp = std.ffi.Ptr<f32>.from_raw(op)

        // Equal logits at temp=1 -> uniform 1/3 each.
        lm.write_at(0u64, 0.0f32)
        lm.write_at(1u64, 0.0f32)
        lm.write_at(2u64, 0.0f32)
        let mut_work = lbs.work_new()
        defer lbs.work_free(move mut_work)
        lbs.probs_raw_ws(mut mut_work, lp, n, 1.0f32, 0i32, 1.0f32, 0.0f32, op)?
        let i: u64 = 0
        while i < n {
            let p = rp.read_at(i)
            let d = if p > 0.33333334f32 { p - 0.33333334f32 } else { 0.33333334f32 - p }
            assert d < 1e-5f32
            i += 1u64
        }

        // top_k=1 keeps only the argmax.
        lm.write_at(0u64, 0.1f32)
        lm.write_at(1u64, 2.0f32)
        lm.write_at(2u64, -1.0f32)
        lbs.probs_raw_ws(mut mut_work, lp, n, 1.0f32, 1i32, 1.0f32, 0.0f32, op)?
        assert rp.read_at(0u64) == 0.0f32
        assert rp.read_at(1u64) > 0.9999f32
        assert rp.read_at(2u64) == 0.0f32

        // temp=0 -> one-hot argmax.
        lbs.probs_raw_ws(mut mut_work, lp, n, 0.0f32, 0i32, 1.0f32, 0.0f32, op)?
        assert rp.read_at(1u64) == 1.0f32
        assert rp.read_at(0u64) == 0.0f32 && rp.read_at(2u64) == 0.0f32

        // q_sample_dense on a one-hot distribution returns that index.
        let rng7 = lbs.rng_new(7u32)?
        defer lbs.rng_free(rng7)
        let rng8 = lbs.rng_new(8u32)?
        defer lbs.rng_free(rng8)
        assert q_sample_dense(op, n, rng7) == 1u32
        assert q_sample_dense(op, n, rng8) == 1u32

        // Residual max(0, p-q): p=[0,0.25,0.75], q=[0.5,0.25,0.25]
        // -> only index 2 has positive residual.
        let qp = lbs.CAlloc.malloc(n * 4u64)
        let rptr = lbs.CAlloc.malloc(n * 4u64)
        defer lbs.CAlloc.free(qp)
        defer lbs.CAlloc.free(rptr)
        let pm = std.ffi.MutPtr<f32>.from_raw(lp)
        let qm = std.ffi.MutPtr<f32>.from_raw(qp)
        pm.write_at(0u64, 0.0f32)
        pm.write_at(1u64, 0.25f32)
        pm.write_at(2u64, 0.75f32)
        qm.write_at(0u64, 0.5f32)
        qm.write_at(1u64, 0.25f32)
        qm.write_at(2u64, 0.25f32)
        let seed: u32 = 1u32
        while seed <= 8u32 {
            let rng = lbs.rng_new(seed)?
            assert q_residual_sample(lp, qp, rptr, n, rng) == 2u32
            lbs.rng_free(rng)
            seed += 1u32
        }
    }
}
```

Also add a pure test for `q_gen_sample` defaults/overrides:

```blood
test "gen sample parses defaults and overrides" {
    let root = std.json.Value.parse_bytes(std.bytes.of_str("{\"messages\":[]}")[..])?
    let d = q_gen_sample(root)
    assert d.temperature == 0.0f32
    assert d.top_k == 40i32
    assert d.top_p > 0.94f32 && d.top_p < 0.96f32
    assert d.min_p == 0.0f32
    assert d.seed == 0xBEEFu32

    let root2 = std.json.Value.parse_bytes(std.bytes.of_str("{\"temperature\":0.8,\"top_k\":5,\"top_p\":0.9,\"min_p\":0.1,\"seed\":7}")[..])?
    let o = q_gen_sample(root2)
    assert o.temperature > 0.79f32 && o.temperature < 0.81f32
    assert o.top_k == 5i32
    assert o.top_p > 0.89f32 && o.top_p < 0.91f32
    assert o.min_p > 0.09f32 && o.min_p < 0.11f32
    assert o.seed == 7u32
}
```

Note: `q_gen_sample` uses `q_json_*` which lives in `qwen.blood` at planning
time and moves to `serve_common.blood` in plan 002; the symbol name stays the
same. If `q_sample_dense`/`q_residual_sample` are moved by plan 002, tests
still resolve them; if a different module/signature is found, STOP and report.

**Verify**: `just check && just test` → all pass; new tests listed and passing.

## Test plan

New tests added in `phase0_tests.blood`:

1. `chat template renders gemma4 prompt and tools` (VM): simple user prompt
   exact string; system + tools declaration substrings; assistant tool call
   exact canonical string; tool response block; malformed messages rejection.
2. `native tokenizer gemma4 spm split, byte fallback and detok` (`@tag("native")`):
   space→`▁`, merge, newline byte fallback `<0x0A>`, detok round-trip,
   `▁` unescape, special-token partition.
3. `sampler probabilities and speculative residual sampling` (VM/native
   allocator): `probs_raw_ws` uniform normalization, `top_k=1`, `temp=0`,
   `q_sample_dense` one-hot, `q_residual_sample` deterministic residual.
4. `gen sample parses defaults and overrides` (VM): `q_gen_sample` defaults and
   field overrides.

Existing tests (`phase0_tests.blood:704-860`, `just test`, native tests) must
remain green. Total VM test count should increase by 3; native count by 1.

## Done criteria

ALL must hold:

- [ ] `just check` exits 0 with no new lint findings
- [ ] `just test` exits 0; 3 new VM tests present and passing
- [ ] `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` exits 0; 1 new native test passing
- [ ] Only `phase0_tests.blood` modified (`git status --short`)
- [ ] `git diff --check` exits 0
- [ ] `plans/README.md` status row updated

## STOP conditions

Stop and report back (do not improvise) if:

- The code at the locations in "Current state" doesn't match the excerpts
  (working tree drifted).
- A new test fails and the failure indicates a real bug in the production
  template/tokenizer/sampler; report the expected vs actual output and stop
  (do not modify production code in this plan).
- A symbol moved/renamed by plan 002 cannot be resolved from
  `phase0_tests.blood`; report the conflict with plan 002.
- A step's verification fails twice after a reasonable fix attempt (e.g.
  Blood test syntax issue in the test itself).

## Maintenance notes

- These tests are GPU-free and run in `just check`/`just test`; keep them
  passing when changing Gemma4 tool formatting, tokenizer splitting, or
  sampling stages.
- The Gemma4 template test intentionally asserts the canonical
  `<|"|>` quoting and tool block forms; if llama.cpp/Jinja canonical output
  changes, update the test and `docs/mac.md` together.
- Sampled speculative decoding acceptance relies on `probs_raw_ws` matching
  `sample_select`; if `sample_select` stage order changes, update
  `probs_raw_ws` and this test together.
