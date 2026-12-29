# Plan 002: Extract shared HTTP server helpers and return JSON errors

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git status --short -- qwen.blood gemma4.blood dflash.blood phase0_tests.blood docs/mac.md serve_common.blood`
> and `git diff --stat 9f0d37f..HEAD -- qwen.blood gemma4.blood dflash.blood phase0_tests.blood docs/mac.md`.
> The Mac engine files have uncommitted/untracked changes at planning time, so
> compare the "Current state" excerpts against the live working tree. On a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: MED
- **Depends on**: plans/001-context-bounds.md (the bounds guards should land
  first so malformed/over-long prompts are clean `std.Malformed` errors that
  this plan maps to HTTP 400)
- **Category**: bug (robustness) + tech-debt (layering/duplication)
- **Planned at**: commit `9f0d37f`, 2026-12-29 (dirty worktree)

## Why this matters

Both local OpenAI-compatible servers (`qwen serve`, `gemma4 serve`) currently
close the TCP connection with **no HTTP response** when request parsing,
tokenization, prompt validation, or generation fails with `std.Malformed`:
the accept loop catches the error and closes the fd. OpenAI clients see an
empty reply/connection reset instead of HTTP 400 JSON. Worse, streaming chat
sends `HTTP/1.1 200 OK` SSE headers **before** tokenizing/validating the
prompt, so an empty or too-long prompt produces a truncated `200` stream with
no error or `[DONE]`.

The generic HTTP/JSON/SSE/sampling-param helpers currently live in
`qwen.blood:2911-3141` and are called by `gemma4.blood` and `dflash.blood`
(`q_find_bytes`, `q_http_content_length`, `q_json_*`, `q_send_json`,
`q_gen_sample`, `GenSample`, `QGenText`, `sse_*`), so Gemma4/DFlash depend on
the Qwen engine file. The request read/parse loop is also copy-pasted three
times (`qwen.blood:3171-3210`, `gemma4.blood:2446-2484`, `2545-2583`). Moving
the generic helpers to one root-package file removes the Qwen dependency and
lets error handling be implemented once.

After this plan:

- `serve_common.blood` holds generic HTTP/JSON/SSE/sampling helpers and shared
  result types; `qwen.blood` and `gemma4.blood` both call it.
- Malformed requests, invalid JSON, empty prompts, context-overflow prompts,
  and pre-stream validation failures return `400 Bad Request` with a JSON
  `{"error":"..."}` body.
- Generation failures after SSE headers emit an SSE error event
  (`data: {"error":"..."}\n\n` followed by `data: [DONE]\n\n`) instead of a
  silent truncated stream.
- A single `http_read_request` replaces the three duplicated read/parse loops.

## Current state

Files in scope:

- `serve_common.blood` (new root-package file, `namespace phase0`)
- `qwen.blood` — currently defines generic helpers at `2911-3141` and
  `QGenText` at `2326-2331`; server at `3143-3270`.
- `gemma4.blood` — server at `2391-2686`.
- `dflash.blood` — uses `QGenText` (e.g. `705`, `865`) and `sse_emit_token`
  (`808`, `816`, `994`, `1001`, `1021`).
- `phase0_tests.blood` — add VM tests for the new pure HTTP helpers.
- `docs/mac.md` — document server error behavior.

Current excerpts:

- `qwen.blood:2326-2331`:
  ```blood
  pub struct QGenText {
      pub text: str,
      pub prompt_tokens: u64,
      pub generated_tokens: u64,
      pub stats: str,
  }
  ```
- `qwen.blood:2911-3141` contains generic helpers in this order:
  `q_find_bytes` (`2911`), `q_http_content_length` (`2929`), `q_json_u64`
  (`2959`), `q_json_str` (`2969`), `q_json_f64` (`2979`), `GenSample` (`2990`),
  `q_gen_sample` (`2998`), `q_sample_dense` (`3007`), `q_residual_sample`
  (`3027`), `q_sample_next` (`3061`), `q_json_bool` (`3065`), `sse_send`
  (`3075`), `sse_headers` (`3083`), `sse_role` (`3089`), `sse_finish` (`3096`),
  `sse_emit_token` (`3104`), `sse_emit_pending` (`3118`), `q_send_json`
  (`3132`). None are Qwen-specific.
- `qwen.blood:3132-3141`:
  ```blood
  pub fn q_send_json(fd: std.os.Fd, status: str, body: str) -> () needs { std.sys.Net } fails { std.sys.IoError } {
      let h = "HTTP/1.1 "
      h.push(status)
      h.push(" OK\r\nContent-Type: application/json\r\nContent-Length: ")
      ...
  }
  ```
  Note it always appends `" OK"` after the numeric status (so 404 is
  `HTTP/1.1 404 OK`).
- `qwen.blood:3143-3167` accept loop swallows errors:
  ```blood
  let ok = try {
      q_serve_conn(fd, mut e, st, max_ctx)?
      true
  } catch {
      std.sys.IoError { .. } => true,
      std.Malformed { .. } => true,
  }
  let _ = ok
  std.sys.Net.close_quiet(move fd)
  ```
- `gemma4.blood:2391-2443` has the same catch-and-close pattern for
  `g4_serve_conn` and `g4_serve_conn_spec`.
- Request read loop duplicated at `qwen.blood:3172-3208`,
  `gemma4.blood:2447-2483`, `gemma4.blood:2546-2582`:
  ```blood
  let rx = std.bytes.Bytes.new()
  let sep: [u8] = "\r\n\r\n"
  let header_end = 0xFFFF_FFFFu64
  let clen = 0u64
  let done = false
  while !done {
      let n = std.sys.Net.recv(fd, mut rx)?
      if n == 0u64 { break }
      if header_end == 0xFFFF_FFFFu64 {
          let pos = q_find_bytes(rx.view_of(), sep)
          if pos != 0xFFFF_FFFFu64 {
              header_end = pos + 4u64
              clen = q_http_content_length(rx.view_range(0u64, pos))
          }
      }
      if header_end != 0xFFFF_FFFFu64 && rx.len() >= header_end + clen {
          done = true
      }
  }
  if header_end == 0xFFFF_FFFFu64 || rx.len() < header_end + clen {
      fail std.Malformed { at: 52_201u64 }
  }
  ```
- Streaming sends headers before validation:
  - `qwen.blood:3227-3230`:
    ```blood
    if q_json_bool(root, "stream") {
        sse_headers(fd)?
        sse_role(fd, "qwen3.6-35b-a3b")?
        let (p_tok, g_tok) = qwen_stream_generate(mut e, st, text, n_gen, sp, fd, "qwen3.6-35b-a3b")?
    ```
    `qwen_stream_generate` tokenizes and checks `ids.len() == 0` at
    `qwen.blood:2684-2686`, after headers were sent.
  - `gemma4.blood:2499-2503`:
    ```blood
    if q_json_bool(root, "stream") {
        sse_headers(fd)?
        sse_role(fd, "gemma-4-26b-a4b")?
        let (p_tok, g_tok) = gemma4_stream_generate(mut e, st, text, n_gen, false, sp, fd, "gemma-4-26b-a4b")?
    ```
    `gemma4_stream_generate` tokenizes and checks `ids.len() == 0` / `N >=
    e.max_ctx` at `gemma4.blood:2316-2319`, after headers.
  - `gemma4.blood:2600-2608` spec chat tokenizes before `sse_headers` (good),
    but generation errors after headers still close silently.
- Invalid JSON sites: `qwen.blood:3216, 3241`; `gemma4.blood:2492, 2524,
  2594, 2648` all `fail std.Malformed`.
- Conventions: root-package files all declare `namespace phase0`; functions in
  a root file are visible from other root files without imports. Server code
  uses `std.sys.Net.send/recv/accept`, `std.bytes.Bytes`, `jstr` (from
  `jsonout.blood`) for JSON string escaping. Error handling style in
  `main.blood:454-468` uses `try { ... } catch { std.Malformed { at } => ... }`.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Build | `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` | `ok: built phase0.main -> /tmp/vein`, exit 0 |
| GPU-free gate | `just check` | exit 0, no new lint findings |
| VM tests | `just test` | all pass (new HTTP parser tests included) |
| Native tests | `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` | all pass |
| Models | `Q=$(ls ~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \| head -n 1)`; `G4=$(ls ~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf \| head -n 1)` | both exist on this Mac |

## Scope

**In scope** (the only files you should modify):
- `serve_common.blood` (create)
- `qwen.blood`
- `gemma4.blood`
- `phase0_tests.blood` (new VM tests for `http_parse_request` / error helpers)
- `docs/mac.md` (server error behavior)

**Out of scope** (do NOT touch):
- `dflash.blood` — moving `QGenText`/`sse_emit_token` to `serve_common.blood`
  keeps the same namespace/symbols, so `dflash.blood` should need no edits. If
  you find a duplicate definition in `dflash.blood`, STOP and report.
- Engine bounds guards (plan 001) — do not duplicate them here.
- `gemma4.blood` prompt prefill perf (plan 004).
- `shaders/mac/*.metal`, `shared/*`, Vulkan/gufo_host files.
- Streaming for `/completion` routes (documented as non-streaming); do not add
  new endpoints or auth/CORS.

## Git workflow

- Branch: `advisor/002-http-server-errors`.
- Do not commit, push, or open a PR unless the operator explicitly instructed
  it. If commits are authorized, match `git log --oneline -5` style, e.g.
  `serve: return JSON errors for malformed requests`.

## Steps

### Step 1: Move generic helpers/types into `serve_common.blood`

Create `serve_common.blood` with:

```blood
/// Shared OpenAI-compatible HTTP/SSE/JSON helpers for the local Mac servers.
namespace phase0
```

Move these definitions verbatim from `qwen.blood` (keeping the same names so
all existing call sites resolve without edits):

- `QGenText` (`qwen.blood:2326-2331`)
- `q_find_bytes` (`2911-2927`)
- `q_http_content_length` (`2929-2957`)
- `q_json_u64` (`2959-2967`), `q_json_str` (`2969-2977`), `q_json_f64`
  (`2979-2987`)
- `GenSample` (`2990-2996`), `q_gen_sample` (`2998-3005`)
- `q_sample_dense` (`3007-3025`), `q_residual_sample` (`3027-3059`),
  `q_sample_next` (`3061-3063`)
- `q_json_bool` (`3065-3073`)
- `sse_send` (`3075-3081`), `sse_headers` (`3083-3087`), `sse_role`
  (`3089-3094`), `sse_finish` (`3096-3102`), `sse_emit_token` (`3104-3116`),
  `sse_emit_pending` (`3118-3130`)
- `q_send_json` (`3132-3141`)

Delete those definitions from `qwen.blood`. Do not leave duplicate definitions
in `qwen.blood` (Blood will refuse or report ambiguous definitions). Keep
`qwen_serve`/`q_serve_conn` and all Qwen-specific code in `qwen.blood`.

**Verify**: `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` → `ok: built phase0.main -> /tmp/vein`. Then `grep -n "pub struct QGenText\|pub struct GenSample\|pub fn q_send_json" qwen.blood serve_common.blood` → matches only in `serve_common.blood`.

### Step 2: Add pure request parsing and response/error helpers

In `serve_common.blood`, add:

```blood
pub struct HttpRequest {
    pub method: str,
    pub path: str,
    pub body: Vec<u8>,
}

/// Parse one complete HTTP/1.1 request from `raw`. Fails with `std.Malformed`
/// when the header terminator or declared body is missing.
pub fn http_parse_request(raw: [u8]) -> HttpRequest fails { std.Malformed } {
    // find "\r\n\r\n"; parse request line "METHOD SP PATH SP VERSION";
    // clen = q_http_content_length(header without terminator);
    // require raw.len() >= header_end + clen;
    // copy body raw[header_end..header_end+clen] into Vec<u8>.
}

/// Read one request from `fd` until header terminator + Content-Length bytes.
pub fn http_read_request(fd: std.os.Fd) -> HttpRequest needs { std.sys.Net } fails { std.Malformed, std.sys.IoError } {
    // Move the existing recv loop from q_serve_conn/g4_serve_conn into here,
    // then return http_parse_request(rx.view_of())?
}

/// Map numeric status to a proper HTTP reason phrase.
pub fn http_reason(status: str) -> str {
    // "200" -> "OK", "400" -> "Bad Request", "404" -> "Not Found",
    // "500" -> "Internal Server Error", otherwise "".
}

/// Send a JSON error body with the given numeric status (e.g. "400").
pub fn http_send_error(fd: std.os.Fd, status: str, message: str) -> () needs { std.sys.Net } fails { std.sys.IoError } {
    // body = "{\"error\":" + jstr(message) + "}"
    // reuse the same header format as q_send_json but use http_reason(status)
}

/// SSE error event for failures after SSE headers were already sent.
pub fn sse_error(fd: std.os.Fd, message: str) -> () needs { std.sys.Net } fails { std.sys.IoError } {
    // sse_send(fd, "{\"error\":" + jstr(message) + "}")? then sse_send(fd, "[DONE]")?
}
```

Also update `q_send_json` to use `http_reason(status)` instead of always
`" OK"` (so 404 becomes `HTTP/1.1 404 Not Found`). Keep the same
`Content-Type`, `Content-Length`, `Connection: close` headers.

Notes:
- `http_parse_request` should accept header names case-insensitively (reuse
  `q_http_content_length`) and handle missing `Content-Length` as `clen = 0`.
- Do not add a body-size limit in this plan (loopback-only server, documented
  in `plans/README.md` rejected findings); keep behavior otherwise identical.
- `http_parse_request` must not return a body slice referencing `raw`; copy
  into `Vec<u8>` so `http_read_request` can drop its `Bytes` buffer.

**Verify**: build succeeds. Then add VM tests (Step 6) or run existing tests:
`just test` → all pass.

### Step 3: Use `http_read_request` in all three server handlers

In `qwen.blood:3171` `q_serve_conn`, `gemma4.blood:2446` `g4_serve_conn`, and
`gemma4.blood:2545` `g4_serve_conn_spec`, replace the 40-line `rx`/`header_end`/
`clen`/`body` block with:

```blood
let req = http_read_request(fd)?
let m_str = req.method
let p_str = req.path
let body = req.body
```

(Use `body[..]` where `[u8]` is required by `chat_qwen4_json` /
`chat_gemma4_json` / `std.json.Value.parse_bytes`; keep variable names minimal
and compile.)

**Verify**: build succeeds; run a quick live health check (if models exist):
```sh
Q=$(ls ~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf | head -n 1)
/tmp/vein qwen serve "$Q" 18765 1024 shaders/mac/qwen.metal >/tmp/qserve.out 2>&1 &
QPID=$!
for i in $(seq 1 60); do curl -sf http://127.0.0.1:18765/health >/dev/null && break; sleep 1; done
curl -s http://127.0.0.1:18765/health; echo
kill $QPID; wait $QPID 2>/dev/null || true
```
Expected: `{"status":"ok"}`.

### Step 4: Return HTTP 400/500 instead of closing silently

Restructure the three handlers so errors are caught at the request boundary:

1. In each `*_serve_conn`, wrap `http_read_request` so a malformed request gets
   a response:
   ```blood
   let req = try {
       http_read_request(fd)?
   } catch {
       std.Malformed { .. } => {
           http_send_error(fd, "400", "malformed HTTP request")?
           return ()
       },
       std.sys.IoError { .. } => return (),
   }
   ```
   (Adjust the `try` expression/catch syntax to match Blood; see
   `main.blood:454-468` for the accepted pattern.)
2. Split the routing body of each handler into a helper
   `priv fn q_handle_request(fd, mut e, st, req: HttpRequest, mut headers_sent: bool) -> ()`
   (and `g4_handle_request`, `g4_handle_request_spec`), or keep it inline inside
   a `try { ... } catch { ... }` block. The key contract:
   - Maintain `let headers_sent = false` (mutable by assignment in Blood).
   - Immediately after every successful `sse_headers(fd)?`, set
     `headers_sent = true`.
   - On `std.Malformed { at }`:
     - if `!headers_sent`: `http_send_error(fd, "400", "invalid request")?`
     - else: `sse_error(fd, "generation failed")?`
   - On `std.sys.IoError { .. }`: return without trying to write (client
     disconnected).
   - Do not send a second response after `q_send_json` succeeded; only wrap
     code up to the first response/return.
3. Ensure invalid JSON (`parse_bytes` catch), `chat_qwen4_json` /
   `chat_gemma4_json` failures, empty prompt, and context-overflow failures all
   raise `std.Malformed` inside the wrapped region so they map to 400. (Plan 001
   adds the context guards; if they are not yet present, still map whatever
   `std.Malformed` occurs.)
4. Validate before sending SSE headers:
   - Qwen chat streaming (`qwen.blood:3226-3231`): before `sse_headers(fd)?`,
     tokenize the rendered `text` and check `ids.len() == 0 || ids.len() >= e.max_ctx`
     (using `lbt.tokenize_text(st, text[..], false, true)?`), failing with
     `std.Malformed` if invalid. Then send headers and call
     `qwen_stream_generate` (it tokenizes again; acceptable).
   - Gemma4 chat streaming (`gemma4.blood:2498-2503`): before `sse_headers(fd)?`,
     tokenize with `lbt.tokenize_text(st, text[..], false, true)?` (chat passes
     `add_special=false`) and check `ids.len() == 0 || ids.len() >= e.max_ctx`.
   - Gemma4 spec chat (`gemma4.blood:2600-2608`) already tokenizes before
     headers; ensure its empty check stays before headers (plan 001 adds the
     upper-bound check).
   - Completion routes are non-streaming; errors after parsing are mapped to
     400/500 by the same wrapper.
5. Check `/v1/models` and `/health` still return 200; unknown paths return 404
   with a JSON error body (now with `404 Not Found` reason phrase).

**Verify**: build; run the curl matrix in Step 5.

### Step 5: Live error-response verification

Start a resident Qwen server on port 18765 (same start/wait/kill pattern as
Step 3) and run:

```sh
# 1. malformed JSON -> 400 + JSON error, not empty reply
curl -s -o /tmp/e_bad.json -w '%{http_code}\n' -X POST http://127.0.0.1:18765/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{bad'
cat /tmp/e_bad.json; echo

# 2. missing messages / invalid request -> 400
curl -s -o /tmp/e_empty.json -w '%{http_code}\n' -X POST http://127.0.0.1:18765/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{}'
cat /tmp/e_empty.json; echo

# 3. streaming with an invalid/empty prompt -> 400, NOT 200 SSE headers
curl -s -o /tmp/e_stream.txt -w '%{http_code}\n' -X POST http://127.0.0.1:18765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":""}],"stream":true}'
head -c 200 /tmp/e_stream.txt; echo

# 4. valid non-streaming request still 200 and has content
curl -s -o /tmp/ok.json -w '%{http_code}\n' -X POST http://127.0.0.1:18765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":8}'
cat /tmp/ok.json; echo

# 5. unknown path -> 404 with JSON error
curl -s -o /tmp/e_404.json -w '%{http_code}\n' http://127.0.0.1:18765/nope
cat /tmp/e_404.json; echo
```

Expected: status lines `400`, `400`, `400`, `200`, `404`; each error body is
valid JSON containing `"error"`; `/tmp/e_stream.txt` is a JSON error body, not
SSE chunks. Then repeat the same matrix for `gemma4 serve` (port 18766) and,
if the draft model is present, `gemma4 serve ... draft_path` (spec server,
port 18767). Kill each server and wait for exit.

**Verify**: all status codes and bodies match the expectations above.

### Step 6: Add VM tests for HTTP parsing/error helpers

In `phase0_tests.blood`, add a `test "HTTP request parsing and error helpers"`:

- `http_parse_request` on a valid POST:
  ```blood
  let raw = std.bytes.of_str("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello")
  let req = http_parse_request(raw[..])?
  assert req.method == "POST"
  assert req.path == "/v1/chat/completions"
  assert req.body.len() == 5u64
  assert std.bytes.to_str(req.body[..])? == "hello"
  ```
- Header case/whitespace: `content-length:   7` parses length 7.
- Missing `Content-Length`: body is empty and valid (`body.len() == 0`).
- Truncated body (`Content-Length: 5` with only `he`) fails with
  `std.Malformed`; missing `\r\n\r\n` fails with `std.Malformed`.
- `q_http_content_length` on mixed-case headers, tabs/spaces, and absent header
  (returns 0).
- `http_reason("200") == "OK"`, `http_reason("400") == "Bad Request"`,
  `http_reason("404") == "Not Found"`, `http_reason("500") == "Internal Server Error"`.
- `q_gen_sample` defaults (`temperature == 0.0f32`, `top_k == 40i32`,
  `top_p == 0.95f32`, `min_p == 0.0f32`, `seed == 0xBEEFu32`) and overrides
  from JSON (`temperature`, `top_k`, `top_p`, `min_p`, `seed`).

Use existing test style from `phase0_tests.blood:704-739` (JSON parse via
`std.json.Value.parse_bytes(...)`; `std.bytes.of_str(...)`). Match existing
test naming and `provide { ... }` only when native allocators are needed (this
test is pure VM; no `provide` needed).

**Verify**: `just check && just test` → all pass, new test present.

### Step 7: Update docs

In `docs/mac.md` server sections (Qwen and Gemma4), add one concise paragraph:
malformed JSON, empty prompts, and context-overflow prompts return HTTP 400
with `{"error": ...}`; generation failures return 500; streaming failures after
headers emit an SSE error event and `[DONE]`; unknown paths return 404.

**Verify**: `git diff --check` exits 0.

## Test plan

- New VM test in `phase0_tests.blood` covering `http_parse_request`,
  `q_http_content_length`, `http_reason`, `q_gen_sample` defaults/overrides, and
  malformed/truncated request failures.
- Live curl matrix in Step 5 for Qwen, Gemma4 plain, and Gemma4 DFlash server
  (greedy + streaming error cases, valid request, 404).
- Existing tests (`just test`, native tests) remain green; valid server
  responses/streaming parity must still match CLI output (check one chat
  response per server).

## Done criteria

ALL must hold:

- [ ] `PATH="$HOME/.blood/bin:$PATH" blood build phase0.main -o /tmp/vein` exits 0
- [ ] `just check` exits 0 (no new lint warnings/errors)
- [ ] `just test` exits 0; new HTTP helper test exists and passes
- [ ] `PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native` exits 0
- [ ] `serve_common.blood` exists and contains `QGenText`, `GenSample`, `q_send_json`, `sse_headers`; `qwen.blood` has no duplicate definitions (`grep -n "pub struct QGenText\|pub struct GenSample\|pub fn q_send_json" qwen.blood` returns nothing)
- [ ] `grep -n "http_read_request" qwen.blood gemma4.blood` finds one call in each of `q_serve_conn`, `g4_serve_conn`, `g4_serve_conn_spec`
- [ ] Step 5 curl matrix returns `400,400,400,200,404` with JSON error bodies; streaming invalid prompt does not return 200 SSE headers
- [ ] Valid chat/completion output still matches CLI output for both models
- [ ] No files outside the in-scope list are modified (`git status --short`)
- [ ] `plans/README.md` status row updated

## STOP conditions

Stop and report back (do not improvise) if:

- The code at the locations in "Current state" doesn't match the excerpts
  (working tree drifted).
- Moving a helper to `serve_common.blood` causes duplicate-definition or
  unresolved-symbol build errors that are not fixed by deleting the old
  definition in `qwen.blood`.
- A step's verification fails twice after a reasonable fix attempt.
- The fix appears to require touching an out-of-scope file (e.g. `dflash.blood`
  or `shared/*`).
- The live server cannot start for a reason unrelated to the request under
  test (model missing, port already in use, GPU load failure) — report the
  prerequisite instead of skipping the check or changing ports randomly.

## Maintenance notes

- All server response framing and error JSON now live in `serve_common.blood`;
  new endpoints should use `http_send_error` / `sse_error` rather than closing
  the fd.
- `http_parse_request` copies the body into a `Vec<u8>`; if large request
  bodies become a concern, add a limit in one place (`http_read_request`)
  rather than per handler.
- `q_*` names were kept during the move to avoid touching every call site;
  a later cleanup can rename them to neutral `http_*` / `json_*` / `gen_*`
  names if desired.
- Streaming `/completion` routes remain non-streaming; if added later, they
  must follow the same validate-before-SSE-headers rule.
