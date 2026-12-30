# Plan 006: 100-item safe improvement plan

> **Executor instructions**: Work in batches of 10 in a fresh worktree/branch from `a85e728` (or current HEAD if it contains that commit). Read the batch items first, implement them together, run `blood check`, `blood test --engine vm --skip-tag native`, and `just check`, then commit that batch locally. Do not push. If an item fails verification, stop that batch and report the failing item instead of improvising or weakening a test.
>
> **Drift check (run first)**: `git status --short` and `git diff --stat a85e728..HEAD`. The shared worktree may contain parallel kernel/tokenizer work; do not include unrelated paths in your batch commits. Never revert or commit another agent's dirty files.

## Status

- **Priority**: P1/P2 mix
- **Effort**: 10 batches of S-sized items
- **Risk**: LOW per item; MEDIUM for live-disconnect items (gated on hardware availability)
- **Planned at**: commit `a85e728` (2026-12-29)
- **Verification per batch**: `blood check`; `blood test --engine vm --skip-tag native`; `just check`; `git diff --check`; live protocol suite only where marked.

## Why this matters

The recent server parity work added Anthropic/OpenAI endpoints, streaming, access hardening, CORS, stop sequences, and Mac endpoints. The remaining low-risk improvements are mostly protocol edge cases, parser bounds, missing regression coverage, CLI diagnostics, tooling tests, and documentation consistency. This plan deliberately keeps every item independently verifiable on the CPU/VM path; items needing a live Mac/GPU are called out and may be deferred rather than landed untested.

## Execution batches

### Batch 1 — Mac HTTP request parsing and limits

1. Add explicit `Q_HTTP_MAX_HEAD` (64 KiB), `Q_HTTP_MAX_BODY` (4 MiB), and `Q_HTTP_MAX_HEADERS` (256) limits to `serve_common.blood` and enforce them in `http_parse_request`/`http_read_request`. — *Files/verification*: `serve_common.blood`; VM tests in `serve_common.blood`.
2. Replace `q_http_content_length` with a strict parser that rejects duplicate/conflicting, non-numeric, negative, and overflowing `Content-Length` values. — *Files/verification*: `serve_common.blood`; VM parser tests.
3. Reject control bytes in the request line and headers, and reject empty or overlong methods/paths with distinct malformed codes. — *Files/verification*: `serve_common.blood`; VM parser tests.
4. Validate the HTTP method token (uppercase ASCII letters only) and require an absolute path beginning with `/`; document the accepted subset. — *Files/verification*: `serve_common.blood`; VM parser tests.
5. Count request headers in `http_parse_request` and fail cleanly when the 256-header cap is exceeded. — *Files/verification*: `serve_common.blood`; VM parser tests.
6. Enforce the body cap while reading `http_read_request` so oversized bodies fail before allocating the full buffer; add a test with a declared length above the cap. — *Files/verification*: `serve_common.blood`; VM tests.
7. Add a shared `http_malformed_status_message` mapping for parser codes `53_001`–`53_010` so Mac servers return specific JSON 400 messages instead of generic `invalid request`. — *Files/verification*: `serve_common.blood`, `qwen.blood`, `gemma4.blood`; VM tests.
8. Add split-read parser tests: header terminator split across chunks, body split across chunks, and both present in one chunk. — *Files/verification*: `serve_common.blood`; VM tests.
9. Reject `Transfer-Encoding` requests explicitly (unsupported) instead of treating them as zero-length bodies. — *Files/verification*: `serve_common.blood`; VM parser tests.
10. Add `Host` header port validation tests for valid, empty, non-numeric, and out-of-range ports while keeping loopback-only acceptance. — *Files/verification*: `serve_common.blood`; VM tests.

### Batch 2 — Mac server protocol and compatibility endpoints

11. Return `405 Method Not Allowed` with an `Allow` header for known routes called with the wrong method instead of falling through to 404. — *Files/verification*: `serve_common.blood`, `qwen.blood`, `gemma4.blood`; VM + protocol tests.
12. Add `HEAD` support for `/health`, `/v1/models`, and `/props` (headers only) with tests for body absence and matching `Content-Length`. — *Files/verification*: `serve_common.blood`, `qwen.blood`, `gemma4.blood`; VM tests.
13. Add `created` and consistent `owned_by` fields to Mac `/v1/models` entries and document the response shape. — *Files/verification*: `qwen.blood`, `gemma4.blood`, `docs/mac.md`; protocol tests.
14. Add optional `add_special` and `parse_special` booleans to Mac `POST /tokenize`, defaulting to current behavior, with tests for each combination. — *Files/verification*: `serve_common.blood`, `qwen.blood`, `gemma4.blood`; VM tests.
15. Return structured JSON errors for `/tokenize` missing/non-string `content` and malformed bodies; keep `{"tokens":[]}` for empty content. — *Files/verification*: `qwen.blood`, `gemma4.blood`; protocol tests.
16. Add tests that `/props` reports the runtime `n_ctx`, `total_slots=1`, and the model chat template verbatim for both Mac servers. — *Files/verification*: `serve_common.blood`, `docs/mac.md`; VM tests.
17. Extend CORS preflight tests to cover `/props`, `/slots`, and `/tokenize` with requested custom headers and reject non-printable requested headers. — *Files/verification*: `serve_common.blood`; VM tests.
18. Add Content-Type acceptance tests for `application/json`, `application/json; charset=utf-8`, uppercase media types, and rejection of `application/json-patch+json` on all Mac POST routes. — *Files/verification*: `serve_common.blood`; VM tests.
19. Add `Cache-Control: no-store` to Mac JSON API responses (not static files) and update response-head assertions. — *Files/verification*: `serve_common.blood`; VM tests.
20. Add request-id echo/response header tests using an existing or new `X-Request-Id` sanitization helper; reject control bytes and cap length. — *Files/verification*: `serve_common.blood`; VM tests.

### Batch 3 — Anthropic and OpenAI protocol edge cases

21. Add strict validation for Anthropic `tool_choice` values (`auto`, `any`, `tool`, `none`) and reject unknown types/shapes with a 400 error envelope. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
22. Add Anthropic content-block validation tests for unknown block types, non-object blocks, and missing required `tool_use`/`tool_result` fields. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
23. Add tests proving multiple system text blocks preserve order and newline separation, including `cache_control` fields being ignored safely. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
24. Add tests for `redacted_thinking` blocks being dropped without corrupting surrounding assistant text/tool calls. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
25. Add tests for empty `stop_sequences`, a single empty string, duplicate stops, and earliest-match ordering across Qwen and Gemma4 helpers. — *Files/verification*: `qwen.blood`, `serve_common.blood`, `gemma4.blood`; VM tests.
26. Add tests for `thinking` enabled/disabled and `output_config.effort` aliases (`low`, `medium`, `high`, `max`, unknown) mapping to Qwen template fields. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
27. Add a VM test that Anthropic `count_tokens` equals the token count of the rendered Qwen/Gemma4 prompt including system and tools. — *Files/verification*: `qwen.blood`, `gemma4.blood`, `phase0_tests.blood`.
28. Add OpenAI streaming tests for multiple tool calls, adjacent tool blocks, and a malformed/truncated trailing tool block. — *Files/verification*: `qwen.blood`, `serve_common.blood`; VM tests.
29. Add stop-sequence streaming tests for UTF-8 splits, stop sequences split across token pieces, and stop sequences spanning tool-call holdback. — *Files/verification*: `qwen.blood`, `serve_common.blood`; VM tests.
30. Add Anthropic SSE ordering tests: `message_start`, block start/delta/stop, `tool_use` `input_json_delta`, `message_delta`, `message_stop`, and usage totals. — *Files/verification*: `serve_common.blood`, `qwen.blood`; VM tests.

### Batch 4 — Shared chat-template and tool-parser coverage

31. Add VM tests for malformed Anthropic request objects: missing/non-list messages, bad roles, non-object content, and invalid tool declarations. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
32. Add tests for multiple `tool_result` blocks in one user turn preserving result ordering and `tool_call_id` mapping. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
33. Add JSON-escaping tests for quotes, backslashes, newlines, tabs, and non-ASCII text in system/message/tool fields for both Qwen and Gemma4 templates. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
34. Add tests for empty messages/content arrays and system-only requests, documenting the expected malformed/valid outcomes. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
35. Add tests for `chat_template_kwargs` precedence versus top-level `enable_thinking`/`reasoning_effort` fields. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
36. Add Gemma4 template tests for tool declarations, assistant tool calls, tool responses, and multiple calls in one turn. — *Files/verification*: `shared/chat_template.blood`, `phase0_tests.blood`.
37. Add Gemma4 tool-call parser tests for empty argument objects, nested arrays/objects, quoted keys, booleans/null/numbers, and malformed trailing input. — *Files/verification*: `serve_common.blood`; VM tests.
38. Add Qwen tool-call parser tests for multiple/adjacent blocks, malformed tags, empty function names, and JSON-valued arguments. — *Files/verification*: `gufo_host/host/serve.blood`, `qwen.blood`; VM tests.
39. Add `sr_split_think` tests for no marker, open `<think>` with no close, marker at start/end, and trailing newline trimming. — *Files/verification*: `gufo_host/host/serve.blood`; VM tests.
40. Add round-trip tests for `g4_fmt_tool_call` and `q_g4_parse_tool_calls` over sorted/nested schemas and Unicode values. — *Files/verification*: `shared/chat_template.blood`, `serve_common.blood`; VM tests.

### Batch 5 — Tokenizer and GGUF parser hardening

41. Add tokenizer tests for empty input and each `add_special`/`parse_special` flag combination. — *Files/verification*: `shared/tokenizer.blood`, `phase0_tests.blood`.
42. Add tests comparing the special-token bitmap path with the linear fallback on repeated, adjacent, and overlapping special tokens. — *Files/verification*: `shared/tokenizer.blood`, `phase0_tests.blood`.
43. Add tokenizer tests for invalid UTF-8 byte fallback and token-piece boundary handling. — *Files/verification*: `shared/tokenizer.blood`, `phase0_tests.blood`.
44. Add tests for `tokenizer_chat_template_file` on missing metadata, empty template, and valid GGUF metadata. — *Files/verification*: `shared/tokenizer_gguf.blood`, `phase0_tests.blood`.
45. Add GGUF parser tests for truncated headers/metadata, duplicate keys, huge counts, and invalid value types. — *Files/verification*: `shared/gguf.blood`, `phase0_tests.blood`.
46. Add explicit bounds checks to GGUF string/array readers so oversized declared lengths fail with `std.Malformed` instead of allocating. — *Files/verification*: `shared/gguf.blood`, `phase0_tests.blood`.
47. Add Gemma4 tokenizer tests for BOS/EOS handling, special tokens, and detokenization round-trips. — *Files/verification*: `shared/tokenizer.blood`, `phase0_tests.blood`.
48. Add tokenizer tests for unknown/out-of-range token IDs in detokenization and chat-piece helpers. — *Files/verification*: `shared/tokenizer.blood`, `phase0_tests.blood`.
49. Add detokenize tests for input byte lengths that are not multiples of four and for empty input. — *Files/verification*: `shared/tokenizer.blood`, `phase0_tests.blood`.
50. Add tokenizer cleanup tests for partial creation failure and repeated open/close cycles (VM-level where allocator hooks allow). — *Files/verification*: `shared/tokenizer.blood`, `phase0_tests.blood`.

### Batch 6 — Pure helper, sampler, log, and argument edge cases

51. Add `malformed_message` tests for every currently mapped code plus boundary values around each range. — *Files/verification*: `shared/args.blood`, `phase0_tests.blood`.
52. Add sampler tests for empty/one-token logits, `top_k=0`, `top_k>vocab`, `top_p=0/1`, `min_p`, temperature 0, and non-finite values. — *Files/verification*: `shared/sampler_llama.blood`, `phase0_tests.blood`.
53. Add penalty-application tests for `last_n=0`, negative `last_n`, short sequences, and repeated-token counts. — *Files/verification*: `gufo_host/host/serve.blood`, `shared/sampler_llama.blood`; VM tests.
54. Add JSON-escaping tests for control characters, quotes, backslashes, and Unicode round-trips. — *Files/verification*: `shared/jsonout.blood`, `shared/chat_template.blood`, `phase0_tests.blood`.
55. Add log-parser tests for empty input, CRLF endings, negative/overflow numbers, and duplicate op rows. — *Files/verification*: `logs.blood`, `shared/args.blood`, `phase0_tests.blood`.
56. Add argument-helper tests for absent values, index bounds, negative input, overflow, and whitespace-only numeric strings. — *Files/verification*: `shared/args.blood`, `phase0_tests.blood`.
57. Add float/timing helper tests for zero, tiny, large, and negative values in Neumaier/ms/rate formatting. — *Files/verification*: `gufo_host/host/serve.blood`, `serve_common.blood`; VM tests.
58. Add q4k/q8 dequantization tests for length mismatches, zero blocks, and tail-byte handling. — *Files/verification*: `shared/q4k.blood`, `phase0_tests.blood`.
59. Add `prefill_passes` tests at large boundaries (8192, 16384, 32768, 65536) and verify every segment is 4-aligned and capped. — *Files/verification*: `main.blood`, `phase0_tests.blood`.
60. Add `need`/`merge_geometry` tests for zero/partial metadata, NaN/Inf-free values, and missing optional fields. — *Files/verification*: `shared/gguf.blood`, `phase0_tests.blood`.

### Batch 7 — CLI and entry-point UX

61. Add a shared usage/help helper for root and host CLIs and cover `--help`/`-h` exit behavior in a shell test. — *Files/verification*: `main.blood`, `gufo_host/host/host.blood`, `tools/test_tools.py`.
62. Route every numeric CLI argument through `arg_u64`/`arg_u16` and test bad/overflow/missing values produce the mapped message. — *Files/verification*: `main.blood`, `gufo_host/host/host.blood`, `phase0_tests.blood`.
63. Add tests that unknown subcommands print a concise usage line and return a non-zero exit code. — *Files/verification*: `main.blood`, `gufo_host/host/host.blood`, `tools/test_tools.py`.
64. Add a host CLI check for missing/non-directory model shard paths with a clear error before loading kernels. — *Files/verification*: `gufo_host/host/host.blood`, `tools/test_tools.py`.
65. Add CLI tests for missing model files in `qwen`/`gemma4` serve/chat commands with non-zero exits and no panic. — *Files/verification*: `main.blood`, `qwen.blood`, `gemma4.blood`, `tools/test_tools.py`.
66. Add consistent error prefixes (`vein:` / `blood-host:`) to every CLI error path and test them. — *Files/verification*: `main.blood`, `gufo_host/host/host.blood`, `tools/test_tools.py`.
67. Add `--version` output to root and host CLIs, sourced from package metadata, with a smoke test. — *Files/verification*: `main.blood`, `gufo_host/host/host.blood`, `tools/test_tools.py`.
68. Document all CLI commands, defaults, and argument ranges in one table and add a docs/CLI consistency test script. — *Files/verification*: `README.md`, `gufo_host/README.md`, `tools/test_tools.py`.
69. Add shell-level smoke tests for `just` recipes that do not need GPU (`check`/`test`/`py_compile`/`bash -n`). — *Files/verification*: `justfile`, `tools/test_tools.py`.
70. Add CLI exit-code tests for malformed HTTP/config paths and ensure no stack traces leak to stdout. — *Files/verification*: `main.blood`, `gufo_host/host/host.blood`, `tools/test_tools.py`.

### Batch 8 — Python tools and build-script safety

71. Add unit tests for `tools/common.py` quiet-window parsing, process filtering, and malformed lines. — *Files/verification*: `tools/test_tools.py`.
72. Add unit tests for `tools/gpuclients.py` parse/error paths using synthetic subprocess outputs. — *Files/verification*: `tools/test_tools.py`.
73. Add unit tests for `tools/server_protocol_test.py` request builders and SSE parsers without starting a server. — *Files/verification*: `tools/test_tools.py`.
74. Add unit tests for `tools/scoreboard.py` CSV parsing, empty/missing columns, and numeric formatting. — *Files/verification*: `tools/test_tools.py`.
75. Add argument-validation tests for `tools/burst_prefill.py` and `tools/llama_dump.cpp` command construction where pure. — *Files/verification*: `tools/test_tools.py`.
76. Add `py_compile` coverage for every Python file in `tools/` and `hub/*/tests` via the existing `just check` recipe, with a test asserting the list. — *Files/verification*: `justfile`, `tools/test_tools.py`.
77. Add `bash -n` coverage for every tracked shell script, including `pull-all.sh` outside the repo if present, with a test. — *Files/verification*: `justfile`, `tools/test_tools.py`.
78. Harden `gufo_host/build.sh` and `shaders/build.sh` quoting for paths with spaces and add a dry-run/syntax test. — *Files/verification*: `gufo_host/build.sh`, `shaders/build.sh`, `tools/test_tools.py`.
79. Add idempotence checks for generated-file scripts (`blood_gpu/build.sh` manifest) that run without GPU. — *Files/verification*: `blood_gpu/build.sh`, `tools/test_tools.py`.
80. Add a `just check` assertion that no tracked file contains conflict markers or trailing whitespace in changed docs/scripts. — *Files/verification*: `justfile`, `tools/test_tools.py`.

### Batch 9 — Documentation and repository consistency

81. Refresh the README file map for `serve_common.blood`, `plans/`, `improvement_tests.blood`, `docs/nanoattention-muse-glimmer.md`, and hub directories. — *Files/verification*: `README.md`.
82. Update BACKLOG item 12/13 to mark Anthropic API, access hardening, CORS, Mac parity, and `/props` work done; keep shared-prefix and disk cache open. — *Files/verification*: `BACKLOG.md`.
83. Document Linux `/props`, `/slots`, and `/tokenize` examples and error shapes in `gufo_host/README.md`. — *Files/verification*: `gufo_host/README.md`.
84. Document Anthropic `/v1/messages` examples (text, tools, streaming, count_tokens) in `gufo_host/README.md` and `docs/mac.md`. — *Files/verification*: `gufo_host/README.md`, `docs/mac.md`.
85. Document the exact loopback Host/Origin/Content-Type and CORS policy in one canonical place and link it from both server docs. — *Files/verification*: `docs/mac.md`, `gufo_host/README.md`, `README.md`.
86. Add a root LICENSE reference and third-party/peer-license caveat note without changing licensing decisions. — *Files/verification*: `README.md`, `LICENSE`.
87. Update `plans/README.md` with plan 006 status and current commit; remove stale planning-time notes. — *Files/verification*: `plans/README.md`.
88. Add a short `docs/server-api.md` endpoint matrix covering Linux ROCm and Mac Qwen/Gemma4 capabilities. — *Files/verification*: `docs/server-api.md`, `README.md`.
89. Add doc tests/checks that every documented endpoint exists in source and every source route is documented. — *Files/verification*: `tools/test_tools.py`, `docs/server-api.md`.
90. Update `hub/` README/CARD cross-links and license/publish-status wording to match the current repo state without uploading anything. — *Files/verification*: `hub/vein-gdn-rocm/README.md`, `hub/vein-gdn-rocm/CARD.md`, `docs/hf-kernel-hub.md`.

### Batch 10 — Small runtime quality improvements

91. Add a consistent JSON error body helper for Linux and Mac 4xx/5xx responses and test every status text mapping. — *Files/verification*: `gufo_host/host/serve.blood`, `serve_common.blood`; VM tests.
92. Add response-header tests for `Content-Type`, `Content-Length`, `Connection`, `Vary`, and CORS on every JSON/SSE route. — *Files/verification*: `gufo_host/host/serve.blood`, `serve_common.blood`; VM tests.
93. Add `HEAD`/`OPTIONS` handling tests for Linux `/health`, `/v1/models`, `/props`, `/slots`, and `/tokenize`. — *Files/verification*: `gufo_host/host/serve_multi.blood`, `tools/server_protocol_test.py`.
94. Add graceful handling for client disconnect during non-streaming and streaming responses in Mac and Linux servers, with no leaked slot/socket state. — *Files/verification*: `qwen.blood`, `gemma4.blood`, `gufo_host/host/serve_multi.blood`; live tests when available.
95. Add a small `X-Request-Id` helper shared by Linux and Mac servers, with sanitization and response echo tests. — *Files/verification*: `gufo_host/host/serve.blood`, `serve_common.blood`; VM tests.
96. Add `Cache-Control: no-store` to API JSON/SSE responses and tests that static files remain cacheable. — *Files/verification*: `gufo_host/host/serve.blood`, `serve_common.blood`; VM tests.
97. Add a shared `sse_headers`/`sse_finish` consistency test for OpenAI chat/completions and Anthropic streams across Linux and Mac. — *Files/verification*: `gufo_host/host/serve.blood`, `serve_common.blood`; VM tests.
98. Add unit tests for the Mac `q_props`/`q_tokenize_body` helpers and ensure JSON validity via `std.json` round-trip. — *Files/verification*: `serve_common.blood`; VM tests.
99. Add unit tests for `http_access_refusal` and preflight header sanitization on both Linux and Mac paths. — *Files/verification*: `gufo_host/host/serve.blood`, `serve_common.blood`; VM tests.
100. Add a `just ci-fast` or documented check subset for pure VM/Python work and verify it matches `just check` on a clean tree. — *Files/verification*: `justfile`, `tools/test_tools.py`.

## STOP conditions

- A batch changes behavior not described by its item or breaks an existing test/protocol expectation.
- A fix requires live Mac/GPU verification and the hardware is unavailable; defer that item rather than claiming it passed.
- A parallel agent has modified the same file in the shared worktree; move to a fresh worktree and re-read the current file before editing.
- Any change would require a license, release, or external publishing decision.
