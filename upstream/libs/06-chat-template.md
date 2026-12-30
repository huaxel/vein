# [pkg] Pure Qwen4/Gemma4 chat-template and Anthropic-to-OpenAI request renderer

**Problem**

OpenAI-style chat requests, tool declarations/calls, thinking/reasoning-effort options, and Anthropic Messages requests are rendered into llama.cpp-compatible prompts with subtle validation, ordering, and `tojson` spacing rules. Inference and serving projects keep reimplementing these renderers alongside JSON utilities (`jget`, `j_truthy`, `j_tojson`), making prompt parity across backends hard to guarantee.

**Proposed behavior**

A `caps: []`, zero-FFI package (`namespace chat_template`) pure over `std.json.Value` and `[u8]`:
- Qwen4: `chat_qwen4`, `chat_qwen4_json`, `chat_qwen4_request`, `chat_qwen4_root`, `chat_qwen4_messages_prefix`, `chat_qwen4_system_prefix`, `chat_qwen4_user_prefix`, `ChatOpts`, `chat_tool_choice_none`, `chat_validate_tool_choice`.
- Gemma4: `chat_gemma4_json`, `chat_gemma4_root`, `g4_fmt_tool_call`.
- Anthropic Messages translation: `anthropic_to_openai`.
- JSON helpers: `jget`, `j_truthy`, `j_tojson`.
- No host I/O: callers parse request bytes and pass `std.json.Value` or `[u8]`; malformed shapes fail `std.Malformed` rather than trapping.

**Acceptance**

- `caps: []`, zero `unsafe`, zero FFI, 0 lint findings, depends only on `std`.
- Differential prompt parity against llama.cpp's minja Jinja renderer for Qwen4/Gemma4 (including tool calls, redacted thinking, system-only and empty-message cases, Unicode escaping, `tojson` spacing).
- Seeded malformed-body property tests: no traps on arbitrary request bytes.
- `blood check`, `blood lint`, `blood test --engine vm` and `--engine native` clean.

**Likely PR scope**

`pkg/chat_template/` (or `pkg/http/chat_template/`), README, `*_tests.blood`; `pkg/http` docs if the Anthropic translation is referenced there.

**Status (2026-12-30):** implemented locally in `libs/chat_template/` (`namespace vein.chat_template`, 1,935 lines), **10 colocated VM+native tests** (including a 256-case seeded `prop` over random request bodies, no traps), 0 lint findings after removing 126 pre-existing `needless_clone` advice findings. Root CLI, host server, `serve_common.blood`, and `system_prefix_tests.blood` all consume this library (132 retargeted call sites).
