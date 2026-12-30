# [pkg] Pure OpenAI/Anthropic streaming, tool-call, and HTTP/CORS protocol helpers

**Problem**

Local inference servers repeatedly implement the same HTTP response headers, loopback/CORS policy, SSE framing, OpenAI/Anthropic message envelopes, tool-call parsing/formatting, stop-sequence buffering, and cached-prefix accounting. Duplicating these helpers across Mac and Linux servers lets the policies drift (for example, Host port bounds).

**Proposed behavior**

A `caps: []`, zero-FFI package (`namespace api_core`) pure over plain data and `std.json.Value`:
- HTTP/CORS: `sr_loopback_host`, `sr_loopback_origin`, `sr_cors_origin`, `sr_access_refusal`, `sr_preflight_path`, `sr_preflight_head(_rid)`, `sr_http_head(_rid)`, `sr_http_head_allow_rid`, `sr_static_head`, `sr_sse_head(_rid)`, `sr_request_id`, `sr_printable_header`.
- SSE/protocol: `sr_sse_delta_frame`, `sr_sse_final_frame`, `sr_openai_step`, `sr_openai_finish_frames`, `sr_anthropic_step`, `sr_anthropic_finish_frames`, `sr_anthropic_sse`, `sr_anthropic_message`, `sr_anth_*` frames, `sr_tool_calls_json`, `sr_parse_tool_calls`.
- Streaming/stop/prefix helpers: `sr_split_think`, `sr_stops`, `sr_stop_at(_from)`, `sr_stream_hold`, `sr_safe_stream_len`, `sr_cache_prefix`, `sr_push_tenths`/`sr_push_ms`/`sr_push_rate`, `ServeRequest`, `SrRefusal`, `ToolCall`, `AnthStream`, `push_u32`.
- Loopback Host/Origin validation enforces the documented `PORT` range `1..65535` in one place.

**Acceptance**

- `caps: []`, zero `unsafe`, zero FFI, 0 lint findings; depends only on `std` and the pure `chat_template` library.
- `sr_access_refusal`/`sr_loopback_host`/`sr_loopback_origin` tests cover invalid ports (`0`, `65536`, non-numeric, extra colon) and dirty headers.
- `blood check`, `blood lint`, `blood test --engine vm libs`, and `--engine native libs` clean.

**Likely PR scope**

`pkg/api_core/` (or fold into `pkg/http/`), README, `*_tests.blood`; host servers and root CLI retarget imports.

**Status (2026-12-30):** implemented locally in `libs/api_core/` (`namespace vein.api_core`, 1,564 lines moved from `shared/serve_stream.blood`), **24 colocated VM+native tests** (including loopback policy and port-bound checks), 0 lint findings. Root `serve_common.blood` delegates its loopback/CORS/SSE header helpers to this library; Linux host servers and Mac servers share it.
