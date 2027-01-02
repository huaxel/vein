# Server API matrix

Three loopback servers share most of their protocol surface:

- **Linux ROCm**: `blood-host serve SHARD1 SHARD2 [PORT=8000] [MODEL_ID=qwen4] [DFLASH|-] [WEBUI|-]`
  (`gufo_host/host/serve_multi.blood`).
- **macOS Qwen**: `vein qwen serve MODEL [PORT=8080] [CTX=1024] [SHADER]`
  (`qwen.blood`, `serve_common.blood`).
- **macOS Gemma4**: `vein gemma4 serve MODEL [PORT=8080] [CTX=1024] [SHADER] [DRAFT] [DSHADER] [N_DRAFT=3]`
  (`gemma4.blood`, including the DFlash speculative server).

Every server binds loopback only and enforces the policy in
[Loopback and CORS policy](#loopback-and-cors-policy).

## Endpoints

| Endpoint | Linux ROCm | macOS Qwen | macOS Gemma4 |
|---|---|---|---|
| `/health` | `GET`, `HEAD` → `{"status":"ok"}` | `GET`, `HEAD` | `GET`, `HEAD` |
| `/v1/models` | `GET`, `HEAD` → OpenAI model list; includes `created`, `owned_by` | `GET`, `HEAD`; includes `created`, `owned_by` | `GET`, `HEAD`; includes `created`, `owned_by` |
| `/props` | `GET`, `HEAD`; `total_slots: 8`, `n_ctx: 32768`, chat template | `GET`, `HEAD`; `total_slots: 1`, runtime `n_ctx`, chat template | `GET`, `HEAD`; `total_slots: 1`, runtime `n_ctx`, chat template |
| `/slots` | `GET`, `HEAD` → active/queued and pinned slot objects (`[]` when idle) | `GET`, `HEAD` → `[]` | `GET`, `HEAD` → `[]` |
| `/slots/unpin` | `POST` `{}` or `{"id":N}` → `{"unpinned":N}`; clears pinned prefix slots | — | — |
| `/models/status` | `GET`, `HEAD` → `{"model":...,"loaded":bool,"busy":bool,"active":N,"prefilling":N,"pending":N,"pinned":N,"slots":8}` | — | — |
| `/models/unload` | `POST` `{}` → `{"model":...,"unloaded":true,"loaded":false}`; frees GPU state when idle; `503` while requests are active | — | — |
| `/tokenize` | `POST` `{"content":...,"add_special":true,"parse_special":true}` → `{"tokens":[...]}` | `POST` `{"content":...,"add_special":true,"parse_special":true}` | `POST` `{"content":...,"add_special":true,"parse_special":true}` |
| `/v1/completions` | `POST` raw `prompt`, JSON or SSE | `POST` alias for `/completion`, JSON or SSE | `POST` alias for `/completion`, JSON or SSE |
| `/completion` | `POST` alias for `/v1/completions`, JSON or SSE | `POST`; JSON or OpenAI text-completion SSE | `POST`; JSON or OpenAI text-completion SSE |
| `/v1/completion` | `POST` alias for `/v1/completions`, JSON or SSE | `POST` alias for `/completion`, JSON or SSE | `POST` alias for `/completion`, JSON or SSE |
| `/v1/chat/completions` | `POST` OpenAI chat, tools, JSON or real-time SSE | `POST` OpenAI chat, tools, stop, JSON or real-time SSE | `POST` OpenAI chat, tools, stop, JSON or real-time SSE |
| `/chat/completions` | `POST` alias for `/v1/chat/completions` | `POST` alias for `/v1/chat/completions` | `POST` alias for `/v1/chat/completions` |
| `/v1/messages` | `POST` Anthropic Messages; real-time SSE; thinking/tool blocks; `stop_sequences` | `POST` Anthropic Messages; real-time SSE; thinking/tool blocks; `stop_sequences` | `POST` Anthropic Messages; real-time SSE; thinking/tool blocks; `stop_sequences` |
| `/v1/messages/count_tokens` | `POST` → `{"input_tokens":N}` | `POST` → `{"input_tokens":N}` | `POST` → `{"input_tokens":N}` |
| `/` | `GET` static WebUI index (`index.html` and assets) when `WEBUI_DIR` is set | — | — |

`OPTIONS` preflight is supported on all API paths above except static files. Linux and Mac JSON/SSE responses include `Cache-Control: no-store`; static WebUI files keep `Cache-Control: no-cache`.
Wrong methods on known routes return `405` with `Allow`; unknown paths return
`404`.

## Capabilities

| Capability | Linux ROCm | macOS Qwen | macOS Gemma4 |
|---|---|---|---|
| Concurrent slots | up to 8, shared batched decode tick | 1 connection at a time | 1 connection at a time |
| OpenAI chat tools (`tool_calls`) | JSON and real-time SSE; `tool_choice: none` hides tools | JSON and real-time SSE; `tool_choice: none` hides tools | JSON and real-time SSE; `tool_choice: none` hides tools |
| Anthropic tools (`tool_use`) | JSON and real-time SSE | JSON and real-time SSE | JSON and real-time SSE |
| Anthropic thinking blocks | `thinking` + `text` + `tool_use` | `thinking` + `text` + `tool_use` | `thinking` + `text` + `tool_use` |
| Stop sequences | `stop` and `stop_sequences` | `stop` and `stop_sequences` | `stop` and `stop_sequences` |
| Constrained decoding | `response_format` `json_object`/`json_schema` and `grammar` GBNF; Anthropic `output_config.format`; grammar-masked screened head for greedy and full-head masking for sampled/penalized requests, after optional `</think>`; forced-token head bypass; supported schema keywords `type/properties/required/additionalProperties/items/minItems/maxItems/enum` (unsupported keywords return 400); GBNF requires a `root` rule and supports rules, literals, classes, repetition, alternation, references, and comments | `response_format` `json_object`/`json_schema`, `grammar` GBNF, and Anthropic `output_config.format`; masks shared-storage logits before greedy/sampled selection; plain AR (no MTP) for constrained requests; Qwen thinking defers until `</think>`; unsupported keywords/GBNF return 400 | `response_format` `json_object`/`json_schema`, `grammar` GBNF, and Anthropic `output_config.format`; masks shared-storage logits before greedy/sampled selection; plain AR (no DFlash speculation) for constrained requests; Gemma4 thinking defers until `<channel|>`; unsupported keywords/GBNF return 400 |
| Prompt cache reuse | cross-request prefix reuse in GPU state; cross-slot donor reuse when a prompt extends another slot's cached prompt; host-memory snapshots of the leading system prefix and first user message let prompts branch from a shared system prompt or shared first user turn; `pin_prefix` warmup keeps a shared prefix slot; `cache_prompt: false` forces a cold request | last-prompt prefix reuse (up to 4,096 tokens); `cache_prompt: false` forces a full prompt evaluation, and the request still populates the cache | last-prompt prefix reuse on normal server (up to 4,096 tokens); `cache_prompt: false` forces a full prompt evaluation; speculative server resets per request |
| `HEAD` for health/models/props/slots | health/models/props/slots/models status | health/models/props/slots | health/models/props/slots |
| Graceful shutdown | `SIGINT`/`SIGTERM`: drains active streams up to 5 s, then aborts cleanly; frees GPU/host resources and removes prompt-cache `.tmp` files | — | — |
| Model unload | `POST /models/unload` when idle frees GPU state; next inference request reloads and resumes with normal prefill; `/models/status` reports loaded/busy state | — | — |
| `Cache-Control: no-store` | JSON and SSE responses; static files remain `no-cache` | JSON and SSE responses | JSON and SSE responses |
| `X-Request-Id` echo | JSON, SSE, preflight headers; printable value up to 128 bytes | JSON and SSE headers; printable value up to 128 bytes | JSON and SSE headers; printable value up to 128 bytes |

### Pinned shared-prefix slots (Linux ROCm)

A request with `"pin_prefix": true` and `max_tokens: 1` keeps its prompt
snapshot in the serving slot after it finishes. The slot is then reserved as a
read-only donor and is not assigned to new requests. Prompts that extend the
pinned prefix copy its recurrent state and the cached prefix rows/blocks of the
full-attention KV/ring buffers, then suffix-prefill only the remaining tokens.
This allows several agent requests to share a system prefix without
re-prefilling it.

For a chat system prompt, warm the prefix with a system-only request and
`add_generation_prompt: false`; normal agent requests with the same system
message and thinking options then extend that prefix. The prompt must leave at
least one token of indexer-ring room (`n_prompt + 1 <= 8192`), and
`max_tokens` must be `1`. Use `POST /slots/unpin` with `{}` to unpin all slots
or `{"id": N}` to unpin one; the server also clears pins on restart. When every
slot is pinned or busy, requests return `503`. `pin_prefix` requires
`cache_prompt` to remain enabled; a request with `"cache_prompt": false` skips
both cache reads and snapshot writes, so it can be used as a cold baseline.
Set `VEIN_PROMPT_CACHE_DIR=<dir>` on the Linux server to persist pinned-prefix
snapshots to disk and reload the longest matching prefix after a restart.
Snapshots are stored under `<dir>/m<hash>`, keyed by model id, shard paths, and
shard sizes, so a shared directory cannot load state for a different model. Saves
rename a temporary file into place and prune oldest snapshots above
`VEIN_PROMPT_CACHE_MAX_MB` (default 512; `0` disables disk saves); loaded
snapshots are touched to keep recently used entries, and stale `.tmp` files
older than an hour are removed. A trailing
FNV-1a checksum is verified before a snapshot is loaded; invalid files are
removed so they cannot shadow valid snapshots.

### Prefill and decode interleaving (Linux ROCm)

While requests are decoding, a packed prefill of new prompts advances
`VEIN_PACK_LAYERS` of the model's 40 layers per scheduler tick (default 4,
clamped to 1..40; invalid values mean 4). Larger values shorten the wait for a
new prompt's first token and lengthen the token gaps of requests already
decoding.

Waiting prompts are admitted longest wait first. If the first one cannot share a
packed pass (under 96 or over 4,096 tokens, a cached prefix, or a snapshot to
capture), it uses the per-request path. No new packed pass starts until that
finishes, and prompts that are waiting meanwhile use the per-request path too.

Measured on `gfx1151` on 2027-01-01 with Qwen4-35B-A3B Q4_K_XL and DFlash2: 90 s
of continuous mixed load (about 140- and 1,750-token prompts) at 4 / 8 requests
in flight. Setting 1 was run twice; the others once.

| Layers per tick | Tokens/s | Short-prompt first token, p50 | p95 gap between decode bursts |
|---:|---:|---:|---:|
| 1 | 149-154 / 174-176 | 1.21-1.27 / 2.15-2.20 s | 48-52 / 65-66 ms |
| 2 | 165 / 188 | 0.73 / 1.53 s | 61 / 98 ms |
| 4 | 172 / 200 | 0.42 / 1.00 s | 88 / 132 ms |
| 8 | 175 / 204 | 0.28 / 0.45 s | 123 / 184 ms |

Greedy output for four prompts was identical at every setting, alone and under
load.

### Shorter shared prefixes (Linux ROCm)

For cache-enabled chat requests, the server also captures the recurrent state
and logits at two leading message boundaries into host memory: the system
prefix (reasoning-effort line, tools, and initial system/developer messages)
and the prefix through the first user message. Each boundary is rounded down
to a whole four-token group so sparse prefill passes stay valid. A later
request that shares the system prefix or the first user message copies the
prefix KV rows and host state, then prefills only its own suffix. Requests that
extend a full cached prompt still prefer the longer full snapshot, and `pin_prefix`
warmups can be branched from the same way.

For a shared prefix that ends after another leading message (for example a
multi-turn history), set `"cache_prefix_messages": N` on the request that
should capture it. The server captures the snapshot after the first `N`
rendered messages instead of the automatic first-user boundary; `N` must be a
positive integer no larger than the message count, and `cache_prompt` must stay
enabled. Invalid values return `400`. If the requested boundary is shorter than
the automatic system boundary, it replaces the system snapshot for that
request.

For a prefix that ends inside a message or for completion requests, set
`"cache_prefix_tokens": N` to the token count of the rendered prompt prefix
(`/tokenize` can count a completion prompt). The boundary is rounded down to a
four-token group and must leave at least one uncached prompt token. This option
requires `cache_prompt` and cannot be combined with `cache_prefix_messages`;
invalid values return `400`. Each request captures one selected boundary;
multiple distinct boundaries need separate requests or slots. Prefixes that
were never captured still need a normal prefill.

### Graceful shutdown and model unload (Linux ROCm)

`SIGINT` and `SIGTERM` start a graceful shutdown instead of terminating the
process immediately. The server stops accepting connections and rejects queued
requests with `503` (or an SSE error for requests whose headers were already
sent). Active streams and prefills keep draining for up to 5 seconds; a second
signal or the deadline aborts them cleanly with a final response/SSE `[DONE]`.
The server then frees its model, slot, graph, and scratch GPU allocations,
closes connections, removes stale prompt-cache `.tmp` files from
`VEIN_PROMPT_CACHE_DIR`, and exits with status 0.

`GET /models/status` reports `loaded`, `busy`, active/prefilling/pending/pinned
counts, and the configured slot count. `POST /models/unload` is accepted only
when no request is active or queued; while busy it returns `503`. On success it
frees the loaded model's GPU and host state and keeps the listener, tokenizer,
and static endpoints (`/health`, `/v1/models`, `/props`, `/slots`, `/tokenize`,
`/models/status`) available. The next inference request (including
`/v1/messages/count_tokens`) reloads the model on demand and resumes with a
cold slot state, so it performs a normal prefill (`cache_n: 0`) unless a
persisted `VEIN_PROMPT_CACHE_DIR` snapshot applies. Calling `/models/unload`
again while unloaded is idempotent.

### Client setup (verified)

Only the `curl`/raw-HTTP client paths below are documented here; they use the
same endpoints exercised by the live protocol tests and the earlier verified
curl examples in [`gufo_host/README.md`](../gufo_host/README.md). OpenAI-compatible
clients generally accept `http://127.0.0.1:8000/v1` as their base URL and any
non-empty API key (the server does not require authentication); point
Anthropic-compatible clients at `http://127.0.0.1:8000` with `x-api-key` set
to any value. Client-specific setup snippets for tools such as OpenCode or
Hermes are intentionally omitted until those clients are verified against this
server.

```sh
# OpenAI-compatible chat (streaming)
curl -N -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","stream":true,"max_tokens":32,
       "messages":[{"role":"user","content":"Say hello"}]}'

# Anthropic Messages API
curl -s http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","max_tokens":32,
       "messages":[{"role":"user","content":"Say hello"}]}'

# Lifecycle
curl -s http://127.0.0.1:8000/models/status
curl -s -X POST http://127.0.0.1:8000/models/unload \
  -H 'Content-Type: application/json' -d '{}'
```

## Usage and timings

Every OpenAI and completion response carries `usage` and a `timings` object
named after llama.cpp's, so a client can split its own wall time into prompt
evaluation and decode instead of guessing from client-side timing. The same
object is in the final chunk of a stream.

| Field | Meaning |
|---|---|
| `cache_n` | prompt tokens served from the prefix cache |
| `prompt_n` | prompt tokens actually evaluated, so `prompt_tokens - cache_n` |
| `prompt_ms` / `prompt_per_second` | wall time and rate of that evaluation |
| `predicted_n` | generated tokens, the same value as `usage.completion_tokens` |
| `predicted_ms` / `predicted_per_second` | wall time and rate from the end of prefill to the last token |

Rules a client can rely on:

- A phase that was not measured at all reports `0.0` for both its time and its
  rate. A prompt that was fully cached evaluates nothing, so `prompt_n` is 0 and
  its rate is `0.0`, never a division by no work; its `prompt_ms` can still be a
  fraction of a millisecond, because restoring the cached prefix is not free.
- Subtracting `prompt_ms + predicted_ms` from client wall time leaves the
  request overhead.
- On the Linux ROCm server a batched slot is charged the whole decode step it
  waited on, so its `predicted_ms` is the sum of the steps it took part in and
  excludes polling between steps.
- The Anthropic `/v1/messages` routes carry that schema's `usage` block only;
  it has no timings object.
- `usage` is always present here. llama.cpp omits it from a streamed chat final
  chunk and keeps it on text completions, so a client that reads both engines
  should take the counts from `usage` when it is there and from
  `cache_n`/`prompt_n`/`predicted_n` when it is not.

Check a running server with `python3 tools/wire_timings.py --port N`
(`--concurrent N` for a batched server). It sends real requests and fails by
name when a field is missing, a count does not agree with `usage`, or a phase
reports no time for work it did.

## Error shapes

- Linux OpenAI/completion routes:
  `{"error":{"message":"...","type":"invalid_request_error"}}`.
- Linux and Mac Anthropic `/v1/messages*` routes:
  `{"type":"error","error":{"type":"invalid_request_error|permission_error|overloaded_error|api_error|not_found_error","message":"..."}}`.
- Mac OpenAI/completion routes: `{"error":"..."}`; streaming failures after
  headers emit an SSE error event followed by `[DONE]`.
- Linux statuses: `400` malformed request/JSON/tokenization, `403` access
  refusal, `404` unknown path, `405` wrong method with `Allow`, `415` wrong
  media type, `500` prefill mismatch, `503` busy/out-of-memory.
- Mac statuses: `400` malformed HTTP/JSON/request, `403` access refusal, `404`
  unknown path, `405` wrong method with `Allow`, `415` wrong media type, `500`
  generation failure.

## Loopback and CORS policy

This is the canonical policy for both the Linux ROCm server and the macOS
Qwen/Gemma4 servers.

1. **Host check**: every request's `Host` header must be `127.0.0.1`,
   `localhost`, or `[::1]`, optionally followed by `:PORT` where `PORT` is
   `1..65535`. Missing or non-loopback hosts (for example `evil.test` or
   `127.0.0.1.evil.test`) return `403`.
2. **Origin check**: if an `Origin` header is present, it must be a loopback
   HTTP origin: `http://127.0.0.1[:PORT]`, `http://localhost[:PORT]`, or
   `http://[::1][:PORT]`. Non-loopback, HTTPS non-loopback, `null`, or
   control-character origins return `403`.
3. **JSON media type**: every POST to a known API path must send
   `Content-Type: application/json` (media type compared case-insensitively;
   parameters such as `; charset=utf-8` are allowed). Missing or other media
   types, including `application/json-patch+json`, return `415`.
4. **CORS response headers**: for an accepted loopback `Origin`, responses
   include `Access-Control-Allow-Origin: <origin>` and `Vary: Origin`.
   Non-loopback origins are never reflected.
5. **Preflight**: `OPTIONS` on a known API path with a valid loopback `Host` and
   `Origin` returns `204 No Content` with
   `Access-Control-Allow-Methods: GET, POST, OPTIONS`,
   `Access-Control-Max-Age: 600`, and
   `Access-Control-Allow-Headers` set to the sanitized requested headers
   (printable values only; otherwise a default JSON/auth header list).
6. **Scope**: these checks apply before `/health`, `/props`, `/v1/models`,
   WebUI files, and inference routes. They are local-process protections
   against DNS rebinding and browser cross-origin requests, not authentication
   for network exposure; do not bind the servers beyond loopback.
