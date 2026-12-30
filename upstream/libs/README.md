# Upstream-ready library drafts from vein

Blood is pre-1.0 (`v0.0.28` pinned here) and `.github/PULL_REQUEST_TEMPLATE.md` says it is not taking outside pull requests ("please open an issue instead"). Each pure library under `libs/` is therefore built in-repo first and paired with an issue draft below, following the same code-first-then-issue pattern as [`upstream/issues/`](../README.md).

Every library here is `caps: []`, zero `unsafe`, zero FFI, uses plain-data APIs and `namespace vein.<lib>`, and carries colocated `*_tests.blood`. Purity is compiler-enforced by each `package.blood`'s `caps: []`, and `justfile` runs `blood lint libs` on every GPU-free `just check`. Total: **82 colocated VM+native tests** across 7 libraries, including 1,536 seeded mutation/parser cases (`@trials(512)` × 2, `@trials(256)` × 2) verifying no traps on untrusted input (`blood test --engine vm libs` / `--engine native libs`).

## Drafts

| Draft | In-repo library | Tests | Target owner | Scope |
| --- | --- | --- | --- | --- |
| [01-gguf-quant.md](01-gguf-quant.md) | `libs/gguf_quant` | 33 | `pkg/gguf` or `pkg/gguf/quant` | geometry, typed metadata, Q4_K/Q8_0 dequant, routing |
| [02-bpe-gguf.md](02-bpe-gguf.md) | `libs/bpe_gguf` | 3 | `pkg/bpe` or `pkg/gguf/tokenizer` | pure GGUF tokenizer metadata (`Vocab`, chat template) |
| [03-unicode-flags.md](03-unicode-flags.md) | `libs/unicode_flags` | 2 | `pkg/bpe` (not `std.text`) | generated general-category flags for pre-tokenizers |
| [04-ledger.md](04-ledger.md) | `libs/ledger` | 6 | `std.text`/`std.json` + app-side | deterministic JSON helpers, Neumaier sum, log reducers |
| [05-pack-policy.md](05-pack-policy.md) | `libs/pack_policy` | 4 | `pkg/verify` examples | model-checked admission policy + mutation gate |
| [06-chat-template.md](06-chat-template.md) | `libs/chat_template` | 10 | `pkg/chat_template` / `pkg/http` | Qwen4/Gemma4 prompt renderer, Anthropic translation |
| [07-api-core.md](07-api-core.md) | `libs/api_core` | 24 | `pkg/http` or `pkg/mcp` | OpenAI/Anthropic SSE protocol, tool calls, CORS/HTTP heads, stop/prefix helpers |

## How to upstream when Blood stabilizes

1. The first Blood release upgrade (`v0.0.26` → `v0.0.28`) is pinned in `package.lock`: run `blood check`, `blood lint libs`, `blood test --engine vm libs`, and record any `blood rewrite --to 0.0.28` diff as evidence the API isn't leaning on transient compiler behavior.
2. Open each issue with the draft text plus the in-repo `libs/<name>/` path, test counts, and any `api-diff.txt` / `.Note` migration entry needed. Do not open PRs while the no-outside-PRs policy stands; use the fork pattern from [`upstream/README.md`](../README.md) for review.
3. Promote a library by moving its directory into the owner package, renaming `namespace vein.<lib>` → target namespace, and flipping `Dep { source: .Path }` in `shared/package.blood` and root manifests. No API rewrite is needed if the seam stays plain-data and `caps: []`.

## Standalone extraction check (2026-12-30)

Copied each `libs/<name>/` into a fresh temp dir outside Vein's workspace, ran `blood pkg lock`, then `blood check` + `blood lint` + `blood test --engine vm`:

| Library | Isolated result |
| --- | --- |
| `gguf_quant` | `ok: check`, 0 lint findings, **33/33** VM tests |
| `ledger` | `ok: check`, 0 lint findings, **6/6** VM tests |
| `pack_policy` | `ok: check`, 0 lint findings, **4/4** VM tests |
| `unicode_flags` | `ok: check`, 0 lint findings, **2/2** VM tests |
| `chat_template` | `ok: check`, 0 lint findings, **10/10** VM tests |
| `bpe_gguf` | requires its `source: .Path { path: "../gguf_quant" }` dep to resolve to a workspace member; with both directories under a common `Workspace { members: ["*"] }` it passes (36/36), or flip to `.Blood`/`github:` on publication |
| `api_core` | requires its `source: .Path { path: "../chat_template" }` dep; with both directories under a common `Workspace { members: ["*"] }` it passes **34/34** VM tests |

So 5 of 7 libraries are already standalone packages with their own `package.lock`; `bpe_gguf` and `api_core` need only their path-dep source changed or a common workspace. `blood pkg lock` is required per extracted package for external deps (`gguf`, `verify`); the root `package.lock` does not travel with the directory.

## Native-backend check (2026-12-30)

All 82 colocated tests, including the 1,536 seeded mutation/parser cases, also pass under the native LLVM backend with Vein's `just test-native` toolchain env:

```sh
cc=$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang
lib=$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib
BLOOD_CC="$cc" LIBRARY_PATH="$lib" LD_LIBRARY_PATH="$lib" blood test --engine native libs
# ok listed=0 picked=82 executed=82 passed=82 failed=0 skipped=0 refused=0
```

This confirms the pure cores behave identically in the VM and native codegen paths (checked arithmetic, `std.Gen`, `std.Malformed` unwinding); `just test-native` in Vein currently filters `--tag native`, so run the command above explicitly to cover the libraries.

**Honest applicability:** drafts 01, 02, 03, 05, 06 and 07 address general gaps (GGUF geometry/quant math, tokenizer metadata, pre-tokenizer Unicode tables, `pkg/verify` examples). Draft 04's row grammars are Vein/`ai-inference-bench`-specific; for upstream, lead with the deterministic JSON helpers and Neumaier reducer and leave the log grammars in Vein unless maintainers want them.
