# [pkg] Deterministic JSON scalar helpers and compensated log/trace reducers

**Problem**

Measurement-first projects (benchmark harnesses, inference labs) repeatedly need (a) compact, deterministic JSON formatting for floats/int/optional/list values in machine-readable ledgers, (b) Neumaier compensated summation so totals match Python `sum` order-independently, and (c) parsers for llama-bench/Vulkan-trace/op rows. These are pure, `caps: []`, and easy to get subtly wrong (float formatting, ANSI escapes, CRLF, duplicate rows).

**Proposed behavior**

Split into what is general and what is domain-specific:
- **General (`std.text` / `std.json` or `pkg/ledger`):** `jstr` (escaping), `jf` (finite float formatting), `ju`, `jopt_u64`, `jnum_list`, `jnum_list_opt`, `ju_list`, and `NeumaierSum` (`neumaier_new`/`add`/`value`), plus `split_owned` returning owned halves.
- **Domain-specific (`pkg/ledger` or application-side):** `strip_ansi`, `parse_bench_text`, `parse_memcpy_text`, `parse_read_probe_text`, `parse_trace_text`, `parse_ops_text` with `fails { std.Malformed }`; file wrappers stay in the caller so the package stays `caps: []`.

**Acceptance**

- `caps: []`, zero `unsafe`, no host services on the formatting/parsing path.
- Deterministic round-trip tests for control chars, quotes, backslashes, Unicode, non-finite floats; order-robust Neumaier sum; malformed/CRLF/empty/duplicate-row inputs fail `std.Malformed` instead of trapping.
- Note: the exact row grammars are Vein/`ai-inference-bench` specific; if upstreaming, prefer the general helpers and keep the row parsers in the application unless there is broader demand.

**Likely PR scope**

`std/text/` or `pkg/ledger/{jsonout,neumaier,logs}.blood`, `*_tests.blood`, docs.

**Status (2026-12-30):** implemented locally in `libs/ledger/` (`namespace vein.ledger`, 809 lines originally across `logs.blood`, `prefix.blood`, `jsonout.blood`), **5/5 colocated VM tests** plus a 256-case seeded `prop` over random ASCII strings proving no parser traps, `blood check` + `blood lint libs` clean. Host `std.sys.Fs` wrappers remain in root `logs.blood`/`prefix.blood`.
