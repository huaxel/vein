# [pkg/gguf] Pure GGUF geometry, metadata getters and quantized-tensor math

**Problem**

First-party `pkg/gguf` is a zero-allocation wire validator/reader: `inspect`, `KvIter`, `TensorIter`, `tensor_data_span`. Inference and benchmarking code still has to write its own active-weight/roofline geometry, typed metadata getters with array bounds, split-shard geometry merging, f16/Q4_K/Q8_0 dequantization, and deterministic routing/tile math. Vein reimplemented all of this on top of `pkg/gguf` at `v0.0.28`.

**Proposed behavior**

Add a higher-level, `caps: []`, zero-FFI companion to `pkg/gguf` (`namespace gguf.quant` or `pkg/gguf/quant`):
- Geometry: `ModelGeom`, `parse_geometry(buf, file_size)`, `merge_geometry`, `PrefillGeom`, `prefill_classify`, `strict_inspect_ok`.
- Typed metadata with bounds: `need`, `value_at_u64`, `meta_find`, `meta_get_str`, `meta_get_strs`, `meta_get_ints`, `meta_get_bool` (capped array counts, `fails { std.Malformed }`).
- Tensor table: `TensorInfo`, `parse_tensors`.
- Quant math: `f16_value`, `q4k_scale_min`, `q4k_dequant`, `q4k_row_dot`, `q4k_row_dot_abs`, `q8_0_dequant`, `q8_0_row_dot_abs`, `routed_ok`, `splitmix64`, `activation_bits`, `RouteLayout`, `make_routes`, `make_groups`, `routed_flops`, `routed_traffic`, `q4k_scan`.

Keep host I/O out of the package: callers pass a `[u8]` prefix or full file and do their own `std.sys.Fs` reads.

**Acceptance**

- `caps: []`, zero `unsafe`, zero FFI, depends only on `std` + first-party `gguf`.
- All bounds checks fail `std.Malformed` rather than trapping; no unchecked arithmetic on untrusted header offsets.
- Bit-exact differential vectors against llama.cpp `dequantize_row_q4_K` / `get_scale_min_k4` / `Q8_0` and `std.Tape` fuzz over malformed headers.
- `blood check`, `blood lint`, reaching VM tests, and a `.Note` migration entry if any name moves into `pkg/gguf`.

**Likely PR scope**

`pkg/gguf/{geometry,quant,meta}.blood` (or `pkg/gguf/quant/`), `pkg/gguf/README.md`, `pkg/gguf/*_tests.blood`, `releases/migrations/to-<next>.blood` if names change.

**Status (2026-12-30):** implemented locally in `libs/gguf_quant/` (`namespace vein.gguf_quant`), pinned to Blood `v0.0.28` + `pkg/gguf`. `blood check` + `blood lint libs` clean; **33/33 colocated VM tests** (geometry, metadata, f16, Q4_K/Q8_0 dequant, routing, bounds and malformed headers) plus a `@trials(512) @seed(11400714819323198485)` `prop` over mutated GGUF prefixes proving no traps on untrusted headers; complete full-suite verification in Vein. Host `std.sys.Fs` wrappers stay in `shared/gguf.blood`.
