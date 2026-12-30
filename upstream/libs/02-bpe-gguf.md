# [pkg] Pure GGUF tokenizer metadata reader (`Vocab`, chat template)

**Problem**

Building a llama.cpp-compatible byte-level BPE tokenizer from a GGUF prefix means reimplementing the same model/pre checks, string/int/array metadata lookups, bos/eos defaults (`0xFFFF_FFFF`), and `tokenizer.chat_template` extraction. That metadata layer is pure and belongs separate from raw-pointer tokenizer state.

**Proposed behavior**

A `caps: []`, zero-FFI package (`namespace bpe_gguf`, or folded into `pkg/gguf/tokenizer` with draft 01):
- `Vocab { tokens, merges, types, bos, eos, add_bos, add_eos, is_gemma, ignore_merges, byte_encode }`.
- `parse_vocab(prefix: [u8]) -> Option<Vocab> fails { std.Malformed }`: accepts `gpt2` with `pre` `qwen4`/`qwen35` and `gemma4`; `.None` otherwise; preserves the exact sentinel/validation behavior of llama.cpp's loader.
- `chat_template(prefix: [u8]) -> str fails { std.Malformed }`: empty when absent or wrong type.

Callers construct whatever runtime tokenizer state they want from `Vocab`; no host or C-ABI dependency.

**Acceptance**

- `caps: []`, zero `unsafe`, zero FFI; depends only on `std` + `pkg/gguf` (or `pkg/gguf/quant`).
- Synthetic GGUF prefix tests for supported/unsupported model, missing template, wrong type, and malformed arrays; differential check against llama.cpp metadata on real Qwen4/Gemma4 GGUFs.

**Likely PR scope**

`pkg/bpe_gguf/` (or `pkg/gguf/tokenizer.blood`), README and `*_tests.blood`.

**Status (2026-12-30):** implemented locally in `libs/bpe_gguf/` (`namespace vein.bpe_gguf`), **2/2 colocated VM tests** using synthetic GGUF prefixes plus a 512-case seeded `prop` over mutated prefixes (no traps on untrusted input). The C-ABI `lbt` tokenizer state and `read_prefix` file adapter remain in `shared/tokenizer.blood` / `shared/tokenizer_gguf.blood` (FFI/FS boundary).
