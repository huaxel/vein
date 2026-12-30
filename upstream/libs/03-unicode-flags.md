# [pkg] Generated Unicode general-category flags for pre-tokenizers

**Problem**

Byte-level BPE pre-tokenizers (llama.cpp's `unicode-data.cpp` port) need general-category bits (letter, number, accent mark, whitespace) by codepoint range, not UAX #29 grapheme clusters or terminal display width. `std.text` intentionally stores grapheme class + cell width, so a tokenizer cannot reuse those tables without changing `std` semantics.

**Proposed behavior**

A pure `caps: []` generated-data package (or `pkg/bpe/unicode_flags.blood` so `std` keeps one Unicode table):
- Constants `UNICODE_NUMBER`, `UNICODE_LETTER`, `UNICODE_ACCENT_MARK`, `UNICODE_WHITESPACE`, `UNICODE_ASCII_FLAGS: [u16; 128]`.
- `unicode_starts() -> [u32; 3490]`, `unicode_flags() -> [u16; 3490]`, `unicode_whitespace() -> [u32; 25]`, with range lookup (`range i` covers `[starts[i], starts[i+1])`, last extends to `0x110000`).
- Generator reference from llama.cpp `scripts/gen-unicode-data.py` with pinned UCD provenance, matching `std`'s pinned-UCD discipline.

**Acceptance**

- `caps: []`, no allocation on the lookup path, total over `0..0x110000` for valid scalar values.
- Table-size and ASCII-mask tests; differential check against llama.cpp `unicode_flags` on the pre-tokenizer corpus.
- Do **not** duplicate or alter `std.text` UAX #29 tables.

**Likely PR scope**

`pkg/bpe/unicode_flags.blood` + generator script (data-in-Blood where applicable), or `pkg/unicode_flags/`; doc note explaining the distinction from `std.text`.

**Status (2026-12-30):** implemented locally in `libs/unicode_flags/` (`namespace vein.unicode_flags`, 780 lines of generated tables), **2/2 colocated VM tests**. `shared/tokenizer.blood` consumes it for `flags_of`.
