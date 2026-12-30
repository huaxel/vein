# Tokenizer parity fixtures

Minimal GGUF vocabularies used by the native tokenizer golden test in
`phase0_tests.blood`. Each file contains only tokenizer metadata (no tensors):

- `qwen4.gguf`: `gpt2` BPE with `tokenizer.ggml.pre = "qwen4"` (`ignore_merges`
  and GPT-2 byte encoding), BOS/EOS enabled.
- `qwen35.gguf`: the same vocab with `tokenizer.ggml.pre = "qwen35"` (no
  whole-word shortcut), BOS/EOS disabled.
- `gemma4.gguf`: `gemma4` SPM-style BPE with `<0xXX>` byte fallback, `▁`
  spaces, and control tokens, BOS enabled.

The vocabularies include all 256 GPT-2 byte tokens (or 256 `<0xXX>` byte
fallbacks), merge chains, special tokens (including overlapping `<s>` /
`<s>x` and `[PAD...]` prefixes), and Unicode merge/fallback coverage. The
expected token ID arrays in `phase0_tests.blood` were produced token-for-token
with `llama-tokenize` (llama.cpp `1.2.0-dev`, build 14061, commit `9c6ea9d76`):

```sh
llama-tokenize -m FILE.gguf -f prompt.txt --ids [--no-bos] [--no-parse-special]
```

The tests cover `add_special` / `parse_special` combinations, contractions,
whitespace/CRLF, numbers, Unicode, special-token partitioning, and lossless
detokenization round-trips.
