# Golden top-k logits snapshots

Compact top-k token ids/logits recorded from `vein` raw float32 logits dumps
(`vein gemma4 prefill` / `vein qwen logits`), for checking future Mac kernel
changes without rerunning a reference model build.

Each JSON file stores `engine`, model basename, `dtype` (`f32`), `vocab_size`,
`top_k`, `prompt_sha256` (SHA-256 of the little-endian uint32 prompt ids),
`token_count`, `top_ids`, and `top_logits`. Files are typically 1–3 KB.

## Record

Produce a dump first (models + GPU required; serialize GPU runs with
`flock -x /tmp/vein-gpu.lock bash -c '<command>'`):

```sh
vein gemma4 prefill "$G" /tmp/fr_ids.u32 /tmp/g_logits.f32 \
  shaders/mac/gemma4.metal 512 0
vein qwen logits "$Q" /tmp/qfuse_32.u32 /tmp/q_logits.f32 \
  shaders/mac/qwen.metal 512

python3 tools/golden_logits.py record --engine gemma4 --model "$G" \
  --ids /tmp/fr_ids.u32 --logits /tmp/g_logits.f32 \
  --out tests/golden/gemma4_chat_fr.json --top-k 50
python3 tools/golden_logits.py record --engine qwen --model "$Q" \
  --ids /tmp/qfuse_32.u32 --logits /tmp/q_logits.f32 \
  --out tests/golden/qwen_qfuse32.json --top-k 50
```

## Check

```sh
python3 tools/golden_logits.py check \
  --golden tests/golden/gemma4_chat_fr.json --logits /tmp/new_logits.f32 \
  --min-overlap 9 --max-mean-diff 0.05
```

`check` reports top-1 match, top-10 overlap count, and mean/max absolute logit
difference over the golden top-k token ids. It exits 0 on pass, 1 on gate
failure, and 2 on invalid input. `--top-k` overrides the comparison window
(default: golden `top_k`).

## List

```sh
python3 tools/golden_logits.py list --dir tests/golden
# or: just golden-list
```

`just check` does not run any model or GPU work; unit tests for the tool live
in `tools/test_golden_logits.py` and use synthetic logits files.
