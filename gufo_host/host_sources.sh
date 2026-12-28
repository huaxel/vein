# Root modules the host package imports (copied next to gufo_host/host/*.blood
# for `blood check` and `blood build`). Keep this list in one place so the
# check and build scripts cannot drift.
HOST_ROOT_SOURCES=(
  args.blood
  gguf.blood
  q4k.blood
  lookup.blood
  passes.blood
  tokenizer.blood
  unicode_flags.blood
  tokenizer_gguf.blood
  chat_template.blood
  sampler_llama.blood
)
