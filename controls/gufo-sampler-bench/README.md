# gufo-sampler-bench (Rust control)

Calls Gufo's own `gufo-logit-sampler` crate (path dependency on
`../../../gufo`, pinned at gufo `072d5398`) through its C ABI
(`gufo_sampling_greedy`), exactly as Gufo's C++ sampler does, over the input
files written by `vein gen-logits`. Same cases, rows and timing method as
`vein sampler-bench`; writes `tokens.rust.u32` for a byte-exact parity check
against `tokens.blood.u32`.

The build profile matches Gufo's crate: `[profile.release]` with `debug = 1`, no
`target-cpu` (the crate selects AVX at run time). Only the linker is set:

```sh
CARGO_TARGET_DIR=$(mktemp -d) RUSTFLAGS="-C linker=$BLOOD_CC" cargo build --release --offline
D=$(mktemp -d); vein gen-logits $D 64
$CARGO_TARGET_DIR/release/gufo-sampler-bench $D 248320 15
vein sampler-bench $D 248320 15
cmp $D/tokens.rust.u32 $D/tokens.blood.u32
```

Mode `topk` (fourth argument) runs Gufo's production Qwen4 path instead:
`gufo_sampling_selected_distribution` + `gufo_sampling_sample` with
`PresetDefaults(kQwen38)` values, writing `topk.rust.bin` to compare with
`vein topk-bench` (`topk.blood.bin`).
