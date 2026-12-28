# vein on Mac: fastest inference engine for Apple Silicon

Goal: make vein the fastest local LLM inference engine on Apple Silicon,
measured against llama.cpp (Metal) and MLX on the same machine, models, and
prompts. Dev box: MacBook Air M5 (Mac17,3), 10-core GPU, 32 GB unified memory,
macOS 27.3, Metal 4, ~153 GB/s memory bandwidth.

## Measured baseline (2026-12-28, this M5)

llama.cpp build 13368 (Metal, `-ngl 99`), `llama-bench -p 512 -n 64 -r 2`:

| model | file | pp512 t/s | tg64 t/s | active bytes/token | effective decode GB/s |
|---|---:|---:|---:|---:|---:|
| gemma-4-26B-A4B Q4_0 | 14.6 GB | 990 | 39.8 | 1.7745 GB | 70.6 |
| Qwen3.6-35B-A3B IQ4_XS | 18.2 GB | 824 | 38.1 | 2.5445 GB | 96.9 |

`active bytes/token` is vein's `geom` (active params x bytes/param, including
the output head). Effective decode bandwidth is `active_bytes * t/s`.

## Hardware limits measured on this M5

Metal microbenchmarks (`/tmp/bwtest*.m`, `metal-probe`):

| measurement | value |
|---|---:|
| peak read bandwidth, 8 MiB (cache-resident), grid 1024x256 | **150.7 GB/s** |
| peak read bandwidth, 64 MiB (DRAM), grid 1024x256 | **121.6 GB/s** |
| empty kernel dispatch, 1 threadgroup | 4.6 us |
| empty kernel dispatch, 1024 threadgroups x 256 threads | 15.2 us |
| command buffer commit + wait round trip | **~0.55 ms** |
| GPU clock ramp (fanless M5) | **~100 ms** of load before steady state |

Two consequences that shape every benchmark and design decision:

1. **Warm up before timing.** A 50-dispatch loop on a 6.5 MB tensor measured
   43 GB/s cold and 150 GB/s after ~100 ms of load. Short benchmarks on this
   fanless M5 measure the clock ramp, not the kernel. `metal-probe` now runs
   at least 200 warmup dispatches before timing.
2. **One command buffer per token, wait once.** A commit+wait costs ~0.55 ms;
   llama.cpp's ~2.5 ms fixed per-token cost is largely this plus per-op
   dispatch overhead. The engine must encode the whole token (all layers) into
   one command buffer and wait once for sampling.

## Kernel findings

Q4_0 GEMV on `blk.0.attn_q.weight` (M=4096, K=2816, 6.49 MB), steady state:

| layout / kernel | us/dispatch | GB/s | note |
|---|---:|---:|---|
| GGUF original, 1 lane per 18-byte block | 47.7 | 135.9 | 9 scalar loads per block |
| GGUF original, shared-memory staging | 160 | 40.6 | occupancy/bank cost, rejected |
| **repacked** (d[] then qs[], 2 lanes per block, uint2 loads) | **42.3** | **153.2** | at the 150.7 GB/s ceiling |

Repacking at load time (per row: `d[nb]` f16 padded to 16 B, then `qs[nb*16]`
16-byte blocks) is the layout the engine will use. It costs one pass over the
weights at load (~0.3 s for 14 GB at 120 GB/s) and can be cached on disk.

## Why llama.cpp leaves headroom

gemma-4-26B-A4B Q4_0 decode runs at 70.6 GB/s effective against a 121-150 GB/s
ceiling. The gap is structural:

- 30 layers x 8 routed experts = 240 small GEMVs per token (each expert is
  4 MB), each with its own dispatch and poor tail utilization.
- Per-token fixed cost (~2.5 ms of a 25 ms token) from command-buffer waits
  and per-op encoding.
- Dense projections and attention are separate dispatches reading/writing
  intermediate buffers.

## Architecture

- **Host: Blood** (`metal.blood`, `metal_probe.blood`, engine files). Blood
  already owns GGUF parsing, the Qwen tokenizer, chat template, and samplers;
  it compiles natively on macOS arm64.
- **Metal host shim: `mac/metal_ctx.m`** (C ABI, ObjC/ARC). Device, queue,
  shared-storage buffers, zero-copy mmap of GGUF files, runtime MSL
  compilation (`newLibraryWithSource`, no offline Metal toolchain needed),
  compute pipelines, batched command encoding, threadgroup memory, load-time
  repacking.
- **Shaders: `shaders/mac/*.metal`** compiled at runtime (cached to disk later).
- **Weights**: mmap the GGUF, repack quantized tensors at load into aligned
  kernel layouts (per-row scale arrays + 16-byte quant blocks).
- **Token loop**: one command buffer per token, all layers encoded, one wait
  for logits; sampling on GPU or CPU from the shared buffer.
- **MoE**: fused expert dispatch (all top-k experts for a layer in one grid,
  grouped by expert) so a token pays one dispatch per layer, not 8.

## Milestones

- **M0 (done, 2026-12-28)**: Metal shim + Blood bindings + Q4_0 GEMV probe
  (`vein metal-probe info|gemv|gemv-repacked`), verified against CPU
  reference, 153 GB/s repacked. `vein` builds and runs on macOS (Vulkan
  subcommands gated to Linux).
- **M1 (done, 2026-12-28)**: gemma-4-26B-A4B Q4_0 forward pass in
  `gemma4.blood` + `shaders/mac/gemma4.metal`: embedding, per-layer RMSNorm,
  QKV, per-head Q/K norm + V norm, NEOX RoPE (full layers use `rope_freqs`
  proportional factors), sliding-window (1024) and full attention with GQA
  (16/8 and 16/2), KV cache, dense FFN (GELU tanh-approx), MoE router
  (rmsnorm + scale + f32 gemv + softmax top-8 + renormalize), grouped expert
  gate_up/down, layer output scale, tied Q8_0 head, logit softcap 30.
  Verified against llama.cpp (`tools/llama_ref.cpp`, `tools/llama_dump.cpp`):
  layer-0 intermediates match to 1e-5..1e-3, final logits top-10 10/10,
  correlation 0.9956, mean abs diff 0.355 (llama.cpp uses an f16 KV cache).
  Greedy generation matches llama.cpp for 4 tokens, then diverges at a
  near-tie (llama.cpp top-2 gap 0.011).
- **M2 (done, 2026-12-28)**: decode loop with GPU argmax, one command buffer
  per token, fused kernels (QKV, qkv_post = norm+RoPE+KV store, gate_up+gelu,
  router_gemv, norm epilogues, head+softcap). **41.4 t/s** on gemma-4-26B-A4B
  Q4_0 vs llama.cpp 41.5 t/s in the same window (was 25 t/s before fusion).
  Per-kernel bandwidth: head 131 GB/s (DRAM), QKV 126, MoE gate_up 119,
  MoE down 110, O gemv 140, dense gate_up 141.
- **M3 (next)**: prefill GEMM (simdgroup_matrix, 128x128 tiles, fused dequant)
  + flash attention. Current prefill is decode-only (one token at a time,
  ~45 ms/token) vs llama.cpp 1032 t/s pp512. This is the largest remaining
  gap for real use.
- **M4**: Qwen3.6-35B-A3B IQ4_XS kernels (IQ4_XS dequant, GDN/attention
  hybrid), MTP/dflash speculative decode (amortizes the 6 ms head across
  draft tokens), KV quant, batching, HTTP server.

## Notes

- Repacking Q4_0 weights into the aligned layout (d[] + 16-byte qs blocks)
  measured 153 GB/s in the probe but was slightly *slower* in the engine
  (25.9 vs 25.3 ms/token) because the engine's f32 activations and shapes
  favour the original-layout kernel; the repack cache (14 GB, ~2 min build)
  was removed. The probe keeps `gemv-repacked` for reference.
- The `gemma4` subcommands: `logits MODEL IDS.u32 OUT.f32`, `gen MODEL
  IDS.u32 N`, `bench MODEL [reps]`, `bench-kernels MODEL [reps]`, `profile
  MODEL`. `tools/llama_ref.cpp` and `tools/llama_dump.cpp` build against a
  llama.cpp checkout for reference logits and intermediate tensors.

## Commands

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood build phase0.main -o vein

./vein metal-probe info
./vein metal-probe gemv          MODEL.gguf blk.0.attn_q.weight 1000
./vein metal-probe gemv-repacked MODEL.gguf blk.0.attn_q.weight 1000
```

`blood test --engine vm`, `blood check`, `blood lint` are the project gate.
