# Blood host on Gufo's HIP prefill kernels

Tests Blood as an engine host with the GPU code held constant: a Blood host and
a C++ control make the same calls into the same shared library.

- `build.sh OUT` compiles eight files (seven from Gufo, pinned at `072d5398`, plus
  `shim.cpp`) with Gufo's flags. Gufo's checkout is only read. The kernels need
  nothing from the rest of its engine.
- `shim.cpp` gives C names to the C++ functions. HIP's own API is already C
  and is called from Blood directly.
- `host/host.blood` reads the GGUF, owns device memory, builds the routing and
  tile maps, launches, times and checks.

```sh
gufo_host/build.sh /tmp/gh        # BLOOD_CC must be set
LD_LIBRARY_PATH=... /tmp/gh/blood-host MOE_SHARD DENSE_SHARD 2048 300
```

Checks (4,096 samples per kernel, on real Qwen4 weights): MoE gate+up+SwiGLU
against the Q4_K reference; dense Q8_0 against the exact int8 codes Gufo wrote,
within 1e-5 of sum|wx|, with each code at most half a step from its input. A
wrong-row reference must be rejected. Output hashes must match the control.

## One whole layer

`host/layer.blood` runs layer 0 (hyper-connection mixers, gated delta net,
router, shared expert, routed experts) from token ids to the updated residual.

```sh
gufo_host/build-reference.sh /tmp/gh     # CPU only; needs cargo
/tmp/gh/layer-ref SHARD 1 tokens.i32 /tmp/gh/ref f32
/tmp/gh/blood-host layer SHARD tokens.i32 N /tmp/gh/ref /tmp/gh/ref
```

The reference is Gufo's scalar CPU model, written apart from its GPU kernels.
The error is measured per token against what the layer changed. It fails above
0.0199 (median) or 0.167 (worst token). At least 1,024 tokens. The residual
stays F32; Gufo's own prefill uses BF16 between layers.

Limits: one layer, from an empty state; no attention or n-gram (PLE) layer. Built with nixpkgs' ROCm 7.2.4,
not the ROCm 10 that Gufo ships with. Results are in the phase-1 experiment.
