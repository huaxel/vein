# R03 — Machine-checked equivalence for GGUF block-dequant math

**Status:** done (2027-01-01). Proof in `tools/quant_equiv.py`; model-versus-code
and model-versus-upstream cross-checks in `tools/quant_crosscheck.py`.
**Gate:** `just quant-equiv` (all stages, with mutation controls).

This is the narrow, verifiable version of the skipped clean-room idea: prove and
anchor bit-exactness of the quantized-inference decode math that `vein` already
implements, rather than rewriting a legacy C library.

## The claim and the links

A quant decode is only as trustworthy as the whole chain, so the work is split
into links, each checked by a different method against a different artifact:

| Link | Method | Evidence |
|---|---|---|
| shipped Blood code ≡ model | execute `libs/gguf_quant` at -O0 and -O3, compare values | cross-check, 154,176 values |
| model ≡ ggml layout spec | SMT proof over all block bytes and indices | 69/69 lemmas |
| spec ≡ upstream ggml | call `dequantize_row_*` from libggml-base | anchor, 77,088 values |
| row dot ≡ exact arithmetic | sum products with Fractions, bound the rounding | 6 cases, within budget |
| `routed_ok` constant ⊇ kernel error | derive the constant from the shader's precision model | 8 widths, ≥2× headroom |
| the corpus reaches what a hand-picked one misses | plant deviations the fixed corpus cannot contain | 4/4 reached and caught |
| gfx1151 lowering ≡ double dequant reference | run the shipped code objects on the GPU | 74 checks, 0 fail |
| that reference ≡ model | transcribe the oracle and compare with the proof | 49,152 weights equal |

The last link exists because every other link is a statement about the *values
it was run on*. A proof over all block bytes says nothing about which blocks the
cross-checks execute, so an equivalence claim needs a corpus whose coverage is
itself argued rather than assumed.

## Link 1: what is proved

`libs/gguf_quant` decodes Q4_K, Q5_K, Q6_K and Q8_0 blocks in f64. Every finite
binary16 scale is an exact dyadic rational; multiplying by `2**24` turns every
decoded value into an integer. The proof stays in quantifier-free bit-vector
arithmetic and is compositional:

| Lemma | Queries | Covers |
|---|---:|---|
| `f16` | 32 | every exponent (0–31) × all 2048 sign/mantissa patterns; production decode equals direct IEEE formula; non-finite patterns rejected identically |
| `unpack` | 8 | packed Q4_K/Q5_K 6-bit scale/min unpack (branchy production vs bit-field gather table) |
| `q4k_q` / `q5k_q` | 16 | nibble + Q5_K fifth-bit extraction per sub-block |
| `q6k` | 8 | Q6_K nibble/2-bit high field and signed scale per half/group |
| `q8_code` | 1 | signed int8 code sign handling |
| `bounds_q4k/q5k/q6k/q8` | 4 | every intermediate stays below `2**53`, so the binary64 operations in the Blood source are exact (no rounding) |
| `check_indices` | 800 positions | element-index arithmetic and byte bounds against ggml loop-layout tables |

Run result: **69/69 lemmas proved (unsat), 7/7 mutation controls caught (sat)**.
The controls mutate one production rule each (f16 subnormal shift, f16 hidden
bit, Q4_K scale unpack shift, Q4_K nibble choice, Q5_K high-bit index, Q6_K
high-field shift, Q8_0 sign extension) and the solver returns a concrete
counterexample for each. The hidden-bit control exists because the cross-check
below caught that bug in an earlier revision of the encoder.

## Link 2: model versus shipped code

A proof about a hand-written encoder is only as good as that encoder's fidelity
to the code that ships. `tools/quant_crosscheck.py` runs the real
`libs/gguf_quant` functions and compares every value with the model on the same
concrete input, in the same scaled-integer domain:

| Lane | Inputs | Values |
|---|---|---:|
| `f16` | all 65536 binary16 patterns (63488 finite) | 63,488 |
| `q4k` | 9 fixed blocks × 256 elements | 2,304 |
| `q5k` | 9 fixed blocks × 256 elements | 2,304 |
| `q6k` | 9 fixed blocks × 256 elements | 2,304 |
| `q8_0` | 9 fixed blocks × 32 elements | 288 |

Both build modes are checked, because the claim is about the binary that
ships. The **-O0 lane** (`--dev`) prints every value and is compared
element by element; the **-O3 lane** (`--release`) cannot print — Blood strips
`dbg` from release builds and says so — so it asserts the same expected
values, one test per 1024-element chunk. A divergence between the two lanes is
therefore either an assertion failure or a dev-lane mismatch, never a silent
pass.

The Blood side is a generated test in a temporary package under `libs/` that
calls the shipped functions through the native engine; the model side is the
same expression tree the proof uses, evaluated by `z3` on constant inputs. The
fixed blocks cover zeros, maximum finite scales, a negative maximum scale,
1.0/0.25, −0.5/0.5, subnormal scales, signed scale bytes, a block whose two
terms differ in exponent (so float32 must round) and the packed scale/min
extremes. `--sweep N` appends N deterministic pseudo-random blocks per format.

The gate runs with `--sweep 8`, which adds 8 blocks per format: 4,352 elements
per K-quant lane, 544 for Q8_0, and **77,088 values per side** (154,176 total).

Result: **all values agree**, and five mutations of the model (f16 subnormal,
Q4_K nibble, Q5_K high bit, Q6_K high shift, Q8_0 sign) are each caught.

## Link 3: the spec versus upstream ggml

Links 1 and 2 both use an "independent layout spec" that was read out of the
ggml block definitions. If that reading were wrong, the proof would still hold —
it compares production against the spec, not against ggml itself. Link 3 removes
that assumption by calling the reference implementation directly.

`tools/ggml_dequant.c` declares the block layouts as opaque bytes, links
`libggml-base` (from the installed llama.cpp), and calls
`dequantize_row_q4_K`, `dequantize_row_q5_K`, `dequantize_row_q6_K`,
`dequantize_row_q8_0` and `ggml_fp16_to_fp32` on the same corpus:

- **f16:** all 63,488 finite patterns match bit-exactly.
- **dequant lanes:** ggml produces float32, not float64, so equality is not the
  expectation. Each product and the final subtract round to nearest, so with
  `eps = 2**-24` and exact scaled terms `T` the accumulated error is bounded by
  `eps * (2|T2| + |T3| + |T2 - T3|) <= 4 * eps * (|T2| + |T3|)`. The lane
  asserts that per-element bound instead of a flat tolerance. With `--sweep 8`
  the worst observed error is **0.24 of the bound** (Q4_K/Q5_K); Q6_K and Q8_0
  happen to stay exact in float32 on this corpus. A control perturbs one value
  by `2**-18` relative and the bound catches it.

## Link 4: the row dot has a certified budget

The dequant lanes pin single weights. The value production actually compares
against GPU kernels is the *row dot*, `q4k_row_dot_abs` and friends, which
sums those products in binary64 and therefore rounds. That path used to be
described only as "tolerance-gated"; `tools/quant_dot.py` replaces the hand
wave with a derivation and an exact check:

- every product is exact — R03's bounds lemma keeps each scaled term below
  `2**53`, and a weight times a finite binary16 activation needs at most 39
  significand bits, so no product rounds;
- the only rounding is the n-1 additions, so recursive summation gives
  `|fl(sum) - sum| <= gamma_(n-1) * sum|p|` with
  `gamma_k = k*eps/(1-k*eps)` and `eps = 2**-53` (Higham, Thm 3.1);
- the exact sum comes from a `Fraction` over the modelled values, so the
  reference is compared against exact arithmetic rather than against another
  float implementation.

| Case | Terms | Error / budget | Budget / `routed_ok` gate |
|---|---:|---:|---:|
| q8_0 | 32 | 0.00e+00 | 1.8e-12 |
| q4k | 256 | 2.8e-03 | 1.5e-11 |
| q4k | 1,024 | 1.8e-03 | 5.8e-11 |
| q5k | 1,024 | 4.3e-03 | 5.8e-11 |
| q6k | 1,024 | 4.0e-03 | 5.8e-11 |
| q4k | 4,096 | 5.6e-04 | 2.3e-10 |

Every case lands far inside its budget (the bound is worst-case; real signs
cancel), and the last column is the answer to "how much of the kernel tolerance
does the reference consume": at a 4096-element K dimension, at most
**2.3e-10** of the `4*mag/2048` gate. The gate is therefore dominated by the
kernel's f16 weight rounding and f32 accumulation, which is what makes it a
meaningful kernel test. The invariant is recorded next to the constant in
`libs/gguf_quant/q4k.blood`.

### The other half: is the constant big enough?

Bounding the reference says nothing about whether `4*mag/2048` is the right
size for the kernel. `shaders/routed_q4k.comp` — the kernel
`run_routed_probe` actually gates — dequantizes each weight in f32, stages it
as `float16_t`, multiplies f16 by f16, and accumulates in
`coopmat<float, ... gl_MatrixUseAccumulator>`. Relative to `mag = sum|w x|`
that leaves three error sources:

| Source | Bound |
|---|---|
| weight rounded to f16 | `2**-11` (round-to-nearest) |
| n-1 f32 additions | `gamma_(n-1)` with `u = 2**-24` |
| f32 store of the result | `2**-24 * \|sum\| <= 2**-24 * mag` |

So the constant is not arbitrary: `4/2048 = 2**-9` is exactly **four times the
f16 rounding floor**, and the spare three quarters pay for f32 accumulation.

| K dimension | Kernel needs | Headroom |
|---:|---:|---:|
| 256 | 5.04e-04 | 3.88× |
| 1,024 | 5.49e-04 | 3.56× |
| 2,048 | 6.10e-04 | 3.20× |
| 2,816 (Gemma-4 `n_embd`) | 6.56e-04 | 2.98× |
| 4,096 (Qwen4 `n_embd`) | 7.32e-04 | 2.67× |
| 5,120 (Qwen4 FFN) | 7.94e-04 | 2.46× |
| 5,632 (Gemma-4 FFN) | 8.24e-04 | 2.37× |
| 8,192 | 9.77e-04 | 2.00× |

The largest width the gate covers is **24,540 terms**, so every width here has
at least 2× margin and the gate is tight enough to be a real test.

The derivation also pins down where the gate stops applying, which matters
because vein has kernels on the other side of that line. The **Metal down
kernels** (`moe_down_grouped_tensor16` / `moe_down_grouped_tensor`) take their
destination cooperative tensor as `half`, so they accumulate in f16. At
K = 5,632 the first-order bound `gamma_(n-1)` with `u = 2**-11` already
satisfies `(n-1)*u >= 1`, i.e. it is vacuous: worst-case error is of order
`mag` itself, three orders of magnitude past this gate. Those kernels are
therefore graded by the synthetic real-weight Metal parity test
(`tol = 0.02 + 0.01*\|ref\|` per element) and by end-to-end logits parity, not
by `routed_ok`; applying `routed_ok` to them would be unsound. The tool
asserts that boundary (an f16 accumulator is uncovered at every gated width) so
the distinction cannot quietly disappear.

Because the derivation depends on the shader's precision model, and not on a
comment, `quant_dot.py` also reads `shaders/routed_q4k.comp` and fails if it
loses the f32 output buffer, the f16 weight staging, or the f32 accumulator, or
if an f16 accumulator appears in the gated kernel. Controls replace the
accumulator with `float16_t` and require the premise check to notice.

The generated test prints each result as `hi*2**32 + lo` because the
`2**24`-scaled value overflows i64 above roughly 1e14; splitting it recovers
the binary64 result exactly. A control shifts one printed sum by four times its
budget and the check catches it in every case.

## Link 5: the corpus itself

The cross-checks run on a fixed list of nine blocks per format plus
pseudo-random ones. That list is broad but it cannot say what it misses. So the
last link is a corpus built to be *dense where the model branches*, with the
same comparison and the same upstream anchor applied to it.

`tools/quant_fuzz.py` builds blocks from the proved model's own byte layout
(the scale halves, the packed scale/min bytes, the quant bodies) and fills each
region with a boundary vocabulary:

| Region | Values |
|---|---|
| f16 scale / min | `0x0000`, `0x8000`, first two subnormals, `0x03FF` (largest subnormal), `0x0400` (smallest normal), `0x0401`, `1.0`, `-1.0`, `0x3555`, largest finite both signs |
| packed scale/min bytes | `0x00`, `0xFF`, `0xAA`, `0x55`, `0x0F`, `0xF0`, `0xC5`, `0x2F`, `0x47`, `0x80`, `0x7F`, `0x3F`, `0xC0`, `0x01` |
| quant bodies | `0x00`, `0xFF`, `0xAA`, `0x55`, `0x0F`, `0xF0`, `0x33`, `0xCC`, `0x80`, `0x7F`, `0x01`, `0xFE`, `0x1F`, `0x2F` |

Five strategies cycle: full vocabulary, one sparse element against zero
neighbours, alternating nibble phase (`0xAA`/`0x55`, `0xF0`/`0x0F`) so nibble
order is exercised rather than assumed, uniform random bytes with finite scales
as the control for "structured" itself, and mutation of an earlier vocabulary
block. The scale field is additionally swept by block index, so every boundary
value appears combined with every strategy instead of whenever the stream
happens to draw it. Blocks are generated by a fixed LCG, so a mismatch
reproduces anywhere.

**What the extra density buys, stated as a test.** Four controls plant a
deviation on a block class the fixed corpus provably does not contain. The tool
asserts both halves: that the fixed corpus has zero blocks of that class, and
that after planting the comparison reports the mismatch. If the fixed corpus
ever reaches one, the control fails rather than silently proving nothing.

| Control | Fixed corpus | Adversarial corpus |
|---|---:|---:|
| q4k: smallest normal scale with `0x2f` in `qs` | 0 | 2 blocks (epoch 1) |
| q5k: smallest normal scale with `0x2f` in `qh` | 0 | 2 blocks (epoch 1) |
| q6k: smallest normal scale with `0x2f` in `ql` | 0 | 1 block (epoch 2) |
| q8_0: second subnormal scale with `0x2f` in `qs` | 0 | 2 blocks (epoch 1) |

Under it: **153,600 values agree** (76,800 through the shipped code, 76,800
through upstream ggml), worst difference `0` against the model and at most
`0.250` of the derived float32 bound against ggml — the same ratio the fixed
corpus reaches. No disagreement was found in the shipped code or in ggml, so
this link adds coverage, not a failure.

The honest reading is asymmetric: agreement on a denser corpus raises
confidence that the model and the code agree near every branch boundary, but it
is still sampling. What is *proved* remains link 2. What is *argued* here is
that the sampled region now includes the boundary combinations a reviewer would
ask about, and the argument is executable.

## Link 6: the lowering, on the hardware

Links 1 to 5 are about the source. `just kernels-verify-remote` copies the tree
to the gfx1151 host, builds the pure-Blood kernels there, and
`blood_gpu/verify_pure.sh` loads each AMDGPU code object and compares its output
with a double-precision dequant reference computed inside
`blood_gpu/native/run_native.cpp`.

On 2027-01-01 that lane ran on `fram` (gfx1151, ROCm 7.2.4 from nixpkgs):
**74 checks PASS, 0 FAIL**, including the q4_K/q5_K/q6_K GEMM kernels and their
f16 variants, the down-projection kernels, and the MoE chains.

The lane now refuses a fallback. The FFN host warns and runs Gufo when a kernel
is missing or has the wrong kernarg size, which produced a passing line that
graded the fallback rather than the kernel: the Q5_K gate layer was never
executed here while the lane still reported `fails=0`. Every kernel the host can
load is mapped now, and any fallback fails the lane. With the kernel actually
loaded, the Q5 chain passes with the same statistics it showed against the
fallback (`bad=0 max_ulp=1 ulp_diffs=8`), which is the cross-check one would
want but is not what the old line proved.

| Kernel | Shape | bad | max_err | max_mag |
|---|---|---:|---:|---:|
| `q4kgemm` | 64x64x256 | 0 | 5.44e-05 | 2.04e+03 |
| `q6kgemm` | 64x64x512 | 0 | 2.11e-04 | 7.09e+03 |
| `q4kf16gemm` | 256x64x256 | 0 | 0.101 | 1.38e+03 |
| `q6kf16gemm` | 128x128x256 | 0 | 0.193 | 2.74e+03 |
| `q6kf16gemm_h` | 128x128x256 | 0 | 0.327 | 2.74e+03 |
| `w8a8_hcdown` | 256x96x512 | 0 | 0.0151 | 34.4 |

The gate is `err <= 1e-4*mag + 1e-5` per output, where `mag` is the sum of the
absolute products. The f32-accumulating variants land three to four orders
inside it (`q4kgemm` at 2.7e-8 of `mag`); the `_h` variants, which write f16
output, land at about 1e-4, which is the same boundary link 5 records for f16
accumulation.

### The oracle has to be the same arithmetic

"That the kernel passes" means only what the reference means. So
`tools/quant_gpu_ref.py` transcribes that reference and its corpus generator
(xorshift64, same seeds, same draw order) and then:

* **reproduces the corpus fingerprint** the hardware printed: `max_mag`
  2.04e+03 for `q4kwmma` 64x64x256 and 7.09e+03 for `q6kwmma` 64x64x512. A slip
  in the transcription of the generator or of the reference changes these, so
  they cannot pass silently;
* **compares all 49,152 reference weights with the proved model**, exactly, in
  the scaled-integer domain (16,384 for q4_K, 32,768 for q6_K): every one is
  equal;
* **catches a model mutation per format** (`q_nibble`, `q6k_qh_shift`), so the
  comparison is known to be sensitive.

That closes the chain on hardware: code object output ≡ harness reference ≡
proved model ≡ ggml.

The Vulkan half has its own hardware run: `just kernels-verify-vulkan-remote`
builds the cooperative (`coop`) SPIR-V kernels and runs them through RADV on
the same gfx1151. **12 checks PASS, 0 fail** (blocksum, blocksum_wave, i8gemm,
rmsnorm, f32gemm, f32sum at two shapes each), which is the Vulkan lowering
checked on hardware rather than on lavapipe. Those kernels do not carry the
dequant, though: the dequant lives in the `wmma` kernels, and LLVM SPIR-V has no
cooperative-matrix support, so there is no SPIR-V form of the dequant to compare.

### The derived gate, measured on a real kernel

Link 5 derived `routed_ok`'s constant from a precision model. `just
routed-probe-remote` runs the kernel it grades, `shaders/routed_q4k.comp`, on
gfx1151 against a synthetic expert tensor written by
`tools/synth_routed_gguf.py`, so the derivation can be compared with hardware:

| Corpus | Sampled outputs | worst `|err|/Σ|wx|` | gate |
|---|---:|---:|---:|
| realistic weights (`d ≈ 2**-10`) | 512/512 pass | 4.25e-5 | 1.95e-3 |
| boundary quant bytes, f16-safe scales | 512/512 pass | 4.60e-5 | 1.95e-3 |
| boundary corpus, `d` = largest finite f16 | 54/512 | — | — |

Every shipped variant was checked, not just the one the sweep uses: v1 BM=64 at
4.25e-5, v2 BM=64 at 3.31e-5, v2 BM=128 at 4.04e-5 and v2 BM=256 at 3.64e-5, all
512/512. At K=2048 the kernel spends 2.2% to 2.9% of the budget the derivation
allows. That is the first hardware measurement of that constant. The f16-range
boundary below belongs to the staging rather than to a variant: the same corpus
fails v1 with 458 non-finite samples and v2 with 473.

The single width above is not the claim, so the same probe was run at every
width vein actually uses. The derived bound is worst case (first-order, every
term adversarial) and grows with the term count, while the measured error falls
because it is normalised by Σ|w·x|, which grows faster than the rounding does:

| K | derived worst case | measured | measured / gate |
|---:|---:|---:|---:|
| 256 | 5.04e-4 (3.88x headroom) | 9.52e-5 | 20x |
| 512 | 5.19e-4 (3.76x) | 8.02e-5 | 24x |
| 1,024 | 5.49e-4 (3.56x) | 5.57e-5 | 35x |
| 2,048 | 6.10e-4 (3.20x) | 4.25e-5 | 46x |
| 4,096 | 7.32e-4 (2.67x) | 2.69e-5 | 73x |
| 5,632 | 8.24e-4 (2.37x) | 2.23e-5 | 88x |
| 8,192 | 9.77e-4 (2.00x) | 1.76e-5 | 111x |

The two trends point opposite ways, which is the useful part: the derivation has
the *least* margin exactly where the kernel has the *most*. Across 256 to 8,192
terms the measured error falls by 5.4x, close to the 1/sqrt(K) a random-walk
error model predicts (5.66x), so the gate is not being approached from either
side. `just routed-widths-remote` re-runs this sweep.

**Where the gate stops.** The third row is the domain edge. Link 5's derivation
covers f16 *rounding* of the staged weights, not f16 *range*. The boundary corpus
puts the largest finite binary16 in the scale field, so dequantised weights reach
**6.6e7, 1008× the f16 maximum**, and the kernel's `shared float16_t` staging
overflows: 458 of 512 sampled outputs are not finite. Real GGUF scales sit near
1e-3, so this is out of domain rather than a regression, but it is now measured
rather than assumed.

It also exposed a reporting weakness, now fixed. The report's
`max |err|/sum|wx|` never reflected those failures because NaN never exceeds a
running maximum: the failing run printed a reassuring 7.55e-5 next to `FAIL`.
`routed_probe.blood` counts non-finite sampled outputs and prints the count, so
458 NaNs can no longer hide behind a small ratio.

### Link 7: the Metal oracle

Metal is the other target machine, and its parity numbers come from
`just check-metal`, which compares the shipped `q_gemv_*` kernels with
references computed inside `tools/metal_check.m` (`ref_q6k_row`,
`ref_iq4xs_row`). The same question applies: is that oracle the arithmetic this
document proves?

`tools/quant_metal_ref.py` transcribes `ref_q6k_row` — which addresses the block
by half, quarter and lane, a different formulation from the one used here and
from the one in the gfx1151 harness — and compares every weight with the proved
model: **7,424 weights over 29 blocks, all equal**, with the directed extremes
(all-zero body, all-0xFF body, largest finite and smallest subnormal scale) and a
control that the comparison catches a model mutation (on block 1; block 0 does
not expose it, so the control tries several).

Three independent formulations of the Q6_K layout now agree with the proof: this
one, the gfx1151 harness reference, and the Blood source itself.

Two things this does not give:
- **No hardware number is re-derived.** The transcription is checked against the
  proved model, not against a value the Metal suite printed, so if `ref_q6k_row`
  changes, this anchor drifts instead of failing. The mitigation is that the
  Metal suite still has to pass, so a changed reference shows up as a parity
  failure rather than a silent divergence.
- **IQ4_XS is unanchored, and not for a small reason.** `ref_iq4xs_row` is
  graded by `check-metal`, but link 1 proves only Q4_K/Q5_K/Q6_K/Q8_0. Reading
  the three implementations, the chain is three hops rather than one: the GGUF
  block is repacked by a Metal kernel (`p_repack_iq4xs` in `qwen.blood`) into the
  split layout the GEMV consumes (a `qs` plane plus 6-bit scale headers), and the
  harness reference decodes *that* layout. So anchoring it needs the repack
  proved value-preserving, not just the decode formula, and the decode itself
  exists twice: `iq4nl_row` in `gufo_host/host/layer.blood` is IQ4_**NL** (18-byte
  blocks, the -127..113 book), a different format from IQ4_XS. That is the work
  item, stated with its size.

**What this does not establish.** The quant check is a tolerance comparison over
the shapes `verify_pure.sh` lists and the blocks the fixed xorshift corpus
draws, not a proof about every shape or every block. Metal is a separate lane
(`just check-metal`), graded by its own synthetic-tensor parity suite.

## Result

```
just quant-equiv      # 69/69 lemmas, 7/7 proof controls
                      # 231,264 values: 77,088 at -O0, 77,088 at -O3,
                      #                  77,088 upstream ggml
                      # 7/7 cross-check controls (incl. a one-unit release assert)
                      # 6 row dots inside budget (both lanes), 7/7 controls
                      # gate: 8 widths covered with >=2x headroom, 3/3 controls
                      # fuzz: 153,600 values, 4/4 boundary controls
                      # gpu oracle: 2 shapes, 49,152 weights equal the model
                      # metal oracle: 29 blocks, 7,424 weights equal the model
just kernels-verify-remote   # gfx1151: 74 checks PASS, 0 FAIL
just kernels-verify-vulkan-remote  # gfx1151 RADV: 12 checks PASS, 0 FAIL
just routed-probe-remote     # routed kernel: 512/512 pass at 4.25e-5 of mag
just routed-widths-remote    # K=256..8192: every width passes, 20x to 111x under the gate
```

### Evidence from the cross-check

The first run of link 2 failed: every normal binary16 scale decoded to exactly
half the correct value, and all four formats inherited the factor of two. The
cause was in the *proof encoder*, not in Blood: the IEEE hidden bit was added as
`(bvadd (_ bv1024 10) m)`, which wraps in 10-bit arithmetic, so every normal
exponent modeled as 0 and the `f16` lemma degenerated to `0 = 0` while still
reporting success. Fixing the add to run in the widened type made the proof
meaningful, and the old encoding is now a mutation control (`f16_hidden`) that
the lemma catches. This is why the model is executed against real code rather
than trusted on its own.

## Limits

- The proof covers the **source**; link 2 samples that source through the native
  engine at both -O0 and -O3, which is a real check on optimization but not a
  proof about every backend.
- Link 6 runs the AMDGPU code objects on gfx1151 and compares them with a
  double dequant reference, so the *lowering* is checked on the hardware vein
  targets. It is a tolerance check on the shapes that script lists, it covers
  the `wmma` kernels only (they have no SPIR-V form), and it says nothing about
  Metal, which has its own lane.
- The routed probe measures one width (K=2048, 8 blocks) and two corpora. It
  shows the derived gate has 45x of headroom in practice and that the kernel
  overflows f16 for weights beyond about 1e5, not that other widths behave the
  same.
- The -O3 lane reports at chunk granularity (1024 elements) because release
  builds print nothing; re-run without `--release` to localise a failure.
- Link 2 samples the block space (9 fixed blocks per format, more with
  `--sweep`), so it is evidence of fidelity, not a proof of it. Element indexing
  is fully exercised (all 256 `k` per block); the packed scale bytes are only
  those of the corpus.
- Link 5 makes that corpus boundary-dense and says which class of block each
  control occupies, but it is still a sampler. It covers every scale boundary
  combined with five structural strategies; it does not enumerate all
  `2**256`-scale block combinations, and the vocabulary is a chosen list, not a
  derivation of "extreme".
- Link 3 pins ggml to float32 precision by construction. Agreement there cannot
  distinguish two implementations that both round the same way; it anchors the
  layout and the arithmetic, not every bit of the f64 result.
- Link 3 follows whatever `libggml-base` is installed; record its version with
  any claim. The run reported here used `libggml-base.1.3.0` from the
  `llama-cpp-1.2.0` Nix package, which is the baseline copy on this host.
- The row dot is bounded, not bit-exact: link 4 certifies how far the reference
  can drift from exact arithmetic, and shows that drift is negligible against
  the kernel gate, but a reordered summation would need its own budget.
- The gate derivation assumes the accuracy model the gated shader has: f16
  weight rounding with an f32 accumulator. It is not a statement about kernels
  built differently — the Metal down kernels accumulate in f16 and are therefore
  outside it, graded by real-weight parity instead. Any new kernel must be
  matched to the model before `routed_ok` is used on it.
- The derivation is worst-case and per-element; it says the gate cannot be
  exceeded by rounding alone, not that a given kernel's observed error is that
  large. Link 6 measures it: 20x to 111x below the gate across K = 256..8192,
  with the observed error falling as 1/sqrt(K) while the bound rises.
- Quant **encoders** are not covered (dequant and the dot are the parity paths).

## Run

```sh
just quant-equiv                    # proof + both cross-checks, with controls

# or by hand (z3 is external; on Nix: nix build --print-out-paths nixpkgs#z3)
Z3_BIN=$(nix build --no-link --print-out-paths nixpkgs#z3)/bin/z3
python3 tools/quant_equiv.py --z3 "$Z3_BIN" --self-test
python3 tools/quant_crosscheck.py --z3 "$Z3_BIN" --self-test --sweep 8 --ggml
python3 tools/quant_crosscheck.py --z3 "$Z3_BIN" --sweep 64     # wider corpus
python3 tools/quant_fuzz.py --z3 "$Z3_BIN" --self-test --ggml   # boundary-dense
python3 tools/quant_fuzz.py --z3 "$Z3_BIN" --blocks 32 --epochs 3 \
  --seed 0xbeef --self-test   # 76,800 values on a second seed, controls still caught
python3 tools/quant_gpu_ref.py --z3 "$Z3_BIN" --self-test --fingerprint  # whole shapes
just routed-probe-remote          # the routed shader on gfx1151, both corpora
python3 tools/quant_metal_ref.py --z3 "$Z3_BIN" --self-test   # Metal Q6_K oracle
just routed-widths-remote         # the same at K = 256..8192, every width must pass

# plumbing-only unit tests; the solver/oracle comparisons need Z3_BIN set
Z3_BIN="$Z3_BIN" python3 -m unittest discover -s tools -p 'test_quant*.py'
```

`--ggml` needs a `libggml-base` that exports the dequant entry points; pass
`--ggml-lib PATH` or set `GGML_BASE_LIB` if it is not in the Nix profile.
Without `Z3_BIN` (or `z3` on PATH) the unit tests skip the solver run and only
check the index tables, query generation and output parsing. `just check` stays
GPU-free and toolchain-light: it runs those unit tests but not `quant-equiv`.
