# [compiler] Lower simd<T, N> lanes to GPU subgroup lanes

**Problem**

Blood's `simd<f32, 8>` / integer vector code lowers to LLVM vector types (`<8 x float>`,
`<8 x i32>`, `<8 x i1>` masks). On a GPU, a natural mapping is one SIMD lane per GPU lane in a
subgroup/wave, but LLVM's SPIR-V and AMDGCN backends do not do this mapping for Blood's vector IR
as emitted. `vein/blood_gpu/lanes.py` rewrites the IR:

- element-wise ops become the scalar op on the lane's own element;
- `extractelement` becomes a subgroup read from lane `base + i` (`OpGroupNonUniformShuffle` on
  Vulkan, `ds_bpermute_b32` on gfx1151);
- `insertelement` becomes a lane select;
- `<8 x float>` phis and blocks are lowered;
- the group mask (`bitcast <8 x i1> to i8`, i.e. `boolx8.any`) becomes 8 subgroup reads ORed
  together (or one ballot shifted to the group's 8 bits), so the whole 8-lane group takes the same
  branch;
- `std.simd` is force-inlined and `slp-vectorizer` runs before lowering because Blood's std writes
  reductions lane by lane (cross-lane reads: q8 136 -> 16 + 8 ballots; rms8/absmax8 -> 16;
  escape8 -> 1 ballot).

Verified on lavapipe and RADV: `k_rms8`, `k_absmax8`, `k_q8` (ggml Q8_0 quantize) and
`k_escape8` (Mandelbrot loop with lane-varying exit) match CPU bit-for-bit; mutants fail.

**Proposed behavior**

- A GPU-target lowering for `simd<T, N>` (N <= subgroup width) mapping lanes to subgroup lanes,
  with `any`/`all` as subgroup ballot, and a documented group width (e.g. N=8 inside a 64-wide
  wave).
- Native lowering of `std.simd` reductions/abs/to_i32/to_f32 on GPU targets so they don't
  scalarize into cross-lane reads (or a documented vectorization pass).
- Keep CPU SIMD lowering unchanged.

**Acceptance**

- `k_rms8`, `k_absmax8`, `k_q8`, `k_escape8` compile without `lanes.py`/`simd_shim.py` and match
  CPU output bit-for-bit on lavapipe and RADV; mutants fail.
- Cross-lane read counts are no worse than the prototype's (q8 <= 16 reads + 8 ballots).
- CPU SIMD tests unchanged.

**Alternatives**

- Keep `lanes.py`/`simd_shim.py` — works on lavapipe/RADV but is a Python IR rewrite tied to LLVM 22.
- Scalarize SIMD on GPU — loses the lane mapping and multiplies cross-lane traffic.

**Likely PR scope**

`compiler/codegen/simd_target.blood`, `compiler/llvm/simd/`, `std/simd.blood` GPU paths, tests.
