# [pkg/verify] Model-checked admission policy example (`verify.spec` + mutation gate)

**Problem**

`pkg/verify` documents `Model<S, A>`, `Spec.explore`, `liveness`, `refine`, and `verify.breaks`, but there is no small, end-to-end example that shows how to model a *real* resource-admission policy with budget invariants, mutual exclusion, and a planted-bug mutation gate that proves the checker catches regressions.

**Proposed behavior**

Add a `pkg/verify` example/test package (or `examples/verify-pack-policy/`) modeling a packed-prefill admission policy:
- Pure functions `pack_policy(active, prefilling) -> (allow_pack, min_group)` and `pack_eligible(base, n_prompt, total)` (96..4096 token window, one 4096-token pass budget, idle requires a pair, busy may overlap a single prompt with decode, packed passes never run while the chunked path owns the buffer).
- Finite `Model<State, Action>` with `Arrive`, `DecodeStart/End`, `ChunkedStart/End`, `PackOne`, `FinishPass`; safety invariants `pass_budget`, `pbuf_exclusive`, `pack_consistency`.
- `Spec.explore(.{ deadlock: true })` proves no deadlock and no invariant violation; `verify.breaks` mutation gate proves a planted removal of the budget check is caught as `pass_budget custom:pass over budget`.

**Acceptance**

- `caps: []`, zero FFI, pure `try_*`/asserting driver split honored.
- Exhaustive `Proved` verdict on a bounded model, `BreakVerdict.Caught` on the mutant, `blood check` + `blood lint` + `blood test --engine vm` clean.
- Double as a documented pattern for "ship the model with the library" in `pkg/verify/README.md`.

**Likely PR scope**

`pkg/verify/examples/pack_policy.blood` + `*_tests.blood`, `pkg/verify/README.md` example section.

**Status (2026-12-30):** implemented locally in `libs/pack_policy/` (`namespace vein.pack_policy`), **4/4 colocated VM tests**, `blood check` + `blood lint libs` clean. The model caught a real policy subtlety while being written: `min_group` gates *forming* an idle pass, not *finishing* an already-admitted pass, which otherwise leaves a busy-formed single prompt stalled when decode ends. `gufo_host/host/serve_multi.blood`'s `m_pack_policy`/`m_pack_eligible` now delegate directly to this library, so the `verify.spec` proof covers the actual serving code rather than a parallel copy.
