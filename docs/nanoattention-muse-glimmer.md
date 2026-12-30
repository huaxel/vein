# nanoattention Muse-Glimmer claims: M5 head-to-head

Reference: [justrach/nanoattention](https://github.com/justrach/nanoattention)
(`v0.3.92`, commit `34a0a5c`) and the 2026-12-29 thread claiming
Muse-Glimmer-1.5-30B on one M3 Ultra at 237.4 tok/s for 8 users (+48.8% over
Splash 1.9.1), 2.7x faster than MLX DFlash2, 180.4 tok/s peak for one user, and
a 445 KB runtime binary.

Version note: `v0.3.93` (`c79e36a9`) was released later that day with Metal 4
8-row tile and DFlash2 rollback fixes. Its release notes report about 0.5% lower
M3 Ultra DFlash2 decode throughput and ship a 488,528 B `nano-glimmer` binary
(v0.3.92 was 455,504 B). The measurements below are against `v0.3.92`, the
version cited in the thread; they have not been repeated on `v0.3.93`.

## What was checked

- Downloaded the released `nano-glimmer` binary (`455,504 B` = 444.8 KiB) and
  compiled its Metal 3.2/4.0 shaders from the tagged source. This confirms the
  445 KB size claim.
- Compared it with Splash on the same M5 (Mac17,3, 10-core GPU, 32 GB, macOS
  27.3, 153 GB/s nominal bandwidth), same `meta-models/Muse-Glimmer-1.5-30B-INT4`
  snapshot and `Muse-Glimmer-1.5-30B-INT4-assistant` draft, exact `math_128t`
  29-token prompt, greedy 128 tokens, temperature 0, unique per-lane
  `cache_salt`.
- Splash builds: current `1.9.3` (`0f6074d4`, main checkout), and the exact
  tweet baseline `1.9.1` (`4250b866`) built from tag in a temporary worktree.
- Splash client decode is `sum(gen-1) / (max_end - min_first)` across streams;
  `srv` is the server's own `sum(predicted_per_second)`. B=8 uses eight
  barrier-synchronised concurrent SSE requests and `--max-concurrent-requests 8`.

Host was shared with another agent running vein Gemma-4 benchmarks, so macOS
load average moved between 2.6 and 16 during the session; absolute fanless-M5
numbers drifted 20-50% with load/thermal state. Cross-check ratios with that in
mind.

## Results (tok/s, M5 base)

| Engine / mode | B=1 | B=8 aggregate | Notes |
|---|---:|---:|---|
| nano-glimmer DFlash2 (INT4 draft, auto K=8) | **39.8-40.1** quiet; 32-35 loaded | - | prefill 207-209 ms; 5.77 accepted/step; 16,236 MiB Metal |
| nano-glimmer AR (`--no-draft`) | - | **63.6** quiet; **45.1** loaded | 7.95 / 5.64 tok/s/lane; 16,340 MiB |
| Splash 1.9.1 (`4250b866`) GPU-only | 31.1-36.2 | 72.5-89.7 (median 84.7) | `--disable-ane`; see caveat below |
| Splash 1.9.3 (`0f6074d4`) GPU-only | 49.3-51.1 | 142.7-143.4 | `--disable-ane` |
| Splash 1.9.3 default (ANE FFN split) | **50.4-50.6** | **161.6-174.6** | server-reported 180-193 |

Quiet-window load was ~2.8-3.6; loaded runs were load ~4.5-5.5. Splash 1.9.1
default (ANE) warmup did not complete within the server's ReadyEvent timeout
while the host was busy, so its numbers use `--disable-ane`. On 1.9.3 the ANE
split changed B=1 decode negligibly and raised B=8 decode by 13-22%, so the
1.9.1 GPU-only result is conservative for Splash.

## Conclusions

- **The +48.8% B=8 lead does not reproduce on M5.** That headline is an M3 Ultra
  result vs Splash 1.9.1. On M5, Splash 1.9.1 GPU-only already leads nano's
  best B=8 mode (AR), and current Splash 1.9.3 leads by ~2.6-2.8x in a quiet
  window.
- **B=1 ordering depends on Splash version.** Nano DFlash2 beats exact Splash
  1.9.1 by ~10-25% in our paired windows (consistent with nano's own smaller
  B=1 claims), but Splash 1.9.3 is ~25% faster than nano. This matches Splash's
  1.9.2 release notes (+42% Muse-Glimmer writing on M5 Max, +36% on M5 Pro) and
  its new INT8-input path on M5.
- **B=8 nano DFlash2 was not competitive.** In one shared-host run with
  `--batch 8 --tree-size 2 --draft` it measured 8.4 tok/s (18,327 MiB); nano's
  own hillclimb also finds AR is its best B=8 mode. The B=8 comparison
  therefore uses nano AR.
- **Hardware scaling differs.** Nano's B=8 AR is close to the M5 DRAM ceiling
  (~16,300 MiB allocation read 128 times in 16 s = ~130 GB/s, at the
  121-151 GB/s measured M5 read ceiling), so it scales strongly with GPU size;
  Splash reduces decode steps with DFlash2 at B=8 and uses the M5
  INT8/TensorOps path.

## What is useful for vein's Mac engine

1. **Speculative/batched decode is the B=8 lever.** Both engines read the dense
   30B weights once per verify step; Splash's B=8 throughput comes from doing
   fewer steps (DFlash2) and fast batched matmuls, not from lower precision
   alone. Vein's Mac engine needs batched decode plus a tree/DFlash policy that
   changes K with batch width (as nano does: K=8 at B=1, K=4 at B=2, AR or K=2
   at B=8).
2. **ANE FFN offload is worth a small but real B=8 gain** (+13-22% on Splash
   1.9.3, no B=1 decode change). This is a candidate after vein's GPU prefill
   gap is addressed.
3. **Benchmark hygiene matters more than usual on fanless M5.** Pin baseline
   commits, record load/thermal state, warm up, compare client and server
   metrics, and recheck the pair in the same window; the M3 Ultra and M5
   orderings legitimately differ.
