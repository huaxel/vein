#!/usr/bin/env python3
"""G1: best-case time for the non-matrix part of a Strix Halo `pp4096` pass.

A `vein-host-check` pass at 4,096 tokens takes 1,082 ms of kernel time on
`gfx1151`. Dense and MoE matrix kernels are 756 ms of it; the other 326 ms
splits into mixers/combine 145, GDN 75, attention 59 and other 47 (recorded in
`docs/roofline.md` section 1). Beating Gufo by 1.5x needs a 721 ms pass.

This tool gives every non-matrix kernel a byte count, a FLOP count and a
best-case time from the measured roofs, so the 326 ms can be compared with its
floor instead of guessed at. Shapes come from the prefill source
(`gufo_host/host/model.blood` and `layer.blood`); the roofs come from
`docs/roofline.md` section 0:

  * `B_DRAM` 222.7 GB/s  - the copy ceiling measured by `vk-probe`.
  * `B_LLC`  1064.5 GB/s - the 16 MiB cache slope measured by `read-bw`.
  * `C_LLC`  32 MB       - Infinity Cache.
  * `P_wmma` 54.5 TF     - FP16 WMMA, measured by `vein coop-probe`.
  * `P_shader` 27.25 TF  - derived, not measured: assumed to be half the WMMA
    peak, i.e. RDNA3.5 issues twice the vector F32 FMA rate on the matrix cores.
    It matters only where a kernel has no matrix work worth counting.

Usage::

    python3 tools/prefill_floor.py

The tool needs no GPU. Every number it prints is arithmetic over recorded
measurements and source shapes; nothing here is a new measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------
# Measured hardware roofs (docs/roofline.md section 0)
# --------------------------------------------------------------------------
B_DRAM = 222.7e9        # bytes/s, copy ceiling
B_LLC = 1064.5e9        # bytes/s, 16 MiB cache slope
C_LLC = 32 * 1024**2    # bytes, Infinity Cache
P_WMMA = 54.5e12        # FLOP/s, measured FP16 WMMA peak
P_SHADER = P_WMMA / 2   # FLOP/s, derived: vector F32 = half the WMMA rate

# --------------------------------------------------------------------------
# Model geometry (gufo_host/host/layer.blood:31-34, model.blood:42-48)
# --------------------------------------------------------------------------
HID = 2048              # hidden width
HC = 8192               # 4 streams x 2048, the residual width
RANK = 256              # mixer low rank
USED = 8                # routed experts per token
EXPERTS = 256
LAYERS = 40
GDN_LAYERS = 30         # model.blood:169  linear = (il + 1) % 4 != 0
ATTN_LAYERS = 10
TOKENS = 4096

QROW = 4096             # attention row: 16 heads x 256 (model.blood:416)
KVROW = 512             # 2 KV heads x 256 (model.blood:420)
MASK_WORDS = 256        # model.blood:46; a 32,768-token cache in 4-token blocks
RATIO = 4               # indexer tokens per block (shim.cpp:450)
IDX_HEADS = 4
IDX_DIM = 128
SEL_BLOCKS = 512        # kBudget / kRatio: 2,048 visible keys per sparse row
SSM_ROWS = 12288        # [qkv|z] projection rows (model.blood:407)
GDN_OUT = 4096          # GDN value width, 32 heads x 128
INJECT_PARTS = 2        # HcInjectPartsVec4(2048) = Blocks(512), 256 threads

MIB = 1024**2

# --------------------------------------------------------------------------
# Recorded times: docs/roofline.md section 1 (rocprofv3, 3 passes, 2026-12-30)
# --------------------------------------------------------------------------
MATMUL_TFLOP = 23.5842  # dense + routed MoE, N = 4,096
MATMUL_MS = 756.1       # dense 492.3 + routed MoE 263.8
RECORDED_MS = {
    "dense": 492.3,
    "moe": 263.8,
    "mix": 144.5,
    "gdn": 74.5,
    "attn": 59.3,
    "other": 47.3,
}
RECORDED_TOTAL_MS = sum(RECORDED_MS.values())  # 1081.7, the "1,082" pass

# The same document prints, elsewhere in section 1, a second split of the mixer
# kernels and a named subset of the glue. They disagree with the group table
# above, so both are kept and both are printed.
RECORDED_MIX_ALT_MS = {"HcCombineMoeF16": (93.6, 37), "HcCombineVec4": (40.5, 38)}
RECORDED_OTHER_NAMED_MS = {
    "RmsNorm": 7.7,
    "QuantizeQ8Tiled": 5.4,
    "RouterTopK": 4.5,
    "Narrow": 4.0,
    "PleInject": 2.4,
    "Swiglu": 1.3,
}

RATE_TODAY = 31.0       # measured: 23.5842 TFLOP / 756 ms
RATE_BEST_DENSE = 41.0  # RF-06: q8f16reg on ssm_out/mix_out, the best here
RATE_CEILING = 54.5     # measured WMMA peak

TARGET_MS = 721.0       # 1.5x Gufo


def padded(n: int, m: int = 128) -> int:
    """Round n up to a multiple of m."""
    return (n + m - 1) // m * m


def q8_tiled_bytes(batch: int, k: int) -> int:
    """Bytes of the tiled Q8 activation layout (kernels.hip.cpp:2032-2039).

    (padded(batch, 128) / 16) tiles of (k / 32) blocks, 576 bytes per block.
    """
    return (padded(batch) // 16) * (k // 32) * 576


def rows(n: int, width: int, elt: int) -> int:
    """Bytes of n rows of width elements of elt bytes each."""
    return n * width * elt


Q8_HC = q8_tiled_bytes(TOKENS, HC)   # xn_q8 buffer, alloc_bufs:393
Q8_CTX = q8_tiled_bytes(TOKENS, QROW)


@dataclass
class Kernel:
    """One kernel of one group: the traffic of one call, and its call count."""

    name: str
    calls: int
    read: int
    write: int
    flops: float
    source: str

    @property
    def traffic(self) -> int:
        return self.calls * (self.read + self.write)

    @property
    def total_flops(self) -> float:
        return self.calls * self.flops

    @property
    def dram_ms(self) -> float:
        return self.traffic / B_DRAM * 1e3

    @property
    def llc_ms(self) -> float:
        return self.traffic / B_LLC * 1e3

    @property
    def wmma_ms(self) -> float:
        return self.total_flops / P_WMMA * 1e3

    @property
    def shader_ms(self) -> float:
        return self.total_flops / P_SHADER * 1e3

    @property
    def best_ms(self) -> float:
        """The larger of the memory and the matrix compute floor."""
        return max(self.dram_ms, self.wmma_ms)

    @property
    def working_set(self) -> int:
        """Largest single buffer one call touches, for the cache question."""
        return max(self.read, self.write)


# --------------------------------------------------------------------------
# Group 1: mixers / combine
# --------------------------------------------------------------------------
def mixers() -> list[Kernel]:
    """The two residual combines. Both already fuse their neighbours (RF-04).

    gk_combine_mixer (shim.cpp:378) launches q::HcCombineF16; gk_combine_moe
    and gk_combine_moe_next (shim.cpp:438, 475) launch q::HcCombineMoeF16.
    """
    block_out = rows(TOKENS, HID, 4)          # s.block_out, alloc_bufs:404
    down = rows(TOKENS, USED * HID, 2)        # s.down, alloc_bufs:446
    shared = rows(TOKENS, HID, 4)             # s.so, alloc_bufs:441
    # The combine reads one logit per row, the shared expert's gate at
    # router[t*257 + 256] (gate = router + kExperts, kCombine reads that
    # column), not the whole 257-wide row s.router holds.
    gate = rows(TOKENS, 1, 4)
    weights = rows(TOKENS, USED, 4)           # s.weights, alloc_bufs:439
    res32 = rows(TOKENS, HC, 4)               # s.res, alloc_bufs:397
    res16 = rows(TOKENS, HC, 2)               # s.res16, alloc_bufs:398
    xn = rows(TOKENS, HC, 2)                  # s.xn_half, alloc_bufs:400
    inject = rows(TOKENS, 4 * INJECT_PARTS, 4)  # s.inject, alloc_bufs:392
    gamma = rows(1, HC, 4)                    # hc_combine gamma, layer.blood:22

    kernels = []
    # Layers 2..39 keep the residual in BF16; layers 0 and 1 read F32 res
    # (model.blood:576 passes res16 only when res16_in, and res16_in is il>=2).
    for name, res_in, count in (("bf16", res16, LAYERS - 2), ("f32", res32, 2)):
        kernels.append(Kernel(
            name="combine_mixer[%s res]" % name,
            calls=count,
            # The residual plus the mixer row. block_out is rewritten with the
            # steered row the deferring combine leaves for combine_moe.
            read=res_in + block_out + inject,
            write=block_out + xn + Q8_HC + inject,
            flops=0.0,
            source="model.blood:576 / shim.cpp:378",
        ))
    # 38 layers defer to combine_moe_next; layers 0 and 39 settle inline.
    kernels.append(Kernel(
        name="combine_moe_next",
        calls=LAYERS - 2,
        read=down + weights + shared + gate + inject + block_out + res16 + gamma,
        write=res16 + xn + Q8_HC + inject,
        flops=0.0,
        source="model.blood:599 / shim.cpp:475",
    ))
    # Layers 0 and 39 settle inline instead of deferring (next_norm == 0):
    # layer 0 still holds its residual in F32, layer 39 reads the BF16 one.
    for name, res_in in (("layer 0", res32), ("layer 39", res16)):
        kernels.append(Kernel(
            name="combine_moe (%s)" % name,
            calls=1,
            read=down + weights + shared + gate + inject + block_out + res_in,
            write=res32 + inject,
            flops=0.0,
            source="model.blood:595-597 / shim.cpp:438",
        ))
    return kernels


# --------------------------------------------------------------------------
# Group 2: GDN
# --------------------------------------------------------------------------
def gdn() -> list[Kernel]:
    """gk_gdn (shim.cpp:320) launches q::GatedDeltaNet once per GDN layer.

    The row_split prefill route with `convolved` set: the causal conv rows were
    written by gk_ssm_in (model.blood:557), so this kernel reads them back.
    qn, kn and raw are untouched on that route (kernels.hpp:650-652).
    """
    qkvz = rows(TOKENS, SSM_ROWS, 4)       # s.qkvz, alloc_bufs:407
    conv = rows(TOKENS + 4, HC, 4)         # s.conv, alloc_bufs:408
    ab = rows(TOKENS, 64, 4)               # s.ab, alloc_bufs:411
    state = rows(32, 128 * 128, 4)         # s.state, alloc_bufs:413
    conv_state = rows(3, HC, 4)            # s.conv_state, alloc_bufs:410
    out_half = rows(TOKENS, GDN_OUT, 2)    # s.gdn_out, alloc_bufs:409
    taps = rows(3, HC, 4)                  # ssm_conv: a 3-tap F32 conv weight
    # Per token and value head the delta rule does k^T s (d^2), the outer
    # product update (d^2) and the alpha decay (d^2), d = 128.
    flops = TOKENS * 32 * 3 * 128 * 128 * 2
    return [Kernel(
        name="gdn (GatedDeltaNet)",
        calls=GDN_LAYERS,
        read=qkvz + conv + ab + state + conv_state + taps,
        write=out_half + state + conv_state,
        flops=flops,
        source="model.blood:559 / shim.cpp:320 / kernels.hpp:667",
    )]


# --------------------------------------------------------------------------
# Group 3: attention
# --------------------------------------------------------------------------
def attention() -> list[Kernel]:
    """gk_attend (shim.cpp:588) launches WmmaCausalAttention per layer.

    With start = 0 and n = 4,096 the first 2,048 rows (kBudget) sweep densely
    and the rest walk their selected blocks, so the wrapper splits the launch
    in two. Keys per row: t + 1 below the budget, then the 2,048-key selection
    plus the tail of the row's own block (<= 3 keys, which the 4-query tile
    rounds up to 4) above it.
    """
    budget = 2048                      # kBudget, shim.cpp:450
    dense_pairs = budget * (budget + 1) // 2
    sparse_pairs = (TOKENS - budget) * (SEL_BLOCKS * RATIO + 4)
    pairs = dense_pairs + sparse_pairs
    flops = pairs * 16 * 4 * 256       # 16 heads x (2*d for QK + 2*d for PV)
    return [Kernel(
        name="attend (WmmaCausalAttention)",
        calls=ATTN_LAYERS,
        read=rows(TOKENS, QROW, 4) * 2 + rows(TOKENS, KVROW, 2) * 2
        + rows(TOKENS, MASK_WORDS, 4),
        write=rows(TOKENS, QROW, 4),
        flops=flops,
        source="model.blood:571 / shim.cpp:588 / kernels.hpp:1006",
    )]


# --------------------------------------------------------------------------
# Group 4: other (standalone norm / quantise / select / elementwise)
# --------------------------------------------------------------------------
def other() -> list[Kernel]:
    """Every kernel in the layer path that is not a GEMM, a combine or GDN.

    docs/roofline.md names only a 25 ms subset of the recorded 47.3 ms, so the
    per-kernel attribution here is this tool's reading of the call list, not a
    measured split.
    """
    k = []
    res32 = rows(TOKENS, HC, 4)
    res16 = rows(TOKENS, HC, 2)
    xn32 = res32
    q8 = Q8_HC
    hid32 = rows(TOKENS, HID, 4)
    hid16 = rows(TOKENS, HID, 2)

    # Every layer.
    k.append(Kernel("router_topk + expert_counts", LAYERS,
                    rows(TOKENS, EXPERTS + 1, 4),
                    rows(TOKENS, USED, 4) * 2 + EXPERTS * 4,
                    TOKENS * (EXPERTS + 1) * 4,
                    "model.blood:581 / shim.cpp:407"))
    k.append(Kernel("swiglu_half", LAYERS,
                    rows(TOKENS, 512, 4) * 2, rows(TOKENS, 512, 2),
                    TOKENS * 512 * 4,
                    "model.blood:587 / shim.cpp:414"))
    k.append(Kernel("compact (tile map)", LAYERS,
                    rows(TOKENS, USED, 4) + EXPERTS * 4,
                    (EXPERTS + 1) * 4 + EXPERTS * 4 + TOKENS * USED * 4 * 2,
                    0.0,
                    "model.blood:590 / shim.cpp:230"))

    # Layers 0 and 1 run the unfused mixer route (normed = il > 1).
    k.append(Kernel("rms_norm (attn_norm, layers 0-1)", 2,
                    res32, xn32, res32 // 4,
                    "model.blood:543 / shim.cpp:274"))
    k.append(Kernel("quantize_q8 (mixer input, layers 0-1)", 2,
                    xn32, q8, 0.0,
                    "model.blood:544 / shim.cpp:119"))
    k.append(Kernel("silu_scale (layers 0-1)", 2,
                    rows(TOKENS, RANK, 4), rows(TOKENS, RANK, 4),
                    TOKENS * RANK * 4,
                    "model.blood:546 / shim.cpp:282"))
    k.append(Kernel("narrow (low-rank rows, layers 0-1)", 2,
                    rows(TOKENS, RANK, 4), rows(TOKENS, RANK, 2),
                    TOKENS * RANK,
                    "model.blood:547 / shim.cpp:278"))
    k.append(Kernel("narrow (mixed rows, layers 0-1)", 2,
                    hid32, hid16, TOKENS * HID,
                    "model.blood:550 / shim.cpp:278"))
    k.append(Kernel("hc_epilogue (layers 0-1)", 2,
                    xn32 + rows(TOKENS, RANK, 4),
                    hid32 + rows(TOKENS, 4 * INJECT_PARTS, 4),
                    TOKENS * HID * 8,
                    "model.blood:549 / shim.cpp:308"))

    # Attention layers.
    k.append(Kernel("narrow_bf16 (mixed rows, attention layers)", ATTN_LAYERS,
                    hid32, hid16, TOKENS * HID,
                    "model.blood:564 / shim.cpp:452"))
    k.append(Kernel("quantize_q8 (attention out)", ATTN_LAYERS,
                    rows(TOKENS, QROW, 4), Q8_CTX, 0.0,
                    "model.blood:572 / shim.cpp:119"))
    k.append(Kernel("index_keys (StoreRows + PoolIndexerBlocks)", ATTN_LAYERS,
                    rows(TOKENS, IDX_DIM, 4) * 2,
                    rows(TOKENS, IDX_DIM, 4) + rows(TOKENS // RATIO, IDX_DIM, 2),
                    0.0,
                    "model.blood:566 / shim.cpp:557 / kernels.hpp:782,793"))
    score_blocks = (TOKENS + RATIO - 1) // RATIO
    max_blocks = (score_blocks + 31) // 32 * 32
    k.append(Kernel("index_select (norm, rope, SelectBlocks)", ATTN_LAYERS,
                    rows(TOKENS, IDX_HEADS * IDX_DIM, 4) * 3
                    + rows(score_blocks, IDX_DIM, 2) * 8,
                    rows(TOKENS, IDX_HEADS * IDX_DIM, 4)
                    + rows(TOKENS, MASK_WORDS, 4)
                    + rows(TOKENS, max_blocks, 4),
                    TOKENS * score_blocks * IDX_HEADS * IDX_DIM * 2,
                    "model.blood:569 / shim.cpp:567 / kernels.hpp:832"))

    # The n-gram (PLE) layer, run inside layer 1 only.
    k.append(Kernel("narrow_bf16 (ple embedding)", 1,
                    hid32, hid16, TOKENS * HID,
                    "model.blood:531 / shim.cpp:452"))
    k.append(Kernel("rms_norm (ple gate, in place)", 1,
                    res32, res32, res32 // 4,
                    "model.blood:534 / shim.cpp:274"))
    k.append(Kernel("rms_norm (ple query)", 1,
                    res32, xn32, res32 // 4,
                    "model.blood:535 / shim.cpp:274"))
    k.append(Kernel("ple (PleGate + norm + conv + inject)", 1,
                    res32 * 4 + hid32 + rows(9, HC, 4),
                    res32 * 4 + rows(TOKENS + 4, HC, 4),
                    TOKENS * HC * 12,
                    "model.blood:537 / shim.cpp:603"))

    # Layer 39 expands its BF16 residual before the last combine: res16_in and
    # next_norm == 0 are both true only there.
    k.append(Kernel("expand_res16 (layer 39)", 1,
                    res16, res32, TOKENS * HC,
                    "model.blood:595 / shim.cpp:386"))
    return k


GROUPS = {
    "mix": ("mixers/combine", mixers),
    "gdn": ("GDN", gdn),
    "attn": ("attention", attention),
    "other": ("other", other),
}
NON_MATRIX = ("mix", "gdn", "attn", "other")


def group_floor(key: str) -> dict:
    """Aggregate one group: traffic, FLOPs, floors and its largest buffer."""
    kernels = GROUPS[key][1]()
    traffic = sum(x.traffic for x in kernels)
    flops = sum(x.total_flops for x in kernels)
    return {
        "kernels": kernels,
        "traffic": traffic,
        "flops": flops,
        "dram_ms": traffic / B_DRAM * 1e3,
        "llc_ms": traffic / B_LLC * 1e3,
        "wmma_ms": flops / P_WMMA * 1e3,
        "shader_ms": flops / P_SHADER * 1e3,
        "best_ms": max(traffic / B_DRAM, flops / P_WMMA) * 1e3,
        "fits_llc": traffic <= C_LLC,
        "working_set": max(x.working_set for x in kernels),
        "measured_ms": RECORDED_MS[key],
    }


def fusion_candidates() -> list[tuple[str, int, str]]:
    """Traffic that fusing into a neighbour could remove, in bytes per pass.

    Checked after RF-04 (the combines already fuse the residual update, the next
    layer's norm/quantise and the inject partials) and RF-05 (gate/up into down,
    recorded as bounded by the 512-wide intermediate).
    """
    res32 = rows(TOKENS, HC, 4)
    hid32 = rows(TOKENS, HID, 4)
    taps = rows(9, HC, 4)
    conv = rows(TOKENS + 4, HC, 4)
    # PLE now: four launches, each reading and writing the 8,192-wide rows.
    ple_now = (2 * res32 + 2 * res32
               + (res32 * 4 + hid32 + taps) + (res32 * 4 + conv))
    # Fused: one pass over gate, query, value (mixed) and the residual.
    ple_fused = 3 * res32 + hid32 + taps + res32
    return [
        ("GDN: convolve inside gk_gdn_unconv (shim.cpp:331) instead of "
         "reading back what gk_ssm_in wrote",
         2 * conv * GDN_LAYERS,
         "in use at model.blood:557-559; half of the saving lands in the "
         "ssm_in write"),
        ("PLE: one launch over the 8,192-wide rows instead of four "
         "(PleGate, norm, conv, inject)",
         ple_now - ple_fused,
         "gk_ple (shim.cpp:603) launches four kernels"),
        ("mixer input: let HcMixF16Gemm read the Q8 tiles instead of the F16 "
         "row, and stop writing s.xn_half",
         rows(TOKENS, HC, 2) * LAYERS,
         "a precision boundary change, not a fusion"),
        ("RF-05: MoE gate/up into down (512-wide intermediate)",
         2 * rows(TOKENS * USED, 512, 2),
         "recorded as at most 0.30 ms/pass; recomputed here as a check"),
    ]


def restructured_savings_ms() -> tuple[float, float]:
    """(non-matrix, ssm_in write) time the GDN and PLE changes could remove."""
    gdn, ple = (byts / B_DRAM * 1e3 for _, byts, _ in fusion_candidates()[:2])
    return gdn / 2 + ple, gdn / 2


def print_fusion() -> None:
    print("\ntraffic a fusion could remove (ms/pass at %.1f GB/s)" % (B_DRAM / 1e9))
    for name, byts, note in fusion_candidates():
        print("  %6.1f ms  %8.2f GB  %s" % (byts / B_DRAM * 1e3, byts / 1e9, name))
        print("             %s" % note)


def matmul_ms(rate: float) -> float:
    """Dense + routed MoE time at a matrix rate in TFLOP/s."""
    return MATMUL_TFLOP / rate * 1e3


def pass_ms(rate: float, other_ms: float) -> float:
    """One pp4096 pass: the matrix kernels at rate, plus everything else."""
    return matmul_ms(rate) + other_ms


def rate_for(target_ms: float, other_ms: float) -> float:
    """Matrix rate that would hit target_ms with other_ms of other work."""
    return MATMUL_TFLOP / ((target_ms - other_ms) / 1e3)


# --------------------------------------------------------------------------
# Printing
# --------------------------------------------------------------------------
def print_kernels(key: str) -> None:
    title = GROUPS[key][0]
    g = group_floor(key)
    print("\n%s  - recorded %.1f ms/pass, floor %.1f ms"
          % (title, g["measured_ms"], g["best_ms"]))
    print(f"  {'kernel':<44}{'calls':>6}{'readMiB':>9}{'writeMiB':>10}"
          f"{'TFLOP':>7}{'DRAMms':>8}{'bestms':>8}")
    for x in g["kernels"]:
        print(f"  {x.name:<44}{x.calls:>6}{x.read / MIB:>9.1f}"
              f"{x.write / MIB:>10.1f}{x.total_flops / 1e12:>7.2f}"
              f"{x.dram_ms:>8.1f}{x.best_ms:>8.1f}")
    print(f"  {'total':<44}{'':>6}{sum(x.read for x in g['kernels']) / MIB:>9.1f}"
          f"{sum(x.write for x in g['kernels']) / MIB:>10.1f}"
          f"{g['flops'] / 1e12:>7.2f}{g['dram_ms']:>8.1f}{g['best_ms']:>8.1f}")
    cache = ("whole group fits" if g["fits_llc"]
             else "largest buffer %.0f MiB > 32 MB" % (g["working_set"] / MIB))
    print("  traffic %.2f GB; LLC floor %.1f ms (%s); shader floor %.1f ms"
          % (g["traffic"] / 1e9, g["llc_ms"], cache, g["shader_ms"]))


def print_summary() -> None:
    print("\ngroup floors (ms/pass)")
    print(f"  {'group':<18}{'recorded':>10}{'trafficGB':>11}{'DRAM':>7}"
          f"{'LLC':>7}{'wmma':>7}{'shader':>7}{'best':>7}{'headroom':>10}")
    total_best = 0.0
    total_rec = 0.0
    for key in NON_MATRIX:
        g = group_floor(key)
        total_best += g["best_ms"]
        total_rec += g["measured_ms"]
        print(f"  {GROUPS[key][0]:<18}{g['measured_ms']:>10.1f}"
              f"{g['traffic'] / 1e9:>11.2f}{g['dram_ms']:>7.1f}{g['llc_ms']:>7.1f}"
              f"{g['wmma_ms']:>7.1f}{g['shader_ms']:>7.1f}{g['best_ms']:>7.1f}"
              f"{g['measured_ms'] - g['best_ms']:>10.1f}")
    print(f"  {'total':<18}{total_rec:>10.1f}{'':>11}{'':>7}{'':>7}{'':>7}"
          f"{'':>7}{total_best:>7.1f}{total_rec - total_best:>10.1f}")


def print_pass_table() -> None:
    best = sum(group_floor(k)["best_ms"] for k in NON_MATRIX)
    recorded = sum(group_floor(k)["measured_ms"] for k in NON_MATRIX)
    half = (best + recorded) / 2
    print("\npass time (ms) at three matrix rates")
    print(f"  {'dense+MoE':<22}{'matmul':>8}{'rest today':>12}{'rest floor':>12}"
          f"{'rest half':>11}{'BEST pass':>11}{'REAL pass':>11}{'today':>8}")
    for rate, label in ((RATE_TODAY, "31 TF today"),
                        (RATE_BEST_DENSE, "41 TF best measured"),
                        (RATE_CEILING, "54.5 TF ceiling")):
        print(f"  {label:<22}{matmul_ms(rate):>8.1f}{recorded:>12.1f}"
              f"{best:>12.1f}{half:>11.1f}{pass_ms(rate, best):>11.1f}"
              f"{pass_ms(rate, half):>11.1f}{pass_ms(rate, recorded):>8.1f}")
    print("\n  target for 1.5x Gufo: %.0f ms" % TARGET_MS)
    print("  best case  (%.1f TF + every floor): %.0f ms = %.2fx"
          % (RATE_CEILING, pass_ms(RATE_CEILING, best),
             RECORDED_TOTAL_MS / pass_ms(RATE_CEILING, best)))
    print("  realistic  (%.1f TF + half the headroom): %.0f ms = %.2fx"
          % (RATE_BEST_DENSE, pass_ms(RATE_BEST_DENSE, half),
             RECORDED_TOTAL_MS / pass_ms(RATE_BEST_DENSE, half)))

    print("\nmatrix rate needed for %.0f ms" % TARGET_MS)
    for label, other_ms in (("rest at the floor (%.0f ms)" % best, best),
                            ("rest half-way (%.0f ms)" % half, half),
                            ("rest unchanged (%.0f ms)" % recorded, recorded)):
        r = rate_for(TARGET_MS, other_ms)
        note = ("above the 54.5 TF ceiling: ruled out" if r > RATE_CEILING
                else "%.0f%% over today's 31 TF" % ((r / RATE_TODAY - 1) * 100))
        print(f"  {label:<32}{r:>7.1f} TF   {note}")
    rest_cut, write_cut = restructured_savings_ms()
    print("  with the GDN and PLE changes below, rest at %.0f ms: %.1f TF, or "
          "%.1f TF if the ssm_in write also saves its full %.1f ms"
          % (best - rest_cut, rate_for(TARGET_MS, best - rest_cut),
             rate_for(TARGET_MS, best - rest_cut - write_cut), write_cut))


def print_alternative_sources() -> None:
    print("\nwhere the recorded numbers disagree")
    alt = sum(ms for ms, _ in RECORDED_MIX_ALT_MS.values())
    print("  mixers/combine: the group table says %.1f ms; the per-kernel split "
          "in the same section gives %.1f ms (%s)"
          % (RECORDED_MS["mix"], alt,
             ", ".join("%s %.1f x%d" % (n, ms, c)
                       for n, (ms, c) in RECORDED_MIX_ALT_MS.items())))
    named = sum(RECORDED_OTHER_NAMED_MS.values())
    print("  other: the group table says %.1f ms; the named glue kernels give "
          "%.1f ms (%s)"
          % (RECORDED_MS["other"], named,
             ", ".join("%s %.1f" % (n, ms)
                       for n, ms in RECORDED_OTHER_NAMED_MS.items())))
    print("  calls: the code calls combine_mixer and combine_moe %d times each "
          "(model.blood:576, 597-599); the recording shows 37 and 38" % LAYERS)


def main() -> None:
    print("Strix Halo prefill floor, pp4096 (N = 4,096 tokens)")
    print("  DRAM %.1f GB/s, LLC %.1f GB/s (%.0f MB), WMMA %.1f TF, "
          "shader %.2f TF (derived)"
          % (B_DRAM / 1e9, B_LLC / 1e9, C_LLC / MIB, P_WMMA / 1e12,
             P_SHADER / 1e12))
    print("  recorded pass %.1f ms: %s"
          % (RECORDED_TOTAL_MS,
             ", ".join("%s %.1f" % (k, v) for k, v in RECORDED_MS.items())))
    for key in NON_MATRIX:
        print_kernels(key)
    print_summary()
    print_pass_table()
    print_fusion()
    print_alternative_sources()


if __name__ == "__main__":
    main()
