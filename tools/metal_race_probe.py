#!/usr/bin/env python3
"""Check that a threadgroup reduction is invariant to simdgroup skew.

A kernel that reduces across simdgroups with a threadgroup barrier is correct
only if every read of the shared slot is separated from the write that reuses it.
That hazard is invisible to an ordinary parity check, because nothing makes one
simdgroup run ahead of another: 3,000 dispatches of a kernel with the barrier
removed still agree with a CPU reference.

This probe makes the skew explicit. It compiles two copies of the same kernel.
The first is the file unchanged. The second has a busy loop inserted after every
threadgroup_barrier inside the named kernel, run by the odd-numbered simdgroups
and controlled by `pad0`, so after each barrier the even simdgroups run ahead by
that many cycles. If the kernel synchronises correctly the output cannot change.
If a barrier is missing the skew eventually exposes it.

The reference is an exact softmax top-k in Python, so the transform can be tested
without a GPU. `--self-test` builds a third copy of router_select with the barrier
between the max and sum phases deleted and requires this probe to catch it, which
is what gives a pass its meaning.

Usage:
    python3 tools/metal_race_probe.py                 # audit the router kernels
    python3 tools/metal_race_probe.py --self-test     # also prove the probe fails
                                                      # on a kernel that is broken
Exit codes: 0 pass, 1 a kernel changed under skew or a self-test was not caught,
2 the environment or the input is unusable.
"""

import argparse
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"

# Burn counts in cycles. 0 is the control: with no skew the kernel must agree
# with the reference even if a barrier is missing, because nothing makes one
# simdgroup run ahead. Anything at or above a few thousand reorders them.
BURNS = (0, 4_000, 20_000, 100_000)


class Case:
    def __init__(self, name, shader, kernel, n_exp, n_used, threads, rows, batched):
        self.name = name
        self.shader = shader
        self.kernel = kernel
        self.n_exp = n_exp
        self.n_used = n_used
        self.threads = threads
        self.rows = rows
        self.batched = batched


# Shapes are the ones the engines dispatch: Gemma-4 has 128 experts and selects
# 8 per slot (gemma4.expert_count / gemma4.expert_used_count in the model file),
# Qwen has 256 and selects 8. The thread counts are the ones gemma4.blood and
# qwen.blood pass, which is what fixes the number of simdgroups in redv/red.
CASES = (
    Case("gemma4 router_select", "gemma4.metal", "router_select", 128, 8, 128, 4, False),
    Case("qwen q_router_select", "qwen.metal", "q_router_select", 256, 8, 256, 4, False),
    Case("qwen q_router_select_batch", "qwen.metal", "q_router_select_batch", 256, 8, 256, 8, True),
)


def read_text(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def kernel_span(src, kernel):
    """Character span of one kernel definition, signature included."""
    head = src.find("kernel void " + kernel + "(")
    if head < 0:
        raise SystemExit("kernel %s not found" % kernel)
    tail = src.find(chr(10) + "}", head)
    if tail < 0:
        raise SystemExit("kernel %s has no closing brace" % kernel)
    return head, tail + 2


def kernel_text(src, kernel):
    head, tail = kernel_span(src, kernel)
    return src[head:tail]


SINK_PARAM = re.compile(r"constant\s+\w+\s*&\s*p\s*\[\[buffer\(3\)\]\],")


def add_sink(src, kernel):
    """Give the kernel a device buffer to write the burn into.

    A busy loop whose only effect is a threadgroup store gets deleted, because
    nothing reads the slot. A device write is observable, so it stays.
    """
    head, tail = kernel_span(src, kernel)
    body = src[head:tail]
    patched, count = SINK_PARAM.subn(
        lambda m: m.group(0) + chr(10) + "    device float* sink [[buffer(30)]],", body, count=1)
    if count != 1:
        raise SystemExit("kernel %s has no constant p at buffer(3) to insert a sink after" % kernel)
    return src[:head] + patched + src[tail:]


SKEW_BLOCK = (
    "    if (p.pad0 != 0u && (sg & 1u) != 0u) {" + chr(10) +
    "        float skew_acc = 0.0f;" + chr(10) +
    "        for (uint skew_i = 0u; skew_i < p.pad0; ++skew_i)" + chr(10) +
    "            skew_acc += fract(skew_acc + (float)skew_i);" + chr(10) +
    "        sink[tid] = skew_acc;" + chr(10) +
    "    }")


def skew_source(src, kernel):
    """Copy of the kernel where the odd simdgroups burn p.pad0 cycles after each barrier."""
    src = add_sink(src, kernel)
    head, tail = kernel_span(src, kernel)
    body = src[head:tail]
    out = []
    for line in body.split(chr(10)):
        out.append(line)
        if line.strip() == BARRIER:
            out.append(SKEW_BLOCK)
    return src[:head] + chr(10).join(out) + src[tail:]


def drop_barrier_after(src, kernel, marker):
    """Remove the barrier that immediately follows the given statement.

    Used only by the self-test, to build a kernel that really is broken.
    """
    head, tail = kernel_span(src, kernel)
    lines = src[head:tail].split(chr(10))
    keep = []
    for index, line in enumerate(lines):
        if line.strip() == BARRIER:
            previous = ""
            for back in range(len(keep) - 1, -1, -1):
                stripped = keep[back].strip()
                if stripped and not stripped.startswith("//"):
                    previous = stripped
                    break
            if previous == marker:
                continue
        keep.append(line)
    return src[:head] + chr(10).join(keep) + src[tail:]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def reference(logits, k):
    """Softmax top-k with the tie-break both kernels use, weights renormalised."""
    top = max(logits)
    exps = [math.exp(value - top) for value in logits]
    total = sum(exps)
    chosen = []
    for _ in range(k):
        best = None
        for index, value in enumerate(logits):
            if index in chosen:
                continue
            if best is None or value > logits[best]:
                best = index
        chosen.append(best)
    weights = [exps[index] / total for index in chosen]
    scale = sum(weights)
    return chosen, [weight / scale for weight in weights]


def parse(stdout):
    rows = {}
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "IN":
            rows.setdefault(int(parts[1]), {})[int(parts[2])] = f32(float(parts[3]))
        elif parts[0] in ("ID", "W"):
            rows.setdefault(int(parts[1]), {}).setdefault("out", {})
            rows[int(parts[1])]["out"].setdefault(int(parts[2]), {})[parts[0]] = parts[3]
    return rows


def run(harness, source_path, case, burn, seed):
    argv = [harness, source_path, case.kernel, str(case.n_exp), str(case.n_used),
            str(case.threads), str(case.rows), str(burn), "1" if case.batched else "0", str(seed)]
    done = subprocess.run(argv, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit("harness failed for %s (burn %d): %s"
                         % (case.name, burn, (done.stderr or done.stdout).strip()))
    return parse(done.stdout)


def compare(case, parsed):
    """Return a list of mismatch descriptions, empty when every row agrees."""
    problems = []
    for row in sorted(parsed):
        entry = parsed[row]
        if "out" not in entry:
            problems.append("row %d produced no ids" % row)
            continue
        logits = [entry[index] for index in range(case.n_exp)]
        want_ids, want_w = reference(logits, case.n_used)
        for k in range(case.n_used):
            got = entry["out"].get(k, {})
            if int(got.get("ID", -1)) != want_ids[k]:
                problems.append("row %d k %d id %s, reference %d"
                                % (row, k, got.get("ID"), want_ids[k]))
            elif abs(float(got.get("W", "nan")) - want_w[k]) > 1e-4:
                problems.append("row %d k %d weight %s, reference %.9g"
                                % (row, k, got.get("W"), want_w[k]))
    return problems


def build_harness(workdir):
    here = os.path.dirname(os.path.abspath(__file__))
    source = os.path.join(here, "metal_race_probe.m")
    binary = os.path.join(workdir, "metal-race-probe")
    done = subprocess.run(
        ["xcrun", "clang", "-fobjc-arc", "-O1", "-framework", "Foundation",
         "-framework", "Metal", source, "-o", binary],
        capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit("could not build the harness:" + chr(10) + done.stderr.strip())
    return binary


def write_variant(workdir, name, text):
    path = os.path.join(workdir, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def audit(cases, shader_dir, harness, workdir, burns, seed):
    """Compare each kernel with the reference, unmodified and under skew."""
    failures = 0
    for case in cases:
        original = read_text(os.path.join(shader_dir, case.shader))
        plain = write_variant(workdir, case.kernel + ".plain.metal", original)
        skewed = write_variant(workdir, case.kernel + ".skew.metal",
                              skew_source(original, case.kernel))
        print("%s (%d experts, top %d, %d threads, %d rows)"
              % (case.name, case.n_exp, case.n_used, case.threads, case.rows))

        base = run(harness, plain, case, 0, seed)
        problems = compare(case, base)
        if problems:
            print("  arithmetic: FAIL")
            for problem in problems[:4]:
                print("    " + problem)
            failures += 1
            continue
        print("  arithmetic: matches the reference")

        worst = None
        for burn in burns:
            problems = compare(case, run(harness, skewed, case, burn, seed))
            if problems:
                print("  skew %7d cycles: FAIL" % burn)
                for problem in problems[:3]:
                    print("    " + problem)
                worst = burn
                break
            print("  skew %7d cycles: unchanged" % burn)
        if worst is not None:
            failures += 1
    return failures


def self_test(cases, shader_dir, harness, workdir, burns, seed):
    """A kernel with a known missing barrier must be caught, or the probe is blind."""
    case = cases[0]
    original = read_text(os.path.join(shader_dir, case.shader))
    broken = drop_barrier_after(original, case.kernel, "mx = redv[0];")
    if broken == original:
        raise SystemExit("self-test: could not find the barrier after the max in %s"
                         % case.kernel)
    path = write_variant(workdir, "selftest.metal", skew_source(broken, case.kernel))
    print("%s with the barrier after the max deleted" % case.name)
    caught = None
    for burn in burns:
        problems = compare(case, run(harness, path, case, burn, seed))
        if problems:
            print("  skew %7d cycles: caught, %d mismatches, first: %s"
                  % (burn, len(problems), problems[0]))
            caught = burn
            break
        print("  skew %7d cycles: no difference" % burn)
    if caught is None:
        print("  self-test FAILED: removing a real barrier did not change the output,"
              " so a pass above proves nothing")
        return 1
    print("  self-test passed: the probe sees a missing barrier")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shader-dir", default="shaders/mac")
    parser.add_argument("--burns", default=",".join(str(b) for b in BURNS))
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=7)
    parser.add_argument("--self-test", action="store_true",
                        help="also prove the probe catches a deleted barrier")
    parser.add_argument("--keep", action="store_true", help="keep generated sources")
    args = parser.parse_args()

    if sys.platform != "darwin":
        print("metal-race-probe: macOS only, skipped")
        return 2
    if shutil.which("xcrun") is None:
        print("metal-race-probe: no xcrun, skipped")
        return 2
    burns = [int(value) for value in args.burns.split(",") if value.strip()]

    workdir = tempfile.mkdtemp(prefix="metal-race-probe.")
    try:
        harness = build_harness(workdir)
        failures = audit(CASES, args.shader_dir, harness, workdir, burns, args.seed)
        if args.self_test:
            failures += self_test(CASES, args.shader_dir, harness, workdir, burns, args.seed)
        if args.keep:
            print("sources kept in " + workdir)
        print("metal-race-probe: %s" % ("FAIL" if failures else "all kernels are skew-invariant"))
        return 1 if failures else 0
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
