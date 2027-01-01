#!/usr/bin/env python3
"""GPU-free unit tests for tools/blood_fuzz_gpu.py.

They run in `just check`: no device, no compiler, no Nix. What they pin down is
the part a campaign depends on - that the generator is deterministic, that its
model computes the semantics Blood defines for these operations, that every
generated read is in bounds and every generated write lands in the work item's
own slot, and that the comparison really fails on a wrong, unwritten or
out-of-bounds result.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import re
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blood_fuzz_gpu as fuzz  # noqa: E402


def wrap(value: int, width: int) -> int:
    return value & fuzz.MASK[width]


def decode_literal(text: str, ty: str) -> int:
    """Read back the three spellings literal() emits, as Blood would."""
    width = fuzz.WIDTH[ty]
    mask = fuzz.MASK[width]
    stripped = text.strip()
    bitcast = re.fullmatch(rf"\((\d+)u{width}\)\.to_{ty}\(\)", stripped)
    if bitcast:
        return int(bitcast.group(1)) & mask
    plain = re.fullmatch(rf"(-?\d+){ty}", stripped)
    if plain:
        return int(plain.group(1)) & mask
    negated = re.fullmatch(rf"\(-(-?\d+){ty}\)", stripped)
    if negated:
        return (-int(negated.group(1))) & mask
    raise AssertionError(f"unparsed literal: {text!r}")


class LiteralFormatting(unittest.TestCase):
    def test_negative_literals_are_parenthesised(self) -> None:
        # `a - -1i32` must never reach the parser as two adjacent operators.
        self.assertEqual(fuzz.literal("i32", 0xFFFFFFFF), "(-1i32)")
        self.assertEqual(fuzz.literal("i64", 0xFFFFFFFFFFFFFFFF), "(-1i64)")

    def test_signed_minimum_is_spelled_as_a_bitcast(self) -> None:
        # -2147483648i32 does not parse, and rewriting it to -2147483647i32 would
        # make the source disagree with the model.
        self.assertEqual(fuzz.literal("i32", 0x80000000), "(2147483648u32).to_i32()")
        self.assertEqual(fuzz.literal("i64", 0x8000000000000000),
                         "(9223372036854775808u64).to_i64()")

    def test_unsigned_literals_are_plain(self) -> None:
        self.assertEqual(fuzz.literal("u32", 0xFFFFFFFF), "4294967295u32")
        self.assertEqual(fuzz.literal("u64", 0), "0u64")

    def test_spelling_round_trips_to_the_model_value(self) -> None:
        """Every spelling the generator emits must denote exactly its bits.

        This is the invariant an early campaign broke: the spelling of a signed
        minimum was rewritten, so the source computed a different value than the
        model and 16 of 200 kernels "failed" with a generator bug.
        """
        for ty in fuzz.INTS:
            width = fuzz.WIDTH[ty]
            values = list(fuzz.EDGE_BITS[ty]) + [0, 1, 3, (1 << width) - 1,
                                                 (1 << (width - 1)),
                                                 (1 << (width - 1)) - 1, 0x12345678]
            for bits in values:
                truth = bits & fuzz.MASK[width]
                self.assertEqual(decode_literal(fuzz.literal(ty, truth), ty), truth,
                                 f"{ty} 0x{truth:x} spelled {fuzz.literal(ty, truth)}")


class ModelSemantics(unittest.TestCase):
    """The model is the oracle, so it is checked against its own reference."""

    def env(self, *words: int) -> fuzz.Env:
        return {"a": list(words), "gid": 0, "n": len(words)}

    def test_wrapping_arithmetic(self) -> None:
        env = self.env()
        for ty in fuzz.INTS:
            width = fuzz.WIDTH[ty]
            mask = fuzz.MASK[width]
            for left, right in ((mask, 1), (mask - 1, 3), (0, mask)):
                for op, expected in (("add", (left + right) & mask),
                                     ("sub", (left - right) & mask),
                                     ("mul", (left * right) & mask)):
                    node = fuzz.Bin(op, fuzz.Const(ty, left), fuzz.Const(ty, right), ty)
                    self.assertEqual(node.value(env), expected, f"{ty} {op}")

    def test_shifts_depend_on_signedness(self) -> None:
        env = self.env()
        for ty in fuzz.INTS:
            width = fuzz.WIDTH[ty]
            pattern = fuzz.MASK[width] - 4  # all ones ... 1111_1100
            for amount in (0, 1, 2, width - 1, width, width + 5):
                for op in ("shl", "shr"):
                    node = fuzz.Bin(op, fuzz.Const(ty, pattern),
                                    fuzz.Const(ty, amount), ty)
                    shift = amount & (width - 1)
                    if op == "shl":
                        expected = wrap(pattern << shift, width)
                    elif ty in fuzz.SIGNED:
                        signed = fuzz.signed_bits(pattern, width)
                        expected = wrap(signed >> shift, width)
                    else:
                        expected = pattern >> shift
                    self.assertEqual(node.value(env), expected,
                                     f"{ty} {op} by {amount}")

    def test_casts_extend_sign_then_truncate(self) -> None:
        env = self.env()
        # A widening cast extends by the source's signedness, which is what
        # Blood 0.0.28 does on the CPU: i32(-1).to_u64() is all ones and
        # u32(0xFFFFFFF0).to_i64() is 0x00000000FFFFFFF0.
        self.assertEqual(fuzz.Cast("i64", fuzz.Const("i32", 0xFFFFFFFF)).value(env),
                         0xFFFFFFFFFFFFFFFF)
        self.assertEqual(fuzz.Cast("u64", fuzz.Const("i32", 0xFFFFFFFF)).value(env),
                         0xFFFFFFFFFFFFFFFF)
        self.assertEqual(fuzz.Cast("i64", fuzz.Const("u32", 0xFFFFFFF0)).value(env),
                         0x00000000FFFFFFF0)
        self.assertEqual(fuzz.Cast("i32", fuzz.Const("u64", 0xFFFFFFFF00000001)).value(env),
                         1)
        self.assertEqual(fuzz.Cast("i32", fuzz.Const("u32", 0xFFFF0000)).value(env),
                         0xFFFF0000)
        self.assertEqual(fuzz.Cast("u32", fuzz.Const("i32", 0xFFFFFFF0)).value(env),
                         0xFFFFFFF0)

    def test_identity_cast_is_elided(self) -> None:
        ref = fuzz.Ref("v0", "i32")
        self.assertEqual(fuzz.Cast("i32", ref).blood(), "v0")

    def test_comparisons_are_signed_only_for_signed_types(self) -> None:
        env = self.env()
        minus_one = fuzz.Const("i32", 0xFFFFFFFF)
        one = fuzz.Const("i32", 1)
        self.assertEqual(fuzz.Bin("lt", minus_one, one, "bool").value(env), 1)
        uminus_one = fuzz.Const("u32", 0xFFFFFFFF)
        uone = fuzz.Const("u32", 1)
        self.assertEqual(fuzz.Bin("lt", uminus_one, uone, "bool").value(env), 0)

    def test_shift_amounts_are_masked_in_source_and_model(self) -> None:
        node = fuzz.Bin("shl", fuzz.Const("u32", 1), fuzz.Ref("v1", "u32"), "u32")
        self.assertIn("& 31u32", node.blood())
        self.assertEqual(node.value({"a": [], "gid": 0, "n": 0, **{"v1": 33}}), 2)


class GeneratorInvariants(unittest.TestCase):
    SEEDS = range(910000, 910120)

    def test_deterministic(self) -> None:
        for seed in list(self.SEEDS)[:20]:
            first = fuzz.generate_case(seed, "k_fuzz_0")
            second = fuzz.generate_case(seed, "k_fuzz_0")
            self.assertEqual(fuzz.module_blood([("k_fuzz_0", first.program)]),
                             fuzz.module_blood([("k_fuzz_0", second.program)]))
            self.assertEqual(first.expected, second.expected)

    def test_reads_are_in_bounds(self) -> None:
        # Load.value raises if an index leaves the buffer, so evaluation alone
        # proves the invariant holds for every work item.
        for seed in self.SEEDS:
            case = fuzz.generate_case(seed, "k_fuzz_0")
            self.assertEqual(len(case.expected), case.words)
            self.assertNotIn(fuzz.POISON, case.expected)

    def test_one_write_per_work_item_at_its_own_slot(self) -> None:
        for seed in self.SEEDS:
            case = fuzz.generate_case(seed, "k_fuzz_0")
            module = fuzz.module_blood([(case.kernel, case.program)])
            self.assertEqual(module.count("std.gpu.st_"), 1)
            self.assertIn("std.gpu.st_i32(out, gid,", module)
            self.assertEqual(module.count(f'@kernel("{case.kernel}")'), 1)

    def test_every_kernel_is_wrap_annotated(self) -> None:
        cases = [fuzz.generate_case(910200 + i, f"k_fuzz_{i}") for i in range(4)]
        module = fuzz.module_blood([(c.kernel, c.program) for c in cases])
        self.assertEqual(module.count("@overflow(wrap)"), 4)
        self.assertEqual(module.count("pub fn k_fuzz_"), 4)

    def test_no_division_or_remainder(self) -> None:
        for seed in self.SEEDS:
            module = fuzz.module_blood(
                [("k_fuzz_0", fuzz.generate_case(seed, "k_fuzz_0").program)])
            for banned in (" / ", " % "):
                self.assertNotIn(banned, module)

    def test_loops_are_bounded_and_branches_present(self) -> None:
        saw_loop = saw_branch = False
        for seed in self.SEEDS:
            module = fuzz.module_blood(
                [("k_fuzz_0", fuzz.generate_case(seed, "k_fuzz_0").program)])
            if "while " in module:
                saw_loop = True
                for line in module.splitlines():
                    if "while " in line:
                        # The bound itself is checked by Loop.run.
                        self.assertRegex(line, r"while (i\d+) < \1_n \{")
            if " else {" in module:
                saw_branch = True
        self.assertTrue(saw_loop, "no generated program used a loop")
        self.assertTrue(saw_branch, "no generated program used a branch")

    def test_sabotage_variants_are_distinct(self) -> None:
        good = fuzz.generate_case(910300, "k")
        unwritten = fuzz.generate_case(910300, "k", sabotage="unwritten")
        past = fuzz.generate_case(910300, "k", sabotage="oob")
        self.assertIn("std.gpu.st_i32(out, gid,", fuzz.store_line(good.program))
        self.assertIn("if gid !=", fuzz.store_line(unwritten.program))
        self.assertIn("gid + n.to_u64()", fuzz.store_line(past.program))

    def test_output_depends_on_the_work_item(self) -> None:
        for seed in self.SEEDS:
            case = fuzz.generate_case(seed, "k")
            self.assertGreater(len(set(case.expected)), 1, f"seed {seed} is constant")

    def test_most_seeded_miscompiles_change_the_output(self) -> None:
        """A generator whose faults stay invisible would pass on a broken backend."""
        cases = [fuzz.generate_case(seed, "k") for seed in self.SEEDS]
        # Signed-compare and shift faults need a negative operand, and the
        # boundary fault needs equal ones, so those floors are lower.
        floors = {"shr-logical": 0.4, "cmp-unsigned": 0.5, "cmp-boundary": 0.3}
        for fault in fuzz.FAULTS:
            present = detected = 0
            for case in cases:
                wrong = fuzz.compiled(dataclasses.replace(case.program, fault=fault))
                if wrong != case.program:
                    present += 1
                    detected += wrong.expected(case.input_words) != case.expected
            self.assertGreater(present, 20, fault)
            self.assertGreater(detected / present, floors.get(fault, 0.6), fault)

    def test_fault_reaches_the_source_but_not_the_model(self) -> None:
        for fault in fuzz.FAULTS:
            case = fuzz.faulty_case(fault)
            clean = dataclasses.replace(case.program, fault=None)
            self.assertEqual(case.expected, clean.expected(case.input_words))
            self.assertNotEqual(fuzz.module_blood([("k", case.program)]),
                                fuzz.module_blood([("k", clean)]))


class DeviceWithFault:
    """A runner that executes the compiled (faulty) program in the model."""

    batch_size = 8

    def run_cases(self, cases, label, lanes):
        return [fuzz.Observation(case, lanes[0].name, fuzz.judge(
            case.expected,
            struct.pack(f"<{case.words}I",
                        *fuzz.compiled(case.program).expected(case.input_words)), 0))
                for case in cases]


class Shrinking(unittest.TestCase):
    def test_seeded_miscompiles_shrink_and_still_fails(self) -> None:
        lane = fuzz.Lane(name="spv", target="x")
        for fault in ("shr-logical", "loop-short"):  # one expression, one statement
            case = fuzz.faulty_case(fault)
            start = fuzz.Verdict(fuzz.Outcome.MISMATCH)
            small, verdict, _ = fuzz.shrink(DeviceWithFault(), lane, case, start, 2000)
            self.assertEqual(verdict.outcome, fuzz.Outcome.MISMATCH)
            self.assertLess(fuzz.size(small.program), 40, fault)
            # The reproducer fails because of the fault and nothing else.
            clean = dataclasses.replace(small.program, fault=None)
            self.assertEqual(clean.expected(small.input_words), small.expected)

    def test_reductions_are_smaller_and_well_scoped(self) -> None:
        case = fuzz.generate_case(910400, "k")
        options = fuzz.reductions(case)
        self.assertGreater(len(options), 50)
        for option in options:
            self.assertLess(fuzz.size(option.program), fuzz.size(case.program))

    def test_scope_check_rejects_undeclared_locals(self) -> None:
        ref = fuzz.Ref("v1", "i32")
        self.assertFalse(fuzz.in_scope([fuzz.Assign("v1", fuzz.Const("i32", 1))], {"gid"}))
        self.assertFalse(fuzz.in_scope([fuzz.Let("v2", "i32", ref)], {"gid"}))

    def test_shrinking_does_not_drift_to_another_failure(self) -> None:
        mismatch = fuzz.Verdict(fuzz.Outcome.MISMATCH)
        self.assertFalse(fuzz.same_failure(fuzz.Verdict(fuzz.Outcome.ERROR), mismatch))


class Comparison(unittest.TestCase):
    def blob(self, *words: int) -> bytes:
        return struct.pack(f"<{len(words)}I", *words)

    def test_correct_output_passes(self) -> None:
        self.assertTrue(fuzz.judge([1, 2, 3], self.blob(1, 2, 3), 0).ok)

    def test_wrong_word_is_a_mismatch(self) -> None:
        verdict = fuzz.judge([1, 2, 3], self.blob(1, 9, 3), 0)
        self.assertEqual(verdict.outcome, fuzz.Outcome.MISMATCH)
        self.assertEqual(verdict.index, 1)

    def test_poison_is_unwritten(self) -> None:
        verdict = fuzz.judge([1, 2], self.blob(1, fuzz.POISON), 0)
        self.assertEqual(verdict.outcome, fuzz.Outcome.UNWRITTEN)
        self.assertEqual(verdict.index, 1)

    def test_guard_band_write_is_out_of_bounds(self) -> None:
        verdict = fuzz.judge([1, 2], self.blob(1, 2), 3)
        self.assertEqual(verdict.outcome, fuzz.Outcome.OOB)

    def test_missing_or_short_output_is_an_error(self) -> None:
        self.assertEqual(fuzz.judge([1], None, 0).outcome, fuzz.Outcome.ERROR)
        self.assertEqual(fuzz.judge([1, 2], self.blob(1), 0).outcome, fuzz.Outcome.ERROR)

    def test_error_and_mismatch_are_failures_but_skip_is_not(self) -> None:
        self.assertTrue(fuzz.Verdict(fuzz.Outcome.ERROR).failed)
        self.assertTrue(fuzz.Verdict(fuzz.Outcome.OOB).failed)
        self.assertFalse(fuzz.Verdict(fuzz.Outcome.SKIP).failed)
        self.assertFalse(fuzz.Verdict(fuzz.Outcome.SKIP).ok)


class LaneSelection(unittest.TestCase):
    def test_missing_toolchain_is_skipped_not_passed(self) -> None:
        tc = fuzz.Toolchain(blood="/nonexistent/blood")
        runner, skip = fuzz.build_spirv_runner(tc, Path("/tmp"), "cc")
        self.assertIsNone(runner)
        self.assertIn("vulkan", skip or "")
        runner, skip = fuzz.build_hip_runner(tc, Path("/tmp"))
        self.assertIsNone(runner)
        self.assertIn("hipcc", skip or "")
        lane = fuzz.Lane(name="spv", target="spirv-vulkan", runner=None, skip=skip)
        self.assertFalse(lane.usable)

    def test_dispatch_without_icd_is_skipped(self) -> None:
        tc = fuzz.Toolchain(blood="blood")
        lane = fuzz.Lane(name="spv", target="spirv-vulkan", runner=Path("/bin/true"))
        case = fuzz.generate_case(910500, "k_fuzz_0")
        result = fuzz.run_dispatch(tc, lane, Path("unused.spv"), case,
                                   Path("/tmp"), 5, "/tmp/unused.lock")
        self.assertEqual(result.verdict.outcome, fuzz.Outcome.SKIP)

    def test_op_probe_covers_every_operation(self) -> None:
        cases = fuzz.probe_cases()
        text = "\n".join(fuzz.module_blood([(f"k{i}", c.program)])
                          for i, c in enumerate(cases))
        for op, token in fuzz.BIN_TEXT.items():
            if op in ("lt", "le", "gt", "ge", "eq", "ne"):
                continue
            self.assertIn(f" {token} ", text, f"no probe uses {op}")
        for method in (".to_i64()", ".to_u64()", ".to_i32()", ".to_u32()"):
            self.assertIn(method, text)
        self.assertGreater(len(cases), 100)


class CoverageAccounting(unittest.TestCase):
    """A skip is never a pass: the defect these tests exist for.

    `HIP_VISIBLE_DEVICES=-1 ... --campaign 3 --lane hip` used to print
    "3 skip", "no disagreement on any lane" and "result: pass" with exit 0.
    """

    def lane(self, name: str, usable: bool = True, skip: str | None = None) -> fuzz.Lane:
        return fuzz.Lane(name=name, target="x",
                         runner=Path("/bin/true") if usable else None,
                         skip=None if usable else (skip or "unusable"))

    def observation(self, lane: str, outcome: str, index: int = 0) -> fuzz.Observation:
        case = fuzz.generate_case(930000 + index, f"k_fuzz_{index}", words=8)
        return fuzz.Observation(case, lane, fuzz.Verdict(outcome, outcome))

    def test_all_skipped_is_not_a_pass(self) -> None:
        lanes = [self.lane("spv"), self.lane("hip")]
        observations = [self.observation("spv", fuzz.Outcome.SKIP, i) for i in range(3)]
        observations += [self.observation("hip", fuzz.Outcome.SKIP, i) for i in range(3)]
        rows = fuzz.coverage(observations, lanes, 3)
        self.assertEqual([row.state for row in rows], ["skipped", "skipped"])
        self.assertFalse(any(row.verified for row in rows))
        self.assertFalse(fuzz.run_verified(rows, lanes))
        self.assertIn("proved nothing", rows[0].describe())

    def test_one_lane_skipped_is_not_a_pass(self) -> None:
        lanes = [self.lane("spv"), self.lane("hip")]
        observations = [self.observation("spv", fuzz.Outcome.PASS, i) for i in range(3)]
        observations += [self.observation("hip", fuzz.Outcome.SKIP, i) for i in range(3)]
        rows = fuzz.coverage(observations, lanes, 3)
        self.assertEqual([row.state for row in rows], ["verified", "skipped"])
        # hip was set up and then compared nothing: the run must not pass.
        self.assertFalse(fuzz.run_verified(rows, lanes))
        self.assertIn("proved nothing", rows[1].describe())

    def test_partly_skipped_lane_is_not_a_full_pass(self) -> None:
        lanes = [self.lane("hip")]
        observations = [self.observation("hip", fuzz.Outcome.PASS, i) for i in range(4)]
        observations += [self.observation("hip", fuzz.Outcome.SKIP, i) for i in range(2)]
        rows = fuzz.coverage(observations, lanes, 6)
        self.assertEqual(rows[0].state, "partial")
        self.assertEqual((rows[0].compared, rows[0].skipped), (4, 2))
        self.assertFalse(rows[0].verified)
        self.assertFalse(fuzz.run_verified(rows, lanes))
        self.assertIn("compared only 4/6", rows[0].describe())

    def test_full_comparison_verifies(self) -> None:
        lanes = [self.lane("spv"), self.lane("hip")]
        observations = []
        for lane in ("spv", "hip"):
            observations += [self.observation(lane, fuzz.Outcome.PASS, i) for i in range(3)]
        rows = fuzz.coverage(observations, lanes, 3)
        self.assertEqual([row.state for row in rows], ["verified", "verified"])
        self.assertTrue(fuzz.run_verified(rows, lanes))

    def test_unusable_lane_is_named_but_does_not_block(self) -> None:
        lanes = [self.lane("spv"), self.lane("hip", usable=False, skip="no HIP device")]
        observations = [self.observation("spv", fuzz.Outcome.PASS, i) for i in range(2)]
        rows = fuzz.coverage(observations, lanes, 2)
        # The lane that could never be set up is reported, not silently dropped.
        self.assertEqual(rows[1].state, "skipped")
        self.assertIn("no HIP device", rows[1].describe())
        self.assertTrue(fuzz.run_verified(rows, lanes))

    def test_a_wrong_result_is_a_failure_not_a_skip(self) -> None:
        lanes = [self.lane("hip")]
        rows = fuzz.coverage([self.observation("hip", fuzz.Outcome.MISMATCH)], lanes, 1)
        self.assertEqual(rows[0].state, "failed")
        self.assertFalse(rows[0].verified)
        self.assertIn("FAILED", rows[0].describe())

    def test_dispatch_skip_counts_as_skipped_not_compared(self) -> None:
        lanes = [self.lane("hip")]
        rows = fuzz.coverage([self.observation("hip", fuzz.Outcome.SKIP)], lanes, 1)
        self.assertEqual((rows[0].compared, rows[0].skipped), (0, 1))
        self.assertEqual(rows[0].state, "skipped")


class FakeRunner:
    """Stands in for BatchRunner so a mode can be exercised without a device."""

    def __init__(self, lanes: list[fuzz.Lane], outcomes: dict[str, list[str]]) -> None:
        self.lanes = lanes
        self.batch_size = 8
        self.shapes = {}
        self.outcomes = outcomes

    def lane_by_name(self, name: str) -> fuzz.Lane:
        return next(lane for lane in self.lanes if lane.name == name)

    def run_cases(self, cases, label, lanes=None):
        active = lanes if lanes is not None else self.lanes
        observations = []
        for lane in active:
            for index, case in enumerate(cases):
                sequence = self.outcomes.get(lane.name, [fuzz.Outcome.PASS])
                outcome = (sequence[-1] if label == "shrink"
                           else sequence[min(index, len(sequence) - 1)])
                observations.append(fuzz.Observation(case, lane.name,
                                                     fuzz.Verdict(outcome, outcome)))
        return observations


class ModesReportSkips(unittest.TestCase):
    """campaign, ops and self-test must not return success over nothing."""

    def run_mode(self, mode, outcomes: dict[str, list[str]], lanes=None):
        lanes = lanes or [fuzz.Lane(name="hip", target="amdgcn", runner=Path("/bin/true"))]
        runner = FakeRunner(lanes, outcomes)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            if mode == "campaign":
                result = fuzz.campaign(fuzz.Toolchain(blood="blood"), runner, 2, 5, None)
            elif mode == "ops":
                result = fuzz.ops_mode(fuzz.Toolchain(blood="blood"), runner)
            else:
                result = fuzz.self_test(fuzz.Toolchain(blood="blood"), runner, Path("/tmp"))
        return result, out.getvalue()

    def test_campaign_with_every_dispatch_skipped_fails(self) -> None:
        result, text = self.run_mode("campaign", {"hip": [fuzz.Outcome.SKIP]})
        self.assertFalse(result.ok)
        self.assertIn("proved nothing", text)
        self.assertNotIn("result: pass", text)

    def test_campaign_with_a_partial_lane_fails(self) -> None:
        result, text = self.run_mode("campaign", {"hip": [fuzz.Outcome.PASS,
                                                          fuzz.Outcome.SKIP]})
        self.assertFalse(result.ok)
        self.assertIn("compared only 1/2", text)

    def test_campaign_on_two_lanes_with_one_skipped_fails(self) -> None:
        lanes = [fuzz.Lane(name="spv", target="spirv", runner=Path("/bin/true")),
                 fuzz.Lane(name="hip", target="amdgcn", runner=Path("/bin/true"))]
        result, text = self.run_mode("campaign",
                                     {"spv": [fuzz.Outcome.PASS], "hip": [fuzz.Outcome.SKIP]},
                                     lanes)
        self.assertFalse(result.ok)
        self.assertIn("hip proved nothing", text)
        self.assertIn("spv verified 2/2", text)

    def test_campaign_with_a_clean_lane_passes(self) -> None:
        result, text = self.run_mode("campaign", {"hip": [fuzz.Outcome.PASS]})
        self.assertTrue(result.ok)
        self.assertIn("hip verified 2/2", text)

    def test_campaign_whose_control_flow_was_optimized_away_fails(self) -> None:
        lanes = [fuzz.Lane(name="hip", target="amdgcn", runner=Path("/bin/true"))]
        for shape, ok in (((False, True), False), ((True, True), True)):
            runner = FakeRunner(lanes, {"hip": [fuzz.Outcome.PASS]})
            runner.shapes = {"hip": [shape] * 20}
            with contextlib.redirect_stdout(io.StringIO()):
                result = fuzz.campaign(fuzz.Toolchain(blood="blood"), runner, 20, 5, None)
            self.assertEqual(result.ok, ok)

    def test_ops_with_every_dispatch_skipped_fails(self) -> None:
        result, text = self.run_mode("ops", {"hip": [fuzz.Outcome.SKIP]})
        self.assertFalse(result.ok)
        self.assertIn("proved nothing", text)

    def test_self_test_with_every_dispatch_skipped_fails(self) -> None:
        result, text = self.run_mode("self-test", {"hip": [fuzz.Outcome.SKIP]})
        self.assertFalse(result.ok)
        self.assertIn("proved nothing", text)
        self.assertIn("MISSED", text)

    def test_self_test_counts_caught_controls_not_clean_ones(self) -> None:
        # Every control but the first is meant to fail; self-test must still pass.
        lanes = [fuzz.Lane(name="hip", target="amdgcn", runner=Path("/bin/true"))]
        outcomes = [fuzz.Outcome.PASS, fuzz.Outcome.MISMATCH, fuzz.Outcome.UNWRITTEN,
                    fuzz.Outcome.OOB, fuzz.Outcome.MISMATCH]
        runner = FakeRunner(lanes, {"hip": outcomes})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = fuzz.self_test(fuzz.Toolchain(blood="blood"), runner, Path("/tmp"))
        self.assertIn("hip verified 11/11", out.getvalue())
        self.assertTrue(result.ok)


if __name__ == "__main__":
    unittest.main()
