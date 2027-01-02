#!/usr/bin/env python3
"""Unit tests for tools/blood_fuzz.py (R02 Blood differential fuzzer + shrinker)."""

from __future__ import annotations

import re
import unittest
from unittest import mock

import blood_fuzz as bf


class BloodFuzzUnitTests(unittest.TestCase):
    def test_all_generators_deterministic_and_nonempty(self) -> None:
        for fam in bf.GENERATORS:
            c1 = bf.generate_case(seed=42, family=fam, idx=1)
            c2 = bf.generate_case(seed=42, family=fam, idx=1)
            self.assertEqual(c1, c2)
            self.assertEqual(c1.family, fam)
            self.assertIn("let __res: i64 =", c1.body)
            rendered = bf.render_single(c1, expected=123)
            self.assertTrue(rendered.startswith("namespace fuzz\n"))
            self.assertIn('test "case_42"', rendered)
            self.assertIn("assert __res == 123i64", rendered)

    def test_render_batch_contains_all_cases(self) -> None:
        cases = [bf.generate_case(seed=100 + i, family=fam, idx=i) for i, fam in enumerate(bf.GENERATORS)]
        src = bf.render_batch(cases, expected_map=None)
        for c in cases:
            self.assertIn(f'test "case_{c.seed}"', src)
        self.assertEqual(src.count("let _ = dbg(__res)"), len(cases))

    def test_parse_dbg_checksums_handles_positive_and_negative(self) -> None:
        sample = """
query-v2 test scope=workspace
fuzz.case_100 (depth 0, Direct) native
  pass cases=1
main.blood:18: 42
fuzz.case_101 (depth 0, Direct) native
  pass cases=1
main.blood:41: -9223372036854775808
ok listed=0 picked=2 executed=2 passed=2 failed=0 skipped=0 refused=0
"""
        parsed = bf.parse_dbg_checksums(sample)
        self.assertEqual(parsed, {100: 42, 101: -9223372036854775808})

    def test_classify_failure_matrix(self) -> None:
        self.assertIsNone(bf.classify_failure(0, "ok", "vm"))
        self.assertEqual(
            bf.classify_failure(1, "ERROR: AddressSanitizer: heap-use-after-free", "asan"),
            "asan_error",
        )
        self.assertEqual(
            bf.classify_failure(1, "runtime error: signed integer overflow", "ubsan"),
            "ubsan_error",
        )
        self.assertEqual(
            bf.classify_failure(101, "thread 'main' panicked at compiler/own.blood:42", "dev"),
            "compiler_crash",
        )
        self.assertEqual(
            bf.classify_failure(2, "refused fuzz.case_1: [access] rejected use_after_move", "dev"),
            "rejected",
        )
        # Rejected on a downstream lane after dev accepted it IS a real bug.
        self.assertEqual(
            bf.classify_failure(2, "refused fuzz.case_1: [check] rejected type_mismatch", "vm"),
            "lane_reject_vm",
        )
        self.assertEqual(
            bf.classify_failure(1, "fail cases=1: blood trap: assert_failed", "vm"),
            "vm_vs_native_mismatch",
        )
        self.assertEqual(
            bf.classify_failure(1, "fail cases=1: blood trap: assert_failed", "release"),
            "opt_mismatch",
        )
        self.assertEqual(
            bf.classify_failure(124, "TIMEOUT (30s)", "release"),
            "timeout_release",
        )

    def test_typed_programs_have_a_model_or_a_violation(self) -> None:
        kinds = set()
        for seed in range(400):
            case = bf.generate_case(seed, "typed")
            self.assertEqual(case.must_reject, case.model is None)
            self.assertEqual(case.must_reject, bool(case.rules))
            kinds |= {h.hole for h in case.program.holes()}
        self.assertEqual(kinds, set(bf.blood_fuzz_typed.HOLE_RULES))

    def test_typed_programs_keep_views_in_structs_and_enums(self) -> None:
        src = "\n".join(bf.blood_fuzz_typed.generate(seed, "t").helpers() for seed in range(60))
        self.assertRegex(src, r"struct H\d+_t \{[^}]*: view ")
        self.assertRegex(src, r"struct H\d+_t \{[^}]*: \[")
        self.assertRegex(src, r"enum K\d+_t \{.*: view ")

    def test_typed_programs_view_inline_arrays_and_stash_views(self) -> None:
        programs = [bf.blood_fuzz_typed.generate(seed, "t") for seed in range(60)]
        src = "\n".join(p.helpers() + p.body() for p in programs)
        self.assertRegex(src, r"struct S\d+_t \{[^}]*; \d\]")
        self.assertRegex(src, r"let w\d+: view .* = \w+(\.f\d)*\[\d\]")
        self.assertRegex(src, r"let w\d+: \[.*\] = \w+(\.f\d)*\[\d\.\.\d\]")
        self.assertRegex(src, r"stash_\w+\(mut o\d+, k\d+\)")

    def test_names_bound_from_a_named_view_count_as_one(self) -> None:
        t = bf.blood_fuzz_typed
        text = t.opt(t.STR)
        for head, expected in (("w1", True), ("w1.f0", True), ("x1", False)):
            gen = t.Gen(1, "t")
            gen.match(text, head, lambda env: None, "view", 9)
            self.assertEqual(bool(gen.from_view), expected, head)
            self.assertTrue(all(gen.named_view(n) for n in gen.from_view))

    def test_typed_identifiers_fit_the_length_limit(self) -> None:
        # Seed 1301176 nests generic types deeply enough to need shortened names.
        program = bf.blood_fuzz_typed.generate(1301176, "t1301176")
        src = "\n".join(program.helpers() + program.body())
        self.assertLessEqual(max(map(len, re.findall(r"\w+", src))), 128)

    def test_model_unwinds_like_blood(self) -> None:
        t = bf.blood_fuzz_typed
        log: list[str] = []

        def note(word: str, deferred: str = "") -> object:
            return t.Stmt(lambda ind: [], lambda env: log.append(word), deferred=deferred)

        def boom(env: dict) -> None:
            raise t.Fail(1)

        fail = t.Stmt(lambda ind: [], boom)
        inner = t.Block([note("inner", "errdefer"), fail, note("skipped")])
        nested = t.Stmt(lambda ind: [], inner.run, [inner])
        body = t.Block([note("d1", "defer"), note("e2", "errdefer"), nested, note("late", "defer")])
        with self.assertRaises(t.Fail):
            body.run({})
        self.assertEqual(log, ["inner", "e2", "d1"])
        log.clear()
        t.Block([note("d", "defer"), note("e", "errdefer"), note("body")]).run({})
        self.assertEqual(log, ["body", "d"])

    def test_results_depend_on_how_cleanup_runs(self) -> None:
        t = bf.blood_fuzz_typed

        def results() -> list[int]:
            return [t.generate(seed, "t").expected() for seed in range(150)]

        def wrong(order, when):
            def run(self, env: dict) -> None:
                defers, failed = [], False
                try:
                    for s in self.stmts:
                        if s.deferred:
                            defers.append(s)
                        elif s.hole is None:
                            s.run(env)
                except t.Fail:
                    failed = True
                    raise
                finally:
                    for s in order(defers):
                        if when(s.deferred, failed):
                            s.run(env)

            return run

        right = results()
        with mock.patch.object(t.Block, "run", wrong(reversed, lambda w, f: f or w == "defer")):
            self.assertEqual(results(), right)
        for name, order, when in (
            ("forward order", list, lambda w, f: f or w == "defer"),
            ("errdefer never", reversed, lambda w, f: w == "defer"),
            ("errdefer always", reversed, lambda w, f: True),
            ("defer skipped on failure", reversed, lambda w, f: not f),
        ):
            with self.subTest(name), mock.patch.object(t.Block, "run", wrong(order, when)):
                self.assertNotEqual(results(), right)

    def test_model_disagreement_is_a_finding(self) -> None:
        case = next(c for c in (bf.generate_case(s, "typed") for s in range(50)) if not c.must_reject)
        out = f"main.blood:9: {case.model + 1}\nok"
        with (
            mock.patch.object(bf, "run_blood_test", return_value=(0, out)),
            mock.patch.object(bf, "parse_dbg_checksums", return_value={case.seed: case.model + 1}),
        ):
            self.assertEqual(bf.check_single_case(case)[0], "model_mismatch")

    def test_violation_must_be_refused_for_its_own_rule(self) -> None:
        case = next(c for c in (bf.generate_case(s, "typed") for s in range(50)) if c.must_reject)
        for text, want in ((case.rules[0], "rejected"), ("type_mismatch", "wrong_diagnostic")):
            out = f"refused fuzz.case: [access] rejected {text}: x"
            with mock.patch.object(bf, "run_blood_test", return_value=(2, out)):
                self.assertEqual(bf.check_single_case(case)[0], want)

    def test_typed_shrinker_keeps_the_trigger(self) -> None:
        case = next(
            c for c in (bf.generate_case(s, "typed") for s in range(200))
            if not c.must_reject and "std.mem.swap" in c.helpers
        )
        before = len(case.program.helpers().splitlines())
        case.program.shrink(lambda p: "std.mem.swap" in p.helpers(), max_probes=2000)
        self.assertIn("std.mem.swap", case.program.helpers())
        self.assertLess(len(case.program.helpers().splitlines()), before)
        case.program.expected()

    def test_accepting_an_unsound_program_is_a_finding(self) -> None:
        case = bf.GeneratedCase(1, "own_slice", "", "    let __res: i64 = 0i64", must_reject=True)
        with mock.patch.object(bf, "run_blood_test", return_value=(0, "ok")):
            self.assertEqual(bf.check_single_case(case)[0], "accepted_unsound")

    def test_campaign_accounts_for_every_program(self) -> None:
        def verdict(case, **_):
            if case.must_reject:
                return "rejected", "", "", "refused x: [access] rejected live_view"
            return "opt_mismatch", "blood test --engine native --release", "src", "failed"

        with (
            mock.patch.object(bf, "get_blood_version", return_value="v"),
            mock.patch.object(bf, "run_blood_test", return_value=(1, "failed")),
            mock.patch.object(bf, "check_single_case", side_effect=verdict),
        ):
            st = bf.run_campaign(30, 7000, 5, ["view_reborrow_stress"], None, shrink=False)
        self.assertEqual(st["executed"], 30)
        self.assertEqual(sum(st[k] for k in bf.OUTCOMES), 30)
        self.assertEqual(st["findings"], 1)
        self.assertGreater(st["duplicate_findings"], 0)
        self.assertEqual(len(st["duplicate_summaries"]), st["duplicate_findings"])
        self.assertGreater(st["rejected_expected"], 0)

    def test_failure_signature_normalizes_numbers(self) -> None:
        s1 = bf.failure_signature("asan_error", "ERROR: AddressSanitizer on address 0x1234 at line 12")
        s2 = bf.failure_signature("asan_error", "ERROR: AddressSanitizer on address 0x1234 at line 99")
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 12)

    def test_shrink_source_reduces_known_bad_program(self) -> None:
        # Synthetic program where only the line containing `TRIGGER_BUG` triggers asan_error.
        src = "\n".join(
            [
                "namespace fuzz",
                "fn dead1() -> i64 { 1i64 }",
                "fn dead2() -> i64 { 2i64 }",
                "fn dead3() -> i64 { 3i64 }",
                "fn dead4() -> i64 { 4i64 }",
                'test "case_1" {',
                "    let a = 1i64",
                "    let b = 2i64",
                "    let c = 3i64",
                "    TRIGGER_BUG",
                "    let d = 4i64",
                "    assert a == 1i64",
                "}",
            ]
        ) + "\n"

        def fake_run(cand_src: str, args: list[str], blood_bin: str, timeout: int) -> tuple[int, str]:
            if "TRIGGER_BUG" in cand_src and cand_src.startswith("namespace fuzz"):
                return 1, "ERROR: AddressSanitizer: heap-use-after-free"
            return 0, "ok"

        with mock.patch.object(bf, "run_blood_test", side_effect=fake_run):
            shrunk = bf.shrink_source(
                src,
                target_kind="asan_error",
                lane_flags=["--engine", "native", "--asan"],
                lane_name="asan",
                max_probes=60,
            )

        self.assertIn("TRIGGER_BUG", shrunk)
        self.assertTrue(shrunk.startswith("namespace fuzz"))
        self.assertLess(len(shrunk.splitlines()), len(src.splitlines()))
        self.assertLessEqual(len(shrunk.splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
