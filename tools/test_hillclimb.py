#!/usr/bin/env python3
"""Unit tests for the hill-climb orchestrator support modules (stdlib only)."""

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "hillclimb"))

import archive  # noqa: E402
import memory  # noqa: E402
import run as hc_run  # noqa: E402
import sandbox  # noqa: E402

CONTRACT = {"op": "gemm", "kernel": "gemm_f32", "backend": "cpu-plugin",
            "allowed_paths": ["harness/tests/candidates/"],
            "shapes": {"tuning": [[128, 128, 128]]}}


class SandboxTests(unittest.TestCase):
    def test_allowed_path_accepts_inside(self):
        allowed = ["harness/tests/candidates/"]
        self.assertTrue(sandbox.allowed_path("harness/tests/candidates/k.cpp", allowed))
        self.assertTrue(sandbox.allowed_path("harness/tests/candidates/sub/k.cpp", allowed))

    def test_allowed_path_rejects_outside_and_traversal(self):
        allowed = ["harness/tests/candidates/"]
        for bad in ["docs/x.cpp", "harness/tests/candidates/../oracle.cpp",
                    "/etc/passwd", "", "harness/tests/candidatesX/k.cpp"]:
            self.assertFalse(sandbox.allowed_path(bad, allowed), bad)

    def test_regime_buckets(self):
        self.assertEqual(archive.regime_of("gemm", [1, 4096, 4096]), "decode")
        self.assertEqual(archive.regime_of("gemm", [1024, 1024, 4096]), "prefill")
        self.assertEqual(archive.regime_of("gemm", [128, 128, 128]), "mid")
        self.assertEqual(archive.regime_of("transpose", [64, 64]), "layout")

    def test_hint_known_and_unknown(self):
        self.assertIn("edge-tile", sandbox.hint_for("unwritten_output"))
        self.assertEqual(sandbox.hint_for("no_such_class"), "")

    def test_summarize_compresses_report(self):
        report = {
            "status": "FAIL_CORRECTNESS",
            "failure": {"class": "guard_band", "test": "benign",
                        "shape": "[64,64]", "shrunk_shape": "[32,32]",
                        "detail": "guard band byte 3 overwritten"},
            "timing": {"median_us": 12.5, "cov_pct": 0.4},
            "numerical_margin": {"max_ulp_error": 1.0,
                                 "max_condition_scaled_err": 0.25},
        }
        s = sandbox.summarize(report)
        self.assertEqual(s["failure_class"], "guard_band")
        self.assertEqual(s["shrunk_shape"], "[32,32]")
        self.assertIn("outside the output buffer", s["hint"])
        self.assertEqual(s["max_condition_scaled_err"], 0.25)
        self.assertLess(len(json.dumps(s)), 1024)


class ArchiveTests(unittest.TestCase):
    def entry(self, regime="mid", score=1.0, sha="a" * 64, measured=True):
        return {"target": "harness/tests/candidates/k.cpp", "op": "gemm",
                "regime": regime, "score": score, "patch_sha256": sha,
                "measured": measured,
                "contract_sha256": "b" * 64, "shape": [128, 128, 128],
                "timing": {"median_us": 10.0} if measured else None}

    def test_only_better_candidate_is_promoted(self):
        a = archive.Archive()
        promoted, why = a.offer(self.entry(score=1.0))
        self.assertTrue(promoted, why)
        promoted, _ = a.offer(self.entry(score=0.9, sha="c" * 64))
        self.assertFalse(promoted)
        promoted, _ = a.offer(self.entry(score=1.5, sha="d" * 64))
        self.assertTrue(promoted)
        self.assertEqual(a.cells[archive.cell("gemm", "mid",
                                              self.entry()["target"])]["patch_sha256"],
                         "d" * 64)

    def test_regimes_do_not_displace_each_other(self):
        a = archive.Archive()
        self.assertTrue(a.offer(self.entry(regime="decode", score=1.0))[0])
        self.assertTrue(a.offer(self.entry(regime="prefill", score=0.5))[0])
        self.assertEqual(len(a.cells), 2)

    def test_save_load_roundtrip_and_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "archive.json")
            a = archive.Archive(path=path)
            a.offer(self.entry())
            a.save()
            b = archive.Archive.load(path)
            self.assertEqual(a.cells, b.cells)
            table = b.dispatch_table()
            self.assertEqual(table["gemm"]["mid"]["contract_sha256"], "b" * 64)

    def test_unmeasured_elite_is_archived_but_not_dispatched(self):
        a = archive.Archive()
        self.assertTrue(a.offer(self.entry(measured=False))[0])
        self.assertEqual(len(a.cells), 1)
        self.assertEqual(a.dispatch_table(), {})
        # A later measured win fills the cell and enters the dispatch table.
        self.assertTrue(a.offer(self.entry(score=1.2, sha="e" * 64))[0])
        self.assertIn("gemm", a.dispatch_table())


class MemoryTests(unittest.TestCase):
    def test_dedupe_by_patch_and_contract(self):
        with tempfile.TemporaryDirectory() as d:
            m = memory.Memory(d, "cpu-plugin")
            self.assertIsNone(m.seen("a" * 64, "b" * 64))
            m.record_attempt({"patch_sha256": "a" * 64, "contract_sha256": "b" * 64,
                              "status": "FAIL_CORRECTNESS"})
            again = memory.Memory(d, "cpu-plugin")
            prior = again.seen("a" * 64, "b" * 64)
            self.assertEqual(prior["status"], "FAIL_CORRECTNESS")
            self.assertIsNone(again.seen("a" * 64, "c" * 64))

    def test_lessons_persist_and_render(self):
        with tempfile.TemporaryDirectory() as d:
            m = memory.Memory(d, "rocm:gfx1151")
            m.record_lesson({"status": "FAIL_CORRECTNESS",
                             "lesson": "fp16 accumulation fails the Higham bound"})
            text = memory.Memory(d, "rocm:gfx1151").lessons_text()
            self.assertIn("rocm:gfx1151", text)
            self.assertIn("Higham", text)

    def test_corrupt_line_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.jsonl")
            with open(path, "w") as f:
                f.write('{"status": "ok"}\n')
                f.write("not json\n")
            m = memory.Memory(d, "t")
            self.assertEqual(len(m._attempts), 1)


class DiscoverTests(unittest.TestCase):
    def make_proposal(self, root, name, target, source="kernel.cpp", body="int x;"):
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "patch.json"), "w") as f:
            json.dump({"target": target, "source": source}, f)
        if body is not None:
            with open(os.path.join(d, source), "w") as f:
                f.write(body)
        return d

    def test_discovers_allowed_and_flags_problems(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_proposal(d, "good", "harness/tests/candidates/k.cpp")
            self.make_proposal(d, "outside", "docs/k.cpp")
            self.make_proposal(d, "missing", "harness/tests/candidates/m.cpp",
                               body=None)
            os.makedirs(os.path.join(d, "nomanifest"))
            found = {p["id"]: p for p in hc_run.discover(d, CONTRACT)}
            self.assertIn("bytes", found["good"])
            self.assertEqual(len(found["good"]["sha256"]), 64)
            self.assertIn("outside allowed_paths", found["outside"]["error"])
            self.assertIn("missing source", found["missing"]["error"])
            self.assertIn("missing patch.json", found["nomanifest"]["error"])

    def test_same_source_has_same_hash(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_proposal(d, "a", "harness/tests/candidates/k.cpp", body="int y;")
            self.make_proposal(d, "b", "harness/tests/candidates/k.cpp", body="int y;")
            found = sorted(hc_run.discover(d, CONTRACT), key=lambda p: p["id"])
            self.assertEqual(found[0]["sha256"], found[1]["sha256"])


if __name__ == "__main__":
    unittest.main()
