#!/usr/bin/env python3
"""Unit tests for the hill-climb orchestrator support modules (stdlib only)."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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
                "regime": regime, "score": score, "score_low": score,
                "patch_sha256": sha, "measured": measured,
                "win": measured and score > 1.0,
                "contract_sha256": "b" * 64, "baseline_sha256": "f" * 64, "shape": [128, 128, 128],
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
            a.offer(self.entry(score=1.1))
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
        # Any later measurement fills the cell, even one slower than the baseline.
        self.assertTrue(a.offer(self.entry(score=0.8, sha="e" * 64))[0])
        self.assertFalse(a.offer(self.entry(measured=False))[0])
        self.assertEqual(a.dispatch_table(), {})
        self.assertTrue(a.offer(self.entry(score=1.2))[0])
        self.assertIn("gemm", a.dispatch_table())

    def test_worst_session_must_beat_the_elite(self):
        a = archive.Archive()
        a.offer(self.entry(score=1.10))
        self.assertFalse(a.offer(dict(self.entry(score=1.12), score_low=1.09))[0])
        self.assertTrue(a.offer(dict(self.entry(score=1.12), score_low=1.11))[0])

    def test_scores_from_another_baseline_or_contract_do_not_compare(self):
        for field in ("baseline_sha256", "contract_sha256"):
            a = archive.Archive()
            a.offer(self.entry(score=1.0))
            promoted, why = a.offer(dict(self.entry(score=9.0), **{field: "0" * 64}))
            self.assertFalse(promoted)
            self.assertIn(field, why)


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

    def test_correct_kernel_is_retried_until_measured_on_this_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            m = memory.Memory(d, "t")
            attempt = {"patch_sha256": "a", "contract_sha256": "b", "correct": True,
                       "measured": False, "baseline_sha256": "x"}
            m.record_attempt(attempt)
            self.assertIsNotNone(m.seen("a", "b"))
            self.assertIsNone(m.seen("a", "b", "x"))
            m.record_attempt(dict(attempt, measured=True))
            self.assertIsNotNone(m.seen("a", "b", "x"))
            self.assertIsNone(m.seen("a", "b", "y"))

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


# Stands in for vein-verify: a source file holds its speed, "noisy" or "wrong".
FAKE_VERIFIER = r"""#!%s
import json, os, sys
a = sys.argv
val = lambda flag: open(a[a.index(flag) + 1]).read().strip()
src = val("--source")
if "--work-dir" in a:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    with open(os.path.join(a[a.index("--work-dir") + 1], "candidate" + ext), "w") as f:
        f.write(src)
if src == "wrong":
    print(json.dumps({"status": "FAIL_CORRECTNESS"})); sys.exit(1)
rep = {"status": "PASS_CORRECTNESS"}
if "--bench" in a:
    base = val("--baseline-artifact")
    if "noisy" in (src, base):
        rep = {"status": "FAIL_NOISY", "correctness": "PASS",
               "timing": {"status": "NOISY", "median_us": 1.0}}
    else:
        x = float(src) / float(base)
        rep["timing"] = {"median_us": 1.0 / float(src), "speedup_vs_baseline": x,
                         "speedup_low": x, "noise_pct": 0.5,
                         "win": x > 1.005 or base == "1.25"}
print(json.dumps(rep))
""" % sys.executable


class RankingTests(unittest.TestCase):
    TARGET = "harness/tests/candidates/k.cpp"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.repo = os.path.join(self.dir, "repo")
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
               "-c", "commit.gpgsign=false"]
        subprocess.run(git + ["init", "-q", self.repo], check=True)
        subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "base"],
                       cwd=self.repo, check=True)
        self.verifier = self.write("verifier", FAKE_VERIFIER)
        os.chmod(self.verifier, 0o755)
        self.contract = self.write("contract.json", json.dumps(CONTRACT))

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def drive(self, proposals, baseline="1.0", run="p", code=0):
        for name, body in proposals.items():
            self.write("%s/%s/patch.json" % (run, name),
                       json.dumps({"target": self.TARGET, "source": "k.cpp"}))
            self.write("%s/%s/k.cpp" % (run, name), body)
        argv = ["run.py", "--contract", self.contract, "--repo", self.repo,
                "--proposals", os.path.join(self.dir, run),
                "--state", os.path.join(self.dir, "state"),
                "--verifier", self.verifier, "--bench",
                "--baseline", self.write("baseline.cpp", baseline)]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(hc_run.main(), code, err.getvalue())
        if code:
            return err.getvalue()
        rep = json.loads(out.getvalue())
        rep["by_id"] = {r["id"]: r for r in rep["results"]}
        return rep

    def elite(self):
        with open(os.path.join(self.dir, "state", "archive.json")) as f:
            (cell,) = json.load(f)["cells"].values()
        return cell

    def test_faster_kernel_outranks_slower_in_either_order(self):
        rep = self.drive({"1_slow": "0.5", "2_same": "1.0", "3_fast": "2.0",
                          "4_mid": "1.5"})
        scores = {k: v["archive"]["score"] for k, v in rep["by_id"].items()}
        self.assertEqual(scores, {"1_slow": 0.5, "2_same": 1.0, "3_fast": 2.0,
                                  "4_mid": 1.5})
        self.assertFalse(rep["by_id"]["4_mid"]["archive"]["promoted"])
        self.assertEqual(rep["baseline"]["self_speedup"], 1.0)
        self.assertEqual(self.elite()["score"], 2.0)
        self.assertEqual({k for k, v in rep["by_id"].items() if v["win"]},
                         {"3_fast", "4_mid"})

    def test_best_attempt_without_a_win_is_not_dispatched(self):
        rep = self.drive({"a": "1.001"})
        self.assertTrue(rep["by_id"]["a"]["archive"]["promoted"])
        self.assertEqual((rep["wins"], rep["dispatch_table"]), (0, {}))

    def test_baseline_that_beats_itself_stops_the_run(self):
        # The fake verifier reports a win for any comparison with baseline 1.25.
        self.assertIn("against itself", self.drive({"a": "2.0"}, baseline="1.25", code=2))

    def test_noisy_candidate_has_no_score_and_is_retried(self):
        rep = self.drive({"a": "noisy"})
        self.assertIsNone(rep["by_id"]["a"]["archive"]["score"])
        self.assertEqual(rep["dispatch_table"], {})
        rep = self.drive({"a": "noisy"})
        self.assertEqual(rep["skipped"], 0)

    def test_noisy_baseline_never_yields_a_measured_score(self):
        rep = self.drive({"a": "3.0"}, baseline="noisy")
        self.assertIsNone(rep["baseline"]["self_speedup"])
        self.assertFalse(rep["by_id"]["a"]["measured"])
        self.assertEqual(rep["dispatch_table"], {})

    def test_wrong_baseline_stops_the_run(self):
        self.assertIn("failed verification",
                      self.drive({"a": "2.0"}, baseline="wrong", code=2))

    def test_bench_needs_a_baseline(self):
        argv = ["run.py", "--contract", self.contract, "--proposals", self.dir,
                "--state", self.dir, "--bench"]
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            hc_run.main()

    def test_missing_or_invalid_speedup_is_not_a_measurement(self):
        for timing in ({}, {"median_us": 5.0}, {"speedup_vs_baseline": 0},
                       {"speedup_vs_baseline": float("nan")},
                       {"status": "NOISY", "speedup_vs_baseline": 2.0}):
            self.assertIsNone(hc_run.measured_speedup({"timing": timing}), timing)


if __name__ == "__main__":
    unittest.main()
