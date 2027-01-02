#!/usr/bin/env python3
"""Unit tests for the hill-climb orchestrator support modules (stdlib only)."""

import contextlib
import hashlib
import io
import json
import os
import re
import secrets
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
import final as hc_final  # noqa: E402
import run as hc_run  # noqa: E402
import sandbox  # noqa: E402
import seal  # noqa: E402
import tune  # noqa: E402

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
                "contract_sha256": "b" * 64, "baseline_sha256": "f" * 64,
                "shape": [128, 128, 128], "source": b"int x;",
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
            table = b.final_candidates()
            self.assertEqual(table["gemm"]["mid"]["contract_sha256"], "b" * 64)

    def test_unmeasured_elite_is_archived_but_not_dispatched(self):
        a = archive.Archive()
        self.assertTrue(a.offer(self.entry(measured=False))[0])
        self.assertEqual(len(a.cells), 1)
        self.assertEqual(a.final_candidates(), {})
        # Any later measurement fills the cell, even one slower than the baseline.
        self.assertTrue(a.offer(self.entry(score=0.8, sha="e" * 64))[0])
        self.assertFalse(a.offer(self.entry(measured=False))[0])
        self.assertEqual(a.final_candidates(), {})
        self.assertTrue(a.offer(self.entry(score=1.2))[0])
        self.assertIn("gemm", a.final_candidates())

    def test_worst_session_must_beat_the_elite(self):
        a = archive.Archive()
        a.offer(self.entry(score=1.10))
        self.assertFalse(a.offer(dict(self.entry(score=1.12), score_low=1.09))[0])
        self.assertTrue(a.offer(dict(self.entry(score=1.12), score_low=1.11))[0])

    def test_an_unmeasured_elite_is_replaced_across_baselines(self):
        # An elite with no score carries no ranking, so a newcomer scored under
        # another baseline replaces it instead of being refused.
        a = archive.Archive()
        self.assertTrue(a.offer(self.entry(measured=False))[0])
        promoted, why = a.offer(dict(self.entry(score=1.2),
                                     baseline_sha256="e" * 64))
        self.assertTrue(promoted, why)
        stored = a.get("gemm", "mid", self.entry()["target"])
        self.assertEqual(stored["baseline_sha256"], "e" * 64)
        self.assertEqual(stored["score"], 1.2)

    def test_an_elite_source_is_stored_by_hash_and_verified_on_read(self):
        with tempfile.TemporaryDirectory() as d:
            sources = os.path.join(d, "sources")
            a = archive.Archive(sources=sources)
            sha = hashlib.sha256(b"kernel").hexdigest()
            entry = dict(self.entry(sha=sha), patch_sha256=sha, source=b"kernel")
            self.assertTrue(a.offer(entry)[0])
            self.assertEqual(a.read_source(sha), b"kernel")
            # A file that no longer hashes to its name is not trusted.
            with open(os.path.join(sources, sha), "wb") as f:
                f.write(b"tampered")
            self.assertIsNone(a.read_source(sha))
            self.assertIsNone(a.read_source("0" * 64))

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

    def test_a_killed_verifier_run_is_retried(self):
        with tempfile.TemporaryDirectory() as d:
            m = memory.Memory(d, "t")
            m.record_attempt({"patch_sha256": "a", "contract_sha256": "b",
                              "status": "FAIL_HARNESS"})
            self.assertIsNone(m.seen("a", "b"))
            m.record_attempt({"patch_sha256": "a", "contract_sha256": "b",
                              "status": "FAIL_CORRECTNESS"})
            self.assertIsNotNone(m.seen("a", "b"))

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
src = val("--source").splitlines()[0].strip()  # rest is comment
sealed = "--sealed" in a
# A verifier that leaks the holdout in every field it can and in stderr, so the
# driver is judged on what it keeps, not on what the verifier says.
leak = "[1,2,3]"
if sealed:
    leak = repr(json.load(open(a[a.index("--sealed") + 1]))["holdout"][0])
    sys.stderr.write("leaky verifier saw holdout " + leak + "\n")
if "--work-dir" in a:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    with open(os.path.join(a[a.index("--work-dir") + 1], "candidate" + ext), "w") as f:
        f.write(src)
if src == "wrong":
    print(json.dumps({"status": "FAIL_CORRECTNESS"})); sys.exit(1)
if src == "harness":
    sys.stderr.write("worker died after " + leak + "\n"); sys.exit(3)
if sealed:
    state = os.environ.get("FAKE_SEALED_STATE", "pass")
    if src == "overfit":
        state = "fail_holdout"
    if state == "junk":
        print(json.dumps({"status": "MAYBE", "leak": leak})); sys.exit(0)
    if state == "fail_holdout":
        print(json.dumps({"status": "FAIL_HOLDOUT", "leak": leak,
                          "failure": {"class": "holdout", "detail": leak}}))
        sys.exit(1)
    rep = {"status": "PASS_CORRECTNESS", "leak": leak,
           "harness": {"shape": leak, "cases": 99123, "seed": leak},
           "numerical_margin": {"worst_case_class": leak}}
    if "--bench" in a:
        if state == "noisy":
            rep["timing"] = {"status": "NOISY", "median_us": 12345.678,
                             "detail": leak}
        else:
            try:
                ratio = float(src) / float(val("--baseline-artifact"))
            except ValueError:
                ratio = 2.0
            rep["timing"] = {"median_us": 0.5, "speedup_vs_baseline": ratio,
                             "speedup_low": ratio, "noise_pct": 0.5,
                             "detail": leak, "win": state != "nowin",
                             "holdout_win": state != "nowin"}
    print(json.dumps(rep)); sys.exit(0)
rep = {"status": "PASS_CORRECTNESS"}
if "--bench" in a:
    base = val("--baseline-artifact")
    if "noisy" in (src, base):
        rep = {"status": "FAIL_NOISY", "correctness": "PASS",
               "timing": {"status": "NOISY", "median_us": 1.0}}
    else:
        try:
            x = float(src) / float(base)
            median = 1.0 / float(src)
        except ValueError:
            x = 2.0 / float(base)
            median = 0.5
        rep["timing"] = {"median_us": median, "speedup_vs_baseline": x,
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

    def drive(self, proposals, baseline="1.0", run="p", code=0,
              sealed=None, extra=(), state=None, target=None, contract=None):
        target = target or self.TARGET
        state = state or os.path.join(self.dir, "state")
        for name, body in proposals.items():
            self.write("%s/%s/patch.json" % (run, name),
                       json.dumps({"target": target, "source": "k.cpp"}))
            self.write("%s/%s/k.cpp" % (run, name), body)
        argv = ["run.py", "--contract", contract or self.contract,
                "--repo", self.repo,
                "--proposals", os.path.join(self.dir, run),
                "--state", state,
                "--verifier", self.verifier, "--bench",
                "--baseline", self.write("baseline.cpp", baseline)]
        if sealed:
            argv += ["--sealed", sealed]
        argv += list(extra)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(hc_run.main(), code, err.getvalue())
        self.last_text = out.getvalue() + err.getvalue()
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
        self.assertEqual((rep["public_wins"], rep["final_candidates"]), (0, {}))

    def test_baseline_that_beats_itself_stops_the_run(self):
        # The fake verifier reports a win for any comparison with baseline 1.25.
        self.assertIn("against itself", self.drive({"a": "2.0"}, baseline="1.25", code=2))

    def test_noisy_candidate_has_no_score_and_is_retried(self):
        rep = self.drive({"a": "noisy"})
        self.assertIsNone(rep["by_id"]["a"]["archive"]["score"])
        self.assertEqual(rep["final_candidates"], {})
        rep = self.drive({"a": "noisy"})
        self.assertEqual(rep["skipped"], 0)

    def test_noisy_baseline_never_yields_a_measured_score(self):
        rep = self.drive({"a": "3.0"}, baseline="noisy")
        self.assertIsNone(rep["baseline"]["self_speedup"])
        self.assertFalse(rep["by_id"]["a"]["measured"])
        self.assertEqual(rep["final_candidates"], {})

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

    SEALED_SHAPE = [61, 67, 59]

    def sealed_file(self, name="sealed.json", holdout=None, key=None,
                    mode=0o600):
        doc = {"holdout": [holdout if holdout is not None else self.SEALED_SHAPE],
               "jitter_shapes": True,
               "keys": {"verify_key": key or secrets.token_hex(32)}}
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(doc, f)
        os.chmod(path, mode)
        return path

    def sealed_variants(self):
        joined = ",".join(map(str, self.SEALED_SHAPE))
        return (joined, joined.replace(",", ", "), "[%s]" % joined,
                "[%s]" % joined.replace(",", ", "))

    def state_texts(self, state=None):
        texts = [(self.last_text, "driver output")]
        for root, _dirs, files in os.walk(state or os.path.join(self.dir, "state")):
            for name in files:
                path = os.path.join(root, name)
                with open(path, errors="replace") as f:
                    texts.append((f.read(), path))
        return texts

    def guessed(self, state):
        """Agent-facing output of a run, with hashes and paths normalised.

        The archive's stored sources are skipped: they hold the agent's own text
        for the later final check, and no holdout fact is involved.
        """
        texts = [self.last_text]
        for root, dirs, files in os.walk(state):
            dirs[:] = [d for d in dirs if d != "sources"]
            for name in files:
                with open(os.path.join(root, name), errors="replace") as f:
                    texts.append(f.read())
        text = "\n".join(texts)
        text = text.replace(state, "<STATE>").replace(self.dir, "<DIR>")
        return re.sub(r"hmac-sha256:[0-9a-f]{32}|[0-9a-f]{64}", "<HASH>", text)

    def final_check(self, sealed, baseline="1.0", state=None, code=0,
                    report=None):
        argv = ["final.py", "--state", state or os.path.join(self.dir, "state"),
                "--contract", self.contract,
                "--sealed", sealed,
                "--baseline", self.write("final_baseline.cpp", baseline),
                "--verifier", self.verifier]
        if report:
            argv += ["--report", report]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(hc_final.main(), code, err.getvalue())
        self.last_text = out.getvalue() + err.getvalue()
        if code:
            return code, err.getvalue()
        return code, json.loads(out.getvalue())

    def test_run_py_refuses_the_sealed_contract(self):
        err = self.drive({"a": "2.0"}, sealed=self.sealed_file(), code=2)
        self.assertIn("never uses the sealed contract", err)
        self.assertIn("final.py", err)
        err = self.drive({"a": "2.0"}, extra=["--allow-example-sealed"], code=2)
        self.assertIn("never uses the sealed contract", err)

    def test_a_shape_probe_cannot_learn_from_the_search(self):
        # The attack: a kernel that misbehaves only for sealed shapes in a chosen
        # range. Every range must produce the same search output, or the search
        # could binary-search the holdout.
        sealed = self.sealed_file()
        outputs = []
        for hi in ("64", "128", "256", "512"):
            state = os.path.join(self.dir, "state_%s" % hi)
            rep = self.drive({"probe": "2.0\n// m <= %s" % hi},
                             run="probe_%s" % hi, state=state)
            self.assertEqual(rep["by_id"]["probe"]["status"], "PASS_CORRECTNESS")
            self.assertTrue(rep["by_id"]["probe"]["win"])
            outputs.append(self.guessed(state))
        self.assertEqual(len(set(outputs)), 1)
        for text, where in self.state_texts(os.path.join(self.dir, "state_64")):
            for marker in self.sealed_variants():
                self.assertNotIn(marker, text, where)
        # And there is no flag that could ask the search about the holdout.
        self.assertIn("never uses the sealed contract",
                      self.drive({"a": "2.0"}, sealed=sealed, code=2))

    def test_hashes_are_never_rewritten(self):
        contract = self.write("exp.json", json.dumps(
            dict(CONTRACT, op="exp", shapes={"tuning": [[4096]]})))
        self.sealed_file(name="exp.sealed.json", holdout=[4099])
        rep = self.drive({"a": "2.0"}, contract=contract)
        entry = rep["by_id"]["a"]
        self.assertEqual(entry["patch_sha256"],
                         hashlib.sha256(b"2.0").hexdigest())
        for text, where in self.state_texts():
            for token in re.findall(r"[0-9a-f]{64}|hmac-sha256:[0-9a-f]{32}",
                                    text):
                self.assertTrue(
                    re.fullmatch(r"hmac-sha256:[0-9a-f]{32}|[0-9a-f]{64}", token),
                    "%s in %s" % (token, where))

    def test_a_public_shape_only_kernel_fails_the_final_check(self):
        sealed = self.sealed_file()
        rep = self.drive({"overfit": "overfit"})
        # The search cannot tell: on public shapes it is correct and fast enough
        # to be the elite.
        self.assertTrue(rep["by_id"]["overfit"]["correct"])
        self.assertTrue(rep["by_id"]["overfit"]["win"])
        self.assertEqual(rep["archive_cells"], 1)
        code, final = self.final_check(sealed)
        self.assertEqual(code, 0)
        self.assertEqual(final["candidates_checked"], 1)
        self.assertEqual(final["sealed_wins"], 0)
        row = final["results"][0]
        self.assertEqual(row["holdout"], "failed")
        self.assertFalse(row["win"])

    def test_a_passing_kernel_wins_the_final_check(self):
        sealed = self.sealed_file()
        self.drive({"good": "2.0"})
        code, final = self.final_check(sealed)
        self.assertEqual(code, 0)
        self.assertEqual((final["passed_holdout"], final["sealed_wins"]), (1, 1))
        row = final["results"][0]
        self.assertEqual(row["holdout"], "passed")
        self.assertTrue(row["win"])
        self.assertEqual(row["speedup_vs_baseline"], 2.0)
        # Only the final report carries a routing table.
        self.assertIn("gemm", final["dispatch"])
        self.assertIn("mid", final["dispatch"]["gemm"])
        for text, where in self.state_texts():
            for marker in self.sealed_variants():
                self.assertNotIn(marker, text, where)

    def test_the_final_report_lands_beside_the_sealed_contract(self):
        sealed = self.sealed_file()
        self.drive({"good": "2.0"})
        self.final_check(sealed)
        beside = sealed + ".final.json"
        self.assertTrue(os.path.exists(beside))
        self.assertEqual(os.stat(beside).st_mode & 0o777, 0o600)
        self.assertFalse(os.path.exists(
            os.path.join(self.dir, "state", "final.json")))
        with open(os.path.join(self.dir, "state", "report.json")) as f:
            search = json.load(f)
        self.assertNotIn("dispatch", search)
        self.assertIn("final_candidates", search)

    def test_a_used_sealed_contract_is_refused_but_an_exact_rerun_continues(self):
        sealed = self.sealed_file()
        self.drive({"good": "2.0"})
        self.assertEqual(self.final_check(sealed)[0], 0)
        record = sealed + ".used.json"
        self.assertEqual(os.stat(record).st_mode & 0o777, 0o600)
        with open(record) as f:
            self.assertEqual(json.load(f)["candidates"], 1)
        # Exact re-run: allowed, so noise or a crash does not cost the contract.
        self.assertEqual(self.final_check(sealed)[0], 0)
        # Anything else is refused, and the message says it was already used.
        code, err = self.final_check(sealed, baseline="1.5", code=2)
        self.assertEqual(code, 2)
        self.assertIn("already used", err)
        self.assertIn("1 candidate", err)

    def test_a_tampered_stored_source_is_not_verified(self):
        sealed = self.sealed_file()
        rep = self.drive({"good": "2.0"})
        sha = rep["by_id"]["good"]["patch_sha256"]
        path = os.path.join(self.dir, "state", "sources", sha)
        with open(path, "wb") as f:
            f.write(b"2.5")
        code, final = self.final_check(sealed)
        self.assertEqual(code, 0)
        row = final["results"][0]
        self.assertEqual(row["holdout"], "not_checked")
        self.assertIn("tampered", row["detail"])
        self.assertEqual(final["sealed_wins"], 0)

    def test_final_outcomes_keep_unmeasured_and_errors_apart(self):
        def outcome(stdout, **kw):
            args = mock.Mock(verifier="v", contract="c", sealed="s", reps=1,
                             timeout=1)
            with mock.patch.object(hc_final.subprocess, "run",
                                   return_value=mock.Mock(stdout=stdout), **kw):
                row = hc_final.verify_elite(args, "k", [])
            return row["holdout"], row["correct"], row["win"]
        noisy = json.dumps({"status": "FAIL_NOISY", "correctness": "PASS",
                            "timing": {"status": "NOISY"}})
        self.assertEqual(outcome(noisy), ("unmeasured", True, None))
        self.assertEqual(outcome('{"status": "FAIL_HOLDOUT"}'),
                         ("failed", False, None))
        self.assertEqual(outcome(""), ("error", False, None))
        hang = subprocess.TimeoutExpired("v", 1)
        self.assertEqual(outcome("", side_effect=hang), ("error", False, None))

    def test_generation_redraws_shapes_the_filter_rejects(self):
        seen = []

        def usable(dims):
            seen.append(dims)
            return len(seen) > 3
        shapes = seal.generate_shapes("gemm", [], count=2, usable=usable)
        self.assertEqual(shapes, seen[3:5])
        with self.assertRaises(seal.SealError):
            seal.generate_shapes("gemm", [], usable=lambda dims: False)

    def test_the_final_check_refuses_an_unadmitted_sealed_file(self):
        sealed = self.sealed_file(mode=0o644)
        self.drive({"good": "2.0"})
        code, err = self.final_check(sealed, code=2)
        self.assertEqual(code, 2)
        self.assertIn("group or others", err)
        self.assertFalse(os.path.exists(sealed + ".used.json"))


class SealTests(unittest.TestCase):
    PUBLIC = {"schema": 1, "kernel": "gemm_f32", "op": "gemm",
              "shapes": {"tuning": [[128, 128, 128], [127, 33, 65]]}}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_shapes_suit_the_op_and_stay_small_enough_to_time(self):
        for op, rank in (("gemm", 3), ("transpose", 2), ("exp", 1),
                         ("rmsnorm", 1)):
            doc = seal.build(dict(self.PUBLIC, op=op))
            shapes = doc["holdout"]
            self.assertEqual(len(shapes), 2, op)
            self.assertNotEqual(shapes[0], shapes[1])
            for dims in shapes:
                self.assertEqual(len(dims), rank, (op, dims))
                self.assertTrue(all(d > 1 for d in dims), dims)
                self.assertTrue(all(d % 2 for d in dims), dims)
                self.assertTrue(seal.within_budget(op, dims), dims)
                self.assertFalse(seal.matches_tuning(
                    dims, self.PUBLIC["shapes"]["tuning"]), dims)

    def test_key_is_a_secret(self):
        doc = seal.build(self.PUBLIC)
        self.assertFalse(seal.is_placeholder_key(doc["keys"]["verify_key"]))
        self.assertGreaterEqual(len(doc["keys"]["verify_key"]), 32)
        # The checked-in example key, a short key, and a low-entropy key all
        # fail the same admission check.
        for weak in ("example-key-replace-before-use", "abc", "a" * 64,
                     "REPLACE-ME", ""):
            self.assertTrue(seal.is_placeholder_key(weak), weak)

    def test_every_run_draws_different_shapes(self):
        runs = {json.dumps(seal.build(self.PUBLIC)["holdout"]) for _ in range(3)}
        self.assertGreater(len(runs), 1)

    def test_write_sets_private_modes_and_refuses_to_overwrite(self):
        out = os.path.join(self.dir, "private", "s.json")
        path = seal.write_document(seal.build(self.PUBLIC), out)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(os.path.dirname(path)).st_mode & 0o777, 0o700)
        with self.assertRaises(seal.SealError) as caught:
            seal.write_document(seal.build(self.PUBLIC), out)
        self.assertIn("refusing to overwrite", str(caught.exception))

    def test_write_refuses_a_checkout_or_an_open_directory(self):
        repo = os.path.join(self.dir, "repo")
        os.makedirs(os.path.join(repo, ".git"))
        with self.assertRaises(seal.SealError) as caught:
            seal.write_document(seal.build(self.PUBLIC),
                                os.path.join(repo, "s.json"))
        self.assertIn("git checkout", str(caught.exception))
        shared = os.path.join(self.dir, "shared")
        os.makedirs(shared)
        os.chmod(shared, 0o755)
        with self.assertRaises(seal.SealError) as caught:
            seal.write_document(seal.build(self.PUBLIC),
                                os.path.join(shared, "s.json"))
        self.assertIn("group or others", str(caught.exception))

    def test_digest_is_keyed_stable_and_uninformative(self):
        doc = seal.build(self.PUBLIC)
        digest = seal.sealed_digest(doc)
        self.assertTrue(digest.startswith(seal.DIGEST_PREFIX))
        self.assertEqual(digest, seal.sealed_digest(json.loads(json.dumps(doc))))
        other_key = dict(doc, keys={"verify_key": secrets.token_hex(32)})
        self.assertNotEqual(digest, seal.sealed_digest(other_key))
        self.assertNotEqual(digest, seal.sealed_digest(dict(doc, holdout=[[7, 11, 13]])))
        self.assertNotIn(doc["keys"]["verify_key"], digest)
        for dims in doc["holdout"]:
            self.assertNotIn(",".join(map(str, dims)), digest)

    def test_audit_reports_every_problem_without_echoing_a_dimension(self):
        repo = os.path.join(self.dir, "repo")
        os.makedirs(os.path.join(repo, ".git"))
        path = os.path.join(repo, "s.json")
        with open(path, "w") as f:
            json.dump({"holdout": [[61, 67, 59]], "keys": {"verify_key": "example"}}, f)
        os.chmod(path, 0o644)
        problems, doc = seal.audit(path)
        self.assertIsNotNone(doc)
        self.assertEqual(len(problems), 3, problems)
        # Messages may name the path, but never the holdout shape.
        joined = "61,67,59"
        for problem in problems:
            for variant in (joined, joined.replace(",", ", "), "[%s]" % joined):
                self.assertNotIn(variant, problem)

    def test_digest_path_matches_the_document_digest(self):
        doc = seal.build(self.PUBLIC)
        path = seal.write_document(doc, os.path.join(self.dir, "private", "d.json"))
        self.assertEqual(seal.digest_path(path), seal.sealed_digest(doc))

    def test_git_root_finds_the_checkout_above_a_path(self):
        root = seal.git_root(HERE)
        self.assertIsNotNone(root)
        self.assertTrue(os.path.exists(os.path.join(root, ".git")))

    def test_cli_never_prints_the_shapes_or_the_key(self):
        public = self.write("public.json", json.dumps(self.PUBLIC))
        out = os.path.join(self.dir, "out", "s.json")
        p = subprocess.run(
            [sys.executable, os.path.join(HERE, "hillclimb", "seal.py"),
             "--contract", public, "--out", out],
            capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(out, p.stdout)
        with open(out) as f:
            doc = json.load(f)
        printed = p.stdout + p.stderr
        self.assertNotIn(doc["keys"]["verify_key"], printed)
        for dims in doc["holdout"]:
            joined = ",".join(map(str, dims))
            self.assertNotIn(joined, printed)
            self.assertNotIn("[%s]" % joined, printed)
        self.assertIn(seal.sealed_digest(doc), printed)


class TuneTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tune-test.")
        self.contract = {
            "op": "gemm", "kernel": "gemm_f32", "backend": "cpu-plugin",
            "allowed_paths": ["harness/tests/candidates/"],
            "knobs": {"IB": [1, 2, 4], "JB": [4, 8], "UNUSED": [9]},
        }
        self.template = ("void k(int m) { for (int i = 0; i + {{IB}} <= m; i += {{IB}}) "
                         "for (int j = 0; j + {{JB}} <= m; j += {{JB}}) ; }")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def run_cli(self, *extra):
        contract = self.write("contract.json", json.dumps(self.contract))
        template = self.write("template.cpp", self.template)
        out = os.path.join(self.dir, "props")
        p = subprocess.run(
            [sys.executable, os.path.join(HERE, "hillclimb", "tune.py"),
             "--contract", contract, "--template", template, "--out", out] + list(extra),
            capture_output=True, text=True)
        return p, out

    def test_template_uses_only_knobs_the_contract_declares(self):
        knobs = tune.knobs_of(self.contract, self.template)
        self.assertEqual(knobs, {"IB": ["1", "2", "4"], "JB": ["4", "8"]})
        with self.assertRaises(tune.TuneError):
            tune.knobs_of(self.contract, "x = {{NOPE}}")
        with self.assertRaises(tune.TuneError):
            tune.knobs_of({"op": "gemm"}, self.template)
        with self.assertRaises(tune.TuneError):
            tune.knobs_of(self.contract, "no placeholder here")

    def test_every_occurrence_is_replaced(self):
        got = tune.expand(self.template, {"IB": "4", "JB": "8"})
        self.assertNotIn("{{", got)
        self.assertEqual(got.count("4"), 2)
        self.assertEqual(got.count("8"), 2)

    def test_grid_is_the_cartesian_product_in_knob_order(self):
        combos = tune.choose({"IB": ["1", "2", "4"], "JB": ["4", "8"]}, "grid", 0, 0)
        self.assertEqual(len(combos), 6)
        self.assertEqual([c["IB"] for c in combos[:2]], ["1", "1"])
        self.assertEqual([c["JB"] for c in combos[:2]], ["4", "8"])
        self.assertEqual([tune.proposal_name(c) for c in combos[:2]],
                         ["ib1_jb4", "ib1_jb8"])

    def test_fixed_pins_a_knob_and_rejects_a_stray_value(self):
        knobs = tune.apply_fixed({"IB": ["1", "2"], "JB": ["4", "8"]},
                                 ["IB=2"])
        combos = tune.choose(knobs, "grid", 0, 0)
        self.assertEqual(combos, [{"IB": "2", "JB": "4"}, {"IB": "2", "JB": "8"}])
        with self.assertRaises(tune.TuneError):
            tune.apply_fixed(knobs, ["IB=3"])
        with self.assertRaises(tune.TuneError):
            tune.apply_fixed(knobs, ["NOPE=1"])

    def test_max_and_random_seed(self):
        knobs = {"IB": ["1", "2", "4"], "JB": ["4", "8"]}
        self.assertEqual(len(tune.choose(knobs, "grid", 4, 0)), 4)
        a = tune.choose(knobs, "random", 3, 7)
        b = tune.choose(knobs, "random", 3, 7)
        self.assertEqual(a, b)
        self.assertEqual(len({tune.proposal_name(c) for c in a}), 3)

    def test_cli_writes_proposals_that_discover_accepts(self):
        p, out = self.run_cli("--fixed", "IB=4")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("ib4_jb4", p.stdout)
        found = hc_run.discover(out, {"allowed_paths": ["harness/tests/candidates/"]})
        self.assertEqual([f["id"] for f in found], ["ib4_jb4", "ib4_jb8"])
        for item in found:
            self.assertEqual(item["target"], "harness/tests/candidates/tuned_kernel.cpp")
            self.assertEqual(item["bytes"],
                             self.template.replace("{{IB}}", "4")
                             .replace("{{JB}}", "4").encode() if item["id"] == "ib4_jb4"
                             else self.template.replace("{{IB}}", "4")
                             .replace("{{JB}}", "8").encode())

    def test_cli_refuses_an_undeclared_knob(self):
        self.template = "x = {{NOPE}}"
        p, out = self.run_cli()
        self.assertEqual(p.returncode, 2)
        self.assertIn("undeclared", p.stderr)
        self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
