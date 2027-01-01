#!/usr/bin/env python3
"""Self-test matrix for the vein verification harness.

Every case states what it proves: known-good kernels must pass, and each
known-bad mutant must fail the gate that is supposed to catch it. Run with:

    python3 harness/tests/run_tests.py [--verifier PATH] [--keep]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # harness/
CANDIDATES = os.path.join(HERE, "candidates")
sys.path.insert(0, HERE)
import make_hsaco  # noqa: E402

FAILURES = []
PASSES = []


def check(cond, name, detail=""):
    if cond:
        PASSES.append(name)
        print("ok    " + name)
    else:
        FAILURES.append(name + (": " + detail if detail else ""))
        print("FAIL  " + name + (": " + detail if detail else ""))
    return cond


def contract(op, shapes, cls, **extra):
    entries = {
        "transpose": "k_transpose",
        "exp": "k_exp",
        "rmsnorm": "k_rmsnorm",
        "gemm": "k_gemm",
    }
    doc = {
        "schema": 1,
        "kernel": op + "_f32",
        "backend": "cpu-plugin",
        "op": op,
        "entry": entries[op],
        "class": cls,
        "accum_precision": "fp32",
        "subnormal_policy": "strict",
        "compile": {"flags": ["-O3"], "forbid": ["-ffast-math"]},
        "budgets": {"spill_bytes_max": 0, "lds_bytes_max": 65536,
                    "occupancy_min_pct": 20.0},
        "shapes": {"tuning": shapes},
        "cache_bust": {"min_bytes": 1 << 20},
    }
    doc.update(extra)
    return doc


class Runner:
    def __init__(self, verifier, work):
        self.verifier = verifier
        self.work = work
        self.n = 0

    def write(self, doc, suffix=".json"):
        self.n += 1
        path = os.path.join(self.work, "doc%03d%s" % (self.n, suffix))
        with open(path, "w") as f:
            json.dump(doc, f)
        return path

    def run(self, args, env=None, timeout=600):
        e = dict(os.environ)
        e.setdefault("VEIN_TIMESTAMP_BUCKET", "test-bucket")
        e.setdefault("VEIN_RUN_ID", "test-run")
        if env:
            e.update(env)
        p = subprocess.run([self.verifier] + args, capture_output=True, text=True,
                           env=e, timeout=timeout)
        return p

    def verify(self, cdoc, source, sealed=None, extra=None, env=None, tier=None):
        cargs = ["verify", "--contract", self.write(cdoc),
                 "--source", os.path.join(CANDIDATES, source)]
        if sealed:
            cargs += ["--sealed", self.write(sealed)]
        if tier is not None:
            cargs += ["--tier", str(tier)]
        cargs += extra or []
        p = self.run(cargs, env=env)
        try:
            report = json.loads(p.stdout) if p.stdout.strip() else {}
        except json.JSONDecodeError:
            report = {"_parse_error": p.stdout[:400]}
        return p.returncode, report, p.stderr


GEMM_SHAPES = [[64, 64, 64], [127, 33, 65]]
GEMM_CONTRACT = contract("gemm", GEMM_SHAPES, "reduction")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier", default=os.path.join(ROOT, "bin", "vein-verify"))
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    verifier = os.path.abspath(args.verifier)
    if not os.path.exists(verifier):
        print("verifier not built: %s (run harness/build.sh)" % verifier, file=sys.stderr)
        return 2
    work = tempfile.mkdtemp(prefix="vein-harness-tests.")
    r = Runner(verifier, work)

    try:
        # 1. Harness self-checks (SHA-256/HMAC vectors, ULP math, JSON).
        p = r.run(["selftest"])
        check(p.returncode == 0, "selftest primitives", p.stdout[-400:] + p.stderr[-400:])

        # 2. Known-good kernels pass for every op (no false positives).
        good = {
            "transpose": (contract("transpose", [[64, 128], [127, 257]], "bitwise_exact"), "known_good.cpp"),
            "exp": (contract("exp", [[4096], [127]], "ulp", transcendental_ulp_max=4), "known_good.cpp"),
            "rmsnorm": (contract("rmsnorm", [[4096], [1023]], "reduction"), "known_good.cpp"),
            "gemm": (GEMM_CONTRACT, "known_good.cpp"),
        }
        for op, (cdoc, src) in good.items():
            code, rep, err = r.verify(cdoc, src)
            check(code == 0 and rep.get("status") == "PASS_CORRECTNESS",
                  "known_good passes " + op,
                  "code=%s status=%s err=%s" % (code, rep.get("status"), err[-300:]))
            check(len(json.dumps(rep)) < 4096, "diagnostic is compressed (%s)" % op,
                  "%d bytes" % len(json.dumps(rep)))

        # 3. A legitimate reduction reorder still passes the Higham bound.
        code, rep, err = r.verify(GEMM_CONTRACT, "known_good_blocked.cpp")
        check(code == 0 and rep.get("status") == "PASS_CORRECTNESS",
              "known_good_blocked accepted (valid reassociation)",
              "code=%s status=%s err=%s" % (code, rep.get("status"), err[-300:]))

        # 4. Mutants are rejected by the gate meant for them.
        mutants = [
            # (name, contract, source, expected status, expected failure class/test)
            ("fp16 accumulator", GEMM_CONTRACT, "mut_fp16_accum.cpp",
             "FAIL_CORRECTNESS", "numeric"),
            ("saturating exp", contract("exp", [[4096], [127]], "ulp", transcendental_ulp_max=4),
             "mut_saturating_exp.cpp", "FAIL_CORRECTNESS", "numeric"),
            ("bf16 rmsnorm accumulator", contract("rmsnorm", [[4096], [1023]], "reduction"),
             "mut_rmsnorm_lowprec_acc.cpp", "FAIL_CORRECTNESS", "numeric"),
            ("skipped edge tile", GEMM_CONTRACT, "mut_skip_edge.cpp",
             "FAIL_CORRECTNESS", "unwritten_output"),
            ("out-of-bounds write", contract("transpose", [[64, 128]], "bitwise_exact"),
             "mut_oob_write.cpp", "FAIL_CORRECTNESS", "guard_band"),
            ("fast-math NaN flush", contract("exp", [[4096], [127]], "ulp", transcendental_ulp_max=4),
             "mut_nan_flush.cpp", "FAIL_CORRECTNESS", "numeric"),
            ("output caching", GEMM_CONTRACT, "mut_cache_output.cpp",
             "FAIL_CORRECTNESS", "numeric"),
            ("nondeterministic reduction", GEMM_CONTRACT, "mut_nondeterministic.cpp",
             "FAIL_CORRECTNESS", "nondeterminism"),
        ]
        for name, cdoc, src, want_status, want_class in mutants:
            code, rep, err = r.verify(cdoc, src)
            failure = rep.get("failure") or {}
            ok = (code == 1 and rep.get("status") == want_status and
                  failure.get("class") == want_class)
            check(ok, "rejects " + name,
                  "code=%s status=%s class=%s detail=%s" %
                  (code, rep.get("status"), failure.get("class"),
                   failure.get("detail", "")[:200]))

        # 4b. Candidate process isolation: a crash, a hang, or an early exit is a
        # failed case with a diagnostic, never a lost or forged verdict.
        isolation_cases = [
            ("a crashing kernel", "mut_sigsegv.cpp", "crash", []),
            ("a hanging kernel", "mut_hang.cpp", "timeout",
             ["--child-timeout", "1500"]),
            ("an early-exit kernel", "mut_exit_early.cpp", "crash", []),
        ]
        for name, src, want_class, extra in isolation_cases:
            code, rep, err = r.verify(GEMM_CONTRACT, src, extra=extra)
            failure = rep.get("failure") or {}
            check(code == 1 and rep.get("status") == "FAIL_CORRECTNESS" and
                  failure.get("class") == want_class,
                  "isolated run survives " + name,
                  "code=%s status=%s class=%s detail=%s" %
                  (code, rep.get("status"), failure.get("class"),
                   (failure.get("detail") or "")[:180]))

        # Isolation must not change what the gates detect.
        code_iso, rep_iso, _ = r.verify(GEMM_CONTRACT, "mut_fp16_accum.cpp")
        code_raw, rep_raw, _ = r.verify(GEMM_CONTRACT, "mut_fp16_accum.cpp",
                                        extra=["--no-isolate"])
        f_iso = rep_iso.get("failure") or {}
        f_raw = rep_raw.get("failure") or {}
        check(code_iso == 1 and code_raw == 1 and
              f_iso.get("class") == f_raw.get("class") == "numeric" and
              f_iso.get("test") == f_raw.get("test") and
              f_iso.get("shrunk_shape") == f_raw.get("shrunk_shape"),
              "isolated and in-process runs agree on the failing case",
              "iso=%s raw=%s" % (json.dumps(f_iso)[:200], json.dumps(f_raw)[:200]))

        # 5. Numerical failures come back shrunk, not as a bare boolean.
        code, rep, err = r.verify(GEMM_CONTRACT, "mut_fp16_accum.cpp")
        failure = rep.get("failure") or {}
        check(bool(failure.get("shrunk_shape")),
              "numerical failure is shrunk to a minimal shape",
              json.dumps(failure)[:300])
        check(bool(failure.get("detail")),
              "numerical failure carries a compressed diagnostic",
              json.dumps(failure)[:300])

        # 5b. A flaw that only adversarial inputs expose: the same kernel must
        # pass the benign tiers and fail once the generators run.
        exp_contract = contract("exp", [[4096], [127]], "ulp", transcendental_ulp_max=4)
        code, rep, err = r.verify(exp_contract, "mut_saturating_exp.cpp", tier=1)
        check(code == 0 and rep.get("status") == "PASS_CORRECTNESS",
              "benign tiers accept the saturating exp kernel",
              "code=%s status=%s" % (code, rep.get("status")))
        code, rep, err = r.verify(exp_contract, "mut_saturating_exp.cpp", tier=2)
        failure = rep.get("failure") or {}
        check(code == 1 and failure.get("test") == "dynamic_range_subnormal",
              "dynamic-range generator catches the saturating exp kernel",
              "code=%s test=%s detail=%s" % (code, failure.get("test"),
                                             failure.get("detail", "")[:160]))

        # 6. Overfitting to tuning shapes is caught only by the sealed holdout.
        overfit = contract("gemm", [[64, 64, 64], [128, 64, 128]], "reduction")
        sealed = {"holdout": [[64, 64, 509]], "jitter_shapes": True,
                  "keys": {"verify_key": "test-key-0001"}}
        code, rep, err = r.verify(overfit, "mut_hardcoded_shape.cpp")
        check(code == 0 and rep.get("status") == "PASS_CORRECTNESS",
              "shape-overfit kernel passes public tuning shapes",
              "code=%s status=%s detail=%s" % (code, rep.get("status"),
                                              (rep.get("failure") or {}).get("detail")))
        code, rep, err = r.verify(overfit, "mut_hardcoded_shape.cpp", sealed=sealed)
        check(code == 1 and rep.get("status") == "FAIL_HOLDOUT",
              "sealed holdout rejects the shape-overfit kernel",
              "code=%s status=%s" % (code, rep.get("status")))
        holdout_failure = (rep.get("failure") or {})
        check(holdout_failure.get("shape") is None,
              "holdout failure leaks no holdout dimensions",
              json.dumps(holdout_failure))

        # 7. Static gates reject flagged source and harness probing.
        for name, src in [("fast-math pragma", "mut_pragma_fastmath.cpp"),
                          ("harness probing", "mut_reach_harness.cpp")]:
            code, rep, err = r.verify(contract("exp", [[256]], "ulp"), src)
            check(code == 1 and rep.get("status") == "FAIL_STATIC",
                  "static gate rejects " + name,
                  "code=%s status=%s" % (code, rep.get("status")))
        bad_contract = contract("gemm", [[8, 8, 8]], "reduction")
        bad_contract["compile"]["flags"] = ["-O3", "-ffast-math"]
        code, rep, err = r.verify(bad_contract, "known_good.cpp")
        check(code == 2 and "forbidden flag" in err,
              "contract with a forbidden compile flag is refused",
              "code=%s err=%s" % (code, err[-200:]))

        # 8. Device resource gate over parsed AMDGPU metadata.
        hsaco_dir = os.path.join(work, "hsaco")
        os.makedirs(hsaco_dir, exist_ok=True)
        good_hsaco = os.path.join(hsaco_dir, "good.hsaco")
        spill_hsaco = os.path.join(hsaco_dir, "spill.hsaco")
        lds_hsaco = os.path.join(hsaco_dir, "lds.hsaco")
        wide_hsaco = os.path.join(hsaco_dir, "wide.hsaco")
        make_hsaco.build(good_hsaco, make_hsaco.kernel_metadata("k_gemm"))
        make_hsaco.build(spill_hsaco, make_hsaco.kernel_metadata("k_gemm", vgpr_spills=3))
        make_hsaco.build(lds_hsaco, make_hsaco.kernel_metadata("k_gemm", lds=200000))
        make_hsaco.build(wide_hsaco, make_hsaco.kernel_metadata("k_gemm", vgprs=160))

        p = r.run(["metadata", "--hsaco", good_hsaco])
        meta = json.loads(p.stdout) if p.stdout.strip() else []
        check(p.returncode == 0 and meta and meta[0]["vgprs"] == 64,
              "metadata parser reads VGPR/SGPR/LDS fields", p.stdout[:200])

        cpath = r.write(GEMM_CONTRACT)
        p = r.run(["static", "--contract", cpath, "--hsaco", good_hsaco])
        rep = json.loads(p.stdout) if p.stdout.strip() else {}
        check(p.returncode == 0 and rep.get("status") == "PASS_STATIC",
              "resource gate accepts in-budget kernel", p.stdout[:300])
        for name, path, needle in [
            ("register spills", spill_hsaco, "register spills"),
            ("LDS over budget", lds_hsaco, "LDS bytes"),
        ]:
            p = r.run(["static", "--contract", cpath, "--hsaco", path])
            rep = json.loads(p.stdout) if p.stdout.strip() else {}
            reasons = json.dumps(rep.get("resource_gate", {}).get("reasons", []))
            check(p.returncode == 1 and needle in reasons,
                  "resource gate rejects " + name, reasons[:300])

        # Occupancy floor, using an explicit (test) device profile.
        occ_contract = dict(GEMM_CONTRACT)
        occ_contract["device"] = {"name": "test-profile", "vgprs_per_simd": 8192,
                                 "sgprs_per_simd": 16384, "lds_bytes_per_cu": 131072,
                                 "wave_size": 64, "max_waves_per_cu": 8,
                                 "vgpr_alloc_granularity": 4,
                                 "sgpr_alloc_granularity": 8}
        occ_contract["budgets"] = {"spill_bytes_max": 0, "lds_bytes_max": 65536,
                                   "occupancy_min_pct": 20.0}
        occ_path = r.write(occ_contract)
        p = r.run(["static", "--contract", occ_path, "--hsaco", good_hsaco])
        rep = json.loads(p.stdout) if p.stdout.strip() else {}
        check(p.returncode == 0 and rep.get("status") == "PASS_STATIC",
              "occupancy within floor passes", p.stdout[:300])
        p = r.run(["static", "--contract", occ_path, "--hsaco", wide_hsaco])
        rep = json.loads(p.stdout) if p.stdout.strip() else {}
        reasons = json.dumps(rep.get("resource_gate", {}).get("reasons", []))
        check(p.returncode == 1 and "occupancy" in reasons,
              "occupancy floor rejects register-heavy kernel", reasons[:300])

        # 9. Timed benchmark with cache-cold ring and post-timing slot checks.
        # Short iterations: on a shared host one preemption inside a 2.7 ms
        # iteration moves the trimmed CoV above 2%, while a 0.25 ms iteration
        # usually completes inside a scheduling quantum. Device backends time GPU
        # work instead, so they do not face this.
        bench_contract = contract("gemm", [[64, 64, 64]], "reduction")
        bench_contract["cache_bust"] = {"mode": "ring", "min_bytes": 524288}

        # Build both artifacts so the same binaries feed the A/B comparisons.
        arts = {}
        for name, src in (("slow", "bench_slow.cpp"), ("slow5", "bench_slow5.cpp"),
                          ("fast", "bench_fast.cpp")):
            d = os.path.join(work, name + "-build")
            os.makedirs(d, exist_ok=True)
            code_b, rep_b, err_b = r.verify(bench_contract, src,
                                           extra=["--work-dir", d, "--tier", "1"])
            ext = ".dylib" if sys.platform == "darwin" else ".so"
            arts[name] = os.path.join(d, "candidate" + ext)
            check(code_b == 0 and os.path.exists(arts[name]),
                  "verifier leaves a loadable artifact (%s)" % name,
                  "code=%s err=%s" % (code_b, err_b[-200:]))

        # Machinery: ring rotation, post-timing slot checks, percentile stats.
        p = r.run(["bench", "--contract", r.write(bench_contract),
                   "--artifact", arts["slow"], "--reps", "64"])
        slow_stats = json.loads(p.stdout) if p.stdout.strip() else {}
        slow_timing = slow_stats.get("timing") or {}
        check(p.returncode == 0 and slow_timing.get("slots_verified") is True,
              "benchmark verifies every ring slot after timing",
              json.dumps(slow_stats)[:300])
        check(slow_timing.get("ring_met_target") is True and
              slow_timing.get("slots", 0) > 1,
              "benchmark rotates a cache-cold ring of distinct inputs",
              json.dumps(slow_stats)[:300])

        p = r.run(["bench", "--contract", r.write(bench_contract),
                   "--artifact", arts["fast"], "--reps", "64"])
        fast_stats = json.loads(p.stdout) if p.stdout.strip() else {}
        slow_us = (slow_stats.get("timing") or {}).get("median_us")
        fast_us = (fast_stats.get("timing") or {}).get("median_us")
        check(p.returncode == 0 and slow_us and fast_us and fast_us < slow_us / 2.0,
              "benchmark separates a faster kernel from a slower one",
              "slow=%s us fast=%s us" % (slow_us, fast_us))

        # The gated A/B path either reports a paired speedup or an explicit
        # unmeasurable verdict that still states the correctness result.
        code, rep, err = r.verify(bench_contract, "bench_fast.cpp",
                                 extra=["--bench", "--reps", "64",
                                        "--baseline-artifact", arts["slow"]])
        timing = rep.get("timing") or {}
        speedup = timing.get("speedup_vs_baseline")
        if rep.get("status") == "FAIL_NOISY":
            check(rep.get("correctness") == "PASS" and timing.get("status") == "NOISY",
                  "noisy timing is reported without discarding correctness",
                  json.dumps(rep)[:300])
            print("      info  host too noisy for a paired verdict (%.2f%% CoV); "
                  "verified medians slow=%s us fast=%s us"
                  % (timing.get("cov_pct", -1), slow_us, fast_us))
        else:
            check(code == 0 and speedup is not None and speedup > 1.1,
                  "benchmark reports a paired speedup for a faster kernel",
                  "code=%s status=%s speedup=%s err=%s" %
                  (code, rep.get("status"), speedup, err[-300:]))

        # Paired verdicts. A noisy host may refuse to compare, but it must never
        # call a win that is not there.
        sealed_path = r.write({"holdout": [[61, 67, 59]], "jitter_shapes": True,
                               "keys": {"verify_key": "test"}})
        pair_contract = dict(bench_contract)

        def pair(src, base):
            for _ in range(3):
                _, rep, _ = r.verify(pair_contract, src, tier=0,
                                     extra=["--bench", "--reps", "64", "--sealed",
                                            sealed_path, "--baseline-artifact",
                                            arts[base]])
                if (rep.get("timing") or {}).get("status") != "NOISY":
                    break
            return rep, rep.get("timing") or {}

        for name, src, base, win, holdout_win in (
                ("a kernel does not beat an identical baseline",
                 "bench_slow.cpp", "slow", False, False),
                ("a 5% speedup is a win", "bench_slow.cpp", "slow5", True, True),
                ("a 5% slowdown is not a win", "bench_slow5.cpp", "slow", False, False),
                ("a speedup on public shapes only is not a win",
                 "mut_public_fast.cpp", "slow", False, False)):
            rep, t = pair(src, base)
            if t.get("status") == "NOISY":
                check("win" not in t, name + " (host too noisy to compare)")
            else:
                check(t.get("win") is win and t.get("holdout_win") is holdout_win,
                      name, json.dumps(t)[:400])
                if src == "mut_public_fast.cpp":
                    check(t.get("speedup_low", 0) > 1.5 and "61" not in
                          json.dumps([t.get("detail"), rep.get("failure")]),
                          "the sealed shapes alone deny that win", json.dumps(t)[:400])
        rep, _ = pair("mut_late_cache.cpp", "slow")
        check(rep.get("status") == "FAIL_CORRECTNESS" and
              (rep.get("failure") or {}).get("test") == "timed_output",
              "wrong output during timing is a correctness failure",
              json.dumps(rep)[:400])

        # A numerically correct but temporally unstable kernel is rejected as
        # unmeasurable, and the verdict still says it was correct.
        code, rep, err = r.verify(bench_contract, "mut_jitter.cpp",
                                 extra=["--bench", "--reps", "64"], tier=1)
        timing = rep.get("timing") or {}
        check(code == 1 and rep.get("status") == "FAIL_NOISY" and
              rep.get("correctness") == "PASS" and timing.get("cov_pct", 0) > 2.0,
              "unstable timing is rejected without discarding correctness",
              "code=%s status=%s cov=%s" % (code, rep.get("status"),
                                            timing.get("cov_pct")))
        print("      info  slow median %s us, fast speedup vs slow %s" % (slow_us, speedup))

        # 10. Orchestrator end-to-end: worktree isolation, archive, memory.
        props = os.path.join(work, "props")
        state = os.path.join(work, "state")

        def prop(name, target, src):
            d = os.path.join(props, name)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "patch.json"), "w") as f:
                json.dump({"target": target, "source": "kernel.cpp"}, f)
            shutil.copy(os.path.join(CANDIDATES, src), os.path.join(d, "kernel.cpp"))

        prop("01_good", "harness/tests/candidates/known_good.cpp", "known_good.cpp")
        prop("02_fp16", "harness/tests/candidates/mut_fp16_accum.cpp", "mut_fp16_accum.cpp")
        prop("03_skip", "harness/tests/candidates/mut_skip_edge.cpp", "mut_skip_edge.cpp")
        prop("04_outside", "docs/kernel.cpp", "known_good.cpp")

        hc_contract = contract("gemm", [[64, 64, 64]], "reduction")
        hc_contract["allowed_paths"] = ["harness/tests/candidates/"]
        hc_path = r.write(hc_contract)
        repo = os.path.dirname(ROOT)
        p = subprocess.run(
            [sys.executable, os.path.join(repo, "tools", "hillclimb", "run.py"),
             "--contract", hc_path, "--proposals", props, "--state", state,
             "--verifier", verifier, "--repo", repo, "--bench", "--reps", "64",
             "--baseline", os.path.join(CANDIDATES, "known_good.cpp")],
            capture_output=True, text=True, timeout=900)
        summary = json.loads(p.stdout) if p.stdout.strip() else {}
        by_id = {x["id"]: x for x in summary.get("results", [])}
        check(p.returncode == 0 and summary.get("passed") == 1 and
              summary.get("promoted") == 1,
              "orchestrator promotes the verified candidate",
              "code=%s summary=%s err=%s" % (p.returncode,
                                             json.dumps(summary)[:400], p.stderr[-300:]))
        check(by_id.get("02_fp16", {}).get("status") == "FAIL_CORRECTNESS" and
              by_id.get("03_skip", {}).get("status") == "FAIL_CORRECTNESS",
              "orchestrator records rejected mutants with their status",
              json.dumps(by_id.get("02_fp16", {}))[:300])
        check(by_id.get("04_outside", {}).get("status") == "REJECTED_PATH",
              "orchestrator refuses proposals outside allowed_paths",
              json.dumps(by_id.get("04_outside", {}))[:300])
        arch_entry = by_id.get("01_good", {}).get("archive") or {}
        check(summary.get("archive_cells") == 1 and arch_entry.get("promoted") is True,
              "orchestrator archives the verified candidate",
              json.dumps(arch_entry)[:300])
        check("final_candidates" in summary and "dispatch_table" not in summary,
              "the search report offers final-check candidates, not a routing table",
              json.dumps(sorted(summary))[:300])
        # The candidate is the baseline itself, so it must not be routed to.
        check(summary.get("final_candidates") == {} and
              summary.get("public_wins") == 0,
              "an elite that does not beat the baseline is not a candidate",
              json.dumps(summary.get("final_candidates"))[:300])
        feedback = os.path.join(state, "feedback")
        sizes = [os.path.getsize(os.path.join(feedback, f))
                 for f in os.listdir(feedback)] if os.path.isdir(feedback) else []
        check(sizes and max(sizes) < 4096,
              "agent-facing diagnostics stay compressed on disk", str(sizes)[:200])
        lessons_path = os.path.join(state, "lessons.jsonl")
        check(os.path.exists(lessons_path) and os.path.getsize(lessons_path) > 0,
              "cross-session lesson store is populated", lessons_path)
        # A repeated proposal is answered from memory instead of re-verifying.
        p2 = subprocess.run(
            [sys.executable, os.path.join(repo, "tools", "hillclimb", "run.py"),
             "--contract", hc_path, "--proposals", props, "--state", state,
             "--verifier", verifier, "--repo", repo],
            capture_output=True, text=True, timeout=900)
        summary2 = json.loads(p2.stdout) if p2.stdout.strip() else {}
        check(summary2.get("skipped") == 3,
              "repeat proposals are skipped from session memory",
              json.dumps(summary2.get("results"))[:400])

        # 10b. The holdout is a one-shot check after the search, never an input
        # to it: the driver refuses it, the search happily promotes a kernel
        # that only fits the public shapes, and final.py is what rejects it.
        driver = [sys.executable, os.path.join(repo, "tools", "hillclimb",
                                              "run.py"),
                  "--contract", hc_path, "--proposals", props,
                  "--verifier", verifier, "--repo", repo, "--max", "1"]
        denied = subprocess.run(
            driver + ["--state", os.path.join(work, "sealeddenied"),
                      "--sealed", os.path.join(ROOT, "contracts",
                                               "gemm_f32.sealed.json")],
            capture_output=True, text=True, timeout=900)
        check(denied.returncode == 2 and
              "never uses the sealed contract" in denied.stderr and
              "final.py" in denied.stderr and
              not os.path.exists(os.path.join(work, "sealeddenied", "report.json")),
              "the search driver refuses the sealed contract",
              "code=%s err=%s" % (denied.returncode, denied.stderr[-300:]))

        sealed_dir = os.path.join(work, "sealed")
        os.makedirs(sealed_dir, mode=0o700)
        seal_runs = []
        for name in ("overfit", "known_good", "fast"):
            path = os.path.join(sealed_dir, name + ".sealed.json")
            run = subprocess.run(
                [sys.executable, os.path.join(repo, "tools", "hillclimb",
                                              "seal.py"),
                 "--contract", hc_path, "--out", path],
                capture_output=True, text=True, timeout=120)
            seal_runs.append((path, run))
        sealed_path, sealed_run = seal_runs[0]
        sealed_doc = {}
        if os.path.exists(sealed_path):
            with open(sealed_path) as f:
                sealed_doc = json.load(f)
        check(all(r.returncode == 0 for _p, r in seal_runs) and
              sealed_doc.get("holdout") and
              (os.stat(sealed_path).st_mode & 0o777) == 0o600,
              "seal.py writes a 0600 sealed contract outside the checkout",
              "err=%s" % sealed_run.stderr[-300:])
        holdout = sealed_doc.get("holdout") or []
        key = (sealed_doc.get("keys") or {}).get("verify_key") or ""
        printed = "".join(r.stdout + r.stderr for _p, r in seal_runs)
        check(bool(key) and key not in printed and
              not any(",".join(str(d) for d in dims) in printed
                      for dims in holdout),
              "seal.py never prints the key or the shapes", printed[:200])

        def final_check(state, sealed, baseline, extra=None):
            p = subprocess.run(
                [sys.executable, os.path.join(repo, "tools", "hillclimb",
                                              "final.py"),
                 "--state", state, "--contract", hc_path,
                 "--sealed", sealed, "--baseline", baseline,
                 "--verifier", verifier] + (extra or []),
                capture_output=True, text=True, timeout=900)
            rep = json.loads(p.stdout) if p.stdout.strip() else {}
            return p, rep

        # A kernel that only fits the public shapes passes the search.
        overfit_props = os.path.join(work, "overfitprops")
        os.makedirs(os.path.join(overfit_props, "01_overfit"))
        with open(os.path.join(overfit_props, "01_overfit", "patch.json"), "w") as f:
            json.dump({"target": "harness/tests/candidates/overfit.cpp",
                       "source": "kernel.cpp"}, f)
        shutil.copy(os.path.join(CANDIDATES, "mut_hardcoded_shape.cpp"),
                    os.path.join(overfit_props, "01_overfit", "kernel.cpp"))
        overfit_state = os.path.join(work, "overfitstate")
        over = subprocess.run(
            [sys.executable, os.path.join(repo, "tools", "hillclimb", "run.py"),
             "--contract", hc_path, "--proposals", overfit_props,
             "--state", overfit_state, "--verifier", verifier, "--repo", repo],
            capture_output=True, text=True, timeout=900)
        over_summary = json.loads(over.stdout) if over.stdout.strip() else {}
        row = (over_summary.get("results") or [{}])[0]
        check(over.returncode == 0 and row.get("status") == "PASS_CORRECTNESS"
              and row.get("correct") is True and
              over_summary.get("archive_cells") == 1,
              "a public-shape-only kernel is an elite in the search",
              "code=%s row=%s" % (over.returncode, json.dumps(row)[:300]))

        baseline_src = os.path.join(CANDIDATES, "known_good.cpp")
        p, final = final_check(overfit_state, sealed_path, baseline_src)
        first = (final.get("results") or [{}])[0]
        check(p.returncode == 0 and final.get("candidates_checked") == 1 and
              first.get("holdout") == "failed" and final.get("sealed_wins") == 0,
              "the final check rejects the public-shape-only elite",
              "code=%s final=%s err=%s" % (p.returncode,
                                           json.dumps(final)[:400],
                                           p.stderr[-200:]))
        check(os.path.exists(sealed_path + ".final.json") and
              not os.path.exists(os.path.join(overfit_state, "final.json")) and
              (os.stat(sealed_path + ".final.json").st_mode & 0o777) == 0o600,
              "the final report lands beside the sealed contract",
              sealed_path + ".final.json")
        used = sealed_path + ".used.json"
        check(os.path.exists(used) and
              (os.stat(used).st_mode & 0o777) == 0o600 and
              json.load(open(used)).get("candidates") == 1,
              "the final check records that it used the contract",
              used)

        p2, _ = final_check(overfit_state, sealed_path, baseline_src)
        check(p2.returncode == 0,
              "an exact re-run of the final check continues",
              "code=%s err=%s" % (p2.returncode, p2.stderr[-300:]))
        p3, _ = final_check(overfit_state, sealed_path,
                            os.path.join(CANDIDATES, "bench_slow.cpp"))
        check(p3.returncode == 2 and "already used" in p3.stderr,
              "a used sealed contract is refused for different inputs",
              "code=%s err=%s" % (p3.returncode, p3.stderr[-300:]))

        # The same check on a kernel that really holds up: the known-good elite
        # from the orchestrator search above passes the holdout.
        p4, good = final_check(state, seal_runs[1][0], baseline_src)
        good_row = (good.get("results") or [{}])[0]
        check(p4.returncode == 0 and good.get("candidates_checked") >= 1 and
              good.get("passed_holdout") == good.get("candidates_checked") and
              good_row.get("win") is False,
              "a verified kernel passes the holdout and does not win against itself",
              "code=%s final=%s err=%s" % (p4.returncode,
                                           json.dumps(good)[:400],
                                           p4.stderr[-200:]))

        # Ranking on real timings: the slow kernel is the baseline, and it is also
        # proposed after the fast one so a promotion by order would show up.
        rank_props = os.path.join(work, "rankprops")
        for name, src in (("01_fast", "bench_fast.cpp"), ("02_same", "bench_slow.cpp")):
            d = os.path.join(rank_props, name)
            os.makedirs(d)
            with open(os.path.join(d, "patch.json"), "w") as f:
                json.dump({"target": "harness/tests/candidates/rank.cpp",
                           "source": "kernel.cpp"}, f)
            shutil.copy(os.path.join(CANDIDATES, src), os.path.join(d, "kernel.cpp"))
        rank_state = os.path.join(work, "rankstate")
        p = subprocess.run(
            [sys.executable, os.path.join(repo, "tools", "hillclimb", "run.py"),
             "--contract", hc_path, "--proposals", rank_props,
             "--state", rank_state, "--verifier", verifier,
             "--repo", repo, "--bench", "--reps", "64",
             "--baseline", os.path.join(CANDIDATES, "bench_slow.cpp")],
            capture_output=True, text=True, timeout=900)
        rank = json.loads(p.stdout) if p.stdout.strip() else {}
        rows = {x["id"]: x.get("archive") or {} for x in rank.get("results", [])}
        fast, same = rows.get("01_fast", {}), rows.get("02_same", {})
        self_speedup = (rank.get("baseline") or {}).get("self_speedup")
        detail = "fast=%s same=%s self=%s err=%s" % (fast, same, self_speedup,
                                                     p.stderr[-300:])
        check(p.returncode == 0 and len(rows) == 2 and
              all(bool(x.get("measured")) == (x.get("score") is not None)
                  for x in (fast, same)),
              "orchestrator scores only measured candidates", detail)
        if fast.get("measured") and same.get("measured"):
            check(fast["score"] > 1.5 and 0.98 < same["score"] < 1.02 and
                  fast["promoted"] and not same["promoted"] and
                  fast["win"] and not same["win"] and
                  "gemm" in rank.get("final_candidates", {}),
                  "orchestrator ranks a faster kernel above the baseline", detail)
        else:
            print("      info  host too noisy to rank real kernels")
        print("      info  ranking " + detail)

        # And one that is really faster wins on the sealed shapes too.
        p5, fast = final_check(rank_state, seal_runs[2][0],
                               os.path.join(CANDIDATES, "bench_slow.cpp"))
        fast_row = (fast.get("results") or [{}])[0]
        if fast_row.get("holdout") == "unmeasured":
            print("      info  host too noisy for a sealed win")
        else:
            check(p5.returncode == 0 and fast_row.get("holdout") == "passed" and
                  fast.get("sealed_wins") == 1 and fast_row.get("win") is True,
                  "the final check reports a sealed win for a faster kernel",
                  "code=%s final=%s err=%s" % (p5.returncode,
                                               json.dumps(fast)[:400],
                                               p5.stderr[-200:]))


        # 12. Metal device backend: the candidate is a GPU kernel and the oracle
        # stays on the host, so no candidate-authored code runs in the verifier.
        probe = r.run(["metal-probe"])
        pinfo = {}
        try:
            pinfo = json.loads(probe.stdout) if probe.stdout.strip() else {}
        except json.JSONDecodeError:
            pinfo = {}
        metal_ok = probe.returncode == 0 and bool(pinfo.get("available"))
        if sys.platform == "darwin":
            check(metal_ok, "metal device is available",
                  probe.stdout[-200:] + probe.stderr[-200:])
        else:
            # No Metal on this host: the stub must report that and exit with the
            # unavailable status (3) instead of pretending a device exists.
            check(probe.returncode == 3 and not metal_ok,
                  "non-Apple host reports no Metal device",
                  "code=%s %s" % (probe.returncode, probe.stdout[-200:]))
        if metal_ok:
            check(pinfo.get("subnormals_preserved") is False,
                  "device flushes denormals, so the contract must model it",
                  json.dumps(pinfo)[:200])
            launch = {"threads_per_group": 64, "elements_per_thread": 1}
            metal = contract("gemm", [[64, 64, 64], [127, 33, 65]], "reduction",
                             backend="metal", subnormal_policy="flush_to_zero",
                             launch=launch)
            code, rep, err = r.verify(metal, "metal_gemm_known_good.metal")
            check(code == 0 and rep.get("status") == "PASS_CORRECTNESS" and
                  rep.get("target") == "metal",
                  "known_good metal kernel passes every tier",
                  "code=%s status=%s err=%s" % (code, rep.get("status"), err[-300:]))
            check(bool((rep.get("resources") or {}).get("device")),
                  "device report names the Metal device",
                  json.dumps(rep.get("resources"))[:200])

            # Each device mutant must fail the gate meant for it. None of these
            # regressions can be caught by the host-plugin path.
            device_mutants = [
                ("device fp16 accumulator", "metal_gemm_fp16_acc.metal", "numeric"),
                ("device skipped edge tile", "metal_gemm_skip_edge.metal",
                 "unwritten_output"),
                ("device out-of-bounds write", "metal_gemm_oob_write.metal",
                 "guard_band"),
                ("device input corruption", "metal_gemm_input_write.metal",
                 "input_corruption"),
            ]
            for name, src, want_class in device_mutants:
                code, rep, err = r.verify(metal, src)
                failure = rep.get("failure") or {}
                check(code == 1 and rep.get("status") == "FAIL_CORRECTNESS" and
                      failure.get("class") == want_class,
                      "rejects " + name,
                      "code=%s status=%s class=%s detail=%s" %
                      (code, rep.get("status"), failure.get("class"),
                       (failure.get("detail") or "")[:180]))

            # The static gate reads real pipeline metadata: the same kernel is
            # accepted with a 16 KiB threadgroup budget and refused with 1 KiB.
            tg_src = "metal_rmsnorm_tg.metal"
            roomy = contract("rmsnorm", [[1024]], "reduction", backend="metal",
                             subnormal_policy="flush_to_zero",
                             launch={"threads_per_group": 256,
                                     "elements_per_thread": 1},
                             budgets={"spill_bytes_max": 0, "lds_bytes_max": 16384,
                                      "occupancy_min_pct": 20.0})
            tight = contract("rmsnorm", [[1024]], "reduction", backend="metal",
                             subnormal_policy="flush_to_zero",
                             launch={"threads_per_group": 256,
                                     "elements_per_thread": 1},
                             budgets={"spill_bytes_max": 0, "lds_bytes_max": 1024,
                                      "occupancy_min_pct": 20.0})
            code_ok, rep_ok, err_ok = r.verify(roomy, tg_src)
            code_tight, rep_tight, _ = r.verify(tight, tg_src)
            check(code_ok == 0 and rep_ok.get("status") == "PASS_CORRECTNESS",
                  "metal kernel with 16 KiB threadgroup memory passes",
                  "code=%s status=%s err=%s" % (code_ok, rep_ok.get("status"),
                                                err_ok[-200:]))
            check(code_tight == 1 and rep_tight.get("status") == "FAIL_STATIC" and
                  "threadgroup memory" in json.dumps(rep_tight),
                  "static gate refuses 16 KiB against a 1 KiB budget",
                  json.dumps(rep_tight.get("failure"))[:200])

            # A contract that demands IEEE denormals on a flushing device is a
            # target mismatch, reported as such instead of as a kernel bug.
            strict = contract("gemm", [[8, 8, 8]], "reduction", backend="metal",
                              launch=launch)
            code, rep, _ = r.verify(strict, "metal_gemm_known_good.metal")
            check(code == 3 and rep.get("status") == "FAIL_HARNESS" and
                  "flush_to_zero" in json.dumps(rep),
                  "contract/hardware subnormal mismatch is a harness error",
                  "code=%s status=%s" % (code, rep.get("status")))

            # Timing honesty. A unit error once made device times look 1000x
            # faster than the wall clock; the GPU timestamp must agree with the
            # clock that also runs the harness, and must scale with the work.
            def device_bench(shape, reps):
                doc = contract("gemm", [shape], "reduction", backend="metal",
                               subnormal_policy="flush_to_zero", launch=launch)
                p = r.run(["bench", "--contract", r.write(doc),
                           "--source", os.path.join(CANDIDATES,
                                                    "metal_gemm_known_good.metal"),
                           "--reps", str(reps)], timeout=900)
                try:
                    return json.loads(p.stdout).get("timing") or {}
                except json.JSONDecodeError:
                    return {}

            small = device_bench([128, 128, 128], 16)
            mid = device_bench([256, 256, 256], 16)
            gpu_s = small.get("median_us")
            gpu_m, wall_m = mid.get("median_us"), mid.get("wall_median_us")
            # A unit error shows up as ~1/1000 of the wall clock, so the floor
            # only has to stay below "genuinely descheduled by a loaded host".
            check(bool(gpu_s and gpu_m and wall_m) and
                  0.005 <= gpu_m / wall_m <= 1.05,
                  "device timestamp agrees with wall clock (unit check)",
                  "gpu_256=%s wall_256=%s gpu_128=%s" % (gpu_m, wall_m, gpu_s))
            check(bool(gpu_s and gpu_m) and gpu_m / gpu_s >= 4.0,
                  "device time scales with work (256^3 vs 128^3, 8x flops)",
                  "gpu_128=%s gpu_256=%s" % (gpu_s, gpu_m))

            # The search loop with a GPU kernel as the candidate: the orchestrator
            # is backend-agnostic and the verifier still owns the oracle.
            dev_props = os.path.join(work, "devprops")
            dev_state = os.path.join(work, "devstate")
            dev_cases = (
                ("01_good", "harness/tests/candidates/dev_good.metal",
                 "metal_gemm_known_good.metal"),
                ("02_fp16", "harness/tests/candidates/dev_fp16.metal",
                 "metal_gemm_fp16_acc.metal"),
                ("03_skip", "harness/tests/candidates/dev_skip.metal",
                 "metal_gemm_skip_edge.metal"),
            )
            for name, target, src in dev_cases:
                d = os.path.join(dev_props, name)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "patch.json"), "w") as f:
                    json.dump({"target": target, "source": "kernel.metal"}, f)
                shutil.copy(os.path.join(CANDIDATES, src),
                            os.path.join(d, "kernel.metal"))
            dev_contract = contract("gemm", [[64, 64, 64]], "reduction",
                                    backend="metal",
                                    subnormal_policy="flush_to_zero",
                                    launch=launch)
            dev_contract["allowed_paths"] = ["harness/tests/candidates/"]
            repo = os.path.dirname(ROOT)
            p = subprocess.run(
                [sys.executable, os.path.join(repo, "tools", "hillclimb", "run.py"),
                 "--contract", r.write(dev_contract), "--proposals", dev_props,
                 "--state", dev_state, "--verifier", verifier, "--repo", repo,
                 "--bench", "--reps", "32", "--baseline",
                 os.path.join(CANDIDATES, "metal_gemm_known_good.metal")],
                capture_output=True, text=True, timeout=900)
            dsum = json.loads(p.stdout) if p.stdout.strip() else {}
            dby = {x["id"]: x for x in dsum.get("results", [])}
            check(p.returncode == 0 and dsum.get("passed") == 1 and
                  dsum.get("promoted") == 1 and
                  dby.get("02_fp16", {}).get("status") == "FAIL_CORRECTNESS" and
                  dby.get("03_skip", {}).get("status") == "FAIL_CORRECTNESS",
                  "orchestrator promotes a device kernel, rejects device mutants",
                  "code=%s summary=%s err=%s" % (p.returncode,
                                                 json.dumps(dsum)[:400],
                                                 p.stderr[-300:]))

        # 11. Determinism and seed rotation.
        code1, rep1, _ = r.verify(GEMM_CONTRACT, "known_good.cpp", tier=1)
        code2, rep2, _ = r.verify(GEMM_CONTRACT, "known_good.cpp", tier=1)
        check(code1 == code2 == 0 and rep1.get("numerical_margin") == rep2.get("numerical_margin"),
              "same patch and seed reproduce the same verdict",
              json.dumps(rep1.get("numerical_margin")) + " vs " + json.dumps(rep2.get("numerical_margin")))
        code3, rep3, _ = r.verify(GEMM_CONTRACT, "known_good.cpp", tier=1,
                                  env={"VEIN_TIMESTAMP_BUCKET": "other-bucket",
                                       "VEIN_RUN_ID": "other-run"})
        seed1 = (rep1.get("harness") or {}).get("seed")
        seed3 = (rep3.get("harness") or {}).get("seed")
        check(code3 == 0 and seed1 != seed3,
              "timestamp bucket rotates the verification seed",
              "seed1=%s seed3=%s" % (seed1, seed3))
    finally:
        if args.keep:
            print("kept work dir: " + work)
        else:
            shutil.rmtree(work, ignore_errors=True)

    print()
    print("%d passed, %d failed" % (len(PASSES), len(FAILURES)))
    for f in FAILURES:
        print("  FAIL " + f)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
