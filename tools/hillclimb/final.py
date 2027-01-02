#!/usr/bin/env python3
"""Check the archived elites against the sealed contract, once, after the search.

The search itself never touches the holdout, so nothing it reports can answer a
question about a hidden shape. This tool is the single place where an elite is
measured on the sealed shapes, and it uses the sealed contract up: the first
run records that fact beside the contract and a second run with different
inputs is refused. Only this tool's report may support a claim that a kernel
beats the baseline on sealed shapes, or feed a dispatch table for real use.

    python3 tools/hillclimb/final.py --state S --contract harness/contracts/gemm_f32.public.json \
        --sealed ~/.vein-sealed/gemm_f32.sealed.json \
        --baseline harness/tests/candidates/known_good.cpp

The report is written beside the sealed contract (`<sealed>.final.json`, mode
0600) so a later search cannot read it out of its own state directory.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import archive as archive_mod  # noqa: E402
import seal as seal_mod  # noqa: E402


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def is_correct(report):
    return report.get("status") == "PASS_CORRECTNESS" or (
        report.get("status") == "FAIL_NOISY" and report.get("correctness") == "PASS")


def prepare_baseline(args, contract, work_root):
    """Build the artifact the timing pass compares against."""
    with open(args.baseline, "rb") as f:
        data = f.read()
    build = os.path.join(work_root, "baseline")
    os.makedirs(build)
    source = os.path.join(build, "source" + os.path.splitext(args.baseline)[1])
    with open(source, "wb") as f:
        f.write(data)
    cmd = [args.verifier, "verify", "--contract", args.contract,
           "--source", source, "--work-dir", build]
    p = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=args.timeout)
    try:
        report = json.loads(p.stdout) if p.stdout.strip() else {}
    except json.JSONDecodeError:
        report = {"status": "FAIL_HARNESS"}
    if not is_correct(report):
        raise RuntimeError("baseline failed verification: %s"
                           % json.dumps(report)[:300])
    if contract.get("backend") in ("metal", "rocm"):
        return ["--baseline-source", source]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    artifact = os.path.join(build, "baseline" + ext)
    os.replace(os.path.join(build, "candidate" + ext), artifact)
    return ["--baseline-artifact", artifact]


def verify_elite(args, source_path, baseline_flags):
    """Sealed correctness and a fresh paired timing for one elite."""
    cmd = [args.verifier, "verify", "--contract", args.contract,
           "--source", source_path, "--sealed", args.sealed,
           "--bench", "--reps", str(args.reps)] + baseline_flags
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.timeout)
        report = json.loads(p.stdout)
    except (subprocess.TimeoutExpired, ValueError):
        # One elite that hangs or kills the verifier must not stop the others.
        report = {"status": "FAIL_HARNESS"}
    timing = report.get("timing") or {}
    if is_correct(report):
        holdout = "passed" if timing.get("status") != "NOISY" else "unmeasured"
    elif report.get("status") in ("FAIL_HOLDOUT", "FAIL_CORRECTNESS"):
        holdout = "failed"
    else:
        holdout = "error"
    win = timing.get("holdout_win")
    if win is None:
        win = timing.get("win")
    return {
        "status": report.get("status", "UNKNOWN"),
        "correct": holdout in ("passed", "unmeasured"),
        "holdout": holdout,
        "win": win if isinstance(win, bool) else None,
        "speedup_vs_baseline": timing.get("speedup_vs_baseline"),
        "holdout_win": timing.get("holdout_win"),
        "median_us": timing.get("median_us"),
        "cov_pct": timing.get("cov_pct"),
        "noise_pct": timing.get("noise_pct"),
    }


def main():
    ap = argparse.ArgumentParser(
        description="one-shot sealed check of the archived elites")
    ap.add_argument("--state", required=True, help="search state directory")
    ap.add_argument("--contract", required=True, help="public contract")
    ap.add_argument("--sealed", required=True, help="sealed contract")
    ap.add_argument("--baseline", required=True,
                    help="kernel source that scores 1.0")
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..", "..")))
    ap.add_argument("--verifier", default=None)
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--report", default=None,
                    help="default: <sealed>.final.json beside the sealed file")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    if not args.verifier:
        args.verifier = os.path.join(repo, "harness", "bin", "vein-verify")
    if not os.path.exists(args.verifier):
        print("verifier not built: %s" % args.verifier, file=sys.stderr)
        return 2
    if not os.path.isfile(args.baseline):
        print("baseline not found: %s" % args.baseline, file=sys.stderr)
        return 2

    problems, _ = seal_mod.audit(args.sealed)
    if problems:
        for problem in problems:
            print("refusing --sealed: %s" % problem, file=sys.stderr)
        return 2

    contract = json.load(open(args.contract))
    with open(args.contract, "rb") as f:
        contract_sha = sha256_bytes(f.read())
    with open(args.baseline, "rb") as f:
        baseline_bytes = f.read()
    baseline_sha = sha256_bytes(baseline_bytes)

    arch = archive_mod.Archive.load(os.path.join(args.state, "archive.json"),
                                   sources=os.path.join(args.state, "sources"))
    if not arch.cells:
        print("no archived elites in %s" % args.state, file=sys.stderr)
        return 2
    plan = sorted({c.get("patch_sha256", "") for c in arch.cells.values()
                   if c.get("patch_sha256")})
    if args.max:
        plan = plan[:args.max]

    # One use per sealed contract. An exact re-run of the same elites, contract
    # and baseline continues, so noise or a crash does not waste the contract.
    run_id = {"contract_sha256": contract_sha, "baseline_sha256": baseline_sha,
              "elites": plan}
    previous = seal_mod.read_used(args.sealed)
    if previous is not None:
        if {k: previous.get(k) for k in run_id} != run_id:
            print("this sealed contract was already used: %s checked %s "
                  "candidate(s) with contract %s and baseline %s"
                  % (seal_mod.used_path(args.sealed),
                     previous.get("candidates"), (previous.get("contract_sha256") or "")[:12],
                     (previous.get("baseline_sha256") or "")[:12]), file=sys.stderr)
            print("generate a new sealed contract with tools/hillclimb/seal.py "
                  "for another final check", file=sys.stderr)
            return 2
        print("re-running the same final check on %d candidate(s)"
              % len(plan), file=sys.stderr)
    seal_mod.write_used(args.sealed, dict(run_id, candidates=len(plan)))

    work_root = tempfile.mkdtemp(prefix="hc-final.")
    rows = []
    try:
        baseline_flags = prepare_baseline(args, contract, work_root)
        for sha in plan:
            row = {"patch_sha256": sha}
            source = arch.read_source(sha)
            if source is None:
                # A stored source that no longer hashes to its name is refused:
                # the archive is the only record of what the search measured.
                row.update({"holdout": "not_checked", "win": None,
                            "detail": "stored source missing or tampered"})
                rows.append(row)
                continue
            path = os.path.join(work_root, sha + os.path.splitext(args.baseline)[1])
            with open(path, "wb") as f:
                f.write(source)
            row.update(verify_elite(args, path, baseline_flags))
            rows.append(row)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        print("final check failed: %s" % e, file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    passed = [r for r in rows if r.get("correct")]
    # Correct but not timed is not an answer about speed; the same check can be rerun.
    unmeasured = [r for r in rows if r.get("holdout") == "unmeasured"]
    errors = [r for r in rows if r.get("holdout") in ("error", "not_checked")]
    winning = [r for r in rows if r.get("win") is True]

    # The only dispatch table this design produces: elites that passed the
    # holdout and won on it, keyed by op and regime.
    meta = {}
    for c in arch.cells.values():
        meta.setdefault(c.get("patch_sha256", ""), []).append(c)
    dispatch = {}
    for row in winning:
        for c in meta.get(row["patch_sha256"], []):
            dispatch.setdefault(c.get("op", ""), {})[c.get("regime", "")] = {
                "patch_sha256": row["patch_sha256"],
                "contract_sha256": contract_sha,
                "baseline_sha256": baseline_sha,
                "speedup_vs_baseline": row.get("speedup_vs_baseline"),
                "median_us": row.get("median_us"),
            }
    out = {
        "schema": 1,
        "contract_sha256": contract_sha,
        "baseline_sha256": baseline_sha,
        "sealed_digest": seal_mod.digest_path(args.sealed),
        "state": os.path.abspath(args.state),
        "candidates_checked": len(rows),
        "passed_holdout": len(passed),
        "unmeasured": len(unmeasured),
        "errors": len(errors),
        "sealed_wins": len(winning),
        "results": rows,
        "dispatch": dispatch,
    }
    report_path = args.report or (os.path.realpath(args.sealed) + ".final.json")
    parent = os.path.dirname(report_path) or "."
    fd = os.open(report_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        os.fchmod(f.fileno(), 0o600)
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(out, indent=2, sort_keys=True))
    print("final check: %d candidate(s), %d correct on the holdout, %d won, "
          "%d could not be timed, %d not checked; report %s"
          % (len(rows), len(passed), len(winning), len(unmeasured), len(errors),
             report_path),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
