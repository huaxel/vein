#!/usr/bin/env python3
"""Drive candidate proposals through the trusted verifier.

The orchestrator never evaluates numerics, never sees the oracle, and never
touches the sealed contract: search scores are public-shape scores. The holdout
is a one-shot check that runs after the search stops, in
`tools/hillclimb/final.py`, so no answer about a hidden shape can reach the
search loop. It only:

  1. rejects proposals that touch paths outside the contract allowlist,
  2. installs each proposal in an isolated git worktree at the frozen commit,
  3. runs vein-verify and receives the compressed diagnostic,
  4. scores each correct candidate by its speedup over a verified baseline and
     promotes the best into the MAP-Elites archive,
  5. records every attempt in session memory and every lesson per target.

Proposal layout (one directory per candidate):

    proposals/<id>/patch.json   {"target": "path/in/repo.cpp", "source": "k.cpp"}
    proposals/<id>/k.cpp

Example:

    python3 tools/hillclimb/run.py --contract harness/contracts/gemm_f32.public.json \
        --proposals /tmp/props --state /tmp/hc-state \
        --bench --baseline harness/tests/candidates/known_good.cpp

Then, once the search has stopped, `final.py` checks the archived elites against
the sealed contract. run.py refuses `--sealed` on purpose.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import archive as archive_mod  # noqa: E402
import memory as memory_mod  # noqa: E402
import sandbox  # noqa: E402


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def git(args, cwd, check=True):
    p = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args), p.stderr.strip()))
    return p


class Worktree:
    """Isolated checkout at the frozen commit; removed on exit."""

    def __init__(self, repo, base, root):
        self.repo = repo
        self.base = base
        self.path = tempfile.mkdtemp(prefix="hc-wt.", dir=root)
        git(["worktree", "add", "--detach", self.path, base], cwd=repo)

    def install(self, target, source_bytes):
        dest = os.path.join(self.path, target)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(source_bytes)
        return dest

    def remove(self):
        git(["worktree", "remove", "--force", self.path], cwd=self.repo, check=False)
        shutil.rmtree(self.path, ignore_errors=True)


def discover(proposals_dir, contract):
    allowed = contract.get("allowed_paths") or []
    out = []
    if not os.path.isdir(proposals_dir):
        return out
    for name in sorted(os.listdir(proposals_dir)):
        d = os.path.join(proposals_dir, name)
        if not os.path.isdir(d):
            continue
        manifest_path = os.path.join(d, "patch.json")
        if not os.path.exists(manifest_path):
            out.append({"id": name, "error": "missing patch.json"})
            continue
        try:
            manifest = load_json(manifest_path)
        except json.JSONDecodeError as e:
            out.append({"id": name, "error": "bad patch.json: %s" % e})
            continue
        target = manifest.get("target", "")
        src = os.path.join(d, manifest.get("source", "kernel.cpp"))
        if not sandbox.allowed_path(target, allowed):
            out.append({"id": name,
                        "error": "target '%s' is outside allowed_paths" % target})
            continue
        if not os.path.exists(src):
            out.append({"id": name, "error": "missing source %s" % os.path.basename(src)})
            continue
        with open(src, "rb") as f:
            data = f.read()
        out.append({"id": name, "target": target, "bytes": data,
                    "sha256": sha256_bytes(data)})
    return out


def run_verifier(args, contract_path, source_path, extra):
    """Verify without the sealed contract; this is the only run that is reported.

    Its verdict, error text and stderr are the agent-facing diagnostics, so they
    are kept in full. The sealed contract is never passed here.
    """
    cmd = [args.verifier, "verify", "--contract", contract_path,
           "--source", source_path] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    report = {}
    if p.stdout.strip():
        try:
            report = json.loads(p.stdout)
        except json.JSONDecodeError:
            report = {"status": "FAIL_HARNESS", "_raw": p.stdout[:400]}
    elif p.stderr.strip():
        report = {"status": "FAIL_HARNESS", "failure": {"detail": p.stderr[-400:]}}
    return p.returncode, report


def measured_speedup(report):
    """Speedup over the baseline, or None when the pair was not measured."""
    timing = report.get("timing") or {}
    speedup = timing.get("speedup_vs_baseline")
    if timing.get("status") == "NOISY" or isinstance(speedup, bool) or \
            not isinstance(speedup, (int, float)):
        return None
    return speedup if math.isfinite(speedup) and speedup > 0 else None


def is_correct(report):
    """A noisy timing pass does not make a kernel incorrect."""
    return report.get("status") == "PASS_CORRECTNESS" or (
        report.get("status") == "FAIL_NOISY" and report.get("correctness") == "PASS")


def prepare_baseline(args, contract, work_root):
    """Verify the baseline like a candidate, then propose it against itself.

    A baseline that beats itself means the timing can't be trusted, so the run
    stops. Returns (verifier flags, info). The flags make the verifier time every
    candidate against this baseline; the CPU backend needs the artifact the
    verifier built with the contract's own compile flags.
    """
    with open(args.baseline, "rb") as f:
        data = f.read()
    build = os.path.join(work_root, "baseline")
    os.makedirs(build)
    source = os.path.join(build, "source" + os.path.splitext(args.baseline)[1])
    with open(source, "wb") as f:
        f.write(data)

    _, report = run_verifier(args, args.contract, source, ["--work-dir", build])
    if not is_correct(report):
        raise RuntimeError("baseline failed verification: %s"
                           % json.dumps(sandbox.summarize(report), sort_keys=True))
    if contract.get("backend") in ("metal", "rocm"):
        flags = ["--baseline-source", source]
    else:
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        artifact = os.path.join(build, "baseline" + ext)
        os.replace(os.path.join(build, "candidate" + ext), artifact)
        flags = ["--baseline-artifact", artifact]

    _, report = run_verifier(args, args.contract, source,
                             ["--bench", "--reps", str(args.reps)] + flags)
    timing = report.get("timing") or {}
    if not is_correct(report) or timing.get("win"):
        raise RuntimeError("timing the baseline against itself failed: %s"
                           % json.dumps(sandbox.summarize(report), sort_keys=True))
    return flags, {"sha256": sha256_bytes(data),
                   "self_speedup": measured_speedup(report),
                   "noise_pct": timing.get("noise_pct")}


def regime_and_dims(report, contract):
    shape = (report.get("harness") or {}).get("shape")
    if shape:
        try:
            return json.loads(shape)
        except (TypeError, json.JSONDecodeError):
            pass
    tuning = (contract.get("shapes") or {}).get("tuning") or [[1]]
    return tuning[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", required=True)
    # Rejected on purpose: the search never sees the holdout.
    ap.add_argument("--sealed", help=argparse.SUPPRESS)
    ap.add_argument("--allow-example-sealed", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--proposals", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..", "..")))
    ap.add_argument("--verifier", default=None)
    ap.add_argument("--base", default="HEAD", help="frozen base commit for worktrees")
    ap.add_argument("--bench", action="store_true",
                    help="time candidates against --baseline")
    ap.add_argument("--baseline", help="kernel source that scores 1.0")
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()
    if args.bench != bool(args.baseline):
        ap.error("--bench and --baseline must be given together")
    if args.baseline and not os.path.isfile(args.baseline):
        ap.error("baseline not found: %s" % args.baseline)
    if args.sealed or args.allow_example_sealed:
        print("run.py never uses the sealed contract: search scores are "
              "public-shape scores. Check the archived elites once, after the "
              "search stops, with tools/hillclimb/final.py", file=sys.stderr)
        return 2

    repo = os.path.abspath(args.repo)
    if not args.verifier:
        args.verifier = os.path.join(repo, "harness", "bin", "vein-verify")
    if not os.path.exists(args.verifier):
        print("verifier not built: %s" % args.verifier, file=sys.stderr)
        return 2
    os.makedirs(args.state, exist_ok=True)
    feedback_dir = os.path.join(args.state, "feedback")
    os.makedirs(feedback_dir, exist_ok=True)

    contract = load_json(args.contract)
    with open(args.contract, "rb") as f:
        contract_sha = sha256_bytes(f.read())
    op = contract.get("op", "")
    target_name = contract.get("backend", "cpu-plugin")
    mem = memory_mod.Memory(args.state, target_name)
    arch = archive_mod.Archive.load(os.path.join(args.state, "archive.json"),
                                    sources=os.path.join(args.state, "sources"))

    props = discover(args.proposals, contract)
    if args.max:
        props = props[:args.max]

    results = []
    promoted = 0
    bench_flags = []
    baseline = None
    baseline_sha = None
    work_root = tempfile.mkdtemp(prefix="hc-root.")
    try:
        if args.bench:
            try:
                flags, baseline = prepare_baseline(args, contract, work_root)
            except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                print("cannot use baseline: %s" % e, file=sys.stderr)
                return 2
            baseline_sha = baseline["sha256"]
            bench_flags = ["--bench", "--reps", str(args.reps)] + flags

        for prop in props:
            entry = {"id": prop["id"]}
            if "error" in prop:
                entry.update({"status": "REJECTED_PATH", "detail": prop["error"]})
                results.append(entry)
                mem.record_attempt(dict(entry, contract_sha256=contract_sha))
                mem.record_lesson({"status": "REJECTED_PATH",
                                   "lesson": "%s: %s" % (prop["id"], prop["error"])})
                continue

            prior = mem.seen(prop["sha256"], contract_sha, baseline_sha)
            if prior is not None:
                entry.update({"status": "SKIPPED_REPEAT",
                              "detail": "already evaluated",
                              "previous_status": prior.get("status")})
                results.append(entry)
                continue

            # Every candidate runs from its own checkout: the driver never writes
            # to the working tree, not even to an allowlisted path.
            wt = None
            try:
                wt = Worktree(repo, args.base, work_root)
                source_path = wt.install(prop["target"], prop["bytes"])
                _, report = run_verifier(args, args.contract, source_path,
                                         bench_flags)
            except Exception as e:  # sandbox/setup failure is a harness failure
                entry.update({"status": "FAIL_HARNESS", "detail": str(e)})
                results.append(entry)
                mem.record_attempt(dict(entry, contract_sha256=contract_sha))
                continue
            finally:
                if wt:
                    wt.remove()

            status = report.get("status", "UNKNOWN")
            correct = is_correct(report)
            speedup = measured_speedup(report) if correct and baseline_sha else None
            measured = speedup is not None
            summary = sandbox.summarize(report)
            win = measured and summary.get("win") is True

            with open(os.path.join(feedback_dir, prop["id"] + ".json"), "w") as f:
                json.dump(summary, f, indent=2, sort_keys=True)

            entry.update({"status": status, "correct": correct,
                          "measured": measured, "win": win,
                          "baseline_sha256": baseline_sha,
                          "patch_sha256": prop["sha256"],
                          "target": prop["target"],
                          "failure_class": summary.get("failure_class"),
                          "median_us": summary.get("median_us"),
                          "speedup_vs_baseline": speedup})

            if correct:
                dims = regime_and_dims(report, contract)
                regime = archive_mod.regime_of(op, dims)
                ok, why = arch.offer({
                    "target": prop["target"], "op": op, "regime": regime,
                    "score": speedup, "measured": measured,
                    "score_low": summary.get("speedup_low"), "win": entry["win"],
                    "baseline_sha256": baseline_sha,
                    "patch_sha256": prop["sha256"],
                    "contract_sha256": contract_sha, "shape": dims,
                    "source": prop["bytes"],
                    "timing": {"median_us": summary.get("median_us"),
                               "cov_pct": summary.get("cov_pct")},
                })
                entry["archive"] = {"regime": regime, "score": speedup,
                                    "measured": measured, "win": entry["win"],
                                    "promoted": ok, "reason": why}
                promoted += 1 if ok else 0

            results.append(entry)
            mem.record_attempt(dict(entry, contract_sha256=contract_sha))
            if not correct:
                mem.record_lesson({
                    "status": status,
                    "failure_class": summary.get("failure_class"),
                    "shape": summary.get("shrunk_shape") or summary.get("shape"),
                    "lesson": "%s failed (%s): %s" % (
                        contract.get("kernel", op), summary.get("failure_class"),
                        (summary.get("detail") or "")[:160]),
                })
            else:
                mem.record_lesson({
                    "status": "PASS_CORRECTNESS" if not entry.get("archive", {}) else status,
                    "lesson": "%s passed verification%s" % (
                        contract.get("kernel", op),
                        "" if not entry.get("archive") else
                        " (archive %s)" % json.dumps(entry["archive"])),
                })
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    arch.save()
    out = {
        "schema": 1,
        "contract_sha256": contract_sha,
        "baseline": baseline,
        "state": args.state,
        "proposals": len(results),
        "passed": sum(1 for r in results if r.get("correct")),
        "promoted": promoted,
        "public_wins": sum(1 for r in results if r.get("win")),
        "unmeasured": sum(1 for r in results if r.get("status") == "FAIL_NOISY"),
        "rejected": sum(1 for r in results
                        if str(r.get("status", "")).startswith("FAIL")
                        and not r.get("correct")),
        "skipped": sum(1 for r in results if r.get("status") == "SKIPPED_REPEAT"),
        "results": results,
        "archive_cells": len(arch.cells),
        "final_candidates": arch.final_candidates(),
        "lessons": mem.lessons_text(10),
    }
    with open(os.path.join(args.state, "report.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
