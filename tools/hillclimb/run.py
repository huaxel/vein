#!/usr/bin/env python3
"""Drive candidate proposals through the trusted verifier.

The orchestrator never evaluates numerics, never sees the oracle, and never
holds the holdout shapes. It only:

  1. rejects proposals that touch paths outside the contract allowlist,
  2. installs each proposal in an isolated git worktree at the frozen commit,
  3. runs vein-verify and receives the compressed diagnostic,
  4. promotes holdout-passing candidates into the MAP-Elites archive,
  5. records every attempt in session memory and every lesson per target.

Proposal layout (one directory per candidate):

    proposals/<id>/patch.json   {"target": "path/in/repo.cpp", "source": "k.cpp"}
    proposals/<id>/k.cpp

Example:

    python3 tools/hillclimb/run.py --contract harness/contracts/gemm_f32.public.json \
        --sealed harness/contracts/gemm_f32.sealed.json \
        --proposals /tmp/props --state /tmp/hc-state --bench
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


def run_verifier(args, contract_path, sealed_path, source_path, extra):
    cmd = [args.verifier, "verify", "--contract", contract_path,
           "--source", source_path] + extra
    if sealed_path:
        cmd += ["--sealed", sealed_path]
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
    ap.add_argument("--sealed")
    ap.add_argument("--proposals", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..", "..")))
    ap.add_argument("--verifier", default=None)
    ap.add_argument("--base", default="HEAD", help="frozen base commit for worktrees")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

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
    arch = archive_mod.Archive.load(os.path.join(args.state, "archive.json"))

    props = discover(args.proposals, contract)
    if args.max:
        props = props[:args.max]

    results = []
    promoted = 0
    work_root = tempfile.mkdtemp(prefix="hc-root.")
    try:
        for prop in props:
            entry = {"id": prop["id"]}
            if "error" in prop:
                entry.update({"status": "REJECTED_PATH", "detail": prop["error"]})
                results.append(entry)
                mem.record_attempt(dict(entry, contract_sha256=contract_sha))
                mem.record_lesson({"status": "REJECTED_PATH",
                                   "lesson": "%s: %s" % (prop["id"], prop["error"])})
                continue

            prior = mem.seen(prop["sha256"], contract_sha)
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

                extra = []
                if args.bench:
                    extra += ["--bench", "--reps", str(args.reps)]
                code, report = run_verifier(args, args.contract, args.sealed,
                                            source_path, extra)
            except Exception as e:  # sandbox/setup failure is a harness failure
                entry.update({"status": "FAIL_HARNESS", "detail": str(e)})
                results.append(entry)
                mem.record_attempt(dict(entry, contract_sha256=contract_sha))
                continue
            finally:
                if wt:
                    wt.remove()

            status = report.get("status", "UNKNOWN")
            # A noisy timing pass does not make a kernel incorrect: the verdict
            # carries both facts, and only measurement gates the dispatch table.
            correct = status == "PASS_CORRECTNESS" or (
                status == "FAIL_NOISY" and report.get("correctness") == "PASS")
            summary = sandbox.summarize(report)
            with open(os.path.join(feedback_dir, prop["id"] + ".json"), "w") as f:
                json.dump(summary, f, indent=2, sort_keys=True)

            entry.update({"status": status, "correct": correct,
                          "patch_sha256": prop["sha256"],
                          "target": prop["target"],
                          "failure_class": summary.get("failure_class"),
                          "median_us": summary.get("median_us"),
                          "speedup_vs_baseline": summary.get("speedup_vs_baseline")})

            if correct:
                dims = regime_and_dims(report, contract)
                regime = archive_mod.regime_of(op, dims)
                timing = report.get("timing") or {}
                measured = timing.get("status") != "NOISY" and \
                    summary.get("median_us") is not None
                score = (summary.get("speedup_vs_baseline") or 1.0) if measured else 1.0
                ok, why = arch.offer({
                    "target": prop["target"], "op": op, "regime": regime,
                    "score": score, "measured": measured,
                    "patch_sha256": prop["sha256"],
                    "contract_sha256": contract_sha, "shape": dims,
                    "timing": {"median_us": summary.get("median_us"),
                               "cov_pct": summary.get("cov_pct")},
                })
                entry["archive"] = {"regime": regime, "score": score,
                                    "measured": measured,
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
        "state": args.state,
        "proposals": len(results),
        "passed": sum(1 for r in results if r.get("correct")),
        "promoted": promoted,
        "unmeasured": sum(1 for r in results if r.get("status") == "FAIL_NOISY"),
        "rejected": sum(1 for r in results
                        if str(r.get("status", "")).startswith("FAIL")
                        and not r.get("correct")),
        "skipped": sum(1 for r in results if r.get("status") == "SKIPPED_REPEAT"),
        "results": results,
        "archive_cells": len(arch.cells),
        "dispatch_table": arch.dispatch_table(),
        "lessons": mem.lessons_text(10),
    }
    with open(os.path.join(args.state, "report.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
