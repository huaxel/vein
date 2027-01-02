"""Candidate sandbox rules: allowed paths, regimes, and failure hints."""

import os
import posixpath

HINTS = {
    "numeric": "Numerical mismatch against the FP64 oracle. Compare the reported "
               "test class before changing tile shapes: the tolerance is derived "
               "from the contracted accumulation precision.",
    "unwritten_output": "Output elements were never written (they still hold the "
                        "poison value). Check edge-tile and tail predication.",
    "guard_band": "A write landed outside the output buffer. Check the last "
                  "iteration of every vectorized/blocked loop.",
    "input_corruption": "The kernel wrote to its read-only inputs.",
    "nondeterminism": "Output bits changed between identical runs. Look for "
                      "unordered atomic accumulation or address-dependent branching.",
    "holdout": "Sealed holdout shapes failed. The kernel is specialized to the "
               "public tuning shapes.",
    "static": "Static gate rejected the candidate before any GPU launch.",
    "noisy": "Timing was not stable enough to compare (spread above 2% after retries).",
}


def normalize(path):
    if not path or os.path.isabs(path):
        return None
    norm = posixpath.normpath(path.replace(os.sep, "/"))
    if norm.startswith("..") or norm.startswith("/"):
        return None
    return norm


def allowed_path(path, allowed_prefixes):
    """True when path is inside one of the contract's allowed prefixes."""
    norm = normalize(path)
    if norm is None:
        return False
    for prefix in allowed_prefixes:
        p = normalize(prefix)
        if p is None:
            continue
        if norm == p or norm.startswith(p.rstrip("/") + "/"):
            return True
    return False


def hint_for(failure_class):
    return HINTS.get(failure_class, "")


def summarize(report):
    """Compress a verifier report into the agent-facing shape maintained here."""
    status = report.get("status", "UNKNOWN")
    failure = report.get("failure") or {}
    timing = report.get("timing") or {}
    margins = report.get("numerical_margin") or {}
    summary = {
        "status": status,
        "failure_class": failure.get("class"),
        "test": failure.get("test"),
        "shape": failure.get("shape"),
        "shrunk_shape": failure.get("shrunk_shape"),
        "detail": (failure.get("detail") or "")[:400],
        "hint": hint_for(failure.get("class")),
        "median_us": timing.get("median_us"),
        "cov_pct": timing.get("cov_pct"),
        "speedup_vs_baseline": timing.get("speedup_vs_baseline"),
        "speedup_low": timing.get("speedup_low"),
        "worst_shape_speedup": timing.get("worst_shape_speedup"),
        "noise_pct": timing.get("noise_pct"),
        "win": timing.get("win"),
        "max_ulp_error": margins.get("max_ulp_error"),
        "max_condition_scaled_err": margins.get("max_condition_scaled_err"),
    }
    return summary
