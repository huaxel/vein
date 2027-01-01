"""MAP-Elites style archive of verified elites.

Elites are indexed by workload regime and op so a decode-shaped kernel cannot
displace a prefill-shaped one. Only the orchestrator writes this file; its
entries carry the contract hash and patch hash that produced them.
"""

import json
import os


def regime_of(op, dims):
    """Workload bucket for a shape (kept deliberately coarse and stable)."""
    if op == "gemm":
        m = dims[0]
        if m <= 16:
            return "decode"
        if m >= 512:
            return "prefill"
        return "mid"
    if op == "transpose":
        return "layout"
    if op == "exp":
        return "elementwise"
    if op == "rmsnorm":
        return "reduction"
    return "other"


def cell(op, regime, target):
    return "%s|%s|%s" % (target, op, regime)


class Archive:
    def __init__(self, path=None, data=None):
        self.path = path
        self.cells = {}
        if data:
            self.cells = dict(data.get("cells", {}))

    @classmethod
    def load(cls, path):
        if not os.path.exists(path):
            return cls(path=path)
        with open(path) as f:
            return cls(path=path, data=json.load(f))

    def save(self):
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.to_json(), f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    def to_json(self):
        return {"schema": 1, "cells": self.cells}

    def get(self, op, regime, target):
        return self.cells.get(cell(op, regime, target))

    def offer(self, entry):
        """Promote entry when it beats the current elite for its cell.

        entry needs: target, op, regime, score (higher is better), plus
        patch_sha, contract_sha256, timing, shape. Returns (promoted, reason).
        """
        key = cell(entry["op"], entry["regime"], entry["target"])
        current = self.cells.get(key)
        if current is not None and float(current.get("score", 0)) >= float(entry["score"]):
            return False, "not better than elite %.3f" % float(current.get("score", 0))
        self.cells[key] = {
            "target": entry["target"],
            "op": entry["op"],
            "regime": entry["regime"],
            "score": float(entry["score"]),
            "measured": bool(entry.get("measured", False)),
            "patch_sha256": entry.get("patch_sha256", ""),
            "contract_sha256": entry.get("contract_sha256", ""),
            "shape": entry.get("shape"),
            "timing": entry.get("timing"),
        }
        return True, "new elite"

    def dispatch_table(self, require_measured=True):
        """Shape-regime dispatch decisions for the runtime to embed.

        Routing needs a measured win, so correctness-only archive entries (kept
        so the agent does not re-explore them) are excluded by default.
        """
        table = {}
        for key, e in self.cells.items():
            if require_measured and not e.get("measured", False):
                continue
            table.setdefault(e["op"], {})[e["regime"]] = {
                "patch_sha256": e["patch_sha256"],
                "contract_sha256": e["contract_sha256"],
                "median_us": (e.get("timing") or {}).get("median_us"),
            }
        return table
