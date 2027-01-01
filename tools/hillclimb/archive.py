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

        entry needs: target, op, regime, measured, win, score and score_low
        (speedup over the baseline and its worst session, or None when
        unmeasured), plus patch_sha256, contract_sha256, baseline_sha256, timing,
        shape. Returns (promoted, reason).

        A measured entry always replaces an unmeasured one and never the other
        way round. Two measured scores only compare when they share a contract
        and a baseline, and the newcomer's worst session must beat the elite.
        """
        key = cell(entry["op"], entry["regime"], entry["target"])
        current = self.cells.get(key)
        measured = bool(entry.get("measured", False))
        if current is not None:
            if not measured:
                return False, "unmeasured entry cannot replace an elite"
            if current.get("measured", False):
                for field in ("contract_sha256", "baseline_sha256"):
                    if current.get(field) != entry.get(field):
                        return False, ("elite was scored with a different %s; "
                                       "use a new --state" % field)
                if float(current["score"]) >= float(entry["score_low"]):
                    return False, "not better than elite %.3f" % float(current["score"])
        self.cells[key] = {
            "target": entry["target"],
            "op": entry["op"],
            "regime": entry["regime"],
            "score": float(entry["score"]) if measured else None,
            "measured": measured,
            "win": measured and bool(entry.get("win", False)),
            "patch_sha256": entry.get("patch_sha256", ""),
            "contract_sha256": entry.get("contract_sha256", ""),
            "baseline_sha256": entry.get("baseline_sha256"),
            "shape": entry.get("shape"),
            "timing": entry.get("timing"),
        }
        return True, "new elite"

    def dispatch_table(self):
        """Shape-regime dispatch decisions for the runtime to embed.

        Routing needs a win over the baseline. Other elites stay in the archive
        only as the best attempt so far.
        """
        table = {}
        for key, e in self.cells.items():
            if not e.get("win", False):
                continue
            table.setdefault(e["op"], {})[e["regime"]] = {
                "patch_sha256": e["patch_sha256"],
                "contract_sha256": e["contract_sha256"],
                "median_us": (e.get("timing") or {}).get("median_us"),
            }
        return table
