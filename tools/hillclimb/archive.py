"""MAP-Elites style archive of verified elites.

Elites are indexed by workload regime and op so a decode-shaped kernel cannot
displace a prefill-shaped one. Only the orchestrator writes this file; its
entries carry the contract hash and patch hash that produced them, and the
winning source is kept beside it by content hash so the final holdout check can
verify exactly what was searched without trusting the search log.
"""

import hashlib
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
    def __init__(self, path=None, data=None, sources=None):
        self.path = path
        self.sources = sources
        self.cells = {}
        if data:
            self.cells = dict(data.get("cells", {}))

    @classmethod
    def load(cls, path, sources=None):
        if not os.path.exists(path):
            return cls(path=path, sources=sources)
        with open(path) as f:
            return cls(path=path, data=json.load(f), sources=sources)

    def store_source(self, sha, data):
        """Keep the winning source under its own SHA-256."""
        if not self.sources or not sha:
            return None
        os.makedirs(self.sources, exist_ok=True)
        path = os.path.join(self.sources, sha)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        return path

    def read_source(self, sha):
        """The stored source whose bytes hash to `sha`, or None.

        A file that does not hash to its name is refused: the archive is the
        only record of what the search actually measured.
        """
        if not self.sources or not sha:
            return None
        path = os.path.join(self.sources, sha)
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return None
        if hashlib.sha256(data).hexdigest() != sha:
            return None
        return data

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
        unmeasured), plus patch_sha256, contract_sha256, baseline_sha256,
        timing, shape, and source bytes. Returns (promoted, reason).

        A measured entry always replaces an unmeasured one and never the other
        way round. Two measured scores only compare when they share a contract
        and a baseline; an elite with no score carries no ranking to protect, so
        a newcomer replaces it. The newcomer's worst session must also beat the
        elite. A promoted entry stores its source under its patch hash.
        """
        key = cell(entry["op"], entry["regime"], entry["target"])
        current = self.cells.get(key)
        measured = bool(entry.get("measured", False))
        if current is not None:
            if not measured:
                return False, "unmeasured entry cannot replace an elite"
            # Only two measured scores are compared. An elite with no score
            # carries no ranking to protect, so a newcomer scored under another
            # contract or baseline simply replaces it and the cell records the
            # new hashes.
            if current.get("measured", False):
                for field in ("contract_sha256", "baseline_sha256"):
                    if current.get(field) != entry.get(field):
                        return False, ("elite was scored with a different %s; "
                                       "use a new --state" % field)
                if float(current["score"]) >= float(entry["score_low"]):
                    return False, "not better than elite %.3f" % float(current["score"])
        if entry.get("source"):
            self.store_source(entry.get("patch_sha256", ""), entry["source"])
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

    def final_candidates(self):
        """Elites that the final check would have to pass before routing.

        This is not a dispatch table: the search never saw the holdout, so
        nothing here may be wired into the runtime. Only the final check's
        report may do that.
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
