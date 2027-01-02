"""Dual memory: within-session attempt log plus per-target lessons.

Both files are append-only JSONL so a crashed run loses nothing, and both are
deduplicated by patch, contract and baseline so a repeated proposal is answered
from memory instead of burning GPU time again. A harness failure is not an
answer: the verifier may have been killed, so that proposal is retried.
"""

import json
import os

MAX_LESSONS = 200


class Memory:
    def __init__(self, state_dir, target):
        self.state_dir = state_dir
        self.target = target
        self.session_path = os.path.join(state_dir, "session.jsonl")
        self.lessons_path = os.path.join(state_dir, "lessons.jsonl")
        self._attempts = self._read(self.session_path)
        self._lessons = self._read(self.lessons_path)

    @staticmethod
    def _read(path):
        out = []
        if not os.path.exists(path):
            return out
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def _append(self, path, entry):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def seen(self, patch_sha, contract_sha, baseline_sha=None):
        """Return a previous attempt that already answers this one, if any.

        With a baseline, a correct kernel only counts as answered once it was
        measured against that baseline, so noisy timings are retried. A
        FAIL_HARNESS attempt says nothing about the kernel - the verifier may
        have been killed or starved - so it never answers a repeat.
        """
        for a in self._attempts:
            if a.get("patch_sha256") != patch_sha or a.get("contract_sha256") != contract_sha:
                continue
            if a.get("status") == "FAIL_HARNESS":
                continue
            if baseline_sha and a.get("correct") and not (
                    a.get("measured") and a.get("baseline_sha256") == baseline_sha):
                continue
            return a
        return None

    def record_attempt(self, entry):
        self._attempts.append(entry)
        self._append(self.session_path, entry)

    def record_lesson(self, entry):
        entry = dict(entry)
        entry.setdefault("target", self.target)
        self._lessons.append(entry)
        self._append(self.lessons_path, entry)

    def lessons(self, limit=MAX_LESSONS):
        return self._lessons[-limit:]

    def lessons_text(self, limit=20):
        lines = []
        for lesson in self.lessons(limit):
            lines.append("- [%s] %s: %s" % (lesson.get("target", "?"),
                                            lesson.get("status", "?"),
                                            lesson.get("lesson", "")))
        return "\n".join(lines)
