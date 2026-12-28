# [cli] Add --cpu to blood build/run/profile

**Problem**

CPU selection is only ambient via `BLOOD_CPU` (`compiler/emit/cc/flags.blood`,
`compiler/emit/cc/probe.blood`). `blood build --cpu gfx1151` fails with `unknown flag '--cpu'` on
`v0.0.25`. For GPU targets the CPU/processor name is part of the target (e.g. AMDGCN
`gfx1151`), and for host builds a per-invocation flag is more discoverable than an env var.

**Proposed behavior**

- Add `--cpu NAME` to `blood build`, `blood run`, `blood profile`, overriding `BLOOD_CPU` for
  that invocation; `--cpu generic` / `native` keep their current meaning. (`blood test --cpu` can
  follow if needed.)
- Include the resolved CPU in the build cache/digest identity (already done for `BLOOD_CPU` via
  `cc_identity_flags` / `cc_digest.blood`).
- Document in `docs/blood-defaults.md` and `--help`.

**Acceptance**

- `blood build --cpu generic` and `--cpu x86-64-v4` produce the same artifacts as the corresponding
  `BLOOD_CPU` values; cache keys differ appropriately.
- `--help` lists the flag; unknown CPU values fail with the same diagnostic as `BLOOD_CPU`.
- Existing env-var behavior unchanged when the flag is absent.

**Alternatives**

- Keep `BLOOD_CPU` only — works, but GPU targets need the processor name per invocation and `--target`/`--cpu` is the conventional pair.

**Likely PR scope**

`compiler/drive/cli_parse.blood`, `compiler/drive_core/link_policy.blood` (`BuildKnobs.cpu`),
`compiler/emit/cc*.blood`, `compiler/emit/dev/*`, `compiler/drive/cli/run.blood`,
`compiler/drive/profile/*`, `compiler/drive/qv2/artifacts.blood`, docs, CLI tests.

**Status (2026-12-27):** implemented locally on branch `feat/cli-cpu-flag` at
`~/worktrees/blood/feat-cli-cpu-flag` (uncommitted). Verified: `blood check compiler/`,
`blood check compiler/own/`, `blood lint compiler/own/`, `blood-dev ci ratchet-diff` clean,
focused `blood test -k cpu` (2/2) and `-k emit_cc_digest_with_knobs` (3/3), and end-to-end
`--cpu generic` == `BLOOD_CPU=generic` binary hash, `--cpu x86-64-v4` differs, `run`/`profile`
work, `--emit-ir --cpu` and `profile --bin --cpu` rejected.
