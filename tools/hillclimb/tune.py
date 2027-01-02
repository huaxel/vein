#!/usr/bin/env python3
"""Generate parameter-tuner proposals from a template and the contract's knobs.

This is the tuner arm of the search: it varies declared parameters and nothing
else. The contract's `knobs` block names each knob and lists the values it may
take; the template writes a knob as `{{NAME}}` wherever it should appear, so a
kernel like

    for (int i = 0; i + {{IB}} <= m; i += {{IB}})

becomes one proposal per value of IB, or per combination when several knobs
appear. Each proposal is an ordinary directory of the shape tools/hillclimb/run.py
already reads (patch.json + the source), so the tuner needs no special path
through the verifier and never sees the sealed contract.

    python3 tools/hillclimb/tune.py --contract C --template T --out PROPS \
        --target harness/tests/candidates/tuned.cpp

Knob names and values come from the contract as written; `--fixed NAME=VALUE`
pins one, `--max N` keeps the first N combinations of a grid in knob order, and
`--strategy random --seed S` samples distinct combinations instead.
"""

import argparse
import itertools
import json
import os
import random
import re
import sys

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class TuneError(Exception):
    pass


def scalar_text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    raise TuneError("knob value %r is not a number, string or bool" % (value,))


def knobs_of(contract, template):
    """The contract's knobs that the template uses, plus any it names in vain.

    A template may leave a declared knob out (the contract can describe more
    than one kernel), but a placeholder the contract does not declare is an
    error: the tuner would otherwise invent a value the verifier's contract
    never approved.
    """
    declared = contract.get("knobs") or {}
    if not isinstance(declared, dict) or not declared:
        raise TuneError("contract has no knobs block")
    used = set(PLACEHOLDER.findall(template))
    missing = sorted(used - set(declared))
    if missing:
        raise TuneError("template uses undeclared knob(s): %s" % ", ".join(missing))
    if not used:
        raise TuneError("template has no {{KNOB}} placeholder")
    out = {}
    for name in sorted(used):
        values = declared[name]
        if not isinstance(values, list) or not values:
            raise TuneError("knob %s has no value list" % name)
        out[name] = [scalar_text(v) for v in values]
    return out


def apply_fixed(knobs, fixed):
    out = dict(knobs)
    for item in fixed or []:
        if "=" not in item:
            raise TuneError("--fixed wants NAME=VALUE, got %r" % item)
        name, value = item.split("=", 1)
        name = name.strip()
        if name not in out:
            raise TuneError("--fixed names an unknown knob: %s" % name)
        if value not in out[name]:
            raise TuneError("--fixed %s=%s is not one of %s"
                            % (name, value, ", ".join(out[name])))
        out[name] = [value]
    return out


def expand(template, values):
    def repl(match):
        name = match.group(1)
        if name not in values:
            raise TuneError("no value given for knob %s" % name)
        return values[name]
    return PLACEHOLDER.sub(repl, template)


def all_combinations(knobs):
    names = sorted(knobs)
    return (dict(zip(names, combo))
            for combo in itertools.product(*(knobs[n] for n in names)))


def proposal_name(values):
    """A stable directory name for one configuration: ib2_jb4."""
    parts = []
    for name in sorted(values):
        text = re.sub(r"[^A-Za-z0-9_.-]+", "_", values[name])
        parts.append("%s%s" % (name.lower(), text))
    return "_".join(parts)


def choose(knobs, strategy, max_count, seed, limit=200000):
    if strategy == "grid":
        combos = all_combinations(knobs)
        if max_count:
            combos = itertools.islice(combos, max_count)
        return list(combos)
    if strategy != "random":
        raise TuneError("unknown strategy %r" % strategy)
    total = 1
    for values in knobs.values():
        total *= len(values)
    if total > limit:
        raise TuneError("knob space has %d combinations; the grid strategy "
                        "with --max is the way to sample it" % total)
    names = sorted(knobs)
    everything = [dict(zip(names, c))
                  for c in itertools.product(*(knobs[n] for n in names))]
    rng = random.Random(seed)
    want = len(everything) if not max_count else min(max_count, len(everything))
    return rng.sample(everything, want)


def write_proposals(combinations, template, target, out_dir):
    ids = []
    for values in combinations:
        name = proposal_name(values)
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "k.cpp"), "w") as f:
            f.write(expand(template, values))
        with open(os.path.join(d, "patch.json"), "w") as f:
            json.dump({"target": target, "source": "k.cpp"}, f, indent=1)
        ids.append(name)
    return ids


def default_target(contract, stem):
    allowed = contract.get("allowed_paths") or []
    if not allowed:
        raise TuneError("give --target: the contract has no allowed_paths")
    prefix = allowed[0] if allowed[0].endswith("/") else allowed[0] + "/"
    return prefix + stem


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--contract", required=True)
    ap.add_argument("--template", required=True,
                    help="kernel source with {{KNOB}} placeholders")
    ap.add_argument("--out", required=True, help="directory for the proposals")
    ap.add_argument("--target", help="path in the repo a proposal replaces "
                    "(default: first allowed_path + tuned_kernel.cpp)")
    ap.add_argument("--fixed", action="append", default=[],
                    metavar="NAME=VALUE", help="pin one knob (repeatable)")
    ap.add_argument("--max", type=int, default=0,
                    help="keep at most N combinations (0 = all)")
    ap.add_argument("--strategy", choices=("grid", "random"), default="grid")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        with open(args.contract) as f:
            contract = json.load(f)
        with open(args.template) as f:
            template = f.read()
        knobs = apply_fixed(knobs_of(contract, template), args.fixed)
        combos = choose(knobs, args.strategy, args.max, args.seed)
        target = args.target or default_target(contract, "tuned_kernel.cpp")
        if not combos:
            raise TuneError("no combinations selected")
        os.makedirs(args.out, exist_ok=True)
        ids = write_proposals(combos, template, target, args.out)
    except (OSError, ValueError, TuneError) as e:
        print("tune.py: %s" % e, file=sys.stderr)
        return 2
    print("wrote %d proposal(s) to %s" % (len(ids), args.out))
    for name in ids:
        print("  " + name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
