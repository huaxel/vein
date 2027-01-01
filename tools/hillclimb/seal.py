"""Generate and audit the sealed holdout contract.

The search agent must never see the holdout shapes or the verify key, so this
module owns the three places that could hand them over:

  * generation - shapes drawn from `secrets` for the op of a public contract,
    written outside any git checkout with mode 0600 in a 0700 directory;
  * admission - the checks `tools/hillclimb/run.py` applies before it scores
    anything against a `--sealed` file;
  * the digest that ties scores to one sealed contract, which is a keyed MAC so
    a reader of the report cannot confirm a guessed shape list.

Sizes follow `harness/src/bench.cpp`: a shape is timed with three arms over
48 rounds and up to five sessions (720 dispatches) plus one oracle reference
per ring slot, and the cache-cold ring is sized from `(a + b + out) * 4` bytes
per slot capped at 16 slots. The generated shapes sit at the scale of the
tuning shapes: one `verify --bench --reps 64` run with two generated GEMM
shapes took 2.2 s of wall time on this host, compilation included.
"""

import argparse
import hashlib
import hmac
import json
import os
import secrets
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Per-shape work budgets. 4M MACs for GEMM is about the 128^3 tuning shape; a
# transposed or 1-D shape stays at or below 1 MiB of elements.
GEMM_MAX_MACS = 4 * 1024 * 1024
TRANSPOSE_MAX_ELEMS = 1 << 20
VECTOR_MAX_ELEMS = 1 << 20

# Key strength: a placeholder is rejected by the admission check below.
PLACEHOLDER_MARKERS = ("example", "placeholder", "replace", "changeme",
                       "change-me", "dummy", "sample", "insecure", "todo",
                       "not-a-real", "test-key", "xxx")
MIN_KEY_CHARS = 32
MIN_KEY_SYMBOLS = 12

# The digest names its own construction so a report reader knows it is keyed.
DIGEST_PREFIX = "hmac-sha256:"
DIGEST_HEX = 32   # 128 bits of a keyed MAC: no offline guess can be confirmed


class SealError(RuntimeError):
    """A refusal that must reach the operator without echoing any shape."""


def primes(low, high):
    """Primes in [low, high] inclusive."""
    if high < 2 or low > high:
        return []
    sieve = bytearray([1]) * (high + 1)
    sieve[0:2] = b"\x00\x00"
    for n in range(2, int(high ** 0.5) + 1):
        if sieve[n]:
            sieve[n * n::n] = bytearray(len(range(n * n, high + 1, n)))
    return [n for n in range(max(low, 2), high + 1) if sieve[n]]


# Prime pools for each op. Every dimension is prime, so it is also odd, and no
# sealed shape can be confused with a power-of-two tuning shape.
GEMM_SQUARE = primes(17, 127)
GEMM_SKINNY_M = primes(3, 17)
GEMM_SKINNY_N = primes(257, 1021)
GEMM_SKINNY_K = primes(97, 509)
TRANSPOSE = primes(97, 1021)
VECTOR = primes(4099, 262147)


def _pick(pool):
    return secrets.choice(pool)


def _dims_for(op):
    """One random candidate shape, before the budget and tuning checks."""
    if op == "gemm":
        if secrets.randbelow(2):
            return [_pick(GEMM_SQUARE), _pick(GEMM_SQUARE), _pick(GEMM_SQUARE)]
        return [_pick(GEMM_SKINNY_M), _pick(GEMM_SKINNY_N), _pick(GEMM_SKINNY_K)]
    if op == "transpose":
        return [_pick(TRANSPOSE), _pick(TRANSPOSE)]
    if op in ("exp", "rmsnorm"):
        return [_pick(VECTOR)]
    raise SealError("no sealed shapes for op '%s'" % op)


def within_budget(op, dims):
    """True when one timed pass of this shape stays cheap (see bench.cpp)."""
    if op == "gemm":
        return dims[0] * dims[1] * dims[2] <= GEMM_MAX_MACS
    if op == "transpose":
        return dims[0] * dims[1] <= TRANSPOSE_MAX_ELEMS
    if op in ("exp", "rmsnorm"):
        return dims[0] <= VECTOR_MAX_ELEMS
    return False


def matches_tuning(dims, tuning):
    """True when this shape is a tuning shape, in any axis order."""
    return any(sorted(dims) == sorted(t) for t in tuning)


def generate_shapes(op, tuning, count=2, tries=256, usable=None):
    """Holdout shapes for `op` that no tuning shape repeats.

    `usable(dims)` can veto a shape, for example one too noisy to time.
    """
    tuning = [list(t) for t in (tuning or [])]
    out = []
    for _ in range(count):
        for _attempt in range(tries):
            dims = _dims_for(op)
            if not all(d > 1 for d in dims):
                continue
            if not within_budget(op, dims):
                continue
            if matches_tuning(dims, tuning) or any(sorted(dims) == sorted(s)
                                                   for s in out):
                continue
            if usable is not None and not usable(dims):
                continue
            out.append(dims)
            break
        else:
            raise SealError("could not draw a %s shape outside the tuning set" % op)
    return out


def is_placeholder_key(key):
    """True for a committed example key, an empty key, or a weak key."""
    if not isinstance(key, str):
        return True
    text = key.strip()
    if not text:
        return True
    low = text.lower()
    if any(marker in low for marker in PLACEHOLDER_MARKERS):
        return True
    if len(text) < MIN_KEY_CHARS:
        return True
    return len(set(text)) < MIN_KEY_SYMBOLS


def git_root(path):
    """The checkout (.git entry) above `path`, or None."""
    here = os.path.realpath(path)
    if not os.path.isdir(here):
        here = os.path.dirname(here)
    while True:
        if os.path.exists(os.path.join(here, ".git")):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            return None
        here = parent


def _open_to_others(mode):
    """True when group or others can read, write, or traverse."""
    return bool(mode & 0o077)


def load_document(path):
    with open(path, "rb") as f:
        doc = json.load(f)
    if not isinstance(doc, dict):
        raise SealError("%s: sealed contract must be a JSON object" % path)
    return doc


def sealed_digest(doc):
    """Keyed digest of the holdout policy, stable for one sealed contract.

    The key is the sealed contract's own `keys.verify_key`, which never leaves
    the file. Without that key a reader cannot compute the MAC for a guessed
    shape list, so the digest in the report and in archive entries cannot
    confirm a guess; it only tells two reports apart.
    """
    key = ((doc.get("keys") or {}).get("verify_key") or "")
    if not key:
        raise SealError("sealed contract has no keys.verify_key")
    message = json.dumps({"holdout": doc.get("holdout"),
                          "jitter_shapes": doc.get("jitter_shapes", True)},
                         sort_keys=True, separators=(",", ":"))
    mac = hmac.new(key.encode("utf-8"), message.encode("utf-8"),
                   hashlib.sha256).hexdigest()
    return DIGEST_PREFIX + mac[:DIGEST_HEX]


def used_path(sealed_path):
    """Where the record of a used sealed contract lives: beside the contract."""
    return os.path.realpath(sealed_path) + ".used.json"


def read_used(sealed_path):
    """The previous use record for this contract, or None."""
    path = used_path(sealed_path)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return json.load(f)


def write_used(sealed_path, record):
    """Record that the contract has been used, next to it, mode 0600."""
    path = used_path(sealed_path)
    parent = os.path.dirname(path) or "."
    st = os.stat(parent)
    if st.st_mode & 0o077:
        raise SealError("directory %s is reachable by group or others; the use "
                        "record must sit in a private directory" % parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        os.fchmod(f.fileno(), 0o600)
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    return path

def digest_path(path):
    """Keyed digest of the sealed contract at `path`, shapes not handed back."""
    return sealed_digest(load_document(os.path.realpath(path)))


def timing_check(contract, contract_path, baseline, verifier, work, timeout=900):
    """A `usable` filter: can the baseline be timed against itself on a shape?

    Some shapes are too noisy on a given machine to support any speed claim. They
    are dropped here, using only the baseline, before the contract has met a
    candidate. Work files hold sealed shapes, so `work` must be private.
    """
    import final  # final imports this module
    args = argparse.Namespace(contract=contract_path, baseline=baseline,
                              verifier=verifier, timeout=timeout)
    try:
        flags = final.prepare_baseline(args, contract, work)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        raise SealError("cannot use the baseline: %s" % e)
    probe = os.path.join(work, "probe.json")

    def usable(dims):
        doc = dict(contract, shapes=dict(contract.get("shapes") or {},
                                         tuning=[dims]))
        with open(probe, "w") as f:
            json.dump(doc, f)
        # Twice, so a shape near the noise limit is dropped as well.
        for _ in range(2):
            try:
                p = subprocess.run(
                    [verifier, "verify", "--contract", probe, "--source", baseline,
                     "--bench", "--reps", "64"] + flags,
                    capture_output=True, text=True, timeout=timeout)
                report = json.loads(p.stdout)
            except (OSError, ValueError, subprocess.SubprocessError):
                raise SealError("the verifier failed while timing the baseline")
            if not final.is_correct(report):
                raise SealError("the baseline failed verification on a drawn shape")
            if (report.get("timing") or {}).get("status") == "NOISY":
                return False
        return True

    return usable


def build(contract, count=2, usable=None):
    """A complete sealed contract for one public contract."""
    op = contract.get("op", "")
    if op not in ("gemm", "transpose", "exp", "rmsnorm"):
        raise SealError("unsupported op '%s'" % op)
    tuning = (contract.get("shapes") or {}).get("tuning") or []
    return {
        "holdout": generate_shapes(op, tuning, count, usable=usable),
        "jitter_shapes": True,
        "keys": {"verify_key": secrets.token_hex(32)},
    }


def write_document(doc, path):
    """Write `doc` to a fresh file, mode 0600, in a 0700 directory."""
    real = os.path.realpath(path)
    parent = os.path.dirname(real) or "."
    repo = git_root(parent)
    if repo is not None:
        raise SealError("refusing to write a sealed contract inside the git "
                        "checkout at %s; a commit would publish the holdout" % repo)
    if os.path.lexists(real):
        raise SealError("refusing to overwrite existing file %s" % real)
    if os.path.isdir(real):
        raise SealError("%s is a directory" % real)
    if not os.path.isdir(parent):
        os.makedirs(parent, mode=0o700)
        os.chmod(parent, 0o700)
    elif _open_to_others(os.stat(parent).st_mode & 0o777):
        raise SealError("directory %s is reachable by group or others; use a "
                        "0700 directory for the sealed contract" % parent)
    try:
        fd = os.open(real, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SealError("refusing to overwrite existing file %s" % real)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
            f.write("\n")
        st = os.stat(real)
        if st.st_mode & 0o777 != 0o600:
            raise SealError("could not set mode 0600 on %s" % real)
    except BaseException:
        if os.path.exists(real):
            os.unlink(real)
        raise
    return real


def audit(path):
    """Admission check for a sealed contract. Returns (problems, doc).

    Symlinks are resolved before anything else is inspected. Problems are
    messages for the operator; they never contain a dimension or the key.
    """
    problems = []
    real = os.path.realpath(path)
    if not os.path.exists(real):
        return ["sealed contract not found: %s" % path], None
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode):
        return ["sealed contract is not a regular file: %s" % path], None
    try:
        doc = load_document(real)
    except (OSError, ValueError, SealError) as e:
        return ["cannot read sealed contract %s: %s" % (path, e)], None
    if "verify_key" not in (doc.get("keys") or {}):
        return ["sealed contract has no keys.verify_key"], doc
    holdout = doc.get("holdout")
    if not isinstance(holdout, list) or not holdout:
        problems.append("sealed contract has no holdout shapes")

    placeholder = is_placeholder_key(doc["keys"]["verify_key"])
    where = git_root(real)
    if where is not None:
        problems.append("sealed contract %s is inside the git checkout at %s; "
                        "keep it outside every checkout" % (real, where))
    if _open_to_others(st.st_mode & 0o777):
        problems.append("sealed contract %s is accessible by group or others; "
                        "it must be mode 0600 in a 0700 directory" % real)
    if placeholder:
        problems.append("sealed contract %s still has a placeholder verify key; "
                        "generate one with tools/hillclimb/seal.py" % real)
    return problems, doc


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="generate a sealed holdout contract for a public one")
    ap.add_argument("--contract", required=True,
                    help="public contract the sealed contract belongs to")
    ap.add_argument("--out", required=True,
                    help="file to create; must be outside every git checkout")
    ap.add_argument("--shapes", type=int, default=2,
                    help="number of holdout shapes (default 2)")
    ap.add_argument("--baseline",
                    help="kernel source; draw only shapes it can be timed on")
    ap.add_argument("--verifier", default=os.path.join(
        HERE, "..", "..", "harness", "bin", "vein-verify"))
    args = ap.parse_args(argv)

    try:
        with open(args.contract, "rb") as f:
            contract = json.load(f)
        if not isinstance(contract, dict):
            raise SealError("public contract must be a JSON object")
        if args.baseline:
            # mkdtemp is 0700, and the directory goes away with its shapes.
            with tempfile.TemporaryDirectory(prefix="vein-seal.") as work:
                doc = build(contract, args.shapes, timing_check(
                    contract, args.contract, args.baseline, args.verifier, work))
        else:
            doc = build(contract, args.shapes)
    except (OSError, ValueError) as e:
        print("cannot read public contract: %s" % e, file=sys.stderr)
        return 2
    except SealError as e:
        print(str(e), file=sys.stderr)
        return 2

    try:
        path = write_document(doc, args.out)
    except (OSError, SealError) as e:
        print(str(e), file=sys.stderr)
        return 2
    # The path and the keyed digest are safe to print; the shapes and the key
    # are not, and never are.
    print("sealed contract: %s" % path)
    print("sealed digest: %s" % sealed_digest(doc))
    print("holdout shapes: %d" % len(doc["holdout"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
