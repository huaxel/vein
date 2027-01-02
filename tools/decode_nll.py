#!/usr/bin/env python3
"""Paired decode-path quality comparison for blood-host `decode-nll` dumps.

`decode-nll` scores one position per decode step: it prefills N tokens, then
teacher-forces K known tokens through the single-row decode path and writes

  PREFIX.nll.txt         `pos nll target top1` for every position (K lines)
  PREFIX.p<pos>.f32      one row, every `stride`th position: `vocab` float32
                         values, then the 8-byte FNV-1a checksum that
                         `gk_write_device_segments` appends (verified here)
  PREFIX.manifest.json   n, k, stride, vocab, positions, targets, dumps, env

Paired NLL over many decode positions is the measurement that can settle a
quality question. Adjacent decode positions share a KV/recurrent state and a
document, so their NLL changes are correlated: a per-position standard error
treats ~thousands of dependent numbers as independent and understates the
uncertainty. This tool therefore reports a **block-based** standard error: the
positions are cut into consecutive blocks of `--block` and the mean of each
block is one observation.

Because near-lossless rounding already gives a mean KL of about 0.009 on this
model (docs/roofline.md, "KV quantization and the KL noise floor"), mean KL is
*reported*, not gated. The gate is the paired NLL change's upper confidence
bound against an explicitly supplied ceiling, plus top-1 agreement. That
ceiling (`--max-nll-delta`, required) is a chosen tolerance, not a measured
floor: the recorded arms span +0.026 NLL for 4-bit K/V and +0.378 for 2-bit, so
a loose ceiling such as 0.05 admits clear degradation.

  python3 tools/decode_nll.py pair --ref OUT/base --cand OUT/q4mask3 \
    --max-nll-delta 0.01
  python3 tools/decode_nll.py pair --ref OUT/base --cand OUT/base2 --block 64 \
    --max-nll-delta 0

Exit codes: 0 every gate check passed, 1 a gate check failed, 2 invalid input.
"""

import argparse
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nll_gate  # noqa: E402  (same directory, shared scoring primitives)

DEFAULT_BLOCK = 32
DEFAULT_CONFIDENCE = 0.95
DEFAULT_MIN_TOP1 = nll_gate.DEFAULT_MIN_TOP1
# There is deliberately no default NLL ceiling. It is a **chosen tolerance**,
# not a measured floor: the numbers this doc has are a 4-bit K/V grid at
# +0.026 NLL and a 2-bit grid at +0.378 (docs/roofline.md), so any ceiling
# loose enough to look safe (0.05) also passes clear degradation, and any
# ceiling tight enough to be useful has to be argued for. Callers pass one and
# say why; tools/rf09_decode_nll.sh presets 0.01 and documents it as a
# judgement.


class RunError(ValueError):
    """Invalid or inconsistent decode-nll output."""


def _manifest_path(prefix):
    return prefix + '.manifest.json'


def _sibling(prefix, name):
    """A file the manifest names, relative either to CWD or to the prefix."""
    if os.path.isabs(name):
        return name
    if os.path.isfile(name):
        return name
    alt = os.path.join(os.path.dirname(prefix), os.path.basename(name))
    return alt if os.path.isfile(alt) else name


def load_manifest(prefix):
    path = _manifest_path(prefix)
    if not os.path.isfile(path):
        raise RunError(
            f'{path}: missing (decode-nll writes PREFIX.manifest.json '
            f'beside PREFIX.nll.txt; pass the prefix without extension)')
    with open(path) as f:
        try:
            manifest = json.load(f)
        except json.JSONDecodeError as exc:
            raise RunError(f'{path}: {exc}')
    for key in ('n', 'k', 'stride', 'vocab', 'positions', 'targets',
                'kl_positions', 'kl_dumps', 'nll_file'):
        if key not in manifest:
            raise RunError(f'{path}: missing {key!r}')
    if not (len(manifest['positions']) == len(manifest['targets'])
            == manifest['k']):
        raise RunError(f'{path}: positions/targets do not match k')
    if len(manifest['kl_positions']) != len(manifest['kl_dumps']):
        raise RunError(f'{path}: kl_positions and kl_dumps differ in length')
    return manifest


def load_positions(prefix, manifest):
    """`[(pos, nll, target, top1)]` from PREFIX.nll.txt, in file order."""
    path = _sibling(prefix, manifest['nll_file'])
    if not os.path.isfile(path):
        raise RunError(f'{path}: missing nll file')
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) != 4:
                raise RunError(
                    f'{path}:{lineno}: expected "pos nll target top1", '
                    f'got {line!r}')
            pos, nll, target, top1 = parts
            value = float(nll)
            if not math.isfinite(value):
                raise RunError(f'{path}:{lineno}: non-finite nll')
            rows.append((int(pos), value, int(target), int(top1)))
    if len(rows) != manifest['k']:
        raise RunError(
            f'{path}: {len(rows)} positions for k={manifest["k"]}')
    for i, (pos, _, target, _) in enumerate(rows):
        if pos != manifest['positions'][i]:
            raise RunError(
                f'{path}: position {i} is {pos}, manifest says '
                f'{manifest["positions"][i]}')
        if target != manifest['targets'][i]:
            raise RunError(
                f'{path}: position {pos} scores target {target}, manifest '
                f'says {manifest["targets"][i]}')
    return rows


def fnv1a64(data):
    """FNV-1a 64, the checksum gk_write_device_segments appends to a dump."""
    h = 0xcbf29ce484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return h


def read_dump(path, vocab):
    """One logits row: `vocab` float32 values, then their 8-byte checksum."""
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) != vocab * 4 + 8:
        raise RunError(f'{path}: {len(data)} bytes, want {vocab * 4 + 8} '
                       f'({vocab} float32 values and an 8-byte checksum)')
    if fnv1a64(data[:-8]) != int.from_bytes(data[-8:], 'little'):
        raise RunError(f'{path}: checksum mismatch')
    row = struct.unpack(f'<{vocab}f', data[:-8])
    if not all(map(math.isfinite, row)):
        raise RunError(f'{path}: non-finite logit')
    return list(row)


def load_kl_rows(prefix, manifest):
    """Full-vocabulary rows for the stride positions."""
    rows = []
    for name in manifest['kl_dumps']:
        path = _sibling(prefix, name)
        if not os.path.isfile(path):
            raise RunError(f'{path}: missing logits dump')
        rows.append(read_dump(path, manifest['vocab']))
    return rows, manifest['vocab']


def block_means(values, block):
    if block < 1:
        raise RunError('--block must be positive')
    blocks = [values[i:i + block] for i in range(0, len(values), block)]
    return [sum(b) / len(b) for b in blocks]


def block_standard_error(values, block):
    """SE of the mean from consecutive blocks of `block` observations.

    With `len(values) <= block` there is a single block and the SE is
    undefined; that returns `(0.0, 1)` and `compare` refuses it.
    """
    means = block_means(values, block)
    n = len(means)
    if n < 2:
        return 0.0, n
    m = sum(means) / n
    variance = sum((x - m) ** 2 for x in means) / (n - 1)
    return math.sqrt(variance / n), n


def upper_confidence_bound(mean, se, confidence):
    if not 0.0 < confidence < 1.0:
        raise RunError('--confidence must be strictly between 0 and 1')
    z = _normal_quantile(confidence)
    return mean + z * se


def _normal_quantile(p):
    try:
        from statistics import NormalDist
        return NormalDist().inv_cdf(p)
    except ImportError:  # pragma: no cover - statistics is in stdlib >= 3.8
        raise RunError('statistics.NormalDist is unavailable')


def compare(ref_prefix, cand_prefix, max_nll_delta,
            block=DEFAULT_BLOCK, confidence=DEFAULT_CONFIDENCE,
            min_top1=DEFAULT_MIN_TOP1, max_kl=None):
    ref_manifest = load_manifest(ref_prefix)
    cand_manifest = load_manifest(cand_prefix)
    for key in ('n', 'k', 'stride', 'vocab'):
        if ref_manifest[key] != cand_manifest[key]:
            raise RunError(
                f'{key} differs: ref={ref_manifest[key]} '
                f'cand={cand_manifest[key]}')
    if ref_manifest['positions'] != cand_manifest['positions']:
        raise RunError('manifests score different positions')
    if ref_manifest['targets'] != cand_manifest['targets']:
        raise RunError(
            'manifests score different targets (runs used different tokens)')

    ref_rows = load_positions(ref_prefix, ref_manifest)
    cand_rows = load_positions(cand_prefix, cand_manifest)
    k = len(ref_rows)

    deltas = [c[1] - r[1] for r, c in zip(ref_rows, cand_rows)]
    delta_nll = sum(deltas) / k
    naive_se = nll_gate.sample_standard_error(deltas)
    delta_se, blocks = block_standard_error(deltas, block)
    if blocks < 2:
        raise RunError(
            f'--block {block} leaves one block for {k} positions, so there is '
            f'no standard error; use --block <= {k // 2}')
    ucb = upper_confidence_bound(delta_nll, delta_se, confidence)
    ref_mean = sum(r[1] for r in ref_rows) / k
    cand_mean = sum(c[1] for c in cand_rows) / k
    top1_matches = sum(1 for r, c in zip(ref_rows, cand_rows) if r[3] == c[3])
    top1_agreement = top1_matches / k
    target_top1 = sum(1 for r in ref_rows if r[3] == r[2]) / k

    ref_kl_rows, vocab = load_kl_rows(ref_prefix, ref_manifest)
    cand_kl_rows, cand_vocab = load_kl_rows(cand_prefix, cand_manifest)
    if vocab != cand_vocab:
        raise RunError(f'vocab differs: ref={vocab} cand={cand_vocab}')
    if len(ref_kl_rows) != len(cand_kl_rows):
        raise RunError('different number of KL positions')
    kls = []
    kl_top1_rule = 0
    for ref_row, cand_row in zip(ref_kl_rows, cand_kl_rows):
        kls.append(nll_gate.kl_divergence(ref_row, cand_row))
        if nll_gate.top_k_ids(ref_row, 1) == nll_gate.top_k_ids(cand_row, 1):
            kl_top1_rule += 1
    mean_kl = sum(kls) / len(kls) if kls else 0.0
    max_kl_value = max(kls) if kls else 0.0

    checks = [
        {
            'name': 'nll_ucb',
            'passed': ucb <= max_nll_delta,
            'value': ucb,
            'threshold': max_nll_delta,
            'op': '<=',
            'detail': (f'paired NLL change upper {100 * confidence:.1f}% '
                       f'bound ({blocks} blocks of {block}) against the '
                       f'chosen tolerance {max_nll_delta:+.3f}'),
        },
        {
            'name': 'top1_agreement',
            'passed': top1_agreement >= min_top1,
            'value': top1_agreement,
            'threshold': min_top1,
            'op': '>=',
            'detail': 'fraction of positions whose argmax token is unchanged',
        },
    ]
    if max_kl is not None:
        checks.append({
            'name': 'max_kl',
            'passed': max_kl_value <= max_kl,
            'value': max_kl_value,
            'threshold': max_kl,
            'op': '<=',
            'detail': 'maximum per-position KL over dumped stride positions',
        })

    return {
        'ref': ref_prefix,
        'cand': cand_prefix,
        'cmd': 'decode-nll',
        'n': ref_manifest['n'],
        'k': k,
        'stride': ref_manifest['stride'],
        'vocab': vocab,
        'blocks': blocks,
        'block_size': block,
        'confidence': confidence,
        'ref_env': ref_manifest.get('env'),
        'cand_env': cand_manifest.get('env'),
        'ref_mean_nll': ref_mean,
        'cand_mean_nll': cand_mean,
        'delta_nll': delta_nll,
        'delta_se': delta_se,
        'naive_se': naive_se,
        'delta_nll_ucb': ucb,
        'top1_matches': top1_matches,
        'top1_agreement': top1_agreement,
        'target_top1': target_top1,
        'kl_positions': len(kls),
        'mean_kl': mean_kl,
        'max_kl': max_kl_value,
        'kl_top1_agreement': (kl_top1_rule / len(kls)) if kls else 0.0,
        'kls': kls,
        'kl_positions_list': list(ref_manifest['kl_positions']),
        'deltas': deltas,
        'positions': [r[0] for r in ref_rows],
        'gate': {
            'passed': all(c['passed'] for c in checks),
            'checks': checks,
        },
    }


def format_summary(result, per_position=False):
    status = 'PASS' if result['gate']['passed'] else 'FAIL'
    lines = [
        f'decode-nll pair: {status}',
        f"ref : {result['ref']}  env {result['ref_env']}",
        f"cand: {result['cand']}  env {result['cand_env']}",
        (f"positions: {result['k']} decode steps after prefill of "
         f"{result['n']}  vocab: {result['vocab']}  "
         f"KL dumps: {result['kl_positions']} (stride {result['stride']})"),
        f"ref  NLL {result['ref_mean_nll']:.6f}  "
        f"cand NLL {result['cand_mean_nll']:.6f}",
        (f"NLL delta (cand-ref): {result['delta_nll']:+.6f}  block SE "
         f"{result['delta_se']:.6f} ({result['blocks']} blocks of "
         f"{result['block_size']}), naive per-position SE "
         f"{result['naive_se']:.6f}"),
        (f"NLL delta upper {100 * result['confidence']:.1f}% bound: "
         f"{result['delta_nll_ucb']:+.6f}"),
        (f"top-1 agreement: {100.0 * result['top1_agreement']:.2f}% "
         f"({result['top1_matches']}/{result['k']}); reference picks the "
         f"target itself at {100.0 * result['target_top1']:.2f}%"),
        (f"KL(ref||cand) over dumps: mean {result['mean_kl']:.6f}  "
         f"max {result['max_kl']:.6f}  "
         f"top-1 {100.0 * result['kl_top1_agreement']:.2f}% (reported, "
         f"not gated)"),
    ]
    for check in result['gate']['checks']:
        mark = 'PASS' if check['passed'] else 'FAIL'
        value = check['value']
        if check['name'] == 'top1_agreement':
            shown, limit = f'{100.0 * value:.2f}%', f'{100.0 * check["threshold"]:.2f}%'
        else:
            shown, limit = f'{value:+.6f}', f'{check["threshold"]:+.6f}'
        lines.append(
            f"  gate {check['name']}: {shown} {check['op']} {limit}  {mark}"
            f"  ({check['detail']})")
    if per_position:
        kl_by_pos = dict(zip(result['kl_positions_list'], result['kls']))
        lines.append('per-position:')
        for pos, delta in zip(result['positions'], result['deltas']):
            kl = kl_by_pos.get(pos)
            kl_text = '(no dump)' if kl is None else f'{kl:.6f}'
            lines.append(f'  pos {pos}: delta {delta:+.6f} kl {kl_text}')
    return '\n'.join(lines)


def build_parser():
    parser = argparse.ArgumentParser(
        description='Paired block-SE comparison of blood-host decode-nll dumps')
    sub = parser.add_subparsers(dest='command', required=True)
    pair = sub.add_parser(
        'pair', help='compare a reference and a candidate decode-nll prefix')
    pair.add_argument('--ref', required=True,
                      help='reference prefix (without .manifest.json)')
    pair.add_argument('--cand', required=True, help='candidate prefix')
    pair.add_argument('--block', type=int, default=DEFAULT_BLOCK,
                      help=f'consecutive positions per block '
                           f'(default {DEFAULT_BLOCK})')
    pair.add_argument('--confidence', type=float, default=DEFAULT_CONFIDENCE,
                      help=f'one-sided upper bound level '
                           f'(default {DEFAULT_CONFIDENCE})')
    pair.add_argument('--max-nll-delta', type=float, required=True,
                      help='REQUIRED ceiling for the NLL upper confidence '
                           'bound. No default: this is a chosen tolerance, not '
                           'a measured noise floor. 4-bit K/V measured +0.026 '
                           'NLL, so a looser ceiling than that cannot tell '
                           'degradation from noise')
    pair.add_argument('--min-top1', type=float, default=DEFAULT_MIN_TOP1,
                      help=f'minimum top-1 agreement '
                           f'(default {DEFAULT_MIN_TOP1})')
    pair.add_argument('--max-kl', type=float, default=None,
                      help='optional ceiling for the maximum per-position KL; '
                           'off by default because near-lossless rounding '
                           'already gives mean KL ~0.009')
    pair.add_argument('--json', action='store_true',
                      help='emit JSON instead of a text summary')
    pair.add_argument('--per-position', action='store_true')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = compare(
            args.ref, args.cand, args.max_nll_delta, block=args.block,
            confidence=args.confidence,
            min_top1=args.min_top1, max_kl=args.max_kl)
    except Exception as exc:  # exit 1 means "gate failed", so never crash with it
        print(f'decode_nll: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_summary(result, per_position=args.per_position))
    return 0 if result['gate']['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
