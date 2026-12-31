#!/usr/bin/env python3
"""Multi-position NLL/PPL and top-1/top-10 agreement gate (stdlib only).

Evaluates a reference and a candidate logits dump over the same target tokens
and reports per-position mean NLL, perplexity, standard error, paired NLL
delta +/- paired SE, KL divergence, and top-1/top-10 agreement.

Two input styles are supported:

1. Pre-dumped raw little-endian float32 logits:

     python3 tools/nll_gate.py compare \
       --ref-logits ref.f32 --cand-logits cand.f32 \
       --ids prompt.u32 --positions 128,511

   Each row is ``vocab`` float32 values.  A dump with multiple rows is split
   across the requested positions; ``--vocab`` can be given explicitly (it is
   otherwise inferred when the float count divides by the target count).

2. Runner-produced dump directories (from ``run`` below), which call vein's
   existing ``qwen logits`` / ``gemma4 logits`` CLI once per position:

     python3 tools/nll_gate.py run --engine qwen --vein ./vein \
       --model MODEL.gguf --ids prompt.u32 --positions 128,511 \
       --out-dir /tmp/ref-dumps
     python3 tools/nll_gate.py run --engine qwen --vein ./vein \
       --model MODEL.gguf --ids prompt.u32 --positions 128,511 \
       --out-dir /tmp/cand-dumps
     python3 tools/nll_gate.py compare \
       --ref-dir /tmp/ref-dumps --cand-dir /tmp/cand-dumps

A position ``p`` means "consume the first ``p`` token ids and predict token
id ``p``"; valid positions are ``1 <= p < len(ids)``.  The compare command
exits 0 when every gate check passes, 1 on a gate failure, and 2 on invalid
input or runner failure.
"""

import argparse
import array
import heapq
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

DEFAULT_MAX_NLL_DELTA = 0.01
DEFAULT_MAX_KL = 0.01
DEFAULT_MIN_TOP1 = 0.90
DEFAULT_MIN_TOP10 = 0.90
DEFAULT_TOP_K = 10
DEFAULT_SHADERS = {
    'qwen': 'shaders/mac/qwen.metal',
    'gemma4': 'shaders/mac/gemma4.metal',
}


def read_u32_ids(path):
    """Read a little-endian uint32 token-id file."""
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) % 4 != 0:
        raise ValueError(f'{path}: size {len(data)} is not a multiple of 4')
    return list(struct.unpack(f'<{len(data) // 4}I', data))


def write_u32_ids(path, ids):
    with open(path, 'wb') as f:
        f.write(struct.pack(f'<{len(ids)}I', *ids))


def read_logits_file(path, vocab=None, expected_rows=None):
    """Read raw little-endian float32 logits as rows of ``vocab`` floats.

    Returns ``(rows, vocab)``.  If ``vocab`` is None it is inferred from
    ``expected_rows`` when possible, otherwise the file is treated as one row.
    """
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) == 0:
        raise ValueError(f'{path}: empty logits file')
    if len(data) % 4 != 0:
        raise ValueError(f'{path}: size {len(data)} is not a multiple of 4')
    n = len(data) // 4
    if vocab is None:
        if expected_rows and n % expected_rows == 0:
            vocab = n // expected_rows
        else:
            vocab = n
    if vocab <= 0 or n % vocab != 0:
        raise ValueError(
            f'{path}: {n} float32 values do not form rows of vocab={vocab}')
    if expected_rows is not None and n // vocab != expected_rows:
        raise ValueError(
            f'{path}: expected {expected_rows} rows of vocab={vocab}, '
            f'got {n // vocab} rows ({n} floats)')
    values = array.array('f')
    values.frombytes(data)
    if sys.byteorder != 'little':
        values.byteswap()
    rows = []
    for r in range(n // vocab):
        row = values[r * vocab:(r + 1) * vocab].tolist()
        if not all(math.isfinite(x) for x in row):
            raise ValueError(f'{path}: non-finite logit in row {r}')
        rows.append(row)
    return rows, vocab


def log_softmax(row):
    """Numerically stable natural-log softmax for a logit row."""
    if not row:
        raise ValueError('empty logit row')
    m = max(row)
    if not math.isfinite(m):
        raise ValueError('non-finite logit')
    total = 0.0
    for x in row:
        total += math.exp(x - m)
    lse = m + math.log(total)
    return [x - lse for x in row]


def nll_for_row(row, target):
    """Negative log-likelihood of ``target`` under softmax(row)."""
    if not isinstance(target, int) or target < 0 or target >= len(row):
        raise ValueError(f'target {target!r} out of range for vocab {len(row)}')
    if not row:
        raise ValueError('empty logit row')
    m = max(row)
    if not math.isfinite(m):
        raise ValueError('non-finite logit')
    total = 0.0
    for x in row:
        total += math.exp(x - m)
    lse = m + math.log(total)
    return lse - row[target]


def top_k_ids(row, k):
    """Deterministic top-k token ids: higher logit first, lower id on ties."""
    if k <= 0:
        raise ValueError('k must be positive')
    k = min(k, len(row))
    return heapq.nsmallest(k, range(len(row)), key=lambda i: (-row[i], i))


def mean(values):
    if not values:
        raise ValueError('mean of empty sequence')
    return sum(values) / len(values)


def sample_standard_error(values):
    """Standard error of the mean using the sample (n-1) standard deviation."""
    n = len(values)
    if n == 0:
        raise ValueError('standard error of empty sequence')
    if n == 1:
        return 0.0
    m = mean(values)
    variance = sum((x - m) ** 2 for x in values) / (n - 1)
    return math.sqrt(variance / n)


def score_rows(rows, targets):
    """Per-position NLL, mean NLL, perplexity, and SE for one logits side."""
    if len(rows) != len(targets):
        raise ValueError(
            f'{len(rows)} logit rows do not match {len(targets)} targets')
    if not rows:
        raise ValueError('no positions to score')
    nlls = [nll_for_row(row, target) for row, target in zip(rows, targets)]
    mean_nll = mean(nlls)
    return {
        'nlls': nlls,
        'mean_nll': mean_nll,
        'ppl': math.exp(mean_nll),
        'se': sample_standard_error(nlls),
    }


def kl_divergence(ref_row, cand_row):
    """KL(ref || cand) between softmax distributions in nats."""
    if len(ref_row) != len(cand_row):
        raise ValueError(
            f'vocab mismatch: ref={len(ref_row)} cand={len(cand_row)}')
    if not ref_row:
        raise ValueError('empty logit row')
    log_p = log_softmax(ref_row)
    log_q = log_softmax(cand_row)
    total = 0.0
    for lp, lq in zip(log_p, log_q):
        total += math.exp(lp) * (lp - lq)
    # Floating-point roundoff can make an identical distribution slightly < 0.
    return max(0.0, total)


def apply_gate(result, max_nll_delta=DEFAULT_MAX_NLL_DELTA,
               max_kl=DEFAULT_MAX_KL, min_top1=DEFAULT_MIN_TOP1,
               min_top10=DEFAULT_MIN_TOP10):
    checks = [
        {
            'name': 'nll_delta',
            'passed': result['delta_nll'] <= max_nll_delta,
            'value': result['delta_nll'],
            'threshold': max_nll_delta,
            'op': '<=',
            'detail': 'candidate mean NLL minus reference mean NLL',
        },
        {
            'name': 'top1_agreement',
            'passed': result['top1_agreement'] >= min_top1,
            'value': result['top1_agreement'],
            'threshold': min_top1,
            'op': '>=',
            'detail': 'fraction of positions with identical top-1 token',
        },
        {
            'name': 'top10_overlap',
            'passed': result['top10_overlap'] >= min_top10,
            'value': result['top10_overlap'],
            'threshold': min_top10,
            'op': '>=',
            'detail': 'mean fraction of reference top-10 present in candidate top-10',
        },
        {
            'name': 'max_kl',
            'passed': result['max_kl'] <= max_kl,
            'value': result['max_kl'],
            'threshold': max_kl,
            'op': '<=',
            'detail': 'maximum per-position KL(reference || candidate)',
        },
    ]
    result['gate'] = {
        'passed': all(c['passed'] for c in checks),
        'checks': checks,
    }
    return result


def compare_logits(ref_rows, cand_rows, targets,
                   top_k=DEFAULT_TOP_K,
                   max_nll_delta=DEFAULT_MAX_NLL_DELTA,
                   max_kl=DEFAULT_MAX_KL,
                   min_top1=DEFAULT_MIN_TOP1,
                   min_top10=DEFAULT_MIN_TOP10,
                   labels=None):
    """Compare paired reference and candidate rows over ``targets``."""
    if len(ref_rows) != len(cand_rows):
        raise ValueError(
            f'ref has {len(ref_rows)} rows but cand has {len(cand_rows)}')
    if len(ref_rows) != len(targets):
        raise ValueError(
            f'{len(ref_rows)} rows do not match {len(targets)} targets')
    if not ref_rows:
        raise ValueError('no positions to compare')
    vocab = len(ref_rows[0])
    for side, rows in (('ref', ref_rows), ('cand', cand_rows)):
        for i, row in enumerate(rows):
            if len(row) != vocab:
                raise ValueError(
                    f'{side} row {i} has vocab {len(row)}, expected {vocab}')
    ref_score = score_rows(ref_rows, targets)
    cand_score = score_rows(cand_rows, targets)

    deltas = [c - r for c, r in zip(cand_score['nlls'], ref_score['nlls'])]
    delta_nll = mean(deltas)
    delta_se = sample_standard_error(deltas)

    k = min(top_k, vocab)
    kls = []
    top1_matches = 0
    top10_overlaps = []
    top10_exact = 0
    ref_top_rows = []
    cand_top_rows = []
    for ref_row, cand_row in zip(ref_rows, cand_rows):
        kls.append(kl_divergence(ref_row, cand_row))
        ref_top = top_k_ids(ref_row, k)
        cand_top = top_k_ids(cand_row, k)
        ref_top_rows.append(ref_top)
        cand_top_rows.append(cand_top)
        if ref_top[0] == cand_top[0]:
            top1_matches += 1
        overlap = len(set(ref_top) & set(cand_top))
        top10_overlaps.append(overlap / k)
        if set(ref_top) == set(cand_top):
            top10_exact += 1

    n = len(targets)
    result = {
        'positions': n,
        'vocab': vocab,
        'top_k': k,
        'targets': list(targets),
        'labels': list(labels) if labels is not None else None,
        'ref': {
            'mean_nll': ref_score['mean_nll'],
            'ppl': ref_score['ppl'],
            'se': ref_score['se'],
            'nlls': ref_score['nlls'],
        },
        'cand': {
            'mean_nll': cand_score['mean_nll'],
            'ppl': cand_score['ppl'],
            'se': cand_score['se'],
            'nlls': cand_score['nlls'],
        },
        'delta_nll': delta_nll,
        'delta_se': delta_se,
        'delta_nlls': deltas,
        'top1_matches': top1_matches,
        'top1_agreement': top1_matches / n,
        'top10_overlap': mean(top10_overlaps),
        'top10_overlaps': top10_overlaps,
        'top10_exact_matches': top10_exact,
        'top10_exact_agreement': top10_exact / n,
        'max_kl': max(kls),
        'mean_kl': mean(kls),
        'kls': kls,
        'ref_top_ids': ref_top_rows,
        'cand_top_ids': cand_top_rows,
    }
    return apply_gate(result, max_nll_delta=max_nll_delta, max_kl=max_kl,
                      min_top1=min_top1, min_top10=min_top10)


def format_summary(result, per_position=False):
    """Human-readable gate summary."""
    status = 'PASS' if result['gate']['passed'] else 'FAIL'
    lines = [
        f'NLL gate: {status}',
        f"positions: {result['positions']}  vocab: {result['vocab']}  "
        f"top_k: {result['top_k']}",
        f"ref : NLL {result['ref']['mean_nll']:.6f}  "
        f"PPL {result['ref']['ppl']:.4f}  SE {result['ref']['se']:.6f}",
        f"cand: NLL {result['cand']['mean_nll']:.6f}  "
        f"PPL {result['cand']['ppl']:.4f}  SE {result['cand']['se']:.6f}",
        f"NLL delta (cand-ref): {result['delta_nll']:+.6f} +/- "
        f"{result['delta_se']:.6f} (paired SE)",
        f"top-1 agreement: {100.0 * result['top1_agreement']:.2f}% "
        f"({result['top1_matches']}/{result['positions']})",
        f"top-10 overlap: {100.0 * result['top10_overlap']:.2f}%  "
        f"(exact set agreement "
        f"{100.0 * result['top10_exact_agreement']:.2f}%, "
        f"{result['top10_exact_matches']}/{result['positions']})",
        f"max KL(ref||cand): {result['max_kl']:.6f}  "
        f"mean KL: {result['mean_kl']:.6f}",
    ]
    for check in result['gate']['checks']:
        mark = 'PASS' if check['passed'] else 'FAIL'
        value = check['value']
        threshold = check['threshold']
        if check['name'].endswith('agreement') or check['name'] == 'top10_overlap':
            shown = f'{100.0 * value:.2f}%'
            limit = f'{100.0 * threshold:.2f}%'
        else:
            shown = f'{value:+.6f}' if check['name'] == 'nll_delta' else f'{value:.6f}'
            limit = f'{threshold:.6f}'
        lines.append(
            f"  gate {check['name']}: {shown} {check['op']} {limit}  {mark}")
    if per_position and result.get('labels') is not None:
        lines.append('per-position:')
        for label, target, rnll, cnll, delta, kl, rt, ct in zip(
                result['labels'], result['targets'], result['ref']['nlls'],
                result['cand']['nlls'], result['delta_nlls'], result['kls'],
                result['ref_top_ids'], result['cand_top_ids']):
            lines.append(
                f'  {label}: target={target} ref_nll={rnll:.6f} '
                f'cand_nll={cnll:.6f} delta={delta:+.6f} kl={kl:.6f} '
                f'ref_top1={rt[0]} cand_top1={ct[0]}')
    return '\n'.join(lines)


def positions_from_ids(ids, positions):
    """Return targets for positions p (prefix length p predicts ids[p])."""
    if not positions:
        raise ValueError('no positions supplied')
    targets = []
    seen = set()
    for p in positions:
        if p in seen:
            raise ValueError(f'duplicate position {p}')
        seen.add(p)
        if p < 1 or p >= len(ids):
            raise ValueError(
                f'position {p} out of range for {len(ids)} ids '
                f'(valid: 1..{len(ids) - 1})')
        targets.append(ids[p])
    return targets


def parse_positions(text):
    if text is None:
        return None
    parts = [p.strip() for p in text.split(',') if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError('empty positions list')
    try:
        return [int(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'invalid position list {text!r}; expected comma-separated integers')


def load_manifest_dir(directory):
    path = os.path.join(directory, 'manifest.json')
    if not os.path.isfile(path):
        raise ValueError(f'{directory}: missing manifest.json')
    with open(path) as f:
        manifest = json.load(f)
    for key in ('positions', 'targets', 'dumps'):
        if key not in manifest:
            raise ValueError(f'{path}: missing {key!r}')
    positions = manifest['positions']
    targets = manifest['targets']
    dumps = manifest['dumps']
    if not (len(positions) == len(targets) == len(dumps)):
        raise ValueError(
            f'{path}: positions/targets/dumps lengths differ')
    if not positions:
        raise ValueError(f'{path}: no positions')
    vocab = manifest.get('vocab')
    rows = []
    seen_vocab = None
    for name in dumps:
        dump_path = name if os.path.isabs(name) else os.path.join(directory, name)
        file_rows, file_vocab = read_logits_file(dump_path, vocab=vocab)
        if seen_vocab is None:
            seen_vocab = file_vocab
        elif file_vocab != seen_vocab:
            raise ValueError(
                f'{dump_path}: vocab {file_vocab} differs from {seen_vocab}')
        if vocab is not None and file_vocab != vocab:
            raise ValueError(
                f'{dump_path}: vocab {file_vocab} differs from manifest {vocab}')
        rows.extend(file_rows)
    if len(rows) != len(positions):
        raise ValueError(
            f'{path}: {len(rows)} logit rows for {len(positions)} positions')
    labels = [f'pos_{p}' for p in positions]
    return rows, targets, seen_vocab, labels, manifest


def run_logits_dump(engine, vein, model, ids, positions, out_dir,
                    shader=None, max_ctx=1024, ids_path=None):
    """Run vein's logits CLI once per position and write a manifest."""
    if engine not in DEFAULT_SHADERS:
        raise ValueError(f'unsupported engine {engine!r}')
    if not ids:
        raise ValueError('empty token-id sequence')
    targets = positions_from_ids(ids, positions)
    shader = shader or DEFAULT_SHADERS[engine]
    os.makedirs(out_dir, exist_ok=True)
    dumps = []
    vocab = None
    for p, target in zip(positions, targets):
        prefix = ids[:p]
        fd, prefix_path = tempfile.mkstemp(
            prefix=f'.ids_pos_{p}_', suffix='.u32', dir=out_dir)
        os.close(fd)
        dump_name = f'logits_pos_{p}.f32'
        dump_path = os.path.join(out_dir, dump_name)
        try:
            write_u32_ids(prefix_path, prefix)
            cmd = [vein, engine, 'logits', model, prefix_path, dump_path,
                   shader, str(max_ctx)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f'{" ".join(cmd)} failed with exit {proc.returncode}: '
                    f'{proc.stderr.strip() or proc.stdout.strip()}')
        finally:
            try:
                os.unlink(prefix_path)
            except OSError:
                pass
        rows, file_vocab = read_logits_file(dump_path, expected_rows=1)
        if vocab is None:
            vocab = file_vocab
        elif file_vocab != vocab:
            raise ValueError(
                f'{dump_path}: vocab {file_vocab} differs from {vocab}')
        dumps.append(dump_name)
    manifest = {
        'engine': engine,
        'model': model,
        'ids': os.path.abspath(ids_path) if ids_path else None,
        'positions': list(positions),
        'targets': targets,
        'vocab': vocab,
        'dumps': dumps,
        'shader': shader,
        'max_ctx': max_ctx,
    }
    return manifest


def build_parser():
    parser = argparse.ArgumentParser(
        description='Multi-position NLL/PPL and top-1/top-10 agreement gate')
    sub = parser.add_subparsers(dest='command', required=True)

    run = sub.add_parser(
        'run', help='generate per-position logits dumps via vein logits CLI')
    run.add_argument('--engine', choices=sorted(DEFAULT_SHADERS), required=True)
    run.add_argument('--vein', default=os.environ.get('VEIN_BIN', './vein'))
    run.add_argument('--model', required=True)
    run.add_argument('--ids', required=True,
                     help='uint32 token-id file')
    run.add_argument('--positions', type=parse_positions, required=True,
                     help='comma-separated target positions p (prefix len p predicts ids[p])')
    run.add_argument('--out-dir', required=True)
    run.add_argument('--shader', default=None)
    run.add_argument('--max-ctx', type=int, default=1024)

    compare = sub.add_parser(
        'compare', help='compare reference and candidate logits dumps')
    compare.add_argument('--ref-dir')
    compare.add_argument('--cand-dir')
    compare.add_argument('--ref-logits')
    compare.add_argument('--cand-logits')
    compare.add_argument('--targets',
                         help='uint32 target-token file for direct logits files')
    compare.add_argument('--ids',
                         help='uint32 prompt ids file (targets derived at --positions)')
    compare.add_argument('--positions', type=parse_positions)
    compare.add_argument('--vocab', type=int, default=None)
    compare.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    compare.add_argument('--max-nll-delta', type=float,
                         default=DEFAULT_MAX_NLL_DELTA)
    compare.add_argument('--max-kl', type=float, default=DEFAULT_MAX_KL)
    compare.add_argument('--min-top1', type=float, default=DEFAULT_MIN_TOP1)
    compare.add_argument('--min-top10', type=float, default=DEFAULT_MIN_TOP10)
    compare.add_argument('--json', action='store_true',
                         help='emit JSON instead of text summary')
    compare.add_argument('--per-position', action='store_true')
    return parser


def run_command(args):
    ids = read_u32_ids(args.ids)
    manifest = run_logits_dump(
        args.engine, args.vein, args.model, ids, args.positions, args.out_dir,
        shader=args.shader, max_ctx=args.max_ctx, ids_path=args.ids)
    manifest_path = os.path.join(args.out_dir, 'manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')
    print(f'wrote {manifest_path}: {len(manifest["positions"])} positions, '
          f'vocab {manifest["vocab"]}')
    return 0


def compare_command(args):
    ref_dir, cand_dir = args.ref_dir, args.cand_dir
    ref_file, cand_file = args.ref_logits, args.cand_logits
    use_dirs = ref_dir is not None or cand_dir is not None
    use_files = ref_file is not None or cand_file is not None
    if use_dirs and use_files:
        raise ValueError('use either --ref-dir/--cand-dir or --ref-logits/--cand-logits')
    if use_dirs:
        if not ref_dir or not cand_dir:
            raise ValueError('both --ref-dir and --cand-dir are required')
        ref_rows, ref_targets, ref_vocab, labels, ref_manifest = load_manifest_dir(ref_dir)
        cand_rows, cand_targets, cand_vocab, _, cand_manifest = load_manifest_dir(cand_dir)
        if ref_manifest['positions'] != cand_manifest['positions']:
            raise ValueError(
                f"manifest positions differ: ref={ref_manifest['positions']} "
                f"cand={cand_manifest['positions']}")
        if ref_targets != cand_targets:
            raise ValueError(
                f'manifest targets differ: ref={ref_targets} cand={cand_targets}')
        if ref_vocab != cand_vocab:
            raise ValueError(
                f'manifest vocab differs: ref={ref_vocab} cand={cand_vocab}')
        targets = ref_targets
    elif use_files:
        if not ref_file or not cand_file:
            raise ValueError('both --ref-logits and --cand-logits are required')
        if args.targets and (args.ids or args.positions):
            raise ValueError('use either --targets or --ids/--positions')
        if args.targets:
            targets = read_u32_ids(args.targets)
            labels = [f'row_{i}' for i in range(len(targets))]
        elif args.ids and args.positions:
            ids = read_u32_ids(args.ids)
            targets = positions_from_ids(ids, args.positions)
            labels = [f'pos_{p}' for p in args.positions]
        else:
            raise ValueError(
                'direct logits require --targets FILE or --ids FILE --positions LIST')
        ref_rows, ref_vocab = read_logits_file(
            ref_file, vocab=args.vocab, expected_rows=len(targets))
        cand_rows, cand_vocab = read_logits_file(
            cand_file, vocab=args.vocab, expected_rows=len(targets))
        if ref_vocab != cand_vocab:
            raise ValueError(
                f'vocab differs: ref={ref_vocab} cand={cand_vocab}')
    else:
        raise ValueError(
            'specify --ref-dir/--cand-dir or --ref-logits/--cand-logits')

    result = compare_logits(
        ref_rows, cand_rows, targets,
        top_k=args.top_k, max_nll_delta=args.max_nll_delta,
        max_kl=args.max_kl, min_top1=args.min_top1,
        min_top10=args.min_top10, labels=labels)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_summary(result, per_position=args.per_position))
    return 0 if result['gate']['passed'] else 1


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            return run_command(args)
        if args.command == 'compare':
            return compare_command(args)
        raise ValueError(f'unknown command {args.command!r}')
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f'nll_gate: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
