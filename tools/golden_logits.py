#!/usr/bin/env python3
"""Compact golden top-k logits harness for vein Mac engine changes (stdlib only).

A golden JSON stores the top-k token ids and logits from one raw little-endian
float32 logits dump (the format written by ``vein gemma4 prefill`` and
``vein qwen logits``), plus prompt/model metadata.  It is small enough to
commit and lets future kernel changes be checked without rerunning a reference
model build.

Record a golden from an existing dump:

    python3 tools/golden_logits.py record \
      --engine gemma4 --model /path/gemma.gguf \
      --ids /tmp/prompt.u32 --logits /tmp/logits.f32 \
      --out tests/golden/gemma4_chat_fr.json --top-k 50

Check a new dump against it:

    python3 tools/golden_logits.py check \
      --golden tests/golden/gemma4_chat_fr.json \
      --logits /tmp/new_logits.f32 \
      --min-overlap 9 --max-mean-diff 0.05

List stored goldens:

    python3 tools/golden_logits.py list [--dir tests/golden]

``check`` exits 0 when the gate passes, 1 on a gate failure, and 2 on invalid
input.
"""

import argparse
import array
import hashlib
import heapq
import json
import math
import os
import struct
import sys

SCHEMA_VERSION = 1
DEFAULT_TOP_K = 50
DEFAULT_MIN_OVERLAP = 9
DEFAULT_MAX_MEAN_DIFF = 0.05
ENGINES = ('gemma4', 'qwen')
LOGITS_DTYPE = 'f32'


def read_u32_ids(path):
    """Read a little-endian uint32 token-id file.

    Returns ``(ids, sha256_hex, token_count)`` where the hash covers the
    canonical little-endian byte encoding of the ids.
    """
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) == 0:
        raise ValueError(f'{path}: empty token-id file')
    if len(data) % 4 != 0:
        raise ValueError(f'{path}: size {len(data)} is not a multiple of 4')
    count = len(data) // 4
    ids = list(struct.unpack(f'<{count}I', data))
    digest = hashlib.sha256(data).hexdigest()
    return ids, digest, count


def read_logits_file(path):
    """Read a single raw little-endian float32 logits row."""
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) == 0:
        raise ValueError(f'{path}: empty logits file')
    if len(data) % 4 != 0:
        raise ValueError(f'{path}: size {len(data)} is not a multiple of 4')
    values = array.array('f')
    values.frombytes(data)
    if sys.byteorder != 'little':
        values.byteswap()
    row = values.tolist()
    if not all(math.isfinite(x) for x in row):
        raise ValueError(f'{path}: non-finite logit')
    return row


def top_k_ids(row, k):
    """Deterministic top-k token ids: higher logit first, lower id on ties."""
    if k <= 0:
        raise ValueError('k must be positive')
    k = min(k, len(row))
    return heapq.nsmallest(k, range(len(row)), key=lambda i: (-row[i], i))


def build_golden(engine, model_path, ids_path, logits_path, top_k=DEFAULT_TOP_K):
    """Build a golden dict from an ids file and a raw f32 logits dump."""
    if engine not in ENGINES:
        raise ValueError(f'unsupported engine {engine!r} (use one of {ENGINES})')
    if top_k <= 0:
        raise ValueError('top-k must be positive')
    ids, prompt_sha256, token_count = read_u32_ids(ids_path)
    row = read_logits_file(logits_path)
    vocab_size = len(row)
    if top_k > vocab_size:
        raise ValueError(
            f'top-k {top_k} exceeds vocab size {vocab_size}')
    chosen = top_k_ids(row, top_k)
    return {
        'schema': SCHEMA_VERSION,
        'engine': engine,
        'model': os.path.basename(model_path),
        'dtype': LOGITS_DTYPE,
        'vocab_size': vocab_size,
        'top_k': top_k,
        'prompt_sha256': prompt_sha256,
        'token_count': token_count,
        'top_ids': chosen,
        'top_logits': [row[i] for i in chosen],
    }


def write_golden(path, golden):
    """Write a golden dict as compact JSON with a trailing newline."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(golden, f, separators=(',', ':'))
        f.write('\n')


def load_golden(path):
    """Read and validate a golden JSON file."""
    with open(path, 'r') as f:
        golden = json.load(f)
    validate_golden(golden, path)
    return golden


def validate_golden(golden, path='<golden>'):
    if not isinstance(golden, dict):
        raise ValueError(f'{path}: golden must be a JSON object')
    if golden.get('schema') != SCHEMA_VERSION:
        raise ValueError(
            f'{path}: unsupported schema {golden.get("schema")!r} '
            f'(expected {SCHEMA_VERSION})')
    if golden.get('engine') not in ENGINES:
        raise ValueError(f'{path}: unsupported engine {golden.get("engine")!r}')
    for key in ('model', 'dtype', 'prompt_sha256'):
        if not isinstance(golden.get(key), str) or not golden[key]:
            raise ValueError(f'{path}: missing or invalid {key!r}')
    if golden['dtype'] != LOGITS_DTYPE:
        raise ValueError(f'{path}: unsupported dtype {golden["dtype"]!r}')
    for key in ('vocab_size', 'top_k', 'token_count'):
        value = golden.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f'{path}: invalid {key!r}')
    ids = golden.get('top_ids')
    logits = golden.get('top_logits')
    if not isinstance(ids, list) or not isinstance(logits, list):
        raise ValueError(f'{path}: top_ids/top_logits must be lists')
    if len(ids) != len(logits):
        raise ValueError(
            f'{path}: top_ids ({len(ids)}) and top_logits ({len(logits)}) '
            f'lengths differ')
    if len(ids) != golden['top_k']:
        raise ValueError(
            f'{path}: expected {golden["top_k"]} top entries, got {len(ids)}')
    if len(ids) == 0:
        raise ValueError(f'{path}: empty top entries')
    if len(set(ids)) != len(ids):
        raise ValueError(f'{path}: duplicate token ids in top_ids')
    for token_id in ids:
        if (not isinstance(token_id, int) or isinstance(token_id, bool)
                or token_id < 0 or token_id >= golden['vocab_size']):
            raise ValueError(
                f'{path}: token id {token_id!r} out of range for '
                f'vocab {golden["vocab_size"]}')
    for value in logits:
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value)):
            raise ValueError(f'{path}: non-finite or invalid logit {value!r}')


def compare_golden(golden, row, top_k=None, min_overlap=None,
                   max_mean_diff=DEFAULT_MAX_MEAN_DIFF):
    """Compare a raw logits row against a golden dict.

    The comparison window is ``k = min(top_k, golden['top_k'])``.  The
    candidate top-1 is its highest logit; the overlap window is the top
    ``min(10, k)`` token ids.  The mean absolute logit difference is measured
    over the golden's top-k token ids, so rank changes still surface.
    """
    if len(row) != golden['vocab_size']:
        raise ValueError(
            f'vocab mismatch: golden={golden["vocab_size"]} candidate={len(row)}')
    if top_k is None:
        top_k = golden['top_k']
    if top_k <= 0:
        raise ValueError('top-k must be positive')
    if max_mean_diff < 0:
        raise ValueError('max-mean-diff must be non-negative')
    window = min(top_k, golden['top_k'])
    golden_ids = golden['top_ids'][:window]
    golden_logits = golden['top_logits'][:window]

    candidate_top = top_k_ids(row, window)
    candidate_top1 = candidate_top[0]
    golden_top1 = golden_ids[0]
    top1_match = candidate_top1 == golden_top1

    overlap_n = min(10, window)
    overlap = len(set(candidate_top[:overlap_n]) & set(golden_ids[:overlap_n]))
    if min_overlap is None:
        min_overlap = min(DEFAULT_MIN_OVERLAP, overlap_n)
    if min_overlap < 0:
        raise ValueError('min-overlap must be non-negative')

    diffs = [abs(row[token_id] - golden_logit)
             for token_id, golden_logit in zip(golden_ids, golden_logits)]
    mean_abs_diff = sum(diffs) / len(diffs)
    max_abs_diff = max(diffs)

    checks = [
        {
            'name': 'top1_match',
            'passed': top1_match,
            'value': candidate_top1,
            'threshold': golden_top1,
            'detail': 'candidate top-1 token equals golden top-1 token',
        },
        {
            'name': 'top_overlap',
            'passed': overlap >= min_overlap,
            'value': overlap,
            'threshold': min_overlap,
            'op': '>=',
            'detail': f'overlap in top-{overlap_n} token ids',
        },
        {
            'name': 'mean_abs_diff',
            'passed': mean_abs_diff <= max_mean_diff,
            'value': mean_abs_diff,
            'threshold': max_mean_diff,
            'op': '<=',
            'detail': f'mean abs logit diff over golden top-{window} ids',
        },
    ]
    return {
        'passed': all(c['passed'] for c in checks),
        'top1_match': top1_match,
        'golden_top1': golden_top1,
        'candidate_top1': candidate_top1,
        'top_k': window,
        'overlap_size': overlap_n,
        'top_overlap': overlap,
        'min_overlap': min_overlap,
        'mean_abs_diff': mean_abs_diff,
        'max_abs_diff': max_abs_diff,
        'max_mean_diff': max_mean_diff,
        'checks': checks,
    }


def format_result(golden_path, golden, result):
    lines = [
        f'golden: {golden_path}',
        f"  engine={golden['engine']} model={golden['model']} "
        f"tokens={golden['token_count']} vocab={golden['vocab_size']} "
        f"prompt_sha256={golden['prompt_sha256'][:12]}...",
        f"  top1: {'match' if result['top1_match'] else 'MISMATCH'} "
        f"(golden={result['golden_top1']} candidate={result['candidate_top1']})",
        f"  top-{result['overlap_size']} overlap: {result['top_overlap']}"
        f"/{result['overlap_size']} (min {result['min_overlap']})",
        f"  top-{result['top_k']} mean_abs_diff: "
        f"{result['mean_abs_diff']:.6g} "
        f"(max {result['max_abs_diff']:.6g}, limit "
        f"{result['max_mean_diff']:.6g})",
        f"  gate: {'PASS' if result['passed'] else 'FAIL'}",
    ]
    failed = [c['name'] for c in result['checks'] if not c['passed']]
    if failed:
        lines.append(f"  failed: {', '.join(failed)}")
    return '\n'.join(lines)


def record_command(args):
    golden = build_golden(
        args.engine, args.model, args.ids, args.logits, top_k=args.top_k)
    write_golden(args.out, golden)
    print(f"wrote {args.out}: engine={golden['engine']} "
          f"model={golden['model']} vocab={golden['vocab_size']} "
          f"top_k={golden['top_k']} tokens={golden['token_count']} "
          f"prompt_sha256={golden['prompt_sha256'][:12]}...")
    return 0


def check_command(args):
    golden = load_golden(args.golden)
    row = read_logits_file(args.logits)
    result = compare_golden(
        golden, row, top_k=args.top_k, min_overlap=args.min_overlap,
        max_mean_diff=args.max_mean_diff)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_result(args.golden, golden, result))
    return 0 if result['passed'] else 1


def list_command(args):
    if not os.path.isdir(args.dir):
        print(f'golden_logits: {args.dir}: no such directory', file=sys.stderr)
        return 2
    names = sorted(n for n in os.listdir(args.dir) if n.endswith('.json'))
    if not names:
        print(f'no goldens in {args.dir}')
        return 0
    for name in names:
        path = os.path.join(args.dir, name)
        golden = load_golden(path)
        print(f"{name}\tengine={golden['engine']}\t"
              f"model={golden['model']}\t"
              f"tokens={golden['token_count']}\t"
              f"vocab={golden['vocab_size']}\t"
              f"top_k={golden['top_k']}\t"
              f"prompt={golden['prompt_sha256'][:12]}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description='Record and check compact golden top-k logits')
    sub = parser.add_subparsers(dest='command', required=True)

    record = sub.add_parser(
        'record', help='record a golden JSON from a raw f32 logits dump')
    record.add_argument('--engine', choices=ENGINES, required=True)
    record.add_argument('--model', required=True,
                        help='model path; only its basename is stored')
    record.add_argument('--ids', required=True,
                        help='uint32 prompt token-id file')
    record.add_argument('--logits', required=True,
                        help='raw little-endian float32 logits dump')
    record.add_argument('--out', required=True, help='output golden JSON path')
    record.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)

    check = sub.add_parser(
        'check', help='compare a raw f32 logits dump against a golden JSON')
    check.add_argument('--golden', required=True)
    check.add_argument('--logits', required=True,
                       help='raw little-endian float32 logits dump')
    check.add_argument('--top-k', type=int, default=None,
                       help='comparison window (default: golden top_k)')
    check.add_argument('--min-overlap', type=int, default=None,
                       help=f'minimum top-10 id overlap count '
                            f'(default: {DEFAULT_MIN_OVERLAP})')
    check.add_argument('--max-mean-diff', type=float,
                       default=DEFAULT_MAX_MEAN_DIFF,
                       help=f'maximum mean abs logit diff '
                            f'(default: {DEFAULT_MAX_MEAN_DIFF})')
    check.add_argument('--json', action='store_true',
                       help='emit JSON instead of text summary')

    list_cmd = sub.add_parser('list', help='list stored golden JSON files')
    list_cmd.add_argument('--dir', default=os.path.join('tests', 'golden'))
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'record':
            return record_command(args)
        if args.command == 'check':
            return check_command(args)
        if args.command == 'list':
            return list_command(args)
        raise ValueError(f'unknown command {args.command!r}')
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f'golden_logits: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
