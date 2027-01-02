#!/usr/bin/env python3
"""Audit Metal kernels for an unsynchronised shared-slot reduction.

A threadgroup slot used by a two-phase reduction (max, then sum; or a candidate
list that gets retired) must be separated by a `threadgroup_barrier` whenever
the access direction flips *between different thread sets*. Reading `red[0]`
as a max with every thread and then letting one lane write a sum partial into
that same slot makes the threads that have not read the max yet normalise by a
partial sum. That is the bug the Qwen router kernels had on 2027-01-01: two
runs of the same binary differed on all 248,320 prefill logits above ~64 prompt
tokens, and greedy output could flip.

The audit reads shaders as text. Per kernel it tracks every `threadgroup`
symbol and reports a direction change (read->write or write->read) on the same
symbol with no `threadgroup_barrier` between the two accesses, when the two
accesses sit under *different outermost `if` guards* — that is, they are performed
by different thread sets. Accesses under the same outermost guard are the
ordinary warp-cooperative reduction (`if (sg == 0) { read; if (lane == 0)
write; }`) and are skipped. Loop bodies are walked twice, so a read at the end
of one iteration is checked against a write at the start of the next.

Indices are ignored and only the outermost guard is compared, so this is a
review list, not a proof: a slot written by disjoint indices under different
guards is reported even when it is harmless.

Usage:

    python3 tools/shaders_reduction_audit.py [--dir shaders/mac] [file ...]

Exits 1 when it reports anything, 0 when clean. `--expect` inverts that, which
is how the test proves the audit still catches the known-bad kernel shape.
"""

import argparse
import os
import re
import sys

# A function definition or kernel: starts in column 0, `type name(`.
FUNC_RE = re.compile(r'^(?!struct\b|using\b|typedef\b|constant\b|#)'
                     r'[A-Za-z_][\w\s<>,:*&]*?[\s*&]([A-Za-z_]\w*)\s*\(')
THREADGROUP_RE = re.compile(
    r'\bthreadgroup\s+(?:const\s+)?[A-Za-z_][A-Za-z0-9_]*'
    r'(?:\s+([A-Za-z_]\w*)\s*\[|\s*\*\s*([A-Za-z_]\w*))')
BARRIER_RE = re.compile(r'\bthreadgroup_barrier\s*\(')
# An `if` and its condition (one nested level of parentheses).
IF_RE = re.compile(r'\bif\b\s*\((?:[^()]|\([^()]*\))*\)')
LOOP_RE = re.compile(r'\b(?:for|while)\b\s*\(')
# Reviewed sites that are safe for a reason the text scan cannot see.
_FLASH = ('each row is read and written only by lanes of one simdgroup, and the '
          'write depends on simd_shuffle results computed after those reads')
REVIEWED = {
    ('q_attn_flash', 'tg_m'): _FLASH,
    ('g4_attn_flash', 'tg_m'): _FLASH,
    ('g4_attn_flash512', 'tg_m'): _FLASH,
    ('muse_attn_flash', 'tg_m'): _FLASH,
    ('attn_fast_impl', 'scores'):
        'one simdgroup per threadgroup, synchronised by simdgroup_barrier',
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def strip_code(line):
    """Drop line comments so documented examples do not count as accesses."""
    cut = line.find('//')
    return line if cut < 0 else line[:cut]


def split_kernels(text):
    """Yield (name, first_line, [(lineno, line), ...]) for every kernel and helper."""
    lines = text.splitlines()
    starts = []
    for i, line in enumerate(lines):
        m = FUNC_RE.search(line)
        if m:
            starts.append((i, m.group(1)))
    for n, (start, name) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        yield name, start + 1, [(j + 1, lines[j]) for j in range(start, end)]


def access_kind(code, symbol):
    """'write', 'read' or None for one shared symbol on one line."""
    m = re.search(r'\b' + re.escape(symbol) + r'\s*\[', code)
    if not m:
        return None
    tail = code[m.end():]
    close = tail.find(']')
    if close < 0:
        return None
    after = tail[close + 1:].lstrip()
    if after.startswith('=='):
        return 'read'
    if after.startswith('=') or after.startswith('+=') or after.startswith('-='):
        return 'write'
    return 'read'


def line_guard(code):
    """`if` guard opened and finished on this line, braced or not."""
    m = IF_RE.search(code)
    return re.sub(r'\s+', ' ', m.group(0)).strip() if m else ''


def guard_stack(body):
    """Yield (lineno, code, outermost `if`) in execution order.

    Loops do not select threads, so they are transparent as guards, and a loop
    body is emitted twice so that the end of one iteration is compared with the
    start of the next. Braces balanced within a line do not move the stack.
    """
    lines = [(lineno, strip_code(raw)) for lineno, raw in body]
    return _walk(lines, '')


def _block_end(lines, start):
    """Index of the line that closes the block opened on `start`."""
    depth = 0
    for i in range(start, len(lines)):
        depth += lines[i][1].count('{') - lines[i][1].count('}')
        if depth <= 0:
            return i
    return len(lines) - 1


def _walk(lines, outer):
    out = []
    i = 0
    while i < len(lines):
        lineno, code = lines[i]
        out.append((lineno, code, outer or line_guard(code)))
        if code.count('{') > code.count('}'):
            end = _block_end(lines, i)
            inner = _walk(lines[i + 1:end], outer or line_guard(code))
            out.extend(inner)
            if LOOP_RE.search(code):
                out.extend(inner)
            # `} else {` closes one block and opens another: re-walk from it.
            if end > i and lines[end][1].count('{'):
                i = end
                continue
            i = end
        i += 1
    return out


def audit_kernel(name, first_line, body):
    """Direction changes on a shared slot across different thread sets."""
    shared = []
    for _, line in body:
        for m in THREADGROUP_RE.finditer(strip_code(line)):
            symbol = m.group(1) or m.group(2)
            if symbol not in shared:
                shared.append(symbol)
    if not shared:
        return []
    findings = []
    seen = set()
    state = {}       # symbol -> (kind, lineno, barriers, outer guard)
    barriers = 0
    for lineno, code, outer in guard_stack(body):
        if BARRIER_RE.search(code):
            barriers += 1
            continue
        for symbol in shared:
            if THREADGROUP_RE.search(code) and symbol in code:
                continue    # the declaration itself
            kind = access_kind(code, symbol)
            if kind is None:
                continue
            prev = state.get(symbol)
            if prev is not None:
                prev_kind, prev_line, prev_barriers, prev_outer = prev
                if (kind != prev_kind and barriers == prev_barriers
                        and outer != prev_outer
                        and (symbol, prev_line, lineno) not in seen):
                    seen.add((symbol, prev_line, lineno))
                    findings.append({
                        'kernel': name, 'symbol': symbol,
                        'first_kind': prev_kind, 'first_line': prev_line,
                        'second_kind': kind, 'second_line': lineno,
                        'first_guard': prev_outer or '<all threads>',
                        'second_guard': outer or '<all threads>',
                    })
            state[symbol] = (kind, lineno, barriers, outer)
    return findings


def audit_text(text):
    """All findings in one shader source."""
    out = []
    for name, first_line, body in split_kernels(text):
        out.extend(audit_kernel(name, first_line, body))
    return out


def audit_file(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return audit_text(f.read())


def format_finding(path, f):
    return ('%s:%d: %s %s %s[..] under %s, then %s under %s with no '
            'threadgroup_barrier between them' % (
                path, f['second_line'], f['kernel'], f['first_kind'],
                f['symbol'], f['first_guard'], f['second_kind'],
                f['second_guard']))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('files', nargs='*',
                    help='shader files (default: every .metal under --dir)')
    ap.add_argument('--dir', default=os.path.join(ROOT, 'shaders/mac'))
    ap.add_argument('--expect', action='store_true',
                    help='exit 0 only if findings exist (known-bad input)')
    args = ap.parse_args(argv)

    paths = args.files or sorted(
        os.path.join(args.dir, p) for p in os.listdir(args.dir)
        if p.endswith('.metal'))
    total = 0
    for path in paths:
        findings = [f for f in audit_file(path)
                    if (f['kernel'], f['symbol']) not in REVIEWED]
        total += len(findings)
        for f in findings:
            print(format_finding(path, f))
    print('%d finding(s) in %d file(s)' % (total, len(paths)))
    if args.expect:
        return 0 if total > 0 else 1
    return 1 if total else 0


if __name__ == '__main__':
    sys.exit(main())
