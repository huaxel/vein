#!/usr/bin/env python3
"""Automated register-spill gate for compiled AMDGPU (.hsaco) kernels.

usage: check_spills.py LLVM_READOBJ HSACO [HSACO ...]

Parses AMDGPU HSA metadata notes from each .hsaco, prints a compact resource
summary (VGPR, SGPR, LDS, private/scratch, spills), and exits non-zero if any
kernel has sgpr_spill_count > 0, vgpr_spill_count > 0, or
private_segment_fixed_size > 0, or if no kernels are found in a .hsaco).
"""
import os
import re
import subprocess
import sys


def parse_kernels(notes_text):
    kernels = []
    cur = None
    in_kernels = False
    for line in notes_text.splitlines():
        if re.match(r'^amdhsa\.kernels:\s*$', line):
            in_kernels = True
            continue
        if in_kernels and line and not line.startswith(' '):
            in_kernels = False
            continue
        if not in_kernels:
            continue
        m_start = re.match(r'^  -\s+\.(\w+):\s*(.*)$', line)
        if m_start:
            cur = {m_start.group(1): m_start.group(2).strip()}
            kernels.append(cur)
            continue
        if cur is not None:
            m_kv = re.match(r'^    \.(\w+):\s*(.*)$', line)
            if m_kv:
                cur[m_kv.group(1)] = m_kv.group(2).strip()
    return kernels


def _int_field(entry, key, base, name):
    raw = entry.get(key, '0')
    try:
        return int(raw)
    except ValueError:
        sys.exit(f'check_spills.py: {base}::{name} has non-integer {key}={raw!r}')


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit('usage: check_spills.py LLVM_READOBJ HSACO [HSACO ...]')
    readobj = args[0]
    hsacos = args[1:]
    failures = []
    for path in hsacos:
        if not os.path.isfile(path):
            sys.exit(f'check_spills.py: missing .hsaco file: {path}')
        r = subprocess.run([readobj, '--notes', path], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f'check_spills.py: llvm-readobj failed on {path}:\n{r.stderr}')
        kernels = parse_kernels(r.stdout)
        if not kernels:
            sys.exit(f'check_spills.py: no amdhsa.kernels metadata found in {path}')
        base = os.path.basename(path)
        for k in kernels:
            name = k.get('name', '<unknown>')
            required = ('vgpr_count', 'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count')
            missing = [key for key in required if key not in k]
            if missing:
                sys.exit(f'check_spills.py: {base}::{name} metadata missing {missing}')
            vgpr = _int_field(k, 'vgpr_count', base, name)
            sgpr = _int_field(k, 'sgpr_count', base, name)
            vspill = _int_field(k, 'vgpr_spill_count', base, name)
            sspill = _int_field(k, 'sgpr_spill_count', base, name)
            lds = _int_field(k, 'group_segment_fixed_size', base, name)
            priv = _int_field(k, 'private_segment_fixed_size', base, name)
            spill_bad = vspill > 0 or sspill > 0
            private_bad = priv > 0
            status = 'FAIL(spill)' if spill_bad else ('FAIL(private)' if private_bad else 'ok')
            print(f'spill-gate: {base}::{name} vgpr={vgpr} sgpr={sgpr} lds={lds}B priv={priv}B spill=(v:{vspill},s:{sspill}) {status}',
                  file=sys.stderr)
            if spill_bad or private_bad:
                failures.append((base, name, vspill, sspill, priv))
    if failures:
        detail = ', '.join(f'{b}::{n}(vgpr_spill={v},sgpr_spill={s},private={p}B)' for b, n, v, s, p in failures)
        sys.exit(f'check_spills.py: register spill gate failed: {detail}')


if __name__ == '__main__':
    main()
