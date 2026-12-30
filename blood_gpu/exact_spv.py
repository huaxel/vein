#!/usr/bin/env python3
"""Mark every float add/sub/mul/div/rem/negate in a SPIR-V module NoContraction.

usage: exact_spv.py IN.spvasm OUT.spvasm   (spirv-dis output, spirv-as input)

Blood's float semantics are IEEE operation by operation (no contraction, no
reassociation). Vulkan drivers (Mesa NIR: lavapipe, RADV) treat undecorated
float ALU ops as inexact and may reassociate, fuse or replace them
(`(a - b) + c` -> `(a + c) - b`, `1 / sqrt(x)` -> `rsq x`). NoContraction is
SPIR-V's "exact" marker; LLVM's SPIR-V backend does not emit it for plain IR.

It also fixes LLVM's OpControlBarrier memory semantics: the SPIR-V backend
emits `Workgroup Workgroup WorkgroupMemory` metadata with value 16
(SequentiallyConsistent alone), which Vulkan's validator rejects
(VUID-StandaloneSpirv-MemorySemantics-10866). Vulkan wants AcquireRelease |
WorkgroupMemory (0x108) for a workgroup barrier.

And LLVM 22's SPIR-V backend can emit OpSelectionMerge / OpLoopMerge before a
non-terminator (machine scheduling moves an instruction after the merge), which
the validator rejects; those merges must be the second-to-last instruction of
the block. This pass moves the merge down to sit directly before the branch.
"""
import re
import sys

OPS = ('OpFAdd', 'OpFSub', 'OpFMul', 'OpFDiv', 'OpFRem', 'OpFMod', 'OpFNegate')
BARRIER_SEMANTICS = 0x108  # AcquireRelease | WorkgroupMemory


def fix_merges(text):
    """Move merge instructions directly before their block terminator."""
    lines = text.splitlines()
    res = []
    i = 0
    changed = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r'^\s*Op(?:Selection|Loop)Merge\b', line):
            j = i + 1
            inter = []
            while j < len(lines):
                t = lines[j]
                if re.match(r'^\s*(OpBranchConditional|OpSwitch|OpBranch)\b', t):
                    break
                if re.match(r'^\s*%?[\w.]*\s*=\s*Op|^\s*Op', t):
                    inter.append(t)
                    j += 1
                    continue
                break
            if j < len(lines) and inter:
                res.extend(inter)
                res.append(line)
                changed += 1
                i = j
                continue
        res.append(line)
        i += 1
    return '\n'.join(res) + ('\n' if text.endswith('\n') else ''), changed


def transform(src):
    """Return the transformed module and a (float_ops, barriers, merges) summary."""
    src, merges_fixed = fix_merges(src)
    ids = re.findall(r'^\s*(%\w+) = (?:' + '|'.join(OPS) + r') ', src, re.M)
    deco = ''.join(f'OpDecorate {i} NoContraction\n' for i in ids)
    # LLVM 22's barrier: OpControlBarrier %uint_2 %uint_2 %uint_16
    sem = '%vein_barrier_sem'
    a = 0
    while sem in src:
        a += 1
        sem = f'%vein_barrier_sem_{a}'
    barriers = len(re.findall(r'OpControlBarrier %\w+ %\w+ %uint_16\b', src))
    if barriers:
        src = re.sub(r'(OpControlBarrier %\w+ %\w+ )%uint_16\b', r'\g<1>' + sem, src)
        m32 = re.search(r'^\s*%\w+ = OpTypeInt 32 0\s*$', src, re.M)
        if not m32:
            raise ValueError('barrier found but no 32-bit integer type')
        src = src[:m32.end()] + f'\n{sem} = OpConstant %uint {BARRIER_SEMANTICS}' + src[m32.end():]
    # decorations go with the other annotations, before the first type declaration
    m = re.search(r'^\s*%\w+ = OpType', src, re.M)
    if not m:
        raise ValueError('no type declarations found')
    return src[:m.start()] + deco + src[m.start():], (len(ids), barriers, merges_fixed)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        sys.exit('usage: exact_spv.py IN.spvasm OUT.spvasm')
    with open(argv[0]) as f:
        src = f.read()
    try:
        out, (float_ops, barriers, merges_fixed) = transform(src)
    except ValueError as e:
        sys.exit(f'exact_spv.py: {e}')
    with open(argv[1], 'w') as f:
        f.write(out)
    print(f'exact_spv.py: {float_ops} float ops marked NoContraction, {barriers} barriers fixed, {merges_fixed} merges moved', file=sys.stderr)


if __name__ == '__main__':
    main()
