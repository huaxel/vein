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

src = open(sys.argv[1]).read()
# normalise merge placement: merge must directly precede the block's branch
def fix_merges(text):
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
        sys.exit('exact_spv.py: barrier found but no 32-bit integer type')
    src = src[:m32.end()] + f'\n{sem} = OpConstant %uint 264' + src[m32.end():]
# decorations go with the other annotations, before the first type declaration
m = re.search(r'^\s*%\w+ = OpType', src, re.M)
if not m:
    sys.exit('exact_spv.py: no type declarations found')
open(sys.argv[2], 'w').write(src[:m.start()] + deco + src[m.start():])
print(f'exact_spv.py: {len(ids)} float ops marked NoContraction, {barriers} barriers fixed, {merges_fixed} merges moved', file=sys.stderr)
