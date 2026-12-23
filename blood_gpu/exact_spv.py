#!/usr/bin/env python3
"""Mark every float add/sub/mul/div/rem/negate in a SPIR-V module NoContraction.

usage: exact_spv.py IN.spvasm OUT.spvasm   (spirv-dis output, spirv-as input)

Blood's float semantics are IEEE operation by operation (no contraction, no
reassociation). Vulkan drivers (Mesa NIR: lavapipe, RADV) treat undecorated
float ALU ops as inexact and may reassociate, fuse or replace them
(`(a - b) + c` -> `(a + c) - b`, `1 / sqrt(x)` -> `rsq x`). NoContraction is
SPIR-V's "exact" marker; LLVM's SPIR-V backend does not emit it for plain IR.
"""
import re
import sys

OPS = ('OpFAdd', 'OpFSub', 'OpFMul', 'OpFDiv', 'OpFRem', 'OpFMod', 'OpFNegate')

src = open(sys.argv[1]).read()
ids = re.findall(r'^\s*(%\w+) = (?:' + '|'.join(OPS) + r') ', src, re.M)
deco = ''.join(f'OpDecorate {i} NoContraction\n' for i in ids)
# decorations go with the other annotations, before the first type declaration
m = re.search(r'^\s*%\w+ = OpType', src, re.M)
if not m:
    sys.exit('exact_spv.py: no type declarations found')
open(sys.argv[2], 'w').write(src[:m.start()] + deco + src[m.start():])
print(f'exact_spv.py: {len(ids)} float ops marked NoContraction', file=sys.stderr)
