#!/usr/bin/env python3
"""Map a Blood `simd<f32, 8>` function onto 8 GPU lanes (one SIMD lane per lane).

usage: lanes.py IN.ll FUNC_SUBSTRING OUT_NAME

IN.ll is Blood IR after always-inline + sroa/instcombine, so FUNC is SSA over
<8 x float> with vector arguments passed by pointer. The output is a scalar
function

    float OUT_NAME(float a0, float a1, ..., i32 %lane, i32 %base)

that every GPU lane of an 8-lane group calls with ITS element of each vector
argument (`%lane` in 0..7, `%base` = subgroup index of the group's lane 0)
and that returns ITS element of the result (or, for a scalar result, the same
value in all 8 lanes).

Lowering, per instruction:
  load <8 x float> from argument k     -> argument k (this lane's element)
  vector fadd/fsub/fmul/fdiv/fneg      -> the scalar op on this lane's element
  llvm.{fabs,sqrt,...}.v8f32           -> the f32 intrinsic
  fcmp/select on vectors               -> scalar fcmp/select
  extractelement %v, c                 -> lane_read(%v, base + c), a subgroup read,
                                          unless %v is uniform (same in all lanes)
  insertelement poison, %s, c          -> %s (uniform; other lanes are poison)
  insertelement %acc, %s, c            -> select(lane == c, %s, %acc)
  shufflevector %v, poison, zero       -> lane_read(%v, base) unless %v is uniform
  store <8 x float> to sret            -> return value
Scalar instructions are copied unchanged. A reduction written lane by lane in
Blood (extract 0..7, combine in order) thus becomes 8 subgroup reads combined
in the same order in every lane: the result is bit-identical to the CPU's.

`lane_read` is left as `call float @lane_read(float, i32)`; the caller maps it
to llvm.spv.wave.readlane (Vulkan) or llvm.amdgcn.ds.bpermute (AMD).
"""
import re
import sys

VT = '<8 x float>'
VB = '<8 x i1>'
BINOPS = ('fadd', 'fsub', 'fmul', 'fdiv', 'frem')
OPND = r'(%[\w.]+|<[^>]*>|splat \([^)]*\)|zeroinitializer|poison|undef)'
FLAGS = r'(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*'


def fail(msg, line=''):
    sys.exit(f'lanes.py: {msg}: {line.strip()}')


def main():
    src, key, out_name = open(sys.argv[1]).read(), sys.argv[2], sys.argv[3]
    m = re.search(r'^(define [^\n]*@"?blood\$[^"(]*' + re.escape(key) + r'[^\n]*)\{\n(.*?)\n\}', src, re.S | re.M)
    if not m:
        fail('function not found', key)
    params, body = m.group(1).split('(', 1)[1], m.group(2)
    names = re.findall(r'(%[\w.]+)', params)
    sret = names[0] if 'sret' in params else None
    vec_args = [n for n in names if n != sret]

    uniform = set()      # SSA names whose value is the same in all lanes
    out = []
    ret_ty = 'float'
    arg_of = {}          # loaded vector -> scalar parameter name
    tmp = [0]

    def fresh():
        tmp[0] += 1
        return f'%ln.{tmp[0]}'

    def lane_val(op):
        """This lane's element of a vector operand (SSA name or constant)."""
        op = op.strip()
        if op.startswith('%'):
            return arg_of.get(op, op)
        if op.startswith('splat ('):
            return op[len('splat ('):-1].split(' ', 1)[1]
        if op in ('poison', 'undef', 'zeroinitializer'):
            return '0.000000e+00' if op == 'zeroinitializer' else 'poison'
        if op.startswith('<'):
            elems = [e.strip().split(' ', 1)[1] for e in op[1:-1].split(',')]
            vals = {e for e in elems if e not in ('poison', 'undef')}
            if len(vals) == 1:
                return vals.pop()
            # a non-uniform constant vector: pick by lane
            cur = elems[0]
            for i, e in enumerate(elems[1:], 1):
                c, s = fresh(), fresh()
                out.append(f'  {c} = icmp eq i32 %lane, {i}')
                out.append(f'  {s} = select i1 {c}, float {e}, float {cur}')
                cur = s
            return cur
        fail('unknown vector operand', op)

    def is_uniform(op):
        op = op.strip()
        return not op.startswith('%') or op in uniform

    def read(dst, v, index):
        idx = fresh()
        out.append(f'  {idx} = add i32 %base, {index}')
        out.append(f'  {dst} = call float @lane_read(float {lane_val(v)}, i32 {idx})')

    for raw in body.split('\n'):
        line = re.sub(r', !(alias\.scope|noalias|tbaa|prof)\s+![0-9]+', '', raw).rstrip()
        s = line.strip()
        if not s or 'llvm.experimental.noalias.scope.decl' in s:
            continue
        lab = re.match(r'([\w.]+):', s)
        if lab:
            out.append(f'{lab.group(1)}:')
            continue
        if s == 'ret void':
            continue
        r = re.match(r'(%[\w.]+) = load ' + re.escape(VT) + r', ptr (%[\w.]+)', s)
        if r:
            if r.group(2) not in vec_args:
                fail('vector load not from an argument', s)
            arg_of[r.group(1)] = '%p' + str(vec_args.index(r.group(2)))
            continue
        r = re.match(r'store ' + re.escape(VT) + r' (\S+), ptr (%[\w.]+)', s)
        if r:
            if r.group(2) != sret:
                fail('vector store not to the result', s)
            out.append(f'  ret float {lane_val(r.group(1))}')
            continue
        r = re.match(r'(%[\w.]+) = (' + '|'.join(BINOPS) + r') ' + FLAGS + re.escape(VT) + r' (.+?), (%[\w.]+|<.*>|splat \(.*\))$', s)
        if r:
            d, op, a, b = r.groups()
            out.append(f'  {d} = {op} float {lane_val(a)}, {lane_val(b)}')
            if is_uniform(a) and is_uniform(b):
                uniform.add(d)
            continue
        r = re.match(r'(%[\w.]+) = fneg ' + FLAGS + re.escape(VT) + r' (\S+)$', s)
        if r:
            out.append(f'  {r.group(1)} = fneg float {lane_val(r.group(2))}')
            if is_uniform(r.group(2)):
                uniform.add(r.group(1))
            continue
        r = re.match(r'(%[\w.]+) = (?:tail )?call ' + FLAGS + re.escape(VT) + r' @llvm\.(\w+)\.v8f32\((.*)\)$', s)
        if r:
            d, fn, args = r.groups()
            ops = [a.strip()[len(VT):].strip() for a in args.split(',')]
            out.append(f'  {d} = call float @llvm.{fn}.f32(' + ', '.join(f'float {lane_val(o)}' for o in ops) + ')')
            if all(is_uniform(o) for o in ops):
                uniform.add(d)
            continue
        r = re.match(r'(%[\w.]+) = fcmp ' + FLAGS + r'(\w+) ' + re.escape(VT) + r' ' + OPND + r', ' + OPND + r'$', s)
        if r:
            d, cc, a, b = r.groups()
            out.append(f'  {d} = fcmp {cc} float {lane_val(a)}, {lane_val(b)}')
            continue
        r = re.match(r'(%[\w.]+) = select ' + FLAGS + re.escape(VB) + r' (%[\w.]+), ' + re.escape(VT) + r' ' + OPND + r', ' + re.escape(VT) + r' ' + OPND + r'$', s)
        if r:
            d, c, a, b = r.groups()
            out.append(f'  {d} = select i1 {c}, float {lane_val(a)}, float {lane_val(b)}')
            continue
        r = re.match(r'(%[\w.]+) = extractelement ' + re.escape(VT) + r' (\S+), i(?:32|64) (\d+)$', s)
        if r:
            d, v, c = r.groups()
            if is_uniform(v):
                out.append(f'  {d} = fadd float {lane_val(v)}, -0.000000e+00')   # copy (x + -0 == x)
            else:
                read(d, v, c)
            uniform.add(d)
            continue
        r = re.match(r'(%[\w.]+) = insertelement ' + re.escape(VT) + r' (\S+), float (\S+), i(?:32|64) (\d+)$', s)
        if r:
            d, acc, val, c = r.groups()
            if acc in ('poison', 'undef'):
                out.append(f'  {d} = fadd float {val}, -0.000000e+00')
                uniform.add(d)
            else:
                k = fresh()
                out.append(f'  {k} = icmp eq i32 %lane, {c}')
                out.append(f'  {d} = select i1 {k}, float {val}, float {lane_val(acc)}')
            continue
        r = re.match(r'(%[\w.]+) = shufflevector ' + re.escape(VT) + r' (\S+), ' + re.escape(VT) + r' (?:poison|undef), <8 x i32> zeroinitializer$', s)
        if r:
            d, v = r.groups()
            if is_uniform(v):
                out.append(f'  {d} = fadd float {lane_val(v)}, -0.000000e+00')
            else:
                read(d, v, 0)
            uniform.add(d)
            continue
        r = re.match(r'(%[\w.]+) = phi ' + re.escape(VT) + r' (.*)$', s)
        if r:
            d, inc = r.groups()
            pairs = re.findall(r'\[ ([^,]+), (%[\w.]+) \]', inc)
            vals = []
            for v, blk in pairs:
                lv = lane_val(v)
                if lv.startswith('%ln.'):
                    fail('phi of a non-uniform constant vector', s)
                vals.append(f'[ {lv}, {blk} ]')
            out.append(f'  {d} = phi float ' + ', '.join(vals))
            continue
        r = re.match(r'(%[\w.]+) = bitcast ' + re.escape(VB) + r' (%[\w.]+) to i8$', s)
        if r:
            # the group's mask (movemask): bit i = lane i's predicate, read
            # from every lane of the group, so the result is uniform in it
            d, mk = r.groups()
            z = fresh()
            out.append(f'  {z} = zext i1 {mk} to i32')
            acc = '0'
            for i in range(8):
                idx, b, sh, o = fresh(), fresh(), fresh(), fresh()
                out.append(f'  {idx} = add i32 %base, {i}')
                out.append(f'  {b} = call i32 @lane_read_i32(i32 {z}, i32 {idx})')
                out.append(f'  {sh} = shl i32 {b}, {i}')
                out.append(f'  {o} = or i32 {acc}, {sh}')
                acc = o
            out.append(f'  {d} = trunc i32 {acc} to i8')
            continue
        if '<8 x' in s:
            fail('unhandled vector instruction', s)
        r = re.match(r'ret (float|i32|i1) (\S+)$', s)
        if r:
            ret_ty = r.group(1)
            out.append(f'  ret {r.group(1)} {r.group(2)}')
            continue
        if re.match(r'(%[\w.]+ = )?(tail )?call ', s) and '@llvm.' not in s:
            fail('call left after inlining', s)
        out.append('  ' + s.replace('tail call', 'call'))

    plist = ', '.join(f'float %p{i}' for i in range(len(vec_args)))
    print(f'define hidden {ret_ty} @{out_name}({plist}, i32 %lane, i32 %base) #91 {{')
    print('\n'.join(out))
    print('}')


if __name__ == '__main__':
    main()
