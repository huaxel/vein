#!/usr/bin/env python3
"""Map a Blood `simd<T, 8>` function onto 8 GPU lanes (one SIMD lane per lane).

usage: lanes.py IN.ll FUNC_SUBSTRING OUT_NAME

IN.ll is Blood IR after always-inline + sroa/instcombine, so FUNC is SSA over
<8 x T> (T = float, i32, i1) with vector arguments passed by pointer. The
output is a scalar function

    R OUT_NAME(T0 %p0, T1 %p1, ..., i32 %lane, i32 %base)

that every GPU lane of an 8-lane group calls with ITS element of each vector
argument (`%lane` in 0..7, `%base` = subgroup index of the group's lane 0)
and that returns ITS element of the result (or, for a scalar result, the same
value in all 8 lanes).

Lowering, per instruction:
  load <8 x T> from argument k         -> parameter k (this lane's element)
  element-wise ops, casts, compares,   -> the same op on this lane's element
  selects, phis, intrinsics (.v8T),       (vector types become scalar types)
  with.overflow structs, extractvalue
  constants splat(c) / zeroinitializer -> c / 0; non-uniform constant vectors
                                          pick their element by %lane
  extractelement %v, c                 -> lane_read(%v, base + c), a subgroup
                                          read, unless %v is uniform
  insertelement poison, %s, c          -> %s (other lanes are poison)
  insertelement %acc, %s, c            -> select(lane == c, %s, %acc)
  shufflevector %v, poison, zero       -> lane_read(%v, base) unless uniform
  bitcast <8 x i1> %m to i8            -> the group's mask: 8 subgroup reads
                                          (so `any`/`all` branches are uniform
                                          across the 8-lane group)
  store <8 x T> to sret                -> return value
  call @__blood_trap_*; unreachable    -> call @blood_trap(); return poison
                                          (Blood's overflow/bounds traps; the
                                          shim records them in a flag buffer)
Scalar instructions are copied unchanged. A reduction written lane by lane in
Blood (extract 0..7, combine in order) becomes 8 subgroup reads combined in
the same order in every lane, so results are bit-identical to the CPU's.

`lane_read` / `lane_read_i32` are left as calls; simd_shim.py maps them to
llvm.spv.wave.readlane (Vulkan) or llvm.amdgcn.ds.bpermute (AMD).
"""
import re
import sys

ELEM = {'float': 'float', 'i32': 'i32', 'i1': 'i1', 'i8': 'i8', 'i16': 'i16', 'i64': 'i64', 'double': 'double'}
SUFFIX = {'float': 'f32', 'double': 'f64', 'i32': 'i32', 'i1': 'i1', 'i8': 'i8', 'i16': 'i16', 'i64': 'i64'}
VEC = r'<8 x (float|double|i1|i8|i16|i32|i64)>'
ZERO = {'float': '0.000000e+00', 'double': '0.000000e+00', 'i1': 'false'}


def fail(msg, line=''):
    sys.exit(f'lanes.py: {msg}: {line.strip()}')


def main():
    if len(sys.argv) != 4:
        sys.exit('usage: lanes.py IN.ll FUNC_SUBSTRING OUT_NAME')
    with open(sys.argv[1]) as f:
        src = f.read()
    key, out_name = sys.argv[2], sys.argv[3]
    m = re.search(r'^(define [^\n]*@"?blood\$[^"(]*' + re.escape(key) + r'\$[^\n]*)\{\n(.*?)\n\}', src, re.S | re.M)
    if not m:
        fail('function not found', key)
    params, body = m.group(1).split('(', 1)[1], m.group(2)
    names = re.findall(r'(%[\w.]+)', params)
    sret = names[0] if 'sret' in params else None
    vec_args = [n for n in names if n != sret]
    arg_ty = {}          # parameter index -> scalar element type
    arg_of = {}          # loaded vector -> parameter
    vector = set()       # SSA names with a vector type
    uniform = set()      # vector SSA names whose value is the same in every lane
    out = []
    tmp = [0]
    ret_ty = [None]

    def fresh():
        tmp[0] += 1
        return f'%ln.{tmp[0]}'

    def scalarise(text):
        """Vector constants and types -> this lane's scalar element."""
        def lit(mm):
            elems = [e.strip() for e in mm.group(0)[1:-1].split(',')]
            ty = elems[0].split(' ', 1)[0]
            vals = [e.split(' ', 1)[1] for e in elems]
            defined = {v for v in vals if v not in ('poison', 'undef')}
            if len(defined) <= 1:
                return defined.pop() if defined else 'poison'
            cur = vals[0]
            for i, v in enumerate(vals[1:], 1):
                c, s = fresh(), fresh()
                out.append(f'  {c} = icmp eq i32 %lane, {i}')
                out.append(f'  {s} = select i1 {c}, {ty} {v}, {ty} {cur}')
                cur = s
            return cur
        text = re.sub(r'<(?:(?:float|double|i1|i8|i16|i32|i64) [^,<>]+, ){7}(?:float|double|i1|i8|i16|i32|i64) [^,<>]+>', lit, text)
        text = re.sub(r'splat \((\w+) ([^)]+)\)', r'\2', text)
        text = re.sub(VEC + r' zeroinitializer', lambda mm: f'{mm.group(1)} {ZERO.get(mm.group(1), "0")}', text)
        text = re.sub(r'\.v8(f32|f64|i1|i8|i16|i32|i64)\b', r'.\1', text)
        text = re.sub(VEC, r'\1', text)
        for v, p in arg_of.items():
            text = re.sub(re.escape(v) + r'\b', p, text)
        return text

    def lane_of(op, ty):
        """This lane's element of a vector operand, as text."""
        op = op.strip()
        if op.startswith('%'):
            return arg_of.get(op, op)
        if op.startswith('splat ('):
            return op[len('splat ('):-1].split(' ', 1)[1]
        if op == 'zeroinitializer':
            return ZERO.get(ty, '0')
        if op in ('poison', 'undef'):
            return op
        if op.startswith('<'):
            return scalarise(op)
        fail('unknown vector operand', op)

    def is_uniform_text(text):
        used = set(re.findall(r'%[\w.]+', text))
        return all(u in uniform or u not in vector for u in used) and not (set(arg_of) & used)

    def read(dst, ty, v, index):
        idx = fresh()
        out.append(f'  {idx} = add i32 %base, {index}')
        if ty == 'float':
            out.append(f'  {dst} = call float @lane_read(float {v}, i32 {idx})')
        elif ty == 'i32':
            out.append(f'  {dst} = call i32 @lane_read_i32(i32 {v}, i32 {idx})')
        elif ty == 'i1':
            z, r = fresh(), fresh()
            out.append(f'  {z} = zext i1 {v} to i32')
            out.append(f'  {r} = call i32 @lane_read_i32(i32 {z}, i32 {idx})')
            out.append(f'  {dst} = trunc i32 {r} to i1')
        else:
            fail(f'no lane read for {ty}')

    def copy(dst, ty, v):
        if ty in ('float', 'double'):
            out.append(f'  {dst} = fadd {ty} {v}, -0.000000e+00')
        elif ty == 'i1':
            out.append(f'  {dst} = or i1 {v}, false')
        else:
            out.append(f'  {dst} = add {ty} {v}, 0')

    pending_trap = False
    overflow = {}        # with.overflow result -> (type, value, flag)
    for raw in body.split('\n'):
        line = re.sub(r', !(alias\.scope|noalias|tbaa|prof|range|noundef)\s+![0-9]+', '', raw).rstrip()
        line = re.sub(r'\s*;.*$', '', line)
        s = line.strip()
        if not s or 'llvm.experimental.noalias.scope.decl' in s or s == 'ret void':
            continue
        lab = re.match(r'("?[^":]+"?):$', s)
        if lab:
            out.append(f'{lab.group(1)}:')
            continue
        if pending_trap and s == 'unreachable':
            out.append('  ret __RET_TY__ poison')
            pending_trap = False
            continue
        r = re.match(r'(?:tail )?call void @__blood_trap_(\w+)\(.*\)', s)
        if r:
            out.append('  call void @blood_trap()')
            pending_trap = True
            continue
        r = re.match(r'(%[\w.]+) = load ' + VEC + r', ptr (%[\w.]+)', s)
        if r:
            d, ty, p = r.groups()
            if p not in vec_args:
                fail('vector load not from an argument', s)
            k = vec_args.index(p)
            arg_ty[k] = ty
            arg_of[d] = f'%p{k}'
            vector.add(d)
            continue
        r = re.match(r'store ' + VEC + r' (.+?), ptr (%[\w.]+)', s)
        if r:
            ty, v, p = r.groups()
            if p != sret:
                fail('vector store not to the result', s)
            ret_ty[0] = ty
            out.append(f'  ret {ty} {lane_of(v, ty)}')
            continue
        r = re.match(r'(%[\w.]+) = extractelement ' + VEC + r' (\S+), i(?:32|64) (\d+)$', s)
        if r:
            d, ty, v, c = r.groups()
            if v not in vector or v in uniform:
                copy(d, ty, lane_of(v, ty))
            else:
                read(d, ty, lane_of(v, ty), c)
            continue
        r = re.match(r'(%[\w.]+) = insertelement ' + VEC + r' (\S+), \w+ (\S+), i(?:32|64) (\d+)$', s)
        if r:
            d, ty, acc, val, c = r.groups()
            vector.add(d)
            if acc in ('poison', 'undef'):
                copy(d, ty, val)
                uniform.add(d)
            else:
                k = fresh()
                out.append(f'  {k} = icmp eq i32 %lane, {c}')
                out.append(f'  {d} = select i1 {k}, {ty} {val}, {ty} {lane_of(acc, ty)}')
            continue
        r = re.match(r'(%[\w.]+) = shufflevector ' + VEC + r' (\S+), <8 x \w+> (?:poison|undef), <8 x i32> zeroinitializer$', s)
        if r:
            d, ty, v = r.groups()
            vector.add(d)
            uniform.add(d)
            if v not in vector or v in uniform:
                copy(d, ty, lane_of(v, ty))
            else:
                read(d, ty, lane_of(v, ty), 0)
            continue
        r = re.match(r'(%[\w.]+) = bitcast <8 x i1> (%[\w.]+) to i8$', s)
        if r:
            # the group's mask (movemask, behind `any`/`all`): one subgroup
            # ballot, then this group's 8 bits, so branches on it are uniform
            # across the 8-lane group
            d, mk = r.groups()
            out.append(f'  {d} = call i8 @group_mask(i1 {lane_of(mk, "i1")}, i32 %base)')
            continue
        if re.search(r'shufflevector|extractelement|insertelement', s):
            fail('unhandled lane-crossing instruction', s)
        r = re.match(r'ret (\S+) (\S+)$', s)
        if r:
            ret_ty[0] = r.group(1)
            out.append(f'  ret {r.group(1)} {r.group(2)}')
            continue
        if re.match(r'(%[\w.]+ = )?(tail )?call ', s) and '@llvm.' not in s:
            fail('call left after inlining', s)
        # element-wise (or scalar) instruction: scalarise types and operands
        r = re.match(r'(%[\w.]+) = (.*)$', s)
        if r:
            d, rhs = r.groups()
            is_vec = re.search(VEC, rhs.split(',')[0]) or re.search(r'\{ ' + VEC, rhs)
            rhs2 = scalarise(rhs)
            if rhs2.startswith('phi '):
                pty = rhs2.split()[1]
                rhs2 = rhs2.replace('[ zeroinitializer,', f'[ {ZERO.get(pty, "0")},')
            if is_vec:
                vector.add(d)
                if is_uniform_text(rhs):
                    uniform.add(d)
            # overflow intrinsics: LLVM's SPIR-V backend cannot select them,
            # so expand to plain integer ops (same result and flag)
            ov = re.match(r'(?:tail )?call \{ (i\d+), i1 \} @llvm\.(s|u)(add|sub)\.with\.overflow\.i\d+\(i\d+ ([^,]+), i\d+ (.+)\)$', rhs2)
            if ov:
                ity, sg, op, a, b = ov.groups()
                v = f'{d}.v'
                out.append(f'  {v} = {op} {ity} {a}, {b}')
                if sg == 's':
                    x1, x2, x3 = fresh(), fresh(), fresh()
                    out.append(f'  {x1} = xor {ity} {a}, {v}')
                    # add: overflow iff a, b share a sign the result lacks;
                    # sub: iff a, b differ in sign and the result's differs from a's
                    out.append(f'  {x2} = xor {ity} {b if op == "add" else a}, {v if op == "add" else b}')
                    out.append(f'  {x3} = and {ity} {x1}, {x2}')
                    out.append(f'  {d}.o = icmp slt {ity} {x3}, 0')
                else:
                    out.append(f'  {d}.o = icmp {"ult" if op == "add" else "ugt"} {ity} {v if op == "add" else b}, {a}')
                overflow[d] = (ity, v, f'{d}.o')
                continue
            # fcmp ord/uno lower to OpOrdered/OpUnordered, which SPIR-V only
            # allows with the Kernel capability; test NaN on the bits instead.
            ordc = re.match(r'fcmp (ord|uno) float ([^,]+), (.+)$', rhs2)
            if ordc:
                pred, a, b = ordc.groups()
                def nan_bits(x):
                    nb, na, nan = fresh(), fresh(), fresh()
                    out.append(f'  {nb} = bitcast float {x} to i32')
                    out.append(f'  {na} = and i32 {nb}, 2147483647')
                    out.append(f'  {nan} = icmp ugt i32 {na}, 2139095040')
                    return nan
                na = nan_bits(a)
                nb = nan_bits(b)
                any_nan = fresh()
                out.append(f'  {any_nan} = or i1 {na}, {nb}')
                if pred == 'uno':
                    out.append(f'  {d} = or i1 {any_nan}, false')
                else:
                    out.append(f'  {d} = xor i1 {any_nan}, true')
                continue
            # saturating float -> int (Blood's to_i32/to_u32): the SPIR-V
            # backend marks it SaturatedConversion, a Kernel-only decoration.
            # Blood 0.0.25's std.simd.f32x8.to_i32 emits the x86 AVX
            # vcvttps2dq intrinsic plus a saturation fixup; lower the intrinsic
            # to the same scalar truncation with INT_MIN for out-of-range/NaN
            # so the surrounding fixup produces the saturating result.
            sat = re.match(r'(?:tail )?call (i32) @llvm\.fpto(s|u)i\.sat\.i32\.f32\(float (.+)\)$', rhs2)
            cvtt = re.match(r'(?:tail )?call i32 @llvm\.x86\.avx\.cvtt\.ps2dq\.256\(float (.+)\)$', rhs2)
            if sat or cvtt:
                if sat:
                    ity, sg, x = sat.groups()
                else:
                    sg, x = 's', cvtt.group(1)
                lo, hi = ('-2147483648', '2147483647') if sg == 's' else ('0', '-1')
                lof, hif = ('0xC1E0000000000000', '0x41E0000000000000') if sg == 's' else ('0.000000e+00', '0x41F0000000000000')
                c, t1, t2, nan, big, small = (fresh() for _ in range(6))
                out.append(f'  {c} = fpto{sg}i float {x} to i32')
                out.append(f'  {big} = fcmp oge float {x}, {hif}')
                out.append(f'  {small} = fcmp olt float {x}, {lof}')
                # NaN test on the bits: instcombine turns `x != x` into an
                # unordered compare, and OpUnordered is Kernel-only in SPIR-V
                nb, na = fresh(), fresh()
                out.append(f'  {nb} = bitcast float {x} to i32')
                out.append(f'  {na} = and i32 {nb}, 2147483647')
                out.append(f'  {nan} = icmp ugt i32 {na}, 2139095040')
                out.append(f'  {t1} = select i1 {big}, i32 {hi}, i32 {c}')
                out.append(f'  {t2} = select i1 {small}, i32 {lo}, i32 {t1}')
                if cvtt:
                    # vcvttps2dq returns INT_MIN for out-of-range and NaN;
                    # the surrounding Blood fixup turns that into saturation.
                    bn = fresh()
                    out.append(f'  {bn} = or i1 {big}, {nan}')
                    out.append(f'  {d} = select i1 {bn}, i32 -2147483648, i32 {t2}')
                else:
                    out.append(f'  {d} = select i1 {nan}, i32 0, i32 {t2}')
                continue
            ev = re.match(r'extractvalue \{ i\d+, i1 \} (%[\w.]+), ([01])$', rhs2)
            if ev and ev.group(1) in overflow:
                ity, v, o = overflow[ev.group(1)]
                copy(d, ity if ev.group(2) == '0' else 'i1', v if ev.group(2) == '0' else o)
                continue
            out.append(f'  {d} = ' + rhs2.replace('tail call', 'call'))
            continue
        out.append('  ' + scalarise(s).replace('tail call', 'call'))

    rt = ret_ty[0] or 'void'
    text = '\n'.join(out).replace('__RET_TY__', rt)
    if rt == 'void':
        text = text.replace('  ret void poison', '  ret void')
    plist = ', '.join(f'{arg_ty.get(i, "float")} %p{i}' for i in range(len(vec_args)))
    print(f'define hidden {rt} @{out_name}({plist}, i32 %lane, i32 %base) #91 {{')
    print(text)
    print('}')


if __name__ == '__main__':
    main()
