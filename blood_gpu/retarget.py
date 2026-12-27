#!/usr/bin/env python3
"""Retarget Blood-emitted LLVM IR to a GPU and add a launch shim.

usage: retarget.py vulkan BLOOD_SHARD.ll OUT.ll
       retarget.py amdgcn BLOOD_SHARD.ll AMDGCN_DATALAYOUT OUT.ll

Takes the internal Blood function bodies (`blood$kern_kern.k_*`) verbatim
from `blood build --emit ir` output, strips x86-only function attributes,
and appends the only hand-written code: an entry shim that turns the thread
id and buffer bindings into arguments for the Blood function.

vulkan: only `k_saxpy` (scalar). Slice functions (`k_dot`) take generic
        pointers with arithmetic, which Vulkan's logical addressing forbids
        (LLVM's SPIR-V backend crashes on them).
amdgcn: both. Blood's `alloca`s move to addrspace(5) (private) and
        `__blood_trap_bounds` becomes `llvm.trap` (no runtime on the GPU).
"""
import re
import sys

HOST_ATTRS = [r'"target-cpu"="[^"]*"', r'"target-features"="[^"]*"', r'"probe-stack"="[^"]*"',
              r'"stack-probe-size"="[^"]*"', r'"tune-cpu"="[^"]*"', r'"frame-pointer"="[^"]*"']


def blood_fn(src, short):
    m = re.search(r'(define [^\n]*@"?(blood\$kern_kern\.' + short + r'\$[0-9a-f]+)"?\(.*?\n}\n)', src, re.S)
    if not m:
        sys.exit(f"no Blood function {short} in input")
    body = m.group(1).replace('define internal ', 'define hidden ')
    return body, m.group(2)


def strip_attrs(text):
    for a in HOST_ATTRS:
        text = re.sub(a, '', text)
    return text


def used_attrs(src, bodies):
    ids = set(re.findall(r'#(\d+)', ''.join(bodies)))
    return [l for l in re.findall(r'^attributes #(\d+) = (.*)$', src, re.M) if l[0] in ids]


def vulkan(src):
    body, name = blood_fn(src, 'k_saxpy')
    attrs = '\n'.join(f'attributes #{i} = {strip_attrs(a)}' for i, a in used_attrs(src, [body]))
    buf = 'target("spirv.VulkanBuffer", [0 x float], 12, 1)'
    hb = '@llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_1t'
    gp = '@llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t'
    return f'''source_filename = "blood"
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10"
target triple = "spirv1.6-unknown-vulkan1.3-compute"

; ---- emitted by the Blood compiler ----
{body}
{attrs}

; ---- hand-written Vulkan entry shim (LLVM >= 22 intrinsic signatures) ----
declare i32 @llvm.spv.thread.id.i32(i32)
declare {buf} {hb}(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) {gp}({buf}, i32)
@.nx = private unnamed_addr constant [2 x i8] c"X\\00", align 1
@.ny = private unnamed_addr constant [2 x i8] c"Y\\00", align 1
define void @main() #90 {{
  %hx = call {buf} {hb}(i32 0, i32 0, i32 1, i32 0, ptr @.nx)
  %hy = call {buf} {hb}(i32 0, i32 1, i32 1, i32 0, ptr @.ny)
  %i = call i32 @llvm.spv.thread.id.i32(i32 0)
  %px = call ptr addrspace(11) {gp}({buf} %hx, i32 %i)
  %py = call ptr addrspace(11) {gp}({buf} %hy, i32 %i)
  %vx = load float, ptr addrspace(11) %px
  %vy = load float, ptr addrspace(11) %py
  %r = call fastcc float @"{name}"(float 0x3FF19999A0000000, float %vx, float %vy) ; a = 1.1f
  store float %r, ptr addrspace(11) %py
  ret void
}}
attributes #90 = {{ "hlsl.numthreads"="256,1,1" "hlsl.shader"="compute" }}
'''


def amdgcn(src, datalayout):
    sax, sname = blood_fn(src, 'k_saxpy')
    dot, dname = blood_fn(src, 'k_dot')
    bodies = sax + dot

    def priv(m):
        ind, reg, rest = m.group(1), m.group(2), m.group(3)
        return f'{ind}{reg}.p = alloca {rest}, addrspace(5)\n{ind}{reg} = addrspacecast ptr addrspace(5) {reg}.p to ptr'
    bodies = re.sub(r'^(\s*)(%[\w.]+) = alloca (.*)$', priv, bodies, flags=re.M)
    # the trap's source-site record is host data; the GPU stub ignores it
    bodies = re.sub(r'ptr @\.site_[\w.]+', 'ptr null', bodies)
    # branch-weight metadata (cold trap paths) is not carried over
    bodies = re.sub(r', !prof !\d+', '', bodies)
    attrs = '\n'.join(f'attributes #{i} = {strip_attrs(a)}' for i, a in used_attrs(src, [sax, dot]))
    return f'''source_filename = "blood"
target datalayout = "{datalayout}"
target triple = "amdgcn-amd-amdhsa"

; ---- emitted by the Blood compiler (allocas moved to addrspace 5) ----
{bodies}
{attrs}
declare void @llvm.assume(i1)

; ---- Blood runtime stub: a failed bounds check traps the wave ----
declare void @llvm.trap()
define hidden void @__blood_trap_bounds(ptr %site, i64 %i, i64 %len) cold noinline noreturn nounwind {{
  call void @llvm.trap()
  unreachable
}}

; ---- hand-written launch shims ----
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
define amdgpu_kernel void @saxpy_kernel(ptr addrspace(1) %x, ptr addrspace(1) %y, float %a, i32 %n) {{
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = mul i32 %bid, 256
  %i = add i32 %b, %tid
  %ok = icmp ult i32 %i, %n
  br i1 %ok, label %body, label %done
body:
  %px = getelementptr float, ptr addrspace(1) %x, i32 %i
  %py = getelementptr float, ptr addrspace(1) %y, i32 %i
  %vx = load float, ptr addrspace(1) %px
  %vy = load float, ptr addrspace(1) %py
  %r = call fastcc float @"{sname}"(float %a, float %vx, float %vy)
  store float %r, ptr addrspace(1) %py
  br label %done
done:
  ret void
}}
define amdgpu_kernel void @dot_rows_kernel(ptr addrspace(1) %x, ptr addrspace(1) %y, ptr addrspace(1) %out, i64 %len, i32 %rows) {{
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = mul i32 %bid, 256
  %r = add i32 %b, %tid
  %ok = icmp ult i32 %r, %rows
  br i1 %ok, label %body, label %done
body:
  %r64 = zext i32 %r to i64
  %off = mul i64 %r64, %len
  %gx = getelementptr float, ptr addrspace(1) %x, i64 %off
  %gy = getelementptr float, ptr addrspace(1) %y, i64 %off
  %fx = addrspacecast ptr addrspace(1) %gx to ptr
  %fy = addrspacecast ptr addrspace(1) %gy to ptr
  %d = call fastcc float @"{dname}"(ptr %fx, i64 %len, ptr %fy, i64 %len)
  %po = getelementptr float, ptr addrspace(1) %out, i32 %r
  store float %d, ptr addrspace(1) %po
  br label %done
done:
  ret void
}}
'''




# =============================================================================================
# Kernels written in Blood with the `GpuDev` service (tusk-style device primitives).
#
#   retarget.py vulkan-kernel ALL.ll KERNEL OUT.ll
#   retarget.py amdgcn-kernel ALL.ll KERNEL AMDGCN_DATALAYOUT OUT.ll
#
# Takes the internal Blood function `kern.<KERNEL>` from a linked `--emit ir` module, follows
# everything it calls, strips host attributes, inlines the Blood wrappers with LLVM's `opt` (so
# wrapper calls and constant directives become visible), and lowers the `__vein_gpu_*` symbols:
#
#   __vein_gpu_tid / ntid / bid_x   -> thread / workgroup ids and the launch_bounds size
#   __vein_gpu_sync                 -> Workgroup barrier (SPIR-V OpControlBarrier / s_barrier)
#   __vein_gpu_smem_ld/st_u32       -> Workgroup-storage array (addrspace(3))
#   __vein_gpu_launch_bounds(a, b)  -> workgroup size (call removed)
#   __vein_gpu_ld_u32/st_u32        -> storage buffer access (Vulkan: binding tag; ROCm: pointer)
#   __vein_gpu_wave_sum/readlane    -> subgroup reduction / shuffle
#
# Any other undefined symbol the kernel reaches (host runtime, TLS, allocator, another effect)
# fails the build: the device restriction is enforced by the callee closure, not by convention.
# =============================================================================================
import os
import subprocess
import tempfile

DATALAYOUT = 'e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10'
GPU_PREFIX = '__vein_gpu_'
TRAP_SYMS = ('__blood_trap_',)

BUF_TY = 'target("spirv.VulkanBuffer", [0 x i32], 12, 1)'
HB = '@llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t'
GP = '@llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t'

# Entry ABI is derived directly from each Blood kernel's LLVM IR signature:
# leading `i64` parameters are storage buffer bindings 0..nb-1, and trailing
# `i32`/`float` parameters are packed into the params buffer at binding nb
# (Vulkan) or passed as scalar kernel arguments (AMDGCN). Thread count comes
# from the kernel's `launch_bounds(max_threads, min_blocks)` directive.
def derive_abi(kernel_body, short):
    header = kernel_body.splitlines()[0]
    m = re.search(r'\(([^)]*)\)', header)
    if not m:
        sys.exit(f'cannot parse parameter list for kernel {short}: {header}')
    raw = m.group(1).strip()
    params = [p.strip() for p in raw.split(',')] if raw else []
    buffers = 0
    scalars = []
    seen_scalar = False
    for p in params:
        ty = p.split()[0]
        if ty == 'i64':
            if seen_scalar:
                sys.exit(f'kernel {short}: buffer (i64) parameter cannot follow scalar parameters')
            buffers += 1
        elif ty == 'i32':
            seen_scalar = True
            scalars.append('i32')
        elif ty == 'float':
            seen_scalar = True
            scalars.append('f32')
        else:
            sys.exit(f'kernel {short}: unsupported parameter type {ty!r} in {header}')
    if buffers == 0:
        sys.exit(f'kernel {short}: expected at least one buffer (i64) parameter')
    return {'buffers': buffers, 'scalars': scalars}


EXACT_TYPES = {'llvm.fabs.f32', 'llvm.sqrt.f64'}

EXACT_IR = r"""
define internal float @__vein_round_fix(float %q0, i1 %up, i1 %dn) #901 {
  %qb = bitcast float %q0 to i32
  %ub = add i32 %qb, 1
  %db = sub i32 %qb, 1
  %t = select i1 %dn, i32 %db, i32 %qb
  %rb = select i1 %up, i32 %ub, i32 %t
  %r = bitcast i32 %rb to float
  ret float %r
}
define internal float @__vein_fdiv(float %a, float %b) #901 {
entry:
  %da = fpext float %a to double
  %db = fpext float %b to double
  %dq = fdiv double %da, %db
  %q0s = fptrunc double %dq to float
  %aa = call float @llvm.fabs.f32(float %a)
  %ab = call float @llvm.fabs.f32(float %b)
  %aq = call float @llvm.fabs.f32(float %q0s)
  %f1 = fcmp one float %aa, 0x7FF0000000000000
  %f2 = fcmp one float %ab, 0x7FF0000000000000
  %f3 = fcmp one float %aq, 0x7FF0000000000000
  %z1 = fcmp one float %aa, 0.0
  %z2 = fcmp one float %ab, 0.0
  %z3 = fcmp one float %aq, 0.0
  %k1 = and i1 %f1, %f2
  %k2 = and i1 %f3, %z1
  %k3 = and i1 %z2, %z3
  %k4 = and i1 %k1, %k2
  %ok = and i1 %k4, %k3
  br i1 %ok, label %fix, label %done
fix:
  %qb = bitcast float %aq to i32
  %ub = add i32 %qb, 1
  %lb = sub i32 %qb, 1
  %fu = bitcast i32 %ub to float
  %fl = bitcast i32 %lb to float
  %dqf = fpext float %aq to double
  %dfu = fpext float %fu to double
  %dfl = fpext float %fl to double
  %sh = fadd double %dqf, %dfu
  %sl = fadd double %dfl, %dqf
  %mh = fmul double %sh, 5.000000e-01
  %ml = fmul double %sl, 5.000000e-01
  %daa = fpext float %aa to double
  %dab = fpext float %ab to double
  %ph = fmul double %mh, %dab
  %pl = fmul double %ml, %dab
  %odd = trunc i32 %qb to i1
  %gt = fcmp ogt double %daa, %ph
  %eh = fcmp oeq double %daa, %ph
  %lt = fcmp olt double %daa, %pl
  %el = fcmp oeq double %daa, %pl
  %eho = and i1 %eh, %odd
  %elo = and i1 %el, %odd
  %up = or i1 %gt, %eho
  %dn = or i1 %lt, %elo
  %m = call float @__vein_round_fix(float %aq, i1 %up, i1 %dn)
  %mb = bitcast float %m to i32
  %sa = bitcast float %a to i32
  %sb = bitcast float %b to i32
  %sx = xor i32 %sa, %sb
  %sg = and i32 %sx, -2147483648
  %rb = or i32 %mb, %sg
  %rf = bitcast i32 %rb to float
  br label %done
done:
  %res = phi float [ %q0s, %entry ], [ %rf, %fix ]
  ret float %res
}
define internal float @__vein_sqrt(float %a) #901 {
entry:
  %da = fpext float %a to double
  %ds = call double @llvm.sqrt.f64(double %da)
  %q0 = fptrunc double %ds to float
  %pos = fcmp ogt float %a, 0.0
  %fin = fcmp one float %a, 0x7FF0000000000000
  %ok = and i1 %pos, %fin
  br i1 %ok, label %fix, label %done
fix:
  %qb = bitcast float %q0 to i32
  %ub = add i32 %qb, 1
  %lb = sub i32 %qb, 1
  %fu = bitcast i32 %ub to float
  %fl = bitcast i32 %lb to float
  %dqf = fpext float %q0 to double
  %dfu = fpext float %fu to double
  %dfl = fpext float %fl to double
  %sh = fadd double %dqf, %dfu
  %sl = fadd double %dfl, %dqf
  %mh = fmul double %sh, 5.000000e-01
  %ml = fmul double %sl, 5.000000e-01
  %hh = fmul double %mh, %mh
  %ll = fmul double %ml, %ml
  %up = fcmp olt double %hh, %da
  %dn = fcmp ogt double %ll, %da
  %m = call float @__vein_round_fix(float %q0, i1 %up, i1 %dn)
  br label %done
done:
  %res = phi float [ %q0, %entry ], [ %m, %fix ]
  ret float %res
}
"""

def parse_module(src):
    lines = src.splitlines()
    defs = {}
    decls = {}
    attrs = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r'define\s.*?@(?:"([^"]+)"|([^\(\s]+))\(', line)
        if m:
            name = m.group(1) or m.group(2)
            body = [line]
            i += 1
            while i < len(lines) and lines[i] != '}':
                body.append(lines[i])
                i += 1
            if i < len(lines):
                body.append(lines[i])
            else:
                sys.exit(f'unterminated function {name}')
            defs[name] = '\n'.join(body)
            i += 1
            continue
        m = re.match(r'declare\s.*?@(?:"([^"]+)"|([^\(\s]+))\(', line)
        if m:
            decls[m.group(1) or m.group(2)] = line
            i += 1
            continue
        m = re.match(r'attributes #(\d+) = (.*)$', line)
        if m:
            attrs[m.group(1)] = line
        i += 1
    return defs, decls, attrs


def calls_in(body):
    return [a or b for a, b in re.findall(r'@(?:"([^"]+)"|([A-Za-z0-9_$.]+))\s*\(', body)]


def closure(defs, decls, root):
    """Everything `root` calls, transitively, plus the extern declarations it reaches."""
    if root not in defs:
        sys.exit(f'no function {root} in input')
    seen = {}
    ext = {}
    todo = [root]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        body = defs[name]
        seen[name] = body
        for callee in calls_in(body):
            if callee.startswith('llvm.'):
                if callee in decls:
                    ext[callee] = decls[callee]
                continue
            if callee.startswith(GPU_PREFIX):
                if callee in decls:
                    ext[callee] = decls[callee]
                continue
            if callee.startswith(TRAP_SYMS):
                if callee in decls:
                    ext[callee] = decls[callee]
                continue
            if callee in defs:
                todo.append(callee)
            elif callee in decls:
                sys.exit(f'kernel reaches host symbol {callee}: not allowed in device code')
            else:
                sys.exit(f'kernel references unresolved symbol {callee}')
    return seen, ext


def strip_host(text):
    for a in HOST_ATTRS:
        text = re.sub(a, '', text)
    return text.replace('inlinehint', 'alwaysinline')


def emit_attrs(attrs, bodies):
    ids = set()
    for b in bodies:
        ids.update(re.findall(r'#(\d+)', b))
    lines = []
    for i in sorted(ids, key=int):
        if i in attrs:
            lines.append(strip_host(attrs[i]))
    return lines


def prepare_kernel(src, short, triple):
    """Front end shared by the targets: closure, inline, directive, host-symbol rejection."""
    defs, decls, attrs = parse_module(src)
    roots = [n for n in defs
             if re.match(r'blood\$kern_kern\.' + re.escape(short) + r'\$[0-9a-f]+$', n)]
    if len(roots) != 1:
        sys.exit(f'expected one blood$kern_kern.{short} definition, found {roots}')
    root = roots[0]
    abi = derive_abi(defs[root], short)
    seen, ext = closure(defs, decls, root)
    bodies = [strip_host(b) if n != root
              else strip_host(b).replace('define internal ', 'define ', 1).replace(' alwaysinline', '')
              for n, b in seen.items()]
    bodies = [re.sub(r'ptr @\.site_[\w.]+', 'ptr null', b) for b in bodies]
    bodies = [re.sub(r', !prof !\d+', '', b) for b in bodies]
    if triple.startswith('amdgcn'):
        def priv(m):
            ind, reg, rest = m.group(1), m.group(2), m.group(3)
            return f'{ind}{reg}.p = alloca {rest}, addrspace(5)\n{ind}{reg} = addrspacecast ptr addrspace(5) {reg}.p to ptr'
        bodies = [re.sub(r'^(\s*)(%[\w.]+) = alloca (.*)$', priv, b, flags=re.M) for b in bodies]
    stage = '\n\n'.join([
        'source_filename = "blood"',
        f'target datalayout = "{DATALAYOUT}"',
        f'target triple = "{triple}"',
        *bodies,
        *emit_attrs(attrs, bodies),
        *ext.values(),
    ]) + '\n'
    opt = os.environ.get('BLOOD_GPU_OPT', 'opt')
    passes = 'always-inline,function(sroa,instcombine<no-verify-fixpoint>,simplifycfg)'
    with tempfile.TemporaryDirectory(prefix='vein-gpu.') as d:
        a = os.path.join(d, 'stage.ll')
        b = os.path.join(d, 'inl.ll')
        open(a, 'w').write(stage)
        r = subprocess.run([opt, f'-passes={passes}', a, '-S', '-o', b],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f'opt failed:\n{r.stderr}')
        inl = open(b).read()
    defs2, decls2, attrs2 = parse_module(inl)
    seen2, ext2 = closure(defs2, decls2, root)
    if defs[root].startswith('define internal '):
        seen2[root] = seen2[root].replace('define ', 'define internal ', 1)
    kernel = seen2[root]
    # directive: launch_bounds(max_threads, min_blocks) is consumed here
    m = re.search(r'^\s*(?:%[\w.]+\s*=\s*)?call\b[^@\n]*@__vein_gpu_launch_bounds\(i32 (\d+), i32 \d+\)[^\n]*\n?', kernel, re.M)
    if not m:
        if '__vein_gpu_launch_bounds' in kernel:
            sys.exit('launch_bounds arguments must fold to compile-time constants')
        sys.exit(f'kernel {short} has no launch_bounds(max_threads, min_blocks) directive')
    threads = int(m.group(1))
    if threads <= 0 or threads > 1024:
        sys.exit(f'kernel {short} launch_bounds threads={threads} out of range 1..1024')
    kernel = kernel[:m.start()] + kernel[m.end():]
    seen2[root] = kernel
    used = [re.sub(r'ptr @\.site_[\w.]+', 'ptr null', u) for u in seen2.values()]
    trap_defs = []
    for line in ext2.values():
        if line.startswith('declare') and any(sym in line for sym in TRAP_SYMS):
            proto = re.sub(r'\s+#\d+.*$', '', line).replace('declare ', 'define internal ', 1)
            trap_defs.append(f'{proto} {{\nentry:\n  call void @llvm.trap()\n  unreachable\n}}')
    return {
        'root': root,
        'abi': abi,
        'bodies': used,
        'attrs': attrs2,
        'threads': threads,
        'trap_defs': trap_defs,
        'llvm_decls': [v for k, v in ext2.items() if k.startswith('llvm.')],
    }


def vulkan_defs(n_buffers, threads):
    names = '\n'.join(f'@.b{k} = private unnamed_addr constant [3 x i8] c"b{k}\\00", align 1'
                      for k in range(n_buffers))
    cases = ' '.join(f'i64 {k}, label %b{k}' for k in range(n_buffers))

    def access(kind):
        """Load/store through binding tag `%base`; pointers stay in their binding branch
        (Vulkan logical addressing forbids selecting a pointer across branches)."""
        out = []
        for k in range(n_buffers):
            out.append(f'''b{k}:
  %h{k} = call {BUF_TY} {HB}(i32 0, i32 {k}, i32 1, i32 0, ptr @.b{k})
  %q{k} = call ptr addrspace(11) {GP}({BUF_TY} %h{k}, i32 %idx32)''')
            if kind == 'ld':
                out.append(f'  %v{k} = load i32, ptr addrspace(11) %q{k}, align 4')
            else:
                out.append(f'  store i32 %val, ptr addrspace(11) %q{k}, align 4')
            out.append('  br label %join')
        return '\n'.join(out)

    join_ld = '  %v = phi i32 ' + ', '.join(f'[ %v{k}, %b{k} ]' for k in range(n_buffers))
    ld = f'''define internal i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx) #901 {{
entry:
  %idx32 = trunc i64 %idx to i32
  switch i64 %base, label %bad [ {cases} ]
{access('ld')}
join:
{join_ld}
  ret i32 %v
bad:
  call void @llvm.trap()
  unreachable
}}'''
    st = f'''define internal void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %val) #902 {{
entry:
  %idx32 = trunc i64 %idx to i32
  switch i64 %base, label %bad [ {cases} ]
{access('st')}
join:
  ret void
bad:
  call void @llvm.trap()
  unreachable
}}'''
    byte_out = []
    for k in range(n_buffers):
        byte_out.append(f'''b{k}:
  %h{k} = call {BUF_TY} {HB}(i32 0, i32 {k}, i32 1, i32 0, ptr @.b{k})
  %q{k} = call ptr addrspace(11) {GP}({BUF_TY} %h{k}, i32 %word32)
  %w{k} = load i32, ptr addrspace(11) %q{k}, align 4
  %s{k} = lshr i32 %w{k}, %shift
  %v{k} = and i32 %s{k}, 255
  br label %join''')
    byte_join = '  %v = phi i32 ' + ', '.join(f'[ %v{k}, %b{k} ]' for k in range(n_buffers))
    ld_byte = f'''define internal i32 @__vein_gpu_ld_byte(i64 %base, i64 %idx) #901 {{
entry:
  %idx32 = trunc i64 %idx to i32
  %word32 = ashr i32 %idx32, 2
  %sh32 = shl i32 %idx32, 1
  %rem2 = and i32 %sh32, 6
  %shift = shl i32 %rem2, 2
  switch i64 %base, label %bad [ {cases} ]
{chr(10).join(byte_out)}
join:
{byte_join}
  ret i32 %v
bad:
  call void @llvm.trap()
  unreachable
}}'''
    return f'''{names}
@__vein_smem = internal addrspace(3) global [1024 x i32] zeroinitializer, align 4

define internal i32 @__vein_gpu_tid() #901 {{
  %t = call i32 @llvm.spv.flattened.thread.id.in.group()
  ret i32 %t
}}

define internal i32 @__vein_gpu_ntid() #901 {{
  ret i32 {threads}
}}

define internal i32 @__vein_gpu_bid_x() #901 {{
  %b = call i32 @llvm.spv.group.id.i32(i32 0)
  ret i32 %b
}}

define internal i32 @__vein_gpu_bid_y() #901 {{
  %b = call i32 @llvm.spv.group.id.i32(i32 1)
  ret i32 %b
}}

define internal void @__vein_gpu_sync() #902 {{
  call void @llvm.spv.group.memory.barrier.with.group.sync()
  ret void
}}

define internal i32 @__vein_gpu_wave_sum_u32(i32 %v) #901 {{
  %s = call i32 @llvm.spv.wave.reduce.sum.i32(i32 %v)
  ret i32 %s
}}

define internal i32 @__vein_gpu_wave_readlane_u32(i32 %v, i32 %lane) #901 {{
  %r = call i32 @llvm.spv.wave.readlane.i32(i32 %v, i32 %lane)
  ret i32 %r
}}

{ld}

{st}

define internal float @__vein_gpu_fdiv_f32(float %a, float %b) #901 {{
  %q = call float @__vein_fdiv(float %a, float %b)
  ret float %q
}}

define internal float @__vein_gpu_sqrt_f32(float %a) #901 {{
  %q = call float @__vein_sqrt(float %a)
  ret float %q
}}

define internal float @__vein_gpu_rsqrt_f32(float %a) #901 {{
  %s = call float @__vein_sqrt(float %a)
  %q = call float @__vein_fdiv(float 1.0, float %s)
  ret float %q
}}

define internal i32 @__vein_gpu_ld_i32(i64 %base, i64 %idx) #901 {{
  %v = call i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx)
  ret i32 %v
}}

define internal void @__vein_gpu_st_i32(i64 %base, i64 %idx, i32 %val) #902 {{
  call void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %val)
  ret void
}}

define internal float @__vein_gpu_ld_f32(i64 %base, i64 %idx) #901 {{
  %w = call i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx)
  %v = bitcast i32 %w to float
  ret float %v
}}

define internal void @__vein_gpu_st_f32(i64 %base, i64 %idx, float %val) #902 {{
  %w = bitcast float %val to i32
  call void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %w)
  ret void
}}

define internal float @__vein_gpu_smem_ld_f32(i32 %idx) #901 {{
  %w = call i32 @__vein_gpu_smem_ld_u32(i32 %idx)
  %v = bitcast i32 %w to float
  ret float %v
}}

define internal void @__vein_gpu_smem_st_f32(i32 %idx, float %val) #902 {{
  %w = bitcast float %val to i32
  call void @__vein_gpu_smem_st_u32(i32 %idx, i32 %w)
  ret void
}}

{ld_byte}

define internal i32 @__vein_gpu_smem_ld_i32(i32 %idx) #901 {{
  %v = call i32 @__vein_gpu_smem_ld_u32(i32 %idx)
  ret i32 %v
}}

define internal i32 @__vein_gpu_smem_ld_u32(i32 %idx) #901 {{
  %q = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %idx
  %v = load i32, ptr addrspace(3) %q, align 4
  ret i32 %v
}}

define internal void @__vein_gpu_smem_st_u32(i32 %idx, i32 %val) #902 {{
  %q = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %idx
  store i32 %val, ptr addrspace(3) %q, align 4
  ret void
}}

define internal void @__vein_gpu_smem_st_i32(i32 %idx, i32 %val) #902 {{
  call void @__vein_gpu_smem_st_u32(i32 %idx, i32 %val)
  ret void
}}

attributes #901 = {{ alwaysinline nounwind }}
attributes #902 = {{ alwaysinline nounwind }}
declare i32 @llvm.spv.flattened.thread.id.in.group()
declare i32 @llvm.spv.group.id.i32(i32)
declare void @llvm.spv.group.memory.barrier.with.group.sync()
declare i32 @llvm.spv.wave.reduce.sum.i32(i32)
declare i32 @llvm.spv.wave.readlane.i32(i32, i32)
declare void @llvm.trap()
declare float @llvm.fabs.f32(float)
declare double @llvm.sqrt.f64(double)
{EXACT_IR}'''


VULKAN_SHIM_DECLS = {'llvm.spv.flattened.thread.id.in.group', 'llvm.spv.group.id.i32',
                     'llvm.spv.group.memory.barrier.with.group.sync',
                     'llvm.spv.wave.reduce.sum.i32', 'llvm.spv.wave.readlane.i32', 'llvm.trap',
                     'llvm.fabs.f32', 'llvm.sqrt.f64'}


def vulkan_kernel(src, short, out_path):
    prep = prepare_kernel(src, short, 'spirv1.6-unknown-vulkan1.3-compute')
    abi = prep['abi']
    root, threads = prep['root'], prep['threads']
    llvm_decls = [l for l in prep['llvm_decls']
                  if not any(f'@{n}(' in l for n in VULKAN_SHIM_DECLS)]
    nb, ns = abi['buffers'], len(abi['scalars'])
    nbind = nb + 1
    params_list = []
    call_vals = []
    for j, ty in enumerate(abi['scalars']):
        params_list.append(
            f'  %p{j} = call ptr addrspace(11) {GP}({BUF_TY} %h, i32 {j})\n'
            f'  %w{j} = load i32, ptr addrspace(11) %p{j}, align 4')
        irty = 'float' if ty == 'f32' else 'i32'
        if ty == 'f32':
            params_list.append(f'  %v{j} = bitcast i32 %w{j} to float')
        else:
            params_list.append(f'  %v{j} = add i32 %w{j}, 0')
        call_vals.append(f'{irty} %v{j}')
    params = '\n'.join(params_list)
    call_args = ', '.join([f'i64 {k}' for k in range(nb)] + call_vals)
    main_fn = f'''define void @main() #999 {{
entry:
  %h = call {BUF_TY} {HB}(i32 0, i32 {nb}, i32 1, i32 0, ptr @.b{nb})
{params}
  %r = call fastcc i8 @{root}({call_args})
  ret void
}}
attributes #999 = {{ "hlsl.shader"="compute" "hlsl.numthreads"="{threads},1,1" }}'''
    module = '\n\n'.join([
        'source_filename = "blood"',
        f'target datalayout = "{DATALAYOUT}"',
        'target triple = "spirv1.6-unknown-vulkan1.3-compute"',
        *prep['bodies'],
        *llvm_decls,
        *prep['trap_defs'],
        vulkan_defs(nbind, threads),
        *emit_attrs(prep['attrs'], prep['bodies']),
        main_fn,
    ]) + '\n'
    open(out_path, 'w').write(module)


def q8f16_tile_shim():
    """LLVM shim for workgroup-level 256x64 Q8_0 x F16 WMMA tile (256 threads / 8 waves, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    # 12864 B LDS:
    #   s_codes: [0..8191]    (8192 B = 256 rows x 2 chunks of uint4, XOR-swizzled, bytes XOR 0x80)
    #   s_scale: [8192..8703] (512 B = 256 f16 scales)
    #   s_act:   [8704..12863] (4160 B = 4 chunks x 65 tokens of uint4)
    a('@__vein_q8f16_lds = internal addrspace(3) global [12864 x i8] undef, align 16')
    a('define internal void @__vein_gpu_q8f16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%half_id = lshr i32 %lane, 4')
    ins('%nq = ashr i32 %k, 5')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    ins('%has_k = icmp sgt i32 %nq, 0')
    ins('br i1 %has_k, label %setup, label %epilogue')

    a('setup:')
    ins('%nq64 = zext i32 %nq to i64')
    ins('%q8row = mul i64 %nq64, 34')
    ins('%k64 = zext i32 %k to i64')
    ins('%brow = shl i64 %k64, 1')

    # Weight fetch setup: thread tid fetches 1 row (row0 + tid) = 34 bytes (d + 2x uint4 qs)
    ins('%fr = add i32 %row0, %tid')
    ins('%f_live = icmp slt i32 %fr, %m')
    ins('%fr_safe = select i1 %f_live, i32 %fr, i32 0')
    ins('%fr64 = zext i32 %fr_safe to i64')
    ins('%f_row_off = mul i64 %fr64, %q8row')
    ins('%f_base = getelementptr i8, ptr addrspace(1) %al, i64 %f_row_off')
    # Swizzled s_codes write pointers for c=0 and c=1
    ins('%f_sw_bit = lshr i32 %tid, 2')
    ins('%f_sw0 = and i32 %f_sw_bit, 1')
    ins('%f_sw1 = xor i32 %f_sw0, 1')
    ins('%f_row2 = shl i32 %tid, 1')
    ins('%f_idx0 = or i32 %f_row2, %f_sw0')
    ins('%f_idx1 = or i32 %f_row2, %f_sw1')
    ins('%s_codes_wr0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8f16_lds, i32 %f_idx0')
    ins('%s_codes_wr1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8f16_lds, i32 %f_idx1')
    # s_scale write pointer (offset 8192 + tid * 2)
    ins('%sc_b2 = shl i32 %tid, 1')
    ins('%sc_boff = add i32 8192, %sc_b2')
    ins('%s_scale_wr = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %sc_boff')

    # Activation fetch setup: 1 x 16-byte chunk per thread -> 64 tokens x 32 halfs
    ins('%at = lshr i32 %tid, 2')
    ins('%ak = and i32 %tid, 3')
    ins('%ac = add i32 %col0, %at')
    ins('%alive = icmp slt i32 %ac, %n')
    ins('%ac_safe = select i1 %alive, i32 %ac, i32 0')
    ins('%ac64 = zext i32 %ac_safe to i64')
    ins('%arow_off = mul i64 %ac64, %brow')
    ins('%ak64 = zext i32 %ak to i64')
    ins('%ak_b = shl i64 %ak64, 4')
    ins('%a_off = add i64 %arow_off, %ak_b')
    ins('%abase = getelementptr i8, ptr addrspace(1) %bl, i64 %a_off')
    ins('%ak65 = mul i32 %ak, 65')
    ins('%act_idx = add i32 %ak65, %at')
    ins('%act_b16 = shl i32 %act_idx, 4')
    ins('%act_boff = add i32 8704, %act_b16')
    ins('%s_act_wr = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %act_boff')

    # Compute read pointers (half_id=0 reads c=0 [0..15], half_id=1 reads c=1 [16..31])
    ins('%w16 = shl i32 %wave_id, 4')
    ins('%c_row_base = add i32 %w16, %sub_lane')
    for u in (0, 1):
        ins(f'%c_row_u{u} = add i32 %c_row_base, {u * 128}')
        ins(f'%c_sw_bit_u{u} = lshr i32 %c_row_u{u}, 2')
        ins(f'%c_sw_b_u{u} = and i32 %c_sw_bit_u{u}, 1')
        ins(f'%c_sw_c_u{u} = xor i32 %half_id, %c_sw_b_u{u}')
        ins(f'%c_row2_u{u} = shl i32 %c_row_u{u}, 1')
        ins(f'%c_idx_u{u} = or i32 %c_row2_u{u}, %c_sw_c_u{u}')
        ins(f'%s_codes_rd_u{u} = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8f16_lds, i32 %c_idx_u{u}')
        ins(f'%c_sc_b2_u{u} = shl i32 %c_row_u{u}, 1')
        ins(f'%c_sc_off_u{u} = add i32 8192, %c_sc_b2_u{u}')
        ins(f'%s_scale_rd_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %c_sc_off_u{u}')

    ins('%other_half = xor i32 %half_id, 1')
    ins('%h_first_130 = mul i32 %half_id, 130')
    ins('%b_first_idx = add i32 %h_first_130, %sub_lane')
    ins('%b_first_base = shl i32 %b_first_idx, 4')
    ins('%h_second_130 = mul i32 %other_half, 130')
    ins('%b_second_idx = add i32 %h_second_130, %sub_lane')
    ins('%b_second_base = shl i32 %b_second_idx, 4')
    # -1152.0h = -(1024.0h + 128.0h) = 0xe480 -> packed <2 x half> 0xe480e480 = -461314944
    ins('%magic2 = bitcast i32 -461314944 to <2 x half>')

    # Initial prefetch for stage 0
    ins('%d0_i16 = load i16, ptr addrspace(1) %f_base, align 2')
    ins('%qs0_ptr0 = getelementptr i8, ptr addrspace(1) %f_base, i64 2')
    ins('%qs0_0 = load <4 x i32>, ptr addrspace(1) %qs0_ptr0, align 2')
    ins('%qs1_ptr0 = getelementptr i8, ptr addrspace(1) %f_base, i64 18')
    ins('%qs1_0 = load <4 x i32>, ptr addrspace(1) %qs1_ptr0, align 2')
    ins('%ad0 = load <4 x i32>, ptr addrspace(1) %abase, align 16')
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]')
    ins('%cur_d = phi i16 [ %d0_i16, %setup ], [ %next_d, %stage_latch ]')
    ins('%cur_qs0 = phi <4 x i32> [ %qs0_0, %setup ], [ %next_qs0, %stage_latch ]')
    ins('%cur_qs1 = phi <4 x i32> [ %qs1_0, %setup ], [ %next_qs1, %stage_latch ]')
    ins('%cur_ad = phi <4 x i32> [ %ad0, %setup ], [ %next_ad, %stage_latch ]')
    for u in (0, 1):
        for j in range(4):
            ins(f'%acc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u{u}_{j}_out, %stage_latch ]')

    # 1. Commit XOR-biased codes (u = q + 128), f16 scales, and activations to LDS
    x80v = '<i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>'
    ins(f'%uqs0 = xor <4 x i32> %cur_qs0, {x80v}')
    ins(f'%uqs1 = xor <4 x i32> %cur_qs1, {x80v}')
    ins('store <4 x i32> %uqs0, ptr addrspace(3) %s_codes_wr0, align 16')
    ins('store <4 x i32> %uqs1, ptr addrspace(3) %s_codes_wr1, align 16')
    ins('%dh = bitcast i16 %cur_d to half')
    ins('%dh_lv = select i1 %f_live, half %dh, half 0.0')
    ins('store half %dh_lv, ptr addrspace(3) %s_scale_wr, align 2')
    ins('%cur_ad_m = select i1 %alive, <4 x i32> %cur_ad, <4 x i32> zeroinitializer')
    ins('store <4 x i32> %cur_ad_m, ptr addrspace(3) %s_act_wr, align 16')
    ins('fence syncscope("workgroup") release')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('fence syncscope("workgroup") acquire')

    # 2. Prefetch next stage into registers while compute runs
    ins('%next_stage = add i32 %stage, 1')
    ins('%has_next = icmp slt i32 %next_stage, %nq')
    ins('br i1 %has_next, label %prefetch_next, label %compute_stage')

    a('prefetch_next:')
    ins('%nst64 = zext i32 %next_stage to i64')
    ins('%nblk_off = mul i64 %nst64, 34')
    ins('%nd_ptr = getelementptr i8, ptr addrspace(1) %f_base, i64 %nblk_off')
    ins('%pf_d = load i16, ptr addrspace(1) %nd_ptr, align 2')
    ins('%nqs0_off = add i64 %nblk_off, 2')
    ins('%nqs0_ptr = getelementptr i8, ptr addrspace(1) %f_base, i64 %nqs0_off')
    ins('%pf_qs0 = load <4 x i32>, ptr addrspace(1) %nqs0_ptr, align 2')
    ins('%nqs1_off = add i64 %nblk_off, 18')
    ins('%nqs1_ptr = getelementptr i8, ptr addrspace(1) %f_base, i64 %nqs1_off')
    ins('%pf_qs1 = load <4 x i32>, ptr addrspace(1) %nqs1_ptr, align 2')
    ins('%nact_off = shl i64 %nst64, 6')
    ins('%nab_ptr = getelementptr i8, ptr addrspace(1) %abase, i64 %nact_off')
    ins('%pf_ad = load <4 x i32>, ptr addrspace(1) %nab_ptr, align 16')
    ins('br label %compute_stage')

    a('compute_stage:')
    ins('%next_d = phi i16 [ %pf_d, %prefetch_next ], [ %cur_d, %stage_loop ]')
    ins('%next_qs0 = phi <4 x i32> [ %pf_qs0, %prefetch_next ], [ %cur_qs0, %stage_loop ]')
    ins('%next_qs1 = phi <4 x i32> [ %pf_qs1, %prefetch_next ], [ %cur_qs1, %stage_loop ]')
    ins('%next_ad = phi <4 x i32> [ %pf_ad, %prefetch_next ], [ %cur_ad, %stage_loop ]')
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')

    # 3. Compute: half-wave A sharing on XOR-biased int8 codes (0..255) with magic -1152.0h
    for u in (0, 1):
        ins(f'%raw_u{u} = load <4 x i32>, ptr addrspace(3) %s_codes_rd_u{u}, align 16')
        ins(f'%sch_u{u} = load half, ptr addrspace(3) %s_scale_rd_u{u}, align 2')
        ins(f'%scv0_u{u} = insertelement <2 x half> poison, half %sch_u{u}, i32 0')
        ins(f'%scale2_u{u} = shufflevector <2 x half> %scv0_u{u}, <2 x half> poison, <2 x i32> zeroinitializer')
        prev_own = 'poison'
        prev_peer = 'poison'
        for wi in range(4):
            ins(f'%rw_u{u}_{wi} = extractelement <4 x i32> %raw_u{u}, i32 {wi}')
            ins(f'%p0_u{u}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw_u{u}_{wi}, i32 1684300900, i32 17104900)')
            ins(f'%p1_u{u}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw_u{u}_{wi}, i32 1684300900, i32 50790918)')
            ins(f'%p0h_u{u}_{wi} = bitcast i32 %p0_u{u}_{wi} to <2 x half>')
            ins(f'%p1h_u{u}_{wi} = bitcast i32 %p1_u{u}_{wi} to <2 x half>')
            ins(f'%q0_u{u}_{wi} = fadd <2 x half> %p0h_u{u}_{wi}, %magic2')
            ins(f'%q1_u{u}_{wi} = fadd <2 x half> %p1h_u{u}_{wi}, %magic2')
            ins(f'%h0_u{u}_{wi} = fmul <2 x half> %q0_u{u}_{wi}, %scale2_u{u}')
            ins(f'%h1_u{u}_{wi} = fmul <2 x half> %q1_u{u}_{wi}, %scale2_u{u}')
            ins(f'%u0_u{u}_{wi} = bitcast <2 x half> %h0_u{u}_{wi} to i32')
            ins(f'%u1_u{u}_{wi} = bitcast <2 x half> %h1_u{u}_{wi} to i32')
            ins(f'%pu0_u{u}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u{u}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
            ins(f'%pu1_u{u}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u{u}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
            ins(f'%aown_u{u}_{2*wi} = insertelement <8 x i32> {prev_own}, i32 %u0_u{u}_{wi}, i32 {2*wi}')
            ins(f'%aown_u{u}_{2*wi+1} = insertelement <8 x i32> %aown_u{u}_{2*wi}, i32 %u1_u{u}_{wi}, i32 {2*wi+1}')
            ins(f'%apeer_u{u}_{2*wi} = insertelement <8 x i32> {prev_peer}, i32 %pu0_u{u}_{wi}, i32 {2*wi}')
            ins(f'%apeer_u{u}_{2*wi+1} = insertelement <8 x i32> %apeer_u{u}_{2*wi}, i32 %pu1_u{u}_{wi}, i32 {2*wi+1}')
            prev_own = f'%aown_u{u}_{2*wi+1}'
            prev_peer = f'%apeer_u{u}_{2*wi+1}'
        ins(f'%a_lo_u{u} = bitcast <8 x i32> {prev_own} to <16 x half>')
        ins(f'%a_hi_u{u} = bitcast <8 x i32> {prev_peer} to <16 x half>')

    for j in range(4):
        ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
        base_off = 8704 + j * 16 * 16
        for qi, (bbase, qoff) in enumerate((('%b_first_base', 0), ('%b_first_base', 1040),
                                            ('%b_second_base', 0), ('%b_second_base', 1040))):
            ins(f'%boff_{j}_{qi} = add i32 {bbase}, {base_off + qoff}')
            ins(f'%bptr_{j}_{qi} = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_{j}_{qi}')
            ins(f'%bv_{j}_{qi} = load <4 x i32>, ptr addrspace(3) %bptr_{j}_{qi}, align 16')
        ins(f'%blo_u_{j} = shufflevector <4 x i32> %bv_{j}_0, <4 x i32> %bv_{j}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
        ins(f'%bhi_u_{j} = shufflevector <4 x i32> %bv_{j}_2, <4 x i32> %bv_{j}_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
        ins(f'%b_lo_{j} = bitcast <8 x i32> %blo_u_{j} to <16 x half>')
        ins(f'%b_hi_{j} = bitcast <8 x i32> %bhi_u_{j} to <16 x half>')
        for u in (0, 1):
            ins(f'%acc_u{u}_{j}_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u{u}, <16 x half> %b_lo_{j}, <8 x float> %acc_u{u}_{j})')
        for u in (0, 1):
            ins(f'%acc_u{u}_{j}_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u{u}, <16 x half> %b_hi_{j}, <8 x float> %acc_u{u}_{j}_m)')

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue: coalesced 64-byte row stores with interior fast path
    a('epilogue:')
    for u in (0, 1):
        for j in range(4):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_out, %stage_latch ]')
    ins('%ew16 = shl i32 %wave_id, 4')
    ins('%erow_base = add i32 %row0, %ew16')
    ins('%erow_h = add i32 %erow_base, %half_id')
    ins('%n64 = zext i32 %n to i64')
    ins('%n2_64 = shl i64 %n64, 1')
    for u in (0, 1):
        ins(f'%er_end_u{u} = add i32 %erow_base, {u * 128 + 15}')
        ins(f'%efull_u{u} = icmp slt i32 %er_end_u{u}, %m')
        ins(f'%er_u{u}_0 = add i32 %erow_h, {u * 128}')
        ins(f'%er64_u{u}_0 = zext i32 %er_u{u}_0 to i64')
        ins(f'%eyrow_u{u}_0 = mul i64 %er64_u{u}_0, %n64')
    for j in range(4):
        ins(f'%ecol_b{j} = add i32 %col0, {j * 16}')
        ins(f'%ecol{j} = add i32 %ecol_b{j}, %sub_lane')
        ins(f'%ecol_ok{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol64_{j} = zext i32 %ecol{j} to i64')
        ins(f'br i1 %ecol_ok{j}, label %epi_j{j}, label %epi_j{j}_end')
        a(f'epi_j{j}:')
        for u in (0, 1):
            ins(f'br i1 %efull_u{u}, label %epi_fast_{u}_{j}, label %epi_slow_{u}_{j}')
            a(f'epi_fast_{u}_{j}:')
            ins(f'%efidx_{u}_{j}_0 = add i64 %eyrow_u{u}_0, %ecol64_{j}')
            for i in range(8):
                if i > 0:
                    ins(f'%efidx_{u}_{j}_{i} = add i64 %efidx_{u}_{j}_{i-1}, %n2_64')
                ins(f'%efptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_{u}_{j}_{i}')
                ins(f'%efval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %efval_{u}_{j}_{i}, ptr addrspace(1) %efptr_{u}_{j}_{i}, align 4')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_slow_{u}_{j}:')
            for i in range(8):
                ins(f'%er_{u}_{j}_{i} = add i32 %erow_h, {u * 128 + 2 * i}')
                ins(f'%erok_{u}_{j}_{i} = icmp slt i32 %er_{u}_{j}_{i}, %m')
                ins(f'br i1 %erok_{u}_{j}_{i}, label %epi_s_{u}_{j}_{i}, label %epi_n_{u}_{j}_{i}')
                a(f'epi_s_{u}_{j}_{i}:')
                ins(f'%er64_{u}_{j}_{i} = zext i32 %er_{u}_{j}_{i} to i64')
                ins(f'%eyrow_{u}_{j}_{i} = mul i64 %er64_{u}_{j}_{i}, %n64')
                ins(f'%eyidx_{u}_{j}_{i} = add i64 %eyrow_{u}_{j}_{i}, %ecol64_{j}')
                ins(f'%eyptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_{u}_{j}_{i}')
                ins(f'%eval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %eval_{u}_{j}_{i}, ptr addrspace(1) %eyptr_{u}_{j}_{i}, align 4')
                ins(f'br label %epi_n_{u}_{j}_{i}')
                a(f'epi_n_{u}_{j}_{i}:')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_u_end_{u}_{j}:')
        ins(f'br label %epi_j{j}_end')
        a(f'epi_j{j}_end:')
    ins('ret void')
    a('}')
    return '\n'.join(L)


def q8q8_tile_shim():
    """LLVM shim for workgroup-level 256x64 Q8_0 x Q8_0 WMMA tile (256 threads / 8 waves, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    # 10880 B LDS:
    #   A codes:  [0..8191]     (256 rows x 2 chunks of uint4, XOR-swizzled)
    #   B codes:  [8192..10239] (64 rows x 2 chunks of uint4, XOR-swizzled)
    #   A scales: [10240..10751] (256 f16 row scales, row-major)
    #   B scales: [10752..10879] (64 f16 col scales, row-major)
    A_SCALE = 10240
    B_CODES_I = 8192 // 16  # <4 x i32> base index
    B_SCALE = 10752
    a('@__vein_q8q8_lds = internal addrspace(3) global [10880 x i8] undef, align 16')
    a('define internal void @__vein_gpu_q8q8_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%odd = lshr i32 %lane, 4')
    ins('%nq = ashr i32 %k, 5')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    ins('%has_k = icmp sgt i32 %nq, 0')
    ins('br i1 %has_k, label %setup, label %epilogue')

    a('setup:')
    ins('%nq64 = zext i32 %nq to i64')
    ins('%q8row = mul i64 %nq64, 34')

    # A fetch: thread tid owns row row0 + tid (34 bytes per K32 block)
    ins('%arow = add i32 %row0, %tid')
    ins('%a_live = icmp slt i32 %arow, %m')
    ins('%a_safe = select i1 %a_live, i32 %arow, i32 0')
    ins('%a_safe64 = zext i32 %a_safe to i64')
    ins('%a_row_off = mul i64 %a_safe64, %q8row')
    ins('%abb = getelementptr i8, ptr addrspace(1) %al, i64 %a_row_off')
    # A LDS swizzled write pointers (idx = row*2 + (chunk xor sw), sw=(row>>2)&1)
    ins('%a_sw = and i32 %tid, 4')
    ins('%a_sw = lshr i32 %a_sw, 2') if False else None
    # compute sw from tid
    ins('%a_t4 = lshr i32 %tid, 2')
    ins('%a_sbit = and i32 %a_t4, 1')
    ins('%a_sbit1 = xor i32 %a_sbit, 1')
    ins('%a_row2 = shl i32 %tid, 1')
    ins('%a_widx0 = or i32 %a_row2, %a_sbit')
    ins('%a_widx1 = or i32 %a_row2, %a_sbit1')
    ins('%a_wptr0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_widx0')
    ins('%a_wptr1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_widx1')
    ins(f'%a_sc_off = add i32 {A_SCALE}, %a_row2')
    ins('%a_sc_ptr = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_sc_off')

    # B fetch: thread tid maps to (row=tid&63, chunk=(tid>>6)&1); duplicate load for tid>=128
    ins('%b_t64 = and i32 %tid, 63')
    ins('%b_t7 = lshr i32 %tid, 6')
    ins('%b_chunk = and i32 %b_t7, 1')
    ins('%b_col = add i32 %col0, %b_t64')
    ins('%b_live = icmp slt i32 %b_col, %n')
    ins('%b_safe = select i1 %b_live, i32 %b_col, i32 0')
    ins('%b_safe64 = zext i32 %b_safe to i64')
    ins('%b_row_off = mul i64 %b_safe64, %q8row')
    ins('%bbb = getelementptr i8, ptr addrspace(1) %bl, i64 %b_row_off')
    # B LDS swizzled write index = B_CODES_I + row*2 + (chunk xor sw)
    ins('%b_sbit_raw = lshr i32 %b_t64, 2')
    ins('%b_sbit = and i32 %b_sbit_raw, 1')
    ins('%b_schunk = xor i32 %b_chunk, %b_sbit')
    ins('%b_row2 = shl i32 %b_t64, 1')
    ins('%b_widx0 = add i32 %b_row2, %b_schunk')
    ins(f'%b_widx = add i32 %b_widx0, {B_CODES_I}')
    ins('%b_wptr = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_widx')
    ins(f'%b_sc_off = add i32 {B_SCALE}, %b_row2')
    ins('%b_sc_ptr = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_sc_off')

    # Compute read pointers
    ins('%w16 = shl i32 %wave_id, 4')
    # A fragments: row = wave*16 + u*128 + sub_lane, low/high chunks
    ins('%a_rd_row_u0 = add i32 %w16, %sub_lane')
    ins('%a_rd_row_u1 = add i32 %a_rd_row_u0, 128')
    for u in (0, 1):
        ins(f'%a_rd_swb_u{u} = lshr i32 %a_rd_row_u{u}, 2')
        ins(f'%a_rd_sw_u{u} = and i32 %a_rd_swb_u{u}, 1')
        ins(f'%a_rd_sw1_u{u} = xor i32 %a_rd_sw_u{u}, 1')
        ins(f'%a_rd_row2_u{u} = shl i32 %a_rd_row_u{u}, 1')
        ins(f'%a_rd_idx0_u{u} = add i32 %a_rd_row2_u{u}, %a_rd_sw_u{u}')
        ins(f'%a_rd_idx1_u{u} = add i32 %a_rd_row2_u{u}, %a_rd_sw1_u{u}')
        ins(f'%a_rd_ptr0_u{u} = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_rd_idx0_u{u}')
        ins(f'%a_rd_ptr1_u{u} = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_rd_idx1_u{u}')
    # B fragment pointers per token tile j
    for j in range(4):
        ins(f'%b_rd_row_j{j} = add i32 %sub_lane, {j * 16}')
        ins(f'%b_rd_swb_j{j} = lshr i32 %b_rd_row_j{j}, 2')
        ins(f'%b_rd_sw_j{j} = and i32 %b_rd_swb_j{j}, 1')
        ins(f'%b_rd_sw1_j{j} = xor i32 %b_rd_sw_j{j}, 1')
        ins(f'%b_rd_row2_j{j} = shl i32 %b_rd_row_j{j}, 1')
        ins(f'%b_rd_idx0_j{j} = add i32 %b_rd_row2_j{j}, %b_rd_sw_j{j}')
        ins(f'%b_rd_idx0b_j{j} = add i32 %b_rd_idx0_j{j}, {B_CODES_I}')
        ins(f'%b_rd_idx1_j{j} = add i32 %b_rd_row2_j{j}, %b_rd_sw1_j{j}')
        ins(f'%b_rd_idx1b_j{j} = add i32 %b_rd_idx1_j{j}, {B_CODES_I}')
        ins(f'%b_rd_ptr0_j{j} = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx0b_j{j}')
        ins(f'%b_rd_ptr1_j{j} = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx1b_j{j}')
    # A scale row pointers: for lane, rows wave*16 + u*128 + odd + 2*i
    ins('%w16_odd = add i32 %w16, %odd')
    for u in (0, 1):
        for i in range(8):
            off = u * 128 + 2 * i
            ins(f'%asc_row_u{u}_{i} = add i32 %w16_odd, {off}')
            ins(f'%asc_b_u{u}_{i} = shl i32 %asc_row_u{u}_{i}, 1')
            ins(f'%asc_off_u{u}_{i} = add i32 {A_SCALE}, %asc_b_u{u}_{i}')
            ins(f'%asc_ptr_u{u}_{i} = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u{u}_{i}')
    # B scale row pointers: row = j*16+sub_lane
    for j in range(4):
        ins(f'%bsc_row_j{j} = add i32 %sub_lane, {j * 16}')
        ins(f'%bsc_b_j{j} = shl i32 %bsc_row_j{j}, 1')
        ins(f'%bsc_off_j{j} = add i32 {B_SCALE}, %bsc_b_j{j}')
        ins(f'%bsc_ptr_j{j} = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %bsc_off_j{j}')

    # Prologue prefetch of stage 0
    ins('%a0_dp = getelementptr i8, ptr addrspace(1) %abb, i64 0')
    ins('%a0_d = load i16, ptr addrspace(1) %a0_dp, align 2')
    ins('%a0_q0p = getelementptr i8, ptr addrspace(1) %abb, i64 2')
    ins('%a0_q0 = load <4 x i32>, ptr addrspace(1) %a0_q0p, align 2')
    ins('%a0_q1p = getelementptr i8, ptr addrspace(1) %abb, i64 18')
    ins('%a0_q1 = load <4 x i32>, ptr addrspace(1) %a0_q1p, align 2')
    ins('%b0_ch64 = zext i32 %b_chunk to i64')
    ins('%b0_cho = shl i64 %b0_ch64, 4')
    ins('%b0_qoff = add i64 2, %b0_cho')
    ins('%b0_qp = getelementptr i8, ptr addrspace(1) %bbb, i64 %b0_qoff')
    ins('%b0_q = load <4 x i32>, ptr addrspace(1) %b0_qp, align 2')
    ins('%b0_sp = getelementptr i8, ptr addrspace(1) %bbb, i64 0')
    ins('%b0_s = load i16, ptr addrspace(1) %b0_sp, align 2')
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]')
    ins('%cur_a_d = phi i16 [ %a0_d, %setup ], [ %next_a_d, %stage_latch ]')
    ins('%cur_a_q0 = phi <4 x i32> [ %a0_q0, %setup ], [ %next_a_q0, %stage_latch ]')
    ins('%cur_a_q1 = phi <4 x i32> [ %a0_q1, %setup ], [ %next_a_q1, %stage_latch ]')
    ins('%cur_b_q = phi <4 x i32> [ %b0_q, %setup ], [ %next_b_q, %stage_latch ]')
    ins('%cur_b_s = phi i16 [ %b0_s, %setup ], [ %next_b_s, %stage_latch ]')
    for u in (0, 1):
        for j in range(4):
            ins(f'%acc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u{u}_{j}_out, %stage_latch ]')

    # Stage store: codes + f16 scales into LDS
    ins('%a_c0 = select i1 %a_live, <4 x i32> %cur_a_q0, <4 x i32> zeroinitializer')
    ins('%a_c1 = select i1 %a_live, <4 x i32> %cur_a_q1, <4 x i32> zeroinitializer')
    ins('store <4 x i32> %a_c0, ptr addrspace(3) %a_wptr0, align 16')
    ins('store <4 x i32> %a_c1, ptr addrspace(3) %a_wptr1, align 16')
    ins('%a_dh = bitcast i16 %cur_a_d to half')
    ins('%a_dh_lv = select i1 %a_live, half %a_dh, half 0.0')
    ins('store half %a_dh_lv, ptr addrspace(3) %a_sc_ptr, align 2')
    ins('%b_c = select i1 %b_live, <4 x i32> %cur_b_q, <4 x i32> zeroinitializer')
    ins('store <4 x i32> %b_c, ptr addrspace(3) %b_wptr, align 16')
    ins('%b_sh = bitcast i16 %cur_b_s to half')
    ins('%b_sh_lv = select i1 %b_live, half %b_sh, half 0.0')
    ins('store half %b_sh_lv, ptr addrspace(3) %b_sc_ptr, align 2')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')

    ins('%next_stage = add i32 %stage, 1')
    ins('%has_next = icmp slt i32 %next_stage, %nq')
    ins('br i1 %has_next, label %prefetch_next, label %compute_stage')

    a('prefetch_next:')
    ins('%nst64 = zext i32 %next_stage to i64')
    ins('%nblk_off = mul i64 %nst64, 34')
    ins('%na_dp = getelementptr i8, ptr addrspace(1) %abb, i64 %nblk_off')
    ins('%pf_a_d = load i16, ptr addrspace(1) %na_dp, align 2')
    ins('%na_q0o = add i64 %nblk_off, 2')
    ins('%na_q0p = getelementptr i8, ptr addrspace(1) %abb, i64 %na_q0o')
    ins('%pf_a_q0 = load <4 x i32>, ptr addrspace(1) %na_q0p, align 2')
    ins('%na_q1o = add i64 %nblk_off, 18')
    ins('%na_q1p = getelementptr i8, ptr addrspace(1) %abb, i64 %na_q1o')
    ins('%pf_a_q1 = load <4 x i32>, ptr addrspace(1) %na_q1p, align 2')
    ins('%nb_cho = add i64 %nblk_off, %b0_qoff')
    ins('%nb_qp = getelementptr i8, ptr addrspace(1) %bbb, i64 %nb_cho')
    ins('%pf_b_q = load <4 x i32>, ptr addrspace(1) %nb_qp, align 2')
    ins('%nb_sp = getelementptr i8, ptr addrspace(1) %bbb, i64 %nblk_off')
    ins('%pf_b_s = load i16, ptr addrspace(1) %nb_sp, align 2')
    ins('br label %compute_stage')

    a('compute_stage:')
    ins('%next_a_d = phi i16 [ %pf_a_d, %prefetch_next ], [ %cur_a_d, %stage_loop ]')
    ins('%next_a_q0 = phi <4 x i32> [ %pf_a_q0, %prefetch_next ], [ %cur_a_q0, %stage_loop ]')
    ins('%next_a_q1 = phi <4 x i32> [ %pf_a_q1, %prefetch_next ], [ %cur_a_q1, %stage_loop ]')
    ins('%next_b_q = phi <4 x i32> [ %pf_b_q, %prefetch_next ], [ %cur_b_q, %stage_loop ]')
    ins('%next_b_s = phi i16 [ %pf_b_s, %prefetch_next ], [ %cur_b_s, %stage_loop ]')
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')

    # Load A scale vectors (as 8 f32 values per row tile) and B scales (4 f32)
    for u in (0, 1):
        for i in range(8):
            ins(f'%adx_h_u{u}_{i} = load half, ptr addrspace(3) %asc_ptr_u{u}_{i}, align 2')
            ins(f'%adx_u{u}_{i} = fpext half %adx_h_u{u}_{i} to float')
        prev = 'poison'
        for i in range(8):
            ins(f'%adxv_u{u}_{i} = insertelement <8 x float> {prev}, float %adx_u{u}_{i}, i32 {i}')
            prev = f'%adxv_u{u}_{i}'
    for j in range(4):
        ins(f'%bsc_h_j{j} = load half, ptr addrspace(3) %bsc_ptr_j{j}, align 2')
        ins(f'%bdw_j{j} = fpext half %bsc_h_j{j} to float')

    # Load A fragments for both row tiles
    for u in (0, 1):
        ins(f'%af_lo_u{u} = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_u{u}, align 16')
        ins(f'%af_hi_u{u} = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_u{u}, align 16')

    # Compute both row tiles x 4 token tiles
    for j in range(4):
        ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
        ins(f'%bdwv0_j{j} = insertelement <8 x float> poison, float %bdw_j{j}, i32 0')
        ins(f'%bdwv_j{j} = shufflevector <8 x float> %bdwv0_j{j}, <8 x float> poison, <8 x i32> zeroinitializer')
        ins(f'%bf_lo_j{j} = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_j{j}, align 16')
        ins(f'%bf_hi_j{j} = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_j{j}, align 16')
        for u in (0, 1):
            ins(f'%dotlo_j{j}_u{u} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u{u}, i1 true, <4 x i32> %bf_lo_j{j}, <8 x i32> zeroinitializer, i1 true)')
        for u in (0, 1):
            ins(f'%doti_j{j}_u{u} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u{u}, i1 true, <4 x i32> %bf_hi_j{j}, <8 x i32> %dotlo_j{j}_u{u}, i1 true)')
            ins(f'%dotf_j{j}_u{u} = sitofp <8 x i32> %doti_j{j}_u{u} to <8 x float>')
            ins(f'%scv_j{j}_u{u} = fmul <8 x float> %adxv_u{u}_{7}, %bdwv_j{j}')
            ins(f'%prod_j{j}_u{u} = fmul <8 x float> %dotf_j{j}_u{u}, %scv_j{j}_u{u}')
            ins(f'%acc_u{u}_{j}_out = fadd <8 x float> %acc_u{u}_{j}, %prod_j{j}_u{u}')

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue: same lane mapping as q8f16 (lane half_id = row parity, sub_lane = col)
    a('epilogue:')
    for u in (0, 1):
        for j in range(4):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_out, %stage_latch ]')
    ins('%ew16 = shl i32 %wave_id, 4')
    ins('%erow_base = add i32 %row0, %ew16')
    ins('%erow_h = add i32 %erow_base, %odd')
    ins('%n64 = zext i32 %n to i64')
    ins('%n2_64 = shl i64 %n64, 1')
    for u in (0, 1):
        ins(f'%er_end_u{u} = add i32 %erow_base, {u * 128 + 15}')
        ins(f'%efull_u{u} = icmp slt i32 %er_end_u{u}, %m')
        ins(f'%er_u{u}_0 = add i32 %erow_h, {u * 128}')
        ins(f'%er64_u{u}_0 = zext i32 %er_u{u}_0 to i64')
        ins(f'%eyrow_u{u}_0 = mul i64 %er64_u{u}_0, %n64')
    for j in range(4):
        ins(f'%ecol_b{j} = add i32 %col0, {j * 16}')
        ins(f'%ecol{j} = add i32 %ecol_b{j}, %sub_lane')
        ins(f'%ecol_ok{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol64_{j} = zext i32 %ecol{j} to i64')
        ins(f'br i1 %ecol_ok{j}, label %epi_j{j}, label %epi_j{j}_end')
        a(f'epi_j{j}:')
        for u in (0, 1):
            ins(f'br i1 %efull_u{u}, label %epi_fast_{u}_{j}, label %epi_slow_{u}_{j}')
            a(f'epi_fast_{u}_{j}:')
            ins(f'%efidx_{u}_{j}_0 = add i64 %eyrow_u{u}_0, %ecol64_{j}')
            for i in range(8):
                if i > 0:
                    ins(f'%efidx_{u}_{j}_{i} = add i64 %efidx_{u}_{j}_{i-1}, %n2_64')
                ins(f'%efptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_{u}_{j}_{i}')
                ins(f'%efval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %efval_{u}_{j}_{i}, ptr addrspace(1) %efptr_{u}_{j}_{i}, align 4')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_slow_{u}_{j}:')
            for i in range(8):
                ins(f'%er_{u}_{j}_{i} = add i32 %erow_h, {u * 128 + 2 * i}')
                ins(f'%erok_{u}_{j}_{i} = icmp slt i32 %er_{u}_{j}_{i}, %m')
                ins(f'br i1 %erok_{u}_{j}_{i}, label %epi_s_{u}_{j}_{i}, label %epi_n_{u}_{j}_{i}')
                a(f'epi_s_{u}_{j}_{i}:')
                ins(f'%er64_{u}_{j}_{i} = zext i32 %er_{u}_{j}_{i} to i64')
                ins(f'%eyrow_{u}_{j}_{i} = mul i64 %er64_{u}_{j}_{i}, %n64')
                ins(f'%eyidx_{u}_{j}_{i} = add i64 %eyrow_{u}_{j}_{i}, %ecol64_{j}')
                ins(f'%eyptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_{u}_{j}_{i}')
                ins(f'%eval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %eval_{u}_{j}_{i}, ptr addrspace(1) %eyptr_{u}_{j}_{i}, align 4')
                ins(f'br label %epi_n_{u}_{j}_{i}')
                a(f'epi_n_{u}_{j}_{i}:')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_u_end_{u}_{j}:')
        ins(f'br label %epi_j{j}_end')
        a(f'epi_j{j}_end:')
    ins('ret void')
    a('}')
    return '\n'.join(L)


def q8_tile_shim():
    """LLVM shim for one 32x32 Q8_0 GEMM tile (2x2 WMMA block), f16 block scales."""
    L = []
    a = L.append
    a('define internal void @__vein_gpu_q8_tile(i64 %a, i64 %b, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %lane) #902 {')
    a('entry:')
    a('  %slot = and i32 %lane, 15')
    a('  %odd = lshr i32 %lane, 4')
    a('  %arow0 = add i32 %row0, %slot')
    a('  %arow1 = add i32 %arow0, 16')
    a('  %bcol0 = add i32 %col0, %slot')
    a('  %bcol1 = add i32 %bcol0, 16')
    a('  %aok0 = icmp slt i32 %arow0, %m')
    a('  %aok1 = icmp slt i32 %arow1, %m')
    a('  %bok0 = icmp slt i32 %bcol0, %n')
    a('  %bok1 = icmp slt i32 %bcol1, %n')
    a('  %as0 = select i1 %aok0, i32 %arow0, i32 0')
    a('  %as1 = select i1 %aok1, i32 %arow1, i32 0')
    a('  %bs0 = select i1 %bok0, i32 %bcol0, i32 0')
    a('  %bs1 = select i1 %bok1, i32 %bcol1, i32 0')
    a('  %blocks = ashr i32 %k, 5')
    a('  %blocks64 = zext i32 %blocks to i64')
    a('  %stride = mul i64 %blocks64, 34')
    for nm, val in [('ab0', '%as0'), ('ab1', '%as1'), ('bb0', '%bs0'), ('bb1', '%bs1')]:
        a(f'  %{nm}z = zext i32 {val} to i64')
        a(f'  %{nm} = mul i64 %{nm}z, %stride')
    # output row bases for rh=0,1 and i=0..7
    a('  %rbase0 = add i32 %row0, %odd')
    a('  %rbase1 = add i32 %rbase0, 16')
    for rh in (0, 1):
        for i in range(8):
            a(f'  %r{rh}_{i} = add i32 %rbase{rh}, {2*i}')
            a(f'  %rv{rh}_{i} = icmp slt i32 %r{rh}_{i}, %m')
            a(f'  %rs{rh}_{i} = select i1 %rv{rh}_{i}, i32 %r{rh}_{i}, i32 0')
            a(f'  %rz{rh}_{i} = zext i32 %rs{rh}_{i} to i64')
            a(f'  %rb{rh}_{i} = mul i64 %rz{rh}_{i}, %stride')
    a('  %al = inttoptr i64 %a to ptr addrspace(1)')
    a('  %bl = inttoptr i64 %b to ptr addrspace(1)')
    a('  %cbase = mul i32 %lane, 32')
    a('  %cp0 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %cbase')
    a('  %c1 = add i32 %cbase, 8')
    a('  %cp1 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %c1')
    a('  %c2 = add i32 %cbase, 16')
    a('  %cp2 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %c2')
    a('  %c3 = add i32 %cbase, 24')
    a('  %cp3 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %c3')
    a('  %has = icmp sgt i32 %blocks, 0')
    a('  br i1 %has, label %loop, label %zero')
    a('loop:')
    a('  %blk = phi i32 [ 0, %entry ], [ %blknext, %latch ]')
    for t in range(4):
        a(f'  %acc{t} = phi <8 x float> [ zeroinitializer, %entry ], [ %acc{t}n, %latch ]')
    a('  %blk64 = zext i32 %blk to i64')
    a('  %blkoff = mul i64 %blk64, 34')
    # B fragments and scales for both column tiles (live across row halves)
    for ch in (0, 1):
        a(f'  %bo{ch} = add i64 %bb{ch}, %blkoff')
        a(f'  %bol{ch} = add i64 %bo{ch}, 2')
        a(f'  %bop{ch} = getelementptr i8, ptr addrspace(1) %bl, i64 %bol{ch}')
        a(f'  %bwl{ch} = load <4 x i32>, ptr addrspace(1) %bop{ch}, align 2')
        a(f'  %bvl{ch} = select i1 %bok{ch}, <4 x i32> %bwl{ch}, <4 x i32> zeroinitializer')
        a(f'  %boh{ch} = add i64 %bo{ch}, 18')
        a(f'  %bhp{ch} = getelementptr i8, ptr addrspace(1) %bl, i64 %boh{ch}')
        a(f'  %bwh{ch} = load <4 x i32>, ptr addrspace(1) %bhp{ch}, align 2')
        a(f'  %bvh{ch} = select i1 %bok{ch}, <4 x i32> %bwh{ch}, <4 x i32> zeroinitializer')
        a(f'  %bsp{ch} = getelementptr i8, ptr addrspace(1) %bl, i64 %bo{ch}')
        a(f'  %bsh{ch} = load i16, ptr addrspace(1) %bsp{ch}, align 2')
        a(f'  %bshf{ch} = bitcast i16 %bsh{ch} to half')
        a(f'  %dw{ch} = fpext half %bshf{ch} to float')
    # row halves: load A fragments + scales, compute 2 tiles each
    for rh in (0, 1):
        a(f'  %ao{rh} = add i64 %ab{rh}, %blkoff')
        a(f'  %aol{rh} = add i64 %ao{rh}, 2')
        a(f'  %apl{rh} = getelementptr i8, ptr addrspace(1) %al, i64 %aol{rh}')
        a(f'  %awl{rh} = load <4 x i32>, ptr addrspace(1) %apl{rh}, align 2')
        a(f'  %avr{rh}l = select i1 %aok{rh}, <4 x i32> %awl{rh}, <4 x i32> zeroinitializer')
        a(f'  %aoh{rh} = add i64 %ao{rh}, 18')
        a(f'  %aph{rh} = getelementptr i8, ptr addrspace(1) %al, i64 %aoh{rh}')
        a(f'  %awh{rh} = load <4 x i32>, ptr addrspace(1) %aph{rh}, align 2')
        a(f'  %avr{rh}h = select i1 %aok{rh}, <4 x i32> %awh{rh}, <4 x i32> zeroinitializer')
        # A scales per output row
        for i in range(8):
            a(f'  %aso{rh}_{i} = add i64 %rb{rh}_{i}, %blkoff')
            a(f'  %asp{rh}_{i} = getelementptr i8, ptr addrspace(1) %al, i64 %aso{rh}_{i}')
            a(f'  %ash{rh}_{i} = load i16, ptr addrspace(1) %asp{rh}_{i}, align 2')
            a(f'  %ashf{rh}_{i} = bitcast i16 %ash{rh}_{i} to half')
            a(f'  %dx{rh}_{i} = fpext half %ashf{rh}_{i} to float')
        # two tiles ch=0,1
        for ch in (0, 1):
            t = rh * 2 + ch
            a(f'  %d{t}a = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %avr{rh}l, i1 true, <4 x i32> %bvl{ch}, <8 x i32> zeroinitializer, i1 true)')
            a(f'  %dot{t} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %avr{rh}h, i1 true, <4 x i32> %bvh{ch}, <8 x i32> %d{t}a, i1 true)')
            a(f'  %dotf{t} = sitofp <8 x i32> %dot{t} to <8 x float>')
            for i in range(8):
                a(f'  %sw{t}_{i} = fmul float %dx{rh}_{i}, %dw{ch}')
                prev = 'undef' if i == 0 else f'%sv{t}_{i-1}'
                a(f'  %sv{t}_{i} = insertelement <8 x float> {prev}, float %sw{t}_{i}, i32 {i}')
            a(f'  %prod{t} = fmul <8 x float> %sv{t}_7, %dotf{t}')
            a(f'  %acc{t}n = fadd <8 x float> %acc{t}, %prod{t}')
    a('  br label %latch')
    a('latch:')
    a('  %blknext = add i32 %blk, 1')
    a('  %more = icmp slt i32 %blknext, %blocks')
    a('  br i1 %more, label %loop, label %done')
    a('done:')
    for t in range(4):
        a(f'  store <8 x float> %acc{t}n, ptr addrspace(3) %cp{t}, align 4')
    a('  ret void')
    a('zero:')
    for t in range(4):
        a(f'  store <8 x float> zeroinitializer, ptr addrspace(3) %cp{t}, align 4')
    a('  ret void')
    a('}')
    return '\n'.join(L)


def q6kf16_tile_shim():
    """LLVM shim for workgroup-level 256x64 Q6_K x F16 WMMA tile (256 threads / 8 waves, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    # 26752 B LDS: s_codes (16384 B = 2 kb x 256 rows x 2 chunks x 16 B)
    #            + s_scale (2048 B = 4 planes x 256 half)
    #            + s_act   (8320 B = 8 x 65 x 16 B)
    a('@__vein_q6kf16_lds = internal addrspace(3) global [26752 x i8] undef, align 16')
    a('define internal void @__vein_gpu_q6kf16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%half_id = lshr i32 %lane, 4')
    ins('%nq = ashr i32 %k, 8')
    ins('%nstage = shl i32 %nq, 2')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    ins('%has_k = icmp sgt i32 %nstage, 0')
    ins('br i1 %has_k, label %setup, label %epilogue')

    a('setup:')
    ins('%nq64 = zext i32 %nq to i64')
    ins('%q6row = mul i64 %nq64, 210')
    ins('%k64 = zext i32 %k to i64')
    ins('%brow = shl i64 %k64, 1')

    # Weight fetch setup: thread tid owns f_row = (tid >> 1) + u*128, f_c = tid & 1
    ins('%f_row0 = lshr i32 %tid, 1')
    ins('%f_c = and i32 %tid, 1')
    ins('%f_c16 = shl i32 %f_c, 4')
    ins('%f_c16_64 = zext i32 %f_c16 to i64')
    ins('%f_c_sh0 = shl i32 %f_c, 3')       # 0 or 8
    ins('%f_c_sh1 = add i32 %f_c_sh0, 16')  # 16 or 24
    ins('%f_c256 = shl i32 %f_c, 8')
    for u in (0, 1):
        ins(f'%f_row_u{u} = add i32 %f_row0, {u * 128}')
        ins(f'%fr_u{u} = add i32 %row0, %f_row_u{u}')
        ins(f'%f_live_u{u} = icmp slt i32 %fr_u{u}, %m')
        ins(f'%fr_safe_u{u} = select i1 %f_live_u{u}, i32 %fr_u{u}, i32 0')
        ins(f'%fr64_u{u} = zext i32 %fr_safe_u{u} to i64')
        ins(f'%f_row_off_u{u} = mul i64 %fr64_u{u}, %q6row')
        ins(f'%f_base_u{u} = getelementptr i8, ptr addrspace(1) %al, i64 %f_row_off_u{u}')
        # Swizzled s_codes write pointers for kb=0 (offset 0) and kb=1 (offset 8192)
        ins(f'%f_sw_bit_u{u} = lshr i32 %f_row_u{u}, 2')
        ins(f'%f_sw_b_u{u} = and i32 %f_sw_bit_u{u}, 1')
        ins(f'%f_sw_c_u{u} = xor i32 %f_c, %f_sw_b_u{u}')
        ins(f'%f_row2_u{u} = shl i32 %f_row_u{u}, 1')
        ins(f'%f_sw_idx_u{u} = or i32 %f_row2_u{u}, %f_sw_c_u{u}')
        ins(f'%f_sw_b16_u{u} = shl i32 %f_sw_idx_u{u}, 4')
        ins(f'%f_sw_k1_u{u} = add i32 8192, %f_sw_b16_u{u}')
        ins(f'%s_codes_wr0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %f_sw_b16_u{u}')
        ins(f'%s_codes_wr1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %f_sw_k1_u{u}')
        # s_scale write pointers: 16384 + ((kb*2 + f_c)*256 + f_row_u)*2
        ins(f'%sc_idx0_u{u} = add i32 %f_c256, %f_row_u{u}')
        ins(f'%sc_b2_0_u{u} = shl i32 %sc_idx0_u{u}, 1')
        ins(f'%sc_off0_u{u} = add i32 16384, %sc_b2_0_u{u}')
        ins(f'%sc_off1_u{u} = add i32 17408, %sc_b2_0_u{u}')  # 16384 + 512*2
        ins(f'%s_scale_wr0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %sc_off0_u{u}')
        ins(f'%s_scale_wr1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %sc_off1_u{u}')

    # Activation fetch setup: 2 x 16-byte chunks per thread -> 64 tokens x 64 halfs
    for i in (0, 1):
        ins(f'%achk{i} = add i32 %tid, {i * 256}')
        ins(f'%at{i} = lshr i32 %achk{i}, 3')
        ins(f'%asub{i} = and i32 %achk{i}, 7')
        ins(f'%acol{i} = add i32 %col0, %at{i}')
        ins(f'%alive{i} = icmp slt i32 %acol{i}, %n')
        ins(f'%acols{i} = select i1 %alive{i}, i32 %acol{i}, i32 0')
        ins(f'%acol64_{i} = zext i32 %acols{i} to i64')
        ins(f'%abrow{i} = mul i64 %acol64_{i}, %brow')
        ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
        ins(f'%asub64_{i} = zext i32 %asub16_{i} to i64')
        ins(f'%aboff{i} = add i64 %abrow{i}, %asub64_{i}')
        ins(f'%abase{i} = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff{i}')
        ins(f'%aslot_m{i} = mul i32 %asub{i}, 65')
        ins(f'%aslot{i} = add i32 %aslot_m{i}, %at{i}')
        ins(f'%aslot16_{i} = shl i32 %aslot{i}, 4')
        ins(f'%act_boff{i} = add i32 18432, %aslot16_{i}')
        ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %act_boff{i}')

    # Compute-side LDS read pointers (half-wave A sharing)
    ins('%w16 = shl i32 %wave_id, 4')
    ins('%c_row_base = add i32 %w16, %sub_lane')
    ins('%half_xor = xor i32 %half_id, 1')
    ins('%b_first_q = mul i32 %half_id, 2080')
    ins('%b_second_q = mul i32 %half_xor, 2080')
    ins('%sub16 = shl i32 %sub_lane, 4')
    ins('%b_first_base = add i32 %b_first_q, %sub16')
    ins('%b_second_base = add i32 %b_second_q, %sub16')
    ins('%half256 = shl i32 %half_id, 8')
    for u in (0, 1):
        ins(f'%c_row_u{u} = add i32 %c_row_base, {u * 128}')
        ins(f'%c_sw_bit_u{u} = lshr i32 %c_row_u{u}, 2')
        ins(f'%c_sw_u{u} = and i32 %c_sw_bit_u{u}, 1')
        ins(f'%c_sw_h_u{u} = xor i32 %c_sw_u{u}, %half_id')
        ins(f'%c_row2_u{u} = shl i32 %c_row_u{u}, 1')
        ins(f'%c_idx_u{u} = or i32 %c_row2_u{u}, %c_sw_h_u{u}')
        ins(f'%c_b16_u{u} = shl i32 %c_idx_u{u}, 4')
        ins(f'%c_k1_u{u} = add i32 8192, %c_b16_u{u}')
        ins(f'%s_codes_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_b16_u{u}')
        ins(f'%s_codes_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_k1_u{u}')
        ins(f'%c_sc_idx_u{u} = add i32 %half256, %c_row_u{u}')
        ins(f'%c_sc_b2_u{u} = shl i32 %c_sc_idx_u{u}, 1')
        ins(f'%c_sc0_off_u{u} = add i32 16384, %c_sc_b2_u{u}')
        ins(f'%c_sc1_off_u{u} = add i32 17408, %c_sc_b2_u{u}')
        ins(f'%s_scale_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_sc0_off_u{u}')
        ins(f'%s_scale_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_sc1_off_u{u}')
    ins('%magic2 = bitcast i32 -467606496 to <2 x half>')  # 0xE420E420 = <-1056.0h, -1056.0h>

    # Prologue prefetch of stage 0 (qb=0, s=0, hb=0)
    ins('%ql1_off0 = add i64 32, %f_c16_64')
    ins('%qh_off0 = add i64 128, %f_c16_64')
    for u in (0, 1):
        ins(f'%sc0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 192')
        ins(f'%sc0_u{u} = load <4 x i32>, ptr addrspace(1) %sc0_ptr_u{u}, align 2')
        ins(f'%d0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 208')
        ins(f'%d0_i16_u{u} = load i16, ptr addrspace(1) %d0_ptr_u{u}, align 2')
        ins(f'%ql0_ptr0_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %f_c16_64')
        ins(f'%ql0_0_u{u} = load <4 x i32>, ptr addrspace(1) %ql0_ptr0_u{u}, align 2')
        ins(f'%ql1_ptr0_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %ql1_off0')
        ins(f'%ql1_0_u{u} = load <4 x i32>, ptr addrspace(1) %ql1_ptr0_u{u}, align 2')
        ins(f'%qh_ptr0_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %qh_off0')
        ins(f'%qh_0_u{u} = load <4 x i32>, ptr addrspace(1) %qh_ptr0_u{u}, align 2')
    for i in (0, 1):
        ins(f'%ad0_{i} = load <4 x i32>, ptr addrspace(1) %abase{i}, align 16')
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]')
    for u in (0, 1):
        ins(f'%cur_sc_u{u} = phi <4 x i32> [ %sc0_u{u}, %setup ], [ %next_sc_u{u}, %stage_latch ]')
        ins(f'%cur_d_u{u} = phi i16 [ %d0_i16_u{u}, %setup ], [ %next_d_u{u}, %stage_latch ]')
        ins(f'%cur_ql0_u{u} = phi <4 x i32> [ %ql0_0_u{u}, %setup ], [ %next_ql0_u{u}, %stage_latch ]')
        ins(f'%cur_ql1_u{u} = phi <4 x i32> [ %ql1_0_u{u}, %setup ], [ %next_ql1_u{u}, %stage_latch ]')
        ins(f'%cur_qh_u{u} = phi <4 x i32> [ %qh_0_u{u}, %setup ], [ %next_qh_u{u}, %stage_latch ]')
    for i in (0, 1):
        ins(f'%cur_ad{i} = phi <4 x i32> [ %ad0_{i}, %setup ], [ %next_ad{i}, %stage_latch ]')
    for u in (0, 1):
        for j in range(4):
            ins(f'%acc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u{u}_{j}_k1, %stage_latch ]')

    # 1. Commit unpacked 6-bit codes (0..63), f16 scales, and activations to LDS
    ins('%s = and i32 %stage, 3')
    ins('%half_s = and i32 %stage, 1')
    ins('%sh_ql = shl i32 %half_s, 2')       # 0 or 4
    ins('%sh_qh0 = shl i32 %half_s, 2')      # 0 or 4
    ins('%sh_qh1 = add i32 %sh_qh0, 2')      # 2 or 6
    ins('%vsh_ql0 = insertelement <4 x i32> poison, i32 %sh_ql, i32 0')
    ins('%vsh_ql = shufflevector <4 x i32> %vsh_ql0, <4 x i32> poison, <4 x i32> zeroinitializer')
    ins('%vsh_qh0_0 = insertelement <4 x i32> poison, i32 %sh_qh0, i32 0')
    ins('%vsh_qh0 = shufflevector <4 x i32> %vsh_qh0_0, <4 x i32> poison, <4 x i32> zeroinitializer')
    ins('%vsh_qh1_0 = insertelement <4 x i32> poison, i32 %sh_qh1, i32 0')
    ins('%vsh_qh1 = shufflevector <4 x i32> %vsh_qh1_0, <4 x i32> poison, <4 x i32> zeroinitializer')
    mask0f = '<i32 252645135, i32 252645135, i32 252645135, i32 252645135>'
    mask03 = '<i32 50529027, i32 50529027, i32 50529027, i32 50529027>'
    sh4v = '<i32 4, i32 4, i32 4, i32 4>'
    for u in (0, 1):
        ins(f'%ql0_s_u{u} = lshr <4 x i32> %cur_ql0_u{u}, %vsh_ql')
        ins(f'%ql0_m_u{u} = and <4 x i32> %ql0_s_u{u}, {mask0f}')
        ins(f'%qh0_s_u{u} = lshr <4 x i32> %cur_qh_u{u}, %vsh_qh0')
        ins(f'%qh0_m_u{u} = and <4 x i32> %qh0_s_u{u}, {mask03}')
        ins(f'%qh0_hi_u{u} = shl <4 x i32> %qh0_m_u{u}, {sh4v}')
        ins(f'%code0_u{u} = or <4 x i32> %ql0_m_u{u}, %qh0_hi_u{u}')
        ins(f'store <4 x i32> %code0_u{u}, ptr addrspace(3) %s_codes_wr0_u{u}, align 16')

        ins(f'%ql1_s_u{u} = lshr <4 x i32> %cur_ql1_u{u}, %vsh_ql')
        ins(f'%ql1_m_u{u} = and <4 x i32> %ql1_s_u{u}, {mask0f}')
        ins(f'%qh1_s_u{u} = lshr <4 x i32> %cur_qh_u{u}, %vsh_qh1')
        ins(f'%qh1_m_u{u} = and <4 x i32> %qh1_s_u{u}, {mask03}')
        ins(f'%qh1_hi_u{u} = shl <4 x i32> %qh1_m_u{u}, {sh4v}')
        ins(f'%code1_u{u} = or <4 x i32> %ql1_m_u{u}, %qh1_hi_u{u}')
        ins(f'store <4 x i32> %code1_u{u}, ptr addrspace(3) %s_codes_wr1_u{u}, align 16')

        ins(f'%dh_u{u} = bitcast i16 %cur_d_u{u} to half')
        ins(f'%df_u{u} = fpext half %dh_u{u} to float')
        ins(f'%scw_u{u} = extractelement <4 x i32> %cur_sc_u{u}, i32 %s')
        ins(f'%sc0_sh_u{u} = lshr i32 %scw_u{u}, %f_c_sh0')
        ins(f'%sc0_i8_u{u} = trunc i32 %sc0_sh_u{u} to i8')
        ins(f'%sc0_f_u{u} = sitofp i8 %sc0_i8_u{u} to float')
        ins(f'%scl0_f_u{u} = fmul float %df_u{u}, %sc0_f_u{u}')
        ins(f'%scl0_lv_u{u} = select i1 %f_live_u{u}, float %scl0_f_u{u}, float 0.0')
        ins(f'%scl0_h_u{u} = fptrunc float %scl0_lv_u{u} to half')
        ins(f'store half %scl0_h_u{u}, ptr addrspace(3) %s_scale_wr0_u{u}, align 2')

        ins(f'%sc1_sh_u{u} = lshr i32 %scw_u{u}, %f_c_sh1')
        ins(f'%sc1_i8_u{u} = trunc i32 %sc1_sh_u{u} to i8')
        ins(f'%sc1_f_u{u} = sitofp i8 %sc1_i8_u{u} to float')
        ins(f'%scl1_f_u{u} = fmul float %df_u{u}, %sc1_f_u{u}')
        ins(f'%scl1_lv_u{u} = select i1 %f_live_u{u}, float %scl1_f_u{u}, float 0.0')
        ins(f'%scl1_h_u{u} = fptrunc float %scl1_lv_u{u} to half')
        ins(f'store half %scl1_h_u{u}, ptr addrspace(3) %s_scale_wr1_u{u}, align 2')
    for i in (0, 1):
        ins(f'%cur_ad_m{i} = select i1 %alive{i}, <4 x i32> %cur_ad{i}, <4 x i32> zeroinitializer')
        ins(f'store <4 x i32> %cur_ad_m{i}, ptr addrspace(3) %s_act_wr{i}, align 16')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')

    # 2. Prefetch next stage into registers (weights only reload on even stages; scales only on s==0)
    ins('%next_stage = add i32 %stage, 1')
    ins('%has_next = icmp slt i32 %next_stage, %nstage')
    ins('br i1 %has_next, label %prefetch_next, label %compute_stage')

    a('prefetch_next:')
    ins('%nqb = lshr i32 %next_stage, 2')
    ins('%ns = and i32 %next_stage, 3')
    ins('%nhb = lshr i32 %ns, 1')
    ins('%nhalf_s = and i32 %ns, 1')
    ins('%nqb64 = zext i32 %nqb to i64')
    ins('%nblk_off = mul i64 %nqb64, 210')
    ins('%need_sc = icmp eq i32 %ns, 0')
    ins('br i1 %need_sc, label %pf_sc, label %pf_chk_q')

    a('pf_sc:')
    ins('%nsc_off = add i64 %nblk_off, 192')
    ins('%nd_off = add i64 %nblk_off, 208')
    for u in (0, 1):
        ins(f'%nsc_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nsc_off')
        ins(f'%nsc_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nsc_ptr_u{u}, align 2')
        ins(f'%nd_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nd_off')
        ins(f'%nd_ld_u{u} = load i16, ptr addrspace(1) %nd_ptr_u{u}, align 2')
    ins('br label %pf_chk_q')

    a('pf_chk_q:')
    for u in (0, 1):
        ins(f'%pf_sc_u{u} = phi <4 x i32> [ %nsc_ld_u{u}, %pf_sc ], [ %cur_sc_u{u}, %prefetch_next ]')
        ins(f'%pf_d_u{u} = phi i16 [ %nd_ld_u{u}, %pf_sc ], [ %cur_d_u{u}, %prefetch_next ]')
    ins('%need_q = icmp eq i32 %nhalf_s, 0')
    ins('br i1 %need_q, label %pf_q, label %pf_act')

    a('pf_q:')
    ins('%nhb64 = zext i32 %nhb to i64')
    ins('%nql_hb = shl i64 %nhb64, 6')   # nhb * 64
    ins('%nqh_hb = shl i64 %nhb64, 5')   # nhb * 32
    ins('%nql0_a = add i64 %nblk_off, %nql_hb')
    ins('%nql0_off = add i64 %nql0_a, %f_c16_64')
    ins('%nql1_off = add i64 %nql0_off, 32')
    ins('%nqh_a = add i64 %nblk_off, 128')
    ins('%nqh_b = add i64 %nqh_a, %nqh_hb')
    ins('%nqh_off = add i64 %nqh_b, %f_c16_64')
    for u in (0, 1):
        ins(f'%nql0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nql0_off')
        ins(f'%nql0_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nql0_ptr_u{u}, align 2')
        ins(f'%nql1_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nql1_off')
        ins(f'%nql1_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nql1_ptr_u{u}, align 2')
        ins(f'%nqh_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nqh_off')
        ins(f'%nqh_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nqh_ptr_u{u}, align 2')
    ins('br label %pf_act')

    a('pf_act:')
    for u in (0, 1):
        ins(f'%pf_ql0_u{u} = phi <4 x i32> [ %nql0_ld_u{u}, %pf_q ], [ %cur_ql0_u{u}, %pf_chk_q ]')
        ins(f'%pf_ql1_u{u} = phi <4 x i32> [ %nql1_ld_u{u}, %pf_q ], [ %cur_ql1_u{u}, %pf_chk_q ]')
        ins(f'%pf_qh_u{u} = phi <4 x i32> [ %nqh_ld_u{u}, %pf_q ], [ %cur_qh_u{u}, %pf_chk_q ]')
    ins('%nst64 = zext i32 %next_stage to i64')
    ins('%nact_off = shl i64 %nst64, 7')
    for i in (0, 1):
        ins(f'%nab_ptr{i} = getelementptr i8, ptr addrspace(1) %abase{i}, i64 %nact_off')
        ins(f'%pf_ad{i} = load <4 x i32>, ptr addrspace(1) %nab_ptr{i}, align 16')
    ins('br label %compute_stage')

    a('compute_stage:')
    for u in (0, 1):
        ins(f'%next_sc_u{u} = phi <4 x i32> [ %pf_sc_u{u}, %pf_act ], [ %cur_sc_u{u}, %stage_loop ]')
        ins(f'%next_d_u{u} = phi i16 [ %pf_d_u{u}, %pf_act ], [ %cur_d_u{u}, %stage_loop ]')
        ins(f'%next_ql0_u{u} = phi <4 x i32> [ %pf_ql0_u{u}, %pf_act ], [ %cur_ql0_u{u}, %stage_loop ]')
        ins(f'%next_ql1_u{u} = phi <4 x i32> [ %pf_ql1_u{u}, %pf_act ], [ %cur_ql1_u{u}, %stage_loop ]')
        ins(f'%next_qh_u{u} = phi <4 x i32> [ %pf_qh_u{u}, %pf_act ], [ %cur_qh_u{u}, %stage_loop ]')
    for i in (0, 1):
        ins(f'%next_ad{i} = phi <4 x i32> [ %pf_ad{i}, %pf_act ], [ %cur_ad{i}, %stage_loop ]')
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')

    # 3. Compute: half-wave A sharing on unpacked 6-bit codes (0..63) with magic -1056.0h
    for kb in (0, 1):
        for u in (0, 1):
            ins(f'%raw_u{u}_k{kb} = load <4 x i32>, ptr addrspace(3) %s_codes_rd{kb}_u{u}, align 16')
            ins(f'%sch_u{u}_k{kb} = load half, ptr addrspace(3) %s_scale_rd{kb}_u{u}, align 2')
            ins(f'%scv0_u{u}_k{kb} = insertelement <2 x half> poison, half %sch_u{u}_k{kb}, i32 0')
            ins(f'%scale2_u{u}_k{kb} = shufflevector <2 x half> %scv0_u{u}_k{kb}, <2 x half> poison, <2 x i32> zeroinitializer')
            prev_own = 'poison'
            prev_peer = 'poison'
            for wi in range(4):
                ins(f'%rw_u{u}_k{kb}_{wi} = extractelement <4 x i32> %raw_u{u}_k{kb}, i32 {wi}')
                ins(f'%p0_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw_u{u}_k{kb}_{wi}, i32 1684300900, i32 17104900)')
                ins(f'%p1_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw_u{u}_k{kb}_{wi}, i32 1684300900, i32 50790918)')
                ins(f'%p0h_u{u}_k{kb}_{wi} = bitcast i32 %p0_u{u}_k{kb}_{wi} to <2 x half>')
                ins(f'%p1h_u{u}_k{kb}_{wi} = bitcast i32 %p1_u{u}_k{kb}_{wi} to <2 x half>')
                ins(f'%q0_u{u}_k{kb}_{wi} = fadd <2 x half> %p0h_u{u}_k{kb}_{wi}, %magic2')
                ins(f'%q1_u{u}_k{kb}_{wi} = fadd <2 x half> %p1h_u{u}_k{kb}_{wi}, %magic2')
                ins(f'%h0_u{u}_k{kb}_{wi} = fmul <2 x half> %q0_u{u}_k{kb}_{wi}, %scale2_u{u}_k{kb}')
                ins(f'%h1_u{u}_k{kb}_{wi} = fmul <2 x half> %q1_u{u}_k{kb}_{wi}, %scale2_u{u}_k{kb}')
                ins(f'%u0_u{u}_k{kb}_{wi} = bitcast <2 x half> %h0_u{u}_k{kb}_{wi} to i32')
                ins(f'%u1_u{u}_k{kb}_{wi} = bitcast <2 x half> %h1_u{u}_k{kb}_{wi} to i32')
                ins(f'%pu0_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u{u}_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                ins(f'%pu1_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u{u}_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                ins(f'%aown_u{u}_k{kb}_{2*wi} = insertelement <8 x i32> {prev_own}, i32 %u0_u{u}_k{kb}_{wi}, i32 {2*wi}')
                ins(f'%aown_u{u}_k{kb}_{2*wi+1} = insertelement <8 x i32> %aown_u{u}_k{kb}_{2*wi}, i32 %u1_u{u}_k{kb}_{wi}, i32 {2*wi+1}')
                ins(f'%apeer_u{u}_k{kb}_{2*wi} = insertelement <8 x i32> {prev_peer}, i32 %pu0_u{u}_k{kb}_{wi}, i32 {2*wi}')
                ins(f'%apeer_u{u}_k{kb}_{2*wi+1} = insertelement <8 x i32> %apeer_u{u}_k{kb}_{2*wi}, i32 %pu1_u{u}_k{kb}_{wi}, i32 {2*wi+1}')
                prev_own = f'%aown_u{u}_k{kb}_{2*wi+1}'
                prev_peer = f'%apeer_u{u}_k{kb}_{2*wi+1}'
            ins(f'%a_lo_u{u}_k{kb} = bitcast <8 x i32> {prev_own} to <16 x half>')
            ins(f'%a_hi_u{u}_k{kb} = bitcast <8 x i32> {prev_peer} to <16 x half>')

        for j in range(4):
            ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
            base_off = 18432 + (kb * 4 * 65 + j * 16) * 16
            for qi, (bbase, qoff) in enumerate((('%b_first_base', 0), ('%b_first_base', 1040),
                                                ('%b_second_base', 0), ('%b_second_base', 1040))):
                ins(f'%boff_k{kb}_{j}_{qi} = add i32 {bbase}, {base_off + qoff}')
                ins(f'%bptr_k{kb}_{j}_{qi} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %boff_k{kb}_{j}_{qi}')
                ins(f'%bv_k{kb}_{j}_{qi} = load <4 x i32>, ptr addrspace(3) %bptr_k{kb}_{j}_{qi}, align 16')
            ins(f'%blo_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_0, <4 x i32> %bv_k{kb}_{j}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%bhi_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_2, <4 x i32> %bv_k{kb}_{j}_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%b_lo_k{kb}_{j} = bitcast <8 x i32> %blo_u_k{kb}_{j} to <16 x half>')
            ins(f'%b_hi_k{kb}_{j} = bitcast <8 x i32> %bhi_u_k{kb}_{j} to <16 x half>')
            for u in (0, 1):
                prev_acc = f'%acc_u{u}_{j}' if kb == 0 else f'%acc_u{u}_{j}_k0'
                ins(f'%acc_u{u}_{j}_k{kb}_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u{u}_k{kb}, <16 x half> %b_lo_k{kb}_{j}, <8 x float> {prev_acc})')
            for u in (0, 1):
                ins(f'%acc_u{u}_{j}_k{kb} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u{u}_k{kb}, <16 x half> %b_hi_k{kb}_{j}, <8 x float> %acc_u{u}_{j}_k{kb}_m)')

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue: coalesced 64-byte row stores with interior fast path
    a('epilogue:')
    for u in (0, 1):
        for j in range(4):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_k1, %stage_latch ]')
    ins('%ew16 = shl i32 %wave_id, 4')
    ins('%erow_base = add i32 %row0, %ew16')
    ins('%erow_h = add i32 %erow_base, %half_id')
    ins('%n64 = zext i32 %n to i64')
    ins('%n2_64 = shl i64 %n64, 1')
    for u in (0, 1):
        ins(f'%er_end_u{u} = add i32 %erow_base, {u * 128 + 15}')
        ins(f'%efull_u{u} = icmp slt i32 %er_end_u{u}, %m')
        ins(f'%er_u{u}_0 = add i32 %erow_h, {u * 128}')
        ins(f'%er64_u{u}_0 = zext i32 %er_u{u}_0 to i64')
        ins(f'%eyrow_u{u}_0 = mul i64 %er64_u{u}_0, %n64')
    for j in range(4):
        ins(f'%ecol_b{j} = add i32 %col0, {j * 16}')
        ins(f'%ecol{j} = add i32 %ecol_b{j}, %sub_lane')
        ins(f'%ecol_ok{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol64_{j} = zext i32 %ecol{j} to i64')
        ins(f'br i1 %ecol_ok{j}, label %epi_j{j}, label %epi_j{j}_end')
        a(f'epi_j{j}:')
        for u in (0, 1):
            ins(f'br i1 %efull_u{u}, label %epi_fast_{u}_{j}, label %epi_slow_{u}_{j}')
            a(f'epi_fast_{u}_{j}:')
            ins(f'%efidx_{u}_{j}_0 = add i64 %eyrow_u{u}_0, %ecol64_{j}')
            for i in range(8):
                if i > 0:
                    ins(f'%efidx_{u}_{j}_{i} = add i64 %efidx_{u}_{j}_{i-1}, %n2_64')
                ins(f'%efptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_{u}_{j}_{i}')
                ins(f'%efval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %efval_{u}_{j}_{i}, ptr addrspace(1) %efptr_{u}_{j}_{i}, align 4')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_slow_{u}_{j}:')
            for i in range(8):
                ins(f'%er_{u}_{j}_{i} = add i32 %erow_h, {u * 128 + 2 * i}')
                ins(f'%erok_{u}_{j}_{i} = icmp slt i32 %er_{u}_{j}_{i}, %m')
                ins(f'br i1 %erok_{u}_{j}_{i}, label %epi_s_{u}_{j}_{i}, label %epi_n_{u}_{j}_{i}')
                a(f'epi_s_{u}_{j}_{i}:')
                ins(f'%er64_{u}_{j}_{i} = zext i32 %er_{u}_{j}_{i} to i64')
                ins(f'%eyrow_{u}_{j}_{i} = mul i64 %er64_{u}_{j}_{i}, %n64')
                ins(f'%eyidx_{u}_{j}_{i} = add i64 %eyrow_{u}_{j}_{i}, %ecol64_{j}')
                ins(f'%eyptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_{u}_{j}_{i}')
                ins(f'%eval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %eval_{u}_{j}_{i}, ptr addrspace(1) %eyptr_{u}_{j}_{i}, align 4')
                ins(f'br label %epi_n_{u}_{j}_{i}')
                a(f'epi_n_{u}_{j}_{i}:')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_u_end_{u}_{j}:')
        ins(f'br label %epi_j{j}_end')
        a(f'epi_j{j}_end:')
    ins('ret void')
    a('}')
    return '\n'.join(L)


def q5kf16_tile_shim():
    """LLVM shim for workgroup-level 256x64 Q5_K x F16 WMMA tile (256 threads / 8 waves, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    # 26752 B LDS:
    #   s_codes: [0..16383]     (16384 B = 256 rows x 4 chunks of uint4: [row][kb][swizzled f_c])
    #   s_scale: [16384..18431] (2048 B = 2 kb planes x 256 u32 <scale_half, bias_half>)
    #   s_act:   [18432..26751] (8320 B = 8 x 65 x 16 B)
    a('@__vein_q5kf16_lds = internal addrspace(3) global [26752 x i8] undef, align 16')
    a('define internal void @__vein_gpu_q5kf16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%half_id = lshr i32 %lane, 4')
    ins('%nq = ashr i32 %k, 8')
    ins('%nstage = shl i32 %nq, 2')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    ins('%has_k = icmp sgt i32 %nstage, 0')
    ins('br i1 %has_k, label %setup, label %epilogue')

    a('setup:')
    ins('%nq64 = zext i32 %nq to i64')
    ins('%q5row = mul i64 %nq64, 176')
    ins('%k64 = zext i32 %k to i64')
    ins('%brow = shl i64 %k64, 1')

    # Weight fetch setup: thread tid fetches 16-byte chunk f_c = tid & 1 of rows (tid >> 1) + u*128
    ins('%f_row0 = lshr i32 %tid, 1')
    ins('%f_c = and i32 %tid, 1')
    ins('%f_c16 = shl i32 %f_c, 4')
    ins('%f_c16_64 = zext i32 %f_c16 to i64')
    ins('%f_c256 = shl i32 %f_c, 8')
    for u in (0, 1):
        ins(f'%f_row_u{u} = add i32 %f_row0, {u * 128}')
        ins(f'%fr_u{u} = add i32 %row0, %f_row_u{u}')
        ins(f'%f_live_u{u} = icmp slt i32 %fr_u{u}, %m')
        ins(f'%fr_safe_u{u} = select i1 %f_live_u{u}, i32 %fr_u{u}, i32 0')
        ins(f'%fr64_u{u} = zext i32 %fr_safe_u{u} to i64')
        ins(f'%f_row_off_u{u} = mul i64 %fr64_u{u}, %q5row')
        ins(f'%f_base_u{u} = getelementptr i8, ptr addrspace(1) %al, i64 %f_row_off_u{u}')
        # Swizzled s_codes write pointers for kb=0 and kb=1
        ins(f'%f_sw_bit_u{u} = lshr i32 %f_row_u{u}, 2')
        ins(f'%f_sw_b_u{u} = and i32 %f_sw_bit_u{u}, 1')
        ins(f'%f_sw_c_u{u} = xor i32 %f_c, %f_sw_b_u{u}')
        ins(f'%f_row4_u{u} = shl i32 %f_row_u{u}, 2')
        ins(f'%f_idx0_u{u} = add i32 %f_row4_u{u}, %f_sw_c_u{u}')
        ins(f'%f_idx1_u{u} = add i32 %f_idx0_u{u}, 2')
        ins(f'%f_b0_u{u} = shl i32 %f_idx0_u{u}, 4')
        ins(f'%f_b1_u{u} = shl i32 %f_idx1_u{u}, 4')
        ins(f'%s_codes_wr0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %f_b0_u{u}')
        ins(f'%s_codes_wr1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %f_b1_u{u}')
        # s_scale write pointer (16384 + (f_c*256 + f_row_u)*4)
        ins(f'%sc_idx_u{u} = add i32 %f_c256, %f_row_u{u}')
        ins(f'%sc_b4_u{u} = shl i32 %sc_idx_u{u}, 2')
        ins(f'%sc_boff_u{u} = add i32 16384, %sc_b4_u{u}')
        ins(f'%s_scale_wr_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %sc_boff_u{u}')

    # Activation fetch setup: 2 x 16-byte chunks per thread -> 64 tokens x 64 halfs
    for i in (0, 1):
        ins(f'%achk{i} = add i32 %tid, {i * 256}')
        ins(f'%at{i} = lshr i32 %achk{i}, 3')
        ins(f'%asub{i} = and i32 %achk{i}, 7')
        ins(f'%acol{i} = add i32 %col0, %at{i}')
        ins(f'%alive{i} = icmp slt i32 %acol{i}, %n')
        ins(f'%acols{i} = select i1 %alive{i}, i32 %acol{i}, i32 0')
        ins(f'%acol64_{i} = zext i32 %acols{i} to i64')
        ins(f'%abrow{i} = mul i64 %acol64_{i}, %brow')
        ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
        ins(f'%asub64_{i} = zext i32 %asub16_{i} to i64')
        ins(f'%aboff{i} = add i64 %abrow{i}, %asub64_{i}')
        ins(f'%abase{i} = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff{i}')
        ins(f'%aslot_m{i} = mul i32 %asub{i}, 65')
        ins(f'%aslot{i} = add i32 %aslot_m{i}, %at{i}')
        ins(f'%aslot16_{i} = shl i32 %aslot{i}, 4')
        ins(f'%act_boff{i} = add i32 18432, %aslot16_{i}')
        ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %act_boff{i}')

    # Compute-side LDS read pointers for this wave's 2 row-tiles (32 rows).
    ins('%w16 = shl i32 %wave_id, 4')
    ins('%c_row_base = add i32 %w16, %sub_lane')
    ins('%half_xor = xor i32 %half_id, 1')
    ins('%b_first_q = mul i32 %half_id, 2080')   # half_id * 2 * 65 * 16
    ins('%b_second_q = mul i32 %half_xor, 2080') # (half_id ^ 1) * 2 * 65 * 16
    ins('%sub16 = shl i32 %sub_lane, 4')
    ins('%b_first_base = add i32 %b_first_q, %sub16')
    ins('%b_second_base = add i32 %b_second_q, %sub16')
    for u in (0, 1):
        ins(f'%c_row_u{u} = add i32 %c_row_base, {u * 128}')
        ins(f'%c_sw_bit_u{u} = lshr i32 %c_row_u{u}, 2')
        ins(f'%c_sw_u{u} = and i32 %c_sw_bit_u{u}, 1')
        ins(f'%c_sw_h_u{u} = xor i32 %c_sw_u{u}, %half_id')
        ins(f'%c_row4_u{u} = shl i32 %c_row_u{u}, 2')
        ins(f'%c_idx0_u{u} = add i32 %c_row4_u{u}, %c_sw_h_u{u}')
        ins(f'%c_idx1_u{u} = add i32 %c_idx0_u{u}, 2')
        ins(f'%c_b0_u{u} = shl i32 %c_idx0_u{u}, 4')
        ins(f'%c_b1_u{u} = shl i32 %c_idx1_u{u}, 4')
        ins(f'%s_codes_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_b0_u{u}')
        ins(f'%s_codes_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_b1_u{u}')
        ins(f'%c_row4b_u{u} = shl i32 %c_row_u{u}, 2')
        ins(f'%c_sc0_off_u{u} = add i32 16384, %c_row4b_u{u}')
        ins(f'%c_sc1_off_u{u} = add i32 17408, %c_row4b_u{u}')  # 16384 + 256*4
        ins(f'%s_scale_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_sc0_off_u{u}')
        ins(f'%s_scale_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_sc1_off_u{u}')
    ins('%magic2 = bitcast i32 -469703680 to <2 x half>')  # 0xE400E400 = <-1024.0h, -1024.0h>

    # Prologue prefetch of stage 0 (qb=0, g=0)
    ins('%fc0_off = add i32 3, %f_c')
    ins('%fc0_b = shl i32 %fc0_off, 4')
    ins('%fc0_b64 = zext i32 %fc0_b to i64')
    ins('%qh0_off = add i64 16, %f_c16_64')
    for u in (0, 1):
        ins(f'%hdr0_u{u} = load <4 x i32>, ptr addrspace(1) %f_base_u{u}, align 16')
        ins(f'%qh0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %qh0_off')
        ins(f'%qh0_u{u} = load <4 x i32>, ptr addrspace(1) %qh0_ptr_u{u}, align 16')
        ins(f'%fc0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %fc0_b64')
        ins(f'%fc0_u{u} = load <4 x i32>, ptr addrspace(1) %fc0_ptr_u{u}, align 16')
    for i in (0, 1):
        ins(f'%ad0_{i} = load <4 x i32>, ptr addrspace(1) %abase{i}, align 16')
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]')
    for u in (0, 1):
        ins(f'%cur_hdr_u{u} = phi <4 x i32> [ %hdr0_u{u}, %setup ], [ %next_hdr_u{u}, %stage_latch ]')
        ins(f'%cur_qh_u{u} = phi <4 x i32> [ %qh0_u{u}, %setup ], [ %next_qh_u{u}, %stage_latch ]')
        ins(f'%cur_fc_u{u} = phi <4 x i32> [ %fc0_u{u}, %setup ], [ %next_fc_u{u}, %stage_latch ]')
    for i in (0, 1):
        ins(f'%cur_ad{i} = phi <4 x i32> [ %ad0_{i}, %setup ], [ %next_ad{i}, %stage_latch ]')
    for u in (0, 1):
        for j in range(4):
            ins(f'%acc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u{u}_{j}_k1, %stage_latch ]')

    # 1. Commit current stage's 5-bit codes, decoded scale_bias, and activations to LDS
    ins('%g = and i32 %stage, 3')
    ins('%g2 = shl i32 %g, 1')
    ins('%g2p1 = add i32 %g2, 1')
    ins('%vg2_0 = insertelement <4 x i32> poison, i32 %g2, i32 0')
    ins('%vg2 = shufflevector <4 x i32> %vg2_0, <4 x i32> poison, <4 x i32> zeroinitializer')
    ins('%vg2p1_0 = insertelement <4 x i32> poison, i32 %g2p1, i32 0')
    ins('%vg2p1 = shufflevector <4 x i32> %vg2p1_0, <4 x i32> poison, <4 x i32> zeroinitializer')
    ins('%sb32 = or i32 %g2, %f_c')
    ins('%sb_lo2 = and i32 %sb32, 3')
    ins('%sb_sh = shl i32 %sb_lo2, 3')
    ins('%is_hi = icmp uge i32 %sb32, 4')
    mask0f = '<i32 252645135, i32 252645135, i32 252645135, i32 252645135>'
    mask01 = '<i32 16843009, i32 16843009, i32 16843009, i32 16843009>'
    sh4v = '<i32 4, i32 4, i32 4, i32 4>'
    for u in (0, 1):
        ins(f'%fc_lo_u{u} = and <4 x i32> %cur_fc_u{u}, {mask0f}')
        ins(f'%fc_hi_s_u{u} = lshr <4 x i32> %cur_fc_u{u}, {sh4v}')
        ins(f'%fc_hi_u{u} = and <4 x i32> %fc_hi_s_u{u}, {mask0f}')
        ins(f'%qhs0_u{u} = lshr <4 x i32> %cur_qh_u{u}, %vg2')
        ins(f'%qhb0_u{u} = and <4 x i32> %qhs0_u{u}, {mask01}')
        ins(f'%qhb0h_u{u} = shl <4 x i32> %qhb0_u{u}, {sh4v}')
        ins(f'%code0_u{u} = or <4 x i32> %fc_lo_u{u}, %qhb0h_u{u}')
        ins(f'store <4 x i32> %code0_u{u}, ptr addrspace(3) %s_codes_wr0_u{u}, align 16')
        ins(f'%qhs1_u{u} = lshr <4 x i32> %cur_qh_u{u}, %vg2p1')
        ins(f'%qhb1_u{u} = and <4 x i32> %qhs1_u{u}, {mask01}')
        ins(f'%qhb1h_u{u} = shl <4 x i32> %qhb1_u{u}, {sh4v}')
        ins(f'%code1_u{u} = or <4 x i32> %fc_hi_u{u}, %qhb1h_u{u}')
        ins(f'store <4 x i32> %code1_u{u}, ptr addrspace(3) %s_codes_wr1_u{u}, align 16')

        ins(f'%h0_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 0')
        ins(f'%h1_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 1')
        ins(f'%h2_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 2')
        ins(f'%h3_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 3')
        ins(f'%sc_b_u{u} = lshr i32 %h1_u{u}, %sb_sh')
        ins(f'%mn_b_u{u} = lshr i32 %h2_u{u}, %sb_sh')
        ins(f'%pk_b_u{u} = lshr i32 %h3_u{u}, %sb_sh')
        ins(f'%sc_lo_u{u} = and i32 %sc_b_u{u}, 63')
        ins(f'%mn_lo_u{u} = and i32 %mn_b_u{u}, 63')
        ins(f'%pk_lo_u{u} = and i32 %pk_b_u{u}, 15')
        ins(f'%sc_top_u{u} = and i32 %sc_b_u{u}, 192')
        ins(f'%sc_top2_u{u} = lshr i32 %sc_top_u{u}, 2')
        ins(f'%sc_hi_u{u} = or i32 %pk_lo_u{u}, %sc_top2_u{u}')
        ins(f'%pk_hi4_u{u} = lshr i32 %pk_b_u{u}, 4')
        ins(f'%pk_hi_u{u} = and i32 %pk_hi4_u{u}, 15')
        ins(f'%mn_top_u{u} = and i32 %mn_b_u{u}, 192')
        ins(f'%mn_top2_u{u} = lshr i32 %mn_top_u{u}, 2')
        ins(f'%mn_hi_u{u} = or i32 %pk_hi_u{u}, %mn_top2_u{u}')
        ins(f'%sc_i_u{u} = select i1 %is_hi, i32 %sc_hi_u{u}, i32 %sc_lo_u{u}')
        ins(f'%mn_i_u{u} = select i1 %is_hi, i32 %mn_hi_u{u}, i32 %mn_lo_u{u}')
        ins(f'%d_i16_u{u} = trunc i32 %h0_u{u} to i16')
        ins(f'%d_h_u{u} = bitcast i16 %d_i16_u{u} to half')
        ins(f'%d_f_u{u} = fpext half %d_h_u{u} to float')
        ins(f'%h0_hi_u{u} = lshr i32 %h0_u{u}, 16')
        ins(f'%dm_i16_u{u} = trunc i32 %h0_hi_u{u} to i16')
        ins(f'%dm_h_u{u} = bitcast i16 %dm_i16_u{u} to half')
        ins(f'%dm_f_u{u} = fpext half %dm_h_u{u} to float')
        ins(f'%sc_f_u{u} = uitofp i32 %sc_i_u{u} to float')
        ins(f'%mn_f_u{u} = uitofp i32 %mn_i_u{u} to float')
        ins(f'%scale_f_u{u} = fmul float %d_f_u{u}, %sc_f_u{u}')
        ins(f'%off_f_u{u} = fmul float %dm_f_u{u}, %mn_f_u{u}')
        ins(f'%neg_off_u{u} = fneg float %off_f_u{u}')
        ins(f'%scale_lv_u{u} = select i1 %f_live_u{u}, float %scale_f_u{u}, float 0.0')
        ins(f'%bias_lv_u{u} = select i1 %f_live_u{u}, float %neg_off_u{u}, float 0.0')
        ins(f'%scale_h_u{u} = fptrunc float %scale_lv_u{u} to half')
        ins(f'%bias_h_u{u} = fptrunc float %bias_lv_u{u} to half')
        ins(f'%sb_v0_u{u} = insertelement <2 x half> poison, half %scale_h_u{u}, i32 0')
        ins(f'%sb_v1_u{u} = insertelement <2 x half> %sb_v0_u{u}, half %bias_h_u{u}, i32 1')
        ins(f'%sb_u32_u{u} = bitcast <2 x half> %sb_v1_u{u} to i32')
        ins(f'store i32 %sb_u32_u{u}, ptr addrspace(3) %s_scale_wr_u{u}, align 4')
    for i in (0, 1):
        ins(f'%cur_ad_m{i} = select i1 %alive{i}, <4 x i32> %cur_ad{i}, <4 x i32> zeroinitializer')
        ins(f'store <4 x i32> %cur_ad_m{i}, ptr addrspace(3) %s_act_wr{i}, align 16')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')

    # 2. Prefetch next stage into registers while current stage is in LDS
    ins('%next_stage = add i32 %stage, 1')
    ins('%has_next = icmp slt i32 %next_stage, %nstage')
    ins('br i1 %has_next, label %prefetch_next, label %compute_stage')

    a('prefetch_next:')
    ins('%nqb = lshr i32 %next_stage, 2')
    ins('%ng = and i32 %next_stage, 3')
    ins('%nqb64 = zext i32 %nqb to i64')
    ins('%nblk_off = mul i64 %nqb64, 176')
    ins('%need_hdr = icmp eq i32 %ng, 0')
    ins('br i1 %need_hdr, label %pf_hdr, label %pf_body')

    a('pf_hdr:')
    for u in (0, 1):
        ins(f'%nhdr_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nblk_off')
        ins(f'%nhdr_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nhdr_ptr_u{u}, align 16')
        ins(f'%nqh_off_u{u} = add i64 %nblk_off, 16')
        ins(f'%nqh_offb_u{u} = add i64 %nqh_off_u{u}, %f_c16_64')
        ins(f'%nqh_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nqh_offb_u{u}')
        ins(f'%nqh_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nqh_ptr_u{u}, align 16')
    ins('br label %pf_body')

    a('pf_body:')
    for u in (0, 1):
        ins(f'%pf_hdr_u{u} = phi <4 x i32> [ %nhdr_ld_u{u}, %pf_hdr ], [ %cur_hdr_u{u}, %prefetch_next ]')
        ins(f'%pf_qh_u{u} = phi <4 x i32> [ %nqh_ld_u{u}, %pf_hdr ], [ %cur_qh_u{u}, %prefetch_next ]')
    ins('%ng2 = shl i32 %ng, 1')
    ins('%nc_chk0 = add i32 3, %ng2')
    ins('%nc_chk = add i32 %nc_chk0, %f_c')
    ins('%nc_b = shl i32 %nc_chk, 4')
    ins('%nc_b64 = zext i32 %nc_b to i64')
    ins('%nfc_off = add i64 %nblk_off, %nc_b64')
    for u in (0, 1):
        ins(f'%nfc_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nfc_off')
        ins(f'%pf_fc_u{u} = load <4 x i32>, ptr addrspace(1) %nfc_ptr_u{u}, align 16')
    ins('%nst64 = zext i32 %next_stage to i64')
    ins('%nact_off = shl i64 %nst64, 7')
    for i in (0, 1):
        ins(f'%nab_ptr{i} = getelementptr i8, ptr addrspace(1) %abase{i}, i64 %nact_off')
        ins(f'%pf_ad{i} = load <4 x i32>, ptr addrspace(1) %nab_ptr{i}, align 16')
    ins('br label %compute_stage')

    a('compute_stage:')
    for u in (0, 1):
        ins(f'%next_hdr_u{u} = phi <4 x i32> [ %pf_hdr_u{u}, %pf_body ], [ %cur_hdr_u{u}, %stage_loop ]')
        ins(f'%next_qh_u{u} = phi <4 x i32> [ %pf_qh_u{u}, %pf_body ], [ %cur_qh_u{u}, %stage_loop ]')
        ins(f'%next_fc_u{u} = phi <4 x i32> [ %pf_fc_u{u}, %pf_body ], [ %cur_fc_u{u}, %stage_loop ]')
    for i in (0, 1):
        ins(f'%next_ad{i} = phi <4 x i32> [ %pf_ad{i}, %pf_body ], [ %cur_ad{i}, %stage_loop ]')
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')

    # 3. Compute: half-wave A sharing (each half decodes 16 5-bit weights, swaps with peer)
    for u in (0, 1):
        ins(f'%raw0_u{u} = load <4 x i32>, ptr addrspace(3) %s_codes_rd0_u{u}, align 16')
        ins(f'%raw1_u{u} = load <4 x i32>, ptr addrspace(3) %s_codes_rd1_u{u}, align 16')
        for w in range(4):
            ins(f'%rw0_u{u}_{w} = extractelement <4 x i32> %raw0_u{u}, i32 {w}')
            ins(f'%rw1_u{u}_{w} = extractelement <4 x i32> %raw1_u{u}, i32 {w}')

    for kb in (0, 1):
        for u in (0, 1):
            ins(f'%sbu_u{u}_k{kb} = load i32, ptr addrspace(3) %s_scale_rd{kb}_u{u}, align 4')
            ins(f'%sb_u{u}_k{kb} = bitcast i32 %sbu_u{u}_k{kb} to <2 x half>')
            ins(f'%scale2_u{u}_k{kb} = shufflevector <2 x half> %sb_u{u}_k{kb}, <2 x half> poison, <2 x i32> <i32 0, i32 0>')
            ins(f'%bias2_u{u}_k{kb} = shufflevector <2 x half> %sb_u{u}_k{kb}, <2 x half> poison, <2 x i32> <i32 1, i32 1>')
            prev_own = 'poison'
            prev_peer = 'poison'
            for wi in range(4):
                ins(f'%p0_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw{kb}_u{u}_{wi}, i32 1684300900, i32 17104900)')
                ins(f'%p1_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw{kb}_u{u}_{wi}, i32 1684300900, i32 50790918)')
                ins(f'%p0h_u{u}_k{kb}_{wi} = bitcast i32 %p0_u{u}_k{kb}_{wi} to <2 x half>')
                ins(f'%p1h_u{u}_k{kb}_{wi} = bitcast i32 %p1_u{u}_k{kb}_{wi} to <2 x half>')
                ins(f'%q0_u{u}_k{kb}_{wi} = fadd <2 x half> %p0h_u{u}_k{kb}_{wi}, %magic2')
                ins(f'%q1_u{u}_k{kb}_{wi} = fadd <2 x half> %p1h_u{u}_k{kb}_{wi}, %magic2')
                ins(f'%h0_u{u}_k{kb}_{wi} = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u{u}_k{kb}_{wi}, <2 x half> %scale2_u{u}_k{kb}, <2 x half> %bias2_u{u}_k{kb})')
                ins(f'%h1_u{u}_k{kb}_{wi} = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u{u}_k{kb}_{wi}, <2 x half> %scale2_u{u}_k{kb}, <2 x half> %bias2_u{u}_k{kb})')
                ins(f'%u0_u{u}_k{kb}_{wi} = bitcast <2 x half> %h0_u{u}_k{kb}_{wi} to i32')
                ins(f'%u1_u{u}_k{kb}_{wi} = bitcast <2 x half> %h1_u{u}_k{kb}_{wi} to i32')
                ins(f'%pu0_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u{u}_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                ins(f'%pu1_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u{u}_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                ins(f'%aown_u{u}_k{kb}_{2*wi} = insertelement <8 x i32> {prev_own}, i32 %u0_u{u}_k{kb}_{wi}, i32 {2*wi}')
                ins(f'%aown_u{u}_k{kb}_{2*wi+1} = insertelement <8 x i32> %aown_u{u}_k{kb}_{2*wi}, i32 %u1_u{u}_k{kb}_{wi}, i32 {2*wi+1}')
                ins(f'%apeer_u{u}_k{kb}_{2*wi} = insertelement <8 x i32> {prev_peer}, i32 %pu0_u{u}_k{kb}_{wi}, i32 {2*wi}')
                ins(f'%apeer_u{u}_k{kb}_{2*wi+1} = insertelement <8 x i32> %apeer_u{u}_k{kb}_{2*wi}, i32 %pu1_u{u}_k{kb}_{wi}, i32 {2*wi+1}')
                prev_own = f'%aown_u{u}_k{kb}_{2*wi+1}'
                prev_peer = f'%apeer_u{u}_k{kb}_{2*wi+1}'
            ins(f'%a_lo_u{u}_k{kb} = bitcast <8 x i32> {prev_own} to <16 x half>')
            ins(f'%a_hi_u{u}_k{kb} = bitcast <8 x i32> {prev_peer} to <16 x half>')

        for j in range(4):
            ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
            base_off = 18432 + (kb * 4 * 65 + j * 16) * 16
            for qi, (bbase, qoff) in enumerate((('%b_first_base', 0), ('%b_first_base', 1040),
                                                ('%b_second_base', 0), ('%b_second_base', 1040))):
                ins(f'%boff_k{kb}_{j}_{qi} = add i32 {bbase}, {base_off + qoff}')
                ins(f'%bptr_k{kb}_{j}_{qi} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k{kb}_{j}_{qi}')
                ins(f'%bv_k{kb}_{j}_{qi} = load <4 x i32>, ptr addrspace(3) %bptr_k{kb}_{j}_{qi}, align 16')
            ins(f'%blo_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_0, <4 x i32> %bv_k{kb}_{j}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%bhi_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_2, <4 x i32> %bv_k{kb}_{j}_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%b_lo_k{kb}_{j} = bitcast <8 x i32> %blo_u_k{kb}_{j} to <16 x half>')
            ins(f'%b_hi_k{kb}_{j} = bitcast <8 x i32> %bhi_u_k{kb}_{j} to <16 x half>')
            for u in (0, 1):
                prev_acc = f'%acc_u{u}_{j}' if kb == 0 else f'%acc_u{u}_{j}_k0'
                ins(f'%acc_u{u}_{j}_k{kb}_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u{u}_k{kb}, <16 x half> %b_lo_k{kb}_{j}, <8 x float> {prev_acc})')
            for u in (0, 1):
                ins(f'%acc_u{u}_{j}_k{kb} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u{u}_k{kb}, <16 x half> %b_hi_k{kb}_{j}, <8 x float> %acc_u{u}_{j}_k{kb}_m)')

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue: coalesced 64-byte row stores with interior fast path
    a('epilogue:')
    for u in (0, 1):
        for j in range(4):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_k1, %stage_latch ]')
    ins('%ew16 = shl i32 %wave_id, 4')
    ins('%erow_base = add i32 %row0, %ew16')
    ins('%erow_h = add i32 %erow_base, %half_id')
    ins('%n64 = zext i32 %n to i64')
    ins('%n2_64 = shl i64 %n64, 1')
    for u in (0, 1):
        ins(f'%er_end_u{u} = add i32 %erow_base, {u * 128 + 15}')
        ins(f'%efull_u{u} = icmp slt i32 %er_end_u{u}, %m')
        ins(f'%er_u{u}_0 = add i32 %erow_h, {u * 128}')
        ins(f'%er64_u{u}_0 = zext i32 %er_u{u}_0 to i64')
        ins(f'%eyrow_u{u}_0 = mul i64 %er64_u{u}_0, %n64')
    for j in range(4):
        ins(f'%ecol_b{j} = add i32 %col0, {j * 16}')
        ins(f'%ecol{j} = add i32 %ecol_b{j}, %sub_lane')
        ins(f'%ecol_ok{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol64_{j} = zext i32 %ecol{j} to i64')
        ins(f'br i1 %ecol_ok{j}, label %epi_j{j}, label %epi_j{j}_end')
        a(f'epi_j{j}:')
        for u in (0, 1):
            ins(f'br i1 %efull_u{u}, label %epi_fast_{u}_{j}, label %epi_slow_{u}_{j}')
            a(f'epi_fast_{u}_{j}:')
            ins(f'%efidx_{u}_{j}_0 = add i64 %eyrow_u{u}_0, %ecol64_{j}')
            for i in range(8):
                if i > 0:
                    ins(f'%efidx_{u}_{j}_{i} = add i64 %efidx_{u}_{j}_{i-1}, %n2_64')
                ins(f'%efptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_{u}_{j}_{i}')
                ins(f'%efval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %efval_{u}_{j}_{i}, ptr addrspace(1) %efptr_{u}_{j}_{i}, align 4')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_slow_{u}_{j}:')
            for i in range(8):
                ins(f'%er_{u}_{j}_{i} = add i32 %erow_h, {u * 128 + 2 * i}')
                ins(f'%erok_{u}_{j}_{i} = icmp slt i32 %er_{u}_{j}_{i}, %m')
                ins(f'br i1 %erok_{u}_{j}_{i}, label %epi_s_{u}_{j}_{i}, label %epi_n_{u}_{j}_{i}')
                a(f'epi_s_{u}_{j}_{i}:')
                ins(f'%er64_{u}_{j}_{i} = zext i32 %er_{u}_{j}_{i} to i64')
                ins(f'%eyrow_{u}_{j}_{i} = mul i64 %er64_{u}_{j}_{i}, %n64')
                ins(f'%eyidx_{u}_{j}_{i} = add i64 %eyrow_{u}_{j}_{i}, %ecol64_{j}')
                ins(f'%eyptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_{u}_{j}_{i}')
                ins(f'%eval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %eval_{u}_{j}_{i}, ptr addrspace(1) %eyptr_{u}_{j}_{i}, align 4')
                ins(f'br label %epi_n_{u}_{j}_{i}')
                a(f'epi_n_{u}_{j}_{i}:')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_u_end_{u}_{j}:')
        ins(f'br label %epi_j{j}_end')
        a(f'epi_j{j}_end:')
    ins('ret void')
    a('}')
    return '\n'.join(L)


def _half_output_variant(src, func, lds):
    """Derive an F16-output variant of a workgroup F16 GEMM shim (shares its LDS symbol)."""
    lines = [l for l in src.splitlines() if not l.startswith(f'@{lds} =')]
    s = '\n'.join(lines)
    s = s.replace(f'define internal void @{func}(', f'define internal void @{func}_h(')
    s = s.replace('getelementptr float, ptr addrspace(1) %yl',
                  'getelementptr half, ptr addrspace(1) %yl')
    def conv(m):
        val, ptr = m.group(1), m.group(2)
        return (f'  {val}_h = fptrunc float {val} to half\n'
                f'  store half {val}_h, ptr addrspace(1) {ptr}, align 2')
    s = re.sub(r'  store float (%\w+), ptr addrspace\(1\) (%\w+), align 4', conv, s)
    return s


def q4kf16_tile_half_shim():
    return _half_output_variant(q4kf16_tile_shim(), '__vein_gpu_q4kf16_tile', '__vein_q4kf16_lds')


def q5kf16_tile_half_shim():
    return _half_output_variant(q5kf16_tile_shim(), '__vein_gpu_q5kf16_tile', '__vein_q5kf16_lds')


def q4kf16_tile_shim():
    """LLVM shim for workgroup-level 256x64 Q4_K x F16 WMMA tile (256 threads / 8 waves, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    # 18560 B LDS: s_codes (8192 B = 256x2 uint4) + s_scale (2048 B = 2x256 u32)
    #              + s_act (8320 B = 8x65 uint4)
    a('@__vein_q4kf16_lds = internal addrspace(3) global [18560 x i8] undef, align 16')
    a('define internal void @__vein_gpu_q4kf16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%half_id = lshr i32 %lane, 4')
    ins('%nq = ashr i32 %k, 8')
    ins('%nstage = shl i32 %nq, 2')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    ins('%has_k = icmp sgt i32 %nstage, 0')
    ins('br i1 %has_k, label %setup, label %epilogue')

    a('setup:')
    ins('%nq64 = zext i32 %nq to i64')
    ins('%q4row = mul i64 %nq64, 144')
    ins('%k64 = zext i32 %k to i64')
    ins('%brow = shl i64 %k64, 1')

    # Weight fetch setup: thread tid fetches 16-byte chunk f_c = tid & 1 of rows (tid >> 1) + u*128
    ins('%f_row0 = lshr i32 %tid, 1')
    ins('%f_c = and i32 %tid, 1')
    ins('%f_c256 = shl i32 %f_c, 8')
    for u in (0, 1):
        ins(f'%f_row_u{u} = add i32 %f_row0, {u * 128}')
        ins(f'%fr_u{u} = add i32 %row0, %f_row_u{u}')
        ins(f'%f_live_u{u} = icmp slt i32 %fr_u{u}, %m')
        ins(f'%fr_safe_u{u} = select i1 %f_live_u{u}, i32 %fr_u{u}, i32 0')
        ins(f'%fr64_u{u} = zext i32 %fr_safe_u{u} to i64')
        ins(f'%f_row_off_u{u} = mul i64 %fr64_u{u}, %q4row')
        ins(f'%f_base_u{u} = getelementptr i8, ptr addrspace(1) %al, i64 %f_row_off_u{u}')
        # Swizzled s_codes write pointer
        ins(f'%f_sw_bit_u{u} = lshr i32 %f_row_u{u}, 2')
        ins(f'%f_sw_b_u{u} = and i32 %f_sw_bit_u{u}, 1')
        ins(f'%f_sw_c_u{u} = xor i32 %f_c, %f_sw_b_u{u}')
        ins(f'%f_row2_u{u} = shl i32 %f_row_u{u}, 1')
        ins(f'%f_sw_idx_u{u} = or i32 %f_row2_u{u}, %f_sw_c_u{u}')
        ins(f'%s_codes_wr_u{u} = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q4kf16_lds, i32 %f_sw_idx_u{u}')
        # s_scale write pointer (offset 8192 + (f_c*256 + f_row_u)*4)
        ins(f'%sc_idx_u{u} = add i32 %f_c256, %f_row_u{u}')
        ins(f'%sc_b4_u{u} = shl i32 %sc_idx_u{u}, 2')
        ins(f'%sc_boff_u{u} = add i32 8192, %sc_b4_u{u}')
        ins(f'%s_scale_wr_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q4kf16_lds, i32 %sc_boff_u{u}')

    # Activation fetch setup: 2 x 16-byte chunks per thread -> 64 tokens x 64 halfs
    for i in (0, 1):
        ins(f'%achk{i} = add i32 %tid, {i * 256}')
        ins(f'%at{i} = lshr i32 %achk{i}, 3')
        ins(f'%asub{i} = and i32 %achk{i}, 7')
        ins(f'%acol{i} = add i32 %col0, %at{i}')
        ins(f'%alive{i} = icmp slt i32 %acol{i}, %n')
        ins(f'%acols{i} = select i1 %alive{i}, i32 %acol{i}, i32 0')
        ins(f'%acol64_{i} = zext i32 %acols{i} to i64')
        ins(f'%abrow{i} = mul i64 %acol64_{i}, %brow')
        ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
        ins(f'%asub64_{i} = zext i32 %asub16_{i} to i64')
        ins(f'%aboff{i} = add i64 %abrow{i}, %asub64_{i}')
        ins(f'%abase{i} = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff{i}')
        ins(f'%aslot_m{i} = mul i32 %asub{i}, 65')
        ins(f'%aslot{i} = add i32 %aslot_m{i}, %at{i}')
        ins(f'%aslot16_{i} = shl i32 %aslot{i}, 4')
        ins(f'%act_boff{i} = add i32 10240, %aslot16_{i}')
        ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) @__vein_q4kf16_lds, i32 %act_boff{i}')

    # Compute-side LDS read pointers for this wave's 2 row-tiles (32 rows).
    # Half-wave A sharing: half_id=0 loads & decodes chunk 0 (K 0..15), half_id=1
    # loads & decodes chunk 1 (K 16..31); SwapHalves (permlanex16) exchanges them.
    ins('%w16 = shl i32 %wave_id, 4')
    ins('%c_row_base = add i32 %w16, %sub_lane')
    ins('%half_xor = xor i32 %half_id, 1')
    ins('%b_first_q = mul i32 %half_id, 2080')   # half_id * 2 * 65 * 16
    ins('%b_second_q = mul i32 %half_xor, 2080') # (half_id ^ 1) * 2 * 65 * 16
    ins('%sub16 = shl i32 %sub_lane, 4')
    ins('%b_first_base = add i32 %b_first_q, %sub16')
    ins('%b_second_base = add i32 %b_second_q, %sub16')
    for u in (0, 1):
        ins(f'%c_row_u{u} = add i32 %c_row_base, {u * 128}')
        ins(f'%c_sw_bit_u{u} = lshr i32 %c_row_u{u}, 2')
        ins(f'%c_sw_u{u} = and i32 %c_sw_bit_u{u}, 1')
        ins(f'%c_sw_h_u{u} = xor i32 %c_sw_u{u}, %half_id')
        ins(f'%c_row2_u{u} = shl i32 %c_row_u{u}, 1')
        ins(f'%c_idx_u{u} = or i32 %c_row2_u{u}, %c_sw_h_u{u}')
        ins(f'%s_codes_rd_u{u} = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q4kf16_lds, i32 %c_idx_u{u}')
        ins(f'%c_row4_u{u} = shl i32 %c_row_u{u}, 2')
        ins(f'%c_sc0_off_u{u} = add i32 8192, %c_row4_u{u}')
        ins(f'%c_sc1_off_u{u} = add i32 9216, %c_row4_u{u}')  # 8192 + 256*4
        ins(f'%s_scale_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q4kf16_lds, i32 %c_sc0_off_u{u}')
        ins(f'%s_scale_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q4kf16_lds, i32 %c_sc1_off_u{u}')
    ins('%magic2 = bitcast i32 -469703680 to <2 x half>')  # 0xE400E400 = <-1024.0h, -1024.0h>

    # Prologue prefetch of stage 0 (qb=0, g=0)
    ins('%fc0_off = add i32 1, %f_c')
    ins('%fc0_b = shl i32 %fc0_off, 4')
    ins('%fc0_b64 = zext i32 %fc0_b to i64')
    for u in (0, 1):
        ins(f'%hdr0_u{u} = load <4 x i32>, ptr addrspace(1) %f_base_u{u}, align 16')
        ins(f'%fc0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %fc0_b64')
        ins(f'%fc0_u{u} = load <4 x i32>, ptr addrspace(1) %fc0_ptr_u{u}, align 16')
    for i in (0, 1):
        ins(f'%ad0_{i} = load <4 x i32>, ptr addrspace(1) %abase{i}, align 16')
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]')
    for u in (0, 1):
        ins(f'%cur_hdr_u{u} = phi <4 x i32> [ %hdr0_u{u}, %setup ], [ %next_hdr_u{u}, %stage_latch ]')
        ins(f'%cur_fc_u{u} = phi <4 x i32> [ %fc0_u{u}, %setup ], [ %next_fc_u{u}, %stage_latch ]')
    for i in (0, 1):
        ins(f'%cur_ad{i} = phi <4 x i32> [ %ad0_{i}, %setup ], [ %next_ad{i}, %stage_latch ]')
    for u in (0, 1):
        for j in range(4):
            ins(f'%acc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u{u}_{j}_k1, %stage_latch ]')

    # 1. Commit current stage's weights, decoded scale_bias, and activations to LDS
    ins('%g = and i32 %stage, 3')
    ins('%g2 = shl i32 %g, 1')
    ins('%sb32 = or i32 %g2, %f_c')
    ins('%sb_lo2 = and i32 %sb32, 3')
    ins('%sb_sh = shl i32 %sb_lo2, 3')
    ins('%is_hi = icmp uge i32 %sb32, 4')
    for u in (0, 1):
        ins(f'store <4 x i32> %cur_fc_u{u}, ptr addrspace(3) %s_codes_wr_u{u}, align 16')
        ins(f'%h0_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 0')
        ins(f'%h1_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 1')
        ins(f'%h2_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 2')
        ins(f'%h3_u{u} = extractelement <4 x i32> %cur_hdr_u{u}, i32 3')
        ins(f'%sc_b_u{u} = lshr i32 %h1_u{u}, %sb_sh')
        ins(f'%mn_b_u{u} = lshr i32 %h2_u{u}, %sb_sh')
        ins(f'%pk_b_u{u} = lshr i32 %h3_u{u}, %sb_sh')
        ins(f'%sc_lo_u{u} = and i32 %sc_b_u{u}, 63')
        ins(f'%mn_lo_u{u} = and i32 %mn_b_u{u}, 63')
        ins(f'%pk_lo_u{u} = and i32 %pk_b_u{u}, 15')
        ins(f'%sc_top_u{u} = and i32 %sc_b_u{u}, 192')
        ins(f'%sc_top2_u{u} = lshr i32 %sc_top_u{u}, 2')
        ins(f'%sc_hi_u{u} = or i32 %pk_lo_u{u}, %sc_top2_u{u}')
        ins(f'%pk_hi4_u{u} = lshr i32 %pk_b_u{u}, 4')
        ins(f'%pk_hi_u{u} = and i32 %pk_hi4_u{u}, 15')
        ins(f'%mn_top_u{u} = and i32 %mn_b_u{u}, 192')
        ins(f'%mn_top2_u{u} = lshr i32 %mn_top_u{u}, 2')
        ins(f'%mn_hi_u{u} = or i32 %pk_hi_u{u}, %mn_top2_u{u}')
        ins(f'%sc_i_u{u} = select i1 %is_hi, i32 %sc_hi_u{u}, i32 %sc_lo_u{u}')
        ins(f'%mn_i_u{u} = select i1 %is_hi, i32 %mn_hi_u{u}, i32 %mn_lo_u{u}')
        ins(f'%d_i16_u{u} = trunc i32 %h0_u{u} to i16')
        ins(f'%d_h_u{u} = bitcast i16 %d_i16_u{u} to half')
        ins(f'%d_f_u{u} = fpext half %d_h_u{u} to float')
        ins(f'%h0_hi_u{u} = lshr i32 %h0_u{u}, 16')
        ins(f'%dm_i16_u{u} = trunc i32 %h0_hi_u{u} to i16')
        ins(f'%dm_h_u{u} = bitcast i16 %dm_i16_u{u} to half')
        ins(f'%dm_f_u{u} = fpext half %dm_h_u{u} to float')
        ins(f'%sc_f_u{u} = uitofp i32 %sc_i_u{u} to float')
        ins(f'%mn_f_u{u} = uitofp i32 %mn_i_u{u} to float')
        ins(f'%scale_f_u{u} = fmul float %d_f_u{u}, %sc_f_u{u}')
        ins(f'%off_f_u{u} = fmul float %dm_f_u{u}, %mn_f_u{u}')
        ins(f'%neg_off_u{u} = fneg float %off_f_u{u}')
        ins(f'%scale_lv_u{u} = select i1 %f_live_u{u}, float %scale_f_u{u}, float 0.0')
        ins(f'%bias_lv_u{u} = select i1 %f_live_u{u}, float %neg_off_u{u}, float 0.0')
        ins(f'%scale_h_u{u} = fptrunc float %scale_lv_u{u} to half')
        ins(f'%bias_h_u{u} = fptrunc float %bias_lv_u{u} to half')
        ins(f'%sb_v0_u{u} = insertelement <2 x half> poison, half %scale_h_u{u}, i32 0')
        ins(f'%sb_v1_u{u} = insertelement <2 x half> %sb_v0_u{u}, half %bias_h_u{u}, i32 1')
        ins(f'%sb_u32_u{u} = bitcast <2 x half> %sb_v1_u{u} to i32')
        ins(f'store i32 %sb_u32_u{u}, ptr addrspace(3) %s_scale_wr_u{u}, align 4')
    for i in (0, 1):
        ins(f'%cur_ad_m{i} = select i1 %alive{i}, <4 x i32> %cur_ad{i}, <4 x i32> zeroinitializer')
        ins(f'store <4 x i32> %cur_ad_m{i}, ptr addrspace(3) %s_act_wr{i}, align 16')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')

    # 2. Prefetch next stage into registers while current stage is in LDS
    ins('%next_stage = add i32 %stage, 1')
    ins('%has_next = icmp slt i32 %next_stage, %nstage')
    ins('br i1 %has_next, label %prefetch_next, label %compute_stage')

    a('prefetch_next:')
    ins('%nqb = lshr i32 %next_stage, 2')
    ins('%ng = and i32 %next_stage, 3')
    ins('%nqb64 = zext i32 %nqb to i64')
    ins('%nblk_off = mul i64 %nqb64, 144')
    ins('%need_hdr = icmp eq i32 %ng, 0')
    ins('br i1 %need_hdr, label %pf_hdr, label %pf_body')

    a('pf_hdr:')
    for u in (0, 1):
        ins(f'%nhdr_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nblk_off')
        ins(f'%nhdr_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nhdr_ptr_u{u}, align 16')
    ins('br label %pf_body')

    a('pf_body:')
    for u in (0, 1):
        ins(f'%pf_hdr_u{u} = phi <4 x i32> [ %nhdr_ld_u{u}, %pf_hdr ], [ %cur_hdr_u{u}, %prefetch_next ]')
    ins('%ng2 = shl i32 %ng, 1')
    ins('%nc_chk0 = add i32 1, %ng2')
    ins('%nc_chk = add i32 %nc_chk0, %f_c')
    ins('%nc_b = shl i32 %nc_chk, 4')
    ins('%nc_b64 = zext i32 %nc_b to i64')
    ins('%nfc_off = add i64 %nblk_off, %nc_b64')
    for u in (0, 1):
        ins(f'%nfc_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nfc_off')
        ins(f'%pf_fc_u{u} = load <4 x i32>, ptr addrspace(1) %nfc_ptr_u{u}, align 16')
    ins('%nst64 = zext i32 %next_stage to i64')
    ins('%nact_off = shl i64 %nst64, 7')
    for i in (0, 1):
        ins(f'%nab_ptr{i} = getelementptr i8, ptr addrspace(1) %abase{i}, i64 %nact_off')
        ins(f'%pf_ad{i} = load <4 x i32>, ptr addrspace(1) %nab_ptr{i}, align 16')
    ins('br label %compute_stage')

    a('compute_stage:')
    for u in (0, 1):
        ins(f'%next_hdr_u{u} = phi <4 x i32> [ %pf_hdr_u{u}, %pf_body ], [ %cur_hdr_u{u}, %stage_loop ]')
        ins(f'%next_fc_u{u} = phi <4 x i32> [ %pf_fc_u{u}, %pf_body ], [ %cur_fc_u{u}, %stage_loop ]')
    for i in (0, 1):
        ins(f'%next_ad{i} = phi <4 x i32> [ %pf_ad{i}, %pf_body ], [ %cur_ad{i}, %stage_loop ]')
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')

    # 3. Compute: half-wave A sharing (each half decodes 16 weights, swaps with peer)
    for u in (0, 1):
        ins(f'%raw_u{u} = load <4 x i32>, ptr addrspace(3) %s_codes_rd_u{u}, align 16')
        for w in range(4):
            ins(f'%rw_u{u}_{w} = extractelement <4 x i32> %raw_u{u}, i32 {w}')

    for kb in (0, 1):
        for u in (0, 1):
            ins(f'%sbu_u{u}_k{kb} = load i32, ptr addrspace(3) %s_scale_rd{kb}_u{u}, align 4')
            ins(f'%sb_u{u}_k{kb} = bitcast i32 %sbu_u{u}_k{kb} to <2 x half>')
            ins(f'%scale2_u{u}_k{kb} = shufflevector <2 x half> %sb_u{u}_k{kb}, <2 x half> poison, <2 x i32> <i32 0, i32 0>')
            ins(f'%bias2_u{u}_k{kb} = shufflevector <2 x half> %sb_u{u}_k{kb}, <2 x half> poison, <2 x i32> <i32 1, i32 1>')
            prev_own = 'poison'
            prev_peer = 'poison'
            for wi in range(4):
                if kb == 0:
                    ins(f'%nib_u{u}_k{kb}_{wi} = and i32 %rw_u{u}_{wi}, 252645135')
                else:
                    ins(f'%rws_u{u}_k{kb}_{wi} = lshr i32 %rw_u{u}_{wi}, 4')
                    ins(f'%nib_u{u}_k{kb}_{wi} = and i32 %rws_u{u}_k{kb}_{wi}, 252645135')
                ins(f'%p0_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %nib_u{u}_k{kb}_{wi}, i32 1684300900, i32 17104900)')
                ins(f'%p1_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %nib_u{u}_k{kb}_{wi}, i32 1684300900, i32 50790918)')
                ins(f'%p0h_u{u}_k{kb}_{wi} = bitcast i32 %p0_u{u}_k{kb}_{wi} to <2 x half>')
                ins(f'%p1h_u{u}_k{kb}_{wi} = bitcast i32 %p1_u{u}_k{kb}_{wi} to <2 x half>')
                ins(f'%q0_u{u}_k{kb}_{wi} = fadd <2 x half> %p0h_u{u}_k{kb}_{wi}, %magic2')
                ins(f'%q1_u{u}_k{kb}_{wi} = fadd <2 x half> %p1h_u{u}_k{kb}_{wi}, %magic2')
                ins(f'%h0_u{u}_k{kb}_{wi} = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u{u}_k{kb}_{wi}, <2 x half> %scale2_u{u}_k{kb}, <2 x half> %bias2_u{u}_k{kb})')
                ins(f'%h1_u{u}_k{kb}_{wi} = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u{u}_k{kb}_{wi}, <2 x half> %scale2_u{u}_k{kb}, <2 x half> %bias2_u{u}_k{kb})')
                ins(f'%u0_u{u}_k{kb}_{wi} = bitcast <2 x half> %h0_u{u}_k{kb}_{wi} to i32')
                ins(f'%u1_u{u}_k{kb}_{wi} = bitcast <2 x half> %h1_u{u}_k{kb}_{wi} to i32')
                ins(f'%pu0_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u{u}_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                ins(f'%pu1_u{u}_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u{u}_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                ins(f'%aown_u{u}_k{kb}_{2*wi} = insertelement <8 x i32> {prev_own}, i32 %u0_u{u}_k{kb}_{wi}, i32 {2*wi}')
                ins(f'%aown_u{u}_k{kb}_{2*wi+1} = insertelement <8 x i32> %aown_u{u}_k{kb}_{2*wi}, i32 %u1_u{u}_k{kb}_{wi}, i32 {2*wi+1}')
                ins(f'%apeer_u{u}_k{kb}_{2*wi} = insertelement <8 x i32> {prev_peer}, i32 %pu0_u{u}_k{kb}_{wi}, i32 {2*wi}')
                ins(f'%apeer_u{u}_k{kb}_{2*wi+1} = insertelement <8 x i32> %apeer_u{u}_k{kb}_{2*wi}, i32 %pu1_u{u}_k{kb}_{wi}, i32 {2*wi+1}')
                prev_own = f'%aown_u{u}_k{kb}_{2*wi+1}'
                prev_peer = f'%apeer_u{u}_k{kb}_{2*wi+1}'
            ins(f'%a_lo_u{u}_k{kb} = bitcast <8 x i32> {prev_own} to <16 x half>')
            ins(f'%a_hi_u{u}_k{kb} = bitcast <8 x i32> {prev_peer} to <16 x half>')

        for j in range(4):
            ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
            base_off = 10240 + (kb * 4 * 65 + j * 16) * 16
            for qi, (bbase, qoff) in enumerate((('%b_first_base', 0), ('%b_first_base', 1040),
                                                ('%b_second_base', 0), ('%b_second_base', 1040))):
                ins(f'%boff_k{kb}_{j}_{qi} = add i32 {bbase}, {base_off + qoff}')
                ins(f'%bptr_k{kb}_{j}_{qi} = getelementptr i8, ptr addrspace(3) @__vein_q4kf16_lds, i32 %boff_k{kb}_{j}_{qi}')
                ins(f'%bv_k{kb}_{j}_{qi} = load <4 x i32>, ptr addrspace(3) %bptr_k{kb}_{j}_{qi}, align 16')
            ins(f'%blo_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_0, <4 x i32> %bv_k{kb}_{j}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%bhi_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_2, <4 x i32> %bv_k{kb}_{j}_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%b_lo_k{kb}_{j} = bitcast <8 x i32> %blo_u_k{kb}_{j} to <16 x half>')
            ins(f'%b_hi_k{kb}_{j} = bitcast <8 x i32> %bhi_u_k{kb}_{j} to <16 x half>')
            # Interleave u=0 and u=1: zero back-to-back accumulator RAW stall, 2x B reuse!
            for u in (0, 1):
                prev_acc = f'%acc_u{u}_{j}' if kb == 0 else f'%acc_u{u}_{j}_k0'
                ins(f'%acc_u{u}_{j}_k{kb}_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u{u}_k{kb}, <16 x half> %b_lo_k{kb}_{j}, <8 x float> {prev_acc})')
            for u in (0, 1):
                ins(f'%acc_u{u}_{j}_k{kb} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u{u}_k{kb}, <16 x half> %b_hi_k{kb}_{j}, <8 x float> %acc_u{u}_{j}_k{kb}_m)')

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue: coalesced 64-byte row stores with interior fast path (no per-row mul/branch)
    a('epilogue:')
    for u in (0, 1):
        for j in range(4):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_k1, %stage_latch ]')
    ins('%ew16 = shl i32 %wave_id, 4')
    ins('%erow_base = add i32 %row0, %ew16')
    ins('%erow_h = add i32 %erow_base, %half_id')
    ins('%n64 = zext i32 %n to i64')
    ins('%n2_64 = shl i64 %n64, 1')
    for u in (0, 1):
        ins(f'%er_end_u{u} = add i32 %erow_base, {u * 128 + 15}')
        ins(f'%efull_u{u} = icmp slt i32 %er_end_u{u}, %m')
        ins(f'%er_u{u}_0 = add i32 %erow_h, {u * 128}')
        ins(f'%er64_u{u}_0 = zext i32 %er_u{u}_0 to i64')
        ins(f'%eyrow_u{u}_0 = mul i64 %er64_u{u}_0, %n64')
    for j in range(4):
        ins(f'%ecol_b{j} = add i32 %col0, {j * 16}')
        ins(f'%ecol{j} = add i32 %ecol_b{j}, %sub_lane')
        ins(f'%ecol_ok{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol64_{j} = zext i32 %ecol{j} to i64')
        ins(f'br i1 %ecol_ok{j}, label %epi_j{j}, label %epi_j{j}_end')
        a(f'epi_j{j}:')
        for u in (0, 1):
            ins(f'br i1 %efull_u{u}, label %epi_fast_{u}_{j}, label %epi_slow_{u}_{j}')
            a(f'epi_fast_{u}_{j}:')
            ins(f'%efidx_{u}_{j}_0 = add i64 %eyrow_u{u}_0, %ecol64_{j}')
            for i in range(8):
                if i > 0:
                    ins(f'%efidx_{u}_{j}_{i} = add i64 %efidx_{u}_{j}_{i-1}, %n2_64')
                ins(f'%efptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_{u}_{j}_{i}')
                ins(f'%efval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %efval_{u}_{j}_{i}, ptr addrspace(1) %efptr_{u}_{j}_{i}, align 4')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_slow_{u}_{j}:')
            for i in range(8):
                ins(f'%er_{u}_{j}_{i} = add i32 %erow_h, {u * 128 + 2 * i}')
                ins(f'%erok_{u}_{j}_{i} = icmp slt i32 %er_{u}_{j}_{i}, %m')
                ins(f'br i1 %erok_{u}_{j}_{i}, label %epi_s_{u}_{j}_{i}, label %epi_n_{u}_{j}_{i}')
                a(f'epi_s_{u}_{j}_{i}:')
                ins(f'%er64_{u}_{j}_{i} = zext i32 %er_{u}_{j}_{i} to i64')
                ins(f'%eyrow_{u}_{j}_{i} = mul i64 %er64_{u}_{j}_{i}, %n64')
                ins(f'%eyidx_{u}_{j}_{i} = add i64 %eyrow_{u}_{j}_{i}, %ecol64_{j}')
                ins(f'%eyptr_{u}_{j}_{i} = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_{u}_{j}_{i}')
                ins(f'%eval_{u}_{j}_{i} = extractelement <8 x float> %eacc_u{u}_{j}, i32 {i}')
                ins(f'store float %eval_{u}_{j}_{i}, ptr addrspace(1) %eyptr_{u}_{j}_{i}, align 4')
                ins(f'br label %epi_n_{u}_{j}_{i}')
                a(f'epi_n_{u}_{j}_{i}:')
            ins(f'br label %epi_u_end_{u}_{j}')
            a(f'epi_u_end_{u}_{j}:')
        ins(f'br label %epi_j{j}_end')
        a(f'epi_j{j}_end:')
    ins('ret void')
    a('}')
    return '\n'.join(L)


def q4k_tile_shim():
    """LLVM shim for one 32x32 Q4_K x Q8_0 WMMA tile (2x2 WMMA block, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)
    def vSplat(n, v):
        return '<%s>' % ', '.join('i32 %d' % v for _ in range(n))
    mask = vSplat(8, 0x0F0F0F0F)
    shift4 = vSplat(8, 4)
    ones = vSplat(4, 16843009)
    a('define internal void @__vein_gpu_q4k_tile(i64 %a, i64 %b, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %lane) #902 {')
    a('entry:')
    ins('%slot = and i32 %lane, 15')
    ins('%odd = lshr i32 %lane, 4')
    ins('%arow0 = add i32 %row0, %slot')
    ins('%arow1 = add i32 %arow0, 16')
    ins('%bcol0 = add i32 %col0, %slot')
    ins('%bcol1 = add i32 %bcol0, 16')
    ins('%aok0 = icmp slt i32 %arow0, %m')
    ins('%aok1 = icmp slt i32 %arow1, %m')
    ins('%bok0 = icmp slt i32 %bcol0, %n')
    ins('%bok1 = icmp slt i32 %bcol1, %n')
    ins('%as0 = select i1 %aok0, i32 %arow0, i32 0')
    ins('%as1 = select i1 %aok1, i32 %arow1, i32 0')
    ins('%bs0 = select i1 %bok0, i32 %bcol0, i32 0')
    ins('%bs1 = select i1 %bok1, i32 %bcol1, i32 0')
    ins('%nq = ashr i32 %k, 8')
    ins('%nb32 = ashr i32 %k, 5')
    ins('%nq64 = zext i32 %nq to i64')
    ins('%nb3264 = zext i32 %nb32 to i64')
    ins('%q4row = mul i64 %nq64, 144')
    ins('%q8row = mul i64 %nb3264, 34')
    ins('%rbase0 = add i32 %row0, %odd')
    ins('%rbase1 = add i32 %rbase0, 16')
    for rh in (0, 1):
        for i in range(8):
            ins('%%r%d_%d = add i32 %%rbase%d, %d' % (rh, i, rh, 2*i))
            ins('%%rv%d_%d = icmp slt i32 %%r%d_%d, %%m' % (rh, i, rh, i))
            ins('%%rs%d_%d = select i1 %%rv%d_%d, i32 %%r%d_%d, i32 0' % (rh, i, rh, i, rh, i))
            ins('%%rz%d_%d = zext i32 %%rs%d_%d to i64' % (rh, i, rh, i))
            ins('%%rb%d_%d = mul i64 %%rz%d_%d, %%q4row' % (rh, i, rh, i))
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%cbase = mul i32 %lane, 32')
    ins('%cp0 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %cbase')
    for t, off in enumerate((8, 16, 24), start=1):
        ins('%%cc%d = add i32 %%cbase, %d' % (t, off))
        ins('%%cp%d = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %%cc%d' % (t, t))
    ins('%has = icmp sgt i32 %nq, 0')
    ins('br i1 %has, label %qloop, label %zero')
    a('qloop:')
    ins('%qb = phi i32 [ 0, %entry ], [ %qbnext, %qlatch ]')
    for t in range(4):
        ins('%%acc%d = phi <8 x float> [ zeroinitializer, %%entry ], [ %%acc%d_8, %%qlatch ]' % (t, t))
    ins('%qb64 = zext i32 %qb to i64')
    ins('%qboff = mul i64 %qb64, 144')
    ins('%qbb8 = mul i64 %qb64, 272')
    # Each lane decodes its own row's eight (scale*d, min*dmin) pairs once into LDS.
    ins('%rld = add i32 %row0, %lane')
    ins('%rldv = icmp slt i32 %rld, %m')
    ins('%rlds = select i1 %rldv, i32 %rld, i32 0')
    ins('%rldz = zext i32 %rlds to i64')
    ins('%rldoff = mul i64 %rldz, %q4row')
    ins('%rldblk = add i64 %rldoff, %qboff')
    ins('%rldp = getelementptr i8, ptr addrspace(1) %al, i64 %rldblk')
    ins('%rldv4 = load <4 x i32>, ptr addrspace(1) %rldp, align 16')
    ins('%sdh = extractelement <4 x i32> %rldv4, i32 0')
    ins('%sdw0 = extractelement <4 x i32> %rldv4, i32 1')
    ins('%sdw1 = extractelement <4 x i32> %rldv4, i32 2')
    ins('%sdw2 = extractelement <4 x i32> %rldv4, i32 3')
    ins('%sdhl = trunc i32 %sdh to i16')
    ins('%sdhlb = bitcast i16 %sdhl to half')
    ins('%sddf = fpext half %sdhlb to float')
    ins('%sdhh = lshr i32 %sdh, 16')
    ins('%sdhht = trunc i32 %sdhh to i16')
    ins('%sdhhtb = bitcast i16 %sdhht to half')
    ins('%sddmf = fpext half %sdhhtb to float')
    ins('%sgrh = lshr i32 %lane, 4')
    ins('%sgodd = and i32 %lane, 1')
    ins('%sg = shl i32 %sgrh, 1')
    ins('%sgrp = or i32 %sg, %sgodd')
    ins('%sglane = and i32 %lane, 14')
    ins('%slk = lshr i32 %sglane, 1')
    ins('%sg16 = shl i32 %sgrp, 4')
    ins('%sgoff = add i32 %sg16, %slk')
    for j in range(8):
        if j < 4:
            ins('%%sdscsh%d = lshr i32 %%sdw0, %d' % (j, 8*j))
            ins('%%sdsc%d = and i32 %%sdscsh%d, 63' % (j, j))
            ins('%%sdmnsh%d = lshr i32 %%sdw1, %d' % (j, 8*j))
            ins('%%sdmn%d = and i32 %%sdmnsh%d, 63' % (j, j))
        else:
            jj = j - 4
            ins('%%sdscloh%d = lshr i32 %%sdw2, %d' % (j, 8*jj))
            ins('%%sdsclo%d = and i32 %%sdscloh%d, 15' % (j, j))
            ins('%%sdschih%d = lshr i32 %%sdw0, %d' % (j, 8*jj + 6))
            ins('%%sdschi%d = and i32 %%sdschih%d, 3' % (j, j))
            ins('%%sdschish%d = shl i32 %%sdschi%d, 4' % (j, j))
            ins('%%sdsc%d = or i32 %%sdsclo%d, %%sdschish%d' % (j, j, j))
            ins('%%sdmnloh%d = lshr i32 %%sdw2, %d' % (j, 8*jj + 4))
            ins('%%sdmnlo%d = and i32 %%sdmnloh%d, 15' % (j, j))
            # fix: mn high comes from sdw1 bits 8*jj+6, matching old w1
            ins('%%sdmnhih%d = lshr i32 %%sdw1, %d' % (j, 8*jj + 6))
            ins('%%sdmnhi%d = and i32 %%sdmnhih%d, 3' % (j, j))
            ins('%%sdmnhish%d = shl i32 %%sdmnhi%d, 4' % (j, j))
            ins('%%sdmn%d = or i32 %%sdmnlo%d, %%sdmnhish%d' % (j, j, j))
        ins('%%sdscf%d = uitofp i32 %%sdsc%d to float' % (j, j))
        ins('%%sdmnf%d = uitofp i32 %%sdmn%d to float' % (j, j))
        ins('%%sdw1r%d = fmul float %%sddf, %%sdscf%d' % (j, j))
        ins('%%sdw2r%d = fmul float %%sddmf, %%sdmnf%d' % (j, j))
        ins('%%sdidx%d = add i32 %%sgoff, %d' % (j, j*64))
        ins('%%sdptr%d = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %%sdidx%d' % (j, j))
        ins('store float %%sdw1r%d, ptr addrspace(3) %%sdptr%d, align 4' % (j, j))
        ins('%%sdidx2_%d = add i32 %%sdidx%d, 8' % (j, j))
        ins('%%sdptr2_%d = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %%sdidx2_%d' % (j, j))
        ins('store float %%sdw2r%d, ptr addrspace(3) %%sdptr2_%d, align 4' % (j, j))
    ins('fence syncscope("workgroup") release')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('fence syncscope("workgroup") acquire')
    for j in range(8):
        qoff = 16 + 32 * (j >> 1)
        ins('%%bj%d = add i64 %%qbb8, %d' % (j, j*34))
        for ch in (0, 1):
            ins('%%bbz%d_%d = zext i32 %%bs%d to i64' % (ch, j, ch))
            ins('%%bbs%d_%d = mul i64 %%bbz%d_%d, %%q8row' % (ch, j, ch, j))
            ins('%%bblk%d_%d = add i64 %%bbs%d_%d, %%bj%d' % (ch, j, ch, j, j))
            ins('%%bsp%d_%d = getelementptr i8, ptr addrspace(1) %%bl, i64 %%bblk%d_%d' % (ch, j, ch, j))
            ins('%%dah%d_%d = load i16, ptr addrspace(1) %%bsp%d_%d, align 2' % (ch, j, ch, j))
            ins('%%dahb%d_%d = bitcast i16 %%dah%d_%d to half' % (ch, j, ch, j))
            ins('%%daf%d_%d = fpext half %%dahb%d_%d to float' % (ch, j, ch, j))
            ins('%%da%d_%d = select i1 %%bok%d, float %%daf%d_%d, float 0.0' % (ch, j, ch, ch, j))
            ins('%%blo%d_%d = add i64 %%bblk%d_%d, 2' % (ch, j, ch, j))
            ins('%%blop%d_%d = getelementptr i8, ptr addrspace(1) %%bl, i64 %%blo%d_%d' % (ch, j, ch, j))
            ins('%%blw%d_%d = load <4 x i32>, ptr addrspace(1) %%blop%d_%d, align 2' % (ch, j, ch, j))
            ins('%%bvl%d_%d = select i1 %%bok%d, <4 x i32> %%blw%d_%d, <4 x i32> zeroinitializer' % (ch, j, ch, ch, j))
            ins('%%bhi%d_%d = add i64 %%bblk%d_%d, 18' % (ch, j, ch, j))
            ins('%%bhip%d_%d = getelementptr i8, ptr addrspace(1) %%bl, i64 %%bhi%d_%d' % (ch, j, ch, j))
            ins('%%bhw%d_%d = load <4 x i32>, ptr addrspace(1) %%bhip%d_%d, align 2' % (ch, j, ch, j))
            ins('%%bvh%d_%d = select i1 %%bok%d, <4 x i32> %%bhw%d_%d, <4 x i32> zeroinitializer' % (ch, j, ch, ch, j))
            for w in range(4):
                ins('%%sbe%d_%d_%d = extractelement <4 x i32> %%bvl%d_%d, i32 %d' % (ch, j, w, ch, j, w))
                ins('%%sfe%d_%d_%d = extractelement <4 x i32> %%bvh%d_%d, i32 %d' % (ch, j, w, ch, j, w))
            acc = '0'
            for w in range(4):
                ins('%%sumi%d_%d_%d = call i32 @llvm.amdgcn.sdot4(i32 %%sbe%d_%d_%d, i32 16843009, i32 %s, i1 false)' % (ch, j, w, ch, j, w, acc))
                acc = '%%sumi%d_%d_%d' % (ch, j, w)
            for w in range(4):
                ins('%%sumi%d_%d_h%d = call i32 @llvm.amdgcn.sdot4(i32 %%sfe%d_%d_%d, i32 16843009, i32 %s, i1 false)' % (ch, j, w, ch, j, w, acc))
                acc = '%%sumi%d_%d_h%d' % (ch, j, w)
            ins('%%sums%d_%d = sitofp i32 %s to float' % (ch, j, acc))
        for rh in (0, 1):
            ins('%%vgrpsh%d_%d = shl i32 %d, 1' % (rh, j, rh))
            ins('%%vgrp%d_%d = or i32 %%vgrpsh%d_%d, %%odd' % (rh, j, rh, j))
            ins('%%vbasesh%d_%d = shl i32 %%vgrp%d_%d, 4' % (rh, j, rh, j))
            ins('%%vbase%d_%d = add i32 %%vbasesh%d_%d, %d' % (rh, j, rh, j, j*64))
            ins('%%vptr%d_%d = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %%vbase%d_%d' % (rh, j, rh, j))
            ins('%%vw1_%d_%d = load <8 x float>, ptr addrspace(3) %%vptr%d_%d, align 16' % (rh, j, rh, j))
            ins('%%vbase2_%d_%d = add i32 %%vbase%d_%d, 8' % (rh, j, rh, j))
            ins('%%vptr2_%d_%d = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %%vbase2_%d_%d' % (rh, j, rh, j))
            ins('%%vw2_%d_%d = load <8 x float>, ptr addrspace(3) %%vptr2_%d_%d, align 16' % (rh, j, rh, j))
            for ch in (0, 1):
                t = rh * 2 + ch
                ins('%%dat%d_%d = insertelement <8 x float> undef, float %%da%d_%d, i32 0' % (t, j, ch, j))
                ins('%%dab%d_%d = shufflevector <8 x float> %%dat%d_%d, <8 x float> undef, <8 x i32> zeroinitializer' % (t, j, t, j))
                ins('%%sv1_%d_7_%d = fmul <8 x float> %%vw1_%d_%d, %%dab%d_%d' % (t, j, rh, j, t, j))
                ins('%%sat%d_%d = insertelement <8 x float> undef, float %%sums%d_%d, i32 0' % (t, j, ch, j))
                ins('%%sab%d_%d = shufflevector <8 x float> %%sat%d_%d, <8 x float> undef, <8 x i32> zeroinitializer' % (t, j, t, j))
                ins('%%c2v%d_%d = fmul <8 x float> %%vw2_%d_%d, %%dab%d_%d' % (t, j, rh, j, t, j))
                ins('%%sv2_%d_7_%d = fmul <8 x float> %%c2v%d_%d, %%sab%d_%d' % (t, j, t, j, t, j))
            ins('%%abz%d_%d = zext i32 %%as%d to i64' % (rh, j, rh))
            ins('%%abs%d_%d = mul i64 %%abz%d_%d, %%q4row' % (rh, j, rh, j))
            ins('%%abq%d_%d = add i64 %%abs%d_%d, %%qboff' % (rh, j, rh, j))
            ins('%%aoff%d_%d = add i64 %%abq%d_%d, %d' % (rh, j, rh, j, qoff))
            ins('%%aqp%d_%d = getelementptr i8, ptr addrspace(1) %%al, i64 %%aoff%d_%d' % (rh, j, rh, j))
            ins('%%aqw%d_%d = load <8 x i32>, ptr addrspace(1) %%aqp%d_%d, align 16' % (rh, j, rh, j))
            ins('%%aqs%d_%d = select i1 %%aok%d, <8 x i32> %%aqw%d_%d, <8 x i32> zeroinitializer' % (rh, j, rh, rh, j))
            if j % 2 == 0:
                ins('%%aqn1_%d_%d = and <8 x i32> %%aqs%d_%d, %s' % (rh, j, rh, j, mask))
            else:
                ins('%%aqs1%d_%d = lshr <8 x i32> %%aqs%d_%d, %s' % (rh, j, rh, j, shift4))
                ins('%%aqn1_%d_%d = and <8 x i32> %%aqs1%d_%d, %s' % (rh, j, rh, j, mask))
            ins('%%avlo%d_%d = shufflevector <8 x i32> %%aqn1_%d_%d, <8 x i32> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>' % (rh, j, rh, j))
            ins('%%avhi%d_%d = shufflevector <8 x i32> %%aqn1_%d_%d, <8 x i32> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>' % (rh, j, rh, j))
            for ch in (0, 1):
                t = rh * 2 + ch
                ins('%%dotlo%d_%d = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %%avlo%d_%d, i1 true, <4 x i32> %%bvl%d_%d, <8 x i32> zeroinitializer, i1 true)' % (t, j, rh, j, ch, j))
                ins('%%doti%d_%d = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %%avhi%d_%d, i1 true, <4 x i32> %%bvh%d_%d, <8 x i32> %%dotlo%d_%d, i1 true)' % (t, j, rh, j, ch, j, t, j))
                ins('%%dotf%d_%d = sitofp <8 x i32> %%doti%d_%d to <8 x float>' % (t, j, t, j))
                ins('%%p1_%d_%d = fmul <8 x float> %%sv1_%d_7_%d, %%dotf%d_%d' % (t, j, t, j, t, j))
                ins('%%df_%d_%d = fsub <8 x float> %%p1_%d_%d, %%sv2_%d_7_%d' % (t, j, t, j, t, j))
                prev = '%%acc%d' % t if j == 0 else '%%acc%d_%d' % (t, j)
                ins('%%acc%d_%d = fadd <8 x float> %s, %%df_%d_%d' % (t, j+1, prev, t, j))
    ins('fence syncscope("workgroup") release')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %qlatch')
    a('qlatch:')
    ins('%qbnext = add i32 %qb, 1')
    ins('%qmore = icmp slt i32 %qbnext, %nq')
    ins('br i1 %qmore, label %qloop, label %done')
    a('done:')
    for t in range(4):
        ins('store <8 x float> %%acc%d_8, ptr addrspace(3) %%cp%d, align 4' % (t, t))
    ins('ret void')
    a('zero:')
    for t in range(4):
        ins('store <8 x float> zeroinitializer, ptr addrspace(3) %%cp%d, align 4' % t)
    ins('ret void')
    a('}')
    return '\n'.join(L)


def q6k_tile_shim():
    """LLVM shim for a 2x2 block of 16x16 Q6_K x Q8_0 WMMA tiles (gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)
    def v4(v):
        return '<%s>' % ', '.join('i32 %d' % v for _ in range(4))
    a('define internal void @__vein_gpu_q6k_tile(i64 %a, i64 %b, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %lane) #902 {')
    a('entry:')
    ins('%slot = and i32 %lane, 15')
    ins('%odd = lshr i32 %lane, 4')
    ins('%odd4 = shl i32 %odd, 2')
    ins('%nq = ashr i32 %k, 8')
    ins('%nb32 = ashr i32 %k, 5')
    ins('%nq64 = zext i32 %nq to i64')
    ins('%nb3264 = zext i32 %nb32 to i64')
    ins('%q6row = mul i64 %nq64, 210')
    ins('%q8row = mul i64 %nb3264, 34')
    # A row fragments for the two 16-row tiles.
    for rh in range(2):
        ins(f'%ar0_{rh} = add i32 %row0, {rh * 16}')
        ins(f'%arow_{rh} = add i32 %ar0_{rh}, %slot')
        ins(f'%aok_{rh} = icmp slt i32 %arow_{rh}, %m')
        ins(f'%as_{rh} = select i1 %aok_{rh}, i32 %arow_{rh}, i32 0')
        ins(f'%asz_{rh} = zext i32 %as_{rh} to i64')
        ins(f'%abase_{rh} = mul i64 %asz_{rh}, %q6row')
    # B column fragments for the two 16-column tiles.
    for ch in range(2):
        ins(f'%bc0_{ch} = add i32 %col0, {ch * 16}')
        ins(f'%bcol_{ch} = add i32 %bc0_{ch}, %slot')
        ins(f'%bok_{ch} = icmp slt i32 %bcol_{ch}, %n')
        ins(f'%bs_{ch} = select i1 %bok_{ch}, i32 %bcol_{ch}, i32 0')
        ins(f'%bsz_{ch} = zext i32 %bs_{ch} to i64')
        ins(f'%bbase_{ch} = mul i64 %bsz_{ch}, %q8row')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%cbase = mul i32 %lane, 32')
    ins('%cp0 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %cbase')
    for t, off in ((1, 8), (2, 16), (3, 24)):
        ins(f'%cb{t} = add i32 %cbase, {off}')
        ins(f'%cp{t} = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %cb{t}')
    ins('%has = icmp sgt i32 %nq, 0')
    ins('br i1 %has, label %qloop, label %zero')
    a('qloop:')
    ins('%qb = phi i32 [ 0, %entry ], [ %qbnext, %qlatch ]')
    for rh in range(2):
        for ch in range(2):
            ins(f'%qacc_{rh}{ch} = phi <8 x float> [ zeroinitializer, %entry ], [ %jaccn_{rh}{ch}, %qlatch ]')
    ins('%qb64 = zext i32 %qb to i64')
    ins('%qboff = mul i64 %qb64, 210')
    ins('%bqboff = mul i64 %qb64, 272')
    # Stage all 32 output-row scale blocks + f16 d cooperatively into LDS.
    ins('%rld = add i32 %row0, %lane')
    ins('%rldv = icmp slt i32 %rld, %m')
    ins('%rlds = select i1 %rldv, i32 %rld, i32 0')
    ins('%rldz = zext i32 %rlds to i64')
    ins('%rldoff = mul i64 %rldz, %q6row')
    ins('%rldblk = add i64 %rldoff, %qboff')
    ins('%scblk = add i64 %rldblk, 192')
    ins('%scp = getelementptr i8, ptr addrspace(1) %al, i64 %scblk')
    ins('%scw = load <4 x i32>, ptr addrspace(1) %scp, align 2')
    ins('%scv = select i1 %rldv, <4 x i32> %scw, <4 x i32> zeroinitializer')
    ins('%lane4 = mul i32 %lane, 4')
    ins('%ldst = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %lane4')
    ins('store <4 x i32> %scv, ptr addrspace(3) %ldst, align 16')
    ins('%dblk = add i64 %rldblk, 208')
    ins('%dgp = getelementptr i8, ptr addrspace(1) %al, i64 %dblk')
    ins('%dg16 = load i16, ptr addrspace(1) %dgp, align 2')
    ins('%dgw = zext i16 %dg16 to i32')
    ins('%dgwv = select i1 %rldv, i32 %dgw, i32 0')
    ins('%ladd = add i32 %lane, 128')
    ins('%ldstp = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %ladd')
    ins('store i32 %dgwv, ptr addrspace(3) %ldstp, align 4')
    ins('fence syncscope("workgroup") release')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('fence syncscope("workgroup") acquire')
    # Per-qb f16 d for all 16 output rows owned by this lane.
    for rh in range(2):
        for i in range(8):
            ins(f'%di_{rh}_{i} = add i32 %odd, {rh * 16 + i * 2 + 128}')
            ins(f'%dip_{rh}_{i} = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %di_{rh}_{i}')
            ins(f'%diw_{rh}_{i} = load i32, ptr addrspace(3) %dip_{rh}_{i}, align 4')
            ins(f'%dit_{rh}_{i} = trunc i32 %diw_{rh}_{i} to i16')
            ins(f'%dih_{rh}_{i} = bitcast i16 %dit_{rh}_{i} to half')
            ins(f'%df_{rh}_{i} = fpext half %dih_{rh}_{i} to float')
    ins('br label %jloop')
    a('jloop:')
    ins('%j = phi i32 [ 0, %qloop ], [ %jnext, %jlatch ]')
    for rh in range(2):
        for ch in range(2):
            ins(f'%jacc_{rh}{ch} = phi <8 x float> [ %qacc_{rh}{ch}, %qloop ], [ %jaccn_{rh}{ch}, %jlatch ]')
    ins('%j64 = zext i32 %j to i64')
    ins('%joff = mul i64 %j64, 34')
    ins('%j272 = mul i64 %j64, 34')
    ins('%hb = lshr i32 %j, 2')
    ins('%jl = and i32 %j, 3')
    ins('%jjbase = shl i32 %jl, 1')
    for ch in range(2):
        ins(f'%bb{ch} = add i64 %bbase_{ch}, %bqboff')
        ins(f'%bsb_{ch} = add i64 %bb{ch}, %joff')
        ins(f'%bsp_{ch} = getelementptr i8, ptr addrspace(1) %bl, i64 %bsb_{ch}')
        ins(f'%dah_{ch} = load i16, ptr addrspace(1) %bsp_{ch}, align 2')
        ins(f'%dahb_{ch} = bitcast i16 %dah_{ch} to half')
        ins(f'%daf_{ch} = fpext half %dahb_{ch} to float')
        ins(f'%da_{ch} = select i1 %bok_{ch}, float %daf_{ch}, float 0.0')
    for h in range(2):
        ins(f'%jj{h} = add i32 %jjbase, {h}')
        ins(f'%qlohb{h} = shl i32 %hb, 6')
        ins(f'%qljj{h} = and i32 %jj{h}, 3')
        ins(f'%qljjs{h} = shl i32 %qljj{h}, 4')
        ins(f'%qlo{h} = add i32 %qlohb{h}, %qljjs{h}')
        ins(f'%qlo64_{h} = zext i32 %qlo{h} to i64')
        ins(f'%qhop{h} = shl i32 %hb, 5')
        ins(f'%qhip{h} = add i32 %qhop{h}, 128')
        ins(f'%qhj{h} = and i32 %jj{h}, 1')
        ins(f'%qhjs{h} = shl i32 %qhj{h}, 4')
        ins(f'%qho{h} = add i32 %qhip{h}, %qhjs{h}')
        ins(f'%qho64_{h} = zext i32 %qho{h} to i64')
        ins(f'%nibf{h} = and i32 %jj{h}, 4')
        ins(f'%nibhi{h} = icmp ne i32 %nibf{h}, 0')
        ins(f'%qs1_{h} = and i32 %jj{h}, 2')
        ins(f'%qs2_{h} = and i32 %jj{h}, 4')
        ins(f'%qshift{h} = add i32 %qs1_{h}, %qs2_{h}')
        ins(f'%gshb{h} = shl i32 %hb, 3')
        ins(f'%gs{h} = add i32 %jjbase, {h}')
        ins(f'%gidx{h} = add i32 %gs{h}, %gshb{h}')
        ins(f'%gword{h} = lshr i32 %gidx{h}, 2')
        ins(f'%gbit{h} = and i32 %gidx{h}, 3')
        ins(f'%gsh{h} = shl i32 %gbit{h}, 3')
        ins(f'%swbase{h} = add i32 %gword{h}, %odd4')
        for ch in range(2):
            ins(f'%bco_{ch}_{h} = add i64 %bsb_{ch}, {2 + 16 * h}')
            ins(f'%bcp_{ch}_{h} = getelementptr i8, ptr addrspace(1) %bl, i64 %bco_{ch}_{h}')
            ins(f'%bcw_{ch}_{h} = load <4 x i32>, ptr addrspace(1) %bcp_{ch}_{h}, align 2')
            ins(f'%bf_{ch}_{h} = select i1 %bok_{ch}, <4 x i32> %bcw_{ch}_{h}, <4 x i32> zeroinitializer')
        for rh in range(2):
            ins(f'%aqb_{rh}_{h} = add i64 %abase_{rh}, %qboff')
            ins(f'%qlp_{rh}_{h} = add i64 %aqb_{rh}_{h}, %qlo64_{h}')
            ins(f'%qlpp_{rh}_{h} = getelementptr i8, ptr addrspace(1) %al, i64 %qlp_{rh}_{h}')
            ins(f'%qlw_{rh}_{h} = load <4 x i32>, ptr addrspace(1) %qlpp_{rh}_{h}, align 2')
            ins(f'%qls_{rh}_{h} = select i1 %aok_{rh}, <4 x i32> %qlw_{rh}_{h}, <4 x i32> zeroinitializer')
            ins(f'%qhp_{rh}_{h} = add i64 %aqb_{rh}_{h}, %qho64_{h}')
            ins(f'%qhpp_{rh}_{h} = getelementptr i8, ptr addrspace(1) %al, i64 %qhp_{rh}_{h}')
            ins(f'%qhw_{rh}_{h} = load <4 x i32>, ptr addrspace(1) %qhpp_{rh}_{h}, align 2')
            ins(f'%qhs_{rh}_{h} = select i1 %aok_{rh}, <4 x i32> %qhw_{rh}_{h}, <4 x i32> zeroinitializer')
            ins(f'%qll_{rh}_{h} = and <4 x i32> %qls_{rh}_{h}, {v4(0x0F0F0F0F)}')
            ins(f'%qlh_{rh}_{h} = lshr <4 x i32> %qls_{rh}_{h}, {v4(4)}')
            ins(f'%qlhm_{rh}_{h} = and <4 x i32> %qlh_{rh}_{h}, {v4(0x0F0F0F0F)}')
            ins(f'%qlnib_{rh}_{h} = select i1 %nibhi{h}, <4 x i32> %qlhm_{rh}_{h}, <4 x i32> %qll_{rh}_{h}')
            ins(f'%qshvi_{rh}_{h} = insertelement <4 x i32> undef, i32 %qshift{h}, i32 0')
            ins(f'%qshv_{rh}_{h} = shufflevector <4 x i32> %qshvi_{rh}_{h}, <4 x i32> undef, <4 x i32> zeroinitializer')
            ins(f'%qhsh_{rh}_{h} = lshr <4 x i32> %qhs_{rh}_{h}, %qshv_{rh}_{h}')
            ins(f'%qh2_{rh}_{h} = and <4 x i32> %qhsh_{rh}_{h}, {v4(0x03030303)}')
            ins(f'%qh4_{rh}_{h} = shl <4 x i32> %qh2_{rh}_{h}, {v4(4)}')
            ins(f'%qcode_{rh}_{h} = or <4 x i32> %qlnib_{rh}_{h}, %qh4_{rh}_{h}')
            ins(f'%qxor_{rh}_{h} = xor <4 x i32> %qcode_{rh}_{h}, {v4(0x20202020)}')
            ins(f'%qb5a_{rh}_{h} = and <4 x i32> %qxor_{rh}_{h}, {v4(0x20202020)}')
            ins(f'%qb5_{rh}_{h} = lshr <4 x i32> %qb5a_{rh}_{h}, {v4(5)}')
            ins(f'%qsm_{rh}_{h} = mul <4 x i32> %qb5_{rh}_{h}, {v4(192)}')
            ins(f'%af_{rh}_{h} = or <4 x i32> %qxor_{rh}_{h}, %qsm_{rh}_{h}')
            for i in range(8):
                ins(f'%swi_{rh}_{i}_{h} = add i32 %swbase{h}, {rh * 64 + i * 8}')
                ins(f'%swp_{rh}_{i}_{h} = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %swi_{rh}_{i}_{h}')
                ins(f'%sww_{rh}_{i}_{h} = load i32, ptr addrspace(3) %swp_{rh}_{i}_{h}, align 4')
                ins(f'%swsh_{rh}_{i}_{h} = lshr i32 %sww_{rh}_{i}_{h}, %gsh{h}')
                ins(f'%swt_{rh}_{i}_{h} = trunc i32 %swsh_{rh}_{i}_{h} to i8')
                ins(f'%sbe_{rh}_{i}_{h} = sext i8 %swt_{rh}_{i}_{h} to i32')
                ins(f'%scf_{rh}_{i}_{h} = sitofp i32 %sbe_{rh}_{i}_{h} to float')
                ins(f'%w_{rh}_{i}_{h} = fmul float %df_{rh}_{i}, %scf_{rh}_{i}_{h}')
                for ch in range(2):
                    ins(f'%cf_{rh}_{ch}_{i}_{h} = fmul float %da_{ch}, %w_{rh}_{i}_{h}')
                    prev = 'undef' if i == 0 else f'%sv_{rh}_{ch}_{i-1}_{h}'
                    ins(f'%sv_{rh}_{ch}_{i}_{h} = insertelement <8 x float> {prev}, float %cf_{rh}_{ch}_{i}_{h}, i32 {i}')
            for ch in range(2):
                ins(f'%doti_{rh}_{ch}_{h} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_{rh}_{h}, i1 true, <4 x i32> %bf_{ch}_{h}, <8 x i32> zeroinitializer, i1 true)')
                ins(f'%dotf_{rh}_{ch}_{h} = sitofp <8 x i32> %doti_{rh}_{ch}_{h} to <8 x float>')
                ins(f'%prod_{rh}_{ch}_{h} = fmul <8 x float> %dotf_{rh}_{ch}_{h}, %sv_{rh}_{ch}_{7}_{h}')
                prev = f'%jacc_{rh}{ch}' if h == 0 else f'%jacc_{rh}{ch}_h0'
                name = f'%jacc_{rh}{ch}_h{h}' if h == 0 else f'%jaccn_{rh}{ch}'
                ins(f'{name} = fadd <8 x float> {prev}, %prod_{rh}_{ch}_{h}')
    ins('br label %jlatch')
    a('jlatch:')
    ins('%jnext = add i32 %j, 1')
    ins('%jmore = icmp slt i32 %jnext, 8')
    ins('br i1 %jmore, label %jloop, label %qlatch')
    a('qlatch:')
    ins('fence syncscope("workgroup") release')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('fence syncscope("workgroup") acquire')
    ins('%qbnext = add i32 %qb, 1')
    ins('%qmore = icmp slt i32 %qbnext, %nq')
    ins('br i1 %qmore, label %qloop, label %done')
    a('done:')
    t = 0
    for rh in range(2):
        for ch in range(2):
            ins(f'store <8 x float> %jaccn_{rh}{ch}, ptr addrspace(3) %cp{t}, align 4')
            t += 1
    ins('ret void')
    a('zero:')
    for t in range(4):
        ins(f'store <8 x float> zeroinitializer, ptr addrspace(3) %cp{t}, align 4')
    ins('ret void')
    a('}')
    return '\n'.join(L)


def amdgcn_defs(threads):
    return f'''@__vein_smem = internal addrspace(3) global [1024 x i32] undef, align 4

define internal i32 @__vein_gpu_tid() #901 {{
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  ret i32 %t
}}

define internal i32 @__vein_gpu_ntid() #901 {{
  ret i32 {threads}
}}

define internal i32 @__vein_gpu_bid_x() #901 {{
  %b = call i32 @llvm.amdgcn.workgroup.id.x()
  ret i32 %b
}}

define internal i32 @__vein_gpu_bid_y() #901 {{
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  ret i32 %b
}}

define internal void @__vein_gpu_sync() #902 {{
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  ret void
}}

define internal i32 @__vein_gpu_wave_sum_u32(i32 %v) #901 {{
  %s = call i32 @llvm.amdgcn.wave.reduce.add.i32(i32 %v, i32 0)
  ret i32 %s
}}

define internal i32 @__vein_gpu_wave_readlane_u32(i32 %v, i32 %lane) #901 {{
  %r = call i32 @llvm.amdgcn.readlane.i32(i32 %v, i32 %lane)
  ret i32 %r
}}

define internal i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx) #901 {{
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr i32, ptr addrspace(1) %p, i64 %idx
  %v = load i32, ptr addrspace(1) %q, align 4
  ret i32 %v
}}

define internal void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %val) #902 {{
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr i32, ptr addrspace(1) %p, i64 %idx
  store i32 %val, ptr addrspace(1) %q, align 4
  ret void
}}

define internal i32 @__vein_gpu_ld_i32(i64 %base, i64 %idx) #901 {{
  %v = call i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx)
  ret i32 %v
}}

define internal void @__vein_gpu_st_i32(i64 %base, i64 %idx, i32 %val) #902 {{
  call void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %val)
  ret void
}}

define internal float @__vein_gpu_ld_f32(i64 %base, i64 %idx) #901 {{
  %w = call i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx)
  %v = bitcast i32 %w to float
  ret float %v
}}

define internal void @__vein_gpu_st_f32(i64 %base, i64 %idx, float %val) #902 {{
  %w = bitcast float %val to i32
  call void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %w)
  ret void
}}

define internal float @__vein_gpu_smem_ld_f32(i32 %idx) #901 {{
  %w = call i32 @__vein_gpu_smem_ld_u32(i32 %idx)
  %v = bitcast i32 %w to float
  ret float %v
}}

define internal void @__vein_gpu_smem_st_f32(i32 %idx, float %val) #902 {{
  %w = bitcast float %val to i32
  call void @__vein_gpu_smem_st_u32(i32 %idx, i32 %w)
  ret void
}}

define internal float @__vein_gpu_fdiv_f32(float %a, float %b) #901 {{
  %q = fdiv float %a, %b
  ret float %q
}}

define internal float @__vein_gpu_sqrt_f32(float %a) #901 {{
  %q = call float @llvm.sqrt.f32(float %a)
  ret float %q
}}

define internal float @__vein_gpu_rsqrt_f32(float %a) #901 {{
  %s = call float @llvm.sqrt.f32(float %a)
  %q = fdiv float 1.0, %s
  ret float %q
}}

define internal i32 @__vein_gpu_ld_byte(i64 %base, i64 %idx) #901 {{
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr i8, ptr addrspace(1) %p, i64 %idx
  %v = load i8, ptr addrspace(1) %q, align 1
  %z = zext i8 %v to i32
  ret i32 %z
}}

define internal i32 @__vein_gpu_smem_ld_i32(i32 %idx) #901 {{
  %v = call i32 @__vein_gpu_smem_ld_u32(i32 %idx)
  ret i32 %v
}}

define internal i32 @__vein_gpu_smem_ld_u32(i32 %idx) #901 {{
  %q = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %idx
  %v = load i32, ptr addrspace(3) %q, align 4
  ret i32 %v
}}

define internal void @__vein_gpu_smem_st_u32(i32 %idx, i32 %val) #902 {{
  %q = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %idx
  store i32 %val, ptr addrspace(3) %q, align 4
  ret void
}}

define internal void @__vein_gpu_smem_st_i32(i32 %idx, i32 %val) #902 {{
  call void @__vein_gpu_smem_st_u32(i32 %idx, i32 %val)
  ret void
}}

define internal void @__vein_gpu_wmma_step2(i64 %a, i64 %aw0, i64 %aw1, i64 %b, i64 %bw0, i64 %bw1, i32 %oka0, i32 %oka1, i32 %okb0, i32 %okb1, i32 %lane, i32 %nblocks) #902 {{
entry:
  %al = inttoptr i64 %a to ptr addrspace(1)
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %l32 = mul i32 %lane, 32
  %cp0 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %l32
  %c0init = load <8 x float>, ptr addrspace(3) %cp0, align 4
  %o1e = add i32 %l32, 8
  %cp1 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %o1e
  %c1init = load <8 x float>, ptr addrspace(3) %cp1, align 4
  %o2e = add i32 %l32, 16
  %cp2 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %o2e
  %c2init = load <8 x float>, ptr addrspace(3) %cp2, align 4
  %o3e = add i32 %l32, 24
  %cp3 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %o3e
  %c3init = load <8 x float>, ptr addrspace(3) %cp3, align 4
  %has = icmp sgt i32 %nblocks, 0
  br i1 %has, label %loop, label %done
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %latch ]
  %c0 = phi <8 x float> [ %c0init, %entry ], [ %d0, %latch ]
  %c1 = phi <8 x float> [ %c1init, %entry ], [ %d1, %latch ]
  %c2 = phi <8 x float> [ %c2init, %entry ], [ %d2, %latch ]
  %c3 = phi <8 x float> [ %c3init, %entry ], [ %d3, %latch ]
  %i64 = sext i32 %i to i64
  %koff = shl i64 %i64, 3
  %aw0i = add i64 %aw0, %koff
  %aw1i = add i64 %aw1, %koff
  %bw0i = add i64 %bw0, %koff
  %bw1i = add i64 %bw1, %koff
  %ap0 = getelementptr i32, ptr addrspace(1) %al, i64 %aw0i
  %ap1 = getelementptr i32, ptr addrspace(1) %al, i64 %aw1i
  %bp0 = getelementptr i32, ptr addrspace(1) %bl, i64 %bw0i
  %bp1 = getelementptr i32, ptr addrspace(1) %bl, i64 %bw1i
  %a0w = load <8 x i32>, ptr addrspace(1) %ap0, align 16
  %voka0 = icmp ne i32 %oka0, 0
  %av0w = select i1 %voka0, <8 x i32> %a0w, <8 x i32> zeroinitializer
  %av0 = bitcast <8 x i32> %av0w to <16 x i16>
  %a1w = load <8 x i32>, ptr addrspace(1) %ap1, align 16
  %voka1 = icmp ne i32 %oka1, 0
  %av1w = select i1 %voka1, <8 x i32> %a1w, <8 x i32> zeroinitializer
  %av1 = bitcast <8 x i32> %av1w to <16 x i16>
  %b0w = load <8 x i32>, ptr addrspace(1) %bp0, align 16
  %vokb0 = icmp ne i32 %okb0, 0
  %bv0w = select i1 %vokb0, <8 x i32> %b0w, <8 x i32> zeroinitializer
  %bv0 = bitcast <8 x i32> %bv0w to <16 x i16>
  %b1w = load <8 x i32>, ptr addrspace(1) %bp1, align 16
  %vokb1 = icmp ne i32 %okb1, 0
  %bv1w = select i1 %vokb1, <8 x i32> %b1w, <8 x i32> zeroinitializer
  %bv1 = bitcast <8 x i32> %bv1w to <16 x i16>
  %d0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %av0, <16 x i16> %bv0, <8 x float> %c0)
  %d1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %av0, <16 x i16> %bv1, <8 x float> %c1)
  %d2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %av1, <16 x i16> %bv0, <8 x float> %c2)
  %d3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %av1, <16 x i16> %bv1, <8 x float> %c3)
  br label %latch
latch:
  %inext = add i32 %i, 1
  %more = icmp slt i32 %inext, %nblocks
  br i1 %more, label %loop, label %store
store:
  store <8 x float> %d0, ptr addrspace(3) %cp0, align 4
  store <8 x float> %d1, ptr addrspace(3) %cp1, align 4
  store <8 x float> %d2, ptr addrspace(3) %cp2, align 4
  store <8 x float> %d3, ptr addrspace(3) %cp3, align 4
  ret void
done:
  ret void
}}

define internal void @__vein_gpu_wmma_step2_i8(i64 %a, i64 %aw0, i64 %aw1, i64 %b, i64 %bw0, i64 %bw1, i32 %oka0, i32 %oka1, i32 %okb0, i32 %okb1, i32 %lane, i32 %nblocks) #902 {{
entry:
  %al = inttoptr i64 %a to ptr addrspace(1)
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %l32 = mul i32 %lane, 32
  %cp0 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %l32
  %c0init = load <8 x i32>, ptr addrspace(3) %cp0, align 4
  %o1e = add i32 %l32, 8
  %cp1 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %o1e
  %c1init = load <8 x i32>, ptr addrspace(3) %cp1, align 4
  %o2e = add i32 %l32, 16
  %cp2 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %o2e
  %c2init = load <8 x i32>, ptr addrspace(3) %cp2, align 4
  %o3e = add i32 %l32, 24
  %cp3 = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %o3e
  %c3init = load <8 x i32>, ptr addrspace(3) %cp3, align 4
  %has = icmp sgt i32 %nblocks, 0
  br i1 %has, label %loop, label %done
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %latch ]
  %c0 = phi <8 x i32> [ %c0init, %entry ], [ %d0, %latch ]
  %c1 = phi <8 x i32> [ %c1init, %entry ], [ %d1, %latch ]
  %c2 = phi <8 x i32> [ %c2init, %entry ], [ %d2, %latch ]
  %c3 = phi <8 x i32> [ %c3init, %entry ], [ %d3, %latch ]
  %i64 = sext i32 %i to i64
  %koff = shl i64 %i64, 2
  %aw0i = add i64 %aw0, %koff
  %aw1i = add i64 %aw1, %koff
  %bw0i = add i64 %bw0, %koff
  %bw1i = add i64 %bw1, %koff
  %ap0 = getelementptr i32, ptr addrspace(1) %al, i64 %aw0i
  %ap1 = getelementptr i32, ptr addrspace(1) %al, i64 %aw1i
  %bp0 = getelementptr i32, ptr addrspace(1) %bl, i64 %bw0i
  %bp1 = getelementptr i32, ptr addrspace(1) %bl, i64 %bw1i
  %a0w = load <4 x i32>, ptr addrspace(1) %ap0, align 16
  %voka0 = icmp ne i32 %oka0, 0
  %av0 = select i1 %voka0, <4 x i32> %a0w, <4 x i32> zeroinitializer
  %a1w = load <4 x i32>, ptr addrspace(1) %ap1, align 16
  %voka1 = icmp ne i32 %oka1, 0
  %av1 = select i1 %voka1, <4 x i32> %a1w, <4 x i32> zeroinitializer
  %b0w = load <4 x i32>, ptr addrspace(1) %bp0, align 16
  %vokb0 = icmp ne i32 %okb0, 0
  %bv0 = select i1 %vokb0, <4 x i32> %b0w, <4 x i32> zeroinitializer
  %b1w = load <4 x i32>, ptr addrspace(1) %bp1, align 16
  %vokb1 = icmp ne i32 %okb1, 0
  %bv1 = select i1 %vokb1, <4 x i32> %b1w, <4 x i32> zeroinitializer
  %d0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %av0, i1 true, <4 x i32> %bv0, <8 x i32> %c0, i1 true)
  %d1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %av0, i1 true, <4 x i32> %bv1, <8 x i32> %c1, i1 true)
  %d2 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %av1, i1 true, <4 x i32> %bv0, <8 x i32> %c2, i1 true)
  %d3 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %av1, i1 true, <4 x i32> %bv1, <8 x i32> %c3, i1 true)
  br label %latch
latch:
  %inext = add i32 %i, 1
  %more = icmp slt i32 %inext, %nblocks
  br i1 %more, label %loop, label %store
store:
  store <8 x i32> %d0, ptr addrspace(3) %cp0, align 4
  store <8 x i32> %d1, ptr addrspace(3) %cp1, align 4
  store <8 x i32> %d2, ptr addrspace(3) %cp2, align 4
  store <8 x i32> %d3, ptr addrspace(3) %cp3, align 4
  ret void
done:
  ret void
}}
{q6k_tile_shim()}
{q6kf16_tile_shim()}
{q4k_tile_shim()}
{q4kf16_tile_shim()}
{q4kf16_tile_half_shim()}
{q5kf16_tile_shim()}
{q5kf16_tile_half_shim()}
{q8_tile_shim()}
{q8f16_tile_shim()}
{q8q8_tile_shim()}
attributes #901 = {{ alwaysinline nounwind }}
attributes #902 = {{ alwaysinline nounwind }}
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @llvm.amdgcn.workgroup.id.y()
declare void @llvm.amdgcn.s.barrier()
declare void @llvm.amdgcn.sched.barrier(i32)
declare i32 @llvm.amdgcn.perm(i32, i32, i32)
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1)
declare <2 x half> @llvm.fma.v2f16(<2 x half>, <2 x half>, <2 x half>)
declare i32 @llvm.amdgcn.wave.reduce.add.i32(i32, i32)
declare i32 @llvm.amdgcn.readlane.i32(i32, i32)
declare float @llvm.sqrt.f32(float)
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16>, <16 x i16>, <8 x float>)
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>)
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1)
declare void @llvm.trap()'''


AMDGPU_SHIM_DECLS = {'llvm.amdgcn.workitem.id.x', 'llvm.amdgcn.workgroup.id.x', 'llvm.amdgcn.workgroup.id.y',
                     'llvm.amdgcn.s.barrier', 'llvm.amdgcn.sched.barrier', 'llvm.amdgcn.perm',
                     'llvm.amdgcn.permlanex16', 'llvm.fma.v2f16', 'llvm.amdgcn.wave.reduce.add.i32',
                     'llvm.amdgcn.readlane.i32', 'llvm.sqrt.f32', 'llvm.trap',
                     'llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16',
                     'llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16',
                     'llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32'}


def amdgcn_kernel(src, short, datalayout, out_path):
    prep = prepare_kernel(src, short, 'amdgcn-amd-amdhsa')
    abi = prep['abi']
    root, threads = prep['root'], prep['threads']

    def priv(m):
        ind, reg, rest = m.group(1), m.group(2), m.group(3)
        return f'{ind}{reg}.p = alloca {rest}, addrspace(5)\n{ind}{reg} = addrspacecast ptr addrspace(5) {reg}.p to ptr'

    bodies = [re.sub(r'^(\s*)(%[\w.]+) = alloca (.*)$', priv, b, flags=re.M)
              for b in prep['bodies']]
    llvm_decls = [l for l in prep['llvm_decls']
                  if not any(f'@{n}(' in l for n in AMDGPU_SHIM_DECLS)]
    nb, ns = abi['buffers'], len(abi['scalars'])
    ptr_args = ', '.join(f'ptr addrspace(1) %a{k}' for k in range(nb))
    if ptr_args and ns:
        ptr_args += ', '
    irtypes = ['float' if ty == 'f32' else 'i32' for ty in abi['scalars']]
    ptr_args += ', '.join(f'{ty} %s{j}' for j, ty in enumerate(irtypes))
    to_i64 = '\n'.join(f'  %xi{k} = ptrtoint ptr addrspace(1) %a{k} to i64' for k in range(nb))
    call_args = ', '.join([f'i64 %xi{k}' for k in range(nb)]
                          + [f'{ty} %s{j}' for j, ty in enumerate(irtypes)])
    module = '\n\n'.join([
        'source_filename = "blood"',
        f'target datalayout = "{datalayout}"',
        'target triple = "amdgcn-amd-amdhsa"',
        *bodies,
        *llvm_decls,
        *prep['trap_defs'],
        amdgcn_defs(threads),
        *emit_attrs(prep['attrs'], bodies),
        f'''define amdgpu_kernel void @{short}_kernel({ptr_args}) #998 {{
entry:
{to_i64}
  %r = call fastcc i8 @{root}({call_args})
  ret void
}}
attributes #998 = {{ "amdgpu-flat-work-group-size"="1,{threads}" }}''',
    ]) + '\n'
    open(out_path, 'w').write(module)


def emit_launchers(src, kernels, out_path):
    """Generate typed Blood Vulkan launchers directly from kernel LLVM IR signatures."""
    lines = [
        '// AUTO-GENERATED by blood_gpu/retarget.py emit-launchers — do not edit by hand.',
        '// Re-generate via: bash blood_gpu/build.sh <OUT_DIR>',
        'namespace phase0',
        '',
    ]
    for idx, short in enumerate(kernels):
        prep = prepare_kernel(src, short, 'spirv1.6-unknown-vulkan1.3-compute')
        abi = prep['abi']
        threads = prep['threads']
        nb = abi['buffers']
        scalars = abi['scalars']
        ns = len(scalars)
        nbind = nb + 1
        pbytes = max(ns, 1) * 4
        sig_parts = [f'ctx: VkCtx', f'spv: str']
        sig_parts += [f'b{k}: VkBuf' for k in range(nb)]
        sig_parts += [f's{j}: {ty}' for j, ty in enumerate(scalars)]
        sig_parts += ['gx: u32', 'gy: u32', 'gz: u32']
        sig = ', '.join(sig_parts)
        buf_list = ', '.join([f'b{k}' for k in range(nb)] + ['pb'])
        writes = []
        for j, ty in enumerate(scalars):
            expr = f's{j}.to_bits()' if ty == 'f32' else f's{j}.to_u32()'
            writes.append(f'    pp.write_at({j}, {expr})')
        if not writes:
            writes.append('    pp.write_at(0, 0u32)')
        tag = 900 + idx
        lines.append(f'/// Typed launcher for `{short}` (threads={threads}, buffers={nb}, scalars={scalars}).')
        lines.append(f'pub fn launch_{short}({sig}) -> u64 needs {{ std.Unsafe, CRt, VkSys, VkCompute, VkPush, std.sys.Clock, std.sys.Fs }} fails {{ std.Malformed, std.sys.IoError }} {{')
        lines.append(f'    let pb = vk_buf(ctx, {pbytes}u64, {tag})?')
        lines.append('    let pp = std.ffi.MutPtr<u32>.from_raw(pb.mapped)')
        lines.extend(writes)
        lines.append(f'    let pipe = vk_pipe(ctx, spv, {nbind}u64, 0u32, 0u64, 0u32)?')
        lines.append(f'    vk_pipe_bind(ctx, pipe, [{buf_list}])?')
        lines.append('    let ns = vk_dispatch(ctx, pipe, 0u64, gx, gy, gz)?')
        lines.append('    vk_pipe_free(ctx, pipe)')
        lines.append('    vk_buf_free(ctx, pb)')
        lines.append('    ns')
        lines.append('}')
        lines.append('')
    open(out_path, 'w').write('\n'.join(lines))


if __name__ == '__main__':
    mode = sys.argv[1]
    src = open(sys.argv[2]).read()
    if mode == 'vulkan':
        open(sys.argv[3], 'w').write(vulkan(src))
    elif mode == 'amdgcn':
        open(sys.argv[4], 'w').write(amdgcn(src, sys.argv[3]))
    elif mode == 'vulkan-kernel':
        vulkan_kernel(src, sys.argv[3], sys.argv[4])
    elif mode == 'amdgcn-kernel':
        amdgcn_kernel(src, sys.argv[3], sys.argv[4], sys.argv[5])
    elif mode == 'emit-launchers':
        emit_launchers(src, sys.argv[4:], sys.argv[3])
    else:
        sys.exit('mode must be vulkan, amdgcn, vulkan-kernel, amdgcn-kernel or emit-launchers')
