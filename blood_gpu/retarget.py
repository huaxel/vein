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


def q8f16_reg_tile_shim():
    """Gufo RegW-style 256x128 Q8_0 x F16 dense GEMM (gfx1151 F16 WMMA).

    256 threads each own one weight row; weights stay in registers, activations
    are double-buffered in 32 KiB LDS, and the half-wave swap computes the peer
    channel from the same decoded weight fragment. Output is token-major F32
    [n tokens][m rows] (Gufo DenseF16Gemm layout).
    """
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)
    def bar():
        ins('call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()')
        ins('call void @llvm.amdgcn.s.barrier()')
        ins('call void asm sideeffect "", "~{memory}"()')

    lds = '@__vein_q8f16_reg_lds'
    fn = '__vein_gpu_q8f16_reg_tile'
    a(f'{lds} = internal addrspace(3) global [32768 x i8] undef, align 16')
    a(f'define internal void @{fn}(i64 %a, i64 %b, i64 %y, i32 %bx, i32 %by, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {{')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %lane, 15')
    ins('%half_id = lshr i32 %lane, 4')
    ins('%half_b = icmp ne i32 %half_id, 0')
    # Gufo GroupedRasterTile (BN=128, Q8_0 block 34 B).
    ins('%rt_add = add i32 %m, 255')
    ins('%row_tiles = lshr i32 %rt_add, 8')
    ins('%tt_add = add i32 %n, 127')
    ins('%tok_tiles = lshr i32 %tt_add, 7')
    ins('%linear = mul i32 %by, %row_tiles')
    ins('%linear2 = add i32 %linear, %bx')
    ins('%k32 = lshr i32 %k, 5')
    ins('%k32_64 = zext i32 %k32 to i64')
    ins('%m64_wb = zext i32 %m to i64')
    ins('%wb0 = mul i64 %m64_wb, %k32_64')
    ins('%wb = mul i64 %wb0, 34')
    ins('%small = icmp ule i64 %wb, 8388608')
    ins('%big = icmp uge i32 %n, 4096')
    ins('%large_gt = select i1 %big, i32 1024, i32 4096')
    ins('%gt = select i1 %small, i32 256, i32 %large_gt')
    ins('%group_tiles = lshr i32 %gt, 7')
    ins('%per_group = mul i32 %group_tiles, %row_tiles')
    ins('%group = udiv i32 %linear2, %per_group')
    ins('%first = mul i32 %group, %group_tiles')
    ins('%rem_tok = sub i32 %tok_tiles, %first')
    ins('%width_lt = icmp slt i32 %rem_tok, %group_tiles')
    ins('%width = select i1 %width_lt, i32 %rem_tok, i32 %group_tiles')
    ins('%group_base = mul i32 %group, %per_group')
    ins('%rem = sub i32 %linear2, %group_base')
    ins('%token_off = urem i32 %rem, %width')
    ins('%row_tile = udiv i32 %rem, %width')
    ins('%token_tile = add i32 %first, %token_off')
    # Gufo row_group: pair neighbouring row tiles so both reuse a token tile's
    # activation loads while it is in cache (when m is a multiple of 512).
    ins('%m_mod = urem i32 %m, 512')
    ins('%rg2 = icmp eq i32 %m_mod, 0')
    ins('%rows = select i1 %rg2, i32 2, i32 1')
    ins('%row_mod = urem i32 %row_tile, %rows')
    ins('%wt0 = mul i32 %row_mod, %width')
    ins('%group_tile = sub i32 %token_tile, %first')
    ins('%within = add i32 %wt0, %group_tile')
    ins('%within_mod = urem i32 %within, %rows')
    ins('%row_div = udiv i32 %row_tile, %rows')
    ins('%row_div_base = mul i32 %row_div, %rows')
    ins('%row_tile2 = add i32 %row_div_base, %within_mod')
    ins('%within_div = udiv i32 %within, %rows')
    ins('%tok_base = sub i32 %token_tile, %group_tile')
    ins('%token_tile2 = add i32 %tok_base, %within_div')
    ins('%row0 = mul i32 %row_tile2, 256')
    ins('%col0 = mul i32 %token_tile2, 128')
    ins('%channel = add i32 %row0, %tid')
    ins('%n_rem = sub i32 %n, %col0')
    ins('%nstage = ashr i32 %k, 6')
    ins('br label %setup')

    a('setup:')
    ins('%k64 = zext i32 %k to i64')
    ins('%brow = shl i64 %k64, 1')
    ins('%num_kb = lshr i32 %k, 5')
    ins('%num_kb64 = zext i32 %num_kb to i64')
    ins('%row_bytes = mul i64 %num_kb64, 34')
    ins('%ch_live = icmp slt i32 %channel, %m')
    ins('%ch_safe = select i1 %ch_live, i32 %channel, i32 0')
    ins('%ch_safe64 = zext i32 %ch_safe to i64')
    ins('%row_off = mul i64 %ch_safe64, %row_bytes')
    ins('%wrow = getelementptr i8, ptr addrspace(1) %al, i64 %row_off')
    ins('%count_lt = icmp slt i32 %n_rem, 128')
    ins('%count = select i1 %count_lt, i32 %n_rem, i32 128')
    ins('%count_m1 = add i32 %count, -1')
    ins('%count_m1_64 = zext i32 %count_m1 to i64')

    for p in range(4):
        ins(f'%unit{p} = add i32 %tid, {p * 256}')
        ins(f'%tok{p} = lshr i32 %unit{p}, 3')
        ins(f'%chk{p} = and i32 %unit{p}, 7')
        ins(f'%tok64_{p} = zext i32 %tok{p} to i64')
        ins(f'%tok_gt_{p} = icmp ugt i64 %tok64_{p}, %count_m1_64')
        ins(f'%tokc64_{p} = select i1 %tok_gt_{p}, i64 %count_m1_64, i64 %tok64_{p}')
        ins(f'%tokc_{p} = trunc i64 %tokc64_{p} to i32')
        ins(f'%tg{p} = add i32 %col0, %tokc_{p}')
        ins(f'%tg64_{p} = zext i32 %tg{p} to i64')
        ins(f'%xrow{p} = mul i64 %tg64_{p}, %brow')
        ins(f'%xchk16_{p} = shl i32 %chk{p}, 4')
        ins(f'%xchk64_{p} = zext i32 %xchk16_{p} to i64')
        ins(f'%xoff{p} = add i64 %xrow{p}, %xchk64_{p}')
        ins(f'%xptr{p} = getelementptr i8, ptr addrspace(1) %bl, i64 %xoff{p}')
        ins(f'%swz{p} = and i32 %tok{p}, 7')
        ins(f'%slotchk{p} = xor i32 %chk{p}, %swz{p}')
        ins(f'%tok8_{p} = shl i32 %tok{p}, 3')
        ins(f'%slot{p} = add i32 %tok8_{p}, %slotchk{p}')
        ins(f'%slot16_{p} = shl i32 %slot{p}, 4')

    ins('%d0 = load i16, ptr addrspace(1) %wrow, align 2')
    ins('%q0a_p = getelementptr i8, ptr addrspace(1) %wrow, i64 2')
    ins('%q0a = load <4 x i32>, ptr addrspace(1) %q0a_p, align 2')
    ins('%q0b_p = getelementptr i8, ptr addrspace(1) %wrow, i64 18')
    ins('%q0b = load <4 x i32>, ptr addrspace(1) %q0b_p, align 2')
    ins('%d1_p = getelementptr i8, ptr addrspace(1) %wrow, i64 34')
    ins('%d1 = load i16, ptr addrspace(1) %d1_p, align 2')
    ins('%q1a_p = getelementptr i8, ptr addrspace(1) %wrow, i64 36')
    ins('%q1a = load <4 x i32>, ptr addrspace(1) %q1a_p, align 2')
    ins('%q1b_p = getelementptr i8, ptr addrspace(1) %wrow, i64 52')
    ins('%q1b = load <4 x i32>, ptr addrspace(1) %q1b_p, align 2')
    for p in range(4):
        ins(f'%xv0_{p} = load <4 x i32>, ptr addrspace(1) %xptr{p}, align 16')
        ins(f'%sptr0_{p} = getelementptr i8, ptr addrspace(3) {lds}, i32 %slot16_{p}')
        ins(f'store <4 x i32> %xv0_{p}, ptr addrspace(3) %sptr0_{p}, align 16')
    bar()
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %stage1, %stage_latch ]')
    ins('%cur_d0 = phi i16 [ %d0, %setup ], [ %nd0, %stage_latch ]')
    ins('%cur_q0a = phi <4 x i32> [ %q0a, %setup ], [ %nq0a, %stage_latch ]')
    ins('%cur_q0b = phi <4 x i32> [ %q0b, %setup ], [ %nq0b, %stage_latch ]')
    ins('%cur_d1 = phi i16 [ %d1, %setup ], [ %nd1, %stage_latch ]')
    ins('%cur_q1a = phi <4 x i32> [ %q1a, %setup ], [ %nq1a, %stage_latch ]')
    ins('%cur_q1b = phi <4 x i32> [ %q1b, %setup ], [ %nq1b, %stage_latch ]')
    for f in range(8):
        ins(f'%acc0_{f} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_{f}_k1p1, %stage_latch ]')
        ins(f'%acc1_{f} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_{f}_k1p1, %stage_latch ]')
    ins('%stage1 = add i32 %stage, 1')
    ins('%has_next = icmp slt i32 %stage1, %nstage')
    ins('%pf_stage = select i1 %has_next, i32 %stage1, i32 %stage')
    ins('%pf_stage64 = zext i32 %pf_stage to i64')
    ins('%pf_act_off = shl i64 %pf_stage64, 7')
    ins('%pf_boff = mul i64 %pf_stage64, 68')
    ins('%pf_w = getelementptr i8, ptr addrspace(1) %wrow, i64 %pf_boff')
    ins('%cur_buf = and i32 %stage, 1')
    ins('%cur_buf_off = shl i32 %cur_buf, 14')
    ins('%next_buf = and i32 %stage1, 1')
    ins('%next_buf_off = shl i32 %next_buf, 14')
    for p in range(4):
        ins(f'%xptr_pf{p} = getelementptr i8, ptr addrspace(1) %xptr{p}, i64 %pf_act_off')
        ins(f'%xv{p} = load <4 x i32>, ptr addrspace(1) %xptr_pf{p}, align 16')

    x80v = '<i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>'
    ins('%magic2 = bitcast i32 -461314944 to <2 x half>')

    def emit_decode(dname, qname, tag):
        ins(f'%dh_{tag} = bitcast i16 {dname} to half')
        ins(f'%dv_{tag} = insertelement <2 x half> poison, half %dh_{tag}, i32 0')
        ins(f'%sc_{tag} = shufflevector <2 x half> %dv_{tag}, <2 x half> poison, <2 x i32> zeroinitializer')
        ins(f'%cx_{tag} = xor <4 x i32> {qname}, {x80v}')
        prev_own = 'poison'
        prev_peer = 'poison'
        for wi in range(4):
            ins(f'%rw_{tag}_{wi} = extractelement <4 x i32> %cx_{tag}, i32 {wi}')
            ins(f'%p0_{tag}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw_{tag}_{wi}, i32 1684300900, i32 17104900)')
            ins(f'%p1_{tag}_{wi} = call i32 @llvm.amdgcn.perm(i32 %rw_{tag}_{wi}, i32 1684300900, i32 50790918)')
            ins(f'%p0h_{tag}_{wi} = bitcast i32 %p0_{tag}_{wi} to <2 x half>')
            ins(f'%p1h_{tag}_{wi} = bitcast i32 %p1_{tag}_{wi} to <2 x half>')
            ins(f'%q0_{tag}_{wi} = fadd <2 x half> %p0h_{tag}_{wi}, %magic2')
            ins(f'%q1_{tag}_{wi} = fadd <2 x half> %p1h_{tag}_{wi}, %magic2')
            ins(f'%h0_{tag}_{wi} = fmul <2 x half> %q0_{tag}_{wi}, %sc_{tag}')
            ins(f'%h1_{tag}_{wi} = fmul <2 x half> %q1_{tag}_{wi}, %sc_{tag}')
            ins(f'%u0_{tag}_{wi} = bitcast <2 x half> %h0_{tag}_{wi} to i32')
            ins(f'%u1_{tag}_{wi} = bitcast <2 x half> %h1_{tag}_{wi} to i32')
            ins(f'%pu0_{tag}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_{tag}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
            ins(f'%pu1_{tag}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_{tag}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
            ins(f'%own_{tag}_{2*wi} = insertelement <8 x i32> {prev_own}, i32 %u0_{tag}_{wi}, i32 {2*wi}')
            ins(f'%own_{tag}_{2*wi+1} = insertelement <8 x i32> %own_{tag}_{2*wi}, i32 %u1_{tag}_{wi}, i32 {2*wi+1}')
            ins(f'%peer_{tag}_{2*wi} = insertelement <8 x i32> {prev_peer}, i32 %pu0_{tag}_{wi}, i32 {2*wi}')
            ins(f'%peer_{tag}_{2*wi+1} = insertelement <8 x i32> %peer_{tag}_{2*wi}, i32 %pu1_{tag}_{wi}, i32 {2*wi+1}')
            prev_own = f'%own_{tag}_{2*wi+1}'
            prev_peer = f'%peer_{tag}_{2*wi+1}'
        return prev_own, prev_peer

    def emit_multiply(kb, dname, qa, qb, acc0, acc1):
        out0 = list(acc0)
        out1 = list(acc1)
        for part in range(2):
            qname = qa if part == 0 else qb
            tag = f'k{kb}p{part}'
            own_reg, peer_reg = emit_decode(dname, qname, tag)
            ins(f'%w_own_{tag} = bitcast <8 x i32> {own_reg} to <16 x half>')
            ins(f'%w_peer_{tag} = bitcast <8 x i32> {peer_reg} to <16 x half>')
            chunk = kb * 4 + part * 2
            for f in range(8):
                ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
                for q in range(2):
                    ch = chunk + q
                    ins(f'%sw_{tag}_{f}_{q} = and i32 %sub_lane, 7')
                    ins(f'%cx_{tag}_{f}_{q} = xor i32 %sw_{tag}_{f}_{q}, {ch}')
                    ins(f'%row8_{tag}_{f}_{q} = shl i32 %sub_lane, 3')
                    ins(f'%idx_{tag}_{f}_{q} = add i32 %row8_{tag}_{f}_{q}, %cx_{tag}_{f}_{q}')
                    ins(f'%idx16_{tag}_{f}_{q} = shl i32 %idx_{tag}_{f}_{q}, 4')
                    ins(f'%foff_{tag}_{f}_{q} = add i32 %idx16_{tag}_{f}_{q}, {f * 2048}')
                    ins(f'%boff_{tag}_{f}_{q} = add i32 %foff_{tag}_{f}_{q}, %cur_buf_off')
                    ins(f'%bptr_{tag}_{f}_{q} = getelementptr i8, ptr addrspace(3) {lds}, i32 %boff_{tag}_{f}_{q}')
                    ins(f'%bv_{tag}_{f}_{q} = load <4 x i32>, ptr addrspace(3) %bptr_{tag}_{f}_{q}, align 16')
                ins(f'%av_{tag}_{f} = shufflevector <4 x i32> %bv_{tag}_{f}_0, <4 x i32> %bv_{tag}_{f}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
                ins(f'%act_{tag}_{f} = bitcast <8 x i32> %av_{tag}_{f} to <16 x half>')
                ins(f'%acc0_{f}_{tag} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_{tag}_{f}, <16 x half> %w_own_{tag}, <8 x float> {out0[f]})')
                ins(f'%acc1_{f}_{tag} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_{tag}_{f}, <16 x half> %w_peer_{tag}, <8 x float> {out1[f]})')
                out0[f] = f'%acc0_{f}_{tag}'
                out1[f] = f'%acc1_{f}_{tag}'
        return out0, out1

    acc0 = [f'%acc0_{f}' for f in range(8)]
    acc1 = [f'%acc1_{f}' for f in range(8)]
    acc0, acc1 = emit_multiply(0, '%cur_d0', '%cur_q0a', '%cur_q0b', acc0, acc1)
    ins('%nd0 = load i16, ptr addrspace(1) %pf_w, align 2')
    ins('%nq0a_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 2')
    ins('%nq0a = load <4 x i32>, ptr addrspace(1) %nq0a_p, align 2')
    ins('%nq0b_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 18')
    ins('%nq0b = load <4 x i32>, ptr addrspace(1) %nq0b_p, align 2')
    acc0, acc1 = emit_multiply(1, '%cur_d1', '%cur_q1a', '%cur_q1b', acc0, acc1)
    ins('%nd1_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 34')
    ins('%nd1 = load i16, ptr addrspace(1) %nd1_p, align 2')
    ins('%nq1a_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 36')
    ins('%nq1a = load <4 x i32>, ptr addrspace(1) %nq1a_p, align 2')
    ins('%nq1b_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 52')
    ins('%nq1b = load <4 x i32>, ptr addrspace(1) %nq1b_p, align 2')
    for p in range(4):
        ins(f'%dst_off_{p} = add i32 %next_buf_off, %slot16_{p}')
        ins(f'%dst_ptr_{p} = getelementptr i8, ptr addrspace(3) {lds}, i32 %dst_off_{p}')
        ins(f'store <4 x i32> %xv{p}, ptr addrspace(3) %dst_ptr_{p}, align 16')
    bar()
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    a('epilogue:')
    ins('%m64 = zext i32 %m to i64')
    for f in range(8):
        v0 = f'%acc0_{f}_k1p1'
        v1 = f'%acc1_{f}_k1p1'
        for e in range(8):
            ins(f'%f{f}_own{e} = extractelement <8 x float> {v0}, i32 {e}')
            ins(f'%f{f}_sent{e} = extractelement <8 x float> {v1}, i32 {e}')
            ins(f'%f{f}_senti{e} = bitcast float %f{f}_sent{e} to i32')
            ins(f'%f{f}_otheri{e} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f{f}_senti{e}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
            ins(f'%f{f}_other{e} = bitcast i32 %f{f}_otheri{e} to float')
            ins(f'%f{f}_r{2*e} = select i1 %half_b, float %f{f}_other{e}, float %f{f}_own{e}')
            ins(f'%f{f}_r{2*e+1} = select i1 %half_b, float %f{f}_own{e}, float %f{f}_other{e}')
        for j in range(2):
            prev = 'poison'
            for e in range(8):
                ins(f'%f{f}_v{j}_{e} = insertelement <8 x float> {prev}, float %f{f}_r{j*8+e}, i32 {e}')
                prev = f'%f{f}_v{j}_{e}'
    ins('%row_rem = sub i32 %m, %row0')
    ins('%whole_n = icmp sge i32 %n_rem, 128')
    ins('%whole_m = icmp sge i32 %row_rem, 256')
    ins('%whole = and i1 %whole_n, %whole_m')
    ins('br i1 %whole, label %epi_fast, label %epi_slow')
    a('epi_fast:')
    ins('%ch64 = zext i32 %channel to i64')
    for f in range(8):
        for j in range(2):
            for e in range(8):
                off = 16 * f + 8 * j + e
                ins(f'%ft{f}_{j}_{e}_tok = add i32 %col0, {off}')
                ins(f'%ft{f}_{j}_{e}_tok64 = zext i32 %ft{f}_{j}_{e}_tok to i64')
                ins(f'%ft{f}_{j}_{e}_row = mul i64 %ft{f}_{j}_{e}_tok64, %m64')
                ins(f'%ft{f}_{j}_{e}_idx = add i64 %ft{f}_{j}_{e}_row, %ch64')
                ins(f'%ft{f}_{j}_{e}_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft{f}_{j}_{e}_idx')
                ins(f'%ft{f}_{j}_{e}_v = extractelement <8 x float> %f{f}_v{j}_7, i32 {e}')
                ins(f'store float %ft{f}_{j}_{e}_v, ptr addrspace(1) %ft{f}_{j}_{e}_p, align 4')
    ins('ret void')
    a('epi_slow:')
    ins('%ch_ok = icmp slt i32 %channel, %m')
    ins('%ch64_s = zext i32 %channel to i64')
    ins('br i1 %ch_ok, label %slow_ch_ok, label %epi_done')
    a('slow_ch_ok:')
    for f in range(8):
        for j in range(2):
            for e in range(8):
                off = 16 * f + 8 * j + e
                ins(f'%st{f}_{j}_{e}_tok = add i32 %col0, {off}')
                ins(f'%st{f}_{j}_{e}_ok = icmp slt i32 %st{f}_{j}_{e}_tok, %n')
                ins(f'br i1 %st{f}_{j}_{e}_ok, label %st{f}_{j}_{e}_st, label %st{f}_{j}_{e}_sk')
                a(f'st{f}_{j}_{e}_st:')
                ins(f'%st{f}_{j}_{e}_tok64 = zext i32 %st{f}_{j}_{e}_tok to i64')
                ins(f'%st{f}_{j}_{e}_row = mul i64 %st{f}_{j}_{e}_tok64, %m64')
                ins(f'%st{f}_{j}_{e}_idx = add i64 %st{f}_{j}_{e}_row, %ch64_s')
                ins(f'%st{f}_{j}_{e}_p = getelementptr float, ptr addrspace(1) %yl, i64 %st{f}_{j}_{e}_idx')
                ins(f'%st{f}_{j}_{e}_v = extractelement <8 x float> %f{f}_v{j}_7, i32 {e}')
                ins(f'store float %st{f}_{j}_{e}_v, ptr addrspace(1) %st{f}_{j}_{e}_p, align 4')
                ins(f'br label %st{f}_{j}_{e}_sk')
                a(f'st{f}_{j}_{e}_sk:')
    ins('br label %epi_done')
    a('epi_done:')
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


_W8A8_IR_TILED = '@__vein_w8a8_lds = internal addrspace(3) global [18432 x i8] undef, align 16\ndefine internal void @__vein_gpu_w8a8_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {\nentry:\n  %m_ok = icmp sgt i32 %m, 0\n  %n_ok = icmp sgt i32 %n, 0\n  %mn_ok = and i1 %m_ok, %n_ok\n  br i1 %mn_ok, label %active, label %ret_empty\nret_empty:\n  ret void\nactive:\n  %wave_id = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %sub_lane = and i32 %tid, 15\n  %odd = lshr i32 %lane, 4\n  %nq = ashr i32 %k, 5\n  %al = inttoptr i64 %a to ptr addrspace(1)\n  %bl = inttoptr i64 %b to ptr addrspace(1)\n  %yl = inttoptr i64 %y to ptr addrspace(1)\n  %has_k = icmp sgt i32 %nq, 0\n  br i1 %has_k, label %setup, label %epilogue\nsetup:\n  %nq64 = zext i32 %nq to i64\n  %q8row = mul i64 %nq64, 34\n  %a_rloc = and i32 %tid, 127\n  %a_chunk = lshr i32 %tid, 7\n  %a_row = add i32 %row0, %a_rloc\n  %a_live = icmp slt i32 %a_row, %m\n  %a_safe = select i1 %a_live, i32 %a_row, i32 0\n  %a_safe64 = zext i32 %a_safe to i64\n  %a_row_off = mul i64 %a_safe64, %q8row\n  %abb = getelementptr i8, ptr addrspace(1) %al, i64 %a_row_off\n  %a_cho = shl i32 %a_chunk, 4\n  %a_qoff = add i32 2, %a_cho\n  %a_qoff64 = zext i32 %a_qoff to i64\n  %ab_qp = getelementptr i8, ptr addrspace(1) %abb, i64 %a_qoff64\n  %b_rloc = and i32 %tid, 127\n  %b_chunk = lshr i32 %tid, 7\n  %b_col = add i32 %col0, %b_rloc\n  %b_live = icmp slt i32 %b_col, %n\n  %b_safe = select i1 %b_live, i32 %b_col, i32 0\n  %b_tt = lshr i32 %b_safe, 4\n  %b_tl = and i32 %b_safe, 15\n  %b_tt64 = zext i32 %b_tt to i64\n  %b_ttbase = mul i64 %b_tt64, %nq64\n  %b_tileoff = mul i64 %b_ttbase, 576\n  %b_cho = shl i32 %b_chunk, 8\n  %b_cho64 = zext i32 %b_cho to i64\n  %b_tl16 = shl i32 %b_tl, 4\n  %b_tl16_64 = zext i32 %b_tl16 to i64\n  %b_coff = add i64 %b_tileoff, %b_cho64\n  %b_coff2 = add i64 %b_coff, %b_tl16_64\n  %bb_qp = getelementptr i8, ptr addrspace(1) %bl, i64 %b_coff2\n  %b_tl4 = shl i32 %b_tl, 2\n  %b_tl4_64 = zext i32 %b_tl4 to i64\n  %b_soff = add i64 %b_tileoff, 512\n  %b_soff2 = add i64 %b_soff, %b_tl4_64\n  %bb_sp = getelementptr i8, ptr addrspace(1) %bl, i64 %b_soff2\n  %a_swt = lshr i32 %a_rloc, 2\n  %a_sw = and i32 %a_swt, 1\n  %a_csw = xor i32 %a_chunk, %a_sw\n  %a_r2 = shl i32 %a_rloc, 1\n  %a_widx = add i32 %a_r2, %a_csw\n  %b_swt = lshr i32 %b_rloc, 2\n  %b_sw = and i32 %b_swt, 1\n  %b_csw = xor i32 %b_chunk, %b_sw\n  %b_r2 = shl i32 %b_rloc, 1\n  %b_widx = add i32 %b_r2, %b_csw\n  %awidx_0 = add i32 %a_widx, 0\n  %a_wptr_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %awidx_0\n  %bwidx_0 = add i32 %b_widx, 256\n  %b_wptr_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bwidx_0\n  %awidx_1 = add i32 %a_widx, 576\n  %a_wptr_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %awidx_1\n  %bwidx_1 = add i32 %b_widx, 832\n  %b_wptr_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bwidx_1\n  %a_tile = lshr i32 %a_rloc, 4\n  %a_rl = and i32 %a_rloc, 15\n  %a_half = lshr i32 %a_rl, 1\n  %a_par = and i32 %a_rl, 1\n  %a_par8 = shl i32 %a_par, 3\n  %a_tile16 = shl i32 %a_tile, 4\n  %a_slot = add i32 %a_tile16, %a_half\n  %a_slot2 = add i32 %a_slot, %a_par8\n  %a_slotb = shl i32 %a_slot2, 2\n  %b_sc_b = shl i32 %b_rloc, 2\n  %a_sc_off_0 = add i32 %a_slotb, 8192\n  %a_sc_ptr_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_sc_off_0\n  %b_sc_off_0 = add i32 %b_sc_b, 8704\n  %b_sc_ptr_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %b_sc_off_0\n  %a_sc_off_1 = add i32 %a_slotb, 17408\n  %a_sc_ptr_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_sc_off_1\n  %b_sc_off_1 = add i32 %b_sc_b, 17920\n  %b_sc_ptr_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %b_sc_off_1\n  %wrow = lshr i32 %wave_id, 1\n  %wtok = and i32 %wave_id, 1\n  %wrow32 = shl i32 %wrow, 5\n  %wtok64 = shl i32 %wtok, 6\n  %apar_o = shl i32 %odd, 5\n  %wrow2 = shl i32 %wrow, 1\n  %arow_u0 = add i32 %wrow32, 0\n  %arow_u0b = add i32 %arow_u0, %sub_lane\n  %asw_u0 = lshr i32 %arow_u0b, 2\n  %asw_u0b = and i32 %asw_u0, 1\n  %asw1_u0 = xor i32 %asw_u0b, 1\n  %ar2_u0 = shl i32 %arow_u0b, 1\n  %aidx0_u0 = add i32 %ar2_u0, %asw_u0b\n  %aidx1_u0 = add i32 %ar2_u0, %asw1_u0\n  %atile_u0 = add i32 %wrow2, 0\n  %atile_u0b = shl i32 %atile_u0, 6\n  %asc_off_u0 = add i32 %atile_u0b, %apar_o\n  %a_rd_000_idx = add i32 %aidx0_u0, 0\n  %a_rd_ptr0_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_000_idx\n  %a_rd_001_idx = add i32 %aidx1_u0, 0\n  %a_rd_ptr1_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_001_idx\n  %asc_off_0_0 = add i32 %asc_off_u0, 8192\n  %asc_ptr_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_0_0\n  %a_rd_100_idx = add i32 %aidx0_u0, 576\n  %a_rd_ptr0_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_100_idx\n  %a_rd_101_idx = add i32 %aidx1_u0, 576\n  %a_rd_ptr1_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_101_idx\n  %asc_off_1_0 = add i32 %asc_off_u0, 17408\n  %asc_ptr_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_1_0\n  %arow_u1 = add i32 %wrow32, 16\n  %arow_u1b = add i32 %arow_u1, %sub_lane\n  %asw_u1 = lshr i32 %arow_u1b, 2\n  %asw_u1b = and i32 %asw_u1, 1\n  %asw1_u1 = xor i32 %asw_u1b, 1\n  %ar2_u1 = shl i32 %arow_u1b, 1\n  %aidx0_u1 = add i32 %ar2_u1, %asw_u1b\n  %aidx1_u1 = add i32 %ar2_u1, %asw1_u1\n  %atile_u1 = add i32 %wrow2, 1\n  %atile_u1b = shl i32 %atile_u1, 6\n  %asc_off_u1 = add i32 %atile_u1b, %apar_o\n  %a_rd_010_idx = add i32 %aidx0_u1, 0\n  %a_rd_ptr0_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_010_idx\n  %a_rd_011_idx = add i32 %aidx1_u1, 0\n  %a_rd_ptr1_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_011_idx\n  %asc_off_0_1 = add i32 %asc_off_u1, 8192\n  %asc_ptr_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_0_1\n  %a_rd_110_idx = add i32 %aidx0_u1, 576\n  %a_rd_ptr0_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_110_idx\n  %a_rd_111_idx = add i32 %aidx1_u1, 576\n  %a_rd_ptr1_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_111_idx\n  %asc_off_1_1 = add i32 %asc_off_u1, 17408\n  %asc_ptr_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_1_1\n  %brow_j0 = add i32 %wtok64, 0\n  %brow_j0b = add i32 %brow_j0, %sub_lane\n  %bsw_j0 = lshr i32 %brow_j0b, 2\n  %bsw_j0b = and i32 %bsw_j0, 1\n  %bsw1_j0 = xor i32 %bsw_j0b, 1\n  %br2_j0 = shl i32 %brow_j0b, 1\n  %bidx0_j0 = add i32 %br2_j0, %bsw_j0b\n  %bidx1_j0 = add i32 %br2_j0, %bsw1_j0\n  %bsc_b_j0 = shl i32 %brow_j0b, 2\n  %bidx0_0_0 = add i32 %bidx0_j0, 256\n  %b_rd_ptr0_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_0\n  %bidx1_0_0 = add i32 %bidx1_j0, 256\n  %b_rd_ptr1_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_0\n  %bsc_off_0_0 = add i32 %bsc_b_j0, 8704\n  %bsc_ptr_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_0\n  %bidx0_1_0 = add i32 %bidx0_j0, 832\n  %b_rd_ptr0_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_0\n  %bidx1_1_0 = add i32 %bidx1_j0, 832\n  %b_rd_ptr1_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_0\n  %bsc_off_1_0 = add i32 %bsc_b_j0, 17920\n  %bsc_ptr_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_0\n  %brow_j1 = add i32 %wtok64, 16\n  %brow_j1b = add i32 %brow_j1, %sub_lane\n  %bsw_j1 = lshr i32 %brow_j1b, 2\n  %bsw_j1b = and i32 %bsw_j1, 1\n  %bsw1_j1 = xor i32 %bsw_j1b, 1\n  %br2_j1 = shl i32 %brow_j1b, 1\n  %bidx0_j1 = add i32 %br2_j1, %bsw_j1b\n  %bidx1_j1 = add i32 %br2_j1, %bsw1_j1\n  %bsc_b_j1 = shl i32 %brow_j1b, 2\n  %bidx0_0_1 = add i32 %bidx0_j1, 256\n  %b_rd_ptr0_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_1\n  %bidx1_0_1 = add i32 %bidx1_j1, 256\n  %b_rd_ptr1_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_1\n  %bsc_off_0_1 = add i32 %bsc_b_j1, 8704\n  %bsc_ptr_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_1\n  %bidx0_1_1 = add i32 %bidx0_j1, 832\n  %b_rd_ptr0_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_1\n  %bidx1_1_1 = add i32 %bidx1_j1, 832\n  %b_rd_ptr1_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_1\n  %bsc_off_1_1 = add i32 %bsc_b_j1, 17920\n  %bsc_ptr_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_1\n  %brow_j2 = add i32 %wtok64, 32\n  %brow_j2b = add i32 %brow_j2, %sub_lane\n  %bsw_j2 = lshr i32 %brow_j2b, 2\n  %bsw_j2b = and i32 %bsw_j2, 1\n  %bsw1_j2 = xor i32 %bsw_j2b, 1\n  %br2_j2 = shl i32 %brow_j2b, 1\n  %bidx0_j2 = add i32 %br2_j2, %bsw_j2b\n  %bidx1_j2 = add i32 %br2_j2, %bsw1_j2\n  %bsc_b_j2 = shl i32 %brow_j2b, 2\n  %bidx0_0_2 = add i32 %bidx0_j2, 256\n  %b_rd_ptr0_0_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_2\n  %bidx1_0_2 = add i32 %bidx1_j2, 256\n  %b_rd_ptr1_0_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_2\n  %bsc_off_0_2 = add i32 %bsc_b_j2, 8704\n  %bsc_ptr_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_2\n  %bidx0_1_2 = add i32 %bidx0_j2, 832\n  %b_rd_ptr0_1_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_2\n  %bidx1_1_2 = add i32 %bidx1_j2, 832\n  %b_rd_ptr1_1_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_2\n  %bsc_off_1_2 = add i32 %bsc_b_j2, 17920\n  %bsc_ptr_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_2\n  %brow_j3 = add i32 %wtok64, 48\n  %brow_j3b = add i32 %brow_j3, %sub_lane\n  %bsw_j3 = lshr i32 %brow_j3b, 2\n  %bsw_j3b = and i32 %bsw_j3, 1\n  %bsw1_j3 = xor i32 %bsw_j3b, 1\n  %br2_j3 = shl i32 %brow_j3b, 1\n  %bidx0_j3 = add i32 %br2_j3, %bsw_j3b\n  %bidx1_j3 = add i32 %br2_j3, %bsw1_j3\n  %bsc_b_j3 = shl i32 %brow_j3b, 2\n  %bidx0_0_3 = add i32 %bidx0_j3, 256\n  %b_rd_ptr0_0_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_3\n  %bidx1_0_3 = add i32 %bidx1_j3, 256\n  %b_rd_ptr1_0_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_3\n  %bsc_off_0_3 = add i32 %bsc_b_j3, 8704\n  %bsc_ptr_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_3\n  %bidx0_1_3 = add i32 %bidx0_j3, 832\n  %b_rd_ptr0_1_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_3\n  %bidx1_1_3 = add i32 %bidx1_j3, 832\n  %b_rd_ptr1_1_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_3\n  %bsc_off_1_3 = add i32 %bsc_b_j3, 17920\n  %bsc_ptr_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_3\n  %nq_gt1 = icmp sgt i32 %nq, 1\n  %s1i = select i1 %nq_gt1, i32 1, i32 0\n  %s1i64 = zext i32 %s1i to i64\n  %aoff_s1 = mul i64 %s1i64, 34\n  %boff_s1 = mul i64 %s1i64, 576\n  %pr_a0_d = load i16, ptr addrspace(1) %abb, align 2\n  %pr_a0_q = load <4 x i32>, ptr addrspace(1) %ab_qp, align 16\n  %pr_b0_s = load float, ptr addrspace(1) %bb_sp, align 4\n  %pr_b0_q = load <4 x i32>, ptr addrspace(1) %bb_qp, align 16\n  %pa1_dp = getelementptr i8, ptr addrspace(1) %abb, i64 %aoff_s1\n  %pr_a1_d = load i16, ptr addrspace(1) %pa1_dp, align 2\n  %pa1_qp = getelementptr i8, ptr addrspace(1) %ab_qp, i64 %aoff_s1\n  %pr_a1_q = load <4 x i32>, ptr addrspace(1) %pa1_qp, align 16\n  %pb1_sp = getelementptr i8, ptr addrspace(1) %bb_sp, i64 %boff_s1\n  %pr_b1_s = load float, ptr addrspace(1) %pb1_sp, align 4\n  %pb1_qp = getelementptr i8, ptr addrspace(1) %bb_qp, i64 %boff_s1\n  %pr_b1_q = load <4 x i32>, ptr addrspace(1) %pb1_qp, align 16\n  br label %stage_loop\nstage_loop:\n  %stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]\n  %c0_a_d = phi i16 [ %pr_a0_d, %setup ], [ %n0_a_d, %stage_latch ]\n  %c0_a_q = phi <4 x i32> [ %pr_a0_q, %setup ], [ %n0_a_q, %stage_latch ]\n  %c0_b_s = phi float [ %pr_b0_s, %setup ], [ %n0_b_s, %stage_latch ]\n  %c0_b_q = phi <4 x i32> [ %pr_b0_q, %setup ], [ %n0_b_q, %stage_latch ]\n  %c1_a_d = phi i16 [ %pr_a1_d, %setup ], [ %n1_a_d, %stage_latch ]\n  %c1_a_q = phi <4 x i32> [ %pr_a1_q, %setup ], [ %n1_a_q, %stage_latch ]\n  %c1_b_s = phi float [ %pr_b1_s, %setup ], [ %n1_b_s, %stage_latch ]\n  %c1_b_q = phi <4 x i32> [ %pr_b1_q, %setup ], [ %n1_b_q, %stage_latch ]\n  %acc_u0_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_0_out, %stage_latch ]\n  %acc_u0_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_1_out, %stage_latch ]\n  %acc_u0_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_2_out, %stage_latch ]\n  %acc_u0_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_3_out, %stage_latch ]\n  %acc_u1_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_0_out, %stage_latch ]\n  %acc_u1_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_1_out, %stage_latch ]\n  %acc_u1_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_2_out, %stage_latch ]\n  %acc_u1_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_3_out, %stage_latch ]\n  %st1 = add i32 %stage, 1\n  %ok1 = icmp slt i32 %st1, %nq\n  %c0_ac = select i1 %a_live, <4 x i32> %c0_a_q, <4 x i32> zeroinitializer\n  store <4 x i32> %c0_ac, ptr addrspace(3) %a_wptr_0, align 16\n  %c0_ah = bitcast i16 %c0_a_d to half\n  %c0_ahl = select i1 %a_live, half %c0_ah, half 0.0\n  %c0_af = fpext half %c0_ahl to float\n  store float %c0_af, ptr addrspace(3) %a_sc_ptr_0, align 4\n  %c0_bc = select i1 %b_live, <4 x i32> %c0_b_q, <4 x i32> zeroinitializer\n  store <4 x i32> %c0_bc, ptr addrspace(3) %b_wptr_0, align 16\n  %c0_bf = select i1 %b_live, float %c0_b_s, float 0.0\n  store float %c0_bf, ptr addrspace(3) %b_sc_ptr_0, align 4\n  %a_live1 = and i1 %a_live, %ok1\n  %b_live1 = and i1 %b_live, %ok1\n  %c1_ac = select i1 %a_live, <4 x i32> %c1_a_q, <4 x i32> zeroinitializer\n  store <4 x i32> %c1_ac, ptr addrspace(3) %a_wptr_1, align 16\n  %c1_ah = bitcast i16 %c1_a_d to half\n  %c1_ahl = select i1 %a_live, half %c1_ah, half 0.0\n  %c1_af0 = fpext half %c1_ahl to float\n  %c1_af = select i1 %ok1, float %c1_af0, float 0.0\n  store float %c1_af, ptr addrspace(3) %a_sc_ptr_1, align 4\n  %c1_bc = select i1 %b_live, <4 x i32> %c1_b_q, <4 x i32> zeroinitializer\n  store <4 x i32> %c1_bc, ptr addrspace(3) %b_wptr_1, align 16\n  %c1_bf0 = select i1 %b_live, float %c1_b_s, float 0.0\n  %c1_bf = select i1 %ok1, float %c1_bf0, float 0.0\n  store float %c1_bf, ptr addrspace(3) %b_sc_ptr_1, align 4\n  fence syncscope("workgroup") release\n  call void @llvm.amdgcn.s.barrier()\n  fence syncscope("workgroup") acquire\n  %next_stage = add i32 %stage, 2\n  %has_next = icmp slt i32 %next_stage, %nq\n  br i1 %has_next, label %prefetch_next, label %compute_stage\nprefetch_next:\n  %last_i = sub i32 %nq, 1\n  %last64 = zext i32 %last_i to i64\n  %st3 = add i32 %next_stage, 1\n  %v2 = icmp slt i32 %next_stage, %nq\n  %idx2i = select i1 %v2, i32 %next_stage, i32 %last_i\n  %v3 = icmp slt i32 %st3, %nq\n  %idx3i = select i1 %v3, i32 %st3, i32 %last_i\n  %idx2 = zext i32 %idx2i to i64\n  %idx3 = zext i32 %idx3i to i64\n  %pf0_ao = mul i64 %idx2, 34\n  %pf0_bo = mul i64 %idx2, 576\n  %pf0_adp = getelementptr i8, ptr addrspace(1) %abb, i64 %pf0_ao\n  %pf0_a_d = load i16, ptr addrspace(1) %pf0_adp, align 2\n  %pf0_aqp = getelementptr i8, ptr addrspace(1) %ab_qp, i64 %pf0_ao\n  %pf0_a_q = load <4 x i32>, ptr addrspace(1) %pf0_aqp, align 16\n  %pf0_bsp = getelementptr i8, ptr addrspace(1) %bb_sp, i64 %pf0_bo\n  %pf0_b_s = load float, ptr addrspace(1) %pf0_bsp, align 4\n  %pf0_bqp = getelementptr i8, ptr addrspace(1) %bb_qp, i64 %pf0_bo\n  %pf0_b_q = load <4 x i32>, ptr addrspace(1) %pf0_bqp, align 16\n  %pf1_ao = mul i64 %idx3, 34\n  %pf1_bo = mul i64 %idx3, 576\n  %pf1_adp = getelementptr i8, ptr addrspace(1) %abb, i64 %pf1_ao\n  %pf1_a_d = load i16, ptr addrspace(1) %pf1_adp, align 2\n  %pf1_aqp = getelementptr i8, ptr addrspace(1) %ab_qp, i64 %pf1_ao\n  %pf1_a_q = load <4 x i32>, ptr addrspace(1) %pf1_aqp, align 16\n  %pf1_bsp = getelementptr i8, ptr addrspace(1) %bb_sp, i64 %pf1_bo\n  %pf1_b_s = load float, ptr addrspace(1) %pf1_bsp, align 4\n  %pf1_bqp = getelementptr i8, ptr addrspace(1) %bb_qp, i64 %pf1_bo\n  %pf1_b_q = load <4 x i32>, ptr addrspace(1) %pf1_bqp, align 16\n  br label %compute_stage\ncompute_stage:\n  %n0_a_d = phi i16 [ %pf0_a_d, %prefetch_next ], [ %c0_a_d, %stage_loop ]\n  %n0_a_q = phi <4 x i32> [ %pf0_a_q, %prefetch_next ], [ %c0_a_q, %stage_loop ]\n  %n0_b_s = phi float [ %pf0_b_s, %prefetch_next ], [ %c0_b_s, %stage_loop ]\n  %n0_b_q = phi <4 x i32> [ %pf0_b_q, %prefetch_next ], [ %c0_b_q, %stage_loop ]\n  %n1_a_d = phi i16 [ %pf1_a_d, %prefetch_next ], [ %c1_a_d, %stage_loop ]\n  %n1_a_q = phi <4 x i32> [ %pf1_a_q, %prefetch_next ], [ %c1_a_q, %stage_loop ]\n  %n1_b_s = phi float [ %pf1_b_s, %prefetch_next ], [ %c1_b_s, %stage_loop ]\n  %n1_b_q = phi <4 x i32> [ %pf1_b_q, %prefetch_next ], [ %c1_b_q, %stage_loop ]\n  call void @llvm.amdgcn.sched.barrier(i32 0)\n  %adxv_0_0 = load <8 x float>, ptr addrspace(3) %asc_ptr_0_0, align 16\n  %adxv_0_1 = load <8 x float>, ptr addrspace(3) %asc_ptr_0_1, align 16\n  %bdw_0_0 = load float, ptr addrspace(3) %bsc_ptr_0_0, align 4\n  %bdw_0_1 = load float, ptr addrspace(3) %bsc_ptr_0_1, align 4\n  %bdw_0_2 = load float, ptr addrspace(3) %bsc_ptr_0_2, align 4\n  %bdw_0_3 = load float, ptr addrspace(3) %bsc_ptr_0_3, align 4\n  %af_lo_0_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_0_0, align 16\n  %af_hi_0_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_0_0, align 16\n  %af_lo_0_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_0_1, align 16\n  %af_hi_0_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_0_1, align 16\n  %adxv_1_0 = load <8 x float>, ptr addrspace(3) %asc_ptr_1_0, align 16\n  %adxv_1_1 = load <8 x float>, ptr addrspace(3) %asc_ptr_1_1, align 16\n  %bdw_1_0 = load float, ptr addrspace(3) %bsc_ptr_1_0, align 4\n  %bdw_1_1 = load float, ptr addrspace(3) %bsc_ptr_1_1, align 4\n  %bdw_1_2 = load float, ptr addrspace(3) %bsc_ptr_1_2, align 4\n  %bdw_1_3 = load float, ptr addrspace(3) %bsc_ptr_1_3, align 4\n  %af_lo_1_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_1_0, align 16\n  %af_hi_1_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_1_0, align 16\n  %af_lo_1_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_1_1, align 16\n  %af_hi_1_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_1_1, align 16\n  call void @llvm.amdgcn.sched.barrier(i32 0)\n  %bdwv0_0_0 = insertelement <8 x float> poison, float %bdw_0_0, i32 0\n  %bdwv_0_0 = shufflevector <8 x float> %bdwv0_0_0, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_0_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_0, align 16\n  %bf_hi_0_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_0, align 16\n  %bdwv0_1_0 = insertelement <8 x float> poison, float %bdw_1_0, i32 0\n  %bdwv_1_0 = shufflevector <8 x float> %bdwv0_1_0, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_1_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_0, align 16\n  %bf_hi_1_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_0, align 16\n  %dotlo_0_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_0_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_0_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_0, <8 x i32> %dotlo_0_0_u0, i1 true)\n  %dotf_0_0_u0 = bitcast <8 x i32> %doti_0_0_u0 to <8 x float>\n  %sum_0_0_u0 = fsub <8 x float> %dotf_0_0_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_0_u0 = fmul <8 x float> %bdwv_0_0, %sum_0_0_u0\n  %acc0_u0_0 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_0_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_0)\n  %doti_0_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_0, <8 x i32> %dotlo_0_0_u1, i1 true)\n  %dotf_0_0_u1 = bitcast <8 x i32> %doti_0_0_u1 to <8 x float>\n  %sum_0_0_u1 = fsub <8 x float> %dotf_0_0_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_0_u1 = fmul <8 x float> %bdwv_0_0, %sum_0_0_u1\n  %acc0_u1_0 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_0_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_0)\n  %dotlo_1_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_1_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_1_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_0, <8 x i32> %dotlo_1_0_u0, i1 true)\n  %dotf_1_0_u0 = bitcast <8 x i32> %doti_1_0_u0 to <8 x float>\n  %sum_1_0_u0 = fsub <8 x float> %dotf_1_0_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_0_u0 = fmul <8 x float> %bdwv_1_0, %sum_1_0_u0\n  %acc_u0_0_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_0_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_0)\n  %doti_1_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_0, <8 x i32> %dotlo_1_0_u1, i1 true)\n  %dotf_1_0_u1 = bitcast <8 x i32> %doti_1_0_u1 to <8 x float>\n  %sum_1_0_u1 = fsub <8 x float> %dotf_1_0_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_0_u1 = fmul <8 x float> %bdwv_1_0, %sum_1_0_u1\n  %acc_u1_0_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_0_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_0)\n  call void @llvm.amdgcn.sched.barrier(i32 0)\n  %bdwv0_0_1 = insertelement <8 x float> poison, float %bdw_0_1, i32 0\n  %bdwv_0_1 = shufflevector <8 x float> %bdwv0_0_1, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_0_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_1, align 16\n  %bf_hi_0_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_1, align 16\n  %bdwv0_1_1 = insertelement <8 x float> poison, float %bdw_1_1, i32 0\n  %bdwv_1_1 = shufflevector <8 x float> %bdwv0_1_1, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_1_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_1, align 16\n  %bf_hi_1_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_1, align 16\n  %dotlo_0_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_0_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_0_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_1, <8 x i32> %dotlo_0_1_u0, i1 true)\n  %dotf_0_1_u0 = bitcast <8 x i32> %doti_0_1_u0 to <8 x float>\n  %sum_0_1_u0 = fsub <8 x float> %dotf_0_1_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_1_u0 = fmul <8 x float> %bdwv_0_1, %sum_0_1_u0\n  %acc0_u0_1 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_1_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_1)\n  %doti_0_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_1, <8 x i32> %dotlo_0_1_u1, i1 true)\n  %dotf_0_1_u1 = bitcast <8 x i32> %doti_0_1_u1 to <8 x float>\n  %sum_0_1_u1 = fsub <8 x float> %dotf_0_1_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_1_u1 = fmul <8 x float> %bdwv_0_1, %sum_0_1_u1\n  %acc0_u1_1 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_1_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_1)\n  %dotlo_1_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_1_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_1_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_1, <8 x i32> %dotlo_1_1_u0, i1 true)\n  %dotf_1_1_u0 = bitcast <8 x i32> %doti_1_1_u0 to <8 x float>\n  %sum_1_1_u0 = fsub <8 x float> %dotf_1_1_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_1_u0 = fmul <8 x float> %bdwv_1_1, %sum_1_1_u0\n  %acc_u0_1_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_1_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_1)\n  %doti_1_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_1, <8 x i32> %dotlo_1_1_u1, i1 true)\n  %dotf_1_1_u1 = bitcast <8 x i32> %doti_1_1_u1 to <8 x float>\n  %sum_1_1_u1 = fsub <8 x float> %dotf_1_1_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_1_u1 = fmul <8 x float> %bdwv_1_1, %sum_1_1_u1\n  %acc_u1_1_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_1_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_1)\n  call void @llvm.amdgcn.sched.barrier(i32 0)\n  %bdwv0_0_2 = insertelement <8 x float> poison, float %bdw_0_2, i32 0\n  %bdwv_0_2 = shufflevector <8 x float> %bdwv0_0_2, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_0_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_2, align 16\n  %bf_hi_0_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_2, align 16\n  %bdwv0_1_2 = insertelement <8 x float> poison, float %bdw_1_2, i32 0\n  %bdwv_1_2 = shufflevector <8 x float> %bdwv0_1_2, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_1_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_2, align 16\n  %bf_hi_1_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_2, align 16\n  %dotlo_0_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_0_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_0_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_2, <8 x i32> %dotlo_0_2_u0, i1 true)\n  %dotf_0_2_u0 = bitcast <8 x i32> %doti_0_2_u0 to <8 x float>\n  %sum_0_2_u0 = fsub <8 x float> %dotf_0_2_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_2_u0 = fmul <8 x float> %bdwv_0_2, %sum_0_2_u0\n  %acc0_u0_2 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_2_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_2)\n  %doti_0_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_2, <8 x i32> %dotlo_0_2_u1, i1 true)\n  %dotf_0_2_u1 = bitcast <8 x i32> %doti_0_2_u1 to <8 x float>\n  %sum_0_2_u1 = fsub <8 x float> %dotf_0_2_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_2_u1 = fmul <8 x float> %bdwv_0_2, %sum_0_2_u1\n  %acc0_u1_2 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_2_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_2)\n  %dotlo_1_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_1_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_1_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_2, <8 x i32> %dotlo_1_2_u0, i1 true)\n  %dotf_1_2_u0 = bitcast <8 x i32> %doti_1_2_u0 to <8 x float>\n  %sum_1_2_u0 = fsub <8 x float> %dotf_1_2_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_2_u0 = fmul <8 x float> %bdwv_1_2, %sum_1_2_u0\n  %acc_u0_2_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_2_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_2)\n  %doti_1_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_2, <8 x i32> %dotlo_1_2_u1, i1 true)\n  %dotf_1_2_u1 = bitcast <8 x i32> %doti_1_2_u1 to <8 x float>\n  %sum_1_2_u1 = fsub <8 x float> %dotf_1_2_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_2_u1 = fmul <8 x float> %bdwv_1_2, %sum_1_2_u1\n  %acc_u1_2_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_2_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_2)\n  call void @llvm.amdgcn.sched.barrier(i32 0)\n  %bdwv0_0_3 = insertelement <8 x float> poison, float %bdw_0_3, i32 0\n  %bdwv_0_3 = shufflevector <8 x float> %bdwv0_0_3, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_0_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_3, align 16\n  %bf_hi_0_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_3, align 16\n  %bdwv0_1_3 = insertelement <8 x float> poison, float %bdw_1_3, i32 0\n  %bdwv_1_3 = shufflevector <8 x float> %bdwv0_1_3, <8 x float> poison, <8 x i32> zeroinitializer\n  %bf_lo_1_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_3, align 16\n  %bf_hi_1_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_3, align 16\n  %dotlo_0_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_0_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_0_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_3, <8 x i32> %dotlo_0_3_u0, i1 true)\n  %dotf_0_3_u0 = bitcast <8 x i32> %doti_0_3_u0 to <8 x float>\n  %sum_0_3_u0 = fsub <8 x float> %dotf_0_3_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_3_u0 = fmul <8 x float> %bdwv_0_3, %sum_0_3_u0\n  %acc0_u0_3 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_3_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_3)\n  %doti_0_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_3, <8 x i32> %dotlo_0_3_u1, i1 true)\n  %dotf_0_3_u1 = bitcast <8 x i32> %doti_0_3_u1 to <8 x float>\n  %sum_0_3_u1 = fsub <8 x float> %dotf_0_3_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_0_3_u1 = fmul <8 x float> %bdwv_0_3, %sum_0_3_u1\n  %acc0_u1_3 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_3_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_3)\n  %dotlo_1_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %dotlo_1_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)\n  %doti_1_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_3, <8 x i32> %dotlo_1_3_u0, i1 true)\n  %dotf_1_3_u0 = bitcast <8 x i32> %doti_1_3_u0 to <8 x float>\n  %sum_1_3_u0 = fsub <8 x float> %dotf_1_3_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_3_u0 = fmul <8 x float> %bdwv_1_3, %sum_1_3_u0\n  %acc_u0_3_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_3_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_3)\n  %doti_1_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_3, <8 x i32> %dotlo_1_3_u1, i1 true)\n  %dotf_1_3_u1 = bitcast <8 x i32> %doti_1_3_u1 to <8 x float>\n  %sum_1_3_u1 = fsub <8 x float> %dotf_1_3_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>\n  %dxs_1_3_u1 = fmul <8 x float> %bdwv_1_3, %sum_1_3_u1\n  %acc_u1_3_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_3_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_3)\n  call void @llvm.amdgcn.sched.barrier(i32 0)\n  fence syncscope("workgroup") release\n  call void @llvm.amdgcn.s.barrier()\n  fence syncscope("workgroup") acquire\n  br label %stage_latch\nstage_latch:\n  br i1 %has_next, label %stage_loop, label %epilogue\nepilogue:\n  %eacc_u0_0 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_0_out, %stage_latch ]\n  %eacc_u0_1 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_1_out, %stage_latch ]\n  %eacc_u0_2 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_2_out, %stage_latch ]\n  %eacc_u0_3 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_3_out, %stage_latch ]\n  %eacc_u1_0 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_0_out, %stage_latch ]\n  %eacc_u1_1 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_1_out, %stage_latch ]\n  %eacc_u1_2 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_2_out, %stage_latch ]\n  %eacc_u1_3 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_3_out, %stage_latch ]\n  %ewrow = lshr i32 %wave_id, 1\n  %ewtok = and i32 %wave_id, 1\n  %ewrow32 = shl i32 %ewrow, 5\n  %ewtok64 = shl i32 %ewtok, 6\n  %erbase = add i32 %row0, %ewrow32\n  %etbase = add i32 %col0, %ewtok64\n  %sbase = mul i32 %wave_id, 2048\n  %sbase_el = mul i32 %wave_id, 512\n  %m64 = zext i32 %m to i64\n  %n64 = zext i32 %n to i64\n  %m_mod4 = and i32 %m, 3\n  %m_al = icmp eq i32 %m_mod4, 0\n  %sl32 = shl i32 %sub_lane, 5\n  %sl32b = shl i32 %sl32, 2\n  call void @llvm.amdgcn.s.barrier()\n  %tokl = lshr i32 %lane, 1\n  %rowhalf = and i32 %lane, 1\n  %rowhalf16 = shl i32 %rowhalf, 4\n  %wi_0_0_0 = add i32 %sl32b, %sbase\n  %wi2_0_0_0 = add i32 %wi_0_0_0, 0\n  %wodd_0_0_0 = shl i32 %odd, 2\n  %wi3_0_0_0 = add i32 %wi2_0_0_0, %wodd_0_0_0\n  %wptr_0_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_0\n  %wval_0_0_0 = extractelement <8 x float> %eacc_u0_0, i32 0\n  store float %wval_0_0_0, ptr addrspace(3) %wptr_0_0_0, align 4\n  %wi_0_1_0 = add i32 %sl32b, %sbase\n  %wi2_0_1_0 = add i32 %wi_0_1_0, 64\n  %wodd_0_1_0 = shl i32 %odd, 2\n  %wi3_0_1_0 = add i32 %wi2_0_1_0, %wodd_0_1_0\n  %wptr_0_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_0\n  %wval_0_1_0 = extractelement <8 x float> %eacc_u1_0, i32 0\n  store float %wval_0_1_0, ptr addrspace(3) %wptr_0_1_0, align 4\n  %wi_0_0_1 = add i32 %sl32b, %sbase\n  %wi2_0_0_1 = add i32 %wi_0_0_1, 8\n  %wodd_0_0_1 = shl i32 %odd, 2\n  %wi3_0_0_1 = add i32 %wi2_0_0_1, %wodd_0_0_1\n  %wptr_0_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_1\n  %wval_0_0_1 = extractelement <8 x float> %eacc_u0_0, i32 1\n  store float %wval_0_0_1, ptr addrspace(3) %wptr_0_0_1, align 4\n  %wi_0_1_1 = add i32 %sl32b, %sbase\n  %wi2_0_1_1 = add i32 %wi_0_1_1, 72\n  %wodd_0_1_1 = shl i32 %odd, 2\n  %wi3_0_1_1 = add i32 %wi2_0_1_1, %wodd_0_1_1\n  %wptr_0_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_1\n  %wval_0_1_1 = extractelement <8 x float> %eacc_u1_0, i32 1\n  store float %wval_0_1_1, ptr addrspace(3) %wptr_0_1_1, align 4\n  %wi_0_0_2 = add i32 %sl32b, %sbase\n  %wi2_0_0_2 = add i32 %wi_0_0_2, 16\n  %wodd_0_0_2 = shl i32 %odd, 2\n  %wi3_0_0_2 = add i32 %wi2_0_0_2, %wodd_0_0_2\n  %wptr_0_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_2\n  %wval_0_0_2 = extractelement <8 x float> %eacc_u0_0, i32 2\n  store float %wval_0_0_2, ptr addrspace(3) %wptr_0_0_2, align 4\n  %wi_0_1_2 = add i32 %sl32b, %sbase\n  %wi2_0_1_2 = add i32 %wi_0_1_2, 80\n  %wodd_0_1_2 = shl i32 %odd, 2\n  %wi3_0_1_2 = add i32 %wi2_0_1_2, %wodd_0_1_2\n  %wptr_0_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_2\n  %wval_0_1_2 = extractelement <8 x float> %eacc_u1_0, i32 2\n  store float %wval_0_1_2, ptr addrspace(3) %wptr_0_1_2, align 4\n  %wi_0_0_3 = add i32 %sl32b, %sbase\n  %wi2_0_0_3 = add i32 %wi_0_0_3, 24\n  %wodd_0_0_3 = shl i32 %odd, 2\n  %wi3_0_0_3 = add i32 %wi2_0_0_3, %wodd_0_0_3\n  %wptr_0_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_3\n  %wval_0_0_3 = extractelement <8 x float> %eacc_u0_0, i32 3\n  store float %wval_0_0_3, ptr addrspace(3) %wptr_0_0_3, align 4\n  %wi_0_1_3 = add i32 %sl32b, %sbase\n  %wi2_0_1_3 = add i32 %wi_0_1_3, 88\n  %wodd_0_1_3 = shl i32 %odd, 2\n  %wi3_0_1_3 = add i32 %wi2_0_1_3, %wodd_0_1_3\n  %wptr_0_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_3\n  %wval_0_1_3 = extractelement <8 x float> %eacc_u1_0, i32 3\n  store float %wval_0_1_3, ptr addrspace(3) %wptr_0_1_3, align 4\n  %wi_0_0_4 = add i32 %sl32b, %sbase\n  %wi2_0_0_4 = add i32 %wi_0_0_4, 32\n  %wodd_0_0_4 = shl i32 %odd, 2\n  %wi3_0_0_4 = add i32 %wi2_0_0_4, %wodd_0_0_4\n  %wptr_0_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_4\n  %wval_0_0_4 = extractelement <8 x float> %eacc_u0_0, i32 4\n  store float %wval_0_0_4, ptr addrspace(3) %wptr_0_0_4, align 4\n  %wi_0_1_4 = add i32 %sl32b, %sbase\n  %wi2_0_1_4 = add i32 %wi_0_1_4, 96\n  %wodd_0_1_4 = shl i32 %odd, 2\n  %wi3_0_1_4 = add i32 %wi2_0_1_4, %wodd_0_1_4\n  %wptr_0_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_4\n  %wval_0_1_4 = extractelement <8 x float> %eacc_u1_0, i32 4\n  store float %wval_0_1_4, ptr addrspace(3) %wptr_0_1_4, align 4\n  %wi_0_0_5 = add i32 %sl32b, %sbase\n  %wi2_0_0_5 = add i32 %wi_0_0_5, 40\n  %wodd_0_0_5 = shl i32 %odd, 2\n  %wi3_0_0_5 = add i32 %wi2_0_0_5, %wodd_0_0_5\n  %wptr_0_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_5\n  %wval_0_0_5 = extractelement <8 x float> %eacc_u0_0, i32 5\n  store float %wval_0_0_5, ptr addrspace(3) %wptr_0_0_5, align 4\n  %wi_0_1_5 = add i32 %sl32b, %sbase\n  %wi2_0_1_5 = add i32 %wi_0_1_5, 104\n  %wodd_0_1_5 = shl i32 %odd, 2\n  %wi3_0_1_5 = add i32 %wi2_0_1_5, %wodd_0_1_5\n  %wptr_0_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_5\n  %wval_0_1_5 = extractelement <8 x float> %eacc_u1_0, i32 5\n  store float %wval_0_1_5, ptr addrspace(3) %wptr_0_1_5, align 4\n  %wi_0_0_6 = add i32 %sl32b, %sbase\n  %wi2_0_0_6 = add i32 %wi_0_0_6, 48\n  %wodd_0_0_6 = shl i32 %odd, 2\n  %wi3_0_0_6 = add i32 %wi2_0_0_6, %wodd_0_0_6\n  %wptr_0_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_6\n  %wval_0_0_6 = extractelement <8 x float> %eacc_u0_0, i32 6\n  store float %wval_0_0_6, ptr addrspace(3) %wptr_0_0_6, align 4\n  %wi_0_1_6 = add i32 %sl32b, %sbase\n  %wi2_0_1_6 = add i32 %wi_0_1_6, 112\n  %wodd_0_1_6 = shl i32 %odd, 2\n  %wi3_0_1_6 = add i32 %wi2_0_1_6, %wodd_0_1_6\n  %wptr_0_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_6\n  %wval_0_1_6 = extractelement <8 x float> %eacc_u1_0, i32 6\n  store float %wval_0_1_6, ptr addrspace(3) %wptr_0_1_6, align 4\n  %wi_0_0_7 = add i32 %sl32b, %sbase\n  %wi2_0_0_7 = add i32 %wi_0_0_7, 56\n  %wodd_0_0_7 = shl i32 %odd, 2\n  %wi3_0_0_7 = add i32 %wi2_0_0_7, %wodd_0_0_7\n  %wptr_0_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_7\n  %wval_0_0_7 = extractelement <8 x float> %eacc_u0_0, i32 7\n  store float %wval_0_0_7, ptr addrspace(3) %wptr_0_0_7, align 4\n  %wi_0_1_7 = add i32 %sl32b, %sbase\n  %wi2_0_1_7 = add i32 %wi_0_1_7, 120\n  %wodd_0_1_7 = shl i32 %odd, 2\n  %wi3_0_1_7 = add i32 %wi2_0_1_7, %wodd_0_1_7\n  %wptr_0_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_7\n  %wval_0_1_7 = extractelement <8 x float> %eacc_u1_0, i32 7\n  store float %wval_0_1_7, ptr addrspace(3) %wptr_0_1_7, align 4\n  call void @llvm.amdgcn.wave.barrier()\n  %jt0_j0 = add i32 %etbase, 0\n  %tok_j0 = add i32 %jt0_j0, %tokl\n  %tokok_j0 = icmp slt i32 %tok_j0, %n\n  %rstart_j0 = add i32 %erbase, %rowhalf16\n  %rend_j0 = add i32 %rstart_j0, 16\n  %rowok_j0 = icmp sle i32 %rend_j0, %m\n  %fast_j0 = and i1 %tokok_j0, %rowok_j0\n  %fast2_j0 = and i1 %fast_j0, %m_al\n  br i1 %fast2_j0, label %epi_fast_j0, label %epi_slow_j0\nepi_fast_j0:\n  %tok64_j0 = zext i32 %tok_j0 to i64\n  %tokrow_j0 = mul i64 %tok64_j0, %m64\n  %r64_j0 = zext i32 %rstart_j0 to i64\n  %ybase_j0 = add i64 %tokrow_j0, %r64_j0\n  %yptr0_j0 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j0\n  %tokl32_j0 = mul i32 %tokl, 32\n  %rhl_j0 = shl i32 %rowhalf, 4\n  %sidx_j0 = add i32 %tokl32_j0, %rhl_j0\n  %sidxb_j0 = shl i32 %sidx_j0, 2\n  %sptr0i_j0 = add i32 %sbase, %sidxb_j0\n  %sb_j0_0 = add i32 %sptr0i_j0, 0\n  %sp_j0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_0\n  %sv_j0_0 = load <4 x float>, ptr addrspace(3) %sp_j0_0, align 16\n  %yp_j0_0 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 0\n  store <4 x float> %sv_j0_0, ptr addrspace(1) %yp_j0_0, align 16\n  %sb_j0_1 = add i32 %sptr0i_j0, 16\n  %sp_j0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_1\n  %sv_j0_1 = load <4 x float>, ptr addrspace(3) %sp_j0_1, align 16\n  %yp_j0_1 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 4\n  store <4 x float> %sv_j0_1, ptr addrspace(1) %yp_j0_1, align 16\n  %sb_j0_2 = add i32 %sptr0i_j0, 32\n  %sp_j0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_2\n  %sv_j0_2 = load <4 x float>, ptr addrspace(3) %sp_j0_2, align 16\n  %yp_j0_2 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 8\n  store <4 x float> %sv_j0_2, ptr addrspace(1) %yp_j0_2, align 16\n  %sb_j0_3 = add i32 %sptr0i_j0, 48\n  %sp_j0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_3\n  %sv_j0_3 = load <4 x float>, ptr addrspace(3) %sp_j0_3, align 16\n  %yp_j0_3 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 12\n  store <4 x float> %sv_j0_3, ptr addrspace(1) %yp_j0_3, align 16\n  br label %epi_j0_done\nepi_slow_j0:\n  br i1 %tokok_j0, label %epi_slow_chk_j0, label %epi_j0_done\nepi_slow_chk_j0:\n  %tok64s_j0 = zext i32 %tok_j0 to i64\n  %tokrows_j0 = mul i64 %tok64s_j0, %m64\n  %st_t_j0 = mul i32 %tokl, 32\n  %st_rh_j0 = shl i32 %rowhalf, 4\n  %st_r0_j0 = add i32 %st_t_j0, %st_rh_j0\n  %sr_j0_0 = add i32 %rstart_j0, 0\n  %srok_j0_0 = icmp slt i32 %sr_j0_0, %m\n  br i1 %srok_j0_0, label %epi_st_j0_0, label %epi_sk_j0_0\nepi_st_j0_0:\n  %st_r1_j0_0 = add i32 %st_r0_j0, 0\n  %st_off_j0_0 = add i32 %st_r1_j0_0, %sbase_el\n  %st_b_j0_0 = shl i32 %st_off_j0_0, 2\n  %st_ptr_j0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_0\n  %st_v_j0_0 = load float, ptr addrspace(3) %st_ptr_j0_0, align 4\n  %sr64_j0_0 = zext i32 %sr_j0_0 to i64\n  %yrow_j0_0 = add i64 %tokrows_j0, %sr64_j0_0\n  %yptr_j0_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_0\n  store float %st_v_j0_0, ptr addrspace(1) %yptr_j0_0, align 4\n  br label %epi_sk_j0_0\nepi_sk_j0_0:\n  %sr_j0_1 = add i32 %rstart_j0, 1\n  %srok_j0_1 = icmp slt i32 %sr_j0_1, %m\n  br i1 %srok_j0_1, label %epi_st_j0_1, label %epi_sk_j0_1\nepi_st_j0_1:\n  %st_r1_j0_1 = add i32 %st_r0_j0, 1\n  %st_off_j0_1 = add i32 %st_r1_j0_1, %sbase_el\n  %st_b_j0_1 = shl i32 %st_off_j0_1, 2\n  %st_ptr_j0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_1\n  %st_v_j0_1 = load float, ptr addrspace(3) %st_ptr_j0_1, align 4\n  %sr64_j0_1 = zext i32 %sr_j0_1 to i64\n  %yrow_j0_1 = add i64 %tokrows_j0, %sr64_j0_1\n  %yptr_j0_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_1\n  store float %st_v_j0_1, ptr addrspace(1) %yptr_j0_1, align 4\n  br label %epi_sk_j0_1\nepi_sk_j0_1:\n  %sr_j0_2 = add i32 %rstart_j0, 2\n  %srok_j0_2 = icmp slt i32 %sr_j0_2, %m\n  br i1 %srok_j0_2, label %epi_st_j0_2, label %epi_sk_j0_2\nepi_st_j0_2:\n  %st_r1_j0_2 = add i32 %st_r0_j0, 2\n  %st_off_j0_2 = add i32 %st_r1_j0_2, %sbase_el\n  %st_b_j0_2 = shl i32 %st_off_j0_2, 2\n  %st_ptr_j0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_2\n  %st_v_j0_2 = load float, ptr addrspace(3) %st_ptr_j0_2, align 4\n  %sr64_j0_2 = zext i32 %sr_j0_2 to i64\n  %yrow_j0_2 = add i64 %tokrows_j0, %sr64_j0_2\n  %yptr_j0_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_2\n  store float %st_v_j0_2, ptr addrspace(1) %yptr_j0_2, align 4\n  br label %epi_sk_j0_2\nepi_sk_j0_2:\n  %sr_j0_3 = add i32 %rstart_j0, 3\n  %srok_j0_3 = icmp slt i32 %sr_j0_3, %m\n  br i1 %srok_j0_3, label %epi_st_j0_3, label %epi_sk_j0_3\nepi_st_j0_3:\n  %st_r1_j0_3 = add i32 %st_r0_j0, 3\n  %st_off_j0_3 = add i32 %st_r1_j0_3, %sbase_el\n  %st_b_j0_3 = shl i32 %st_off_j0_3, 2\n  %st_ptr_j0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_3\n  %st_v_j0_3 = load float, ptr addrspace(3) %st_ptr_j0_3, align 4\n  %sr64_j0_3 = zext i32 %sr_j0_3 to i64\n  %yrow_j0_3 = add i64 %tokrows_j0, %sr64_j0_3\n  %yptr_j0_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_3\n  store float %st_v_j0_3, ptr addrspace(1) %yptr_j0_3, align 4\n  br label %epi_sk_j0_3\nepi_sk_j0_3:\n  %sr_j0_4 = add i32 %rstart_j0, 4\n  %srok_j0_4 = icmp slt i32 %sr_j0_4, %m\n  br i1 %srok_j0_4, label %epi_st_j0_4, label %epi_sk_j0_4\nepi_st_j0_4:\n  %st_r1_j0_4 = add i32 %st_r0_j0, 4\n  %st_off_j0_4 = add i32 %st_r1_j0_4, %sbase_el\n  %st_b_j0_4 = shl i32 %st_off_j0_4, 2\n  %st_ptr_j0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_4\n  %st_v_j0_4 = load float, ptr addrspace(3) %st_ptr_j0_4, align 4\n  %sr64_j0_4 = zext i32 %sr_j0_4 to i64\n  %yrow_j0_4 = add i64 %tokrows_j0, %sr64_j0_4\n  %yptr_j0_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_4\n  store float %st_v_j0_4, ptr addrspace(1) %yptr_j0_4, align 4\n  br label %epi_sk_j0_4\nepi_sk_j0_4:\n  %sr_j0_5 = add i32 %rstart_j0, 5\n  %srok_j0_5 = icmp slt i32 %sr_j0_5, %m\n  br i1 %srok_j0_5, label %epi_st_j0_5, label %epi_sk_j0_5\nepi_st_j0_5:\n  %st_r1_j0_5 = add i32 %st_r0_j0, 5\n  %st_off_j0_5 = add i32 %st_r1_j0_5, %sbase_el\n  %st_b_j0_5 = shl i32 %st_off_j0_5, 2\n  %st_ptr_j0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_5\n  %st_v_j0_5 = load float, ptr addrspace(3) %st_ptr_j0_5, align 4\n  %sr64_j0_5 = zext i32 %sr_j0_5 to i64\n  %yrow_j0_5 = add i64 %tokrows_j0, %sr64_j0_5\n  %yptr_j0_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_5\n  store float %st_v_j0_5, ptr addrspace(1) %yptr_j0_5, align 4\n  br label %epi_sk_j0_5\nepi_sk_j0_5:\n  %sr_j0_6 = add i32 %rstart_j0, 6\n  %srok_j0_6 = icmp slt i32 %sr_j0_6, %m\n  br i1 %srok_j0_6, label %epi_st_j0_6, label %epi_sk_j0_6\nepi_st_j0_6:\n  %st_r1_j0_6 = add i32 %st_r0_j0, 6\n  %st_off_j0_6 = add i32 %st_r1_j0_6, %sbase_el\n  %st_b_j0_6 = shl i32 %st_off_j0_6, 2\n  %st_ptr_j0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_6\n  %st_v_j0_6 = load float, ptr addrspace(3) %st_ptr_j0_6, align 4\n  %sr64_j0_6 = zext i32 %sr_j0_6 to i64\n  %yrow_j0_6 = add i64 %tokrows_j0, %sr64_j0_6\n  %yptr_j0_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_6\n  store float %st_v_j0_6, ptr addrspace(1) %yptr_j0_6, align 4\n  br label %epi_sk_j0_6\nepi_sk_j0_6:\n  %sr_j0_7 = add i32 %rstart_j0, 7\n  %srok_j0_7 = icmp slt i32 %sr_j0_7, %m\n  br i1 %srok_j0_7, label %epi_st_j0_7, label %epi_sk_j0_7\nepi_st_j0_7:\n  %st_r1_j0_7 = add i32 %st_r0_j0, 7\n  %st_off_j0_7 = add i32 %st_r1_j0_7, %sbase_el\n  %st_b_j0_7 = shl i32 %st_off_j0_7, 2\n  %st_ptr_j0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_7\n  %st_v_j0_7 = load float, ptr addrspace(3) %st_ptr_j0_7, align 4\n  %sr64_j0_7 = zext i32 %sr_j0_7 to i64\n  %yrow_j0_7 = add i64 %tokrows_j0, %sr64_j0_7\n  %yptr_j0_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_7\n  store float %st_v_j0_7, ptr addrspace(1) %yptr_j0_7, align 4\n  br label %epi_sk_j0_7\nepi_sk_j0_7:\n  %sr_j0_8 = add i32 %rstart_j0, 8\n  %srok_j0_8 = icmp slt i32 %sr_j0_8, %m\n  br i1 %srok_j0_8, label %epi_st_j0_8, label %epi_sk_j0_8\nepi_st_j0_8:\n  %st_r1_j0_8 = add i32 %st_r0_j0, 8\n  %st_off_j0_8 = add i32 %st_r1_j0_8, %sbase_el\n  %st_b_j0_8 = shl i32 %st_off_j0_8, 2\n  %st_ptr_j0_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_8\n  %st_v_j0_8 = load float, ptr addrspace(3) %st_ptr_j0_8, align 4\n  %sr64_j0_8 = zext i32 %sr_j0_8 to i64\n  %yrow_j0_8 = add i64 %tokrows_j0, %sr64_j0_8\n  %yptr_j0_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_8\n  store float %st_v_j0_8, ptr addrspace(1) %yptr_j0_8, align 4\n  br label %epi_sk_j0_8\nepi_sk_j0_8:\n  %sr_j0_9 = add i32 %rstart_j0, 9\n  %srok_j0_9 = icmp slt i32 %sr_j0_9, %m\n  br i1 %srok_j0_9, label %epi_st_j0_9, label %epi_sk_j0_9\nepi_st_j0_9:\n  %st_r1_j0_9 = add i32 %st_r0_j0, 9\n  %st_off_j0_9 = add i32 %st_r1_j0_9, %sbase_el\n  %st_b_j0_9 = shl i32 %st_off_j0_9, 2\n  %st_ptr_j0_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_9\n  %st_v_j0_9 = load float, ptr addrspace(3) %st_ptr_j0_9, align 4\n  %sr64_j0_9 = zext i32 %sr_j0_9 to i64\n  %yrow_j0_9 = add i64 %tokrows_j0, %sr64_j0_9\n  %yptr_j0_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_9\n  store float %st_v_j0_9, ptr addrspace(1) %yptr_j0_9, align 4\n  br label %epi_sk_j0_9\nepi_sk_j0_9:\n  %sr_j0_10 = add i32 %rstart_j0, 10\n  %srok_j0_10 = icmp slt i32 %sr_j0_10, %m\n  br i1 %srok_j0_10, label %epi_st_j0_10, label %epi_sk_j0_10\nepi_st_j0_10:\n  %st_r1_j0_10 = add i32 %st_r0_j0, 10\n  %st_off_j0_10 = add i32 %st_r1_j0_10, %sbase_el\n  %st_b_j0_10 = shl i32 %st_off_j0_10, 2\n  %st_ptr_j0_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_10\n  %st_v_j0_10 = load float, ptr addrspace(3) %st_ptr_j0_10, align 4\n  %sr64_j0_10 = zext i32 %sr_j0_10 to i64\n  %yrow_j0_10 = add i64 %tokrows_j0, %sr64_j0_10\n  %yptr_j0_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_10\n  store float %st_v_j0_10, ptr addrspace(1) %yptr_j0_10, align 4\n  br label %epi_sk_j0_10\nepi_sk_j0_10:\n  %sr_j0_11 = add i32 %rstart_j0, 11\n  %srok_j0_11 = icmp slt i32 %sr_j0_11, %m\n  br i1 %srok_j0_11, label %epi_st_j0_11, label %epi_sk_j0_11\nepi_st_j0_11:\n  %st_r1_j0_11 = add i32 %st_r0_j0, 11\n  %st_off_j0_11 = add i32 %st_r1_j0_11, %sbase_el\n  %st_b_j0_11 = shl i32 %st_off_j0_11, 2\n  %st_ptr_j0_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_11\n  %st_v_j0_11 = load float, ptr addrspace(3) %st_ptr_j0_11, align 4\n  %sr64_j0_11 = zext i32 %sr_j0_11 to i64\n  %yrow_j0_11 = add i64 %tokrows_j0, %sr64_j0_11\n  %yptr_j0_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_11\n  store float %st_v_j0_11, ptr addrspace(1) %yptr_j0_11, align 4\n  br label %epi_sk_j0_11\nepi_sk_j0_11:\n  %sr_j0_12 = add i32 %rstart_j0, 12\n  %srok_j0_12 = icmp slt i32 %sr_j0_12, %m\n  br i1 %srok_j0_12, label %epi_st_j0_12, label %epi_sk_j0_12\nepi_st_j0_12:\n  %st_r1_j0_12 = add i32 %st_r0_j0, 12\n  %st_off_j0_12 = add i32 %st_r1_j0_12, %sbase_el\n  %st_b_j0_12 = shl i32 %st_off_j0_12, 2\n  %st_ptr_j0_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_12\n  %st_v_j0_12 = load float, ptr addrspace(3) %st_ptr_j0_12, align 4\n  %sr64_j0_12 = zext i32 %sr_j0_12 to i64\n  %yrow_j0_12 = add i64 %tokrows_j0, %sr64_j0_12\n  %yptr_j0_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_12\n  store float %st_v_j0_12, ptr addrspace(1) %yptr_j0_12, align 4\n  br label %epi_sk_j0_12\nepi_sk_j0_12:\n  %sr_j0_13 = add i32 %rstart_j0, 13\n  %srok_j0_13 = icmp slt i32 %sr_j0_13, %m\n  br i1 %srok_j0_13, label %epi_st_j0_13, label %epi_sk_j0_13\nepi_st_j0_13:\n  %st_r1_j0_13 = add i32 %st_r0_j0, 13\n  %st_off_j0_13 = add i32 %st_r1_j0_13, %sbase_el\n  %st_b_j0_13 = shl i32 %st_off_j0_13, 2\n  %st_ptr_j0_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_13\n  %st_v_j0_13 = load float, ptr addrspace(3) %st_ptr_j0_13, align 4\n  %sr64_j0_13 = zext i32 %sr_j0_13 to i64\n  %yrow_j0_13 = add i64 %tokrows_j0, %sr64_j0_13\n  %yptr_j0_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_13\n  store float %st_v_j0_13, ptr addrspace(1) %yptr_j0_13, align 4\n  br label %epi_sk_j0_13\nepi_sk_j0_13:\n  %sr_j0_14 = add i32 %rstart_j0, 14\n  %srok_j0_14 = icmp slt i32 %sr_j0_14, %m\n  br i1 %srok_j0_14, label %epi_st_j0_14, label %epi_sk_j0_14\nepi_st_j0_14:\n  %st_r1_j0_14 = add i32 %st_r0_j0, 14\n  %st_off_j0_14 = add i32 %st_r1_j0_14, %sbase_el\n  %st_b_j0_14 = shl i32 %st_off_j0_14, 2\n  %st_ptr_j0_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_14\n  %st_v_j0_14 = load float, ptr addrspace(3) %st_ptr_j0_14, align 4\n  %sr64_j0_14 = zext i32 %sr_j0_14 to i64\n  %yrow_j0_14 = add i64 %tokrows_j0, %sr64_j0_14\n  %yptr_j0_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_14\n  store float %st_v_j0_14, ptr addrspace(1) %yptr_j0_14, align 4\n  br label %epi_sk_j0_14\nepi_sk_j0_14:\n  %sr_j0_15 = add i32 %rstart_j0, 15\n  %srok_j0_15 = icmp slt i32 %sr_j0_15, %m\n  br i1 %srok_j0_15, label %epi_st_j0_15, label %epi_sk_j0_15\nepi_st_j0_15:\n  %st_r1_j0_15 = add i32 %st_r0_j0, 15\n  %st_off_j0_15 = add i32 %st_r1_j0_15, %sbase_el\n  %st_b_j0_15 = shl i32 %st_off_j0_15, 2\n  %st_ptr_j0_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_15\n  %st_v_j0_15 = load float, ptr addrspace(3) %st_ptr_j0_15, align 4\n  %sr64_j0_15 = zext i32 %sr_j0_15 to i64\n  %yrow_j0_15 = add i64 %tokrows_j0, %sr64_j0_15\n  %yptr_j0_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_15\n  store float %st_v_j0_15, ptr addrspace(1) %yptr_j0_15, align 4\n  br label %epi_sk_j0_15\nepi_sk_j0_15:\n  br label %epi_j0_done\nepi_j0_done:\n  call void @llvm.amdgcn.wave.barrier()\n  %wi_1_0_0 = add i32 %sl32b, %sbase\n  %wi2_1_0_0 = add i32 %wi_1_0_0, 0\n  %wodd_1_0_0 = shl i32 %odd, 2\n  %wi3_1_0_0 = add i32 %wi2_1_0_0, %wodd_1_0_0\n  %wptr_1_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_0\n  %wval_1_0_0 = extractelement <8 x float> %eacc_u0_1, i32 0\n  store float %wval_1_0_0, ptr addrspace(3) %wptr_1_0_0, align 4\n  %wi_1_1_0 = add i32 %sl32b, %sbase\n  %wi2_1_1_0 = add i32 %wi_1_1_0, 64\n  %wodd_1_1_0 = shl i32 %odd, 2\n  %wi3_1_1_0 = add i32 %wi2_1_1_0, %wodd_1_1_0\n  %wptr_1_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_0\n  %wval_1_1_0 = extractelement <8 x float> %eacc_u1_1, i32 0\n  store float %wval_1_1_0, ptr addrspace(3) %wptr_1_1_0, align 4\n  %wi_1_0_1 = add i32 %sl32b, %sbase\n  %wi2_1_0_1 = add i32 %wi_1_0_1, 8\n  %wodd_1_0_1 = shl i32 %odd, 2\n  %wi3_1_0_1 = add i32 %wi2_1_0_1, %wodd_1_0_1\n  %wptr_1_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_1\n  %wval_1_0_1 = extractelement <8 x float> %eacc_u0_1, i32 1\n  store float %wval_1_0_1, ptr addrspace(3) %wptr_1_0_1, align 4\n  %wi_1_1_1 = add i32 %sl32b, %sbase\n  %wi2_1_1_1 = add i32 %wi_1_1_1, 72\n  %wodd_1_1_1 = shl i32 %odd, 2\n  %wi3_1_1_1 = add i32 %wi2_1_1_1, %wodd_1_1_1\n  %wptr_1_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_1\n  %wval_1_1_1 = extractelement <8 x float> %eacc_u1_1, i32 1\n  store float %wval_1_1_1, ptr addrspace(3) %wptr_1_1_1, align 4\n  %wi_1_0_2 = add i32 %sl32b, %sbase\n  %wi2_1_0_2 = add i32 %wi_1_0_2, 16\n  %wodd_1_0_2 = shl i32 %odd, 2\n  %wi3_1_0_2 = add i32 %wi2_1_0_2, %wodd_1_0_2\n  %wptr_1_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_2\n  %wval_1_0_2 = extractelement <8 x float> %eacc_u0_1, i32 2\n  store float %wval_1_0_2, ptr addrspace(3) %wptr_1_0_2, align 4\n  %wi_1_1_2 = add i32 %sl32b, %sbase\n  %wi2_1_1_2 = add i32 %wi_1_1_2, 80\n  %wodd_1_1_2 = shl i32 %odd, 2\n  %wi3_1_1_2 = add i32 %wi2_1_1_2, %wodd_1_1_2\n  %wptr_1_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_2\n  %wval_1_1_2 = extractelement <8 x float> %eacc_u1_1, i32 2\n  store float %wval_1_1_2, ptr addrspace(3) %wptr_1_1_2, align 4\n  %wi_1_0_3 = add i32 %sl32b, %sbase\n  %wi2_1_0_3 = add i32 %wi_1_0_3, 24\n  %wodd_1_0_3 = shl i32 %odd, 2\n  %wi3_1_0_3 = add i32 %wi2_1_0_3, %wodd_1_0_3\n  %wptr_1_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_3\n  %wval_1_0_3 = extractelement <8 x float> %eacc_u0_1, i32 3\n  store float %wval_1_0_3, ptr addrspace(3) %wptr_1_0_3, align 4\n  %wi_1_1_3 = add i32 %sl32b, %sbase\n  %wi2_1_1_3 = add i32 %wi_1_1_3, 88\n  %wodd_1_1_3 = shl i32 %odd, 2\n  %wi3_1_1_3 = add i32 %wi2_1_1_3, %wodd_1_1_3\n  %wptr_1_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_3\n  %wval_1_1_3 = extractelement <8 x float> %eacc_u1_1, i32 3\n  store float %wval_1_1_3, ptr addrspace(3) %wptr_1_1_3, align 4\n  %wi_1_0_4 = add i32 %sl32b, %sbase\n  %wi2_1_0_4 = add i32 %wi_1_0_4, 32\n  %wodd_1_0_4 = shl i32 %odd, 2\n  %wi3_1_0_4 = add i32 %wi2_1_0_4, %wodd_1_0_4\n  %wptr_1_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_4\n  %wval_1_0_4 = extractelement <8 x float> %eacc_u0_1, i32 4\n  store float %wval_1_0_4, ptr addrspace(3) %wptr_1_0_4, align 4\n  %wi_1_1_4 = add i32 %sl32b, %sbase\n  %wi2_1_1_4 = add i32 %wi_1_1_4, 96\n  %wodd_1_1_4 = shl i32 %odd, 2\n  %wi3_1_1_4 = add i32 %wi2_1_1_4, %wodd_1_1_4\n  %wptr_1_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_4\n  %wval_1_1_4 = extractelement <8 x float> %eacc_u1_1, i32 4\n  store float %wval_1_1_4, ptr addrspace(3) %wptr_1_1_4, align 4\n  %wi_1_0_5 = add i32 %sl32b, %sbase\n  %wi2_1_0_5 = add i32 %wi_1_0_5, 40\n  %wodd_1_0_5 = shl i32 %odd, 2\n  %wi3_1_0_5 = add i32 %wi2_1_0_5, %wodd_1_0_5\n  %wptr_1_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_5\n  %wval_1_0_5 = extractelement <8 x float> %eacc_u0_1, i32 5\n  store float %wval_1_0_5, ptr addrspace(3) %wptr_1_0_5, align 4\n  %wi_1_1_5 = add i32 %sl32b, %sbase\n  %wi2_1_1_5 = add i32 %wi_1_1_5, 104\n  %wodd_1_1_5 = shl i32 %odd, 2\n  %wi3_1_1_5 = add i32 %wi2_1_1_5, %wodd_1_1_5\n  %wptr_1_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_5\n  %wval_1_1_5 = extractelement <8 x float> %eacc_u1_1, i32 5\n  store float %wval_1_1_5, ptr addrspace(3) %wptr_1_1_5, align 4\n  %wi_1_0_6 = add i32 %sl32b, %sbase\n  %wi2_1_0_6 = add i32 %wi_1_0_6, 48\n  %wodd_1_0_6 = shl i32 %odd, 2\n  %wi3_1_0_6 = add i32 %wi2_1_0_6, %wodd_1_0_6\n  %wptr_1_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_6\n  %wval_1_0_6 = extractelement <8 x float> %eacc_u0_1, i32 6\n  store float %wval_1_0_6, ptr addrspace(3) %wptr_1_0_6, align 4\n  %wi_1_1_6 = add i32 %sl32b, %sbase\n  %wi2_1_1_6 = add i32 %wi_1_1_6, 112\n  %wodd_1_1_6 = shl i32 %odd, 2\n  %wi3_1_1_6 = add i32 %wi2_1_1_6, %wodd_1_1_6\n  %wptr_1_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_6\n  %wval_1_1_6 = extractelement <8 x float> %eacc_u1_1, i32 6\n  store float %wval_1_1_6, ptr addrspace(3) %wptr_1_1_6, align 4\n  %wi_1_0_7 = add i32 %sl32b, %sbase\n  %wi2_1_0_7 = add i32 %wi_1_0_7, 56\n  %wodd_1_0_7 = shl i32 %odd, 2\n  %wi3_1_0_7 = add i32 %wi2_1_0_7, %wodd_1_0_7\n  %wptr_1_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_7\n  %wval_1_0_7 = extractelement <8 x float> %eacc_u0_1, i32 7\n  store float %wval_1_0_7, ptr addrspace(3) %wptr_1_0_7, align 4\n  %wi_1_1_7 = add i32 %sl32b, %sbase\n  %wi2_1_1_7 = add i32 %wi_1_1_7, 120\n  %wodd_1_1_7 = shl i32 %odd, 2\n  %wi3_1_1_7 = add i32 %wi2_1_1_7, %wodd_1_1_7\n  %wptr_1_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_7\n  %wval_1_1_7 = extractelement <8 x float> %eacc_u1_1, i32 7\n  store float %wval_1_1_7, ptr addrspace(3) %wptr_1_1_7, align 4\n  call void @llvm.amdgcn.wave.barrier()\n  %jt0_j1 = add i32 %etbase, 16\n  %tok_j1 = add i32 %jt0_j1, %tokl\n  %tokok_j1 = icmp slt i32 %tok_j1, %n\n  %rstart_j1 = add i32 %erbase, %rowhalf16\n  %rend_j1 = add i32 %rstart_j1, 16\n  %rowok_j1 = icmp sle i32 %rend_j1, %m\n  %fast_j1 = and i1 %tokok_j1, %rowok_j1\n  %fast2_j1 = and i1 %fast_j1, %m_al\n  br i1 %fast2_j1, label %epi_fast_j1, label %epi_slow_j1\nepi_fast_j1:\n  %tok64_j1 = zext i32 %tok_j1 to i64\n  %tokrow_j1 = mul i64 %tok64_j1, %m64\n  %r64_j1 = zext i32 %rstart_j1 to i64\n  %ybase_j1 = add i64 %tokrow_j1, %r64_j1\n  %yptr0_j1 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j1\n  %tokl32_j1 = mul i32 %tokl, 32\n  %rhl_j1 = shl i32 %rowhalf, 4\n  %sidx_j1 = add i32 %tokl32_j1, %rhl_j1\n  %sidxb_j1 = shl i32 %sidx_j1, 2\n  %sptr0i_j1 = add i32 %sbase, %sidxb_j1\n  %sb_j1_0 = add i32 %sptr0i_j1, 0\n  %sp_j1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_0\n  %sv_j1_0 = load <4 x float>, ptr addrspace(3) %sp_j1_0, align 16\n  %yp_j1_0 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 0\n  store <4 x float> %sv_j1_0, ptr addrspace(1) %yp_j1_0, align 16\n  %sb_j1_1 = add i32 %sptr0i_j1, 16\n  %sp_j1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_1\n  %sv_j1_1 = load <4 x float>, ptr addrspace(3) %sp_j1_1, align 16\n  %yp_j1_1 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 4\n  store <4 x float> %sv_j1_1, ptr addrspace(1) %yp_j1_1, align 16\n  %sb_j1_2 = add i32 %sptr0i_j1, 32\n  %sp_j1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_2\n  %sv_j1_2 = load <4 x float>, ptr addrspace(3) %sp_j1_2, align 16\n  %yp_j1_2 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 8\n  store <4 x float> %sv_j1_2, ptr addrspace(1) %yp_j1_2, align 16\n  %sb_j1_3 = add i32 %sptr0i_j1, 48\n  %sp_j1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_3\n  %sv_j1_3 = load <4 x float>, ptr addrspace(3) %sp_j1_3, align 16\n  %yp_j1_3 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 12\n  store <4 x float> %sv_j1_3, ptr addrspace(1) %yp_j1_3, align 16\n  br label %epi_j1_done\nepi_slow_j1:\n  br i1 %tokok_j1, label %epi_slow_chk_j1, label %epi_j1_done\nepi_slow_chk_j1:\n  %tok64s_j1 = zext i32 %tok_j1 to i64\n  %tokrows_j1 = mul i64 %tok64s_j1, %m64\n  %st_t_j1 = mul i32 %tokl, 32\n  %st_rh_j1 = shl i32 %rowhalf, 4\n  %st_r0_j1 = add i32 %st_t_j1, %st_rh_j1\n  %sr_j1_0 = add i32 %rstart_j1, 0\n  %srok_j1_0 = icmp slt i32 %sr_j1_0, %m\n  br i1 %srok_j1_0, label %epi_st_j1_0, label %epi_sk_j1_0\nepi_st_j1_0:\n  %st_r1_j1_0 = add i32 %st_r0_j1, 0\n  %st_off_j1_0 = add i32 %st_r1_j1_0, %sbase_el\n  %st_b_j1_0 = shl i32 %st_off_j1_0, 2\n  %st_ptr_j1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_0\n  %st_v_j1_0 = load float, ptr addrspace(3) %st_ptr_j1_0, align 4\n  %sr64_j1_0 = zext i32 %sr_j1_0 to i64\n  %yrow_j1_0 = add i64 %tokrows_j1, %sr64_j1_0\n  %yptr_j1_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_0\n  store float %st_v_j1_0, ptr addrspace(1) %yptr_j1_0, align 4\n  br label %epi_sk_j1_0\nepi_sk_j1_0:\n  %sr_j1_1 = add i32 %rstart_j1, 1\n  %srok_j1_1 = icmp slt i32 %sr_j1_1, %m\n  br i1 %srok_j1_1, label %epi_st_j1_1, label %epi_sk_j1_1\nepi_st_j1_1:\n  %st_r1_j1_1 = add i32 %st_r0_j1, 1\n  %st_off_j1_1 = add i32 %st_r1_j1_1, %sbase_el\n  %st_b_j1_1 = shl i32 %st_off_j1_1, 2\n  %st_ptr_j1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_1\n  %st_v_j1_1 = load float, ptr addrspace(3) %st_ptr_j1_1, align 4\n  %sr64_j1_1 = zext i32 %sr_j1_1 to i64\n  %yrow_j1_1 = add i64 %tokrows_j1, %sr64_j1_1\n  %yptr_j1_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_1\n  store float %st_v_j1_1, ptr addrspace(1) %yptr_j1_1, align 4\n  br label %epi_sk_j1_1\nepi_sk_j1_1:\n  %sr_j1_2 = add i32 %rstart_j1, 2\n  %srok_j1_2 = icmp slt i32 %sr_j1_2, %m\n  br i1 %srok_j1_2, label %epi_st_j1_2, label %epi_sk_j1_2\nepi_st_j1_2:\n  %st_r1_j1_2 = add i32 %st_r0_j1, 2\n  %st_off_j1_2 = add i32 %st_r1_j1_2, %sbase_el\n  %st_b_j1_2 = shl i32 %st_off_j1_2, 2\n  %st_ptr_j1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_2\n  %st_v_j1_2 = load float, ptr addrspace(3) %st_ptr_j1_2, align 4\n  %sr64_j1_2 = zext i32 %sr_j1_2 to i64\n  %yrow_j1_2 = add i64 %tokrows_j1, %sr64_j1_2\n  %yptr_j1_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_2\n  store float %st_v_j1_2, ptr addrspace(1) %yptr_j1_2, align 4\n  br label %epi_sk_j1_2\nepi_sk_j1_2:\n  %sr_j1_3 = add i32 %rstart_j1, 3\n  %srok_j1_3 = icmp slt i32 %sr_j1_3, %m\n  br i1 %srok_j1_3, label %epi_st_j1_3, label %epi_sk_j1_3\nepi_st_j1_3:\n  %st_r1_j1_3 = add i32 %st_r0_j1, 3\n  %st_off_j1_3 = add i32 %st_r1_j1_3, %sbase_el\n  %st_b_j1_3 = shl i32 %st_off_j1_3, 2\n  %st_ptr_j1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_3\n  %st_v_j1_3 = load float, ptr addrspace(3) %st_ptr_j1_3, align 4\n  %sr64_j1_3 = zext i32 %sr_j1_3 to i64\n  %yrow_j1_3 = add i64 %tokrows_j1, %sr64_j1_3\n  %yptr_j1_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_3\n  store float %st_v_j1_3, ptr addrspace(1) %yptr_j1_3, align 4\n  br label %epi_sk_j1_3\nepi_sk_j1_3:\n  %sr_j1_4 = add i32 %rstart_j1, 4\n  %srok_j1_4 = icmp slt i32 %sr_j1_4, %m\n  br i1 %srok_j1_4, label %epi_st_j1_4, label %epi_sk_j1_4\nepi_st_j1_4:\n  %st_r1_j1_4 = add i32 %st_r0_j1, 4\n  %st_off_j1_4 = add i32 %st_r1_j1_4, %sbase_el\n  %st_b_j1_4 = shl i32 %st_off_j1_4, 2\n  %st_ptr_j1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_4\n  %st_v_j1_4 = load float, ptr addrspace(3) %st_ptr_j1_4, align 4\n  %sr64_j1_4 = zext i32 %sr_j1_4 to i64\n  %yrow_j1_4 = add i64 %tokrows_j1, %sr64_j1_4\n  %yptr_j1_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_4\n  store float %st_v_j1_4, ptr addrspace(1) %yptr_j1_4, align 4\n  br label %epi_sk_j1_4\nepi_sk_j1_4:\n  %sr_j1_5 = add i32 %rstart_j1, 5\n  %srok_j1_5 = icmp slt i32 %sr_j1_5, %m\n  br i1 %srok_j1_5, label %epi_st_j1_5, label %epi_sk_j1_5\nepi_st_j1_5:\n  %st_r1_j1_5 = add i32 %st_r0_j1, 5\n  %st_off_j1_5 = add i32 %st_r1_j1_5, %sbase_el\n  %st_b_j1_5 = shl i32 %st_off_j1_5, 2\n  %st_ptr_j1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_5\n  %st_v_j1_5 = load float, ptr addrspace(3) %st_ptr_j1_5, align 4\n  %sr64_j1_5 = zext i32 %sr_j1_5 to i64\n  %yrow_j1_5 = add i64 %tokrows_j1, %sr64_j1_5\n  %yptr_j1_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_5\n  store float %st_v_j1_5, ptr addrspace(1) %yptr_j1_5, align 4\n  br label %epi_sk_j1_5\nepi_sk_j1_5:\n  %sr_j1_6 = add i32 %rstart_j1, 6\n  %srok_j1_6 = icmp slt i32 %sr_j1_6, %m\n  br i1 %srok_j1_6, label %epi_st_j1_6, label %epi_sk_j1_6\nepi_st_j1_6:\n  %st_r1_j1_6 = add i32 %st_r0_j1, 6\n  %st_off_j1_6 = add i32 %st_r1_j1_6, %sbase_el\n  %st_b_j1_6 = shl i32 %st_off_j1_6, 2\n  %st_ptr_j1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_6\n  %st_v_j1_6 = load float, ptr addrspace(3) %st_ptr_j1_6, align 4\n  %sr64_j1_6 = zext i32 %sr_j1_6 to i64\n  %yrow_j1_6 = add i64 %tokrows_j1, %sr64_j1_6\n  %yptr_j1_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_6\n  store float %st_v_j1_6, ptr addrspace(1) %yptr_j1_6, align 4\n  br label %epi_sk_j1_6\nepi_sk_j1_6:\n  %sr_j1_7 = add i32 %rstart_j1, 7\n  %srok_j1_7 = icmp slt i32 %sr_j1_7, %m\n  br i1 %srok_j1_7, label %epi_st_j1_7, label %epi_sk_j1_7\nepi_st_j1_7:\n  %st_r1_j1_7 = add i32 %st_r0_j1, 7\n  %st_off_j1_7 = add i32 %st_r1_j1_7, %sbase_el\n  %st_b_j1_7 = shl i32 %st_off_j1_7, 2\n  %st_ptr_j1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_7\n  %st_v_j1_7 = load float, ptr addrspace(3) %st_ptr_j1_7, align 4\n  %sr64_j1_7 = zext i32 %sr_j1_7 to i64\n  %yrow_j1_7 = add i64 %tokrows_j1, %sr64_j1_7\n  %yptr_j1_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_7\n  store float %st_v_j1_7, ptr addrspace(1) %yptr_j1_7, align 4\n  br label %epi_sk_j1_7\nepi_sk_j1_7:\n  %sr_j1_8 = add i32 %rstart_j1, 8\n  %srok_j1_8 = icmp slt i32 %sr_j1_8, %m\n  br i1 %srok_j1_8, label %epi_st_j1_8, label %epi_sk_j1_8\nepi_st_j1_8:\n  %st_r1_j1_8 = add i32 %st_r0_j1, 8\n  %st_off_j1_8 = add i32 %st_r1_j1_8, %sbase_el\n  %st_b_j1_8 = shl i32 %st_off_j1_8, 2\n  %st_ptr_j1_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_8\n  %st_v_j1_8 = load float, ptr addrspace(3) %st_ptr_j1_8, align 4\n  %sr64_j1_8 = zext i32 %sr_j1_8 to i64\n  %yrow_j1_8 = add i64 %tokrows_j1, %sr64_j1_8\n  %yptr_j1_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_8\n  store float %st_v_j1_8, ptr addrspace(1) %yptr_j1_8, align 4\n  br label %epi_sk_j1_8\nepi_sk_j1_8:\n  %sr_j1_9 = add i32 %rstart_j1, 9\n  %srok_j1_9 = icmp slt i32 %sr_j1_9, %m\n  br i1 %srok_j1_9, label %epi_st_j1_9, label %epi_sk_j1_9\nepi_st_j1_9:\n  %st_r1_j1_9 = add i32 %st_r0_j1, 9\n  %st_off_j1_9 = add i32 %st_r1_j1_9, %sbase_el\n  %st_b_j1_9 = shl i32 %st_off_j1_9, 2\n  %st_ptr_j1_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_9\n  %st_v_j1_9 = load float, ptr addrspace(3) %st_ptr_j1_9, align 4\n  %sr64_j1_9 = zext i32 %sr_j1_9 to i64\n  %yrow_j1_9 = add i64 %tokrows_j1, %sr64_j1_9\n  %yptr_j1_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_9\n  store float %st_v_j1_9, ptr addrspace(1) %yptr_j1_9, align 4\n  br label %epi_sk_j1_9\nepi_sk_j1_9:\n  %sr_j1_10 = add i32 %rstart_j1, 10\n  %srok_j1_10 = icmp slt i32 %sr_j1_10, %m\n  br i1 %srok_j1_10, label %epi_st_j1_10, label %epi_sk_j1_10\nepi_st_j1_10:\n  %st_r1_j1_10 = add i32 %st_r0_j1, 10\n  %st_off_j1_10 = add i32 %st_r1_j1_10, %sbase_el\n  %st_b_j1_10 = shl i32 %st_off_j1_10, 2\n  %st_ptr_j1_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_10\n  %st_v_j1_10 = load float, ptr addrspace(3) %st_ptr_j1_10, align 4\n  %sr64_j1_10 = zext i32 %sr_j1_10 to i64\n  %yrow_j1_10 = add i64 %tokrows_j1, %sr64_j1_10\n  %yptr_j1_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_10\n  store float %st_v_j1_10, ptr addrspace(1) %yptr_j1_10, align 4\n  br label %epi_sk_j1_10\nepi_sk_j1_10:\n  %sr_j1_11 = add i32 %rstart_j1, 11\n  %srok_j1_11 = icmp slt i32 %sr_j1_11, %m\n  br i1 %srok_j1_11, label %epi_st_j1_11, label %epi_sk_j1_11\nepi_st_j1_11:\n  %st_r1_j1_11 = add i32 %st_r0_j1, 11\n  %st_off_j1_11 = add i32 %st_r1_j1_11, %sbase_el\n  %st_b_j1_11 = shl i32 %st_off_j1_11, 2\n  %st_ptr_j1_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_11\n  %st_v_j1_11 = load float, ptr addrspace(3) %st_ptr_j1_11, align 4\n  %sr64_j1_11 = zext i32 %sr_j1_11 to i64\n  %yrow_j1_11 = add i64 %tokrows_j1, %sr64_j1_11\n  %yptr_j1_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_11\n  store float %st_v_j1_11, ptr addrspace(1) %yptr_j1_11, align 4\n  br label %epi_sk_j1_11\nepi_sk_j1_11:\n  %sr_j1_12 = add i32 %rstart_j1, 12\n  %srok_j1_12 = icmp slt i32 %sr_j1_12, %m\n  br i1 %srok_j1_12, label %epi_st_j1_12, label %epi_sk_j1_12\nepi_st_j1_12:\n  %st_r1_j1_12 = add i32 %st_r0_j1, 12\n  %st_off_j1_12 = add i32 %st_r1_j1_12, %sbase_el\n  %st_b_j1_12 = shl i32 %st_off_j1_12, 2\n  %st_ptr_j1_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_12\n  %st_v_j1_12 = load float, ptr addrspace(3) %st_ptr_j1_12, align 4\n  %sr64_j1_12 = zext i32 %sr_j1_12 to i64\n  %yrow_j1_12 = add i64 %tokrows_j1, %sr64_j1_12\n  %yptr_j1_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_12\n  store float %st_v_j1_12, ptr addrspace(1) %yptr_j1_12, align 4\n  br label %epi_sk_j1_12\nepi_sk_j1_12:\n  %sr_j1_13 = add i32 %rstart_j1, 13\n  %srok_j1_13 = icmp slt i32 %sr_j1_13, %m\n  br i1 %srok_j1_13, label %epi_st_j1_13, label %epi_sk_j1_13\nepi_st_j1_13:\n  %st_r1_j1_13 = add i32 %st_r0_j1, 13\n  %st_off_j1_13 = add i32 %st_r1_j1_13, %sbase_el\n  %st_b_j1_13 = shl i32 %st_off_j1_13, 2\n  %st_ptr_j1_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_13\n  %st_v_j1_13 = load float, ptr addrspace(3) %st_ptr_j1_13, align 4\n  %sr64_j1_13 = zext i32 %sr_j1_13 to i64\n  %yrow_j1_13 = add i64 %tokrows_j1, %sr64_j1_13\n  %yptr_j1_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_13\n  store float %st_v_j1_13, ptr addrspace(1) %yptr_j1_13, align 4\n  br label %epi_sk_j1_13\nepi_sk_j1_13:\n  %sr_j1_14 = add i32 %rstart_j1, 14\n  %srok_j1_14 = icmp slt i32 %sr_j1_14, %m\n  br i1 %srok_j1_14, label %epi_st_j1_14, label %epi_sk_j1_14\nepi_st_j1_14:\n  %st_r1_j1_14 = add i32 %st_r0_j1, 14\n  %st_off_j1_14 = add i32 %st_r1_j1_14, %sbase_el\n  %st_b_j1_14 = shl i32 %st_off_j1_14, 2\n  %st_ptr_j1_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_14\n  %st_v_j1_14 = load float, ptr addrspace(3) %st_ptr_j1_14, align 4\n  %sr64_j1_14 = zext i32 %sr_j1_14 to i64\n  %yrow_j1_14 = add i64 %tokrows_j1, %sr64_j1_14\n  %yptr_j1_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_14\n  store float %st_v_j1_14, ptr addrspace(1) %yptr_j1_14, align 4\n  br label %epi_sk_j1_14\nepi_sk_j1_14:\n  %sr_j1_15 = add i32 %rstart_j1, 15\n  %srok_j1_15 = icmp slt i32 %sr_j1_15, %m\n  br i1 %srok_j1_15, label %epi_st_j1_15, label %epi_sk_j1_15\nepi_st_j1_15:\n  %st_r1_j1_15 = add i32 %st_r0_j1, 15\n  %st_off_j1_15 = add i32 %st_r1_j1_15, %sbase_el\n  %st_b_j1_15 = shl i32 %st_off_j1_15, 2\n  %st_ptr_j1_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_15\n  %st_v_j1_15 = load float, ptr addrspace(3) %st_ptr_j1_15, align 4\n  %sr64_j1_15 = zext i32 %sr_j1_15 to i64\n  %yrow_j1_15 = add i64 %tokrows_j1, %sr64_j1_15\n  %yptr_j1_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_15\n  store float %st_v_j1_15, ptr addrspace(1) %yptr_j1_15, align 4\n  br label %epi_sk_j1_15\nepi_sk_j1_15:\n  br label %epi_j1_done\nepi_j1_done:\n  call void @llvm.amdgcn.wave.barrier()\n  %wi_2_0_0 = add i32 %sl32b, %sbase\n  %wi2_2_0_0 = add i32 %wi_2_0_0, 0\n  %wodd_2_0_0 = shl i32 %odd, 2\n  %wi3_2_0_0 = add i32 %wi2_2_0_0, %wodd_2_0_0\n  %wptr_2_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_0\n  %wval_2_0_0 = extractelement <8 x float> %eacc_u0_2, i32 0\n  store float %wval_2_0_0, ptr addrspace(3) %wptr_2_0_0, align 4\n  %wi_2_1_0 = add i32 %sl32b, %sbase\n  %wi2_2_1_0 = add i32 %wi_2_1_0, 64\n  %wodd_2_1_0 = shl i32 %odd, 2\n  %wi3_2_1_0 = add i32 %wi2_2_1_0, %wodd_2_1_0\n  %wptr_2_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_0\n  %wval_2_1_0 = extractelement <8 x float> %eacc_u1_2, i32 0\n  store float %wval_2_1_0, ptr addrspace(3) %wptr_2_1_0, align 4\n  %wi_2_0_1 = add i32 %sl32b, %sbase\n  %wi2_2_0_1 = add i32 %wi_2_0_1, 8\n  %wodd_2_0_1 = shl i32 %odd, 2\n  %wi3_2_0_1 = add i32 %wi2_2_0_1, %wodd_2_0_1\n  %wptr_2_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_1\n  %wval_2_0_1 = extractelement <8 x float> %eacc_u0_2, i32 1\n  store float %wval_2_0_1, ptr addrspace(3) %wptr_2_0_1, align 4\n  %wi_2_1_1 = add i32 %sl32b, %sbase\n  %wi2_2_1_1 = add i32 %wi_2_1_1, 72\n  %wodd_2_1_1 = shl i32 %odd, 2\n  %wi3_2_1_1 = add i32 %wi2_2_1_1, %wodd_2_1_1\n  %wptr_2_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_1\n  %wval_2_1_1 = extractelement <8 x float> %eacc_u1_2, i32 1\n  store float %wval_2_1_1, ptr addrspace(3) %wptr_2_1_1, align 4\n  %wi_2_0_2 = add i32 %sl32b, %sbase\n  %wi2_2_0_2 = add i32 %wi_2_0_2, 16\n  %wodd_2_0_2 = shl i32 %odd, 2\n  %wi3_2_0_2 = add i32 %wi2_2_0_2, %wodd_2_0_2\n  %wptr_2_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_2\n  %wval_2_0_2 = extractelement <8 x float> %eacc_u0_2, i32 2\n  store float %wval_2_0_2, ptr addrspace(3) %wptr_2_0_2, align 4\n  %wi_2_1_2 = add i32 %sl32b, %sbase\n  %wi2_2_1_2 = add i32 %wi_2_1_2, 80\n  %wodd_2_1_2 = shl i32 %odd, 2\n  %wi3_2_1_2 = add i32 %wi2_2_1_2, %wodd_2_1_2\n  %wptr_2_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_2\n  %wval_2_1_2 = extractelement <8 x float> %eacc_u1_2, i32 2\n  store float %wval_2_1_2, ptr addrspace(3) %wptr_2_1_2, align 4\n  %wi_2_0_3 = add i32 %sl32b, %sbase\n  %wi2_2_0_3 = add i32 %wi_2_0_3, 24\n  %wodd_2_0_3 = shl i32 %odd, 2\n  %wi3_2_0_3 = add i32 %wi2_2_0_3, %wodd_2_0_3\n  %wptr_2_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_3\n  %wval_2_0_3 = extractelement <8 x float> %eacc_u0_2, i32 3\n  store float %wval_2_0_3, ptr addrspace(3) %wptr_2_0_3, align 4\n  %wi_2_1_3 = add i32 %sl32b, %sbase\n  %wi2_2_1_3 = add i32 %wi_2_1_3, 88\n  %wodd_2_1_3 = shl i32 %odd, 2\n  %wi3_2_1_3 = add i32 %wi2_2_1_3, %wodd_2_1_3\n  %wptr_2_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_3\n  %wval_2_1_3 = extractelement <8 x float> %eacc_u1_2, i32 3\n  store float %wval_2_1_3, ptr addrspace(3) %wptr_2_1_3, align 4\n  %wi_2_0_4 = add i32 %sl32b, %sbase\n  %wi2_2_0_4 = add i32 %wi_2_0_4, 32\n  %wodd_2_0_4 = shl i32 %odd, 2\n  %wi3_2_0_4 = add i32 %wi2_2_0_4, %wodd_2_0_4\n  %wptr_2_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_4\n  %wval_2_0_4 = extractelement <8 x float> %eacc_u0_2, i32 4\n  store float %wval_2_0_4, ptr addrspace(3) %wptr_2_0_4, align 4\n  %wi_2_1_4 = add i32 %sl32b, %sbase\n  %wi2_2_1_4 = add i32 %wi_2_1_4, 96\n  %wodd_2_1_4 = shl i32 %odd, 2\n  %wi3_2_1_4 = add i32 %wi2_2_1_4, %wodd_2_1_4\n  %wptr_2_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_4\n  %wval_2_1_4 = extractelement <8 x float> %eacc_u1_2, i32 4\n  store float %wval_2_1_4, ptr addrspace(3) %wptr_2_1_4, align 4\n  %wi_2_0_5 = add i32 %sl32b, %sbase\n  %wi2_2_0_5 = add i32 %wi_2_0_5, 40\n  %wodd_2_0_5 = shl i32 %odd, 2\n  %wi3_2_0_5 = add i32 %wi2_2_0_5, %wodd_2_0_5\n  %wptr_2_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_5\n  %wval_2_0_5 = extractelement <8 x float> %eacc_u0_2, i32 5\n  store float %wval_2_0_5, ptr addrspace(3) %wptr_2_0_5, align 4\n  %wi_2_1_5 = add i32 %sl32b, %sbase\n  %wi2_2_1_5 = add i32 %wi_2_1_5, 104\n  %wodd_2_1_5 = shl i32 %odd, 2\n  %wi3_2_1_5 = add i32 %wi2_2_1_5, %wodd_2_1_5\n  %wptr_2_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_5\n  %wval_2_1_5 = extractelement <8 x float> %eacc_u1_2, i32 5\n  store float %wval_2_1_5, ptr addrspace(3) %wptr_2_1_5, align 4\n  %wi_2_0_6 = add i32 %sl32b, %sbase\n  %wi2_2_0_6 = add i32 %wi_2_0_6, 48\n  %wodd_2_0_6 = shl i32 %odd, 2\n  %wi3_2_0_6 = add i32 %wi2_2_0_6, %wodd_2_0_6\n  %wptr_2_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_6\n  %wval_2_0_6 = extractelement <8 x float> %eacc_u0_2, i32 6\n  store float %wval_2_0_6, ptr addrspace(3) %wptr_2_0_6, align 4\n  %wi_2_1_6 = add i32 %sl32b, %sbase\n  %wi2_2_1_6 = add i32 %wi_2_1_6, 112\n  %wodd_2_1_6 = shl i32 %odd, 2\n  %wi3_2_1_6 = add i32 %wi2_2_1_6, %wodd_2_1_6\n  %wptr_2_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_6\n  %wval_2_1_6 = extractelement <8 x float> %eacc_u1_2, i32 6\n  store float %wval_2_1_6, ptr addrspace(3) %wptr_2_1_6, align 4\n  %wi_2_0_7 = add i32 %sl32b, %sbase\n  %wi2_2_0_7 = add i32 %wi_2_0_7, 56\n  %wodd_2_0_7 = shl i32 %odd, 2\n  %wi3_2_0_7 = add i32 %wi2_2_0_7, %wodd_2_0_7\n  %wptr_2_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_7\n  %wval_2_0_7 = extractelement <8 x float> %eacc_u0_2, i32 7\n  store float %wval_2_0_7, ptr addrspace(3) %wptr_2_0_7, align 4\n  %wi_2_1_7 = add i32 %sl32b, %sbase\n  %wi2_2_1_7 = add i32 %wi_2_1_7, 120\n  %wodd_2_1_7 = shl i32 %odd, 2\n  %wi3_2_1_7 = add i32 %wi2_2_1_7, %wodd_2_1_7\n  %wptr_2_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_7\n  %wval_2_1_7 = extractelement <8 x float> %eacc_u1_2, i32 7\n  store float %wval_2_1_7, ptr addrspace(3) %wptr_2_1_7, align 4\n  call void @llvm.amdgcn.wave.barrier()\n  %jt0_j2 = add i32 %etbase, 32\n  %tok_j2 = add i32 %jt0_j2, %tokl\n  %tokok_j2 = icmp slt i32 %tok_j2, %n\n  %rstart_j2 = add i32 %erbase, %rowhalf16\n  %rend_j2 = add i32 %rstart_j2, 16\n  %rowok_j2 = icmp sle i32 %rend_j2, %m\n  %fast_j2 = and i1 %tokok_j2, %rowok_j2\n  %fast2_j2 = and i1 %fast_j2, %m_al\n  br i1 %fast2_j2, label %epi_fast_j2, label %epi_slow_j2\nepi_fast_j2:\n  %tok64_j2 = zext i32 %tok_j2 to i64\n  %tokrow_j2 = mul i64 %tok64_j2, %m64\n  %r64_j2 = zext i32 %rstart_j2 to i64\n  %ybase_j2 = add i64 %tokrow_j2, %r64_j2\n  %yptr0_j2 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j2\n  %tokl32_j2 = mul i32 %tokl, 32\n  %rhl_j2 = shl i32 %rowhalf, 4\n  %sidx_j2 = add i32 %tokl32_j2, %rhl_j2\n  %sidxb_j2 = shl i32 %sidx_j2, 2\n  %sptr0i_j2 = add i32 %sbase, %sidxb_j2\n  %sb_j2_0 = add i32 %sptr0i_j2, 0\n  %sp_j2_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_0\n  %sv_j2_0 = load <4 x float>, ptr addrspace(3) %sp_j2_0, align 16\n  %yp_j2_0 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 0\n  store <4 x float> %sv_j2_0, ptr addrspace(1) %yp_j2_0, align 16\n  %sb_j2_1 = add i32 %sptr0i_j2, 16\n  %sp_j2_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_1\n  %sv_j2_1 = load <4 x float>, ptr addrspace(3) %sp_j2_1, align 16\n  %yp_j2_1 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 4\n  store <4 x float> %sv_j2_1, ptr addrspace(1) %yp_j2_1, align 16\n  %sb_j2_2 = add i32 %sptr0i_j2, 32\n  %sp_j2_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_2\n  %sv_j2_2 = load <4 x float>, ptr addrspace(3) %sp_j2_2, align 16\n  %yp_j2_2 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 8\n  store <4 x float> %sv_j2_2, ptr addrspace(1) %yp_j2_2, align 16\n  %sb_j2_3 = add i32 %sptr0i_j2, 48\n  %sp_j2_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_3\n  %sv_j2_3 = load <4 x float>, ptr addrspace(3) %sp_j2_3, align 16\n  %yp_j2_3 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 12\n  store <4 x float> %sv_j2_3, ptr addrspace(1) %yp_j2_3, align 16\n  br label %epi_j2_done\nepi_slow_j2:\n  br i1 %tokok_j2, label %epi_slow_chk_j2, label %epi_j2_done\nepi_slow_chk_j2:\n  %tok64s_j2 = zext i32 %tok_j2 to i64\n  %tokrows_j2 = mul i64 %tok64s_j2, %m64\n  %st_t_j2 = mul i32 %tokl, 32\n  %st_rh_j2 = shl i32 %rowhalf, 4\n  %st_r0_j2 = add i32 %st_t_j2, %st_rh_j2\n  %sr_j2_0 = add i32 %rstart_j2, 0\n  %srok_j2_0 = icmp slt i32 %sr_j2_0, %m\n  br i1 %srok_j2_0, label %epi_st_j2_0, label %epi_sk_j2_0\nepi_st_j2_0:\n  %st_r1_j2_0 = add i32 %st_r0_j2, 0\n  %st_off_j2_0 = add i32 %st_r1_j2_0, %sbase_el\n  %st_b_j2_0 = shl i32 %st_off_j2_0, 2\n  %st_ptr_j2_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_0\n  %st_v_j2_0 = load float, ptr addrspace(3) %st_ptr_j2_0, align 4\n  %sr64_j2_0 = zext i32 %sr_j2_0 to i64\n  %yrow_j2_0 = add i64 %tokrows_j2, %sr64_j2_0\n  %yptr_j2_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_0\n  store float %st_v_j2_0, ptr addrspace(1) %yptr_j2_0, align 4\n  br label %epi_sk_j2_0\nepi_sk_j2_0:\n  %sr_j2_1 = add i32 %rstart_j2, 1\n  %srok_j2_1 = icmp slt i32 %sr_j2_1, %m\n  br i1 %srok_j2_1, label %epi_st_j2_1, label %epi_sk_j2_1\nepi_st_j2_1:\n  %st_r1_j2_1 = add i32 %st_r0_j2, 1\n  %st_off_j2_1 = add i32 %st_r1_j2_1, %sbase_el\n  %st_b_j2_1 = shl i32 %st_off_j2_1, 2\n  %st_ptr_j2_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_1\n  %st_v_j2_1 = load float, ptr addrspace(3) %st_ptr_j2_1, align 4\n  %sr64_j2_1 = zext i32 %sr_j2_1 to i64\n  %yrow_j2_1 = add i64 %tokrows_j2, %sr64_j2_1\n  %yptr_j2_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_1\n  store float %st_v_j2_1, ptr addrspace(1) %yptr_j2_1, align 4\n  br label %epi_sk_j2_1\nepi_sk_j2_1:\n  %sr_j2_2 = add i32 %rstart_j2, 2\n  %srok_j2_2 = icmp slt i32 %sr_j2_2, %m\n  br i1 %srok_j2_2, label %epi_st_j2_2, label %epi_sk_j2_2\nepi_st_j2_2:\n  %st_r1_j2_2 = add i32 %st_r0_j2, 2\n  %st_off_j2_2 = add i32 %st_r1_j2_2, %sbase_el\n  %st_b_j2_2 = shl i32 %st_off_j2_2, 2\n  %st_ptr_j2_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_2\n  %st_v_j2_2 = load float, ptr addrspace(3) %st_ptr_j2_2, align 4\n  %sr64_j2_2 = zext i32 %sr_j2_2 to i64\n  %yrow_j2_2 = add i64 %tokrows_j2, %sr64_j2_2\n  %yptr_j2_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_2\n  store float %st_v_j2_2, ptr addrspace(1) %yptr_j2_2, align 4\n  br label %epi_sk_j2_2\nepi_sk_j2_2:\n  %sr_j2_3 = add i32 %rstart_j2, 3\n  %srok_j2_3 = icmp slt i32 %sr_j2_3, %m\n  br i1 %srok_j2_3, label %epi_st_j2_3, label %epi_sk_j2_3\nepi_st_j2_3:\n  %st_r1_j2_3 = add i32 %st_r0_j2, 3\n  %st_off_j2_3 = add i32 %st_r1_j2_3, %sbase_el\n  %st_b_j2_3 = shl i32 %st_off_j2_3, 2\n  %st_ptr_j2_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_3\n  %st_v_j2_3 = load float, ptr addrspace(3) %st_ptr_j2_3, align 4\n  %sr64_j2_3 = zext i32 %sr_j2_3 to i64\n  %yrow_j2_3 = add i64 %tokrows_j2, %sr64_j2_3\n  %yptr_j2_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_3\n  store float %st_v_j2_3, ptr addrspace(1) %yptr_j2_3, align 4\n  br label %epi_sk_j2_3\nepi_sk_j2_3:\n  %sr_j2_4 = add i32 %rstart_j2, 4\n  %srok_j2_4 = icmp slt i32 %sr_j2_4, %m\n  br i1 %srok_j2_4, label %epi_st_j2_4, label %epi_sk_j2_4\nepi_st_j2_4:\n  %st_r1_j2_4 = add i32 %st_r0_j2, 4\n  %st_off_j2_4 = add i32 %st_r1_j2_4, %sbase_el\n  %st_b_j2_4 = shl i32 %st_off_j2_4, 2\n  %st_ptr_j2_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_4\n  %st_v_j2_4 = load float, ptr addrspace(3) %st_ptr_j2_4, align 4\n  %sr64_j2_4 = zext i32 %sr_j2_4 to i64\n  %yrow_j2_4 = add i64 %tokrows_j2, %sr64_j2_4\n  %yptr_j2_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_4\n  store float %st_v_j2_4, ptr addrspace(1) %yptr_j2_4, align 4\n  br label %epi_sk_j2_4\nepi_sk_j2_4:\n  %sr_j2_5 = add i32 %rstart_j2, 5\n  %srok_j2_5 = icmp slt i32 %sr_j2_5, %m\n  br i1 %srok_j2_5, label %epi_st_j2_5, label %epi_sk_j2_5\nepi_st_j2_5:\n  %st_r1_j2_5 = add i32 %st_r0_j2, 5\n  %st_off_j2_5 = add i32 %st_r1_j2_5, %sbase_el\n  %st_b_j2_5 = shl i32 %st_off_j2_5, 2\n  %st_ptr_j2_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_5\n  %st_v_j2_5 = load float, ptr addrspace(3) %st_ptr_j2_5, align 4\n  %sr64_j2_5 = zext i32 %sr_j2_5 to i64\n  %yrow_j2_5 = add i64 %tokrows_j2, %sr64_j2_5\n  %yptr_j2_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_5\n  store float %st_v_j2_5, ptr addrspace(1) %yptr_j2_5, align 4\n  br label %epi_sk_j2_5\nepi_sk_j2_5:\n  %sr_j2_6 = add i32 %rstart_j2, 6\n  %srok_j2_6 = icmp slt i32 %sr_j2_6, %m\n  br i1 %srok_j2_6, label %epi_st_j2_6, label %epi_sk_j2_6\nepi_st_j2_6:\n  %st_r1_j2_6 = add i32 %st_r0_j2, 6\n  %st_off_j2_6 = add i32 %st_r1_j2_6, %sbase_el\n  %st_b_j2_6 = shl i32 %st_off_j2_6, 2\n  %st_ptr_j2_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_6\n  %st_v_j2_6 = load float, ptr addrspace(3) %st_ptr_j2_6, align 4\n  %sr64_j2_6 = zext i32 %sr_j2_6 to i64\n  %yrow_j2_6 = add i64 %tokrows_j2, %sr64_j2_6\n  %yptr_j2_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_6\n  store float %st_v_j2_6, ptr addrspace(1) %yptr_j2_6, align 4\n  br label %epi_sk_j2_6\nepi_sk_j2_6:\n  %sr_j2_7 = add i32 %rstart_j2, 7\n  %srok_j2_7 = icmp slt i32 %sr_j2_7, %m\n  br i1 %srok_j2_7, label %epi_st_j2_7, label %epi_sk_j2_7\nepi_st_j2_7:\n  %st_r1_j2_7 = add i32 %st_r0_j2, 7\n  %st_off_j2_7 = add i32 %st_r1_j2_7, %sbase_el\n  %st_b_j2_7 = shl i32 %st_off_j2_7, 2\n  %st_ptr_j2_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_7\n  %st_v_j2_7 = load float, ptr addrspace(3) %st_ptr_j2_7, align 4\n  %sr64_j2_7 = zext i32 %sr_j2_7 to i64\n  %yrow_j2_7 = add i64 %tokrows_j2, %sr64_j2_7\n  %yptr_j2_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_7\n  store float %st_v_j2_7, ptr addrspace(1) %yptr_j2_7, align 4\n  br label %epi_sk_j2_7\nepi_sk_j2_7:\n  %sr_j2_8 = add i32 %rstart_j2, 8\n  %srok_j2_8 = icmp slt i32 %sr_j2_8, %m\n  br i1 %srok_j2_8, label %epi_st_j2_8, label %epi_sk_j2_8\nepi_st_j2_8:\n  %st_r1_j2_8 = add i32 %st_r0_j2, 8\n  %st_off_j2_8 = add i32 %st_r1_j2_8, %sbase_el\n  %st_b_j2_8 = shl i32 %st_off_j2_8, 2\n  %st_ptr_j2_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_8\n  %st_v_j2_8 = load float, ptr addrspace(3) %st_ptr_j2_8, align 4\n  %sr64_j2_8 = zext i32 %sr_j2_8 to i64\n  %yrow_j2_8 = add i64 %tokrows_j2, %sr64_j2_8\n  %yptr_j2_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_8\n  store float %st_v_j2_8, ptr addrspace(1) %yptr_j2_8, align 4\n  br label %epi_sk_j2_8\nepi_sk_j2_8:\n  %sr_j2_9 = add i32 %rstart_j2, 9\n  %srok_j2_9 = icmp slt i32 %sr_j2_9, %m\n  br i1 %srok_j2_9, label %epi_st_j2_9, label %epi_sk_j2_9\nepi_st_j2_9:\n  %st_r1_j2_9 = add i32 %st_r0_j2, 9\n  %st_off_j2_9 = add i32 %st_r1_j2_9, %sbase_el\n  %st_b_j2_9 = shl i32 %st_off_j2_9, 2\n  %st_ptr_j2_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_9\n  %st_v_j2_9 = load float, ptr addrspace(3) %st_ptr_j2_9, align 4\n  %sr64_j2_9 = zext i32 %sr_j2_9 to i64\n  %yrow_j2_9 = add i64 %tokrows_j2, %sr64_j2_9\n  %yptr_j2_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_9\n  store float %st_v_j2_9, ptr addrspace(1) %yptr_j2_9, align 4\n  br label %epi_sk_j2_9\nepi_sk_j2_9:\n  %sr_j2_10 = add i32 %rstart_j2, 10\n  %srok_j2_10 = icmp slt i32 %sr_j2_10, %m\n  br i1 %srok_j2_10, label %epi_st_j2_10, label %epi_sk_j2_10\nepi_st_j2_10:\n  %st_r1_j2_10 = add i32 %st_r0_j2, 10\n  %st_off_j2_10 = add i32 %st_r1_j2_10, %sbase_el\n  %st_b_j2_10 = shl i32 %st_off_j2_10, 2\n  %st_ptr_j2_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_10\n  %st_v_j2_10 = load float, ptr addrspace(3) %st_ptr_j2_10, align 4\n  %sr64_j2_10 = zext i32 %sr_j2_10 to i64\n  %yrow_j2_10 = add i64 %tokrows_j2, %sr64_j2_10\n  %yptr_j2_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_10\n  store float %st_v_j2_10, ptr addrspace(1) %yptr_j2_10, align 4\n  br label %epi_sk_j2_10\nepi_sk_j2_10:\n  %sr_j2_11 = add i32 %rstart_j2, 11\n  %srok_j2_11 = icmp slt i32 %sr_j2_11, %m\n  br i1 %srok_j2_11, label %epi_st_j2_11, label %epi_sk_j2_11\nepi_st_j2_11:\n  %st_r1_j2_11 = add i32 %st_r0_j2, 11\n  %st_off_j2_11 = add i32 %st_r1_j2_11, %sbase_el\n  %st_b_j2_11 = shl i32 %st_off_j2_11, 2\n  %st_ptr_j2_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_11\n  %st_v_j2_11 = load float, ptr addrspace(3) %st_ptr_j2_11, align 4\n  %sr64_j2_11 = zext i32 %sr_j2_11 to i64\n  %yrow_j2_11 = add i64 %tokrows_j2, %sr64_j2_11\n  %yptr_j2_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_11\n  store float %st_v_j2_11, ptr addrspace(1) %yptr_j2_11, align 4\n  br label %epi_sk_j2_11\nepi_sk_j2_11:\n  %sr_j2_12 = add i32 %rstart_j2, 12\n  %srok_j2_12 = icmp slt i32 %sr_j2_12, %m\n  br i1 %srok_j2_12, label %epi_st_j2_12, label %epi_sk_j2_12\nepi_st_j2_12:\n  %st_r1_j2_12 = add i32 %st_r0_j2, 12\n  %st_off_j2_12 = add i32 %st_r1_j2_12, %sbase_el\n  %st_b_j2_12 = shl i32 %st_off_j2_12, 2\n  %st_ptr_j2_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_12\n  %st_v_j2_12 = load float, ptr addrspace(3) %st_ptr_j2_12, align 4\n  %sr64_j2_12 = zext i32 %sr_j2_12 to i64\n  %yrow_j2_12 = add i64 %tokrows_j2, %sr64_j2_12\n  %yptr_j2_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_12\n  store float %st_v_j2_12, ptr addrspace(1) %yptr_j2_12, align 4\n  br label %epi_sk_j2_12\nepi_sk_j2_12:\n  %sr_j2_13 = add i32 %rstart_j2, 13\n  %srok_j2_13 = icmp slt i32 %sr_j2_13, %m\n  br i1 %srok_j2_13, label %epi_st_j2_13, label %epi_sk_j2_13\nepi_st_j2_13:\n  %st_r1_j2_13 = add i32 %st_r0_j2, 13\n  %st_off_j2_13 = add i32 %st_r1_j2_13, %sbase_el\n  %st_b_j2_13 = shl i32 %st_off_j2_13, 2\n  %st_ptr_j2_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_13\n  %st_v_j2_13 = load float, ptr addrspace(3) %st_ptr_j2_13, align 4\n  %sr64_j2_13 = zext i32 %sr_j2_13 to i64\n  %yrow_j2_13 = add i64 %tokrows_j2, %sr64_j2_13\n  %yptr_j2_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_13\n  store float %st_v_j2_13, ptr addrspace(1) %yptr_j2_13, align 4\n  br label %epi_sk_j2_13\nepi_sk_j2_13:\n  %sr_j2_14 = add i32 %rstart_j2, 14\n  %srok_j2_14 = icmp slt i32 %sr_j2_14, %m\n  br i1 %srok_j2_14, label %epi_st_j2_14, label %epi_sk_j2_14\nepi_st_j2_14:\n  %st_r1_j2_14 = add i32 %st_r0_j2, 14\n  %st_off_j2_14 = add i32 %st_r1_j2_14, %sbase_el\n  %st_b_j2_14 = shl i32 %st_off_j2_14, 2\n  %st_ptr_j2_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_14\n  %st_v_j2_14 = load float, ptr addrspace(3) %st_ptr_j2_14, align 4\n  %sr64_j2_14 = zext i32 %sr_j2_14 to i64\n  %yrow_j2_14 = add i64 %tokrows_j2, %sr64_j2_14\n  %yptr_j2_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_14\n  store float %st_v_j2_14, ptr addrspace(1) %yptr_j2_14, align 4\n  br label %epi_sk_j2_14\nepi_sk_j2_14:\n  %sr_j2_15 = add i32 %rstart_j2, 15\n  %srok_j2_15 = icmp slt i32 %sr_j2_15, %m\n  br i1 %srok_j2_15, label %epi_st_j2_15, label %epi_sk_j2_15\nepi_st_j2_15:\n  %st_r1_j2_15 = add i32 %st_r0_j2, 15\n  %st_off_j2_15 = add i32 %st_r1_j2_15, %sbase_el\n  %st_b_j2_15 = shl i32 %st_off_j2_15, 2\n  %st_ptr_j2_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_15\n  %st_v_j2_15 = load float, ptr addrspace(3) %st_ptr_j2_15, align 4\n  %sr64_j2_15 = zext i32 %sr_j2_15 to i64\n  %yrow_j2_15 = add i64 %tokrows_j2, %sr64_j2_15\n  %yptr_j2_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_15\n  store float %st_v_j2_15, ptr addrspace(1) %yptr_j2_15, align 4\n  br label %epi_sk_j2_15\nepi_sk_j2_15:\n  br label %epi_j2_done\nepi_j2_done:\n  call void @llvm.amdgcn.wave.barrier()\n  %wi_3_0_0 = add i32 %sl32b, %sbase\n  %wi2_3_0_0 = add i32 %wi_3_0_0, 0\n  %wodd_3_0_0 = shl i32 %odd, 2\n  %wi3_3_0_0 = add i32 %wi2_3_0_0, %wodd_3_0_0\n  %wptr_3_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_0\n  %wval_3_0_0 = extractelement <8 x float> %eacc_u0_3, i32 0\n  store float %wval_3_0_0, ptr addrspace(3) %wptr_3_0_0, align 4\n  %wi_3_1_0 = add i32 %sl32b, %sbase\n  %wi2_3_1_0 = add i32 %wi_3_1_0, 64\n  %wodd_3_1_0 = shl i32 %odd, 2\n  %wi3_3_1_0 = add i32 %wi2_3_1_0, %wodd_3_1_0\n  %wptr_3_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_0\n  %wval_3_1_0 = extractelement <8 x float> %eacc_u1_3, i32 0\n  store float %wval_3_1_0, ptr addrspace(3) %wptr_3_1_0, align 4\n  %wi_3_0_1 = add i32 %sl32b, %sbase\n  %wi2_3_0_1 = add i32 %wi_3_0_1, 8\n  %wodd_3_0_1 = shl i32 %odd, 2\n  %wi3_3_0_1 = add i32 %wi2_3_0_1, %wodd_3_0_1\n  %wptr_3_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_1\n  %wval_3_0_1 = extractelement <8 x float> %eacc_u0_3, i32 1\n  store float %wval_3_0_1, ptr addrspace(3) %wptr_3_0_1, align 4\n  %wi_3_1_1 = add i32 %sl32b, %sbase\n  %wi2_3_1_1 = add i32 %wi_3_1_1, 72\n  %wodd_3_1_1 = shl i32 %odd, 2\n  %wi3_3_1_1 = add i32 %wi2_3_1_1, %wodd_3_1_1\n  %wptr_3_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_1\n  %wval_3_1_1 = extractelement <8 x float> %eacc_u1_3, i32 1\n  store float %wval_3_1_1, ptr addrspace(3) %wptr_3_1_1, align 4\n  %wi_3_0_2 = add i32 %sl32b, %sbase\n  %wi2_3_0_2 = add i32 %wi_3_0_2, 16\n  %wodd_3_0_2 = shl i32 %odd, 2\n  %wi3_3_0_2 = add i32 %wi2_3_0_2, %wodd_3_0_2\n  %wptr_3_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_2\n  %wval_3_0_2 = extractelement <8 x float> %eacc_u0_3, i32 2\n  store float %wval_3_0_2, ptr addrspace(3) %wptr_3_0_2, align 4\n  %wi_3_1_2 = add i32 %sl32b, %sbase\n  %wi2_3_1_2 = add i32 %wi_3_1_2, 80\n  %wodd_3_1_2 = shl i32 %odd, 2\n  %wi3_3_1_2 = add i32 %wi2_3_1_2, %wodd_3_1_2\n  %wptr_3_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_2\n  %wval_3_1_2 = extractelement <8 x float> %eacc_u1_3, i32 2\n  store float %wval_3_1_2, ptr addrspace(3) %wptr_3_1_2, align 4\n  %wi_3_0_3 = add i32 %sl32b, %sbase\n  %wi2_3_0_3 = add i32 %wi_3_0_3, 24\n  %wodd_3_0_3 = shl i32 %odd, 2\n  %wi3_3_0_3 = add i32 %wi2_3_0_3, %wodd_3_0_3\n  %wptr_3_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_3\n  %wval_3_0_3 = extractelement <8 x float> %eacc_u0_3, i32 3\n  store float %wval_3_0_3, ptr addrspace(3) %wptr_3_0_3, align 4\n  %wi_3_1_3 = add i32 %sl32b, %sbase\n  %wi2_3_1_3 = add i32 %wi_3_1_3, 88\n  %wodd_3_1_3 = shl i32 %odd, 2\n  %wi3_3_1_3 = add i32 %wi2_3_1_3, %wodd_3_1_3\n  %wptr_3_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_3\n  %wval_3_1_3 = extractelement <8 x float> %eacc_u1_3, i32 3\n  store float %wval_3_1_3, ptr addrspace(3) %wptr_3_1_3, align 4\n  %wi_3_0_4 = add i32 %sl32b, %sbase\n  %wi2_3_0_4 = add i32 %wi_3_0_4, 32\n  %wodd_3_0_4 = shl i32 %odd, 2\n  %wi3_3_0_4 = add i32 %wi2_3_0_4, %wodd_3_0_4\n  %wptr_3_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_4\n  %wval_3_0_4 = extractelement <8 x float> %eacc_u0_3, i32 4\n  store float %wval_3_0_4, ptr addrspace(3) %wptr_3_0_4, align 4\n  %wi_3_1_4 = add i32 %sl32b, %sbase\n  %wi2_3_1_4 = add i32 %wi_3_1_4, 96\n  %wodd_3_1_4 = shl i32 %odd, 2\n  %wi3_3_1_4 = add i32 %wi2_3_1_4, %wodd_3_1_4\n  %wptr_3_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_4\n  %wval_3_1_4 = extractelement <8 x float> %eacc_u1_3, i32 4\n  store float %wval_3_1_4, ptr addrspace(3) %wptr_3_1_4, align 4\n  %wi_3_0_5 = add i32 %sl32b, %sbase\n  %wi2_3_0_5 = add i32 %wi_3_0_5, 40\n  %wodd_3_0_5 = shl i32 %odd, 2\n  %wi3_3_0_5 = add i32 %wi2_3_0_5, %wodd_3_0_5\n  %wptr_3_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_5\n  %wval_3_0_5 = extractelement <8 x float> %eacc_u0_3, i32 5\n  store float %wval_3_0_5, ptr addrspace(3) %wptr_3_0_5, align 4\n  %wi_3_1_5 = add i32 %sl32b, %sbase\n  %wi2_3_1_5 = add i32 %wi_3_1_5, 104\n  %wodd_3_1_5 = shl i32 %odd, 2\n  %wi3_3_1_5 = add i32 %wi2_3_1_5, %wodd_3_1_5\n  %wptr_3_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_5\n  %wval_3_1_5 = extractelement <8 x float> %eacc_u1_3, i32 5\n  store float %wval_3_1_5, ptr addrspace(3) %wptr_3_1_5, align 4\n  %wi_3_0_6 = add i32 %sl32b, %sbase\n  %wi2_3_0_6 = add i32 %wi_3_0_6, 48\n  %wodd_3_0_6 = shl i32 %odd, 2\n  %wi3_3_0_6 = add i32 %wi2_3_0_6, %wodd_3_0_6\n  %wptr_3_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_6\n  %wval_3_0_6 = extractelement <8 x float> %eacc_u0_3, i32 6\n  store float %wval_3_0_6, ptr addrspace(3) %wptr_3_0_6, align 4\n  %wi_3_1_6 = add i32 %sl32b, %sbase\n  %wi2_3_1_6 = add i32 %wi_3_1_6, 112\n  %wodd_3_1_6 = shl i32 %odd, 2\n  %wi3_3_1_6 = add i32 %wi2_3_1_6, %wodd_3_1_6\n  %wptr_3_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_6\n  %wval_3_1_6 = extractelement <8 x float> %eacc_u1_3, i32 6\n  store float %wval_3_1_6, ptr addrspace(3) %wptr_3_1_6, align 4\n  %wi_3_0_7 = add i32 %sl32b, %sbase\n  %wi2_3_0_7 = add i32 %wi_3_0_7, 56\n  %wodd_3_0_7 = shl i32 %odd, 2\n  %wi3_3_0_7 = add i32 %wi2_3_0_7, %wodd_3_0_7\n  %wptr_3_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_7\n  %wval_3_0_7 = extractelement <8 x float> %eacc_u0_3, i32 7\n  store float %wval_3_0_7, ptr addrspace(3) %wptr_3_0_7, align 4\n  %wi_3_1_7 = add i32 %sl32b, %sbase\n  %wi2_3_1_7 = add i32 %wi_3_1_7, 120\n  %wodd_3_1_7 = shl i32 %odd, 2\n  %wi3_3_1_7 = add i32 %wi2_3_1_7, %wodd_3_1_7\n  %wptr_3_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_7\n  %wval_3_1_7 = extractelement <8 x float> %eacc_u1_3, i32 7\n  store float %wval_3_1_7, ptr addrspace(3) %wptr_3_1_7, align 4\n  call void @llvm.amdgcn.wave.barrier()\n  %jt0_j3 = add i32 %etbase, 48\n  %tok_j3 = add i32 %jt0_j3, %tokl\n  %tokok_j3 = icmp slt i32 %tok_j3, %n\n  %rstart_j3 = add i32 %erbase, %rowhalf16\n  %rend_j3 = add i32 %rstart_j3, 16\n  %rowok_j3 = icmp sle i32 %rend_j3, %m\n  %fast_j3 = and i1 %tokok_j3, %rowok_j3\n  %fast2_j3 = and i1 %fast_j3, %m_al\n  br i1 %fast2_j3, label %epi_fast_j3, label %epi_slow_j3\nepi_fast_j3:\n  %tok64_j3 = zext i32 %tok_j3 to i64\n  %tokrow_j3 = mul i64 %tok64_j3, %m64\n  %r64_j3 = zext i32 %rstart_j3 to i64\n  %ybase_j3 = add i64 %tokrow_j3, %r64_j3\n  %yptr0_j3 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j3\n  %tokl32_j3 = mul i32 %tokl, 32\n  %rhl_j3 = shl i32 %rowhalf, 4\n  %sidx_j3 = add i32 %tokl32_j3, %rhl_j3\n  %sidxb_j3 = shl i32 %sidx_j3, 2\n  %sptr0i_j3 = add i32 %sbase, %sidxb_j3\n  %sb_j3_0 = add i32 %sptr0i_j3, 0\n  %sp_j3_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_0\n  %sv_j3_0 = load <4 x float>, ptr addrspace(3) %sp_j3_0, align 16\n  %yp_j3_0 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 0\n  store <4 x float> %sv_j3_0, ptr addrspace(1) %yp_j3_0, align 16\n  %sb_j3_1 = add i32 %sptr0i_j3, 16\n  %sp_j3_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_1\n  %sv_j3_1 = load <4 x float>, ptr addrspace(3) %sp_j3_1, align 16\n  %yp_j3_1 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 4\n  store <4 x float> %sv_j3_1, ptr addrspace(1) %yp_j3_1, align 16\n  %sb_j3_2 = add i32 %sptr0i_j3, 32\n  %sp_j3_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_2\n  %sv_j3_2 = load <4 x float>, ptr addrspace(3) %sp_j3_2, align 16\n  %yp_j3_2 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 8\n  store <4 x float> %sv_j3_2, ptr addrspace(1) %yp_j3_2, align 16\n  %sb_j3_3 = add i32 %sptr0i_j3, 48\n  %sp_j3_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_3\n  %sv_j3_3 = load <4 x float>, ptr addrspace(3) %sp_j3_3, align 16\n  %yp_j3_3 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 12\n  store <4 x float> %sv_j3_3, ptr addrspace(1) %yp_j3_3, align 16\n  br label %epi_j3_done\nepi_slow_j3:\n  br i1 %tokok_j3, label %epi_slow_chk_j3, label %epi_j3_done\nepi_slow_chk_j3:\n  %tok64s_j3 = zext i32 %tok_j3 to i64\n  %tokrows_j3 = mul i64 %tok64s_j3, %m64\n  %st_t_j3 = mul i32 %tokl, 32\n  %st_rh_j3 = shl i32 %rowhalf, 4\n  %st_r0_j3 = add i32 %st_t_j3, %st_rh_j3\n  %sr_j3_0 = add i32 %rstart_j3, 0\n  %srok_j3_0 = icmp slt i32 %sr_j3_0, %m\n  br i1 %srok_j3_0, label %epi_st_j3_0, label %epi_sk_j3_0\nepi_st_j3_0:\n  %st_r1_j3_0 = add i32 %st_r0_j3, 0\n  %st_off_j3_0 = add i32 %st_r1_j3_0, %sbase_el\n  %st_b_j3_0 = shl i32 %st_off_j3_0, 2\n  %st_ptr_j3_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_0\n  %st_v_j3_0 = load float, ptr addrspace(3) %st_ptr_j3_0, align 4\n  %sr64_j3_0 = zext i32 %sr_j3_0 to i64\n  %yrow_j3_0 = add i64 %tokrows_j3, %sr64_j3_0\n  %yptr_j3_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_0\n  store float %st_v_j3_0, ptr addrspace(1) %yptr_j3_0, align 4\n  br label %epi_sk_j3_0\nepi_sk_j3_0:\n  %sr_j3_1 = add i32 %rstart_j3, 1\n  %srok_j3_1 = icmp slt i32 %sr_j3_1, %m\n  br i1 %srok_j3_1, label %epi_st_j3_1, label %epi_sk_j3_1\nepi_st_j3_1:\n  %st_r1_j3_1 = add i32 %st_r0_j3, 1\n  %st_off_j3_1 = add i32 %st_r1_j3_1, %sbase_el\n  %st_b_j3_1 = shl i32 %st_off_j3_1, 2\n  %st_ptr_j3_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_1\n  %st_v_j3_1 = load float, ptr addrspace(3) %st_ptr_j3_1, align 4\n  %sr64_j3_1 = zext i32 %sr_j3_1 to i64\n  %yrow_j3_1 = add i64 %tokrows_j3, %sr64_j3_1\n  %yptr_j3_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_1\n  store float %st_v_j3_1, ptr addrspace(1) %yptr_j3_1, align 4\n  br label %epi_sk_j3_1\nepi_sk_j3_1:\n  %sr_j3_2 = add i32 %rstart_j3, 2\n  %srok_j3_2 = icmp slt i32 %sr_j3_2, %m\n  br i1 %srok_j3_2, label %epi_st_j3_2, label %epi_sk_j3_2\nepi_st_j3_2:\n  %st_r1_j3_2 = add i32 %st_r0_j3, 2\n  %st_off_j3_2 = add i32 %st_r1_j3_2, %sbase_el\n  %st_b_j3_2 = shl i32 %st_off_j3_2, 2\n  %st_ptr_j3_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_2\n  %st_v_j3_2 = load float, ptr addrspace(3) %st_ptr_j3_2, align 4\n  %sr64_j3_2 = zext i32 %sr_j3_2 to i64\n  %yrow_j3_2 = add i64 %tokrows_j3, %sr64_j3_2\n  %yptr_j3_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_2\n  store float %st_v_j3_2, ptr addrspace(1) %yptr_j3_2, align 4\n  br label %epi_sk_j3_2\nepi_sk_j3_2:\n  %sr_j3_3 = add i32 %rstart_j3, 3\n  %srok_j3_3 = icmp slt i32 %sr_j3_3, %m\n  br i1 %srok_j3_3, label %epi_st_j3_3, label %epi_sk_j3_3\nepi_st_j3_3:\n  %st_r1_j3_3 = add i32 %st_r0_j3, 3\n  %st_off_j3_3 = add i32 %st_r1_j3_3, %sbase_el\n  %st_b_j3_3 = shl i32 %st_off_j3_3, 2\n  %st_ptr_j3_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_3\n  %st_v_j3_3 = load float, ptr addrspace(3) %st_ptr_j3_3, align 4\n  %sr64_j3_3 = zext i32 %sr_j3_3 to i64\n  %yrow_j3_3 = add i64 %tokrows_j3, %sr64_j3_3\n  %yptr_j3_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_3\n  store float %st_v_j3_3, ptr addrspace(1) %yptr_j3_3, align 4\n  br label %epi_sk_j3_3\nepi_sk_j3_3:\n  %sr_j3_4 = add i32 %rstart_j3, 4\n  %srok_j3_4 = icmp slt i32 %sr_j3_4, %m\n  br i1 %srok_j3_4, label %epi_st_j3_4, label %epi_sk_j3_4\nepi_st_j3_4:\n  %st_r1_j3_4 = add i32 %st_r0_j3, 4\n  %st_off_j3_4 = add i32 %st_r1_j3_4, %sbase_el\n  %st_b_j3_4 = shl i32 %st_off_j3_4, 2\n  %st_ptr_j3_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_4\n  %st_v_j3_4 = load float, ptr addrspace(3) %st_ptr_j3_4, align 4\n  %sr64_j3_4 = zext i32 %sr_j3_4 to i64\n  %yrow_j3_4 = add i64 %tokrows_j3, %sr64_j3_4\n  %yptr_j3_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_4\n  store float %st_v_j3_4, ptr addrspace(1) %yptr_j3_4, align 4\n  br label %epi_sk_j3_4\nepi_sk_j3_4:\n  %sr_j3_5 = add i32 %rstart_j3, 5\n  %srok_j3_5 = icmp slt i32 %sr_j3_5, %m\n  br i1 %srok_j3_5, label %epi_st_j3_5, label %epi_sk_j3_5\nepi_st_j3_5:\n  %st_r1_j3_5 = add i32 %st_r0_j3, 5\n  %st_off_j3_5 = add i32 %st_r1_j3_5, %sbase_el\n  %st_b_j3_5 = shl i32 %st_off_j3_5, 2\n  %st_ptr_j3_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_5\n  %st_v_j3_5 = load float, ptr addrspace(3) %st_ptr_j3_5, align 4\n  %sr64_j3_5 = zext i32 %sr_j3_5 to i64\n  %yrow_j3_5 = add i64 %tokrows_j3, %sr64_j3_5\n  %yptr_j3_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_5\n  store float %st_v_j3_5, ptr addrspace(1) %yptr_j3_5, align 4\n  br label %epi_sk_j3_5\nepi_sk_j3_5:\n  %sr_j3_6 = add i32 %rstart_j3, 6\n  %srok_j3_6 = icmp slt i32 %sr_j3_6, %m\n  br i1 %srok_j3_6, label %epi_st_j3_6, label %epi_sk_j3_6\nepi_st_j3_6:\n  %st_r1_j3_6 = add i32 %st_r0_j3, 6\n  %st_off_j3_6 = add i32 %st_r1_j3_6, %sbase_el\n  %st_b_j3_6 = shl i32 %st_off_j3_6, 2\n  %st_ptr_j3_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_6\n  %st_v_j3_6 = load float, ptr addrspace(3) %st_ptr_j3_6, align 4\n  %sr64_j3_6 = zext i32 %sr_j3_6 to i64\n  %yrow_j3_6 = add i64 %tokrows_j3, %sr64_j3_6\n  %yptr_j3_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_6\n  store float %st_v_j3_6, ptr addrspace(1) %yptr_j3_6, align 4\n  br label %epi_sk_j3_6\nepi_sk_j3_6:\n  %sr_j3_7 = add i32 %rstart_j3, 7\n  %srok_j3_7 = icmp slt i32 %sr_j3_7, %m\n  br i1 %srok_j3_7, label %epi_st_j3_7, label %epi_sk_j3_7\nepi_st_j3_7:\n  %st_r1_j3_7 = add i32 %st_r0_j3, 7\n  %st_off_j3_7 = add i32 %st_r1_j3_7, %sbase_el\n  %st_b_j3_7 = shl i32 %st_off_j3_7, 2\n  %st_ptr_j3_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_7\n  %st_v_j3_7 = load float, ptr addrspace(3) %st_ptr_j3_7, align 4\n  %sr64_j3_7 = zext i32 %sr_j3_7 to i64\n  %yrow_j3_7 = add i64 %tokrows_j3, %sr64_j3_7\n  %yptr_j3_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_7\n  store float %st_v_j3_7, ptr addrspace(1) %yptr_j3_7, align 4\n  br label %epi_sk_j3_7\nepi_sk_j3_7:\n  %sr_j3_8 = add i32 %rstart_j3, 8\n  %srok_j3_8 = icmp slt i32 %sr_j3_8, %m\n  br i1 %srok_j3_8, label %epi_st_j3_8, label %epi_sk_j3_8\nepi_st_j3_8:\n  %st_r1_j3_8 = add i32 %st_r0_j3, 8\n  %st_off_j3_8 = add i32 %st_r1_j3_8, %sbase_el\n  %st_b_j3_8 = shl i32 %st_off_j3_8, 2\n  %st_ptr_j3_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_8\n  %st_v_j3_8 = load float, ptr addrspace(3) %st_ptr_j3_8, align 4\n  %sr64_j3_8 = zext i32 %sr_j3_8 to i64\n  %yrow_j3_8 = add i64 %tokrows_j3, %sr64_j3_8\n  %yptr_j3_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_8\n  store float %st_v_j3_8, ptr addrspace(1) %yptr_j3_8, align 4\n  br label %epi_sk_j3_8\nepi_sk_j3_8:\n  %sr_j3_9 = add i32 %rstart_j3, 9\n  %srok_j3_9 = icmp slt i32 %sr_j3_9, %m\n  br i1 %srok_j3_9, label %epi_st_j3_9, label %epi_sk_j3_9\nepi_st_j3_9:\n  %st_r1_j3_9 = add i32 %st_r0_j3, 9\n  %st_off_j3_9 = add i32 %st_r1_j3_9, %sbase_el\n  %st_b_j3_9 = shl i32 %st_off_j3_9, 2\n  %st_ptr_j3_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_9\n  %st_v_j3_9 = load float, ptr addrspace(3) %st_ptr_j3_9, align 4\n  %sr64_j3_9 = zext i32 %sr_j3_9 to i64\n  %yrow_j3_9 = add i64 %tokrows_j3, %sr64_j3_9\n  %yptr_j3_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_9\n  store float %st_v_j3_9, ptr addrspace(1) %yptr_j3_9, align 4\n  br label %epi_sk_j3_9\nepi_sk_j3_9:\n  %sr_j3_10 = add i32 %rstart_j3, 10\n  %srok_j3_10 = icmp slt i32 %sr_j3_10, %m\n  br i1 %srok_j3_10, label %epi_st_j3_10, label %epi_sk_j3_10\nepi_st_j3_10:\n  %st_r1_j3_10 = add i32 %st_r0_j3, 10\n  %st_off_j3_10 = add i32 %st_r1_j3_10, %sbase_el\n  %st_b_j3_10 = shl i32 %st_off_j3_10, 2\n  %st_ptr_j3_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_10\n  %st_v_j3_10 = load float, ptr addrspace(3) %st_ptr_j3_10, align 4\n  %sr64_j3_10 = zext i32 %sr_j3_10 to i64\n  %yrow_j3_10 = add i64 %tokrows_j3, %sr64_j3_10\n  %yptr_j3_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_10\n  store float %st_v_j3_10, ptr addrspace(1) %yptr_j3_10, align 4\n  br label %epi_sk_j3_10\nepi_sk_j3_10:\n  %sr_j3_11 = add i32 %rstart_j3, 11\n  %srok_j3_11 = icmp slt i32 %sr_j3_11, %m\n  br i1 %srok_j3_11, label %epi_st_j3_11, label %epi_sk_j3_11\nepi_st_j3_11:\n  %st_r1_j3_11 = add i32 %st_r0_j3, 11\n  %st_off_j3_11 = add i32 %st_r1_j3_11, %sbase_el\n  %st_b_j3_11 = shl i32 %st_off_j3_11, 2\n  %st_ptr_j3_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_11\n  %st_v_j3_11 = load float, ptr addrspace(3) %st_ptr_j3_11, align 4\n  %sr64_j3_11 = zext i32 %sr_j3_11 to i64\n  %yrow_j3_11 = add i64 %tokrows_j3, %sr64_j3_11\n  %yptr_j3_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_11\n  store float %st_v_j3_11, ptr addrspace(1) %yptr_j3_11, align 4\n  br label %epi_sk_j3_11\nepi_sk_j3_11:\n  %sr_j3_12 = add i32 %rstart_j3, 12\n  %srok_j3_12 = icmp slt i32 %sr_j3_12, %m\n  br i1 %srok_j3_12, label %epi_st_j3_12, label %epi_sk_j3_12\nepi_st_j3_12:\n  %st_r1_j3_12 = add i32 %st_r0_j3, 12\n  %st_off_j3_12 = add i32 %st_r1_j3_12, %sbase_el\n  %st_b_j3_12 = shl i32 %st_off_j3_12, 2\n  %st_ptr_j3_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_12\n  %st_v_j3_12 = load float, ptr addrspace(3) %st_ptr_j3_12, align 4\n  %sr64_j3_12 = zext i32 %sr_j3_12 to i64\n  %yrow_j3_12 = add i64 %tokrows_j3, %sr64_j3_12\n  %yptr_j3_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_12\n  store float %st_v_j3_12, ptr addrspace(1) %yptr_j3_12, align 4\n  br label %epi_sk_j3_12\nepi_sk_j3_12:\n  %sr_j3_13 = add i32 %rstart_j3, 13\n  %srok_j3_13 = icmp slt i32 %sr_j3_13, %m\n  br i1 %srok_j3_13, label %epi_st_j3_13, label %epi_sk_j3_13\nepi_st_j3_13:\n  %st_r1_j3_13 = add i32 %st_r0_j3, 13\n  %st_off_j3_13 = add i32 %st_r1_j3_13, %sbase_el\n  %st_b_j3_13 = shl i32 %st_off_j3_13, 2\n  %st_ptr_j3_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_13\n  %st_v_j3_13 = load float, ptr addrspace(3) %st_ptr_j3_13, align 4\n  %sr64_j3_13 = zext i32 %sr_j3_13 to i64\n  %yrow_j3_13 = add i64 %tokrows_j3, %sr64_j3_13\n  %yptr_j3_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_13\n  store float %st_v_j3_13, ptr addrspace(1) %yptr_j3_13, align 4\n  br label %epi_sk_j3_13\nepi_sk_j3_13:\n  %sr_j3_14 = add i32 %rstart_j3, 14\n  %srok_j3_14 = icmp slt i32 %sr_j3_14, %m\n  br i1 %srok_j3_14, label %epi_st_j3_14, label %epi_sk_j3_14\nepi_st_j3_14:\n  %st_r1_j3_14 = add i32 %st_r0_j3, 14\n  %st_off_j3_14 = add i32 %st_r1_j3_14, %sbase_el\n  %st_b_j3_14 = shl i32 %st_off_j3_14, 2\n  %st_ptr_j3_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_14\n  %st_v_j3_14 = load float, ptr addrspace(3) %st_ptr_j3_14, align 4\n  %sr64_j3_14 = zext i32 %sr_j3_14 to i64\n  %yrow_j3_14 = add i64 %tokrows_j3, %sr64_j3_14\n  %yptr_j3_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_14\n  store float %st_v_j3_14, ptr addrspace(1) %yptr_j3_14, align 4\n  br label %epi_sk_j3_14\nepi_sk_j3_14:\n  %sr_j3_15 = add i32 %rstart_j3, 15\n  %srok_j3_15 = icmp slt i32 %sr_j3_15, %m\n  br i1 %srok_j3_15, label %epi_st_j3_15, label %epi_sk_j3_15\nepi_st_j3_15:\n  %st_r1_j3_15 = add i32 %st_r0_j3, 15\n  %st_off_j3_15 = add i32 %st_r1_j3_15, %sbase_el\n  %st_b_j3_15 = shl i32 %st_off_j3_15, 2\n  %st_ptr_j3_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_15\n  %st_v_j3_15 = load float, ptr addrspace(3) %st_ptr_j3_15, align 4\n  %sr64_j3_15 = zext i32 %sr_j3_15 to i64\n  %yrow_j3_15 = add i64 %tokrows_j3, %sr64_j3_15\n  %yptr_j3_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_15\n  store float %st_v_j3_15, ptr addrspace(1) %yptr_j3_15, align 4\n  br label %epi_sk_j3_15\nepi_sk_j3_15:\n  br label %epi_j3_done\nepi_j3_done:\n  call void @llvm.amdgcn.wave.barrier()\n  ret void\n}'

def w8a8_tile_shim():
    """LLVM shim for 128x128 BK=2 Q8_0 weights x Gufo tiled Q8 activations: token-major y (gfx1151)."""
    return _W8A8_IR_TILED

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



def _emit_guarded_wmma_j_blocks(a, ins, kb, lds_ptr, act_base, us=(0, 1), nj=4, act_stride=65):
    """Emit one kb's 16-token WMMA steps (j in 0..nj-1), each skipped when live_j <= j."""
    for j in range(nj):
        lp = f'ck{kb}j{j}_live'
        sp = f'ck{kb}j{j}_skip'
        ep = f'ck{kb}j{j}_end'
        ins(f'br i1 %jlgt{j}, label %{lp}, label %{sp}')
        a(f'{lp}:')
        ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
        qstride = act_stride * 16
        base_off = act_base + (kb * 4 * act_stride + j * 16) * 16
        for qi, (bbase, qoff) in enumerate((('%b_first_base', 0), ('%b_first_base', qstride),
                                            ('%b_second_base', 0), ('%b_second_base', qstride))):
            ins(f'%boff_k{kb}_{j}_{qi} = add i32 {bbase}, {base_off + qoff}')
            ins(f'%bptr_k{kb}_{j}_{qi} = getelementptr i8, ptr addrspace(3) {lds_ptr}, i32 %boff_k{kb}_{j}_{qi}')
            ins(f'%bv_k{kb}_{j}_{qi} = load <4 x i32>, ptr addrspace(3) %bptr_k{kb}_{j}_{qi}, align 16')
        ins(f'%blo_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_0, <4 x i32> %bv_k{kb}_{j}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
        ins(f'%bhi_u_k{kb}_{j} = shufflevector <4 x i32> %bv_k{kb}_{j}_2, <4 x i32> %bv_k{kb}_{j}_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
        ins(f'%b_lo_k{kb}_{j} = bitcast <8 x i32> %blo_u_k{kb}_{j} to <16 x half>')
        ins(f'%b_hi_k{kb}_{j} = bitcast <8 x i32> %bhi_u_k{kb}_{j} to <16 x half>')
        for u in us:
            prev_acc = f'%acc_u{u}_{j}' if kb == 0 else f'%acc_u{u}_{j}_k0'
            ins(f'%acc_u{u}_{j}_k{kb}_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u{u}_k{kb}, <16 x half> %b_lo_k{kb}_{j}, <8 x float> {prev_acc})')
        for u in us:
            ins(f'%acc_u{u}_{j}_k{kb}_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u{u}_k{kb}, <16 x half> %b_hi_k{kb}_{j}, <8 x float> %acc_u{u}_{j}_k{kb}_m)')
        ins(f'br label %{ep}')
        a(f'{sp}:')
        ins(f'br label %{ep}')
        a(f'{ep}:')
        for u in us:
            prev_acc = f'%acc_u{u}_{j}' if kb == 0 else f'%acc_u{u}_{j}_k0'
            ins(f'%acc_u{u}_{j}_k{kb} = phi <8 x float> [ %acc_u{u}_{j}_k{kb}_own, %{lp} ], [ {prev_acc}, %{sp} ]')

def q6kf16_tile_shim():
    """LLVM shim for workgroup-level 128x128 Q6_K x F16 WMMA tile (256 threads / 8 waves, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    # 25728 B LDS: s_codes (8192 B = 2 kb x 128 rows x 2 chunks x 16 B)
    #            + s_scale (1024 B = 4 planes x 128 half)
    #            + s_act   (16512 B = 8 x 129 x 16 B)
    a('@__vein_q6kf16_lds = internal addrspace(3) global [25728 x i8] undef, align 16')
    a('define internal void @__vein_gpu_q6kf16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    for j in range(8):
        ins(f'%jlgt{j} = icmp sgt i32 %live_j, {j}')
    ins('%live_rows = shl i32 %live_j, 4')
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
    ins('%f_c256 = shl i32 %f_c, 7')
    for u in (0,):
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
        ins(f'%f_sw_k1_u{u} = add i32 4096, %f_sw_b16_u{u}')
        ins(f'%s_codes_wr0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %f_sw_b16_u{u}')
        ins(f'%s_codes_wr1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %f_sw_k1_u{u}')
        # s_scale write pointers: 16384 + ((kb*2 + f_c)*256 + f_row_u)*2
        ins(f'%sc_idx0_u{u} = add i32 %f_c256, %f_row_u{u}')
        ins(f'%sc_b2_0_u{u} = shl i32 %sc_idx0_u{u}, 1')
        ins(f'%sc_off0_u{u} = add i32 8192, %sc_b2_0_u{u}')
        ins(f'%sc_off1_u{u} = add i32 8704, %sc_b2_0_u{u}')  # 8192 + 128*4
        ins(f'%s_scale_wr0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %sc_off0_u{u}')
        ins(f'%s_scale_wr1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %sc_off1_u{u}')

    # Activation fetch setup: 2 x 16-byte chunks per thread -> 64 tokens x 64 halfs
    for i in (0, 1, 2, 3):
        ins(f'%achk{i} = add i32 %tid, {i * 256}')
        ins(f'%at{i} = lshr i32 %achk{i}, 3')
        ins(f'%asub{i} = and i32 %achk{i}, 7')
        ins(f'%acol{i} = add i32 %col0, %at{i}')
        ins(f'%acol_in{i} = icmp slt i32 %acol{i}, %n')
        ins(f'%at_in{i} = icmp slt i32 %at{i}, %live_rows')
        ins(f'%alive{i} = and i1 %acol_in{i}, %at_in{i}')
        ins(f'%acols{i} = select i1 %alive{i}, i32 %acol{i}, i32 0')
        ins(f'%acol64_{i} = zext i32 %acols{i} to i64')
        ins(f'%abrow{i} = mul i64 %acol64_{i}, %brow')
        ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
        ins(f'%asub64_{i} = zext i32 %asub16_{i} to i64')
        ins(f'%aboff{i} = add i64 %abrow{i}, %asub64_{i}')
        ins(f'%abase{i} = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff{i}')
        ins(f'%aslot_m{i} = mul i32 %asub{i}, 129')
        ins(f'%aslot{i} = add i32 %aslot_m{i}, %at{i}')
        ins(f'%aslot16_{i} = shl i32 %aslot{i}, 4')
        ins(f'%act_boff{i} = add i32 9216, %aslot16_{i}')
        ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %act_boff{i}')

    # Compute-side LDS read pointers (half-wave A sharing)
    ins('%w16 = shl i32 %wave_id, 4')
    ins('%c_row_base = add i32 %w16, %sub_lane')
    ins('%half_xor = xor i32 %half_id, 1')
    ins('%b_first_q = mul i32 %half_id, 4128')
    ins('%b_second_q = mul i32 %half_xor, 4128')
    ins('%sub16 = shl i32 %sub_lane, 4')
    ins('%b_first_base = add i32 %b_first_q, %sub16')
    ins('%b_second_base = add i32 %b_second_q, %sub16')
    ins('%half256 = shl i32 %half_id, 7')
    for u in (0,):
        ins(f'%c_row_u{u} = add i32 %c_row_base, {u * 128}')
        ins(f'%c_sw_bit_u{u} = lshr i32 %c_row_u{u}, 2')
        ins(f'%c_sw_u{u} = and i32 %c_sw_bit_u{u}, 1')
        ins(f'%c_sw_h_u{u} = xor i32 %c_sw_u{u}, %half_id')
        ins(f'%c_row2_u{u} = shl i32 %c_row_u{u}, 1')
        ins(f'%c_idx_u{u} = or i32 %c_row2_u{u}, %c_sw_h_u{u}')
        ins(f'%c_b16_u{u} = shl i32 %c_idx_u{u}, 4')
        ins(f'%c_k1_u{u} = add i32 4096, %c_b16_u{u}')
        ins(f'%s_codes_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_b16_u{u}')
        ins(f'%s_codes_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_k1_u{u}')
        ins(f'%c_sc_idx_u{u} = add i32 %half256, %c_row_u{u}')
        ins(f'%c_sc_b2_u{u} = shl i32 %c_sc_idx_u{u}, 1')
        ins(f'%c_sc0_off_u{u} = add i32 8192, %c_sc_b2_u{u}')
        ins(f'%c_sc1_off_u{u} = add i32 8704, %c_sc_b2_u{u}')
        ins(f'%s_scale_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_sc0_off_u{u}')
        ins(f'%s_scale_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_lds, i32 %c_sc1_off_u{u}')
    ins('%magic2 = bitcast i32 -467606496 to <2 x half>')  # 0xE420E420 = <-1056.0h, -1056.0h>

    # Prologue prefetch of stage 0 (qb=0, s=0, hb=0)
    ins('%ql1_off0 = add i64 32, %f_c16_64')
    ins('%qh_off0 = add i64 128, %f_c16_64')
    for u in (0,):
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
    for i in (0, 1, 2, 3):
        ins(f'%ad0_{i} = load <4 x i32>, ptr addrspace(1) %abase{i}, align 16')
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]')
    for u in (0,):
        ins(f'%cur_sc_u{u} = phi <4 x i32> [ %sc0_u{u}, %setup ], [ %next_sc_u{u}, %stage_latch ]')
        ins(f'%cur_d_u{u} = phi i16 [ %d0_i16_u{u}, %setup ], [ %next_d_u{u}, %stage_latch ]')
        ins(f'%cur_ql0_u{u} = phi <4 x i32> [ %ql0_0_u{u}, %setup ], [ %next_ql0_u{u}, %stage_latch ]')
        ins(f'%cur_ql1_u{u} = phi <4 x i32> [ %ql1_0_u{u}, %setup ], [ %next_ql1_u{u}, %stage_latch ]')
        ins(f'%cur_qh_u{u} = phi <4 x i32> [ %qh_0_u{u}, %setup ], [ %next_qh_u{u}, %stage_latch ]')
    for i in (0, 1, 2, 3):
        ins(f'%cur_ad{i} = phi <4 x i32> [ %ad0_{i}, %setup ], [ %next_ad{i}, %stage_latch ]')
    for u in (0,):
        for j in range(8):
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
    for u in (0,):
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
    for i in (0, 1, 2, 3):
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
    for u in (0,):
        ins(f'%nsc_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nsc_off')
        ins(f'%nsc_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nsc_ptr_u{u}, align 2')
        ins(f'%nd_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nd_off')
        ins(f'%nd_ld_u{u} = load i16, ptr addrspace(1) %nd_ptr_u{u}, align 2')
    ins('br label %pf_chk_q')

    a('pf_chk_q:')
    for u in (0,):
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
    for u in (0,):
        ins(f'%nql0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nql0_off')
        ins(f'%nql0_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nql0_ptr_u{u}, align 2')
        ins(f'%nql1_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nql1_off')
        ins(f'%nql1_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nql1_ptr_u{u}, align 2')
        ins(f'%nqh_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nqh_off')
        ins(f'%nqh_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nqh_ptr_u{u}, align 2')
    ins('br label %pf_act')

    a('pf_act:')
    for u in (0,):
        ins(f'%pf_ql0_u{u} = phi <4 x i32> [ %nql0_ld_u{u}, %pf_q ], [ %cur_ql0_u{u}, %pf_chk_q ]')
        ins(f'%pf_ql1_u{u} = phi <4 x i32> [ %nql1_ld_u{u}, %pf_q ], [ %cur_ql1_u{u}, %pf_chk_q ]')
        ins(f'%pf_qh_u{u} = phi <4 x i32> [ %nqh_ld_u{u}, %pf_q ], [ %cur_qh_u{u}, %pf_chk_q ]')
    ins('%nst64 = zext i32 %next_stage to i64')
    ins('%nact_off = shl i64 %nst64, 7')
    for i in (0, 1, 2, 3):
        ins(f'%nab_ptr{i} = getelementptr i8, ptr addrspace(1) %abase{i}, i64 %nact_off')
        ins(f'%pf_ad{i} = load <4 x i32>, ptr addrspace(1) %nab_ptr{i}, align 16')
    ins('br label %compute_stage')

    a('compute_stage:')
    for u in (0,):
        ins(f'%next_sc_u{u} = phi <4 x i32> [ %pf_sc_u{u}, %pf_act ], [ %cur_sc_u{u}, %stage_loop ]')
        ins(f'%next_d_u{u} = phi i16 [ %pf_d_u{u}, %pf_act ], [ %cur_d_u{u}, %stage_loop ]')
        ins(f'%next_ql0_u{u} = phi <4 x i32> [ %pf_ql0_u{u}, %pf_act ], [ %cur_ql0_u{u}, %stage_loop ]')
        ins(f'%next_ql1_u{u} = phi <4 x i32> [ %pf_ql1_u{u}, %pf_act ], [ %cur_ql1_u{u}, %stage_loop ]')
        ins(f'%next_qh_u{u} = phi <4 x i32> [ %pf_qh_u{u}, %pf_act ], [ %cur_qh_u{u}, %stage_loop ]')
    for i in (0, 1, 2, 3):
        ins(f'%next_ad{i} = phi <4 x i32> [ %pf_ad{i}, %pf_act ], [ %cur_ad{i}, %stage_loop ]')
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')

    # 3. Compute: half-wave A sharing on unpacked 6-bit codes (0..63) with magic -1056.0h
    for kb in (0, 1):
        for u in (0,):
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

        _emit_guarded_wmma_j_blocks(a, ins, kb, '@__vein_q6kf16_lds', 9216, us=(0,), nj=8, act_stride=129)

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue: coalesced 64-byte row stores with interior fast path
    a('epilogue:')
    for u in (0,):
        for j in range(8):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_k1, %stage_latch ]')
    ins('%ew16 = shl i32 %wave_id, 4')
    ins('%erow_base = add i32 %row0, %ew16')
    ins('%erow_h = add i32 %erow_base, %half_id')
    ins('%n64 = zext i32 %n to i64')
    ins('%n2_64 = shl i64 %n64, 1')
    for u in (0,):
        ins(f'%er_end_u{u} = add i32 %erow_base, {u * 128 + 15}')
        ins(f'%efull_u{u} = icmp slt i32 %er_end_u{u}, %m')
        ins(f'%er_u{u}_0 = add i32 %erow_h, {u * 128}')
        ins(f'%er64_u{u}_0 = zext i32 %er_u{u}_0 to i64')
        ins(f'%eyrow_u{u}_0 = mul i64 %er64_u{u}_0, %n64')
    for j in range(8):
        ins(f'%ecol_b{j} = add i32 %col0, {j * 16}')
        ins(f'%ecol{j} = add i32 %ecol_b{j}, %sub_lane')
        ins(f'%ecol_n{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol_ok{j} = and i1 %jlgt{j}, %ecol_n{j}')
        ins(f'%ecol64_{j} = zext i32 %ecol{j} to i64')
        ins(f'br i1 %ecol_ok{j}, label %epi_j{j}, label %epi_j{j}_end')
        a(f'epi_j{j}:')
        for u in (0,):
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
    """LLVM shim for workgroup-level 128x128 Q5_K x F16 WMMA tile (256 threads / 8 waves, gfx1151)."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    # 25728 B LDS:
    #   s_codes: [0..8191]      (8192 B = 128 rows x 4 chunks of uint4: [row][kb][swizzled f_c])
    #   s_scale: [8192..9215]   (1024 B = 2 kb planes x 128 u32 <scale_half, bias_half>)
    #   s_act:   [9216..25727]  (16512 B = 8 x 129 x 16 B)
    a('@__vein_q5kf16_lds = internal addrspace(3) global [25728 x i8] undef, align 16')
    a('define internal void @__vein_gpu_q5kf16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    for j in range(8):
        ins(f'%jlgt{j} = icmp sgt i32 %live_j, {j}')
    ins('%live_rows = shl i32 %live_j, 4')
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
    ins('%f_c256 = shl i32 %f_c, 7')
    for u in (0,):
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
        ins(f'%sc_boff_u{u} = add i32 8192, %sc_b4_u{u}')
        ins(f'%s_scale_wr_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %sc_boff_u{u}')

    # Activation fetch setup: 2 x 16-byte chunks per thread -> 64 tokens x 64 halfs
    for i in (0, 1, 2, 3):
        ins(f'%achk{i} = add i32 %tid, {i * 256}')
        ins(f'%at{i} = lshr i32 %achk{i}, 3')
        ins(f'%asub{i} = and i32 %achk{i}, 7')
        ins(f'%acol{i} = add i32 %col0, %at{i}')
        ins(f'%acol_in{i} = icmp slt i32 %acol{i}, %n')
        ins(f'%at_in{i} = icmp slt i32 %at{i}, %live_rows')
        ins(f'%alive{i} = and i1 %acol_in{i}, %at_in{i}')
        ins(f'%acols{i} = select i1 %alive{i}, i32 %acol{i}, i32 0')
        ins(f'%acol64_{i} = zext i32 %acols{i} to i64')
        ins(f'%abrow{i} = mul i64 %acol64_{i}, %brow')
        ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
        ins(f'%asub64_{i} = zext i32 %asub16_{i} to i64')
        ins(f'%aboff{i} = add i64 %abrow{i}, %asub64_{i}')
        ins(f'%abase{i} = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff{i}')
        ins(f'%aslot_m{i} = mul i32 %asub{i}, 129')
        ins(f'%aslot{i} = add i32 %aslot_m{i}, %at{i}')
        ins(f'%aslot16_{i} = shl i32 %aslot{i}, 4')
        ins(f'%act_boff{i} = add i32 9216, %aslot16_{i}')
        ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %act_boff{i}')

    # Compute-side LDS read pointers for this wave's 2 row-tiles (32 rows).
    ins('%w16 = shl i32 %wave_id, 4')
    ins('%c_row_base = add i32 %w16, %sub_lane')
    ins('%half_xor = xor i32 %half_id, 1')
    ins('%b_first_q = mul i32 %half_id, 4128')   # half_id * 2 * 65 * 16
    ins('%b_second_q = mul i32 %half_xor, 4128') # (half_id ^ 1) * 2 * 65 * 16
    ins('%sub16 = shl i32 %sub_lane, 4')
    ins('%b_first_base = add i32 %b_first_q, %sub16')
    ins('%b_second_base = add i32 %b_second_q, %sub16')
    for u in (0,):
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
        ins(f'%c_sc0_off_u{u} = add i32 8192, %c_row4b_u{u}')
        ins(f'%c_sc1_off_u{u} = add i32 8704, %c_row4b_u{u}')  # 8192 + 128*4
        ins(f'%s_scale_rd0_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_sc0_off_u{u}')
        ins(f'%s_scale_rd1_u{u} = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_sc1_off_u{u}')
    ins('%magic2 = bitcast i32 -469703680 to <2 x half>')  # 0xE400E400 = <-1024.0h, -1024.0h>

    # Prologue prefetch of stage 0 (qb=0, g=0)
    ins('%fc0_off = add i32 3, %f_c')
    ins('%fc0_b = shl i32 %fc0_off, 4')
    ins('%fc0_b64 = zext i32 %fc0_b to i64')
    ins('%qh0_off = add i64 16, %f_c16_64')
    for u in (0,):
        ins(f'%hdr0_u{u} = load <4 x i32>, ptr addrspace(1) %f_base_u{u}, align 16')
        ins(f'%qh0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %qh0_off')
        ins(f'%qh0_u{u} = load <4 x i32>, ptr addrspace(1) %qh0_ptr_u{u}, align 16')
        ins(f'%fc0_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %fc0_b64')
        ins(f'%fc0_u{u} = load <4 x i32>, ptr addrspace(1) %fc0_ptr_u{u}, align 16')
    for i in (0, 1, 2, 3):
        ins(f'%ad0_{i} = load <4 x i32>, ptr addrspace(1) %abase{i}, align 16')
    ins('br label %stage_loop')

    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]')
    for u in (0,):
        ins(f'%cur_hdr_u{u} = phi <4 x i32> [ %hdr0_u{u}, %setup ], [ %next_hdr_u{u}, %stage_latch ]')
        ins(f'%cur_qh_u{u} = phi <4 x i32> [ %qh0_u{u}, %setup ], [ %next_qh_u{u}, %stage_latch ]')
        ins(f'%cur_fc_u{u} = phi <4 x i32> [ %fc0_u{u}, %setup ], [ %next_fc_u{u}, %stage_latch ]')
    for i in (0, 1, 2, 3):
        ins(f'%cur_ad{i} = phi <4 x i32> [ %ad0_{i}, %setup ], [ %next_ad{i}, %stage_latch ]')
    for u in (0,):
        for j in range(8):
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
    for u in (0,):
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
    for i in (0, 1, 2, 3):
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
    for u in (0,):
        ins(f'%nhdr_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nblk_off')
        ins(f'%nhdr_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nhdr_ptr_u{u}, align 16')
        ins(f'%nqh_off_u{u} = add i64 %nblk_off, 16')
        ins(f'%nqh_offb_u{u} = add i64 %nqh_off_u{u}, %f_c16_64')
        ins(f'%nqh_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nqh_offb_u{u}')
        ins(f'%nqh_ld_u{u} = load <4 x i32>, ptr addrspace(1) %nqh_ptr_u{u}, align 16')
    ins('br label %pf_body')

    a('pf_body:')
    for u in (0,):
        ins(f'%pf_hdr_u{u} = phi <4 x i32> [ %nhdr_ld_u{u}, %pf_hdr ], [ %cur_hdr_u{u}, %prefetch_next ]')
        ins(f'%pf_qh_u{u} = phi <4 x i32> [ %nqh_ld_u{u}, %pf_hdr ], [ %cur_qh_u{u}, %prefetch_next ]')
    ins('%ng2 = shl i32 %ng, 1')
    ins('%nc_chk0 = add i32 3, %ng2')
    ins('%nc_chk = add i32 %nc_chk0, %f_c')
    ins('%nc_b = shl i32 %nc_chk, 4')
    ins('%nc_b64 = zext i32 %nc_b to i64')
    ins('%nfc_off = add i64 %nblk_off, %nc_b64')
    for u in (0,):
        ins(f'%nfc_ptr_u{u} = getelementptr i8, ptr addrspace(1) %f_base_u{u}, i64 %nfc_off')
        ins(f'%pf_fc_u{u} = load <4 x i32>, ptr addrspace(1) %nfc_ptr_u{u}, align 16')
    ins('%nst64 = zext i32 %next_stage to i64')
    ins('%nact_off = shl i64 %nst64, 7')
    for i in (0, 1, 2, 3):
        ins(f'%nab_ptr{i} = getelementptr i8, ptr addrspace(1) %abase{i}, i64 %nact_off')
        ins(f'%pf_ad{i} = load <4 x i32>, ptr addrspace(1) %nab_ptr{i}, align 16')
    ins('br label %compute_stage')

    a('compute_stage:')
    for u in (0,):
        ins(f'%next_hdr_u{u} = phi <4 x i32> [ %pf_hdr_u{u}, %pf_body ], [ %cur_hdr_u{u}, %stage_loop ]')
        ins(f'%next_qh_u{u} = phi <4 x i32> [ %pf_qh_u{u}, %pf_body ], [ %cur_qh_u{u}, %stage_loop ]')
        ins(f'%next_fc_u{u} = phi <4 x i32> [ %pf_fc_u{u}, %pf_body ], [ %cur_fc_u{u}, %stage_loop ]')
    for i in (0, 1, 2, 3):
        ins(f'%next_ad{i} = phi <4 x i32> [ %pf_ad{i}, %pf_body ], [ %cur_ad{i}, %stage_loop ]')
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')

    # 3. Compute: half-wave A sharing (each half decodes 16 5-bit weights, swaps with peer)
    for u in (0,):
        ins(f'%raw0_u{u} = load <4 x i32>, ptr addrspace(3) %s_codes_rd0_u{u}, align 16')
        ins(f'%raw1_u{u} = load <4 x i32>, ptr addrspace(3) %s_codes_rd1_u{u}, align 16')
        for w in range(4):
            ins(f'%rw0_u{u}_{w} = extractelement <4 x i32> %raw0_u{u}, i32 {w}')
            ins(f'%rw1_u{u}_{w} = extractelement <4 x i32> %raw1_u{u}, i32 {w}')

    for kb in (0, 1):
        for u in (0,):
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

        _emit_guarded_wmma_j_blocks(a, ins, kb, '@__vein_q5kf16_lds', 9216, us=(0,), nj=8, act_stride=129)

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue: coalesced 64-byte row stores with interior fast path
    a('epilogue:')
    for u in (0,):
        for j in range(8):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_k1, %stage_latch ]')
    ins('%ew16 = shl i32 %wave_id, 4')
    ins('%erow_base = add i32 %row0, %ew16')
    ins('%erow_h = add i32 %erow_base, %half_id')
    ins('%n64 = zext i32 %n to i64')
    ins('%n2_64 = shl i64 %n64, 1')
    for u in (0,):
        ins(f'%er_end_u{u} = add i32 %erow_base, {u * 128 + 15}')
        ins(f'%efull_u{u} = icmp slt i32 %er_end_u{u}, %m')
        ins(f'%er_u{u}_0 = add i32 %erow_h, {u * 128}')
        ins(f'%er64_u{u}_0 = zext i32 %er_u{u}_0 to i64')
        ins(f'%eyrow_u{u}_0 = mul i64 %er64_u{u}_0, %n64')
    for j in range(8):
        ins(f'%ecol_b{j} = add i32 %col0, {j * 16}')
        ins(f'%ecol{j} = add i32 %ecol_b{j}, %sub_lane')
        ins(f'%ecol_n{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol_ok{j} = and i1 %jlgt{j}, %ecol_n{j}')
        ins(f'%ecol64_{j} = zext i32 %ecol{j} to i64')
        ins(f'br i1 %ecol_ok{j}, label %epi_j{j}, label %epi_j{j}_end')
        a(f'epi_j{j}:')
        for u in (0,):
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




def _down_f16_reg_shim_prefix(kind, panel=False):
    """Register-resident-weight 128x128 Q5_K/Q6_K x F16 WMMA shim (gfx1151).

    Port of Gufo's RoutedDownF16Kernel structure: 8 waves own 16 rows each and
    all 128 tokens; each lane decodes one K16 half of its row's K32 block,
    exchanges the other half with its partner lane via v_permlanex16, and
    reuses the decoded fragment across all live 16-token tiles. Weights and
    activations are prefetched one K64 stage ahead; only activations occupy LDS.
    """
    q6 = (kind == 'q6k')
    block_bytes = 210 if q6 else 176
    if panel:
        lds = '@__vein_q6kf16_panel_lds' if q6 else '@__vein_q5kf16_panel_lds'
        fn = '__vein_gpu_q6kf16_moe_panel_h' if q6 else '__vein_gpu_q5kf16_moe_panel_h'
    else:
        lds = '@__vein_q6kf16_reg_lds' if q6 else '@__vein_q5kf16_reg_lds'
        fn = '__vein_gpu_q6kf16_tile' if q6 else '__vein_gpu_q5kf16_tile'
    magic_i32 = -467606496 if q6 else -469703680
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)
    def bar():
        ins('call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()')
        ins('call void @llvm.amdgcn.s.barrier()')
        ins('call void asm sideeffect "", "~{memory}"()')

    # Quarantined in a fixed 16512 B activation array: [8 quarters][129][16 B].
    a(f'{lds} = internal addrspace(3) global [17408 x i8] undef, align 16')
    a(f'define internal void @{fn}(i64 %a, i64 %b, i64 %y, i64 %rows_in, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {{')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    for j in range(8):
        ins(f'%jlgt{j} = icmp sgt i32 %live_j, {j}')
    ins('%live_rows = shl i32 %live_j, 4')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%half_id = lshr i32 %lane, 4')
    ins('%rb_half_xor = xor i32 %half_id, 1')
    ins('%rb_first_q = mul i32 %half_id, 258')
    ins('%rb_second_q = mul i32 %rb_half_xor, 258')
    ins('%rb_first_base = add i32 %rb_first_q, %sub_lane')
    ins('%rb_second_base = add i32 %rb_second_q, %sub_lane')
    ins('%nq = ashr i32 %k, 8')
    ins('%nstage = shl i32 %nq, 2')
    ins('%al = inttoptr i64 %a to ptr addrspace(1)')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    if not panel:
        ins('%ril = inttoptr i64 %rows_in to ptr addrspace(1)')
    ins('%w16 = shl i32 %wave_id, 4')
    ins('%has_k = icmp sgt i32 %nstage, 0')
    ins('br i1 %has_k, label %setup, label %epilogue')

    a('setup:')
    ins('%nq64 = zext i32 %nq to i64')
    ins(f'%row_bytes = mul i64 %nq64, {block_bytes}')
    ins('%rbase = add i32 %row0, %w16')
    ins('%row = add i32 %rbase, %sub_lane')
    ins('%row_live = icmp slt i32 %row, %m')
    ins('%row_safe = select i1 %row_live, i32 %row, i32 0')
    ins('%row_safe64 = zext i32 %row_safe to i64')
    ins('%row_off = mul i64 %row_safe64, %row_bytes')
    ins('%wrow = getelementptr i8, ptr addrspace(1) %al, i64 %row_off')
    ins('%f_c = and i32 %half_id, 1')
    ins('%f_c16 = shl i32 %f_c, 4')
    ins('%f_c16_64 = zext i32 %f_c16 to i64')
    ins('%f_c_sh0 = shl i32 %f_c, 3')
    ins('%f_c_sh1 = add i32 %f_c_sh0, 16')
    ins('%k64 = zext i32 %k to i64')
    ins('%brow = shl i64 %k64, 1')

    # Activation fetch chunks: four 16-byte chunks per thread (128 tokens x 128 B).
    if panel:
        # In-place expert-order panel layout: token t of a 64-column panel lies
        # at b + col0*k + panel*live_rows*64 + t*64 (halves). Stage p advances
        # by live_rows*128 bytes.
        ins('%col0_64 = zext i32 %col0 to i64')
        ins('%colbase = mul i64 %col0_64, %k64')
        ins('%colbase_b = shl i64 %colbase, 1')
        ins('%bl_col = getelementptr i8, ptr addrspace(1) %bl, i64 %colbase_b')
        for i in range(4):
            ins(f'%achk{i} = add i32 %tid, {i * 256}')
            ins(f'%at{i} = lshr i32 %achk{i}, 3')
            ins(f'%asub{i} = and i32 %achk{i}, 7')
            ins(f'%at_in{i} = icmp slt i32 %at{i}, %live_rows')
            ins(f'%alive{i} = and i1 %at_in{i}, true')
            ins(f'%atsafe{i} = select i1 %at_in{i}, i32 %at{i}, i32 0')
            ins(f'%atokb{i} = shl i32 %atsafe{i}, 7')
            ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
            ins(f'%abits{i} = add i32 %atokb{i}, %asub16_{i}')
            ins(f'%abits64_{i} = zext i32 %abits{i} to i64')
            ins(f'%abase{i} = getelementptr i8, ptr addrspace(1) %bl_col, i64 %abits64_{i}')
            ins(f'%aslot_m{i} = mul i32 %asub{i}, 129')
            ins(f'%aslot{i} = add i32 %aslot_m{i}, %at{i}')
            ins(f'%aslot16_{i} = shl i32 %aslot{i}, 4')
            ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) {lds}, i32 %aslot16_{i}')
    else:
        for i in range(4):
            ins(f'%achk{i} = add i32 %tid, {i * 256}')
            ins(f'%at{i} = lshr i32 %achk{i}, 3')
            ins(f'%asub{i} = and i32 %achk{i}, 7')
            ins(f'%acol{i} = add i32 %col0, %at{i}')
            ins(f'%acol_in{i} = icmp slt i32 %acol{i}, %n')
            ins(f'%at_in{i} = icmp slt i32 %at{i}, %live_rows')
            ins(f'%ainok{i} = and i1 %acol_in{i}, %at_in{i}')
            ins(f'%aridx{i} = select i1 %ainok{i}, i32 %acol{i}, i32 0')
            ins(f'%aridx64_{i} = zext i32 %aridx{i} to i64')
            ins(f'%armap{i} = getelementptr i32, ptr addrspace(1) %ril, i64 %aridx64_{i}')
            ins(f'%arsrc{i} = load i32, ptr addrspace(1) %armap{i}, align 4')
            ins(f'%arsrc_ok{i} = icmp sge i32 %arsrc{i}, 0')
            ins(f'%alive{i} = and i1 %ainok{i}, %arsrc_ok{i}')
            ins(f'%acols{i} = select i1 %alive{i}, i32 %arsrc{i}, i32 0')
            ins(f'%acol64_{i} = zext i32 %acols{i} to i64')
            ins(f'%abrow{i} = mul i64 %acol64_{i}, %brow')
            ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
            ins(f'%asub64_{i} = zext i32 %asub16_{i} to i64')
            ins(f'%aboff{i} = add i64 %abrow{i}, %asub64_{i}')
            ins(f'%abase{i} = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff{i}')
            ins(f'%aslot_m{i} = mul i32 %asub{i}, 129')
            ins(f'%aslot{i} = add i32 %aslot_m{i}, %at{i}')
            ins(f'%aslot16_{i} = shl i32 %aslot{i}, 4')
            ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) {lds}, i32 %aslot16_{i}')

    ins(f'%magic2 = bitcast i32 {magic_i32} to <2 x half>')
    ins('%zero_h = fptrunc float 0.0 to half')

    def weight_base(prefix, st):
        p = prefix
        ins(f'%{p}_g = and i32 {st}, 3')
        ins(f'%{p}_sb = lshr i32 {st}, 2')
        ins(f'%{p}_sb64 = zext i32 %{p}_sb to i64')
        ins(f'%{p}_sboff = mul i64 %{p}_sb64, {block_bytes}')
        ins(f'%{p}_base = getelementptr i8, ptr addrspace(1) %wrow, i64 %{p}_sboff')

    def load_q5_hdr(prefix):
        p = prefix
        ins(f'%{p}_qh_off = add i32 %f_c16, 16')
        ins(f'%{p}_qh64 = zext i32 %{p}_qh_off to i64')
        ins(f'%{p}_hdr = load <4 x i32>, ptr addrspace(1) %{p}_base, align 16')
        ins(f'%{p}_qhptr = getelementptr i8, ptr addrspace(1) %{p}_base, i64 %{p}_qh64')
        ins(f'%{p}_qh = load <4 x i32>, ptr addrspace(1) %{p}_qhptr, align 16')
        return f'%{p}_hdr', f'%{p}_qh'

    def load_q5_c(prefix):
        p = prefix
        ins(f'%{p}_c0 = shl i32 %{p}_g, 1')
        ins(f'%{p}_ch0 = add i32 %{p}_c0, 3')
        ins(f'%{p}_ch = add i32 %{p}_ch0, %f_c')
        ins(f'%{p}_chb = shl i32 %{p}_ch, 4')
        ins(f'%{p}_ch64 = zext i32 %{p}_chb to i64')
        ins(f'%{p}_cptr = getelementptr i8, ptr addrspace(1) %{p}_base, i64 %{p}_ch64')
        ins(f'%{p}_c = load <4 x i32>, ptr addrspace(1) %{p}_cptr, align 16')
        return f'%{p}_c'

    def load_q6_qwc(prefix):
        p = prefix
        ins(f'%{p}_nh = lshr i32 %{p}_g, 1')
        ins(f'%{p}_nh32 = shl i32 %{p}_nh, 5')
        ins(f'%{p}_qh_off = add i32 %{p}_nh32, 128')
        ins(f'%{p}_qh_off2 = add i32 %{p}_qh_off, %f_c16')
        ins(f'%{p}_qh64 = zext i32 %{p}_qh_off2 to i64')
        ins(f'%{p}_qhptr = getelementptr i8, ptr addrspace(1) %{p}_base, i64 %{p}_qh64')
        ins(f'%{p}_qh = load <4 x i32>, ptr addrspace(1) %{p}_qhptr, align 2')
        ins(f'%{p}_cbase = mul i32 %{p}_nh, 64')
        for b in range(2):
            ins(f'%{p}_c{b}_off = add i32 %{p}_cbase, {32 * b}')
            ins(f'%{p}_c{b}_off2 = add i32 %{p}_c{b}_off, %f_c16')
            ins(f'%{p}_c{b}_64 = zext i32 %{p}_c{b}_off2 to i64')
            ins(f'%{p}_c{b}_ptr = getelementptr i8, ptr addrspace(1) %{p}_base, i64 %{p}_c{b}_64')
            ins(f'%{p}_w{b} = load <4 x i32>, ptr addrspace(1) %{p}_c{b}_ptr, align 2')
        return f'%{p}_qh', f'%{p}_w0', f'%{p}_w1'

    def load_q6_scales(prefix):
        p = prefix
        ins(f'%{p}_scptr = getelementptr i8, ptr addrspace(1) %{p}_base, i64 192')
        ins(f'%{p}_scw = load <4 x i32>, ptr addrspace(1) %{p}_scptr, align 2')
        ins(f'%{p}_dptr = getelementptr i8, ptr addrspace(1) %{p}_base, i64 208')
        ins(f'%{p}_d = load i16, ptr addrspace(1) %{p}_dptr, align 2')
        return f'%{p}_d', f'%{p}_scw'

    def emit_act_loads(prefix, st):
        p = prefix
        if panel:
            ins(f'%{p}_strows = mul i32 {st}, %live_rows')
            ins(f'%{p}_stb = shl i32 %{p}_strows, 7')
        else:
            ins(f'%{p}_stb = shl i32 {st}, 7')
        ins(f'%{p}_st64 = zext i32 %{p}_stb to i64')
        for i in range(4):
            ins(f'br i1 %alive{i}, label %{p}_ld{i}, label %{p}_sk{i}')
            a(f'{p}_ld{i}:')
            ins(f'%{p}_aptr{i} = getelementptr i8, ptr addrspace(1) %abase{i}, i64 %{p}_st64')
            ins(f'%{p}_ald{i} = load <4 x i32>, ptr addrspace(1) %{p}_aptr{i}, align 16')
            ins(f'br label %{p}_jn{i}')
            a(f'{p}_sk{i}:')
            ins(f'br label %{p}_jn{i}')
            a(f'{p}_jn{i}:')
            ins(f'%{p}_ad{i} = phi <4 x i32> [ %{p}_ald{i}, %{p}_ld{i} ], [ zeroinitializer, %{p}_sk{i} ]')
        return [f'%{p}_ad{i}' for i in range(4)], f'%{p}_jn3'

    # Prologue: stage 0 raw weights and activations (full superblock header/scales).
    weight_base('init', '0')
    if not q6:
        init_hdr, init_qh = load_q5_hdr('init')
        init_c = load_q5_c('init')
    else:
        init_qh, init_w0, init_w1 = load_q6_qwc('init')
        init_d, init_scw = load_q6_scales('init')
    init_ad, init_end = emit_act_loads('init', '0')
    ins('br label %preload_done')
    a('preload_done:')
    ins('br label %stage_loop')

    # Loop header: current stage plus loop-carried accumulators.
    a('stage_loop:')
    ins('%stage = phi i32 [ 0, %preload_done ], [ %stage1, %stage_latch ]')
    if not q6:
        ins(f'%cur_hdr = phi <4 x i32> [ {init_hdr}, %preload_done ], [ %next_hdr, %stage_latch ]')
        ins(f'%cur_qh = phi <4 x i32> [ {init_qh}, %preload_done ], [ %next_qh, %stage_latch ]')
        ins(f'%cur_c = phi <4 x i32> [ {init_c}, %preload_done ], [ %next_c, %stage_latch ]')
    else:
        for nm, ty, iv in (('qh','<4 x i32>',init_qh), ('d','i16',init_d),
                           ('w0','<4 x i32>',init_w0), ('w1','<4 x i32>',init_w1),
                           ('scw','<4 x i32>',init_scw)):
            ins(f'%cur_{nm} = phi {ty} [ {iv}, %preload_done ], [ %next_{nm}, %stage_latch ]')
    for i in range(4):
        ins(f'%cur_ad{i} = phi <4 x i32> [ {init_ad[i]}, %preload_done ], [ %next_ad{i}, %stage_latch ]')
    for j in range(8):
        ins(f'%acc_u0_{j} = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_{j}_k1, %stage_latch ]')
    ins('%stage1 = add i32 %stage, 1')
    ins('%has_next = icmp slt i32 %stage1, %nstage')

    # Commit staged activations and synchronize before compute.
    for i in range(4):
        ins(f'store <4 x i32> %cur_ad{i}, ptr addrspace(3) %s_act_wr{i}, align 16')
    bar()
    ins('br i1 %has_next, label %prefetch, label %prefetch_skip')

    a('prefetch:')
    if not q6:
        # Header/high bits are shared by all four stages of a superblock; only reload at g==0.
        ins('%pf_g = and i32 %stage1, 3')
        ins('%pf_need_hdr = icmp eq i32 %pf_g, 0')
        ins('br i1 %pf_need_hdr, label %pf_hdr_blk, label %pf_c_only')
        a('pf_hdr_blk:')
        weight_base('pfh', '%stage1')
        pf_hdr, pf_qh = load_q5_hdr('pfh')
        pf_c = load_q5_c('pfh')
        ins('br label %pf_w_done')
        a('pf_c_only:')
        weight_base('pfc', '%stage1')
        pf_c2 = load_q5_c('pfc')
        ins('br label %pf_w_done')
        a('pf_w_done:')
        ins(f'%pf_hdr_m = phi <4 x i32> [ {pf_hdr}, %pf_hdr_blk ], [ %cur_hdr, %pf_c_only ]')
        ins(f'%pf_qh_m = phi <4 x i32> [ {pf_qh}, %pf_hdr_blk ], [ %cur_qh, %pf_c_only ]')
        ins(f'%pf_c_m = phi <4 x i32> [ {pf_c}, %pf_hdr_blk ], [ {pf_c2}, %pf_c_only ]')
    else:
        # Q6_K: scales/d and one qh+ql half-block live for two stages; only reload on even g.
        ins('%pf_g = and i32 %stage1, 3')
        ins('%pf_odd = and i32 %pf_g, 1')
        ins('%pf_skip_w = icmp ne i32 %pf_odd, 0')
        ins('br i1 %pf_skip_w, label %pf_odd_blk, label %pf_even_blk')
        a('pf_odd_blk:')
        ins('br label %pf_w_done')
        a('pf_even_blk:')
        ins('%pf_even = icmp eq i32 %pf_g, 0')
        ins('br i1 %pf_even, label %pf_g0, label %pf_g2')
        a('pf_g0:')
        weight_base('pf0', '%stage1')
        pf_qh0, pf_w00, pf_w10 = load_q6_qwc('pf0')
        pf_d0, pf_scw0 = load_q6_scales('pf0')
        ins('br label %pf_even_done')
        a('pf_g2:')
        weight_base('pf2', '%stage1')
        pf_qh2, pf_w02, pf_w12 = load_q6_qwc('pf2')
        ins('br label %pf_even_done')
        a('pf_even_done:')
        ins(f'%pf_qh_e = phi <4 x i32> [ {pf_qh0}, %pf_g0 ], [ {pf_qh2}, %pf_g2 ]')
        ins(f'%pf_w0_e = phi <4 x i32> [ {pf_w00}, %pf_g0 ], [ {pf_w02}, %pf_g2 ]')
        ins(f'%pf_w1_e = phi <4 x i32> [ {pf_w10}, %pf_g0 ], [ {pf_w12}, %pf_g2 ]')
        ins(f'%pf_d_e = phi i16 [ {pf_d0}, %pf_g0 ], [ %cur_d, %pf_g2 ]')
        ins(f'%pf_scw_e = phi <4 x i32> [ {pf_scw0}, %pf_g0 ], [ %cur_scw, %pf_g2 ]')
        ins('br label %pf_w_done')
        a('pf_w_done:')
        ins(f'%pf_qh_m = phi <4 x i32> [ %pf_qh_e, %pf_even_done ], [ %cur_qh, %pf_odd_blk ]')
        ins(f'%pf_w0_m = phi <4 x i32> [ %pf_w0_e, %pf_even_done ], [ %cur_w0, %pf_odd_blk ]')
        ins(f'%pf_w1_m = phi <4 x i32> [ %pf_w1_e, %pf_even_done ], [ %cur_w1, %pf_odd_blk ]')
        ins(f'%pf_d_m = phi i16 [ %pf_d_e, %pf_even_done ], [ %cur_d, %pf_odd_blk ]')
        ins(f'%pf_scw_m = phi <4 x i32> [ %pf_scw_e, %pf_even_done ], [ %cur_scw, %pf_odd_blk ]')
    pf_ad, pf_end = emit_act_loads('pf', '%stage1')
    ins('br label %merge')

    a('prefetch_skip:')
    ins('br label %merge')

    a('merge:')
    if not q6:
        next_defs = (('hdr', '%pf_hdr_m', '%cur_hdr'), ('qh', '%pf_qh_m', '%cur_qh'), ('c', '%pf_c_m', '%cur_c'))
    else:
        next_defs = (
            ('qh', '%pf_qh_m', '%cur_qh'), ('d', '%pf_d_m', '%cur_d'),
            ('w0', '%pf_w0_m', '%cur_w0'), ('w1', '%pf_w1_m', '%cur_w1'),
            ('scw', '%pf_scw_m', '%cur_scw'))
    for nm, pfv, curv in next_defs:
        ty = {'hdr':'<4 x i32>','qh':'<4 x i32>','c':'<4 x i32>','w0':'<4 x i32>','w1':'<4 x i32>','scw':'<4 x i32>','d':'i16'}[nm]
        ins(f'%next_{nm} = phi {ty} [ {pfv}, {pf_end} ], [ {curv}, %prefetch_skip ]')
    for i in range(4):
        ins(f'%next_ad{i} = phi <4 x i32> [ {pf_ad[i]}, {pf_end} ], [ %cur_ad{i}, %prefetch_skip ]')

    # Decode and compute current stage (two K32 blocks), keeping output tiles live-one-at-a-time.
    ins('%g = and i32 %stage, 3')
    if not q6:
        ins('%g2 = shl i32 %g, 1')
        for wi in range(4):
            ins(f'%hdr_h{wi} = extractelement <4 x i32> %cur_hdr, i32 {wi}')
        for wi in range(4):
            ins(f'%qh_w{wi} = extractelement <4 x i32> %cur_qh, i32 {wi}')
    else:
        ins('%d_h = bitcast i16 %cur_d to half')
        ins('%d_f = fpext half %d_h to float')
        ins('%godd = and i32 %g, 1')
        ins('%sh_lo_s = shl i32 %godd, 2')       # 0 or 4
        ins('%sh_hi0_s = shl i32 %godd, 2')      # 0 or 4
        ins('%sh_hi1_s = add i32 %sh_hi0_s, 2')  # 2 or 6
        for nm, s in (('lo', '%sh_lo_s'), ('hi0', '%sh_hi0_s'), ('hi1', '%sh_hi1_s')):
            ins(f'%sh_{nm}_v0 = insertelement <4 x i32> poison, i32 {s}, i32 0')
            ins(f'%sh_{nm} = shufflevector <4 x i32> %sh_{nm}_v0, <4 x i32> poison, <4 x i32> zeroinitializer')
        for wi in range(4):
            ins(f'%qh_w{wi} = extractelement <4 x i32> %cur_qh, i32 {wi}')

    for kb in (0, 1):
        if not q6:
            # Scale/min for K32 sub-block sb32 = 2*g + kb.
            ins(f'%sb32_k{kb} = add i32 %g2, {kb}')
            ins(f'%sb3_k{kb} = and i32 %sb32_k{kb}, 3')
            ins(f'%sb_sh_k{kb} = shl i32 %sb3_k{kb}, 3')
            ins(f'%scb_k{kb} = lshr i32 %hdr_h1, %sb_sh_k{kb}')
            ins(f'%mnb_k{kb} = lshr i32 %hdr_h2, %sb_sh_k{kb}')
            ins(f'%pkb_k{kb} = lshr i32 %hdr_h3, %sb_sh_k{kb}')
            ins(f'%sclo_k{kb} = and i32 %scb_k{kb}, 63')
            ins(f'%mnlo_k{kb} = and i32 %mnb_k{kb}, 63')
            ins(f'%pklo_k{kb} = and i32 %pkb_k{kb}, 15')
            ins(f'%sctop_k{kb} = and i32 %scb_k{kb}, 192')
            ins(f'%sctop2_k{kb} = lshr i32 %sctop_k{kb}, 2')
            ins(f'%schi_k{kb} = or i32 %pklo_k{kb}, %sctop2_k{kb}')
            ins(f'%pkhi_k{kb} = lshr i32 %pkb_k{kb}, 4')
            ins(f'%pkhi2_k{kb} = and i32 %pkhi_k{kb}, 15')
            ins(f'%mntop_k{kb} = and i32 %mnb_k{kb}, 192')
            ins(f'%mntop2_k{kb} = lshr i32 %mntop_k{kb}, 2')
            ins(f'%mnhi_k{kb} = or i32 %pkhi2_k{kb}, %mntop2_k{kb}')
            ins(f'%ishi_k{kb} = icmp uge i32 %sb32_k{kb}, 4')
            ins(f'%sci_k{kb} = select i1 %ishi_k{kb}, i32 %schi_k{kb}, i32 %sclo_k{kb}')
            ins(f'%mni_k{kb} = select i1 %ishi_k{kb}, i32 %mnhi_k{kb}, i32 %mnlo_k{kb}')
            ins(f'%scf_k{kb} = uitofp i32 %sci_k{kb} to float')
            ins(f'%mnf_k{kb} = uitofp i32 %mni_k{kb} to float')
            ins(f'%dm_k{kb} = bitcast i32 %hdr_h0 to <2 x half>')
            ins(f'%dm_lo_k{kb} = extractelement <2 x half> %dm_k{kb}, i32 0')
            ins(f'%dm_hi_k{kb} = extractelement <2 x half> %dm_k{kb}, i32 1')
            ins(f'%dm_lof_k{kb} = fpext half %dm_lo_k{kb} to float')
            ins(f'%dm_hif_k{kb} = fpext half %dm_hi_k{kb} to float')
            ins(f'%scalef_k{kb} = fmul float %dm_lof_k{kb}, %scf_k{kb}')
            ins(f'%offf_k{kb} = fmul float %dm_hif_k{kb}, %mnf_k{kb}')
            ins(f'%negoff_k{kb} = fneg float %offf_k{kb}')
            ins(f'%scalelv_k{kb} = select i1 %row_live, float %scalef_k{kb}, float 0.0')
            ins(f'%biaslv_k{kb} = select i1 %row_live, float %negoff_k{kb}, float 0.0')
            ins(f'%sch_k{kb} = fptrunc float %scalelv_k{kb} to half')
            ins(f'%bh_k{kb} = fptrunc float %biaslv_k{kb} to half')
            ins(f'%sb_v0_k{kb} = insertelement <2 x half> poison, half %sch_k{kb}, i32 0')
            ins(f'%sb_v1_k{kb} = insertelement <2 x half> %sb_v0_k{kb}, half %bh_k{kb}, i32 1')
            ins(f'%scale2_k{kb} = shufflevector <2 x half> %sb_v1_k{kb}, <2 x half> poison, <2 x i32> <i32 0, i32 0>')
            ins(f'%bias2_k{kb} = shufflevector <2 x half> %sb_v1_k{kb}, <2 x half> poison, <2 x i32> <i32 1, i32 1>')
            # Q5_K high bits are decoded directly per code word below.
            sh_nib = 4 * kb
            if sh_nib == 0:
                ins(f'%c_low_k{kb} = and <4 x i32> %cur_c, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>')
            else:
                ins(f'%c_sh_k{kb} = lshr <4 x i32> %cur_c, <i32 4, i32 4, i32 4, i32 4>')
                ins(f'%c_low_k{kb} = and <4 x i32> %c_sh_k{kb}, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>')
        else:
            # Q6_K: per-block scale = d * int8(scale_byte) at group index 2*sb32 + f_c.
            if kb == 0:
                ins('%scw_w = extractelement <4 x i32> %cur_scw, i32 %g')
                ins('%sc0_sh = lshr i32 %scw_w, %f_c_sh0')
                ins('%sc_i8_k0 = trunc i32 %sc0_sh to i8')
                ins('%sc_i32_k0 = sext i8 %sc_i8_k0 to i32')
            else:
                ins('%scw_w1 = extractelement <4 x i32> %cur_scw, i32 %g')
                ins('%sc1_sh = lshr i32 %scw_w1, %f_c_sh1')
                ins('%sc_i8_k1 = trunc i32 %sc1_sh to i8')
                ins('%sc_i32_k1 = sext i8 %sc_i8_k1 to i32')
            ins(f'%sc_f_k{kb} = sitofp i32 %sc_i32_k{kb} to float')
            ins(f'%scalef_k{kb} = fmul float %d_f, %sc_f_k{kb}')
            ins(f'%scalelv_k{kb} = select i1 %row_live, float %scalef_k{kb}, float 0.0')
            ins(f'%sch_k{kb} = fptrunc float %scalelv_k{kb} to half')
            ins(f'%sb_v0_k{kb} = insertelement <2 x half> poison, half %sch_k{kb}, i32 0')
            ins(f'%sb_v1_k{kb} = insertelement <2 x half> %sb_v0_k{kb}, half %zero_h, i32 1')
            ins(f'%scale2_k{kb} = shufflevector <2 x half> %sb_v1_k{kb}, <2 x half> poison, <2 x i32> <i32 0, i32 0>')
            ins(f'%bias2_k{kb} = shufflevector <2 x half> %sb_v1_k{kb}, <2 x half> poison, <2 x i32> <i32 1, i32 1>')
            wv = '%cur_w0' if kb == 0 else '%cur_w1'
            hi_sh = '%sh_hi0' if kb == 0 else '%sh_hi1'
            ins(f'%q6_lo_s_k{kb} = lshr <4 x i32> {wv}, %sh_lo')
            ins(f'%q6_lo_m_k{kb} = and <4 x i32> %q6_lo_s_k{kb}, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>')
            ins(f'%q6_hi_s_k{kb} = lshr <4 x i32> %cur_qh, {hi_sh}')
            ins(f'%q6_hi_m_k{kb} = and <4 x i32> %q6_hi_s_k{kb}, <i32 50529027, i32 50529027, i32 50529027, i32 50529027>')
            ins(f'%q6_hi_sh_k{kb} = shl <4 x i32> %q6_hi_m_k{kb}, <i32 4, i32 4, i32 4, i32 4>')
            ins(f'%c_all_k{kb} = or <4 x i32> %q6_lo_m_k{kb}, %q6_hi_sh_k{kb}')

        # Four code words -> 16 F16 fragment values (+ partner half via permlanex16).
        prev_own = 'poison'
        prev_peer = 'poison'
        for wi in range(4):
            if not q6:
                ins(f'%cw_raw_k{kb}_{wi} = extractelement <4 x i32> %c_low_k{kb}, i32 {wi}')
                ins(f'%qh_s_k{kb}_{wi} = lshr i32 %qh_w{wi}, %sb32_k{kb}')
                ins(f'%qh_m_k{kb}_{wi} = and i32 %qh_s_k{kb}_{wi}, 16843009')
                ins(f'%qh_sh_k{kb}_{wi} = shl i32 %qh_m_k{kb}_{wi}, 4')
                ins(f'%cw_k{kb}_{wi} = or i32 %cw_raw_k{kb}_{wi}, %qh_sh_k{kb}_{wi}')
            else:
                ins(f'%cw_k{kb}_{wi} = extractelement <4 x i32> %c_all_k{kb}, i32 {wi}')
            ins(f'%p0_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %cw_k{kb}_{wi}, i32 1684300900, i32 17104900)')
            ins(f'%p1_k{kb}_{wi} = call i32 @llvm.amdgcn.perm(i32 %cw_k{kb}_{wi}, i32 1684300900, i32 50790918)')
            ins(f'%p0h_k{kb}_{wi} = bitcast i32 %p0_k{kb}_{wi} to <2 x half>')
            ins(f'%p1h_k{kb}_{wi} = bitcast i32 %p1_k{kb}_{wi} to <2 x half>')
            ins(f'%q0_k{kb}_{wi} = fadd <2 x half> %p0h_k{kb}_{wi}, %magic2')
            ins(f'%q1_k{kb}_{wi} = fadd <2 x half> %p1h_k{kb}_{wi}, %magic2')
            if q6:
                ins(f'%h0_k{kb}_{wi} = fmul <2 x half> %q0_k{kb}_{wi}, %scale2_k{kb}')
                ins(f'%h1_k{kb}_{wi} = fmul <2 x half> %q1_k{kb}_{wi}, %scale2_k{kb}')
            else:
                ins(f'%h0_k{kb}_{wi} = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k{kb}_{wi}, <2 x half> %scale2_k{kb}, <2 x half> %bias2_k{kb})')
                ins(f'%h1_k{kb}_{wi} = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k{kb}_{wi}, <2 x half> %scale2_k{kb}, <2 x half> %bias2_k{kb})')
            ins(f'%u0_k{kb}_{wi} = bitcast <2 x half> %h0_k{kb}_{wi} to i32')
            ins(f'%u1_k{kb}_{wi} = bitcast <2 x half> %h1_k{kb}_{wi} to i32')
            ins(f'%pu0_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
            ins(f'%pu1_k{kb}_{wi} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k{kb}_{wi}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
            ins(f'%aown_u0_k{kb}_{2*wi} = insertelement <8 x i32> {prev_own}, i32 %u0_k{kb}_{wi}, i32 {2*wi}')
            ins(f'%aown_u0_k{kb}_{2*wi+1} = insertelement <8 x i32> %aown_u0_k{kb}_{2*wi}, i32 %u1_k{kb}_{wi}, i32 {2*wi+1}')
            ins(f'%apeer_u0_k{kb}_{2*wi} = insertelement <8 x i32> {prev_peer}, i32 %pu0_k{kb}_{wi}, i32 {2*wi}')
            ins(f'%apeer_u0_k{kb}_{2*wi+1} = insertelement <8 x i32> %apeer_u0_k{kb}_{2*wi}, i32 %pu1_k{kb}_{wi}, i32 {2*wi+1}')
            prev_own = f'%aown_u0_k{kb}_{2*wi+1}'
            prev_peer = f'%apeer_u0_k{kb}_{2*wi+1}'
        ins(f'%a_lo_u0_k{kb} = bitcast <8 x i32> {prev_own} to <16 x half>')
        ins(f'%a_hi_u0_k{kb} = bitcast <8 x i32> {prev_peer} to <16 x half>')
        for j in range(8):
            lp = f'ld{kb}j{j}_live'
            sp = f'ld{kb}j{j}_skip'
            ep = f'ld{kb}j{j}_end'
            ins(f'br i1 %jlgt{j}, label %{lp}, label %{sp}')
            a(f'{lp}:')
            ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
            for q in range(4):
                reg = '%rb_first_base' if q < 2 else '%rb_second_base'
                qoff = kb * 4 * 129 + j * 16 + (q & 1) * 129
                ins(f'%lb_off_k{kb}_{j}_{q} = add i32 {reg}, {qoff}')
                ins(f'%lb_idx_k{kb}_{j}_{q} = shl i32 %lb_off_k{kb}_{j}_{q}, 4')
                ins(f'%lb_ptr_k{kb}_{j}_{q} = getelementptr i8, ptr addrspace(3) {lds}, i32 %lb_idx_k{kb}_{j}_{q}')
                ins(f'%lb_v_k{kb}_{j}_{q} = load <4 x i32>, ptr addrspace(3) %lb_ptr_k{kb}_{j}_{q}, align 16')
            ins(f'%lb_lo_k{kb}_{j} = shufflevector <4 x i32> %lb_v_k{kb}_{j}_0, <4 x i32> %lb_v_k{kb}_{j}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%lb_hi_k{kb}_{j} = shufflevector <4 x i32> %lb_v_k{kb}_{j}_2, <4 x i32> %lb_v_k{kb}_{j}_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
            ins(f'%b_lo_k{kb}_{j} = bitcast <8 x i32> %lb_lo_k{kb}_{j} to <16 x half>')
            ins(f'%b_hi_k{kb}_{j} = bitcast <8 x i32> %lb_hi_k{kb}_{j} to <16 x half>')
            prev_acc = f'%acc_u0_{j}' if kb == 0 else f'%acc_u0_{j}_k0'
            ins(f'%acc_u0_{j}_k{kb}_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k{kb}, <16 x half> %b_lo_k{kb}_{j}, <8 x float> {prev_acc})')
            ins(f'%acc_u0_{j}_k{kb}_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k{kb}, <16 x half> %b_hi_k{kb}_{j}, <8 x float> %acc_u0_{j}_k{kb}_m)')
            ins(f'br label %{ep}')
            a(f'{sp}:')
            ins(f'br label %{ep}')
            a(f'{ep}:')
            ins(f'%acc_u0_{j}_k{kb} = phi <8 x float> [ %acc_u0_{j}_k{kb}_own, %{lp} ], [ {prev_acc}, %{sp} ]')

    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    bar()
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    a('epilogue:')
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




def _half_scatter_epilogue_variant(src, func, lds, keep_lds=False):
    """Token-major F16 output with rows_out scatter (MoE down projection).

    Derived from the 128x128 workgroup F16 shim. The old epilogue is replaced by
    an LDS-transposed epilogue that writes 16-byte vectors to
    y[rows_out[col] * m + row] (rows_out < 0 skips padded slots). Arithmetic is
    unchanged: the same fptrunc of each f32 accumulator to half.
    """
    lines = [l for l in src.splitlines()
             if keep_lds or not l.startswith(f'@{lds} =')]
    epi = lines.index('epilogue:')
    lines = lines[:epi]
    prefix_len = len(lines)
    for i, l in enumerate(lines):
        if l.startswith('define internal void @'):
            lines[i] = (f'define internal void @{func}(i64 %a, i64 %b, i64 %y, i64 %rows_in, i64 %rows_out, '
                        'i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {')
            break
    yidx = next(i for i, l in enumerate(lines) if l.startswith('  %yl = inttoptr i64 %y'))
    lines.insert(yidx + 1, '  %rol = inttoptr i64 %rows_out to ptr addrspace(1)')
    L = lines
    a = L.append
    def ins(t):
        a('  ' + t)
    lds_sym = '@' + lds

    a('epilogue:')
    for j in range(8):
        ins(f'%eacc_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_{j}_k1, %stage_latch ]')
    ins('%m64 = zext i32 %m to i64')
    ins('%lwave = shl i32 %wave_id, 4')
    ins('%lbase = add i32 %lwave, %half_id')
    ins('%m7 = and i32 %m, 7')
    ins('%mal = icmp eq i32 %m7, 0')
    for i in range(8):
        ins(f'%srow_{i} = add i32 %lbase, {2 * i}')
        ins(f'%srow2_{i} = shl i32 %srow_{i}, 1')
    ins('br label %part0_check')
    for p in (0, 1):
        lbl = f'part{p}'
        a(f'{lbl}_check:')
        if p == 0:
            ins('br i1 %jlgt0, label %part0, label %epi_done')
        else:
            ins('%p1live = and i1 %jlgt0, %jlgt4')
            ins('br i1 %p1live, label %part1_enter, label %epi_done')
            a('part1_enter:')
            ins('fence syncscope("workgroup") release')
            ins('call void @llvm.amdgcn.s.barrier()')
            ins('fence syncscope("workgroup") acquire')
            ins('br label %part1')
        a(lbl + ':')
        # Convert this 64-token half's accumulators into scratch[token][row]
        # (stride 136 halfs = 272 B, 16 B aligned) while dead j tiles are skipped.
        for j in range(p * 4, p * 4 + 4):
            jl = j - p * 4
            ins(f'br i1 %jlgt{j}, label %wj{j}, label %wj{j}_end')
            a(f'wj{j}:')
            ins(f'%tl_{j} = add i32 %sub_lane, {jl * 16}')
            ins(f'%tb_{j} = mul i32 %tl_{j}, 272')
            for i in range(8):
                ins(f'%soff_{j}_{i} = add i32 %tb_{j}, %srow2_{i}')
                ins(f'%wsptr_{j}_{i} = getelementptr i8, ptr addrspace(3) {lds_sym}, i32 %soff_{j}_{i}')
                ins(f'%vf_{j}_{i} = extractelement <8 x float> %eacc_{j}, i32 {i}')
                ins(f'%vh_{j}_{i} = fptrunc float %vf_{j}_{i} to half')
                ins(f'store half %vh_{j}_{i}, ptr addrspace(3) %wsptr_{j}_{i}, align 2')
            ins(f'br label %wj{j}_end')
            a(f'wj{j}_end:')
        ins('fence syncscope("workgroup") release')
        ins('call void @llvm.amdgcn.s.barrier()')
        ins('fence syncscope("workgroup") acquire')
        # 64 tokens x 16 chunks of 8 features = 1024 16 B stores; 4 per thread.
        for u in range(4):
            ins(f'%flat_{p}_{u} = add i32 %tid, {u * 256}')
            ins(f'%tr_{p}_{u} = lshr i32 %flat_{p}_{u}, 4')
            ins(f'%ch_{p}_{u} = and i32 %flat_{p}_{u}, 15')
            ins(f'%lt_{p}_{u} = add i32 %tr_{p}_{u}, {p * 64}')
            ins(f'%col_{p}_{u} = add i32 %col0, %lt_{p}_{u}')
            ins(f'%lok_{p}_{u} = icmp slt i32 %lt_{p}_{u}, %live_rows')
            ins(f'%cok_{p}_{u} = icmp slt i32 %col_{p}_{u}, %n')
            ins(f'%ok_{p}_{u} = and i1 %lok_{p}_{u}, %cok_{p}_{u}')
            ins(f'br i1 %ok_{p}_{u}, label %ro_{p}_{u}, label %ce_{p}_{u}')
            a(f'ro_{p}_{u}:')
            ins(f'%col64_{p}_{u} = zext i32 %col_{p}_{u} to i64')
            ins(f'%rop_{p}_{u} = getelementptr i32, ptr addrspace(1) %rol, i64 %col64_{p}_{u}')
            ins(f'%dst_{p}_{u} = load i32, ptr addrspace(1) %rop_{p}_{u}, align 4')
            ins(f'%dstok_{p}_{u} = icmp sge i32 %dst_{p}_{u}, 0')
            ins(f'br i1 %dstok_{p}_{u}, label %st_{p}_{u}, label %ce_{p}_{u}')
            a(f'st_{p}_{u}:')
            ins(f'%ch8_{p}_{u} = shl i32 %ch_{p}_{u}, 3')
            ins(f'%r0_{p}_{u} = add i32 %row0, %ch8_{p}_{u}')
            ins(f'%rok_{p}_{u} = icmp slt i32 %r0_{p}_{u}, %m')
            ins(f'br i1 %rok_{p}_{u}, label %rowst_{p}_{u}, label %ce_{p}_{u}')
            a(f'rowst_{p}_{u}:')
            ins(f'%spoff1_{p}_{u} = mul i32 %tr_{p}_{u}, 272')
            ins(f'%spoff2_{p}_{u} = shl i32 %ch_{p}_{u}, 4')
            ins(f'%spoff_{p}_{u} = add i32 %spoff1_{p}_{u}, %spoff2_{p}_{u}')
            ins(f'%rsptr_{p}_{u} = getelementptr i8, ptr addrspace(3) {lds_sym}, i32 %spoff_{p}_{u}')
            ins(f'%r8_{p}_{u} = add i32 %r0_{p}_{u}, 8')
            ins(f'%rfull_{p}_{u} = icmp sle i32 %r8_{p}_{u}, %m')
            ins(f'%vecok_{p}_{u} = and i1 %rfull_{p}_{u}, %mal')
            ins(f'br i1 %vecok_{p}_{u}, label %vst_{p}_{u}, label %scl_{p}_{u}')
            a(f'vst_{p}_{u}:')
            ins(f'%vraw_{p}_{u} = load <4 x i32>, ptr addrspace(3) %rsptr_{p}_{u}, align 16')
            ins(f'%vhalf_{p}_{u} = bitcast <4 x i32> %vraw_{p}_{u} to <8 x half>')
            ins(f'%dst64_{p}_{u} = zext i32 %dst_{p}_{u} to i64')
            ins(f'%r64_{p}_{u} = zext i32 %r0_{p}_{u} to i64')
            ins(f'%gbase_{p}_{u} = mul i64 %dst64_{p}_{u}, %m64')
            ins(f'%gidx_{p}_{u} = add i64 %gbase_{p}_{u}, %r64_{p}_{u}')
            ins(f'%gptr_{p}_{u} = getelementptr half, ptr addrspace(1) %yl, i64 %gidx_{p}_{u}')
            ins(f'store <8 x half> %vhalf_{p}_{u}, ptr addrspace(1) %gptr_{p}_{u}, align 16')
            ins(f'br label %ce_{p}_{u}')
            a(f'scl_{p}_{u}:')
            for e in range(8):
                ins(f'%er_{p}_{u}_{e} = add i32 %r0_{p}_{u}, {e}')
                ins(f'%erok_{p}_{u}_{e} = icmp slt i32 %er_{p}_{u}_{e}, %m')
                ins(f'br i1 %erok_{p}_{u}_{e}, label %es_{p}_{u}_{e}, label %ee_{p}_{u}_{e}')
                a(f'es_{p}_{u}_{e}:')
                ins(f'%eoff_{p}_{u}_{e} = add i32 %spoff_{p}_{u}, {e * 2}')
                ins(f'%eptr_{p}_{u}_{e} = getelementptr i8, ptr addrspace(3) {lds_sym}, i32 %eoff_{p}_{u}_{e}')
                ins(f'%eh_{p}_{u}_{e} = load half, ptr addrspace(3) %eptr_{p}_{u}_{e}, align 2')
                ins(f'%edst64_{p}_{u}_{e} = zext i32 %dst_{p}_{u} to i64')
                ins(f'%er64_{p}_{u}_{e} = zext i32 %er_{p}_{u}_{e} to i64')
                ins(f'%eb_{p}_{u}_{e} = mul i64 %edst64_{p}_{u}_{e}, %m64')
                ins(f'%ei_{p}_{u}_{e} = add i64 %eb_{p}_{u}_{e}, %er64_{p}_{u}_{e}')
                ins(f'%egptr_{p}_{u}_{e} = getelementptr half, ptr addrspace(1) %yl, i64 %ei_{p}_{u}_{e}')
                ins(f'store half %eh_{p}_{u}_{e}, ptr addrspace(1) %egptr_{p}_{u}_{e}, align 2')
                ins(f'br label %ee_{p}_{u}_{e}')
                a(f'ee_{p}_{u}_{e}:')
            ins(f'br label %ce_{p}_{u}')
            a(f'ce_{p}_{u}:')
        if p == 0:
            ins('br label %part1_check')
        else:
            ins('br label %epi_done')
    a('epi_done:')
    ins('ret void')
    a('}')
    # Prefix every new value/label with mx_ to avoid collisions with the base shim.
    local_prefixes = (
        'eacc_', 'm64', 'lwave', 'lbase', 'm7', 'mal', 'srow_', 'srow2_', 'p1live',
        'tl_', 'tb_', 'soff_', 'wsptr_', 'rsptr_', 'vf_', 'vh_', 'flat_', 'tr_', 'ch_', 'lt_',
        'col_', 'lok_', 'cok_', 'ok_', 'col64_', 'rop_', 'dst_', 'dstok_', 'rb_',
        'ch8_', 'r0_', 'rok_', 'spoff', 'r8_', 'rfull_', 'vecok_', 'vraw_', 'vhalf_',
        'dst64_', 'r64_', 'gbase_', 'gidx_', 'gptr_', 'er_', 'erok_', 'eoff_', 'eptr_',
        'eh_', 'edst64_', 'er64_', 'eb_', 'ei_', 'egptr_',
    )
    label_prefixes = ('part0', 'part1', 'wj', 'epi_done', 'ro_', 'ce_', 'st_', 'rowst_',
                      'vst_', 'scl_', 'es_', 'ee_')
    def ren(m):
        name = m.group(1)
        if any(name.startswith(pfx) for pfx in local_prefixes):
            return '%mx_' + name
        if any(name.startswith(pfx) for pfx in label_prefixes):
            return '%mx_' + name
        return m.group(0)
    for idx in range(prefix_len, len(L)):
        line = L[idx]
        if line.endswith(':') and not line.startswith(' '):
            for pfx in label_prefixes:
                if line.startswith(pfx):
                    line = 'mx_' + line
                    break
        else:
            line = re.sub(r'%([A-Za-z0-9_.]+)', ren, line)
        L[idx] = line
    return '\n'.join(L)


def q5kf16_moe_tile_h_shim():
    return _half_scatter_epilogue_variant(_down_f16_reg_shim_prefix('q5k'),
                                          '__vein_gpu_q5kf16_moe_tile_h',
                                          '__vein_q5kf16_reg_lds', keep_lds=True)


def q6kf16_moe_tile_h_shim():
    return _half_scatter_epilogue_variant(_down_f16_reg_shim_prefix('q6k'),
                                          '__vein_gpu_q6kf16_moe_tile_h',
                                          '__vein_q6kf16_reg_lds', keep_lds=True)


def q5kf16_moe_panel_h_shim():
    return _half_scatter_epilogue_variant(_down_f16_reg_shim_prefix('q5k', panel=True),
                                          '__vein_gpu_q5kf16_moe_panel_h',
                                          '__vein_q5kf16_panel_lds', keep_lds=True)


def q6kf16_moe_panel_h_shim():
    return _half_scatter_epilogue_variant(_down_f16_reg_shim_prefix('q6k', panel=True),
                                          '__vein_gpu_q6kf16_moe_panel_h',
                                          '__vein_q6kf16_panel_lds', keep_lds=True)


def q4kf16_pair_mapped_swiglu_h_shim():
    return q4kf16_pair_swiglu_h_shim(mapped=True)


def q4kf16_pair_panel_swiglu_h_shim():
    return q4kf16_pair_swiglu_h_shim(mapped=True, panel=True)


def q5kf16_pair_swiglu_h_shim(mapped=False):
    return q4kf16_pair_swiglu_h_shim(mapped=mapped, q5=True)


def q5kf16_pair_mapped_swiglu_h_shim():
    return q4kf16_pair_swiglu_h_shim(mapped=True, q5=True)


def q5kf16_pair_panel_swiglu_h_shim():
    return q4kf16_pair_swiglu_h_shim(mapped=True, q5=True, panel=True)


def q4kf16_tile_half_shim():
    return _half_output_variant(q4kf16_tile_shim(), '__vein_gpu_q4kf16_tile', '__vein_q4kf16_lds')


def q4kf16_gate_up_swiglu_h_shim():
    return q4kf16_pair_swiglu_h_shim()


def q5kf16_tile_half_shim():
    return _half_output_variant(q5kf16_tile_shim(), '__vein_gpu_q5kf16_tile', '__vein_q5kf16_lds')


def q6kf16_tile_half_shim():
    return _half_output_variant(q6kf16_tile_shim(), '__vein_gpu_q6kf16_tile', '__vein_q6kf16_lds')


def q4kf16_tile_shim(fused_gate_up=False):
    """LLVM shim for workgroup-level 256x64 Q4_K x F16 WMMA tile (256 threads / 8 waves, gfx1151).
    When fused_gate_up=True, computes a 128x64 fused gate+up+SwiGLU tile with transposed [n, m] F16 output."""
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)

    lds = '@__vein_q4kf16_gu_lds' if fused_gate_up else '@__vein_q4kf16_lds'

    # 18560 B LDS: s_codes (8192 B = 256x2 uint4) + s_scale (2048 B = 2x256 u32)
    #              + s_act (8320 B = 8x65 uint4)
    a(f'{lds} = internal addrspace(3) global [18560 x i8] undef, align 16')
    if fused_gate_up:
        a('define internal void @__vein_gpu_q4kf16_gate_up_swiglu_h(i64 %a_gate, i64 %a_up, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {')
    else:
        a('define internal void @__vein_gpu_q4kf16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %active, label %ret_empty')
    a('ret_empty:')
    ins('ret void')
    a('active:')
    for j in range(4):
        ins(f'%jlgt{j} = icmp sgt i32 %live_j, {j}')
    ins('%live_rows = shl i32 %live_j, 4')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%lane = and i32 %tid, 31')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%half_id = lshr i32 %lane, 4')
    ins('%nq = ashr i32 %k, 8')
    ins('%nstage = shl i32 %nq, 2')
    if fused_gate_up:
        ins('%al_gate = inttoptr i64 %a_gate to ptr addrspace(1)')
        ins('%al_up = inttoptr i64 %a_up to ptr addrspace(1)')
    else:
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
    # (for fused_gate_up: u=0 fetches a_gate[row0 + f_row0], u=1 fetches a_up[row0 + f_row0] into LDS rows 0..127 / 128..255)
    ins('%f_row0 = lshr i32 %tid, 1')
    ins('%f_c = and i32 %tid, 1')
    ins('%f_c256 = shl i32 %f_c, 8')
    for u in (0, 1):
        ins(f'%f_row_u{u} = add i32 %f_row0, {u * 128}')
        if fused_gate_up:
            ins(f'%fr_u{u} = add i32 %row0, %f_row0')
        else:
            ins(f'%fr_u{u} = add i32 %row0, %f_row_u{u}')
        ins(f'%f_live_u{u} = icmp slt i32 %fr_u{u}, %m')
        ins(f'%fr_safe_u{u} = select i1 %f_live_u{u}, i32 %fr_u{u}, i32 0')
        ins(f'%fr64_u{u} = zext i32 %fr_safe_u{u} to i64')
        ins(f'%f_row_off_u{u} = mul i64 %fr64_u{u}, %q4row')
        base_ptr = ('%al_gate' if u == 0 else '%al_up') if fused_gate_up else '%al'
        ins(f'%f_base_u{u} = getelementptr i8, ptr addrspace(1) {base_ptr}, i64 %f_row_off_u{u}')
        # Swizzled s_codes write pointer
        ins(f'%f_sw_bit_u{u} = lshr i32 %f_row_u{u}, 2')
        ins(f'%f_sw_b_u{u} = and i32 %f_sw_bit_u{u}, 1')
        ins(f'%f_sw_c_u{u} = xor i32 %f_c, %f_sw_b_u{u}')
        ins(f'%f_row2_u{u} = shl i32 %f_row_u{u}, 1')
        ins(f'%f_sw_idx_u{u} = or i32 %f_row2_u{u}, %f_sw_c_u{u}')
        ins(f'%s_codes_wr_u{u} = getelementptr <4 x i32>, ptr addrspace(3) {lds}, i32 %f_sw_idx_u{u}')
        # s_scale write pointer (offset 8192 + (f_c*256 + f_row_u)*4)
        ins(f'%sc_idx_u{u} = add i32 %f_c256, %f_row_u{u}')
        ins(f'%sc_b4_u{u} = shl i32 %sc_idx_u{u}, 2')
        ins(f'%sc_boff_u{u} = add i32 8192, %sc_b4_u{u}')
        ins(f'%s_scale_wr_u{u} = getelementptr i8, ptr addrspace(3) {lds}, i32 %sc_boff_u{u}')

    # Activation fetch setup: 2 x 16-byte chunks per thread -> 64 tokens x 64 halfs
    for i in (0, 1):
        ins(f'%achk{i} = add i32 %tid, {i * 256}')
        ins(f'%at{i} = lshr i32 %achk{i}, 3')
        ins(f'%asub{i} = and i32 %achk{i}, 7')
        ins(f'%acol{i} = add i32 %col0, %at{i}')
        ins(f'%acol_in{i} = icmp slt i32 %acol{i}, %n')
        ins(f'%at_in{i} = icmp slt i32 %at{i}, %live_rows')
        ins(f'%alive{i} = and i1 %acol_in{i}, %at_in{i}')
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
        ins(f'%s_act_wr{i} = getelementptr i8, ptr addrspace(3) {lds}, i32 %act_boff{i}')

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
        ins(f'%s_codes_rd_u{u} = getelementptr <4 x i32>, ptr addrspace(3) {lds}, i32 %c_idx_u{u}')
        ins(f'%c_row4_u{u} = shl i32 %c_row_u{u}, 2')
        ins(f'%c_sc0_off_u{u} = add i32 8192, %c_row4_u{u}')
        ins(f'%c_sc1_off_u{u} = add i32 9216, %c_row4_u{u}')  # 8192 + 256*4
        ins(f'%s_scale_rd0_u{u} = getelementptr i8, ptr addrspace(3) {lds}, i32 %c_sc0_off_u{u}')
        ins(f'%s_scale_rd1_u{u} = getelementptr i8, ptr addrspace(3) {lds}, i32 %c_sc1_off_u{u}')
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

        _emit_guarded_wmma_j_blocks(a, ins, kb, lds, 10240)
    ins('call void @llvm.amdgcn.sched.barrier(i32 0)')
    ins('fence syncscope("workgroup") release')
    ins('call void @llvm.amdgcn.s.barrier()')
    ins('fence syncscope("workgroup") acquire')
    ins('br label %stage_latch')

    a('stage_latch:')
    ins('br i1 %has_next, label %stage_loop, label %epilogue')

    # Epilogue
    a('epilogue:')
    for u in (0, 1):
        for j in range(4):
            ins(f'%eacc_u{u}_{j} = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u{u}_{j}_k1, %stage_latch ]')
    if fused_gate_up:
        # Fused SwiGLU epilogue: silu(gate) * up -> F16 -> LDS transpose (64x128, 272 B/col)
        # -> coalesced [n, m] row-major F16 global stores (directly feeds MoE down projection).
        ins('%neg_log2e = bitcast i32 -1078416837 to float')  # -1.0 / ln(2)
        ins('%ew16 = shl i32 %wave_id, 4')
        ins('%elrow0 = add i32 %ew16, %half_id')
        ins('%elrow0_b = shl i32 %elrow0, 1')
        for j in range(4):
            ins(f'%elcol_{j} = add i32 %sub_lane, {j * 16}')
            ins(f'%elcol_b_{j} = mul i32 %elcol_{j}, 272')
            ins(f'%elbase_{j} = add i32 %elcol_b_{j}, %elrow0_b')
            for i in range(8):
                ins(f'%eg_{j}_{i} = extractelement <8 x float> %eacc_u0_{j}, i32 {i}')
                ins(f'%eu_{j}_{i} = extractelement <8 x float> %eacc_u1_{j}, i32 {i}')
                ins(f'%eng_{j}_{i} = fmul float %eg_{j}_{i}, %neg_log2e')
                ins(f'%eex_{j}_{i} = call float @llvm.exp2.f32(float %eng_{j}_{i})')
                ins(f'%eden_{j}_{i} = fadd float 1.0, %eex_{j}_{i}')
                ins(f'%esig_{j}_{i} = fdiv float %eg_{j}_{i}, %eden_{j}_{i}')
                ins(f'%esw_{j}_{i} = fmul float %esig_{j}_{i}, %eu_{j}_{i}')
                ins(f'%eh_{j}_{i} = fptrunc float %esw_{j}_{i} to half')
                ins(f'%eloff_{j}_{i} = add i32 %elbase_{j}, {i * 4}')
                ins(f'%elptr_{j}_{i} = getelementptr i8, ptr addrspace(3) {lds}, i32 %eloff_{j}_{i}')
                ins(f'store half %eh_{j}_{i}, ptr addrspace(3) %elptr_{j}_{i}, align 2')
        ins('fence syncscope("workgroup") release')
        ins('call void @llvm.amdgcn.s.barrier()')
        ins('fence syncscope("workgroup") acquire')
        ins('%m64 = zext i32 %m to i64')
        ins('%m_and7 = and i32 %m, 7')
        ins('%m_al8 = icmp eq i32 %m_and7, 0')
        for c in range(4):
            ins(f'%chk_{c} = add i32 %tid, {c * 256}')
            ins(f'%lc_{c} = lshr i32 %chk_{c}, 4')
            ins(f'%lr8_{c} = and i32 %chk_{c}, 15')
            ins(f'%lr_{c} = shl i32 %lr8_{c}, 3')
            ins(f'%gc_{c} = add i32 %col0, %lc_{c}')
            ins(f'%gr_{c} = add i32 %row0, %lr_{c}')
            ins(f'%gc_n_{c} = icmp slt i32 %gc_{c}, %n')
            ins(f'%gc_ok_{c} = and i1 %jlgt{c}, %gc_n_{c}')
            ins(f'br i1 %gc_ok_{c}, label %st_c{c}, label %st_c{c}_end')
            a(f'st_c{c}:')
            ins(f'%lds_c{c}_row = mul i32 %lc_{c}, 272')
            ins(f'%lds_c{c}_off = shl i32 %lr8_{c}, 4')
            ins(f'%lds_c{c}_boff = add i32 %lds_c{c}_row, %lds_c{c}_off')
            ins(f'%gc64_{c} = zext i32 %gc_{c} to i64')
            ins(f'%gy_row_{c} = mul i64 %gc64_{c}, %m64')
            ins(f'%gr64_{c} = zext i32 %gr_{c} to i64')
            ins(f'%gy_idx_{c} = add i64 %gy_row_{c}, %gr64_{c}')
            ins(f'%gr_end_{c} = add i32 %gr_{c}, 7')
            ins(f'%gr_full_{c} = icmp slt i32 %gr_end_{c}, %m')
            ins(f'%st_fast_{c} = and i1 %m_al8, %gr_full_{c}')
            ins(f'br i1 %st_fast_{c}, label %st_fast_c{c}, label %st_slow_c{c}')
            a(f'st_fast_c{c}:')
            ins(f'%sptr_f_{c} = getelementptr i8, ptr addrspace(3) {lds}, i32 %lds_c{c}_boff')
            ins(f'%sv_f_{c} = load <4 x i32>, ptr addrspace(3) %sptr_f_{c}, align 16')
            ins(f'%yptr_f_{c} = getelementptr half, ptr addrspace(1) %yl, i64 %gy_idx_{c}')
            ins(f'store <4 x i32> %sv_f_{c}, ptr addrspace(1) %yptr_f_{c}, align 16')
            ins(f'br label %st_c{c}_end')
            a(f'st_slow_c{c}:')
            for t in range(8):
                ins(f'%grt_{c}_{t} = add i32 %gr_{c}, {t}')
                ins(f'%grt_ok_{c}_{t} = icmp slt i32 %grt_{c}_{t}, %m')
                ins(f'br i1 %grt_ok_{c}_{t}, label %st_s_{c}_{t}, label %st_n_{c}_{t}')
                a(f'st_s_{c}_{t}:')
                ins(f'%sloff_{c}_{t} = add i32 %lds_c{c}_boff, {t * 2}')
                ins(f'%slptr_{c}_{t} = getelementptr i8, ptr addrspace(3) {lds}, i32 %sloff_{c}_{t}')
                ins(f'%shv_{c}_{t} = load half, ptr addrspace(3) %slptr_{c}_{t}, align 2')
                ins(f'%syidx_{c}_{t} = add i64 %gy_idx_{c}, {t}')
                ins(f'%syptr_{c}_{t} = getelementptr half, ptr addrspace(1) %yl, i64 %syidx_{c}_{t}')
                ins(f'store half %shv_{c}_{t}, ptr addrspace(1) %syptr_{c}_{t}, align 2')
                ins(f'br label %st_n_{c}_{t}')
                a(f'st_n_{c}_{t}:')
            ins(f'br label %st_c{c}_end')
            a(f'st_c{c}_end:')
        ins('ret void')
        a('}')
        return '\n'.join(L)

    # Standard dense/MoE epilogue: coalesced 64-byte row stores with interior fast path (no per-row mul/branch)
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
        ins(f'%ecol_n{j} = icmp slt i32 %ecol{j}, %n')
        ins(f'%ecol_ok{j} = and i1 %jlgt{j}, %ecol_n{j}')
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


def q4kf16_pair_swiglu_h_shim(mapped=False, q5=False, panel=False):
    """LLVM shim for paired Q4_K/Q5_K gate/up + SwiGLU over 128-token tiles (gfx1151).

    256 threads / 8 waves; each wave owns 8 gate+up row pairs interleaved in one
    16-row WMMA A tile (rows 0..7 gate, 8..15 matching up). A block computes a
    64-row x 128-token tile: grid x = ceil(m / 64), grid y = 128-token tiles.
    Weights stay in registers (one 16-byte chunk per lane per nibble group),
    activations are the only LDS stage ([8][129] uint4). Output is [n, m] F16
    or compact rows_out slots when mapped.
    """
    L = []
    a = L.append
    def ins(t):
        a('  ' + t)
    def bar():
        # Wait LDS traffic only; keep outstanding global prefetches in flight.
        ins('call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()')
        ins('call void @llvm.amdgcn.s.barrier()')
        ins('call void asm sideeffect "", "~{memory}"()')

    assert not panel or mapped
    base = 'q5kf16' if q5 else 'q4kf16'
    mod = '_panel' if panel else ('_mapped' if mapped else '')
    lds = f'@__vein_{base}_pair{mod}_lds'
    a(f'{lds} = internal addrspace(3) global [18432 x i8] undef, align 16')
    fn = f'__vein_gpu_{base}_pair{mod}_swiglu_h'
    extra = 'i64 %rows_in, i64 %rows_out, ' if mapped else ''
    block_bytes = 176 if q5 else 144
    code_base = 3 if q5 else 1
    a(f'define internal void @{fn}(i64 %a_gate, i64 %a_up, i64 %b, i64 %y, {extra}i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {{')
    a('entry:')
    ins('%m_ok = icmp sgt i32 %m, 0')
    ins('%n_ok = icmp sgt i32 %n, 0')
    ins('%mn_ok = and i1 %m_ok, %n_ok')
    ins('br i1 %mn_ok, label %setup, label %ret_empty')
    a('ret_empty:')
    ins('ret void')

    a('setup:')
    ins('%wave_id = lshr i32 %tid, 5')
    ins('%sub_lane = and i32 %tid, 15')
    ins('%t4 = lshr i32 %tid, 4')
    ins('%half_id = and i32 %t4, 1')
    ins('%pair = and i32 %sub_lane, 7')
    ins('%is_up_i = ashr i32 %sub_lane, 3')
    ins('%is_up = icmp ne i32 %is_up_i, 0')
    ins('%w8 = shl i32 %wave_id, 3')
    ins('%r_base = add i32 %row0, %w8')
    ins('%r = add i32 %r_base, %pair')
    ins('%r_live = icmp slt i32 %r, %m')
    ins('%r_safe = select i1 %r_live, i32 %r, i32 0')
    ins('%sl1 = and i32 %sub_lane, 1')
    ins('%f_c = xor i32 %half_id, %sl1')
    ins('%nq = ashr i32 %k, 8')
    ins('%nq_ok = icmp sgt i32 %nq, 0')
    ins('%nq64 = zext i32 %nq to i64')
    ins(f'%q4row = mul i64 %nq64, {block_bytes}')
    ins('%f_c16 = shl i32 %f_c, 4')
    ins('%r64 = zext i32 %r_safe to i64')
    ins('%row_off = mul i64 %r64, %q4row')
    ins('%wbase_i = select i1 %is_up, i64 %a_up, i64 %a_gate')
    ins('%wbase = inttoptr i64 %wbase_i to ptr addrspace(1)')
    ins('%wrow = getelementptr i8, ptr addrspace(1) %wbase, i64 %row_off')
    ins('%m64 = zext i32 %m to i64')
    ins('%k64 = zext i32 %k to i64')
    ins('%brow = shl i64 %k64, 1')
    ins('%bl = inttoptr i64 %b to ptr addrspace(1)')
    ins('%yl = inttoptr i64 %y to ptr addrspace(1)')
    if mapped:
        ins('%ril = inttoptr i64 %rows_in to ptr addrspace(1)')
        if not panel:
            ins('%rol = inttoptr i64 %rows_out to ptr addrspace(1)')
    ins('%live_rows = shl i32 %live_j, 4')
    if panel:
        ins('%col0_64 = zext i32 %col0 to i64')
        ins('%col0m = mul i64 %col0_64, %m64')
        ins('%panel_idx = lshr i32 %row0, 6')
        ins('%panel_row_base = mul i32 %panel_idx, %live_rows')
    for j in range(8):
        ins(f'%jlgt{j} = icmp sgt i32 %live_j, {j}')
    ins('%magic2 = bitcast i32 -469703680 to <2 x half>')
    ins('%neg_log2e = bitcast i32 -1078416837 to float')
    ins('%m_and7 = and i32 %m, 7')
    ins('%m_al8 = icmp eq i32 %m_and7, 0')

    for i in range(4):
        ins(f'%achk{i} = add i32 %tid, {i * 256}')
        ins(f'%at{i} = lshr i32 %achk{i}, 3')
        ins(f'%asub{i} = and i32 %achk{i}, 7')
        ins(f'%gcol{i} = add i32 %col0, %at{i}')
        ins(f'%gn{i} = icmp slt i32 %gcol{i}, %n')
        ins(f'%lt{i} = icmp slt i32 %at{i}, %live_rows')
        ins(f'%inok{i} = and i1 %gn{i}, %lt{i}')
        if mapped:
            ins(f'%ridx{i} = select i1 %inok{i}, i32 %gcol{i}, i32 0')
            ins(f'%ridx64_{i} = zext i32 %ridx{i} to i64')
            ins(f'%rmap{i} = getelementptr i32, ptr addrspace(1) %ril, i64 %ridx64_{i}')
            ins(f'%rsrc{i} = load i32, ptr addrspace(1) %rmap{i}, align 4')
            ins(f'%rsrc_ok{i} = icmp sge i32 %rsrc{i}, 0')
            ins(f'%alive{i} = and i1 %inok{i}, %rsrc_ok{i}')
            ins(f'%tsafe{i} = select i1 %alive{i}, i32 %rsrc{i}, i32 0')
        else:
            ins(f'%alive{i} = and i1 %gn{i}, %lt{i}')
            ins(f'%tsafe{i} = select i1 %alive{i}, i32 %gcol{i}, i32 0')
        ins(f'%ts64_{i} = zext i32 %tsafe{i} to i64')
        ins(f'%boff{i} = mul i64 %ts64_{i}, %brow')
        ins(f'%asub16_{i} = shl i32 %asub{i}, 4')
        ins(f'%asub64_{i} = zext i32 %asub16_{i} to i64')
        ins(f'%aoff{i} = add i64 %boff{i}, %asub64_{i}')
        ins(f'%aptr{i} = getelementptr i8, ptr addrspace(1) %bl, i64 %aoff{i}')
        ins(f'%aplane{i} = mul i32 %asub{i}, 129')
        ins(f'%aslot{i} = add i32 %aplane{i}, %at{i}')
        ins(f'%aslotb{i} = shl i32 %aslot{i}, 4')
        ins(f'%asptr{i} = getelementptr i8, ptr addrspace(3) {lds}, i32 %aslotb{i}')

    ins('br i1 %nq_ok, label %preload, label %epilogue')

    def emit_weight_loads(prefix, sb_operand):
        ins(f'%{prefix}_sb_off = mul i32 {sb_operand}, {block_bytes}')
        ins(f'%{prefix}_sb64 = zext i32 %{prefix}_sb_off to i64')
        ins(f'%{prefix}_hptr = getelementptr i8, ptr addrspace(1) %wrow, i64 %{prefix}_sb64')
        ins(f'%{prefix}_hdr = load <4 x i32>, ptr addrspace(1) %{prefix}_hptr, align 16')
        if q5:
            ins(f'%{prefix}_qh_off = add i32 %f_c16, 16')
            ins(f'%{prefix}_qh64 = zext i32 %{prefix}_qh_off to i64')
            ins(f'%{prefix}_qh_coff = add i64 %{prefix}_sb64, %{prefix}_qh64')
            ins(f'%{prefix}_qhptr = getelementptr i8, ptr addrspace(1) %wrow, i64 %{prefix}_qh_coff')
            ins(f'%{prefix}_qh = load <4 x i32>, ptr addrspace(1) %{prefix}_qhptr, align 16')
        for g in range(4):
            ins(f'%{prefix}_chk{g} = add i32 %f_c, {code_base + 2 * g}')
            ins(f'%{prefix}_cb{g} = shl i32 %{prefix}_chk{g}, 4')
            ins(f'%{prefix}_cb64_{g} = zext i32 %{prefix}_cb{g} to i64')
            ins(f'%{prefix}_coff{g} = add i64 %{prefix}_sb64, %{prefix}_cb64_{g}')
            ins(f'%{prefix}_cptr{g} = getelementptr i8, ptr addrspace(1) %wrow, i64 %{prefix}_coff{g}')
            ins(f'%{prefix}_code{g} = load <4 x i32>, ptr addrspace(1) %{prefix}_cptr{g}, align 16')

    def emit_act_loads(prefix, st_operand):
        ins(f'%{prefix}_stb = mul i32 {st_operand}, 128')
        ins(f'%{prefix}_st64 = zext i32 %{prefix}_stb to i64')
        for i in range(4):
            p = f'{prefix}_a{i}'
            ins(f'br i1 %alive{i}, label %{p}_ld, label %{p}_sk')
            a(f'{p}_ld:')
            ins(f'%{prefix}_aptr{i} = getelementptr i8, ptr addrspace(1) %aptr{i}, i64 %{prefix}_st64')
            ins(f'%{prefix}_ald{i} = load <4 x i32>, ptr addrspace(1) %{prefix}_aptr{i}, align 16')
            ins(f'br label %{p}_join')
            a(f'{p}_sk:')
            ins(f'br label %{p}_join')
            a(f'{p}_join:')
            ins(f'%{prefix}_ad{i} = phi <4 x i32> [ %{prefix}_ald{i}, %{p}_ld ], [ zeroinitializer, %{p}_sk ]')
        ins(f'br label %{prefix}_done')
        a(f'{prefix}_done:')

    def emit_scale_decode(prefix, g):
        ins(f'%{prefix}_h0 = extractelement <4 x i32> %raw_hdr, i32 0')
        ins(f'%{prefix}_h1 = extractelement <4 x i32> %raw_hdr, i32 1')
        ins(f'%{prefix}_h2 = extractelement <4 x i32> %raw_hdr, i32 2')
        ins(f'%{prefix}_h3 = extractelement <4 x i32> %raw_hdr, i32 3')
        ins(f'%{prefix}_sb32 = add i32 %f_c, {2 * g}')
        ins(f'%{prefix}_sb3 = and i32 %{prefix}_sb32, 3')
        ins(f'%{prefix}_sh = shl i32 %{prefix}_sb3, 3')
        ins(f'%{prefix}_scb = lshr i32 %{prefix}_h1, %{prefix}_sh')
        ins(f'%{prefix}_mnb = lshr i32 %{prefix}_h2, %{prefix}_sh')
        ins(f'%{prefix}_pk = lshr i32 %{prefix}_h3, %{prefix}_sh')
        ins(f'%{prefix}_sclo = and i32 %{prefix}_scb, 63')
        ins(f'%{prefix}_mnlo = and i32 %{prefix}_mnb, 63')
        ins(f'%{prefix}_pklo = and i32 %{prefix}_pk, 15')
        ins(f'%{prefix}_sctop = and i32 %{prefix}_scb, 192')
        ins(f'%{prefix}_sctop2 = lshr i32 %{prefix}_sctop, 2')
        ins(f'%{prefix}_schi = or i32 %{prefix}_pklo, %{prefix}_sctop2')
        ins(f'%{prefix}_pkhi4 = lshr i32 %{prefix}_pk, 4')
        ins(f'%{prefix}_pkhi = and i32 %{prefix}_pkhi4, 15')
        ins(f'%{prefix}_mntop = and i32 %{prefix}_mnb, 192')
        ins(f'%{prefix}_mntop2 = lshr i32 %{prefix}_mntop, 2')
        ins(f'%{prefix}_mnhi = or i32 %{prefix}_pkhi, %{prefix}_mntop2')
        ins(f'%{prefix}_ishi = icmp uge i32 %{prefix}_sb32, 4')
        ins(f'%{prefix}_sci = select i1 %{prefix}_ishi, i32 %{prefix}_schi, i32 %{prefix}_sclo')
        ins(f'%{prefix}_mni = select i1 %{prefix}_ishi, i32 %{prefix}_mnhi, i32 %{prefix}_mnlo')
        ins(f'%{prefix}_d16 = trunc i32 %{prefix}_h0 to i16')
        ins(f'%{prefix}_dh = bitcast i16 %{prefix}_d16 to half')
        ins(f'%{prefix}_df = fpext half %{prefix}_dh to float')
        ins(f'%{prefix}_h0hi = lshr i32 %{prefix}_h0, 16')
        ins(f'%{prefix}_dm16 = trunc i32 %{prefix}_h0hi to i16')
        ins(f'%{prefix}_dmh = bitcast i16 %{prefix}_dm16 to half')
        ins(f'%{prefix}_dmf = fpext half %{prefix}_dmh to float')
        ins(f'%{prefix}_scf = uitofp i32 %{prefix}_sci to float')
        ins(f'%{prefix}_mnf = uitofp i32 %{prefix}_mni to float')
        ins(f'%{prefix}_scalef = fmul float %{prefix}_df, %{prefix}_scf')
        ins(f'%{prefix}_offf = fmul float %{prefix}_dmf, %{prefix}_mnf')
        ins(f'%{prefix}_negoff = fneg float %{prefix}_offf')
        ins(f'%{prefix}_scalelv = select i1 %r_live, float %{prefix}_scalef, float 0.0')
        ins(f'%{prefix}_biaslv = select i1 %r_live, float %{prefix}_negoff, float 0.0')
        ins(f'%{prefix}_sch = fptrunc float %{prefix}_scalelv to half')
        ins(f'%{prefix}_bh = fptrunc float %{prefix}_biaslv to half')
        ins(f'%{prefix}_v0 = insertelement <2 x half> poison, half %{prefix}_sch, i32 0')
        ins(f'%{prefix}_v1 = insertelement <2 x half> %{prefix}_v0, half %{prefix}_bh, i32 1')
        ins(f'%{prefix}_scale = bitcast <2 x half> %{prefix}_v1 to i32')

    # preload superblock 0 + stage 0 activations
    a('preload:')
    emit_weight_loads('init', '0')
    emit_act_loads('init', '0')
    ins('br label %sb_loop')

    a('sb_loop:')
    ins('%sb = phi i32 [ 0, %init_done ], [ %sb1, %sb_latch ]')
    ins('%raw_hdr = phi <4 x i32> [ %init_hdr, %init_done ], [ %nx_hdr, %sb_latch ]')
    if q5:
        ins('%raw_qh = phi <4 x i32> [ %init_qh, %init_done ], [ %nx_qh, %sb_latch ]')
    for g in range(4):
        ins(f'%raw_code{g} = phi <4 x i32> [ %init_code{g}, %init_done ], [ %nx_code{g}, %sb_latch ]')
    for i in range(4):
        ins(f'%adG0_{i} = phi <4 x i32> [ %init_ad{i}, %init_done ], [ %nx_ad{i}, %sb_latch ]')
    for j in range(8):
        ins(f'%acc_in_{j} = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_{j}, %sb_latch ]')
    ins('%sb4 = shl i32 %sb, 2')

    acc_cur = [f'%acc_in_{j}' for j in range(8)]
    stage_ad = [f'%adG0_{i}' for i in range(4)]
    for g in range(4):
        emit_scale_decode(f'g{g}', g)
        for i in range(4):
            ins(f'store <4 x i32> {stage_ad[i]}, ptr addrspace(3) %asptr{i}, align 16')
        bar()
        if g < 3:
            ins(f'%stg{g} = add i32 %sb4, {g + 1}')
            emit_act_loads(f'pf{g}', f'%stg{g}')
            stage_ad = [f'%pf{g}_ad{i}' for i in range(4)]
        else:
            ins('%sb1 = add i32 %sb, 1')
            ins('%has_next = icmp slt i32 %sb1, %nq')
            ins('br i1 %has_next, label %pf3_next, label %pf3_skip')
            a('pf3_next:')
            emit_weight_loads('nxw', '%sb1')
            ins('%sb1_4 = shl i32 %sb1, 2')
            emit_act_loads('nxa', '%sb1_4')
            ins('br label %pf3_merge')
            a('pf3_skip:')
            ins('br label %pf3_merge')
            a('pf3_merge:')
            ins('%nx_hdr = phi <4 x i32> [ %nxw_hdr, %nxa_done ], [ %raw_hdr, %pf3_skip ]')
            if q5:
                ins('%nx_qh = phi <4 x i32> [ %nxw_qh, %nxa_done ], [ %raw_qh, %pf3_skip ]')
            for gg in range(4):
                ins(f'%nx_code{gg} = phi <4 x i32> [ %nxw_code{gg}, %nxa_done ], [ %raw_code{gg}, %pf3_skip ]')
            for i in range(4):
                ins(f'%nx_ad{i} = phi <4 x i32> [ %nxa_ad{i}, %nxa_done ], [ {stage_ad[i]}, %pf3_skip ]')

        own_scale = f'%g{g}_scale'
        ins(f'%g{g}_peer_scale = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 {own_scale}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
        if q5:
            for qwi in range(4):
                ins(f'%g{g}_qhw{qwi} = extractelement <4 x i32> %raw_qh, i32 {qwi}')
        for kb in (0, 1):
            eq = f'%g{g}k{kb}_eq'
            ins(f'{eq} = icmp eq i32 %f_c, {kb}')
            sb_sel = f'%g{g}k{kb}_sb'
            ins(f'{sb_sel} = select i1 {eq}, i32 {own_scale}, i32 %g{g}_peer_scale')
            sb_h = f'%g{g}k{kb}_sbh'
            ins(f'{sb_h} = bitcast i32 {sb_sel} to <2 x half>')
            s2 = f'%g{g}k{kb}_s2'
            b2 = f'%g{g}k{kb}_b2'
            ins(f'{s2} = shufflevector <2 x half> {sb_h}, <2 x half> poison, <2 x i32> <i32 0, i32 0>')
            ins(f'{b2} = shufflevector <2 x half> {sb_h}, <2 x half> poison, <2 x i32> <i32 1, i32 1>')
            prev_own = 'poison'
            prev_peer = 'poison'
            if q5:
                sb32 = 2 * g + kb
            for wi in range(4):
                w = f'%g{g}k{kb}_w{wi}'
                ins(f'{w} = extractelement <4 x i32> %raw_code{g}, i32 {wi}')
                if kb == 0:
                    nib = f'%g{g}k{kb}_n{wi}'
                    ins(f'{nib} = and i32 {w}, 252645135')
                else:
                    ws = f'%g{g}k{kb}_ws{wi}'
                    nib = f'%g{g}k{kb}_n{wi}'
                    ins(f'{ws} = lshr i32 {w}, 4')
                    ins(f'{nib} = and i32 {ws}, 252645135')
                if q5:
                    qh_src = f'%g{g}_qhw{wi}'
                    if sb32:
                        qhs = f'%g{g}k{kb}_qhs{wi}'
                        ins(f'{qhs} = lshr i32 {qh_src}, {sb32}')
                        qh_src = qhs
                    qhm = f'%g{g}k{kb}_qhm{wi}'
                    ins(f'{qhm} = and i32 {qh_src}, 16843009')
                    qhsh = f'%g{g}k{kb}_qhsh{wi}'
                    ins(f'{qhsh} = shl i32 {qhm}, 4')
                    cw = f'%g{g}k{kb}_cw{wi}'
                    ins(f'{cw} = or i32 {nib}, {qhsh}')
                    perm_src = cw
                else:
                    perm_src = nib
                p0 = f'%g{g}k{kb}_p0_{wi}'
                p1 = f'%g{g}k{kb}_p1_{wi}'
                ins(f'{p0} = call i32 @llvm.amdgcn.perm(i32 {perm_src}, i32 1684300900, i32 17104900)')
                ins(f'{p1} = call i32 @llvm.amdgcn.perm(i32 {perm_src}, i32 1684300900, i32 50790918)')
                p0h = f'%g{g}k{kb}_p0h{wi}'
                p1h = f'%g{g}k{kb}_p1h{wi}'
                ins(f'{p0h} = bitcast i32 {p0} to <2 x half>')
                ins(f'{p1h} = bitcast i32 {p1} to <2 x half>')
                q0 = f'%g{g}k{kb}_q0_{wi}'
                q1 = f'%g{g}k{kb}_q1_{wi}'
                ins(f'{q0} = fadd <2 x half> {p0h}, %magic2')
                ins(f'{q1} = fadd <2 x half> {p1h}, %magic2')
                h0 = f'%g{g}k{kb}_h0_{wi}'
                h1 = f'%g{g}k{kb}_h1_{wi}'
                ins(f'{h0} = call <2 x half> @llvm.fma.v2f16(<2 x half> {q0}, <2 x half> {s2}, <2 x half> {b2})')
                ins(f'{h1} = call <2 x half> @llvm.fma.v2f16(<2 x half> {q1}, <2 x half> {s2}, <2 x half> {b2})')
                u0 = f'%g{g}k{kb}_u0_{wi}'
                u1 = f'%g{g}k{kb}_u1_{wi}'
                ins(f'{u0} = bitcast <2 x half> {h0} to i32')
                ins(f'{u1} = bitcast <2 x half> {h1} to i32')
                if wi == 0:
                    ins(f'%g{g}k{kb}_a0_{wi} = insertelement <8 x i32> poison, i32 {u0}, i32 {2 * wi}')
                else:
                    ins(f'%g{g}k{kb}_a0_{wi} = insertelement <8 x i32> {prev_own}, i32 {u0}, i32 {2 * wi}')
                ins(f'%g{g}k{kb}_a1_{wi} = insertelement <8 x i32> %g{g}k{kb}_a0_{wi}, i32 {u1}, i32 {2 * wi + 1}')
                prev_own = f'%g{g}k{kb}_a1_{wi}'
                pu0 = f'%g{g}k{kb}_pu0_{wi}'
                pu1 = f'%g{g}k{kb}_pu1_{wi}'
                ins(f'{pu0} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 {u0}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                ins(f'{pu1} = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 {u1}, i32 1985229328, i32 -19088744, i1 true, i1 false)')
                if wi == 0:
                    ins(f'%g{g}k{kb}_p0s_{wi} = insertelement <8 x i32> poison, i32 {pu0}, i32 {2 * wi}')
                else:
                    ins(f'%g{g}k{kb}_p0s_{wi} = insertelement <8 x i32> {prev_peer}, i32 {pu0}, i32 {2 * wi}')
                ins(f'%g{g}k{kb}_p1s_{wi} = insertelement <8 x i32> %g{g}k{kb}_p0s_{wi}, i32 {pu1}, i32 {2 * wi + 1}')
                prev_peer = f'%g{g}k{kb}_p1s_{wi}'
            a_lo = f'%g{g}k{kb}_alo'
            a_hi = f'%g{g}k{kb}_ahi'
            ins(f'{a_lo} = bitcast <8 x i32> {prev_own} to <16 x half>')
            ins(f'{a_hi} = bitcast <8 x i32> {prev_peer} to <16 x half>')
            for j in range(8):
                p = f'g{g}k{kb}j{j}'
                prev_acc = acc_cur[j]
                ins(f'br i1 %jlgt{j}, label %{p}_act, label %{p}_skip')
                a(f'{p}_act:')
                vals = []
                for q in range(4):
                    idx = f'%{p}_idx{q}'
                    ins(f'{idx} = add i32 %sub_lane, {(kb * 4 + q) * 129 + j * 16}')
                    bidx = f'%{p}_b{q}'
                    ins(f'{bidx} = shl i32 {idx}, 4')
                    ptr = f'%{p}_p{q}'
                    ins(f'{ptr} = getelementptr i8, ptr addrspace(3) {lds}, i32 {bidx}')
                    v = f'%{p}_v{q}'
                    ins(f'{v} = load <4 x i32>, ptr addrspace(3) {ptr}, align 16')
                    vals.append(v)
                lo8 = f'%{p}_lo8'
                hi8 = f'%{p}_hi8'
                ins(f'{lo8} = shufflevector <4 x i32> {vals[0]}, <4 x i32> {vals[1]}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
                ins(f'{hi8} = shufflevector <4 x i32> {vals[2]}, <4 x i32> {vals[3]}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>')
                b_lo = f'%{p}_blo'
                b_hi = f'%{p}_bhi'
                ins(f'{b_lo} = bitcast <8 x i32> {lo8} to <16 x half>')
                ins(f'{b_hi} = bitcast <8 x i32> {hi8} to <16 x half>')
                w0 = f'%{p}_w0'
                w1 = f'%{p}_w1'
                ins(f'{w0} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> {a_lo}, <16 x half> {b_lo}, <8 x float> {prev_acc})')
                ins(f'{w1} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> {a_hi}, <16 x half> {b_hi}, <8 x float> {w0})')
                ins(f'br label %{p}_join')
                a(f'{p}_skip:')
                ins(f'br label %{p}_join')
                a(f'{p}_join:')
                res = f'%acc_final_{j}' if (g == 3 and kb == 1) else f'%{p}_res'
                ins(f'{res} = phi <8 x float> [ {w1}, %{p}_act ], [ {prev_acc}, %{p}_skip ]')
                acc_cur[j] = res
        bar()

    ins('br label %sb_latch')
    a('sb_latch:')
    ins('br i1 %has_next, label %sb_loop, label %epilogue')

    a('epilogue:')
    for j in range(8):
        ins(f'%eacc_{j} = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_{j}, %sb_latch ]')
    ins('%erow_base = add i32 %w8, %half_id')
    for j in range(8):
        p = f'epi{j}'
        ins(f'br i1 %jlgt{j}, label %{p}_act, label %{p}_skip')
        a(f'{p}_act:')
        ins(f'%{p}_tok = add i32 {j * 16}, %sub_lane')
        ins(f'%{p}_tokoff = mul i32 %{p}_tok, 144')
        for l in range(4):
            gv = f'%{p}_g{l}'
            uv = f'%{p}_u{l}'
            ins(f'{gv} = extractelement <8 x float> %eacc_{j}, i32 {l}')
            ins(f'{uv} = extractelement <8 x float> %eacc_{j}, i32 {l + 4}')
            eng = f'%{p}_eng{l}'
            ins(f'{eng} = fmul float {gv}, %neg_log2e')
            eex = f'%{p}_ex{l}'
            ins(f'{eex} = call float @llvm.exp2.f32(float {eng})')
            den = f'%{p}_den{l}'
            ins(f'{den} = fadd float {eex}, 1.0')
            sig = f'%{p}_sig{l}'
            ins(f'{sig} = fdiv float {gv}, {den}')
            sw = f'%{p}_sw{l}'
            ins(f'{sw} = fmul float {sig}, {uv}')
            h = f'%{p}_h{l}'
            ins(f'{h} = fptrunc float {sw} to half')
            rowoff = f'%{p}_rowoff{l}'
            ins(f'{rowoff} = add i32 %erow_base, {2 * l}')
            ins(f'%{p}_rb{l} = shl i32 {rowoff}, 1')
            off = f'%{p}_off{l}'
            ins(f'{off} = add i32 %{p}_tokoff, %{p}_rb{l}')
            ptr = f'%{p}_ptr{l}'
            ins(f'{ptr} = getelementptr i8, ptr addrspace(3) {lds}, i32 {off}')
            ins(f'store half {h}, ptr addrspace(3) {ptr}, align 2')
        ins(f'br label %{p}_join')
        a(f'{p}_skip:')
        ins(f'br label %{p}_join')
        a(f'{p}_join:')
    bar()

    for c in range(4):
        chk = f'%st{c}_chk'
        lc = f'%st{c}_lc'
        lr8 = f'%st{c}_lr8'
        gc = f'%st{c}_gc'
        gr = f'%st{c}_gr'
        ldoff = f'%st{c}_ldsoff'
        ins(f'{chk} = add i32 %tid, {c * 256}')
        ins(f'{lc} = lshr i32 {chk}, 3')
        ins(f'{lr8} = and i32 {chk}, 7')
        ins(f'{gc} = add i32 %col0, {lc}')
        ins(f'%st{c}_gr0 = shl i32 {lr8}, 3')
        ins(f'{gr} = add i32 %st{c}_gr0, %row0')
        ins(f'%st{c}_ok1 = icmp slt i32 {lc}, %live_rows')
        ins(f'%st{c}_ok2 = icmp slt i32 {gc}, %n')
        ins(f'%st{c}_ok3 = icmp slt i32 {gr}, %m')
        ins(f'%st{c}_ok12 = and i1 %st{c}_ok1, %st{c}_ok2')
        ins(f'%st{c}_ok = and i1 %st{c}_ok12, %st{c}_ok3')
        ins(f'br i1 %st{c}_ok, label %st{c}_body, label %st{c}_end')
        a(f'st{c}_body:')
        ins(f'%st{c}_ldsoff0 = mul i32 {lc}, 144')
        ins(f'%st{c}_lr16 = shl i32 {lr8}, 4')
        ins(f'{ldoff} = add i32 %st{c}_ldsoff0, %st{c}_lr16')
        ins(f'%st{c}_gc64 = zext i32 {gc} to i64')
        if panel:
            # %st_row is the base added to %gr (or gr+t) below, so it holds
            # col0*m + (panel_idx*live_rows + lc)*64 - row0.
            ins(f'%st{c}_pr = add i32 %panel_row_base, {lc}')
            ins(f'%st{c}_pr64 = zext i32 %st{c}_pr to i64')
            ins(f'%st{c}_poff = shl i64 %st{c}_pr64, 6')
            ins(f'%st{c}_sum = add i64 %col0m, %st{c}_poff')
            ins(f'%st{c}_r0_64 = zext i32 %row0 to i64')
            ins(f'%st{c}_row = sub i64 %st{c}_sum, %st{c}_r0_64')
        elif mapped:
            ins(f'%st{c}_rop = getelementptr i32, ptr addrspace(1) %rol, i64 %st{c}_gc64')
            ins(f'%st{c}_dst = load i32, ptr addrspace(1) %st{c}_rop, align 4')
            ins(f'%st{c}_dstok = icmp sge i32 %st{c}_dst, 0')
            ins(f'br i1 %st{c}_dstok, label %st{c}_mapped, label %st{c}_end')
            a(f'st{c}_mapped:')
            ins(f'%st{c}_dst64 = zext i32 %st{c}_dst to i64')
            ins(f'%st{c}_row = mul i64 %st{c}_dst64, %m64')
        else:
            ins(f'%st{c}_row = mul i64 %st{c}_gc64, %m64')
        ins(f'%st{c}_gr7 = add i32 {gr}, 7')
        ins(f'%st{c}_full = icmp slt i32 %st{c}_gr7, %m')
        ins(f'%st{c}_isfast = and i1 %m_al8, %st{c}_full')
        ins(f'br i1 %st{c}_isfast, label %st{c}_fast, label %st{c}_slow')
        a(f'st{c}_fast:')
        ins(f'%st{c}_lp = getelementptr i8, ptr addrspace(3) {lds}, i32 {ldoff}')
        ins(f'%st{c}_sv = load <4 x i32>, ptr addrspace(3) %st{c}_lp, align 16')
        ins(f'%st{c}_gr64 = zext i32 {gr} to i64')
        ins(f'%st{c}_yidx = add i64 %st{c}_row, %st{c}_gr64')
        ins(f'%st{c}_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st{c}_yidx')
        ins(f'store <4 x i32> %st{c}_sv, ptr addrspace(1) %st{c}_yp, align 16')
        ins(f'br label %st{c}_end')
        a(f'st{c}_slow:')
        for t in range(8):
            rt = f'%st{c}_rt{t}'
            ins(f'{rt} = add i32 {gr}, {t}')
            ins(f'%st{c}_rok{t} = icmp slt i32 {rt}, %m')
            ins(f'br i1 %st{c}_rok{t}, label %st{c}_s{t}, label %st{c}_n{t}')
            a(f'st{c}_s{t}:')
            loff = f'%st{c}_t{t}_off'
            ins(f'{loff} = add i32 {ldoff}, {t * 2}')
            lp = f'%st{c}_t{t}_lp'
            ins(f'{lp} = getelementptr i8, ptr addrspace(3) {lds}, i32 {loff}')
            hv = f'%st{c}_t{t}_h'
            ins(f'{hv} = load half, ptr addrspace(3) {lp}, align 2')
            rt64 = f'%st{c}_t{t}_rt64'
            ins(f'{rt64} = zext i32 {rt} to i64')
            yi = f'%st{c}_t{t}_yi'
            ins(f'{yi} = add i64 %st{c}_row, {rt64}')
            yp = f'%st{c}_t{t}_yp'
            ins(f'{yp} = getelementptr half, ptr addrspace(1) %yl, i64 {yi}')
            ins(f'store half {hv}, ptr addrspace(1) {yp}, align 2')
            ins(f'br label %st{c}_n{t}')
            a(f'st{c}_n{t}:')
        ins(f'br label %st{c}_end')
        a(f'st{c}_end:')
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

define internal float @__vein_gpu_ld_half_f32(i64 %base, i64 %idx) #901 {{
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr half, ptr addrspace(1) %p, i64 %idx
  %h = load half, ptr addrspace(1) %q, align 2
  %v = fpext half %h to float
  ret float %v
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
{q6kf16_tile_half_shim()}
{q4k_tile_shim()}
{q4kf16_tile_shim()}
{q4kf16_tile_half_shim()}
{q4kf16_gate_up_swiglu_h_shim()}
{q4kf16_pair_mapped_swiglu_h_shim()}
{q4kf16_pair_panel_swiglu_h_shim()}
{q5kf16_pair_swiglu_h_shim()}
{q5kf16_pair_mapped_swiglu_h_shim()}
{q5kf16_pair_panel_swiglu_h_shim()}
{q5kf16_tile_shim()}
{q5kf16_tile_half_shim()}
{q5kf16_moe_tile_h_shim()}
{q5kf16_moe_panel_h_shim()}
{q6kf16_moe_tile_h_shim()}
{q6kf16_moe_panel_h_shim()}
{q8_tile_shim()}
{q8f16_tile_shim()}
{q8f16_reg_tile_shim()}
{q8q8_tile_shim()}
{w8a8_tile_shim()}
attributes #901 = {{ alwaysinline nounwind }}
attributes #902 = {{ alwaysinline nounwind }}
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @llvm.amdgcn.workgroup.id.y()
declare void @llvm.amdgcn.s.barrier()
declare void @llvm.amdgcn.wave.barrier()
declare void @llvm.amdgcn.sched.barrier(i32)
declare i32 @llvm.amdgcn.perm(i32, i32, i32)
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1)
declare <2 x half> @llvm.fma.v2f16(<2 x half>, <2 x half>, <2 x half>)
declare i32 @llvm.amdgcn.wave.reduce.add.i32(i32, i32)
declare i32 @llvm.amdgcn.readlane.i32(i32, i32)
declare float @llvm.sqrt.f32(float)
declare float @llvm.exp2.f32(float)
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16>, <16 x i16>, <8 x float>)
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>)
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1)
declare void @llvm.trap()'''


AMDGPU_SHIM_DECLS = {'llvm.amdgcn.workitem.id.x', 'llvm.amdgcn.workgroup.id.x', 'llvm.amdgcn.workgroup.id.y',
                     'llvm.amdgcn.s.barrier', 'llvm.amdgcn.sched.barrier', 'llvm.amdgcn.perm',
                     'llvm.amdgcn.permlanex16', 'llvm.fma.v2f16', 'llvm.amdgcn.wave.reduce.add.i32',
                     'llvm.amdgcn.readlane.i32', 'llvm.sqrt.f32', 'llvm.exp2.f32', 'llvm.trap',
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
