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
    defs, _, _ = parse_module(src)
    prefix = f'blood$kern_kern.{short}$'
    matches = [(n, b) for n, b in defs.items() if n.startswith(prefix)]
    if len(matches) != 1:
        sys.exit(f"no Blood function {short} in input")
    name, body = matches[0]
    body = body.replace('define internal ', 'define hidden ')
    return body, name


def strip_site_prof(text):
    """Drop host source-site records and branch-weight metadata."""
    text = re.sub(r'ptr @\.site_[\w.]+', 'ptr null', text)
    return re.sub(r', !prof !\d+', '', text)


def move_allocas_private(text):
    """Move allocas to addrspace(5) (private) for AMDGPU."""
    def priv(m):
        ind, reg, rest = m.group(1), m.group(2), m.group(3)
        return f'{ind}{reg}.p = alloca {rest}, addrspace(5)\n{ind}{reg} = addrspacecast ptr addrspace(5) {reg}.p to ptr'
    return re.sub(r'^(\s*)(%[\w.]+) = alloca (.*)$', priv, text, flags=re.M)


def strip_attrs(text):
    for a in HOST_ATTRS:
        text = re.sub(a, '', text)
    return text


def attr_ids(bodies):
    ids = set()
    for b in bodies:
        ids.update(re.findall(r'#(\d+)', b))
    return ids


def used_attrs(src, bodies):
    ids = attr_ids(bodies)
    return [l for l in re.findall(r'^attributes #(\d+) = (.*)$', src, re.M) if l[0] in ids]


def vulkan(src):
    body, name = blood_fn(src, 'k_saxpy')
    attrs = '\n'.join(f'attributes #{i} = {strip_attrs(a)}' for i, a in used_attrs(src, [body]))
    return (read_shim('_legacy_vulkan.ll')
            .replace('__BODY__', body)
            .replace('__ATTRS__', attrs)
            .replace('__NAME__', name))

def amdgcn(src, datalayout):
    sax, sname = blood_fn(src, 'k_saxpy')
    dot, dname = blood_fn(src, 'k_dot')
    bodies = sax + dot
    bodies = move_allocas_private(bodies)
    # the trap's source-site record is host data; the GPU stub ignores it
    # branch-weight metadata (cold trap paths) is not carried over
    bodies = strip_site_prof(bodies)
    attrs = '\n'.join(f'attributes #{i} = {strip_attrs(a)}' for i, a in used_attrs(src, [sax, dot]))
    return (read_shim('_legacy_amdgcn.ll')
            .replace('__BODIES__', bodies)
            .replace('__ATTRS__', attrs)
            .replace('__SNAME__', sname)
            .replace('__DNAME__', dname)
            .replace('__DATALAYOUT__', datalayout))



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
    return strip_attrs(text).replace('inlinehint', 'alwaysinline')


def emit_attrs(attrs, bodies):
    ids = attr_ids(bodies)
    lines = []
    for i in sorted(ids, key=int):
        if i in attrs:
            lines.append(strip_host(attrs[i]))
    return lines


def prepare_kernel(src, short, triple, datalayout=DATALAYOUT):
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
    bodies = [strip_site_prof(b) for b in bodies]
    if triple.startswith('amdgcn'):
        bodies = [move_allocas_private(b) for b in bodies]
    stage = '\n\n'.join([
        'source_filename = "blood"',
        f'target datalayout = "{datalayout}"',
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
    """Vulkan `GpuDev` dispatch/access wrappers, pre-generated per binding count."""
    path = os.path.join(SHIMS_DIR, f'_vulkan_defs_{n_buffers}.ll')
    if not os.path.exists(path):
        sys.exit(f'no Vulkan binding template for {n_buffers} buffers: add {path}')
    with open(path, 'r') as f:
        return f.read().replace('__THREADS__', str(threads))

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
    main_fn = (read_shim('_vulkan_entry.ll').rstrip('\n')
               .replace('__NB__', str(nb))
               .replace('__PARAMS__', params)
               .replace('__ROOT__', root)
               .replace('__CALL_ARGS__', call_args)
               .replace('__THREADS__', str(threads)))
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


SHIMS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shims')

def read_shim(name):
    with open(os.path.join(SHIMS_DIR, name), 'r') as f:
        return f.read()
AMDGPU_GLOBALS_PATH = os.path.join(SHIMS_DIR, '_globals.ll')
AMDGPU_BASE_PATH = os.path.join(SHIMS_DIR, '_base.ll')
AMDGPU_DECLS_PATH = os.path.join(SHIMS_DIR, '_decls.ll')
# Keep the shim definition order stable (matches the historical monolithic template).
AMDGPU_SHIM_ORDER = (
    '__vein_gpu_q6k_tile',
    '__vein_gpu_q6kf16_tile',
    '__vein_gpu_q6kf16_tile_h',
    '__vein_gpu_q4k_tile',
    '__vein_gpu_q4kf16_tile',
    '__vein_gpu_q4kf16_tile_h',
    '__vein_gpu_q4kf16_pair_swiglu_h',
    '__vein_gpu_q4kf16_pair_mapped_swiglu_h',
    '__vein_gpu_q4kf16_pair_panel_swiglu_h',
    '__vein_gpu_q5kf16_pair_swiglu_h',
    '__vein_gpu_q5kf16_pair_mapped_swiglu_h',
    '__vein_gpu_q5kf16_pair_panel_swiglu_h',
    '__vein_gpu_q5kf16_tile',
    '__vein_gpu_q5kf16_tile_h',
    '__vein_gpu_q5kf16_moe_tile_h',
    '__vein_gpu_q5kf16_moe_panel_h',
    '__vein_gpu_q6kf16_moe_tile_h',
    '__vein_gpu_q6kf16_moe_panel_h',
    '__vein_gpu_q8_tile',
    '__vein_gpu_q8f16_tile',
    '__vein_gpu_q8f16_reg_tile',
    '__vein_gpu_q8q8_tile',
    '__vein_gpu_w8a8_tile',
)

AMDGPU_SHIM_DECLS = {'llvm.amdgcn.workitem.id.x', 'llvm.amdgcn.workgroup.id.x', 'llvm.amdgcn.workgroup.id.y',
                     'llvm.amdgcn.s.barrier', 'llvm.amdgcn.sched.barrier', 'llvm.amdgcn.perm',
                     'llvm.amdgcn.permlanex16', 'llvm.fma.v2f16', 'llvm.amdgcn.wave.reduce.add.i32',
                     'llvm.amdgcn.readlane.i32', 'llvm.sqrt.f32', 'llvm.exp2.f32', 'llvm.trap',
                     'llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16',
                     'llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16',
                     'llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32'}


def _read_ir_defines(text):
    """Return `(name, block)` for each top-level `define internal` in `text`."""
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith('define internal '):
            i += 1
            continue
        m = re.match(r'define internal .*?@([A-Za-z0-9_$.]+)\(', lines[i])
        if not m:
            sys.exit(f'unrecognized define in AMDGPU IR: {lines[i]}')
        name = m.group(1)
        block = [lines[i]]
        i += 1
        while i < len(lines) and lines[i] != '}':
            block.append(lines[i])
            i += 1
        if i >= len(lines):
            sys.exit(f'unterminated AMDGPU definition {name}')
        block.append(lines[i])
        blocks.append((name, '\n'.join(block)))
        i += 1
    return blocks


def amdgcn_defs_for(threads, bodies):
    """Return the AMDGPU `GpuDev` definitions reachable from `bodies`.

    Base `__vein_gpu_*` helpers, globals, and declarations live in
    `blood_gpu/shims/_base.ll`, `_globals.ll`, and `_decls.ll`; each WMMA/W8A8
    tile shim lives in its own checked-in `.ll` file and is included only when
    the kernel closure calls it.
    """
    with open(AMDGPU_BASE_PATH, 'r') as f:
        base_text = f.read().replace('__THREADS__', str(threads))
    base_blocks = _read_ir_defines(base_text)
    base_by_name = {name: block for name, block in base_blocks}
    shim_set = set(AMDGPU_SHIM_ORDER)
    call_re = re.compile(r'@([A-Za-z0-9_$.]+)\s*\(')
    pending = []
    for body in bodies:
        pending.extend(call_re.findall(body))
    needed_base = set()
    needed_shims = {}
    while pending:
        sym = pending.pop()
        if sym in needed_base or sym in needed_shims:
            continue
        if sym in base_by_name:
            needed_base.add(sym)
            pending.extend(call_re.findall(base_by_name[sym]))
        elif sym in shim_set:
            with open(os.path.join(SHIMS_DIR, sym + '.ll'), 'r') as f:
                block = f.read().rstrip('\n')
            needed_shims[sym] = block
            pending.extend(call_re.findall(block))
    with open(AMDGPU_GLOBALS_PATH, 'r') as f:
        parts = [f.read().rstrip('\n')]
    for name, block in base_blocks:
        if name in needed_base:
            parts.append(block)
    for name in AMDGPU_SHIM_ORDER:
        if name in needed_shims:
            parts.append(needed_shims[name])
    with open(AMDGPU_DECLS_PATH, 'r') as f:
        parts.append(f.read().rstrip('\n'))
    return '\n\n'.join(parts)


def amdgcn_kernel(src, short, datalayout, out_path):
    prep = prepare_kernel(src, short, 'amdgcn-amd-amdhsa', datalayout)
    abi = prep['abi']
    root, threads = prep['root'], prep['threads']

    # prepare_kernel already moved remaining allocas to addrspace(5) (private).
    bodies = prep['bodies']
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
        amdgcn_defs_for(threads, bodies),
        *emit_attrs(prep['attrs'], bodies),
        (read_shim('_amdgcn_entry.ll').rstrip('\n')
         .replace('__KERNEL_NAME__', f'{short}_kernel')
         .replace('__PTR_ARGS__', ptr_args)
         .replace('__TO_I64__', to_i64)
         .replace('__ROOT__', root)
         .replace('__CALL_ARGS__', call_args)
         .replace('__THREADS__', str(threads))),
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
