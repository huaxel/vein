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


if __name__ == '__main__':
    mode = sys.argv[1]
    src = open(sys.argv[2]).read()
    if mode == 'vulkan':
        open(sys.argv[3], 'w').write(vulkan(src))
    elif mode == 'amdgcn':
        open(sys.argv[4], 'w').write(amdgcn(src, sys.argv[3]))
    else:
        sys.exit('mode must be vulkan or amdgcn')
