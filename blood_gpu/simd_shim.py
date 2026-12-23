#!/usr/bin/env python3
"""Wrap lanes.py output (rms8_lane, absmax8_lane) in a GPU entry point.

usage: simd_shim.py vulkan LANES.ll OUT.ll
       simd_shim.py amdgcn LANES.ll DATALAYOUT OUT.ll

Each GPU lane handles one element; 8 consecutive lanes are one Blood
`simd<f32, 8>` value. Element e = global id: group e / 8, lane e % 8.
Buffers: X, W (n*8 floats in), Y (n*8 out) = k_rms8(x, w), M (n out) =
k_absmax8(x), written by lane 0 of each group. Requires the subgroup size to
be a multiple of 8 and every lane of a group active (n*8 invocations).
"""
import sys

ATTR = 'attributes #91 = { alwaysinline nounwind }'


def vulkan(lanes):
    buf = 'target("spirv.VulkanBuffer", [0 x float], 12, 1)'
    hb = '@llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_1t'
    gp = '@llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t'
    names = ''.join(f'@.n{c} = private unnamed_addr constant [2 x i8] c"{c}\\00", align 1\n' for c in 'XWYM')
    handles = '\n'.join(f'  %h{c} = call {buf} {hb}(i32 0, i32 {i}, i32 1, i32 0, ptr @.n{c})' for i, c in enumerate('XWYM'))
    return f'''source_filename = "blood_simd"
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10"
target triple = "spirv1.6-unknown-vulkan1.3-compute"

; ---- lowered from Blood by lanes.py ----
{lanes}
{ATTR}

; ---- lane_read on Vulkan: a subgroup shuffle ----
declare float @llvm.spv.wave.readlane.f32(float, i32)
define internal float @lane_read(float %v, i32 %i) #91 {{
  %r = call float @llvm.spv.wave.readlane.f32(float %v, i32 %i)
  ret float %r
}}

; ---- entry ----
declare i32 @llvm.spv.thread.id.i32(i32)
declare i32 @llvm.spv.subgroup.local.invocation.id()
declare {buf} {hb}(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) {gp}({buf}, i32)
{names}
define void @main() #90 {{
{handles}
  %e = call i32 @llvm.spv.thread.id.i32(i32 0)
  %sg = call i32 @llvm.spv.subgroup.local.invocation.id()
  %lane = and i32 %sg, 7
  %base = sub i32 %sg, %lane
  %px = call ptr addrspace(11) {gp}({buf} %hX, i32 %e)
  %pw = call ptr addrspace(11) {gp}({buf} %hW, i32 %e)
  %x = load float, ptr addrspace(11) %px
  %w = load float, ptr addrspace(11) %pw
  %y = call float @rms8_lane(float %x, float %w, i32 %lane, i32 %base)
  %py = call ptr addrspace(11) {gp}({buf} %hY, i32 %e)
  store float %y, ptr addrspace(11) %py
  %m = call float @absmax8_lane(float %x, i32 %lane, i32 %base)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %wm, label %done
wm:
  %g = lshr i32 %e, 3
  %pm = call ptr addrspace(11) {gp}({buf} %hM, i32 %g)
  store float %m, ptr addrspace(11) %pm
  br label %done
done:
  ret void
}}
attributes #90 = {{ "hlsl.numthreads"="64,1,1" "hlsl.shader"="compute" }}
'''


def amdgcn(lanes, datalayout):
    return f'''source_filename = "blood_simd"
target datalayout = "{datalayout}"
target triple = "amdgcn-amd-amdhsa"

; ---- lowered from Blood by lanes.py ----
{lanes}
{ATTR}

; ---- lane_read on AMD: ds_bpermute (byte address = lane * 4) ----
declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)
define internal float @lane_read(float %v, i32 %i) #91 {{
  %a = shl i32 %i, 2
  %b = bitcast float %v to i32
  %r = call i32 @llvm.amdgcn.ds.bpermute(i32 %a, i32 %b)
  %f = bitcast i32 %r to float
  ret float %f
}}

; ---- entry (wave32: lane id = mbcnt_lo) ----
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)
define amdgpu_kernel void @blood_simd8(ptr addrspace(1) %X, ptr addrspace(1) %W, ptr addrspace(1) %Y, ptr addrspace(1) %M) #92 {{
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b0 = mul i32 %bid, 64
  %e = add i32 %b0, %tid
  %wl = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %lane = and i32 %wl, 7
  %base = sub i32 %wl, %lane
  %px = getelementptr float, ptr addrspace(1) %X, i32 %e
  %pw = getelementptr float, ptr addrspace(1) %W, i32 %e
  %x = load float, ptr addrspace(1) %px
  %w = load float, ptr addrspace(1) %pw
  %y = call float @rms8_lane(float %x, float %w, i32 %lane, i32 %base)
  %py = getelementptr float, ptr addrspace(1) %Y, i32 %e
  store float %y, ptr addrspace(1) %py
  %m = call float @absmax8_lane(float %x, i32 %lane, i32 %base)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %wm, label %done
wm:
  %g = lshr i32 %e, 3
  %pm = getelementptr float, ptr addrspace(1) %M, i32 %g
  store float %m, ptr addrspace(1) %pm
  br label %done
done:
  ret void
}}
attributes #92 = {{ "amdgpu-flat-work-group-size"="64,64" "target-features"="+wavefrontsize32" }}
'''


if __name__ == '__main__':
    lanes = open(sys.argv[2]).read()
    if sys.argv[1] == 'vulkan':
        open(sys.argv[3], 'w').write(vulkan(lanes))
    else:
        open(sys.argv[4], 'w').write(amdgcn(lanes, sys.argv[3]))
