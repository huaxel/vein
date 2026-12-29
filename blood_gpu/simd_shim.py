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
import re
import sys

ATTR = 'attributes #91 = { alwaysinline nounwind }'
BUF = 'target("spirv.VulkanBuffer", [0 x float], 12, 1)'
GP = '@llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t'


# The kernel set: "norm" = Y = k_rms8(x, w), M = k_absmax8(x);
# "escape" = Y = k_escape8(cx = x, cy = w) (a loop with a group-uniform exit:
# 8-lane groups of one subgroup leave it at different iterations), M = 0.
BODIES = {
    'norm': ('''  %y = call float @rms8_lane(float %x, float %w, i32 %lane, i32 %base)
  %py = {ptr_y}
  store float %y, {as} %py
  %m = call float @absmax8_lane(float %x, i32 %lane, i32 %base)'''),
    'escape': ('''  %y = call float @escape8_lane(float %x, float %w, i32 %lane, i32 %base)
  %py = {ptr_y}
  store float %y, {as} %py
  %m = fadd float 0.000000e+00, 0.000000e+00'''),
}


def body(kind, ptr_y, as_):
    return BODIES[kind].replace('{ptr_y}', ptr_y).replace('{as}', as_)


# Vulkan lets drivers compute f32 `/` and sqrt approximately (2.5 ulp, sqrt
# via inverse sqrt); Blood promises IEEE results. These give correctly
# rounded f32 results from an f64 estimate plus an exact test against the two
# neighbouring midpoints (|f32 midpoint| has 25 significant bits, so
# midpoint * f32 and midpoint^2 are exact in f64). Finite nonzero inputs only;
# zeros, infinities and NaN take the f64 result, which is exact for them.
EXACT = r'''
declare float @llvm.fabs.f32(float)
declare double @llvm.sqrt.f64(double)
define internal float @blood_round_fix(float %q0, i1 %up, i1 %dn) #91 {
  %qb = bitcast float %q0 to i32
  %ub = add i32 %qb, 1
  %db = sub i32 %qb, 1
  %t = select i1 %dn, i32 %db, i32 %qb
  %rb = select i1 %up, i32 %ub, i32 %t
  %r = bitcast i32 %rb to float
  ret float %r
}
define internal float @blood_fdiv(float %a, float %b) #91 {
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
  %m = call float @blood_round_fix(float %aq, i1 %up, i1 %dn)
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
define internal float @blood_sqrt(float %a) #91 {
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
  %m = call float @blood_round_fix(float %q0, i1 %up, i1 %dn)
  br label %done
done:
  %res = phi float [ %q0, %entry ], [ %m, %fix ]
  ret float %res
}
'''


def exact_ops(lanes):
    """f32 `/` and sqrt in Blood code -> the correctly rounded helpers."""
    lanes = re.sub(r'(%[\w.]+) = fdiv float ([^,]+), (\S+)$', r'\1 = call float @blood_fdiv(float \2, float \3)', lanes, flags=re.M)
    return lanes.replace('@llvm.sqrt.f32(', '@blood_sqrt(')


def vulkan(lanes, kind='norm'):
    lanes = exact_ops(lanes) + EXACT
    body_vk = body(kind, f'call ptr addrspace(11) {GP}({BUF} %hY, i32 %e)', 'ptr addrspace(11)')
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
declare i32 @llvm.spv.wave.readlane.i32(i32, i32)
define internal i32 @lane_read_i32(i32 %v, i32 %i) #91 {{
  %r = call i32 @llvm.spv.wave.readlane.i32(i32 %v, i32 %i)
  ret i32 %r
}}
declare <4 x i32> @llvm.spv.wave.ballot(i1)
define internal i8 @group_mask(i1 %p, i32 %base) #91 {{
  %b = call <4 x i32> @llvm.spv.wave.ballot(i1 %p)
  %w = lshr i32 %base, 5
  %word = extractelement <4 x i32> %b, i32 %w
  %sh = and i32 %base, 31
  %v = lshr i32 %word, %sh
  %m = trunc i32 %v to i8
  ret i8 %m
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
{body_vk}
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


def amdgcn(lanes, datalayout, kind='norm'):
    body_amd = body(kind, 'getelementptr float, ptr addrspace(1) %Y, i32 %e', 'ptr addrspace(1)')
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
define internal i32 @lane_read_i32(i32 %v, i32 %i) #91 {{
  %a = shl i32 %i, 2
  %r = call i32 @llvm.amdgcn.ds.bpermute(i32 %a, i32 %v)
  ret i32 %r
}}
declare i64 @llvm.amdgcn.ballot.i64(i1)
define internal i8 @group_mask(i1 %p, i32 %base) #91 {{
  %b = call i64 @llvm.amdgcn.ballot.i64(i1 %p)
  %s64 = zext i32 %base to i64
  %v = lshr i64 %b, %s64
  %m = trunc i64 %v to i8
  ret i8 %m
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
{body_amd}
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


# ---- q8_0 quantise: one ggml block (32 values) per 8-lane group ----
# X: blocks*32 floats; lane i of block b gets X[b*32 + 8k + i] for k = 0..3.
# Y: one i32 per lane (its 4 int8 codes, value k in byte k), stored as bits.
# M: the block scale (lane 0). T[0] = 1 if Blood trapped (overflow check).
def q8_vulkan(lanes):
    lanes = exact_ops(lanes) + EXACT
    hb = '@llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_1t'
    names = ''.join(f'@.n{c} = private unnamed_addr constant [2 x i8] c"{c}\\00", align 1\n' for c in 'XYMT')
    handles = '\n'.join(f'  %h{c} = call {BUF} {hb}(i32 0, i32 {i}, i32 1, i32 0, ptr @.n{c})' for i, c in enumerate('XYMT'))
    loads = ''.join(f'''  %i{k} = add i32 %b32, {8 * k}
  %j{k} = add i32 %i{k}, %lane
  %q{k} = call ptr addrspace(11) {GP}({BUF} %hX, i32 %j{k})
  %x{k} = load float, ptr addrspace(11) %q{k}
''' for k in range(4))
    return f'''source_filename = "blood_q8"
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10"
target triple = "spirv1.6-unknown-vulkan1.3-compute"

{lanes}
{ATTR}

declare float @llvm.spv.wave.readlane.f32(float, i32)
define internal float @lane_read(float %v, i32 %i) #91 {{
  %r = call float @llvm.spv.wave.readlane.f32(float %v, i32 %i)
  ret float %r
}}
declare i32 @llvm.spv.wave.readlane.i32(i32, i32)
define internal i32 @lane_read_i32(i32 %v, i32 %i) #91 {{
  %r = call i32 @llvm.spv.wave.readlane.i32(i32 %v, i32 %i)
  ret i32 %r
}}
declare <4 x i32> @llvm.spv.wave.ballot(i1)
define internal i8 @group_mask(i1 %p, i32 %base) #91 {{
  %b = call <4 x i32> @llvm.spv.wave.ballot(i1 %p)
  %w = lshr i32 %base, 5
  %word = extractelement <4 x i32> %b, i32 %w
  %sh = and i32 %base, 31
  %v = lshr i32 %word, %sh
  %m = trunc i32 %v to i8
  ret i8 %m
}}
declare i32 @llvm.spv.thread.id.i32(i32)
declare i32 @llvm.spv.subgroup.local.invocation.id()
declare {BUF} {hb}(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) {GP}({BUF}, i32)
{names}
; Blood trap -> flag (no wave kill: a GPU trap would hang the queue)
define internal void @blood_trap() #91 {{
  %h = call {BUF} {hb}(i32 0, i32 3, i32 1, i32 0, ptr @.nT)
  %p = call ptr addrspace(11) {GP}({BUF} %h, i32 0)
  store float 1.000000e+00, ptr addrspace(11) %p
  ret void
}}
define void @main() #90 {{
{handles}
  %e = call i32 @llvm.spv.thread.id.i32(i32 0)
  %sg = call i32 @llvm.spv.subgroup.local.invocation.id()
  %lane = and i32 %sg, 7
  %base = sub i32 %sg, %lane
  %blk = lshr i32 %e, 3
  %b32 = shl i32 %blk, 5
{loads}  %codes = call i32 @q8_lane(float %x0, float %x1, float %x2, float %x3, i32 %lane, i32 %base)
  %cf = bitcast i32 %codes to float
  %py = call ptr addrspace(11) {GP}({BUF} %hY, i32 %e)
  store float %cf, ptr addrspace(11) %py
  %d = call float @q8_scale_lane(float %x0, float %x1, float %x2, float %x3, i32 %lane, i32 %base)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %wm, label %done
wm:
  %pm = call ptr addrspace(11) {GP}({BUF} %hM, i32 %blk)
  store float %d, ptr addrspace(11) %pm
  br label %done
done:
  ret void
}}
attributes #90 = {{ "hlsl.numthreads"="64,1,1" "hlsl.shader"="compute" }}
'''


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: simd_shim.py vulkan[:KIND]|amdgcn[:KIND] LANES.ll [DATALAYOUT] OUT.ll')
    target = sys.argv[1]
    if target == 'vulkan:q8':
        if len(sys.argv) != 4:
            sys.exit('usage: simd_shim.py vulkan:q8 LANES.ll OUT.ll')
        with open(sys.argv[2]) as f:
            lanes = f.read()
        with open(sys.argv[3], 'w') as f:
            f.write(q8_vulkan(lanes))
        return
    mode, _, kind = target.partition(':')
    kind = kind or 'norm'
    if kind not in BODIES:
        sys.exit(f'simd_shim.py: unknown kernel kind {kind!r}')
    if mode == 'vulkan' and len(sys.argv) != 4:
        sys.exit('usage: simd_shim.py vulkan[:KIND] LANES.ll OUT.ll')
    if mode == 'amdgcn' and len(sys.argv) != 5:
        sys.exit('usage: simd_shim.py amdgcn[:KIND] LANES.ll DATALAYOUT OUT.ll')
    if mode not in ('vulkan', 'amdgcn'):
        sys.exit(f'simd_shim.py: unknown mode {mode!r}')
    with open(sys.argv[2]) as f:
        lanes = f.read()
    if mode == 'vulkan':
        with open(sys.argv[3], 'w') as f:
            f.write(vulkan(lanes, kind))
    else:
        with open(sys.argv[4], 'w') as f:
            f.write(amdgcn(lanes, sys.argv[3], kind))


if __name__ == '__main__':
    main()
