source_filename = "blood"
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10"
target triple = "spirv1.6-unknown-vulkan1.3-compute"

; ---- emitted by the Blood compiler ----
__BODY__
__ATTRS__

; ---- hand-written Vulkan entry shim (LLVM >= 22 intrinsic signatures) ----
declare i32 @llvm.spv.thread.id.i32(i32)
declare target("spirv.VulkanBuffer", [0 x float], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_1t(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t(target("spirv.VulkanBuffer", [0 x float], 12, 1), i32)
@.nx = private unnamed_addr constant [2 x i8] c"X\00", align 1
@.ny = private unnamed_addr constant [2 x i8] c"Y\00", align 1
define void @main() #90 {
  %hx = call target("spirv.VulkanBuffer", [0 x float], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_1t(i32 0, i32 0, i32 1, i32 0, ptr @.nx)
  %hy = call target("spirv.VulkanBuffer", [0 x float], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_1t(i32 0, i32 1, i32 1, i32 0, ptr @.ny)
  %i = call i32 @llvm.spv.thread.id.i32(i32 0)
  %px = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t(target("spirv.VulkanBuffer", [0 x float], 12, 1) %hx, i32 %i)
  %py = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t(target("spirv.VulkanBuffer", [0 x float], 12, 1) %hy, i32 %i)
  %vx = load float, ptr addrspace(11) %px
  %vy = load float, ptr addrspace(11) %py
  %r = call fastcc float @"__NAME__"(float 0x3FF19999A0000000, float %vx, float %vy) ; a = 1.1f
  store float %r, ptr addrspace(11) %py
  ret void
}
attributes #90 = { "hlsl.numthreads"="256,1,1" "hlsl.shader"="compute" }
