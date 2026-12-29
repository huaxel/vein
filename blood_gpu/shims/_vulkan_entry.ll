define void @main() #999 {
entry:
  %h = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 __NB__, i32 1, i32 0, ptr @.b__NB__)
__PARAMS__
  %r = call fastcc i8 @__ROOT__(__CALL_ARGS__)
  ret void
}
attributes #999 = { "hlsl.shader"="compute" "hlsl.numthreads"="__THREADS__,1,1" }