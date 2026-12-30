define amdgpu_kernel void @__KERNEL_NAME__(__PTR_ARGS__) #998 {
entry:
__TO_I64__
  %r = call fastcc i8 @__ROOT__(__CALL_ARGS__)
  ret void
}
attributes #998 = { "amdgpu-flat-work-group-size"="1,__THREADS__" }