@.b0 = private unnamed_addr constant [3 x i8] c"b0\00", align 1
@.b1 = private unnamed_addr constant [3 x i8] c"b1\00", align 1
@.b2 = private unnamed_addr constant [3 x i8] c"b2\00", align 1
@.b3 = private unnamed_addr constant [3 x i8] c"b3\00", align 1
@__vein_smem = internal addrspace(3) global [1024 x i32] zeroinitializer, align 4

define internal i32 @__vein_gpu_tid() #901 {
  %t = call i32 @llvm.spv.flattened.thread.id.in.group()
  ret i32 %t
}

define internal i32 @__vein_gpu_ntid() #901 {
  ret i32 __THREADS__
}

define internal i32 @__vein_gpu_bid_x() #901 {
  %b = call i32 @llvm.spv.group.id.i32(i32 0)
  ret i32 %b
}

define internal i32 @__vein_gpu_bid_y() #901 {
  %b = call i32 @llvm.spv.group.id.i32(i32 1)
  ret i32 %b
}

define internal void @__vein_gpu_sync() #902 {
  call void @llvm.spv.group.memory.barrier.with.group.sync()
  ret void
}

define internal i32 @__vein_gpu_wave_sum_u32(i32 %v) #901 {
  %s = call i32 @llvm.spv.wave.reduce.sum.i32(i32 %v)
  ret i32 %s
}

define internal i32 @__vein_gpu_wave_readlane_u32(i32 %v, i32 %lane) #901 {
  %r = call i32 @llvm.spv.wave.readlane.i32(i32 %v, i32 %lane)
  ret i32 %r
}

define internal i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx) #901 {
entry:
  %idx32 = trunc i64 %idx to i32
  switch i64 %base, label %bad [ i64 0, label %b0 i64 1, label %b1 i64 2, label %b2 i64 3, label %b3 ]
b0:
  %h0 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 0, i32 1, i32 0, ptr @.b0)
  %q0 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h0, i32 %idx32)
  %v0 = load i32, ptr addrspace(11) %q0, align 4
  br label %join
b1:
  %h1 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 1, i32 1, i32 0, ptr @.b1)
  %q1 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h1, i32 %idx32)
  %v1 = load i32, ptr addrspace(11) %q1, align 4
  br label %join
b2:
  %h2 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 2, i32 1, i32 0, ptr @.b2)
  %q2 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h2, i32 %idx32)
  %v2 = load i32, ptr addrspace(11) %q2, align 4
  br label %join
b3:
  %h3 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 3, i32 1, i32 0, ptr @.b3)
  %q3 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h3, i32 %idx32)
  %v3 = load i32, ptr addrspace(11) %q3, align 4
  br label %join
join:
  %v = phi i32 [ %v0, %b0 ], [ %v1, %b1 ], [ %v2, %b2 ], [ %v3, %b3 ]
  ret i32 %v
bad:
  call void @llvm.trap()
  unreachable
}

define internal void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %val) #902 {
entry:
  %idx32 = trunc i64 %idx to i32
  switch i64 %base, label %bad [ i64 0, label %b0 i64 1, label %b1 i64 2, label %b2 i64 3, label %b3 ]
b0:
  %h0 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 0, i32 1, i32 0, ptr @.b0)
  %q0 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h0, i32 %idx32)
  store i32 %val, ptr addrspace(11) %q0, align 4
  br label %join
b1:
  %h1 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 1, i32 1, i32 0, ptr @.b1)
  %q1 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h1, i32 %idx32)
  store i32 %val, ptr addrspace(11) %q1, align 4
  br label %join
b2:
  %h2 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 2, i32 1, i32 0, ptr @.b2)
  %q2 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h2, i32 %idx32)
  store i32 %val, ptr addrspace(11) %q2, align 4
  br label %join
b3:
  %h3 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 3, i32 1, i32 0, ptr @.b3)
  %q3 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h3, i32 %idx32)
  store i32 %val, ptr addrspace(11) %q3, align 4
  br label %join
join:
  ret void
bad:
  call void @llvm.trap()
  unreachable
}

define internal float @__vein_gpu_fdiv_f32(float %a, float %b) #901 {
  %q = call float @__vein_fdiv(float %a, float %b)
  ret float %q
}

define internal float @__vein_gpu_sqrt_f32(float %a) #901 {
  %q = call float @__vein_sqrt(float %a)
  ret float %q
}

define internal float @__vein_gpu_rsqrt_f32(float %a) #901 {
  %s = call float @__vein_sqrt(float %a)
  %q = call float @__vein_fdiv(float 1.0, float %s)
  ret float %q
}

define internal i32 @__vein_gpu_ld_i32(i64 %base, i64 %idx) #901 {
  %v = call i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx)
  ret i32 %v
}

define internal void @__vein_gpu_st_i32(i64 %base, i64 %idx, i32 %val) #902 {
  call void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %val)
  ret void
}

define internal float @__vein_gpu_ld_f32(i64 %base, i64 %idx) #901 {
  %w = call i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx)
  %v = bitcast i32 %w to float
  ret float %v
}

define internal void @__vein_gpu_st_f32(i64 %base, i64 %idx, float %val) #902 {
  %w = bitcast float %val to i32
  call void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %w)
  ret void
}

define internal float @__vein_gpu_smem_ld_f32(i32 %idx) #901 {
  %w = call i32 @__vein_gpu_smem_ld_u32(i32 %idx)
  %v = bitcast i32 %w to float
  ret float %v
}

define internal void @__vein_gpu_smem_st_f32(i32 %idx, float %val) #902 {
  %w = bitcast float %val to i32
  call void @__vein_gpu_smem_st_u32(i32 %idx, i32 %w)
  ret void
}

define internal i32 @__vein_gpu_ld_byte(i64 %base, i64 %idx) #901 {
entry:
  %idx32 = trunc i64 %idx to i32
  %word32 = ashr i32 %idx32, 2
  %sh32 = shl i32 %idx32, 1
  %rem2 = and i32 %sh32, 6
  %shift = shl i32 %rem2, 2
  switch i64 %base, label %bad [ i64 0, label %b0 i64 1, label %b1 i64 2, label %b2 i64 3, label %b3 ]
b0:
  %h0 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 0, i32 1, i32 0, ptr @.b0)
  %q0 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h0, i32 %word32)
  %w0 = load i32, ptr addrspace(11) %q0, align 4
  %s0 = lshr i32 %w0, %shift
  %v0 = and i32 %s0, 255
  br label %join
b1:
  %h1 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 1, i32 1, i32 0, ptr @.b1)
  %q1 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h1, i32 %word32)
  %w1 = load i32, ptr addrspace(11) %q1, align 4
  %s1 = lshr i32 %w1, %shift
  %v1 = and i32 %s1, 255
  br label %join
b2:
  %h2 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 2, i32 1, i32 0, ptr @.b2)
  %q2 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h2, i32 %word32)
  %w2 = load i32, ptr addrspace(11) %q2, align 4
  %s2 = lshr i32 %w2, %shift
  %v2 = and i32 %s2, 255
  br label %join
b3:
  %h3 = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32 0, i32 3, i32 1, i32 0, ptr @.b3)
  %q3 = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %h3, i32 %word32)
  %w3 = load i32, ptr addrspace(11) %q3, align 4
  %s3 = lshr i32 %w3, %shift
  %v3 = and i32 %s3, 255
  br label %join
join:
  %v = phi i32 [ %v0, %b0 ], [ %v1, %b1 ], [ %v2, %b2 ], [ %v3, %b3 ]
  ret i32 %v
bad:
  call void @llvm.trap()
  unreachable
}

define internal i32 @__vein_gpu_smem_ld_i32(i32 %idx) #901 {
  %v = call i32 @__vein_gpu_smem_ld_u32(i32 %idx)
  ret i32 %v
}

define internal i32 @__vein_gpu_smem_ld_u32(i32 %idx) #901 {
  %q = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %idx
  %v = load i32, ptr addrspace(3) %q, align 4
  ret i32 %v
}

define internal void @__vein_gpu_smem_st_u32(i32 %idx, i32 %val) #902 {
  %q = getelementptr [1024 x i32], ptr addrspace(3) @__vein_smem, i32 0, i32 %idx
  store i32 %val, ptr addrspace(3) %q, align 4
  ret void
}

define internal void @__vein_gpu_smem_st_i32(i32 %idx, i32 %val) #902 {
  call void @__vein_gpu_smem_st_u32(i32 %idx, i32 %val)
  ret void
}

attributes #901 = { alwaysinline nounwind }
attributes #902 = { alwaysinline nounwind }
declare i32 @llvm.spv.flattened.thread.id.in.group()
declare i32 @llvm.spv.group.id.i32(i32)
declare void @llvm.spv.group.memory.barrier.with.group.sync()
declare i32 @llvm.spv.wave.reduce.sum.i32(i32)
declare i32 @llvm.spv.wave.readlane.i32(i32, i32)
declare void @llvm.trap()
declare float @llvm.fabs.f32(float)
declare double @llvm.sqrt.f64(double)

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
