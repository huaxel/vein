define internal i32 @__vein_gpu_tid() #901 {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  ret i32 %t
}

define internal i32 @__vein_gpu_ntid() #901 {
  ret i32 __THREADS__
}

define internal i32 @__vein_gpu_bid_x() #901 {
  %b = call i32 @llvm.amdgcn.workgroup.id.x()
  ret i32 %b
}

define internal i32 @__vein_gpu_bid_y() #901 {
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  ret i32 %b
}

define internal void @__vein_gpu_sync() #902 {
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  ret void
}

define internal i32 @__vein_gpu_wave_sum_u32(i32 %v) #901 {
  %s = call i32 @llvm.amdgcn.wave.reduce.add.i32(i32 %v, i32 0)
  ret i32 %s
}

define internal i32 @__vein_gpu_wave_readlane_u32(i32 %v, i32 %lane) #901 {
  %r = call i32 @llvm.amdgcn.readlane.i32(i32 %v, i32 %lane)
  ret i32 %r
}

define internal i32 @__vein_gpu_ld_u32(i64 %base, i64 %idx) #901 {
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr i32, ptr addrspace(1) %p, i64 %idx
  %v = load i32, ptr addrspace(1) %q, align 4
  ret i32 %v
}

define internal void @__vein_gpu_st_u32(i64 %base, i64 %idx, i32 %val) #902 {
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr i32, ptr addrspace(1) %p, i64 %idx
  store i32 %val, ptr addrspace(1) %q, align 4
  ret void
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

define internal float @__vein_gpu_ld_half_f32(i64 %base, i64 %idx) #901 {
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr half, ptr addrspace(1) %p, i64 %idx
  %h = load half, ptr addrspace(1) %q, align 2
  %v = fpext half %h to float
  ret float %v
}

define internal float @__vein_gpu_fdiv_f32(float %a, float %b) #901 {
  %q = fdiv float %a, %b
  ret float %q
}

define internal float @__vein_gpu_sqrt_f32(float %a) #901 {
  %q = call float @llvm.sqrt.f32(float %a)
  ret float %q
}

define internal float @__vein_gpu_rsqrt_f32(float %a) #901 {
  %s = call float @llvm.sqrt.f32(float %a)
  %q = fdiv float 1.0, %s
  ret float %q
}

define internal i32 @__vein_gpu_ld_byte(i64 %base, i64 %idx) #901 {
  %p = inttoptr i64 %base to ptr addrspace(1)
  %q = getelementptr i8, ptr addrspace(1) %p, i64 %idx
  %v = load i8, ptr addrspace(1) %q, align 1
  %z = zext i8 %v to i32
  ret i32 %z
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

define internal void @__vein_gpu_wmma_step2(i64 %a, i64 %aw0, i64 %aw1, i64 %b, i64 %bw0, i64 %bw1, i32 %oka0, i32 %oka1, i32 %okb0, i32 %okb1, i32 %lane, i32 %nblocks) #902 {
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
}

define internal void @__vein_gpu_wmma_step2_i8(i64 %a, i64 %aw0, i64 %aw1, i64 %b, i64 %bw0, i64 %bw1, i32 %oka0, i32 %oka1, i32 %okb0, i32 %okb1, i32 %lane, i32 %nblocks) #902 {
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
}
