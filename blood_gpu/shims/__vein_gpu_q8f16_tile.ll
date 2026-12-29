define internal void @__vein_gpu_q8f16_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {
entry:
  %m_ok = icmp sgt i32 %m, 0
  %n_ok = icmp sgt i32 %n, 0
  %mn_ok = and i1 %m_ok, %n_ok
  br i1 %mn_ok, label %active, label %ret_empty
ret_empty:
  ret void
active:
  %wave_id = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %sub_lane = and i32 %tid, 15
  %half_id = lshr i32 %lane, 4
  %nq = ashr i32 %k, 5
  %al = inttoptr i64 %a to ptr addrspace(1)
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %yl = inttoptr i64 %y to ptr addrspace(1)
  %has_k = icmp sgt i32 %nq, 0
  br i1 %has_k, label %setup, label %epilogue
setup:
  %nq64 = zext i32 %nq to i64
  %q8row = mul i64 %nq64, 34
  %k64 = zext i32 %k to i64
  %brow = shl i64 %k64, 1
  %fr = add i32 %row0, %tid
  %f_live = icmp slt i32 %fr, %m
  %fr_safe = select i1 %f_live, i32 %fr, i32 0
  %fr64 = zext i32 %fr_safe to i64
  %f_row_off = mul i64 %fr64, %q8row
  %f_base = getelementptr i8, ptr addrspace(1) %al, i64 %f_row_off
  %f_sw_bit = lshr i32 %tid, 2
  %f_sw0 = and i32 %f_sw_bit, 1
  %f_sw1 = xor i32 %f_sw0, 1
  %f_row2 = shl i32 %tid, 1
  %f_idx0 = or i32 %f_row2, %f_sw0
  %f_idx1 = or i32 %f_row2, %f_sw1
  %s_codes_wr0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8f16_lds, i32 %f_idx0
  %s_codes_wr1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8f16_lds, i32 %f_idx1
  %sc_b2 = shl i32 %tid, 1
  %sc_boff = add i32 8192, %sc_b2
  %s_scale_wr = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %sc_boff
  %at = lshr i32 %tid, 2
  %ak = and i32 %tid, 3
  %ac = add i32 %col0, %at
  %alive = icmp slt i32 %ac, %n
  %ac_safe = select i1 %alive, i32 %ac, i32 0
  %ac64 = zext i32 %ac_safe to i64
  %arow_off = mul i64 %ac64, %brow
  %ak64 = zext i32 %ak to i64
  %ak_b = shl i64 %ak64, 4
  %a_off = add i64 %arow_off, %ak_b
  %abase = getelementptr i8, ptr addrspace(1) %bl, i64 %a_off
  %ak65 = mul i32 %ak, 65
  %act_idx = add i32 %ak65, %at
  %act_b16 = shl i32 %act_idx, 4
  %act_boff = add i32 8704, %act_b16
  %s_act_wr = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %act_boff
  %w16 = shl i32 %wave_id, 4
  %c_row_base = add i32 %w16, %sub_lane
  %c_row_u0 = add i32 %c_row_base, 0
  %c_sw_bit_u0 = lshr i32 %c_row_u0, 2
  %c_sw_b_u0 = and i32 %c_sw_bit_u0, 1
  %c_sw_c_u0 = xor i32 %half_id, %c_sw_b_u0
  %c_row2_u0 = shl i32 %c_row_u0, 1
  %c_idx_u0 = or i32 %c_row2_u0, %c_sw_c_u0
  %s_codes_rd_u0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8f16_lds, i32 %c_idx_u0
  %c_sc_b2_u0 = shl i32 %c_row_u0, 1
  %c_sc_off_u0 = add i32 8192, %c_sc_b2_u0
  %s_scale_rd_u0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %c_sc_off_u0
  %c_row_u1 = add i32 %c_row_base, 128
  %c_sw_bit_u1 = lshr i32 %c_row_u1, 2
  %c_sw_b_u1 = and i32 %c_sw_bit_u1, 1
  %c_sw_c_u1 = xor i32 %half_id, %c_sw_b_u1
  %c_row2_u1 = shl i32 %c_row_u1, 1
  %c_idx_u1 = or i32 %c_row2_u1, %c_sw_c_u1
  %s_codes_rd_u1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8f16_lds, i32 %c_idx_u1
  %c_sc_b2_u1 = shl i32 %c_row_u1, 1
  %c_sc_off_u1 = add i32 8192, %c_sc_b2_u1
  %s_scale_rd_u1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %c_sc_off_u1
  %other_half = xor i32 %half_id, 1
  %h_first_130 = mul i32 %half_id, 130
  %b_first_idx = add i32 %h_first_130, %sub_lane
  %b_first_base = shl i32 %b_first_idx, 4
  %h_second_130 = mul i32 %other_half, 130
  %b_second_idx = add i32 %h_second_130, %sub_lane
  %b_second_base = shl i32 %b_second_idx, 4
  %magic2 = bitcast i32 -461314944 to <2 x half>
  %d0_i16 = load i16, ptr addrspace(1) %f_base, align 2
  %qs0_ptr0 = getelementptr i8, ptr addrspace(1) %f_base, i64 2
  %qs0_0 = load <4 x i32>, ptr addrspace(1) %qs0_ptr0, align 2
  %qs1_ptr0 = getelementptr i8, ptr addrspace(1) %f_base, i64 18
  %qs1_0 = load <4 x i32>, ptr addrspace(1) %qs1_ptr0, align 2
  %ad0 = load <4 x i32>, ptr addrspace(1) %abase, align 16
  br label %stage_loop
stage_loop:
  %stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]
  %cur_d = phi i16 [ %d0_i16, %setup ], [ %next_d, %stage_latch ]
  %cur_qs0 = phi <4 x i32> [ %qs0_0, %setup ], [ %next_qs0, %stage_latch ]
  %cur_qs1 = phi <4 x i32> [ %qs1_0, %setup ], [ %next_qs1, %stage_latch ]
  %cur_ad = phi <4 x i32> [ %ad0, %setup ], [ %next_ad, %stage_latch ]
  %acc_u0_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_0_out, %stage_latch ]
  %acc_u0_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_1_out, %stage_latch ]
  %acc_u0_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_2_out, %stage_latch ]
  %acc_u0_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_3_out, %stage_latch ]
  %acc_u1_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_0_out, %stage_latch ]
  %acc_u1_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_1_out, %stage_latch ]
  %acc_u1_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_2_out, %stage_latch ]
  %acc_u1_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_3_out, %stage_latch ]
  %uqs0 = xor <4 x i32> %cur_qs0, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %uqs1 = xor <4 x i32> %cur_qs1, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  store <4 x i32> %uqs0, ptr addrspace(3) %s_codes_wr0, align 16
  store <4 x i32> %uqs1, ptr addrspace(3) %s_codes_wr1, align 16
  %dh = bitcast i16 %cur_d to half
  %dh_lv = select i1 %f_live, half %dh, half 0.0
  store half %dh_lv, ptr addrspace(3) %s_scale_wr, align 2
  %cur_ad_m = select i1 %alive, <4 x i32> %cur_ad, <4 x i32> zeroinitializer
  store <4 x i32> %cur_ad_m, ptr addrspace(3) %s_act_wr, align 16
  fence syncscope("workgroup") release
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  fence syncscope("workgroup") acquire
  %next_stage = add i32 %stage, 1
  %has_next = icmp slt i32 %next_stage, %nq
  br i1 %has_next, label %prefetch_next, label %compute_stage
prefetch_next:
  %nst64 = zext i32 %next_stage to i64
  %nblk_off = mul i64 %nst64, 34
  %nd_ptr = getelementptr i8, ptr addrspace(1) %f_base, i64 %nblk_off
  %pf_d = load i16, ptr addrspace(1) %nd_ptr, align 2
  %nqs0_off = add i64 %nblk_off, 2
  %nqs0_ptr = getelementptr i8, ptr addrspace(1) %f_base, i64 %nqs0_off
  %pf_qs0 = load <4 x i32>, ptr addrspace(1) %nqs0_ptr, align 2
  %nqs1_off = add i64 %nblk_off, 18
  %nqs1_ptr = getelementptr i8, ptr addrspace(1) %f_base, i64 %nqs1_off
  %pf_qs1 = load <4 x i32>, ptr addrspace(1) %nqs1_ptr, align 2
  %nact_off = shl i64 %nst64, 6
  %nab_ptr = getelementptr i8, ptr addrspace(1) %abase, i64 %nact_off
  %pf_ad = load <4 x i32>, ptr addrspace(1) %nab_ptr, align 16
  br label %compute_stage
compute_stage:
  %next_d = phi i16 [ %pf_d, %prefetch_next ], [ %cur_d, %stage_loop ]
  %next_qs0 = phi <4 x i32> [ %pf_qs0, %prefetch_next ], [ %cur_qs0, %stage_loop ]
  %next_qs1 = phi <4 x i32> [ %pf_qs1, %prefetch_next ], [ %cur_qs1, %stage_loop ]
  %next_ad = phi <4 x i32> [ %pf_ad, %prefetch_next ], [ %cur_ad, %stage_loop ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %raw_u0 = load <4 x i32>, ptr addrspace(3) %s_codes_rd_u0, align 16
  %sch_u0 = load half, ptr addrspace(3) %s_scale_rd_u0, align 2
  %scv0_u0 = insertelement <2 x half> poison, half %sch_u0, i32 0
  %scale2_u0 = shufflevector <2 x half> %scv0_u0, <2 x half> poison, <2 x i32> zeroinitializer
  %rw_u0_0 = extractelement <4 x i32> %raw_u0, i32 0
  %p0_u0_0 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_0, i32 1684300900, i32 17104900)
  %p1_u0_0 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_0, i32 1684300900, i32 50790918)
  %p0h_u0_0 = bitcast i32 %p0_u0_0 to <2 x half>
  %p1h_u0_0 = bitcast i32 %p1_u0_0 to <2 x half>
  %q0_u0_0 = fadd <2 x half> %p0h_u0_0, %magic2
  %q1_u0_0 = fadd <2 x half> %p1h_u0_0, %magic2
  %h0_u0_0 = fmul <2 x half> %q0_u0_0, %scale2_u0
  %h1_u0_0 = fmul <2 x half> %q1_u0_0, %scale2_u0
  %u0_u0_0 = bitcast <2 x half> %h0_u0_0 to i32
  %u1_u0_0 = bitcast <2 x half> %h1_u0_0 to i32
  %pu0_u0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_0 = insertelement <8 x i32> poison, i32 %u0_u0_0, i32 0
  %aown_u0_1 = insertelement <8 x i32> %aown_u0_0, i32 %u1_u0_0, i32 1
  %apeer_u0_0 = insertelement <8 x i32> poison, i32 %pu0_u0_0, i32 0
  %apeer_u0_1 = insertelement <8 x i32> %apeer_u0_0, i32 %pu1_u0_0, i32 1
  %rw_u0_1 = extractelement <4 x i32> %raw_u0, i32 1
  %p0_u0_1 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_1, i32 1684300900, i32 17104900)
  %p1_u0_1 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_1, i32 1684300900, i32 50790918)
  %p0h_u0_1 = bitcast i32 %p0_u0_1 to <2 x half>
  %p1h_u0_1 = bitcast i32 %p1_u0_1 to <2 x half>
  %q0_u0_1 = fadd <2 x half> %p0h_u0_1, %magic2
  %q1_u0_1 = fadd <2 x half> %p1h_u0_1, %magic2
  %h0_u0_1 = fmul <2 x half> %q0_u0_1, %scale2_u0
  %h1_u0_1 = fmul <2 x half> %q1_u0_1, %scale2_u0
  %u0_u0_1 = bitcast <2 x half> %h0_u0_1 to i32
  %u1_u0_1 = bitcast <2 x half> %h1_u0_1 to i32
  %pu0_u0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_2 = insertelement <8 x i32> %aown_u0_1, i32 %u0_u0_1, i32 2
  %aown_u0_3 = insertelement <8 x i32> %aown_u0_2, i32 %u1_u0_1, i32 3
  %apeer_u0_2 = insertelement <8 x i32> %apeer_u0_1, i32 %pu0_u0_1, i32 2
  %apeer_u0_3 = insertelement <8 x i32> %apeer_u0_2, i32 %pu1_u0_1, i32 3
  %rw_u0_2 = extractelement <4 x i32> %raw_u0, i32 2
  %p0_u0_2 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_2, i32 1684300900, i32 17104900)
  %p1_u0_2 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_2, i32 1684300900, i32 50790918)
  %p0h_u0_2 = bitcast i32 %p0_u0_2 to <2 x half>
  %p1h_u0_2 = bitcast i32 %p1_u0_2 to <2 x half>
  %q0_u0_2 = fadd <2 x half> %p0h_u0_2, %magic2
  %q1_u0_2 = fadd <2 x half> %p1h_u0_2, %magic2
  %h0_u0_2 = fmul <2 x half> %q0_u0_2, %scale2_u0
  %h1_u0_2 = fmul <2 x half> %q1_u0_2, %scale2_u0
  %u0_u0_2 = bitcast <2 x half> %h0_u0_2 to i32
  %u1_u0_2 = bitcast <2 x half> %h1_u0_2 to i32
  %pu0_u0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_4 = insertelement <8 x i32> %aown_u0_3, i32 %u0_u0_2, i32 4
  %aown_u0_5 = insertelement <8 x i32> %aown_u0_4, i32 %u1_u0_2, i32 5
  %apeer_u0_4 = insertelement <8 x i32> %apeer_u0_3, i32 %pu0_u0_2, i32 4
  %apeer_u0_5 = insertelement <8 x i32> %apeer_u0_4, i32 %pu1_u0_2, i32 5
  %rw_u0_3 = extractelement <4 x i32> %raw_u0, i32 3
  %p0_u0_3 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_3, i32 1684300900, i32 17104900)
  %p1_u0_3 = call i32 @llvm.amdgcn.perm(i32 %rw_u0_3, i32 1684300900, i32 50790918)
  %p0h_u0_3 = bitcast i32 %p0_u0_3 to <2 x half>
  %p1h_u0_3 = bitcast i32 %p1_u0_3 to <2 x half>
  %q0_u0_3 = fadd <2 x half> %p0h_u0_3, %magic2
  %q1_u0_3 = fadd <2 x half> %p1h_u0_3, %magic2
  %h0_u0_3 = fmul <2 x half> %q0_u0_3, %scale2_u0
  %h1_u0_3 = fmul <2 x half> %q1_u0_3, %scale2_u0
  %u0_u0_3 = bitcast <2 x half> %h0_u0_3 to i32
  %u1_u0_3 = bitcast <2 x half> %h1_u0_3 to i32
  %pu0_u0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_6 = insertelement <8 x i32> %aown_u0_5, i32 %u0_u0_3, i32 6
  %aown_u0_7 = insertelement <8 x i32> %aown_u0_6, i32 %u1_u0_3, i32 7
  %apeer_u0_6 = insertelement <8 x i32> %apeer_u0_5, i32 %pu0_u0_3, i32 6
  %apeer_u0_7 = insertelement <8 x i32> %apeer_u0_6, i32 %pu1_u0_3, i32 7
  %a_lo_u0 = bitcast <8 x i32> %aown_u0_7 to <16 x half>
  %a_hi_u0 = bitcast <8 x i32> %apeer_u0_7 to <16 x half>
  %raw_u1 = load <4 x i32>, ptr addrspace(3) %s_codes_rd_u1, align 16
  %sch_u1 = load half, ptr addrspace(3) %s_scale_rd_u1, align 2
  %scv0_u1 = insertelement <2 x half> poison, half %sch_u1, i32 0
  %scale2_u1 = shufflevector <2 x half> %scv0_u1, <2 x half> poison, <2 x i32> zeroinitializer
  %rw_u1_0 = extractelement <4 x i32> %raw_u1, i32 0
  %p0_u1_0 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_0, i32 1684300900, i32 17104900)
  %p1_u1_0 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_0, i32 1684300900, i32 50790918)
  %p0h_u1_0 = bitcast i32 %p0_u1_0 to <2 x half>
  %p1h_u1_0 = bitcast i32 %p1_u1_0 to <2 x half>
  %q0_u1_0 = fadd <2 x half> %p0h_u1_0, %magic2
  %q1_u1_0 = fadd <2 x half> %p1h_u1_0, %magic2
  %h0_u1_0 = fmul <2 x half> %q0_u1_0, %scale2_u1
  %h1_u1_0 = fmul <2 x half> %q1_u1_0, %scale2_u1
  %u0_u1_0 = bitcast <2 x half> %h0_u1_0 to i32
  %u1_u1_0 = bitcast <2 x half> %h1_u1_0 to i32
  %pu0_u1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u1_0 = insertelement <8 x i32> poison, i32 %u0_u1_0, i32 0
  %aown_u1_1 = insertelement <8 x i32> %aown_u1_0, i32 %u1_u1_0, i32 1
  %apeer_u1_0 = insertelement <8 x i32> poison, i32 %pu0_u1_0, i32 0
  %apeer_u1_1 = insertelement <8 x i32> %apeer_u1_0, i32 %pu1_u1_0, i32 1
  %rw_u1_1 = extractelement <4 x i32> %raw_u1, i32 1
  %p0_u1_1 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_1, i32 1684300900, i32 17104900)
  %p1_u1_1 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_1, i32 1684300900, i32 50790918)
  %p0h_u1_1 = bitcast i32 %p0_u1_1 to <2 x half>
  %p1h_u1_1 = bitcast i32 %p1_u1_1 to <2 x half>
  %q0_u1_1 = fadd <2 x half> %p0h_u1_1, %magic2
  %q1_u1_1 = fadd <2 x half> %p1h_u1_1, %magic2
  %h0_u1_1 = fmul <2 x half> %q0_u1_1, %scale2_u1
  %h1_u1_1 = fmul <2 x half> %q1_u1_1, %scale2_u1
  %u0_u1_1 = bitcast <2 x half> %h0_u1_1 to i32
  %u1_u1_1 = bitcast <2 x half> %h1_u1_1 to i32
  %pu0_u1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u1_2 = insertelement <8 x i32> %aown_u1_1, i32 %u0_u1_1, i32 2
  %aown_u1_3 = insertelement <8 x i32> %aown_u1_2, i32 %u1_u1_1, i32 3
  %apeer_u1_2 = insertelement <8 x i32> %apeer_u1_1, i32 %pu0_u1_1, i32 2
  %apeer_u1_3 = insertelement <8 x i32> %apeer_u1_2, i32 %pu1_u1_1, i32 3
  %rw_u1_2 = extractelement <4 x i32> %raw_u1, i32 2
  %p0_u1_2 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_2, i32 1684300900, i32 17104900)
  %p1_u1_2 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_2, i32 1684300900, i32 50790918)
  %p0h_u1_2 = bitcast i32 %p0_u1_2 to <2 x half>
  %p1h_u1_2 = bitcast i32 %p1_u1_2 to <2 x half>
  %q0_u1_2 = fadd <2 x half> %p0h_u1_2, %magic2
  %q1_u1_2 = fadd <2 x half> %p1h_u1_2, %magic2
  %h0_u1_2 = fmul <2 x half> %q0_u1_2, %scale2_u1
  %h1_u1_2 = fmul <2 x half> %q1_u1_2, %scale2_u1
  %u0_u1_2 = bitcast <2 x half> %h0_u1_2 to i32
  %u1_u1_2 = bitcast <2 x half> %h1_u1_2 to i32
  %pu0_u1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u1_4 = insertelement <8 x i32> %aown_u1_3, i32 %u0_u1_2, i32 4
  %aown_u1_5 = insertelement <8 x i32> %aown_u1_4, i32 %u1_u1_2, i32 5
  %apeer_u1_4 = insertelement <8 x i32> %apeer_u1_3, i32 %pu0_u1_2, i32 4
  %apeer_u1_5 = insertelement <8 x i32> %apeer_u1_4, i32 %pu1_u1_2, i32 5
  %rw_u1_3 = extractelement <4 x i32> %raw_u1, i32 3
  %p0_u1_3 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_3, i32 1684300900, i32 17104900)
  %p1_u1_3 = call i32 @llvm.amdgcn.perm(i32 %rw_u1_3, i32 1684300900, i32 50790918)
  %p0h_u1_3 = bitcast i32 %p0_u1_3 to <2 x half>
  %p1h_u1_3 = bitcast i32 %p1_u1_3 to <2 x half>
  %q0_u1_3 = fadd <2 x half> %p0h_u1_3, %magic2
  %q1_u1_3 = fadd <2 x half> %p1h_u1_3, %magic2
  %h0_u1_3 = fmul <2 x half> %q0_u1_3, %scale2_u1
  %h1_u1_3 = fmul <2 x half> %q1_u1_3, %scale2_u1
  %u0_u1_3 = bitcast <2 x half> %h0_u1_3 to i32
  %u1_u1_3 = bitcast <2 x half> %h1_u1_3 to i32
  %pu0_u1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u1_6 = insertelement <8 x i32> %aown_u1_5, i32 %u0_u1_3, i32 6
  %aown_u1_7 = insertelement <8 x i32> %aown_u1_6, i32 %u1_u1_3, i32 7
  %apeer_u1_6 = insertelement <8 x i32> %apeer_u1_5, i32 %pu0_u1_3, i32 6
  %apeer_u1_7 = insertelement <8 x i32> %apeer_u1_6, i32 %pu1_u1_3, i32 7
  %a_lo_u1 = bitcast <8 x i32> %aown_u1_7 to <16 x half>
  %a_hi_u1 = bitcast <8 x i32> %apeer_u1_7 to <16 x half>
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_0_0 = add i32 %b_first_base, 8704
  %bptr_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_0_0
  %bv_0_0 = load <4 x i32>, ptr addrspace(3) %bptr_0_0, align 16
  %boff_0_1 = add i32 %b_first_base, 9744
  %bptr_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_0_1
  %bv_0_1 = load <4 x i32>, ptr addrspace(3) %bptr_0_1, align 16
  %boff_0_2 = add i32 %b_second_base, 8704
  %bptr_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_0_2
  %bv_0_2 = load <4 x i32>, ptr addrspace(3) %bptr_0_2, align 16
  %boff_0_3 = add i32 %b_second_base, 9744
  %bptr_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_0_3
  %bv_0_3 = load <4 x i32>, ptr addrspace(3) %bptr_0_3, align 16
  %blo_u_0 = shufflevector <4 x i32> %bv_0_0, <4 x i32> %bv_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_0 = shufflevector <4 x i32> %bv_0_2, <4 x i32> %bv_0_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_0 = bitcast <8 x i32> %blo_u_0 to <16 x half>
  %b_hi_0 = bitcast <8 x i32> %bhi_u_0 to <16 x half>
  %acc_u0_0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0, <16 x half> %b_lo_0, <8 x float> %acc_u0_0)
  %acc_u1_0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u1, <16 x half> %b_lo_0, <8 x float> %acc_u1_0)
  %acc_u0_0_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0, <16 x half> %b_hi_0, <8 x float> %acc_u0_0_m)
  %acc_u1_0_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u1, <16 x half> %b_hi_0, <8 x float> %acc_u1_0_m)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_1_0 = add i32 %b_first_base, 8960
  %bptr_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_1_0
  %bv_1_0 = load <4 x i32>, ptr addrspace(3) %bptr_1_0, align 16
  %boff_1_1 = add i32 %b_first_base, 10000
  %bptr_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_1_1
  %bv_1_1 = load <4 x i32>, ptr addrspace(3) %bptr_1_1, align 16
  %boff_1_2 = add i32 %b_second_base, 8960
  %bptr_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_1_2
  %bv_1_2 = load <4 x i32>, ptr addrspace(3) %bptr_1_2, align 16
  %boff_1_3 = add i32 %b_second_base, 10000
  %bptr_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_1_3
  %bv_1_3 = load <4 x i32>, ptr addrspace(3) %bptr_1_3, align 16
  %blo_u_1 = shufflevector <4 x i32> %bv_1_0, <4 x i32> %bv_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_1 = shufflevector <4 x i32> %bv_1_2, <4 x i32> %bv_1_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_1 = bitcast <8 x i32> %blo_u_1 to <16 x half>
  %b_hi_1 = bitcast <8 x i32> %bhi_u_1 to <16 x half>
  %acc_u0_1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0, <16 x half> %b_lo_1, <8 x float> %acc_u0_1)
  %acc_u1_1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u1, <16 x half> %b_lo_1, <8 x float> %acc_u1_1)
  %acc_u0_1_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0, <16 x half> %b_hi_1, <8 x float> %acc_u0_1_m)
  %acc_u1_1_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u1, <16 x half> %b_hi_1, <8 x float> %acc_u1_1_m)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_2_0 = add i32 %b_first_base, 9216
  %bptr_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_2_0
  %bv_2_0 = load <4 x i32>, ptr addrspace(3) %bptr_2_0, align 16
  %boff_2_1 = add i32 %b_first_base, 10256
  %bptr_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_2_1
  %bv_2_1 = load <4 x i32>, ptr addrspace(3) %bptr_2_1, align 16
  %boff_2_2 = add i32 %b_second_base, 9216
  %bptr_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_2_2
  %bv_2_2 = load <4 x i32>, ptr addrspace(3) %bptr_2_2, align 16
  %boff_2_3 = add i32 %b_second_base, 10256
  %bptr_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_2_3
  %bv_2_3 = load <4 x i32>, ptr addrspace(3) %bptr_2_3, align 16
  %blo_u_2 = shufflevector <4 x i32> %bv_2_0, <4 x i32> %bv_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_2 = shufflevector <4 x i32> %bv_2_2, <4 x i32> %bv_2_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_2 = bitcast <8 x i32> %blo_u_2 to <16 x half>
  %b_hi_2 = bitcast <8 x i32> %bhi_u_2 to <16 x half>
  %acc_u0_2_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0, <16 x half> %b_lo_2, <8 x float> %acc_u0_2)
  %acc_u1_2_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u1, <16 x half> %b_lo_2, <8 x float> %acc_u1_2)
  %acc_u0_2_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0, <16 x half> %b_hi_2, <8 x float> %acc_u0_2_m)
  %acc_u1_2_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u1, <16 x half> %b_hi_2, <8 x float> %acc_u1_2_m)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_3_0 = add i32 %b_first_base, 9472
  %bptr_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_3_0
  %bv_3_0 = load <4 x i32>, ptr addrspace(3) %bptr_3_0, align 16
  %boff_3_1 = add i32 %b_first_base, 10512
  %bptr_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_3_1
  %bv_3_1 = load <4 x i32>, ptr addrspace(3) %bptr_3_1, align 16
  %boff_3_2 = add i32 %b_second_base, 9472
  %bptr_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_3_2
  %bv_3_2 = load <4 x i32>, ptr addrspace(3) %bptr_3_2, align 16
  %boff_3_3 = add i32 %b_second_base, 10512
  %bptr_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_lds, i32 %boff_3_3
  %bv_3_3 = load <4 x i32>, ptr addrspace(3) %bptr_3_3, align 16
  %blo_u_3 = shufflevector <4 x i32> %bv_3_0, <4 x i32> %bv_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_3 = shufflevector <4 x i32> %bv_3_2, <4 x i32> %bv_3_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_3 = bitcast <8 x i32> %blo_u_3 to <16 x half>
  %b_hi_3 = bitcast <8 x i32> %bhi_u_3 to <16 x half>
  %acc_u0_3_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0, <16 x half> %b_lo_3, <8 x float> %acc_u0_3)
  %acc_u1_3_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u1, <16 x half> %b_lo_3, <8 x float> %acc_u1_3)
  %acc_u0_3_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0, <16 x half> %b_hi_3, <8 x float> %acc_u0_3_m)
  %acc_u1_3_out = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u1, <16 x half> %b_hi_3, <8 x float> %acc_u1_3_m)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  fence syncscope("workgroup") release
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  fence syncscope("workgroup") acquire
  br label %stage_latch
stage_latch:
  br i1 %has_next, label %stage_loop, label %epilogue
epilogue:
  %eacc_u0_0 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_0_out, %stage_latch ]
  %eacc_u0_1 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_1_out, %stage_latch ]
  %eacc_u0_2 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_2_out, %stage_latch ]
  %eacc_u0_3 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_3_out, %stage_latch ]
  %eacc_u1_0 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_0_out, %stage_latch ]
  %eacc_u1_1 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_1_out, %stage_latch ]
  %eacc_u1_2 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_2_out, %stage_latch ]
  %eacc_u1_3 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u1_3_out, %stage_latch ]
  %ew16 = shl i32 %wave_id, 4
  %erow_base = add i32 %row0, %ew16
  %erow_h = add i32 %erow_base, %half_id
  %n64 = zext i32 %n to i64
  %n2_64 = shl i64 %n64, 1
  %er_end_u0 = add i32 %erow_base, 15
  %efull_u0 = icmp slt i32 %er_end_u0, %m
  %er_u0_0 = add i32 %erow_h, 0
  %er64_u0_0 = zext i32 %er_u0_0 to i64
  %eyrow_u0_0 = mul i64 %er64_u0_0, %n64
  %er_end_u1 = add i32 %erow_base, 143
  %efull_u1 = icmp slt i32 %er_end_u1, %m
  %er_u1_0 = add i32 %erow_h, 128
  %er64_u1_0 = zext i32 %er_u1_0 to i64
  %eyrow_u1_0 = mul i64 %er64_u1_0, %n64
  %ecol_b0 = add i32 %col0, 0
  %ecol0 = add i32 %ecol_b0, %sub_lane
  %ecol_ok0 = icmp slt i32 %ecol0, %n
  %ecol64_0 = zext i32 %ecol0 to i64
  br i1 %ecol_ok0, label %epi_j0, label %epi_j0_end
epi_j0:
  br i1 %efull_u0, label %epi_fast_0_0, label %epi_slow_0_0
epi_fast_0_0:
  %efidx_0_0_0 = add i64 %eyrow_u0_0, %ecol64_0
  %efptr_0_0_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_0
  %efval_0_0_0 = extractelement <8 x float> %eacc_u0_0, i32 0
  store float %efval_0_0_0, ptr addrspace(1) %efptr_0_0_0, align 4
  %efidx_0_0_1 = add i64 %efidx_0_0_0, %n2_64
  %efptr_0_0_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_1
  %efval_0_0_1 = extractelement <8 x float> %eacc_u0_0, i32 1
  store float %efval_0_0_1, ptr addrspace(1) %efptr_0_0_1, align 4
  %efidx_0_0_2 = add i64 %efidx_0_0_1, %n2_64
  %efptr_0_0_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_2
  %efval_0_0_2 = extractelement <8 x float> %eacc_u0_0, i32 2
  store float %efval_0_0_2, ptr addrspace(1) %efptr_0_0_2, align 4
  %efidx_0_0_3 = add i64 %efidx_0_0_2, %n2_64
  %efptr_0_0_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_3
  %efval_0_0_3 = extractelement <8 x float> %eacc_u0_0, i32 3
  store float %efval_0_0_3, ptr addrspace(1) %efptr_0_0_3, align 4
  %efidx_0_0_4 = add i64 %efidx_0_0_3, %n2_64
  %efptr_0_0_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_4
  %efval_0_0_4 = extractelement <8 x float> %eacc_u0_0, i32 4
  store float %efval_0_0_4, ptr addrspace(1) %efptr_0_0_4, align 4
  %efidx_0_0_5 = add i64 %efidx_0_0_4, %n2_64
  %efptr_0_0_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_5
  %efval_0_0_5 = extractelement <8 x float> %eacc_u0_0, i32 5
  store float %efval_0_0_5, ptr addrspace(1) %efptr_0_0_5, align 4
  %efidx_0_0_6 = add i64 %efidx_0_0_5, %n2_64
  %efptr_0_0_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_6
  %efval_0_0_6 = extractelement <8 x float> %eacc_u0_0, i32 6
  store float %efval_0_0_6, ptr addrspace(1) %efptr_0_0_6, align 4
  %efidx_0_0_7 = add i64 %efidx_0_0_6, %n2_64
  %efptr_0_0_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_0_7
  %efval_0_0_7 = extractelement <8 x float> %eacc_u0_0, i32 7
  store float %efval_0_0_7, ptr addrspace(1) %efptr_0_0_7, align 4
  br label %epi_u_end_0_0
epi_slow_0_0:
  %er_0_0_0 = add i32 %erow_h, 0
  %erok_0_0_0 = icmp slt i32 %er_0_0_0, %m
  br i1 %erok_0_0_0, label %epi_s_0_0_0, label %epi_n_0_0_0
epi_s_0_0_0:
  %er64_0_0_0 = zext i32 %er_0_0_0 to i64
  %eyrow_0_0_0 = mul i64 %er64_0_0_0, %n64
  %eyidx_0_0_0 = add i64 %eyrow_0_0_0, %ecol64_0
  %eyptr_0_0_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_0
  %eval_0_0_0 = extractelement <8 x float> %eacc_u0_0, i32 0
  store float %eval_0_0_0, ptr addrspace(1) %eyptr_0_0_0, align 4
  br label %epi_n_0_0_0
epi_n_0_0_0:
  %er_0_0_1 = add i32 %erow_h, 2
  %erok_0_0_1 = icmp slt i32 %er_0_0_1, %m
  br i1 %erok_0_0_1, label %epi_s_0_0_1, label %epi_n_0_0_1
epi_s_0_0_1:
  %er64_0_0_1 = zext i32 %er_0_0_1 to i64
  %eyrow_0_0_1 = mul i64 %er64_0_0_1, %n64
  %eyidx_0_0_1 = add i64 %eyrow_0_0_1, %ecol64_0
  %eyptr_0_0_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_1
  %eval_0_0_1 = extractelement <8 x float> %eacc_u0_0, i32 1
  store float %eval_0_0_1, ptr addrspace(1) %eyptr_0_0_1, align 4
  br label %epi_n_0_0_1
epi_n_0_0_1:
  %er_0_0_2 = add i32 %erow_h, 4
  %erok_0_0_2 = icmp slt i32 %er_0_0_2, %m
  br i1 %erok_0_0_2, label %epi_s_0_0_2, label %epi_n_0_0_2
epi_s_0_0_2:
  %er64_0_0_2 = zext i32 %er_0_0_2 to i64
  %eyrow_0_0_2 = mul i64 %er64_0_0_2, %n64
  %eyidx_0_0_2 = add i64 %eyrow_0_0_2, %ecol64_0
  %eyptr_0_0_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_2
  %eval_0_0_2 = extractelement <8 x float> %eacc_u0_0, i32 2
  store float %eval_0_0_2, ptr addrspace(1) %eyptr_0_0_2, align 4
  br label %epi_n_0_0_2
epi_n_0_0_2:
  %er_0_0_3 = add i32 %erow_h, 6
  %erok_0_0_3 = icmp slt i32 %er_0_0_3, %m
  br i1 %erok_0_0_3, label %epi_s_0_0_3, label %epi_n_0_0_3
epi_s_0_0_3:
  %er64_0_0_3 = zext i32 %er_0_0_3 to i64
  %eyrow_0_0_3 = mul i64 %er64_0_0_3, %n64
  %eyidx_0_0_3 = add i64 %eyrow_0_0_3, %ecol64_0
  %eyptr_0_0_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_3
  %eval_0_0_3 = extractelement <8 x float> %eacc_u0_0, i32 3
  store float %eval_0_0_3, ptr addrspace(1) %eyptr_0_0_3, align 4
  br label %epi_n_0_0_3
epi_n_0_0_3:
  %er_0_0_4 = add i32 %erow_h, 8
  %erok_0_0_4 = icmp slt i32 %er_0_0_4, %m
  br i1 %erok_0_0_4, label %epi_s_0_0_4, label %epi_n_0_0_4
epi_s_0_0_4:
  %er64_0_0_4 = zext i32 %er_0_0_4 to i64
  %eyrow_0_0_4 = mul i64 %er64_0_0_4, %n64
  %eyidx_0_0_4 = add i64 %eyrow_0_0_4, %ecol64_0
  %eyptr_0_0_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_4
  %eval_0_0_4 = extractelement <8 x float> %eacc_u0_0, i32 4
  store float %eval_0_0_4, ptr addrspace(1) %eyptr_0_0_4, align 4
  br label %epi_n_0_0_4
epi_n_0_0_4:
  %er_0_0_5 = add i32 %erow_h, 10
  %erok_0_0_5 = icmp slt i32 %er_0_0_5, %m
  br i1 %erok_0_0_5, label %epi_s_0_0_5, label %epi_n_0_0_5
epi_s_0_0_5:
  %er64_0_0_5 = zext i32 %er_0_0_5 to i64
  %eyrow_0_0_5 = mul i64 %er64_0_0_5, %n64
  %eyidx_0_0_5 = add i64 %eyrow_0_0_5, %ecol64_0
  %eyptr_0_0_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_5
  %eval_0_0_5 = extractelement <8 x float> %eacc_u0_0, i32 5
  store float %eval_0_0_5, ptr addrspace(1) %eyptr_0_0_5, align 4
  br label %epi_n_0_0_5
epi_n_0_0_5:
  %er_0_0_6 = add i32 %erow_h, 12
  %erok_0_0_6 = icmp slt i32 %er_0_0_6, %m
  br i1 %erok_0_0_6, label %epi_s_0_0_6, label %epi_n_0_0_6
epi_s_0_0_6:
  %er64_0_0_6 = zext i32 %er_0_0_6 to i64
  %eyrow_0_0_6 = mul i64 %er64_0_0_6, %n64
  %eyidx_0_0_6 = add i64 %eyrow_0_0_6, %ecol64_0
  %eyptr_0_0_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_6
  %eval_0_0_6 = extractelement <8 x float> %eacc_u0_0, i32 6
  store float %eval_0_0_6, ptr addrspace(1) %eyptr_0_0_6, align 4
  br label %epi_n_0_0_6
epi_n_0_0_6:
  %er_0_0_7 = add i32 %erow_h, 14
  %erok_0_0_7 = icmp slt i32 %er_0_0_7, %m
  br i1 %erok_0_0_7, label %epi_s_0_0_7, label %epi_n_0_0_7
epi_s_0_0_7:
  %er64_0_0_7 = zext i32 %er_0_0_7 to i64
  %eyrow_0_0_7 = mul i64 %er64_0_0_7, %n64
  %eyidx_0_0_7 = add i64 %eyrow_0_0_7, %ecol64_0
  %eyptr_0_0_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_0_7
  %eval_0_0_7 = extractelement <8 x float> %eacc_u0_0, i32 7
  store float %eval_0_0_7, ptr addrspace(1) %eyptr_0_0_7, align 4
  br label %epi_n_0_0_7
epi_n_0_0_7:
  br label %epi_u_end_0_0
epi_u_end_0_0:
  br i1 %efull_u1, label %epi_fast_1_0, label %epi_slow_1_0
epi_fast_1_0:
  %efidx_1_0_0 = add i64 %eyrow_u1_0, %ecol64_0
  %efptr_1_0_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_0
  %efval_1_0_0 = extractelement <8 x float> %eacc_u1_0, i32 0
  store float %efval_1_0_0, ptr addrspace(1) %efptr_1_0_0, align 4
  %efidx_1_0_1 = add i64 %efidx_1_0_0, %n2_64
  %efptr_1_0_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_1
  %efval_1_0_1 = extractelement <8 x float> %eacc_u1_0, i32 1
  store float %efval_1_0_1, ptr addrspace(1) %efptr_1_0_1, align 4
  %efidx_1_0_2 = add i64 %efidx_1_0_1, %n2_64
  %efptr_1_0_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_2
  %efval_1_0_2 = extractelement <8 x float> %eacc_u1_0, i32 2
  store float %efval_1_0_2, ptr addrspace(1) %efptr_1_0_2, align 4
  %efidx_1_0_3 = add i64 %efidx_1_0_2, %n2_64
  %efptr_1_0_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_3
  %efval_1_0_3 = extractelement <8 x float> %eacc_u1_0, i32 3
  store float %efval_1_0_3, ptr addrspace(1) %efptr_1_0_3, align 4
  %efidx_1_0_4 = add i64 %efidx_1_0_3, %n2_64
  %efptr_1_0_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_4
  %efval_1_0_4 = extractelement <8 x float> %eacc_u1_0, i32 4
  store float %efval_1_0_4, ptr addrspace(1) %efptr_1_0_4, align 4
  %efidx_1_0_5 = add i64 %efidx_1_0_4, %n2_64
  %efptr_1_0_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_5
  %efval_1_0_5 = extractelement <8 x float> %eacc_u1_0, i32 5
  store float %efval_1_0_5, ptr addrspace(1) %efptr_1_0_5, align 4
  %efidx_1_0_6 = add i64 %efidx_1_0_5, %n2_64
  %efptr_1_0_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_6
  %efval_1_0_6 = extractelement <8 x float> %eacc_u1_0, i32 6
  store float %efval_1_0_6, ptr addrspace(1) %efptr_1_0_6, align 4
  %efidx_1_0_7 = add i64 %efidx_1_0_6, %n2_64
  %efptr_1_0_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_0_7
  %efval_1_0_7 = extractelement <8 x float> %eacc_u1_0, i32 7
  store float %efval_1_0_7, ptr addrspace(1) %efptr_1_0_7, align 4
  br label %epi_u_end_1_0
epi_slow_1_0:
  %er_1_0_0 = add i32 %erow_h, 128
  %erok_1_0_0 = icmp slt i32 %er_1_0_0, %m
  br i1 %erok_1_0_0, label %epi_s_1_0_0, label %epi_n_1_0_0
epi_s_1_0_0:
  %er64_1_0_0 = zext i32 %er_1_0_0 to i64
  %eyrow_1_0_0 = mul i64 %er64_1_0_0, %n64
  %eyidx_1_0_0 = add i64 %eyrow_1_0_0, %ecol64_0
  %eyptr_1_0_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_0
  %eval_1_0_0 = extractelement <8 x float> %eacc_u1_0, i32 0
  store float %eval_1_0_0, ptr addrspace(1) %eyptr_1_0_0, align 4
  br label %epi_n_1_0_0
epi_n_1_0_0:
  %er_1_0_1 = add i32 %erow_h, 130
  %erok_1_0_1 = icmp slt i32 %er_1_0_1, %m
  br i1 %erok_1_0_1, label %epi_s_1_0_1, label %epi_n_1_0_1
epi_s_1_0_1:
  %er64_1_0_1 = zext i32 %er_1_0_1 to i64
  %eyrow_1_0_1 = mul i64 %er64_1_0_1, %n64
  %eyidx_1_0_1 = add i64 %eyrow_1_0_1, %ecol64_0
  %eyptr_1_0_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_1
  %eval_1_0_1 = extractelement <8 x float> %eacc_u1_0, i32 1
  store float %eval_1_0_1, ptr addrspace(1) %eyptr_1_0_1, align 4
  br label %epi_n_1_0_1
epi_n_1_0_1:
  %er_1_0_2 = add i32 %erow_h, 132
  %erok_1_0_2 = icmp slt i32 %er_1_0_2, %m
  br i1 %erok_1_0_2, label %epi_s_1_0_2, label %epi_n_1_0_2
epi_s_1_0_2:
  %er64_1_0_2 = zext i32 %er_1_0_2 to i64
  %eyrow_1_0_2 = mul i64 %er64_1_0_2, %n64
  %eyidx_1_0_2 = add i64 %eyrow_1_0_2, %ecol64_0
  %eyptr_1_0_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_2
  %eval_1_0_2 = extractelement <8 x float> %eacc_u1_0, i32 2
  store float %eval_1_0_2, ptr addrspace(1) %eyptr_1_0_2, align 4
  br label %epi_n_1_0_2
epi_n_1_0_2:
  %er_1_0_3 = add i32 %erow_h, 134
  %erok_1_0_3 = icmp slt i32 %er_1_0_3, %m
  br i1 %erok_1_0_3, label %epi_s_1_0_3, label %epi_n_1_0_3
epi_s_1_0_3:
  %er64_1_0_3 = zext i32 %er_1_0_3 to i64
  %eyrow_1_0_3 = mul i64 %er64_1_0_3, %n64
  %eyidx_1_0_3 = add i64 %eyrow_1_0_3, %ecol64_0
  %eyptr_1_0_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_3
  %eval_1_0_3 = extractelement <8 x float> %eacc_u1_0, i32 3
  store float %eval_1_0_3, ptr addrspace(1) %eyptr_1_0_3, align 4
  br label %epi_n_1_0_3
epi_n_1_0_3:
  %er_1_0_4 = add i32 %erow_h, 136
  %erok_1_0_4 = icmp slt i32 %er_1_0_4, %m
  br i1 %erok_1_0_4, label %epi_s_1_0_4, label %epi_n_1_0_4
epi_s_1_0_4:
  %er64_1_0_4 = zext i32 %er_1_0_4 to i64
  %eyrow_1_0_4 = mul i64 %er64_1_0_4, %n64
  %eyidx_1_0_4 = add i64 %eyrow_1_0_4, %ecol64_0
  %eyptr_1_0_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_4
  %eval_1_0_4 = extractelement <8 x float> %eacc_u1_0, i32 4
  store float %eval_1_0_4, ptr addrspace(1) %eyptr_1_0_4, align 4
  br label %epi_n_1_0_4
epi_n_1_0_4:
  %er_1_0_5 = add i32 %erow_h, 138
  %erok_1_0_5 = icmp slt i32 %er_1_0_5, %m
  br i1 %erok_1_0_5, label %epi_s_1_0_5, label %epi_n_1_0_5
epi_s_1_0_5:
  %er64_1_0_5 = zext i32 %er_1_0_5 to i64
  %eyrow_1_0_5 = mul i64 %er64_1_0_5, %n64
  %eyidx_1_0_5 = add i64 %eyrow_1_0_5, %ecol64_0
  %eyptr_1_0_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_5
  %eval_1_0_5 = extractelement <8 x float> %eacc_u1_0, i32 5
  store float %eval_1_0_5, ptr addrspace(1) %eyptr_1_0_5, align 4
  br label %epi_n_1_0_5
epi_n_1_0_5:
  %er_1_0_6 = add i32 %erow_h, 140
  %erok_1_0_6 = icmp slt i32 %er_1_0_6, %m
  br i1 %erok_1_0_6, label %epi_s_1_0_6, label %epi_n_1_0_6
epi_s_1_0_6:
  %er64_1_0_6 = zext i32 %er_1_0_6 to i64
  %eyrow_1_0_6 = mul i64 %er64_1_0_6, %n64
  %eyidx_1_0_6 = add i64 %eyrow_1_0_6, %ecol64_0
  %eyptr_1_0_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_6
  %eval_1_0_6 = extractelement <8 x float> %eacc_u1_0, i32 6
  store float %eval_1_0_6, ptr addrspace(1) %eyptr_1_0_6, align 4
  br label %epi_n_1_0_6
epi_n_1_0_6:
  %er_1_0_7 = add i32 %erow_h, 142
  %erok_1_0_7 = icmp slt i32 %er_1_0_7, %m
  br i1 %erok_1_0_7, label %epi_s_1_0_7, label %epi_n_1_0_7
epi_s_1_0_7:
  %er64_1_0_7 = zext i32 %er_1_0_7 to i64
  %eyrow_1_0_7 = mul i64 %er64_1_0_7, %n64
  %eyidx_1_0_7 = add i64 %eyrow_1_0_7, %ecol64_0
  %eyptr_1_0_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_0_7
  %eval_1_0_7 = extractelement <8 x float> %eacc_u1_0, i32 7
  store float %eval_1_0_7, ptr addrspace(1) %eyptr_1_0_7, align 4
  br label %epi_n_1_0_7
epi_n_1_0_7:
  br label %epi_u_end_1_0
epi_u_end_1_0:
  br label %epi_j0_end
epi_j0_end:
  %ecol_b1 = add i32 %col0, 16
  %ecol1 = add i32 %ecol_b1, %sub_lane
  %ecol_ok1 = icmp slt i32 %ecol1, %n
  %ecol64_1 = zext i32 %ecol1 to i64
  br i1 %ecol_ok1, label %epi_j1, label %epi_j1_end
epi_j1:
  br i1 %efull_u0, label %epi_fast_0_1, label %epi_slow_0_1
epi_fast_0_1:
  %efidx_0_1_0 = add i64 %eyrow_u0_0, %ecol64_1
  %efptr_0_1_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_0
  %efval_0_1_0 = extractelement <8 x float> %eacc_u0_1, i32 0
  store float %efval_0_1_0, ptr addrspace(1) %efptr_0_1_0, align 4
  %efidx_0_1_1 = add i64 %efidx_0_1_0, %n2_64
  %efptr_0_1_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_1
  %efval_0_1_1 = extractelement <8 x float> %eacc_u0_1, i32 1
  store float %efval_0_1_1, ptr addrspace(1) %efptr_0_1_1, align 4
  %efidx_0_1_2 = add i64 %efidx_0_1_1, %n2_64
  %efptr_0_1_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_2
  %efval_0_1_2 = extractelement <8 x float> %eacc_u0_1, i32 2
  store float %efval_0_1_2, ptr addrspace(1) %efptr_0_1_2, align 4
  %efidx_0_1_3 = add i64 %efidx_0_1_2, %n2_64
  %efptr_0_1_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_3
  %efval_0_1_3 = extractelement <8 x float> %eacc_u0_1, i32 3
  store float %efval_0_1_3, ptr addrspace(1) %efptr_0_1_3, align 4
  %efidx_0_1_4 = add i64 %efidx_0_1_3, %n2_64
  %efptr_0_1_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_4
  %efval_0_1_4 = extractelement <8 x float> %eacc_u0_1, i32 4
  store float %efval_0_1_4, ptr addrspace(1) %efptr_0_1_4, align 4
  %efidx_0_1_5 = add i64 %efidx_0_1_4, %n2_64
  %efptr_0_1_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_5
  %efval_0_1_5 = extractelement <8 x float> %eacc_u0_1, i32 5
  store float %efval_0_1_5, ptr addrspace(1) %efptr_0_1_5, align 4
  %efidx_0_1_6 = add i64 %efidx_0_1_5, %n2_64
  %efptr_0_1_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_6
  %efval_0_1_6 = extractelement <8 x float> %eacc_u0_1, i32 6
  store float %efval_0_1_6, ptr addrspace(1) %efptr_0_1_6, align 4
  %efidx_0_1_7 = add i64 %efidx_0_1_6, %n2_64
  %efptr_0_1_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_1_7
  %efval_0_1_7 = extractelement <8 x float> %eacc_u0_1, i32 7
  store float %efval_0_1_7, ptr addrspace(1) %efptr_0_1_7, align 4
  br label %epi_u_end_0_1
epi_slow_0_1:
  %er_0_1_0 = add i32 %erow_h, 0
  %erok_0_1_0 = icmp slt i32 %er_0_1_0, %m
  br i1 %erok_0_1_0, label %epi_s_0_1_0, label %epi_n_0_1_0
epi_s_0_1_0:
  %er64_0_1_0 = zext i32 %er_0_1_0 to i64
  %eyrow_0_1_0 = mul i64 %er64_0_1_0, %n64
  %eyidx_0_1_0 = add i64 %eyrow_0_1_0, %ecol64_1
  %eyptr_0_1_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_0
  %eval_0_1_0 = extractelement <8 x float> %eacc_u0_1, i32 0
  store float %eval_0_1_0, ptr addrspace(1) %eyptr_0_1_0, align 4
  br label %epi_n_0_1_0
epi_n_0_1_0:
  %er_0_1_1 = add i32 %erow_h, 2
  %erok_0_1_1 = icmp slt i32 %er_0_1_1, %m
  br i1 %erok_0_1_1, label %epi_s_0_1_1, label %epi_n_0_1_1
epi_s_0_1_1:
  %er64_0_1_1 = zext i32 %er_0_1_1 to i64
  %eyrow_0_1_1 = mul i64 %er64_0_1_1, %n64
  %eyidx_0_1_1 = add i64 %eyrow_0_1_1, %ecol64_1
  %eyptr_0_1_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_1
  %eval_0_1_1 = extractelement <8 x float> %eacc_u0_1, i32 1
  store float %eval_0_1_1, ptr addrspace(1) %eyptr_0_1_1, align 4
  br label %epi_n_0_1_1
epi_n_0_1_1:
  %er_0_1_2 = add i32 %erow_h, 4
  %erok_0_1_2 = icmp slt i32 %er_0_1_2, %m
  br i1 %erok_0_1_2, label %epi_s_0_1_2, label %epi_n_0_1_2
epi_s_0_1_2:
  %er64_0_1_2 = zext i32 %er_0_1_2 to i64
  %eyrow_0_1_2 = mul i64 %er64_0_1_2, %n64
  %eyidx_0_1_2 = add i64 %eyrow_0_1_2, %ecol64_1
  %eyptr_0_1_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_2
  %eval_0_1_2 = extractelement <8 x float> %eacc_u0_1, i32 2
  store float %eval_0_1_2, ptr addrspace(1) %eyptr_0_1_2, align 4
  br label %epi_n_0_1_2
epi_n_0_1_2:
  %er_0_1_3 = add i32 %erow_h, 6
  %erok_0_1_3 = icmp slt i32 %er_0_1_3, %m
  br i1 %erok_0_1_3, label %epi_s_0_1_3, label %epi_n_0_1_3
epi_s_0_1_3:
  %er64_0_1_3 = zext i32 %er_0_1_3 to i64
  %eyrow_0_1_3 = mul i64 %er64_0_1_3, %n64
  %eyidx_0_1_3 = add i64 %eyrow_0_1_3, %ecol64_1
  %eyptr_0_1_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_3
  %eval_0_1_3 = extractelement <8 x float> %eacc_u0_1, i32 3
  store float %eval_0_1_3, ptr addrspace(1) %eyptr_0_1_3, align 4
  br label %epi_n_0_1_3
epi_n_0_1_3:
  %er_0_1_4 = add i32 %erow_h, 8
  %erok_0_1_4 = icmp slt i32 %er_0_1_4, %m
  br i1 %erok_0_1_4, label %epi_s_0_1_4, label %epi_n_0_1_4
epi_s_0_1_4:
  %er64_0_1_4 = zext i32 %er_0_1_4 to i64
  %eyrow_0_1_4 = mul i64 %er64_0_1_4, %n64
  %eyidx_0_1_4 = add i64 %eyrow_0_1_4, %ecol64_1
  %eyptr_0_1_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_4
  %eval_0_1_4 = extractelement <8 x float> %eacc_u0_1, i32 4
  store float %eval_0_1_4, ptr addrspace(1) %eyptr_0_1_4, align 4
  br label %epi_n_0_1_4
epi_n_0_1_4:
  %er_0_1_5 = add i32 %erow_h, 10
  %erok_0_1_5 = icmp slt i32 %er_0_1_5, %m
  br i1 %erok_0_1_5, label %epi_s_0_1_5, label %epi_n_0_1_5
epi_s_0_1_5:
  %er64_0_1_5 = zext i32 %er_0_1_5 to i64
  %eyrow_0_1_5 = mul i64 %er64_0_1_5, %n64
  %eyidx_0_1_5 = add i64 %eyrow_0_1_5, %ecol64_1
  %eyptr_0_1_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_5
  %eval_0_1_5 = extractelement <8 x float> %eacc_u0_1, i32 5
  store float %eval_0_1_5, ptr addrspace(1) %eyptr_0_1_5, align 4
  br label %epi_n_0_1_5
epi_n_0_1_5:
  %er_0_1_6 = add i32 %erow_h, 12
  %erok_0_1_6 = icmp slt i32 %er_0_1_6, %m
  br i1 %erok_0_1_6, label %epi_s_0_1_6, label %epi_n_0_1_6
epi_s_0_1_6:
  %er64_0_1_6 = zext i32 %er_0_1_6 to i64
  %eyrow_0_1_6 = mul i64 %er64_0_1_6, %n64
  %eyidx_0_1_6 = add i64 %eyrow_0_1_6, %ecol64_1
  %eyptr_0_1_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_6
  %eval_0_1_6 = extractelement <8 x float> %eacc_u0_1, i32 6
  store float %eval_0_1_6, ptr addrspace(1) %eyptr_0_1_6, align 4
  br label %epi_n_0_1_6
epi_n_0_1_6:
  %er_0_1_7 = add i32 %erow_h, 14
  %erok_0_1_7 = icmp slt i32 %er_0_1_7, %m
  br i1 %erok_0_1_7, label %epi_s_0_1_7, label %epi_n_0_1_7
epi_s_0_1_7:
  %er64_0_1_7 = zext i32 %er_0_1_7 to i64
  %eyrow_0_1_7 = mul i64 %er64_0_1_7, %n64
  %eyidx_0_1_7 = add i64 %eyrow_0_1_7, %ecol64_1
  %eyptr_0_1_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_1_7
  %eval_0_1_7 = extractelement <8 x float> %eacc_u0_1, i32 7
  store float %eval_0_1_7, ptr addrspace(1) %eyptr_0_1_7, align 4
  br label %epi_n_0_1_7
epi_n_0_1_7:
  br label %epi_u_end_0_1
epi_u_end_0_1:
  br i1 %efull_u1, label %epi_fast_1_1, label %epi_slow_1_1
epi_fast_1_1:
  %efidx_1_1_0 = add i64 %eyrow_u1_0, %ecol64_1
  %efptr_1_1_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_0
  %efval_1_1_0 = extractelement <8 x float> %eacc_u1_1, i32 0
  store float %efval_1_1_0, ptr addrspace(1) %efptr_1_1_0, align 4
  %efidx_1_1_1 = add i64 %efidx_1_1_0, %n2_64
  %efptr_1_1_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_1
  %efval_1_1_1 = extractelement <8 x float> %eacc_u1_1, i32 1
  store float %efval_1_1_1, ptr addrspace(1) %efptr_1_1_1, align 4
  %efidx_1_1_2 = add i64 %efidx_1_1_1, %n2_64
  %efptr_1_1_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_2
  %efval_1_1_2 = extractelement <8 x float> %eacc_u1_1, i32 2
  store float %efval_1_1_2, ptr addrspace(1) %efptr_1_1_2, align 4
  %efidx_1_1_3 = add i64 %efidx_1_1_2, %n2_64
  %efptr_1_1_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_3
  %efval_1_1_3 = extractelement <8 x float> %eacc_u1_1, i32 3
  store float %efval_1_1_3, ptr addrspace(1) %efptr_1_1_3, align 4
  %efidx_1_1_4 = add i64 %efidx_1_1_3, %n2_64
  %efptr_1_1_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_4
  %efval_1_1_4 = extractelement <8 x float> %eacc_u1_1, i32 4
  store float %efval_1_1_4, ptr addrspace(1) %efptr_1_1_4, align 4
  %efidx_1_1_5 = add i64 %efidx_1_1_4, %n2_64
  %efptr_1_1_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_5
  %efval_1_1_5 = extractelement <8 x float> %eacc_u1_1, i32 5
  store float %efval_1_1_5, ptr addrspace(1) %efptr_1_1_5, align 4
  %efidx_1_1_6 = add i64 %efidx_1_1_5, %n2_64
  %efptr_1_1_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_6
  %efval_1_1_6 = extractelement <8 x float> %eacc_u1_1, i32 6
  store float %efval_1_1_6, ptr addrspace(1) %efptr_1_1_6, align 4
  %efidx_1_1_7 = add i64 %efidx_1_1_6, %n2_64
  %efptr_1_1_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_1_7
  %efval_1_1_7 = extractelement <8 x float> %eacc_u1_1, i32 7
  store float %efval_1_1_7, ptr addrspace(1) %efptr_1_1_7, align 4
  br label %epi_u_end_1_1
epi_slow_1_1:
  %er_1_1_0 = add i32 %erow_h, 128
  %erok_1_1_0 = icmp slt i32 %er_1_1_0, %m
  br i1 %erok_1_1_0, label %epi_s_1_1_0, label %epi_n_1_1_0
epi_s_1_1_0:
  %er64_1_1_0 = zext i32 %er_1_1_0 to i64
  %eyrow_1_1_0 = mul i64 %er64_1_1_0, %n64
  %eyidx_1_1_0 = add i64 %eyrow_1_1_0, %ecol64_1
  %eyptr_1_1_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_0
  %eval_1_1_0 = extractelement <8 x float> %eacc_u1_1, i32 0
  store float %eval_1_1_0, ptr addrspace(1) %eyptr_1_1_0, align 4
  br label %epi_n_1_1_0
epi_n_1_1_0:
  %er_1_1_1 = add i32 %erow_h, 130
  %erok_1_1_1 = icmp slt i32 %er_1_1_1, %m
  br i1 %erok_1_1_1, label %epi_s_1_1_1, label %epi_n_1_1_1
epi_s_1_1_1:
  %er64_1_1_1 = zext i32 %er_1_1_1 to i64
  %eyrow_1_1_1 = mul i64 %er64_1_1_1, %n64
  %eyidx_1_1_1 = add i64 %eyrow_1_1_1, %ecol64_1
  %eyptr_1_1_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_1
  %eval_1_1_1 = extractelement <8 x float> %eacc_u1_1, i32 1
  store float %eval_1_1_1, ptr addrspace(1) %eyptr_1_1_1, align 4
  br label %epi_n_1_1_1
epi_n_1_1_1:
  %er_1_1_2 = add i32 %erow_h, 132
  %erok_1_1_2 = icmp slt i32 %er_1_1_2, %m
  br i1 %erok_1_1_2, label %epi_s_1_1_2, label %epi_n_1_1_2
epi_s_1_1_2:
  %er64_1_1_2 = zext i32 %er_1_1_2 to i64
  %eyrow_1_1_2 = mul i64 %er64_1_1_2, %n64
  %eyidx_1_1_2 = add i64 %eyrow_1_1_2, %ecol64_1
  %eyptr_1_1_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_2
  %eval_1_1_2 = extractelement <8 x float> %eacc_u1_1, i32 2
  store float %eval_1_1_2, ptr addrspace(1) %eyptr_1_1_2, align 4
  br label %epi_n_1_1_2
epi_n_1_1_2:
  %er_1_1_3 = add i32 %erow_h, 134
  %erok_1_1_3 = icmp slt i32 %er_1_1_3, %m
  br i1 %erok_1_1_3, label %epi_s_1_1_3, label %epi_n_1_1_3
epi_s_1_1_3:
  %er64_1_1_3 = zext i32 %er_1_1_3 to i64
  %eyrow_1_1_3 = mul i64 %er64_1_1_3, %n64
  %eyidx_1_1_3 = add i64 %eyrow_1_1_3, %ecol64_1
  %eyptr_1_1_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_3
  %eval_1_1_3 = extractelement <8 x float> %eacc_u1_1, i32 3
  store float %eval_1_1_3, ptr addrspace(1) %eyptr_1_1_3, align 4
  br label %epi_n_1_1_3
epi_n_1_1_3:
  %er_1_1_4 = add i32 %erow_h, 136
  %erok_1_1_4 = icmp slt i32 %er_1_1_4, %m
  br i1 %erok_1_1_4, label %epi_s_1_1_4, label %epi_n_1_1_4
epi_s_1_1_4:
  %er64_1_1_4 = zext i32 %er_1_1_4 to i64
  %eyrow_1_1_4 = mul i64 %er64_1_1_4, %n64
  %eyidx_1_1_4 = add i64 %eyrow_1_1_4, %ecol64_1
  %eyptr_1_1_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_4
  %eval_1_1_4 = extractelement <8 x float> %eacc_u1_1, i32 4
  store float %eval_1_1_4, ptr addrspace(1) %eyptr_1_1_4, align 4
  br label %epi_n_1_1_4
epi_n_1_1_4:
  %er_1_1_5 = add i32 %erow_h, 138
  %erok_1_1_5 = icmp slt i32 %er_1_1_5, %m
  br i1 %erok_1_1_5, label %epi_s_1_1_5, label %epi_n_1_1_5
epi_s_1_1_5:
  %er64_1_1_5 = zext i32 %er_1_1_5 to i64
  %eyrow_1_1_5 = mul i64 %er64_1_1_5, %n64
  %eyidx_1_1_5 = add i64 %eyrow_1_1_5, %ecol64_1
  %eyptr_1_1_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_5
  %eval_1_1_5 = extractelement <8 x float> %eacc_u1_1, i32 5
  store float %eval_1_1_5, ptr addrspace(1) %eyptr_1_1_5, align 4
  br label %epi_n_1_1_5
epi_n_1_1_5:
  %er_1_1_6 = add i32 %erow_h, 140
  %erok_1_1_6 = icmp slt i32 %er_1_1_6, %m
  br i1 %erok_1_1_6, label %epi_s_1_1_6, label %epi_n_1_1_6
epi_s_1_1_6:
  %er64_1_1_6 = zext i32 %er_1_1_6 to i64
  %eyrow_1_1_6 = mul i64 %er64_1_1_6, %n64
  %eyidx_1_1_6 = add i64 %eyrow_1_1_6, %ecol64_1
  %eyptr_1_1_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_6
  %eval_1_1_6 = extractelement <8 x float> %eacc_u1_1, i32 6
  store float %eval_1_1_6, ptr addrspace(1) %eyptr_1_1_6, align 4
  br label %epi_n_1_1_6
epi_n_1_1_6:
  %er_1_1_7 = add i32 %erow_h, 142
  %erok_1_1_7 = icmp slt i32 %er_1_1_7, %m
  br i1 %erok_1_1_7, label %epi_s_1_1_7, label %epi_n_1_1_7
epi_s_1_1_7:
  %er64_1_1_7 = zext i32 %er_1_1_7 to i64
  %eyrow_1_1_7 = mul i64 %er64_1_1_7, %n64
  %eyidx_1_1_7 = add i64 %eyrow_1_1_7, %ecol64_1
  %eyptr_1_1_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_1_7
  %eval_1_1_7 = extractelement <8 x float> %eacc_u1_1, i32 7
  store float %eval_1_1_7, ptr addrspace(1) %eyptr_1_1_7, align 4
  br label %epi_n_1_1_7
epi_n_1_1_7:
  br label %epi_u_end_1_1
epi_u_end_1_1:
  br label %epi_j1_end
epi_j1_end:
  %ecol_b2 = add i32 %col0, 32
  %ecol2 = add i32 %ecol_b2, %sub_lane
  %ecol_ok2 = icmp slt i32 %ecol2, %n
  %ecol64_2 = zext i32 %ecol2 to i64
  br i1 %ecol_ok2, label %epi_j2, label %epi_j2_end
epi_j2:
  br i1 %efull_u0, label %epi_fast_0_2, label %epi_slow_0_2
epi_fast_0_2:
  %efidx_0_2_0 = add i64 %eyrow_u0_0, %ecol64_2
  %efptr_0_2_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_0
  %efval_0_2_0 = extractelement <8 x float> %eacc_u0_2, i32 0
  store float %efval_0_2_0, ptr addrspace(1) %efptr_0_2_0, align 4
  %efidx_0_2_1 = add i64 %efidx_0_2_0, %n2_64
  %efptr_0_2_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_1
  %efval_0_2_1 = extractelement <8 x float> %eacc_u0_2, i32 1
  store float %efval_0_2_1, ptr addrspace(1) %efptr_0_2_1, align 4
  %efidx_0_2_2 = add i64 %efidx_0_2_1, %n2_64
  %efptr_0_2_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_2
  %efval_0_2_2 = extractelement <8 x float> %eacc_u0_2, i32 2
  store float %efval_0_2_2, ptr addrspace(1) %efptr_0_2_2, align 4
  %efidx_0_2_3 = add i64 %efidx_0_2_2, %n2_64
  %efptr_0_2_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_3
  %efval_0_2_3 = extractelement <8 x float> %eacc_u0_2, i32 3
  store float %efval_0_2_3, ptr addrspace(1) %efptr_0_2_3, align 4
  %efidx_0_2_4 = add i64 %efidx_0_2_3, %n2_64
  %efptr_0_2_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_4
  %efval_0_2_4 = extractelement <8 x float> %eacc_u0_2, i32 4
  store float %efval_0_2_4, ptr addrspace(1) %efptr_0_2_4, align 4
  %efidx_0_2_5 = add i64 %efidx_0_2_4, %n2_64
  %efptr_0_2_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_5
  %efval_0_2_5 = extractelement <8 x float> %eacc_u0_2, i32 5
  store float %efval_0_2_5, ptr addrspace(1) %efptr_0_2_5, align 4
  %efidx_0_2_6 = add i64 %efidx_0_2_5, %n2_64
  %efptr_0_2_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_6
  %efval_0_2_6 = extractelement <8 x float> %eacc_u0_2, i32 6
  store float %efval_0_2_6, ptr addrspace(1) %efptr_0_2_6, align 4
  %efidx_0_2_7 = add i64 %efidx_0_2_6, %n2_64
  %efptr_0_2_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_2_7
  %efval_0_2_7 = extractelement <8 x float> %eacc_u0_2, i32 7
  store float %efval_0_2_7, ptr addrspace(1) %efptr_0_2_7, align 4
  br label %epi_u_end_0_2
epi_slow_0_2:
  %er_0_2_0 = add i32 %erow_h, 0
  %erok_0_2_0 = icmp slt i32 %er_0_2_0, %m
  br i1 %erok_0_2_0, label %epi_s_0_2_0, label %epi_n_0_2_0
epi_s_0_2_0:
  %er64_0_2_0 = zext i32 %er_0_2_0 to i64
  %eyrow_0_2_0 = mul i64 %er64_0_2_0, %n64
  %eyidx_0_2_0 = add i64 %eyrow_0_2_0, %ecol64_2
  %eyptr_0_2_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_0
  %eval_0_2_0 = extractelement <8 x float> %eacc_u0_2, i32 0
  store float %eval_0_2_0, ptr addrspace(1) %eyptr_0_2_0, align 4
  br label %epi_n_0_2_0
epi_n_0_2_0:
  %er_0_2_1 = add i32 %erow_h, 2
  %erok_0_2_1 = icmp slt i32 %er_0_2_1, %m
  br i1 %erok_0_2_1, label %epi_s_0_2_1, label %epi_n_0_2_1
epi_s_0_2_1:
  %er64_0_2_1 = zext i32 %er_0_2_1 to i64
  %eyrow_0_2_1 = mul i64 %er64_0_2_1, %n64
  %eyidx_0_2_1 = add i64 %eyrow_0_2_1, %ecol64_2
  %eyptr_0_2_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_1
  %eval_0_2_1 = extractelement <8 x float> %eacc_u0_2, i32 1
  store float %eval_0_2_1, ptr addrspace(1) %eyptr_0_2_1, align 4
  br label %epi_n_0_2_1
epi_n_0_2_1:
  %er_0_2_2 = add i32 %erow_h, 4
  %erok_0_2_2 = icmp slt i32 %er_0_2_2, %m
  br i1 %erok_0_2_2, label %epi_s_0_2_2, label %epi_n_0_2_2
epi_s_0_2_2:
  %er64_0_2_2 = zext i32 %er_0_2_2 to i64
  %eyrow_0_2_2 = mul i64 %er64_0_2_2, %n64
  %eyidx_0_2_2 = add i64 %eyrow_0_2_2, %ecol64_2
  %eyptr_0_2_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_2
  %eval_0_2_2 = extractelement <8 x float> %eacc_u0_2, i32 2
  store float %eval_0_2_2, ptr addrspace(1) %eyptr_0_2_2, align 4
  br label %epi_n_0_2_2
epi_n_0_2_2:
  %er_0_2_3 = add i32 %erow_h, 6
  %erok_0_2_3 = icmp slt i32 %er_0_2_3, %m
  br i1 %erok_0_2_3, label %epi_s_0_2_3, label %epi_n_0_2_3
epi_s_0_2_3:
  %er64_0_2_3 = zext i32 %er_0_2_3 to i64
  %eyrow_0_2_3 = mul i64 %er64_0_2_3, %n64
  %eyidx_0_2_3 = add i64 %eyrow_0_2_3, %ecol64_2
  %eyptr_0_2_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_3
  %eval_0_2_3 = extractelement <8 x float> %eacc_u0_2, i32 3
  store float %eval_0_2_3, ptr addrspace(1) %eyptr_0_2_3, align 4
  br label %epi_n_0_2_3
epi_n_0_2_3:
  %er_0_2_4 = add i32 %erow_h, 8
  %erok_0_2_4 = icmp slt i32 %er_0_2_4, %m
  br i1 %erok_0_2_4, label %epi_s_0_2_4, label %epi_n_0_2_4
epi_s_0_2_4:
  %er64_0_2_4 = zext i32 %er_0_2_4 to i64
  %eyrow_0_2_4 = mul i64 %er64_0_2_4, %n64
  %eyidx_0_2_4 = add i64 %eyrow_0_2_4, %ecol64_2
  %eyptr_0_2_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_4
  %eval_0_2_4 = extractelement <8 x float> %eacc_u0_2, i32 4
  store float %eval_0_2_4, ptr addrspace(1) %eyptr_0_2_4, align 4
  br label %epi_n_0_2_4
epi_n_0_2_4:
  %er_0_2_5 = add i32 %erow_h, 10
  %erok_0_2_5 = icmp slt i32 %er_0_2_5, %m
  br i1 %erok_0_2_5, label %epi_s_0_2_5, label %epi_n_0_2_5
epi_s_0_2_5:
  %er64_0_2_5 = zext i32 %er_0_2_5 to i64
  %eyrow_0_2_5 = mul i64 %er64_0_2_5, %n64
  %eyidx_0_2_5 = add i64 %eyrow_0_2_5, %ecol64_2
  %eyptr_0_2_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_5
  %eval_0_2_5 = extractelement <8 x float> %eacc_u0_2, i32 5
  store float %eval_0_2_5, ptr addrspace(1) %eyptr_0_2_5, align 4
  br label %epi_n_0_2_5
epi_n_0_2_5:
  %er_0_2_6 = add i32 %erow_h, 12
  %erok_0_2_6 = icmp slt i32 %er_0_2_6, %m
  br i1 %erok_0_2_6, label %epi_s_0_2_6, label %epi_n_0_2_6
epi_s_0_2_6:
  %er64_0_2_6 = zext i32 %er_0_2_6 to i64
  %eyrow_0_2_6 = mul i64 %er64_0_2_6, %n64
  %eyidx_0_2_6 = add i64 %eyrow_0_2_6, %ecol64_2
  %eyptr_0_2_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_6
  %eval_0_2_6 = extractelement <8 x float> %eacc_u0_2, i32 6
  store float %eval_0_2_6, ptr addrspace(1) %eyptr_0_2_6, align 4
  br label %epi_n_0_2_6
epi_n_0_2_6:
  %er_0_2_7 = add i32 %erow_h, 14
  %erok_0_2_7 = icmp slt i32 %er_0_2_7, %m
  br i1 %erok_0_2_7, label %epi_s_0_2_7, label %epi_n_0_2_7
epi_s_0_2_7:
  %er64_0_2_7 = zext i32 %er_0_2_7 to i64
  %eyrow_0_2_7 = mul i64 %er64_0_2_7, %n64
  %eyidx_0_2_7 = add i64 %eyrow_0_2_7, %ecol64_2
  %eyptr_0_2_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_2_7
  %eval_0_2_7 = extractelement <8 x float> %eacc_u0_2, i32 7
  store float %eval_0_2_7, ptr addrspace(1) %eyptr_0_2_7, align 4
  br label %epi_n_0_2_7
epi_n_0_2_7:
  br label %epi_u_end_0_2
epi_u_end_0_2:
  br i1 %efull_u1, label %epi_fast_1_2, label %epi_slow_1_2
epi_fast_1_2:
  %efidx_1_2_0 = add i64 %eyrow_u1_0, %ecol64_2
  %efptr_1_2_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_0
  %efval_1_2_0 = extractelement <8 x float> %eacc_u1_2, i32 0
  store float %efval_1_2_0, ptr addrspace(1) %efptr_1_2_0, align 4
  %efidx_1_2_1 = add i64 %efidx_1_2_0, %n2_64
  %efptr_1_2_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_1
  %efval_1_2_1 = extractelement <8 x float> %eacc_u1_2, i32 1
  store float %efval_1_2_1, ptr addrspace(1) %efptr_1_2_1, align 4
  %efidx_1_2_2 = add i64 %efidx_1_2_1, %n2_64
  %efptr_1_2_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_2
  %efval_1_2_2 = extractelement <8 x float> %eacc_u1_2, i32 2
  store float %efval_1_2_2, ptr addrspace(1) %efptr_1_2_2, align 4
  %efidx_1_2_3 = add i64 %efidx_1_2_2, %n2_64
  %efptr_1_2_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_3
  %efval_1_2_3 = extractelement <8 x float> %eacc_u1_2, i32 3
  store float %efval_1_2_3, ptr addrspace(1) %efptr_1_2_3, align 4
  %efidx_1_2_4 = add i64 %efidx_1_2_3, %n2_64
  %efptr_1_2_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_4
  %efval_1_2_4 = extractelement <8 x float> %eacc_u1_2, i32 4
  store float %efval_1_2_4, ptr addrspace(1) %efptr_1_2_4, align 4
  %efidx_1_2_5 = add i64 %efidx_1_2_4, %n2_64
  %efptr_1_2_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_5
  %efval_1_2_5 = extractelement <8 x float> %eacc_u1_2, i32 5
  store float %efval_1_2_5, ptr addrspace(1) %efptr_1_2_5, align 4
  %efidx_1_2_6 = add i64 %efidx_1_2_5, %n2_64
  %efptr_1_2_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_6
  %efval_1_2_6 = extractelement <8 x float> %eacc_u1_2, i32 6
  store float %efval_1_2_6, ptr addrspace(1) %efptr_1_2_6, align 4
  %efidx_1_2_7 = add i64 %efidx_1_2_6, %n2_64
  %efptr_1_2_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_2_7
  %efval_1_2_7 = extractelement <8 x float> %eacc_u1_2, i32 7
  store float %efval_1_2_7, ptr addrspace(1) %efptr_1_2_7, align 4
  br label %epi_u_end_1_2
epi_slow_1_2:
  %er_1_2_0 = add i32 %erow_h, 128
  %erok_1_2_0 = icmp slt i32 %er_1_2_0, %m
  br i1 %erok_1_2_0, label %epi_s_1_2_0, label %epi_n_1_2_0
epi_s_1_2_0:
  %er64_1_2_0 = zext i32 %er_1_2_0 to i64
  %eyrow_1_2_0 = mul i64 %er64_1_2_0, %n64
  %eyidx_1_2_0 = add i64 %eyrow_1_2_0, %ecol64_2
  %eyptr_1_2_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_0
  %eval_1_2_0 = extractelement <8 x float> %eacc_u1_2, i32 0
  store float %eval_1_2_0, ptr addrspace(1) %eyptr_1_2_0, align 4
  br label %epi_n_1_2_0
epi_n_1_2_0:
  %er_1_2_1 = add i32 %erow_h, 130
  %erok_1_2_1 = icmp slt i32 %er_1_2_1, %m
  br i1 %erok_1_2_1, label %epi_s_1_2_1, label %epi_n_1_2_1
epi_s_1_2_1:
  %er64_1_2_1 = zext i32 %er_1_2_1 to i64
  %eyrow_1_2_1 = mul i64 %er64_1_2_1, %n64
  %eyidx_1_2_1 = add i64 %eyrow_1_2_1, %ecol64_2
  %eyptr_1_2_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_1
  %eval_1_2_1 = extractelement <8 x float> %eacc_u1_2, i32 1
  store float %eval_1_2_1, ptr addrspace(1) %eyptr_1_2_1, align 4
  br label %epi_n_1_2_1
epi_n_1_2_1:
  %er_1_2_2 = add i32 %erow_h, 132
  %erok_1_2_2 = icmp slt i32 %er_1_2_2, %m
  br i1 %erok_1_2_2, label %epi_s_1_2_2, label %epi_n_1_2_2
epi_s_1_2_2:
  %er64_1_2_2 = zext i32 %er_1_2_2 to i64
  %eyrow_1_2_2 = mul i64 %er64_1_2_2, %n64
  %eyidx_1_2_2 = add i64 %eyrow_1_2_2, %ecol64_2
  %eyptr_1_2_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_2
  %eval_1_2_2 = extractelement <8 x float> %eacc_u1_2, i32 2
  store float %eval_1_2_2, ptr addrspace(1) %eyptr_1_2_2, align 4
  br label %epi_n_1_2_2
epi_n_1_2_2:
  %er_1_2_3 = add i32 %erow_h, 134
  %erok_1_2_3 = icmp slt i32 %er_1_2_3, %m
  br i1 %erok_1_2_3, label %epi_s_1_2_3, label %epi_n_1_2_3
epi_s_1_2_3:
  %er64_1_2_3 = zext i32 %er_1_2_3 to i64
  %eyrow_1_2_3 = mul i64 %er64_1_2_3, %n64
  %eyidx_1_2_3 = add i64 %eyrow_1_2_3, %ecol64_2
  %eyptr_1_2_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_3
  %eval_1_2_3 = extractelement <8 x float> %eacc_u1_2, i32 3
  store float %eval_1_2_3, ptr addrspace(1) %eyptr_1_2_3, align 4
  br label %epi_n_1_2_3
epi_n_1_2_3:
  %er_1_2_4 = add i32 %erow_h, 136
  %erok_1_2_4 = icmp slt i32 %er_1_2_4, %m
  br i1 %erok_1_2_4, label %epi_s_1_2_4, label %epi_n_1_2_4
epi_s_1_2_4:
  %er64_1_2_4 = zext i32 %er_1_2_4 to i64
  %eyrow_1_2_4 = mul i64 %er64_1_2_4, %n64
  %eyidx_1_2_4 = add i64 %eyrow_1_2_4, %ecol64_2
  %eyptr_1_2_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_4
  %eval_1_2_4 = extractelement <8 x float> %eacc_u1_2, i32 4
  store float %eval_1_2_4, ptr addrspace(1) %eyptr_1_2_4, align 4
  br label %epi_n_1_2_4
epi_n_1_2_4:
  %er_1_2_5 = add i32 %erow_h, 138
  %erok_1_2_5 = icmp slt i32 %er_1_2_5, %m
  br i1 %erok_1_2_5, label %epi_s_1_2_5, label %epi_n_1_2_5
epi_s_1_2_5:
  %er64_1_2_5 = zext i32 %er_1_2_5 to i64
  %eyrow_1_2_5 = mul i64 %er64_1_2_5, %n64
  %eyidx_1_2_5 = add i64 %eyrow_1_2_5, %ecol64_2
  %eyptr_1_2_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_5
  %eval_1_2_5 = extractelement <8 x float> %eacc_u1_2, i32 5
  store float %eval_1_2_5, ptr addrspace(1) %eyptr_1_2_5, align 4
  br label %epi_n_1_2_5
epi_n_1_2_5:
  %er_1_2_6 = add i32 %erow_h, 140
  %erok_1_2_6 = icmp slt i32 %er_1_2_6, %m
  br i1 %erok_1_2_6, label %epi_s_1_2_6, label %epi_n_1_2_6
epi_s_1_2_6:
  %er64_1_2_6 = zext i32 %er_1_2_6 to i64
  %eyrow_1_2_6 = mul i64 %er64_1_2_6, %n64
  %eyidx_1_2_6 = add i64 %eyrow_1_2_6, %ecol64_2
  %eyptr_1_2_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_6
  %eval_1_2_6 = extractelement <8 x float> %eacc_u1_2, i32 6
  store float %eval_1_2_6, ptr addrspace(1) %eyptr_1_2_6, align 4
  br label %epi_n_1_2_6
epi_n_1_2_6:
  %er_1_2_7 = add i32 %erow_h, 142
  %erok_1_2_7 = icmp slt i32 %er_1_2_7, %m
  br i1 %erok_1_2_7, label %epi_s_1_2_7, label %epi_n_1_2_7
epi_s_1_2_7:
  %er64_1_2_7 = zext i32 %er_1_2_7 to i64
  %eyrow_1_2_7 = mul i64 %er64_1_2_7, %n64
  %eyidx_1_2_7 = add i64 %eyrow_1_2_7, %ecol64_2
  %eyptr_1_2_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_2_7
  %eval_1_2_7 = extractelement <8 x float> %eacc_u1_2, i32 7
  store float %eval_1_2_7, ptr addrspace(1) %eyptr_1_2_7, align 4
  br label %epi_n_1_2_7
epi_n_1_2_7:
  br label %epi_u_end_1_2
epi_u_end_1_2:
  br label %epi_j2_end
epi_j2_end:
  %ecol_b3 = add i32 %col0, 48
  %ecol3 = add i32 %ecol_b3, %sub_lane
  %ecol_ok3 = icmp slt i32 %ecol3, %n
  %ecol64_3 = zext i32 %ecol3 to i64
  br i1 %ecol_ok3, label %epi_j3, label %epi_j3_end
epi_j3:
  br i1 %efull_u0, label %epi_fast_0_3, label %epi_slow_0_3
epi_fast_0_3:
  %efidx_0_3_0 = add i64 %eyrow_u0_0, %ecol64_3
  %efptr_0_3_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_0
  %efval_0_3_0 = extractelement <8 x float> %eacc_u0_3, i32 0
  store float %efval_0_3_0, ptr addrspace(1) %efptr_0_3_0, align 4
  %efidx_0_3_1 = add i64 %efidx_0_3_0, %n2_64
  %efptr_0_3_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_1
  %efval_0_3_1 = extractelement <8 x float> %eacc_u0_3, i32 1
  store float %efval_0_3_1, ptr addrspace(1) %efptr_0_3_1, align 4
  %efidx_0_3_2 = add i64 %efidx_0_3_1, %n2_64
  %efptr_0_3_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_2
  %efval_0_3_2 = extractelement <8 x float> %eacc_u0_3, i32 2
  store float %efval_0_3_2, ptr addrspace(1) %efptr_0_3_2, align 4
  %efidx_0_3_3 = add i64 %efidx_0_3_2, %n2_64
  %efptr_0_3_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_3
  %efval_0_3_3 = extractelement <8 x float> %eacc_u0_3, i32 3
  store float %efval_0_3_3, ptr addrspace(1) %efptr_0_3_3, align 4
  %efidx_0_3_4 = add i64 %efidx_0_3_3, %n2_64
  %efptr_0_3_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_4
  %efval_0_3_4 = extractelement <8 x float> %eacc_u0_3, i32 4
  store float %efval_0_3_4, ptr addrspace(1) %efptr_0_3_4, align 4
  %efidx_0_3_5 = add i64 %efidx_0_3_4, %n2_64
  %efptr_0_3_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_5
  %efval_0_3_5 = extractelement <8 x float> %eacc_u0_3, i32 5
  store float %efval_0_3_5, ptr addrspace(1) %efptr_0_3_5, align 4
  %efidx_0_3_6 = add i64 %efidx_0_3_5, %n2_64
  %efptr_0_3_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_6
  %efval_0_3_6 = extractelement <8 x float> %eacc_u0_3, i32 6
  store float %efval_0_3_6, ptr addrspace(1) %efptr_0_3_6, align 4
  %efidx_0_3_7 = add i64 %efidx_0_3_6, %n2_64
  %efptr_0_3_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_0_3_7
  %efval_0_3_7 = extractelement <8 x float> %eacc_u0_3, i32 7
  store float %efval_0_3_7, ptr addrspace(1) %efptr_0_3_7, align 4
  br label %epi_u_end_0_3
epi_slow_0_3:
  %er_0_3_0 = add i32 %erow_h, 0
  %erok_0_3_0 = icmp slt i32 %er_0_3_0, %m
  br i1 %erok_0_3_0, label %epi_s_0_3_0, label %epi_n_0_3_0
epi_s_0_3_0:
  %er64_0_3_0 = zext i32 %er_0_3_0 to i64
  %eyrow_0_3_0 = mul i64 %er64_0_3_0, %n64
  %eyidx_0_3_0 = add i64 %eyrow_0_3_0, %ecol64_3
  %eyptr_0_3_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_0
  %eval_0_3_0 = extractelement <8 x float> %eacc_u0_3, i32 0
  store float %eval_0_3_0, ptr addrspace(1) %eyptr_0_3_0, align 4
  br label %epi_n_0_3_0
epi_n_0_3_0:
  %er_0_3_1 = add i32 %erow_h, 2
  %erok_0_3_1 = icmp slt i32 %er_0_3_1, %m
  br i1 %erok_0_3_1, label %epi_s_0_3_1, label %epi_n_0_3_1
epi_s_0_3_1:
  %er64_0_3_1 = zext i32 %er_0_3_1 to i64
  %eyrow_0_3_1 = mul i64 %er64_0_3_1, %n64
  %eyidx_0_3_1 = add i64 %eyrow_0_3_1, %ecol64_3
  %eyptr_0_3_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_1
  %eval_0_3_1 = extractelement <8 x float> %eacc_u0_3, i32 1
  store float %eval_0_3_1, ptr addrspace(1) %eyptr_0_3_1, align 4
  br label %epi_n_0_3_1
epi_n_0_3_1:
  %er_0_3_2 = add i32 %erow_h, 4
  %erok_0_3_2 = icmp slt i32 %er_0_3_2, %m
  br i1 %erok_0_3_2, label %epi_s_0_3_2, label %epi_n_0_3_2
epi_s_0_3_2:
  %er64_0_3_2 = zext i32 %er_0_3_2 to i64
  %eyrow_0_3_2 = mul i64 %er64_0_3_2, %n64
  %eyidx_0_3_2 = add i64 %eyrow_0_3_2, %ecol64_3
  %eyptr_0_3_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_2
  %eval_0_3_2 = extractelement <8 x float> %eacc_u0_3, i32 2
  store float %eval_0_3_2, ptr addrspace(1) %eyptr_0_3_2, align 4
  br label %epi_n_0_3_2
epi_n_0_3_2:
  %er_0_3_3 = add i32 %erow_h, 6
  %erok_0_3_3 = icmp slt i32 %er_0_3_3, %m
  br i1 %erok_0_3_3, label %epi_s_0_3_3, label %epi_n_0_3_3
epi_s_0_3_3:
  %er64_0_3_3 = zext i32 %er_0_3_3 to i64
  %eyrow_0_3_3 = mul i64 %er64_0_3_3, %n64
  %eyidx_0_3_3 = add i64 %eyrow_0_3_3, %ecol64_3
  %eyptr_0_3_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_3
  %eval_0_3_3 = extractelement <8 x float> %eacc_u0_3, i32 3
  store float %eval_0_3_3, ptr addrspace(1) %eyptr_0_3_3, align 4
  br label %epi_n_0_3_3
epi_n_0_3_3:
  %er_0_3_4 = add i32 %erow_h, 8
  %erok_0_3_4 = icmp slt i32 %er_0_3_4, %m
  br i1 %erok_0_3_4, label %epi_s_0_3_4, label %epi_n_0_3_4
epi_s_0_3_4:
  %er64_0_3_4 = zext i32 %er_0_3_4 to i64
  %eyrow_0_3_4 = mul i64 %er64_0_3_4, %n64
  %eyidx_0_3_4 = add i64 %eyrow_0_3_4, %ecol64_3
  %eyptr_0_3_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_4
  %eval_0_3_4 = extractelement <8 x float> %eacc_u0_3, i32 4
  store float %eval_0_3_4, ptr addrspace(1) %eyptr_0_3_4, align 4
  br label %epi_n_0_3_4
epi_n_0_3_4:
  %er_0_3_5 = add i32 %erow_h, 10
  %erok_0_3_5 = icmp slt i32 %er_0_3_5, %m
  br i1 %erok_0_3_5, label %epi_s_0_3_5, label %epi_n_0_3_5
epi_s_0_3_5:
  %er64_0_3_5 = zext i32 %er_0_3_5 to i64
  %eyrow_0_3_5 = mul i64 %er64_0_3_5, %n64
  %eyidx_0_3_5 = add i64 %eyrow_0_3_5, %ecol64_3
  %eyptr_0_3_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_5
  %eval_0_3_5 = extractelement <8 x float> %eacc_u0_3, i32 5
  store float %eval_0_3_5, ptr addrspace(1) %eyptr_0_3_5, align 4
  br label %epi_n_0_3_5
epi_n_0_3_5:
  %er_0_3_6 = add i32 %erow_h, 12
  %erok_0_3_6 = icmp slt i32 %er_0_3_6, %m
  br i1 %erok_0_3_6, label %epi_s_0_3_6, label %epi_n_0_3_6
epi_s_0_3_6:
  %er64_0_3_6 = zext i32 %er_0_3_6 to i64
  %eyrow_0_3_6 = mul i64 %er64_0_3_6, %n64
  %eyidx_0_3_6 = add i64 %eyrow_0_3_6, %ecol64_3
  %eyptr_0_3_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_6
  %eval_0_3_6 = extractelement <8 x float> %eacc_u0_3, i32 6
  store float %eval_0_3_6, ptr addrspace(1) %eyptr_0_3_6, align 4
  br label %epi_n_0_3_6
epi_n_0_3_6:
  %er_0_3_7 = add i32 %erow_h, 14
  %erok_0_3_7 = icmp slt i32 %er_0_3_7, %m
  br i1 %erok_0_3_7, label %epi_s_0_3_7, label %epi_n_0_3_7
epi_s_0_3_7:
  %er64_0_3_7 = zext i32 %er_0_3_7 to i64
  %eyrow_0_3_7 = mul i64 %er64_0_3_7, %n64
  %eyidx_0_3_7 = add i64 %eyrow_0_3_7, %ecol64_3
  %eyptr_0_3_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_0_3_7
  %eval_0_3_7 = extractelement <8 x float> %eacc_u0_3, i32 7
  store float %eval_0_3_7, ptr addrspace(1) %eyptr_0_3_7, align 4
  br label %epi_n_0_3_7
epi_n_0_3_7:
  br label %epi_u_end_0_3
epi_u_end_0_3:
  br i1 %efull_u1, label %epi_fast_1_3, label %epi_slow_1_3
epi_fast_1_3:
  %efidx_1_3_0 = add i64 %eyrow_u1_0, %ecol64_3
  %efptr_1_3_0 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_0
  %efval_1_3_0 = extractelement <8 x float> %eacc_u1_3, i32 0
  store float %efval_1_3_0, ptr addrspace(1) %efptr_1_3_0, align 4
  %efidx_1_3_1 = add i64 %efidx_1_3_0, %n2_64
  %efptr_1_3_1 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_1
  %efval_1_3_1 = extractelement <8 x float> %eacc_u1_3, i32 1
  store float %efval_1_3_1, ptr addrspace(1) %efptr_1_3_1, align 4
  %efidx_1_3_2 = add i64 %efidx_1_3_1, %n2_64
  %efptr_1_3_2 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_2
  %efval_1_3_2 = extractelement <8 x float> %eacc_u1_3, i32 2
  store float %efval_1_3_2, ptr addrspace(1) %efptr_1_3_2, align 4
  %efidx_1_3_3 = add i64 %efidx_1_3_2, %n2_64
  %efptr_1_3_3 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_3
  %efval_1_3_3 = extractelement <8 x float> %eacc_u1_3, i32 3
  store float %efval_1_3_3, ptr addrspace(1) %efptr_1_3_3, align 4
  %efidx_1_3_4 = add i64 %efidx_1_3_3, %n2_64
  %efptr_1_3_4 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_4
  %efval_1_3_4 = extractelement <8 x float> %eacc_u1_3, i32 4
  store float %efval_1_3_4, ptr addrspace(1) %efptr_1_3_4, align 4
  %efidx_1_3_5 = add i64 %efidx_1_3_4, %n2_64
  %efptr_1_3_5 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_5
  %efval_1_3_5 = extractelement <8 x float> %eacc_u1_3, i32 5
  store float %efval_1_3_5, ptr addrspace(1) %efptr_1_3_5, align 4
  %efidx_1_3_6 = add i64 %efidx_1_3_5, %n2_64
  %efptr_1_3_6 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_6
  %efval_1_3_6 = extractelement <8 x float> %eacc_u1_3, i32 6
  store float %efval_1_3_6, ptr addrspace(1) %efptr_1_3_6, align 4
  %efidx_1_3_7 = add i64 %efidx_1_3_6, %n2_64
  %efptr_1_3_7 = getelementptr float, ptr addrspace(1) %yl, i64 %efidx_1_3_7
  %efval_1_3_7 = extractelement <8 x float> %eacc_u1_3, i32 7
  store float %efval_1_3_7, ptr addrspace(1) %efptr_1_3_7, align 4
  br label %epi_u_end_1_3
epi_slow_1_3:
  %er_1_3_0 = add i32 %erow_h, 128
  %erok_1_3_0 = icmp slt i32 %er_1_3_0, %m
  br i1 %erok_1_3_0, label %epi_s_1_3_0, label %epi_n_1_3_0
epi_s_1_3_0:
  %er64_1_3_0 = zext i32 %er_1_3_0 to i64
  %eyrow_1_3_0 = mul i64 %er64_1_3_0, %n64
  %eyidx_1_3_0 = add i64 %eyrow_1_3_0, %ecol64_3
  %eyptr_1_3_0 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_0
  %eval_1_3_0 = extractelement <8 x float> %eacc_u1_3, i32 0
  store float %eval_1_3_0, ptr addrspace(1) %eyptr_1_3_0, align 4
  br label %epi_n_1_3_0
epi_n_1_3_0:
  %er_1_3_1 = add i32 %erow_h, 130
  %erok_1_3_1 = icmp slt i32 %er_1_3_1, %m
  br i1 %erok_1_3_1, label %epi_s_1_3_1, label %epi_n_1_3_1
epi_s_1_3_1:
  %er64_1_3_1 = zext i32 %er_1_3_1 to i64
  %eyrow_1_3_1 = mul i64 %er64_1_3_1, %n64
  %eyidx_1_3_1 = add i64 %eyrow_1_3_1, %ecol64_3
  %eyptr_1_3_1 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_1
  %eval_1_3_1 = extractelement <8 x float> %eacc_u1_3, i32 1
  store float %eval_1_3_1, ptr addrspace(1) %eyptr_1_3_1, align 4
  br label %epi_n_1_3_1
epi_n_1_3_1:
  %er_1_3_2 = add i32 %erow_h, 132
  %erok_1_3_2 = icmp slt i32 %er_1_3_2, %m
  br i1 %erok_1_3_2, label %epi_s_1_3_2, label %epi_n_1_3_2
epi_s_1_3_2:
  %er64_1_3_2 = zext i32 %er_1_3_2 to i64
  %eyrow_1_3_2 = mul i64 %er64_1_3_2, %n64
  %eyidx_1_3_2 = add i64 %eyrow_1_3_2, %ecol64_3
  %eyptr_1_3_2 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_2
  %eval_1_3_2 = extractelement <8 x float> %eacc_u1_3, i32 2
  store float %eval_1_3_2, ptr addrspace(1) %eyptr_1_3_2, align 4
  br label %epi_n_1_3_2
epi_n_1_3_2:
  %er_1_3_3 = add i32 %erow_h, 134
  %erok_1_3_3 = icmp slt i32 %er_1_3_3, %m
  br i1 %erok_1_3_3, label %epi_s_1_3_3, label %epi_n_1_3_3
epi_s_1_3_3:
  %er64_1_3_3 = zext i32 %er_1_3_3 to i64
  %eyrow_1_3_3 = mul i64 %er64_1_3_3, %n64
  %eyidx_1_3_3 = add i64 %eyrow_1_3_3, %ecol64_3
  %eyptr_1_3_3 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_3
  %eval_1_3_3 = extractelement <8 x float> %eacc_u1_3, i32 3
  store float %eval_1_3_3, ptr addrspace(1) %eyptr_1_3_3, align 4
  br label %epi_n_1_3_3
epi_n_1_3_3:
  %er_1_3_4 = add i32 %erow_h, 136
  %erok_1_3_4 = icmp slt i32 %er_1_3_4, %m
  br i1 %erok_1_3_4, label %epi_s_1_3_4, label %epi_n_1_3_4
epi_s_1_3_4:
  %er64_1_3_4 = zext i32 %er_1_3_4 to i64
  %eyrow_1_3_4 = mul i64 %er64_1_3_4, %n64
  %eyidx_1_3_4 = add i64 %eyrow_1_3_4, %ecol64_3
  %eyptr_1_3_4 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_4
  %eval_1_3_4 = extractelement <8 x float> %eacc_u1_3, i32 4
  store float %eval_1_3_4, ptr addrspace(1) %eyptr_1_3_4, align 4
  br label %epi_n_1_3_4
epi_n_1_3_4:
  %er_1_3_5 = add i32 %erow_h, 138
  %erok_1_3_5 = icmp slt i32 %er_1_3_5, %m
  br i1 %erok_1_3_5, label %epi_s_1_3_5, label %epi_n_1_3_5
epi_s_1_3_5:
  %er64_1_3_5 = zext i32 %er_1_3_5 to i64
  %eyrow_1_3_5 = mul i64 %er64_1_3_5, %n64
  %eyidx_1_3_5 = add i64 %eyrow_1_3_5, %ecol64_3
  %eyptr_1_3_5 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_5
  %eval_1_3_5 = extractelement <8 x float> %eacc_u1_3, i32 5
  store float %eval_1_3_5, ptr addrspace(1) %eyptr_1_3_5, align 4
  br label %epi_n_1_3_5
epi_n_1_3_5:
  %er_1_3_6 = add i32 %erow_h, 140
  %erok_1_3_6 = icmp slt i32 %er_1_3_6, %m
  br i1 %erok_1_3_6, label %epi_s_1_3_6, label %epi_n_1_3_6
epi_s_1_3_6:
  %er64_1_3_6 = zext i32 %er_1_3_6 to i64
  %eyrow_1_3_6 = mul i64 %er64_1_3_6, %n64
  %eyidx_1_3_6 = add i64 %eyrow_1_3_6, %ecol64_3
  %eyptr_1_3_6 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_6
  %eval_1_3_6 = extractelement <8 x float> %eacc_u1_3, i32 6
  store float %eval_1_3_6, ptr addrspace(1) %eyptr_1_3_6, align 4
  br label %epi_n_1_3_6
epi_n_1_3_6:
  %er_1_3_7 = add i32 %erow_h, 142
  %erok_1_3_7 = icmp slt i32 %er_1_3_7, %m
  br i1 %erok_1_3_7, label %epi_s_1_3_7, label %epi_n_1_3_7
epi_s_1_3_7:
  %er64_1_3_7 = zext i32 %er_1_3_7 to i64
  %eyrow_1_3_7 = mul i64 %er64_1_3_7, %n64
  %eyidx_1_3_7 = add i64 %eyrow_1_3_7, %ecol64_3
  %eyptr_1_3_7 = getelementptr float, ptr addrspace(1) %yl, i64 %eyidx_1_3_7
  %eval_1_3_7 = extractelement <8 x float> %eacc_u1_3, i32 7
  store float %eval_1_3_7, ptr addrspace(1) %eyptr_1_3_7, align 4
  br label %epi_n_1_3_7
epi_n_1_3_7:
  br label %epi_u_end_1_3
epi_u_end_1_3:
  br label %epi_j3_end
epi_j3_end:
  ret void
}
