define internal void @__vein_gpu_q8q8_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {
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
  %odd = lshr i32 %lane, 4
  %nq = ashr i32 %k, 5
  %al = inttoptr i64 %a to ptr addrspace(1)
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %yl = inttoptr i64 %y to ptr addrspace(1)
  %has_k = icmp sgt i32 %nq, 0
  br i1 %has_k, label %setup, label %epilogue
setup:
  %nq64 = zext i32 %nq to i64
  %q8row = mul i64 %nq64, 34
  %arow = add i32 %row0, %tid
  %a_live = icmp slt i32 %arow, %m
  %a_safe = select i1 %a_live, i32 %arow, i32 0
  %a_safe64 = zext i32 %a_safe to i64
  %a_row_off = mul i64 %a_safe64, %q8row
  %abb = getelementptr i8, ptr addrspace(1) %al, i64 %a_row_off
  %a_sw = and i32 %tid, 4
  %a_t4 = lshr i32 %tid, 2
  %a_sbit = and i32 %a_t4, 1
  %a_sbit1 = xor i32 %a_sbit, 1
  %a_row2 = shl i32 %tid, 1
  %a_widx0 = or i32 %a_row2, %a_sbit
  %a_widx1 = or i32 %a_row2, %a_sbit1
  %a_wptr0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_widx0
  %a_wptr1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_widx1
  %a_sc_off = add i32 10240, %a_row2
  %a_sc_ptr = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_sc_off
  %b_t64 = and i32 %tid, 63
  %b_t7 = lshr i32 %tid, 6
  %b_chunk = and i32 %b_t7, 1
  %b_col = add i32 %col0, %b_t64
  %b_live = icmp slt i32 %b_col, %n
  %b_safe = select i1 %b_live, i32 %b_col, i32 0
  %b_safe64 = zext i32 %b_safe to i64
  %b_row_off = mul i64 %b_safe64, %q8row
  %bbb = getelementptr i8, ptr addrspace(1) %bl, i64 %b_row_off
  %b_sbit_raw = lshr i32 %b_t64, 2
  %b_sbit = and i32 %b_sbit_raw, 1
  %b_schunk = xor i32 %b_chunk, %b_sbit
  %b_row2 = shl i32 %b_t64, 1
  %b_widx0 = add i32 %b_row2, %b_schunk
  %b_widx = add i32 %b_widx0, 512
  %b_wptr = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_widx
  %b_sc_off = add i32 10752, %b_row2
  %b_sc_ptr = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_sc_off
  %w16 = shl i32 %wave_id, 4
  %a_rd_row_u0 = add i32 %w16, %sub_lane
  %a_rd_row_u1 = add i32 %a_rd_row_u0, 128
  %a_rd_swb_u0 = lshr i32 %a_rd_row_u0, 2
  %a_rd_sw_u0 = and i32 %a_rd_swb_u0, 1
  %a_rd_sw1_u0 = xor i32 %a_rd_sw_u0, 1
  %a_rd_row2_u0 = shl i32 %a_rd_row_u0, 1
  %a_rd_idx0_u0 = add i32 %a_rd_row2_u0, %a_rd_sw_u0
  %a_rd_idx1_u0 = add i32 %a_rd_row2_u0, %a_rd_sw1_u0
  %a_rd_ptr0_u0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_rd_idx0_u0
  %a_rd_ptr1_u0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_rd_idx1_u0
  %a_rd_swb_u1 = lshr i32 %a_rd_row_u1, 2
  %a_rd_sw_u1 = and i32 %a_rd_swb_u1, 1
  %a_rd_sw1_u1 = xor i32 %a_rd_sw_u1, 1
  %a_rd_row2_u1 = shl i32 %a_rd_row_u1, 1
  %a_rd_idx0_u1 = add i32 %a_rd_row2_u1, %a_rd_sw_u1
  %a_rd_idx1_u1 = add i32 %a_rd_row2_u1, %a_rd_sw1_u1
  %a_rd_ptr0_u1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_rd_idx0_u1
  %a_rd_ptr1_u1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %a_rd_idx1_u1
  %b_rd_row_j0 = add i32 %sub_lane, 0
  %b_rd_swb_j0 = lshr i32 %b_rd_row_j0, 2
  %b_rd_sw_j0 = and i32 %b_rd_swb_j0, 1
  %b_rd_sw1_j0 = xor i32 %b_rd_sw_j0, 1
  %b_rd_row2_j0 = shl i32 %b_rd_row_j0, 1
  %b_rd_idx0_j0 = add i32 %b_rd_row2_j0, %b_rd_sw_j0
  %b_rd_idx0b_j0 = add i32 %b_rd_idx0_j0, 512
  %b_rd_idx1_j0 = add i32 %b_rd_row2_j0, %b_rd_sw1_j0
  %b_rd_idx1b_j0 = add i32 %b_rd_idx1_j0, 512
  %b_rd_ptr0_j0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx0b_j0
  %b_rd_ptr1_j0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx1b_j0
  %b_rd_row_j1 = add i32 %sub_lane, 16
  %b_rd_swb_j1 = lshr i32 %b_rd_row_j1, 2
  %b_rd_sw_j1 = and i32 %b_rd_swb_j1, 1
  %b_rd_sw1_j1 = xor i32 %b_rd_sw_j1, 1
  %b_rd_row2_j1 = shl i32 %b_rd_row_j1, 1
  %b_rd_idx0_j1 = add i32 %b_rd_row2_j1, %b_rd_sw_j1
  %b_rd_idx0b_j1 = add i32 %b_rd_idx0_j1, 512
  %b_rd_idx1_j1 = add i32 %b_rd_row2_j1, %b_rd_sw1_j1
  %b_rd_idx1b_j1 = add i32 %b_rd_idx1_j1, 512
  %b_rd_ptr0_j1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx0b_j1
  %b_rd_ptr1_j1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx1b_j1
  %b_rd_row_j2 = add i32 %sub_lane, 32
  %b_rd_swb_j2 = lshr i32 %b_rd_row_j2, 2
  %b_rd_sw_j2 = and i32 %b_rd_swb_j2, 1
  %b_rd_sw1_j2 = xor i32 %b_rd_sw_j2, 1
  %b_rd_row2_j2 = shl i32 %b_rd_row_j2, 1
  %b_rd_idx0_j2 = add i32 %b_rd_row2_j2, %b_rd_sw_j2
  %b_rd_idx0b_j2 = add i32 %b_rd_idx0_j2, 512
  %b_rd_idx1_j2 = add i32 %b_rd_row2_j2, %b_rd_sw1_j2
  %b_rd_idx1b_j2 = add i32 %b_rd_idx1_j2, 512
  %b_rd_ptr0_j2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx0b_j2
  %b_rd_ptr1_j2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx1b_j2
  %b_rd_row_j3 = add i32 %sub_lane, 48
  %b_rd_swb_j3 = lshr i32 %b_rd_row_j3, 2
  %b_rd_sw_j3 = and i32 %b_rd_swb_j3, 1
  %b_rd_sw1_j3 = xor i32 %b_rd_sw_j3, 1
  %b_rd_row2_j3 = shl i32 %b_rd_row_j3, 1
  %b_rd_idx0_j3 = add i32 %b_rd_row2_j3, %b_rd_sw_j3
  %b_rd_idx0b_j3 = add i32 %b_rd_idx0_j3, 512
  %b_rd_idx1_j3 = add i32 %b_rd_row2_j3, %b_rd_sw1_j3
  %b_rd_idx1b_j3 = add i32 %b_rd_idx1_j3, 512
  %b_rd_ptr0_j3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx0b_j3
  %b_rd_ptr1_j3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_q8q8_lds, i32 %b_rd_idx1b_j3
  %w16_odd = add i32 %w16, %odd
  %asc_row_u0_0 = add i32 %w16_odd, 0
  %asc_b_u0_0 = shl i32 %asc_row_u0_0, 1
  %asc_off_u0_0 = add i32 10240, %asc_b_u0_0
  %asc_ptr_u0_0 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_0
  %asc_row_u0_1 = add i32 %w16_odd, 2
  %asc_b_u0_1 = shl i32 %asc_row_u0_1, 1
  %asc_off_u0_1 = add i32 10240, %asc_b_u0_1
  %asc_ptr_u0_1 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_1
  %asc_row_u0_2 = add i32 %w16_odd, 4
  %asc_b_u0_2 = shl i32 %asc_row_u0_2, 1
  %asc_off_u0_2 = add i32 10240, %asc_b_u0_2
  %asc_ptr_u0_2 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_2
  %asc_row_u0_3 = add i32 %w16_odd, 6
  %asc_b_u0_3 = shl i32 %asc_row_u0_3, 1
  %asc_off_u0_3 = add i32 10240, %asc_b_u0_3
  %asc_ptr_u0_3 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_3
  %asc_row_u0_4 = add i32 %w16_odd, 8
  %asc_b_u0_4 = shl i32 %asc_row_u0_4, 1
  %asc_off_u0_4 = add i32 10240, %asc_b_u0_4
  %asc_ptr_u0_4 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_4
  %asc_row_u0_5 = add i32 %w16_odd, 10
  %asc_b_u0_5 = shl i32 %asc_row_u0_5, 1
  %asc_off_u0_5 = add i32 10240, %asc_b_u0_5
  %asc_ptr_u0_5 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_5
  %asc_row_u0_6 = add i32 %w16_odd, 12
  %asc_b_u0_6 = shl i32 %asc_row_u0_6, 1
  %asc_off_u0_6 = add i32 10240, %asc_b_u0_6
  %asc_ptr_u0_6 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_6
  %asc_row_u0_7 = add i32 %w16_odd, 14
  %asc_b_u0_7 = shl i32 %asc_row_u0_7, 1
  %asc_off_u0_7 = add i32 10240, %asc_b_u0_7
  %asc_ptr_u0_7 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u0_7
  %asc_row_u1_0 = add i32 %w16_odd, 128
  %asc_b_u1_0 = shl i32 %asc_row_u1_0, 1
  %asc_off_u1_0 = add i32 10240, %asc_b_u1_0
  %asc_ptr_u1_0 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_0
  %asc_row_u1_1 = add i32 %w16_odd, 130
  %asc_b_u1_1 = shl i32 %asc_row_u1_1, 1
  %asc_off_u1_1 = add i32 10240, %asc_b_u1_1
  %asc_ptr_u1_1 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_1
  %asc_row_u1_2 = add i32 %w16_odd, 132
  %asc_b_u1_2 = shl i32 %asc_row_u1_2, 1
  %asc_off_u1_2 = add i32 10240, %asc_b_u1_2
  %asc_ptr_u1_2 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_2
  %asc_row_u1_3 = add i32 %w16_odd, 134
  %asc_b_u1_3 = shl i32 %asc_row_u1_3, 1
  %asc_off_u1_3 = add i32 10240, %asc_b_u1_3
  %asc_ptr_u1_3 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_3
  %asc_row_u1_4 = add i32 %w16_odd, 136
  %asc_b_u1_4 = shl i32 %asc_row_u1_4, 1
  %asc_off_u1_4 = add i32 10240, %asc_b_u1_4
  %asc_ptr_u1_4 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_4
  %asc_row_u1_5 = add i32 %w16_odd, 138
  %asc_b_u1_5 = shl i32 %asc_row_u1_5, 1
  %asc_off_u1_5 = add i32 10240, %asc_b_u1_5
  %asc_ptr_u1_5 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_5
  %asc_row_u1_6 = add i32 %w16_odd, 140
  %asc_b_u1_6 = shl i32 %asc_row_u1_6, 1
  %asc_off_u1_6 = add i32 10240, %asc_b_u1_6
  %asc_ptr_u1_6 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_6
  %asc_row_u1_7 = add i32 %w16_odd, 142
  %asc_b_u1_7 = shl i32 %asc_row_u1_7, 1
  %asc_off_u1_7 = add i32 10240, %asc_b_u1_7
  %asc_ptr_u1_7 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %asc_off_u1_7
  %bsc_row_j0 = add i32 %sub_lane, 0
  %bsc_b_j0 = shl i32 %bsc_row_j0, 1
  %bsc_off_j0 = add i32 10752, %bsc_b_j0
  %bsc_ptr_j0 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %bsc_off_j0
  %bsc_row_j1 = add i32 %sub_lane, 16
  %bsc_b_j1 = shl i32 %bsc_row_j1, 1
  %bsc_off_j1 = add i32 10752, %bsc_b_j1
  %bsc_ptr_j1 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %bsc_off_j1
  %bsc_row_j2 = add i32 %sub_lane, 32
  %bsc_b_j2 = shl i32 %bsc_row_j2, 1
  %bsc_off_j2 = add i32 10752, %bsc_b_j2
  %bsc_ptr_j2 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %bsc_off_j2
  %bsc_row_j3 = add i32 %sub_lane, 48
  %bsc_b_j3 = shl i32 %bsc_row_j3, 1
  %bsc_off_j3 = add i32 10752, %bsc_b_j3
  %bsc_ptr_j3 = getelementptr i8, ptr addrspace(3) @__vein_q8q8_lds, i32 %bsc_off_j3
  %a0_dp = getelementptr i8, ptr addrspace(1) %abb, i64 0
  %a0_d = load i16, ptr addrspace(1) %a0_dp, align 2
  %a0_q0p = getelementptr i8, ptr addrspace(1) %abb, i64 2
  %a0_q0 = load <4 x i32>, ptr addrspace(1) %a0_q0p, align 2
  %a0_q1p = getelementptr i8, ptr addrspace(1) %abb, i64 18
  %a0_q1 = load <4 x i32>, ptr addrspace(1) %a0_q1p, align 2
  %b0_ch64 = zext i32 %b_chunk to i64
  %b0_cho = shl i64 %b0_ch64, 4
  %b0_qoff = add i64 2, %b0_cho
  %b0_qp = getelementptr i8, ptr addrspace(1) %bbb, i64 %b0_qoff
  %b0_q = load <4 x i32>, ptr addrspace(1) %b0_qp, align 2
  %b0_sp = getelementptr i8, ptr addrspace(1) %bbb, i64 0
  %b0_s = load i16, ptr addrspace(1) %b0_sp, align 2
  br label %stage_loop
stage_loop:
  %stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]
  %cur_a_d = phi i16 [ %a0_d, %setup ], [ %next_a_d, %stage_latch ]
  %cur_a_q0 = phi <4 x i32> [ %a0_q0, %setup ], [ %next_a_q0, %stage_latch ]
  %cur_a_q1 = phi <4 x i32> [ %a0_q1, %setup ], [ %next_a_q1, %stage_latch ]
  %cur_b_q = phi <4 x i32> [ %b0_q, %setup ], [ %next_b_q, %stage_latch ]
  %cur_b_s = phi i16 [ %b0_s, %setup ], [ %next_b_s, %stage_latch ]
  %acc_u0_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_0_out, %stage_latch ]
  %acc_u0_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_1_out, %stage_latch ]
  %acc_u0_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_2_out, %stage_latch ]
  %acc_u0_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_3_out, %stage_latch ]
  %acc_u1_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_0_out, %stage_latch ]
  %acc_u1_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_1_out, %stage_latch ]
  %acc_u1_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_2_out, %stage_latch ]
  %acc_u1_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_3_out, %stage_latch ]
  %a_c0 = select i1 %a_live, <4 x i32> %cur_a_q0, <4 x i32> zeroinitializer
  %a_c1 = select i1 %a_live, <4 x i32> %cur_a_q1, <4 x i32> zeroinitializer
  store <4 x i32> %a_c0, ptr addrspace(3) %a_wptr0, align 16
  store <4 x i32> %a_c1, ptr addrspace(3) %a_wptr1, align 16
  %a_dh = bitcast i16 %cur_a_d to half
  %a_dh_lv = select i1 %a_live, half %a_dh, half 0.0
  store half %a_dh_lv, ptr addrspace(3) %a_sc_ptr, align 2
  %b_c = select i1 %b_live, <4 x i32> %cur_b_q, <4 x i32> zeroinitializer
  store <4 x i32> %b_c, ptr addrspace(3) %b_wptr, align 16
  %b_sh = bitcast i16 %cur_b_s to half
  %b_sh_lv = select i1 %b_live, half %b_sh, half 0.0
  store half %b_sh_lv, ptr addrspace(3) %b_sc_ptr, align 2
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %next_stage = add i32 %stage, 1
  %has_next = icmp slt i32 %next_stage, %nq
  br i1 %has_next, label %prefetch_next, label %compute_stage
prefetch_next:
  %nst64 = zext i32 %next_stage to i64
  %nblk_off = mul i64 %nst64, 34
  %na_dp = getelementptr i8, ptr addrspace(1) %abb, i64 %nblk_off
  %pf_a_d = load i16, ptr addrspace(1) %na_dp, align 2
  %na_q0o = add i64 %nblk_off, 2
  %na_q0p = getelementptr i8, ptr addrspace(1) %abb, i64 %na_q0o
  %pf_a_q0 = load <4 x i32>, ptr addrspace(1) %na_q0p, align 2
  %na_q1o = add i64 %nblk_off, 18
  %na_q1p = getelementptr i8, ptr addrspace(1) %abb, i64 %na_q1o
  %pf_a_q1 = load <4 x i32>, ptr addrspace(1) %na_q1p, align 2
  %nb_cho = add i64 %nblk_off, %b0_qoff
  %nb_qp = getelementptr i8, ptr addrspace(1) %bbb, i64 %nb_cho
  %pf_b_q = load <4 x i32>, ptr addrspace(1) %nb_qp, align 2
  %nb_sp = getelementptr i8, ptr addrspace(1) %bbb, i64 %nblk_off
  %pf_b_s = load i16, ptr addrspace(1) %nb_sp, align 2
  br label %compute_stage
compute_stage:
  %next_a_d = phi i16 [ %pf_a_d, %prefetch_next ], [ %cur_a_d, %stage_loop ]
  %next_a_q0 = phi <4 x i32> [ %pf_a_q0, %prefetch_next ], [ %cur_a_q0, %stage_loop ]
  %next_a_q1 = phi <4 x i32> [ %pf_a_q1, %prefetch_next ], [ %cur_a_q1, %stage_loop ]
  %next_b_q = phi <4 x i32> [ %pf_b_q, %prefetch_next ], [ %cur_b_q, %stage_loop ]
  %next_b_s = phi i16 [ %pf_b_s, %prefetch_next ], [ %cur_b_s, %stage_loop ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %adx_h_u0_0 = load half, ptr addrspace(3) %asc_ptr_u0_0, align 2
  %adx_u0_0 = fpext half %adx_h_u0_0 to float
  %adx_h_u0_1 = load half, ptr addrspace(3) %asc_ptr_u0_1, align 2
  %adx_u0_1 = fpext half %adx_h_u0_1 to float
  %adx_h_u0_2 = load half, ptr addrspace(3) %asc_ptr_u0_2, align 2
  %adx_u0_2 = fpext half %adx_h_u0_2 to float
  %adx_h_u0_3 = load half, ptr addrspace(3) %asc_ptr_u0_3, align 2
  %adx_u0_3 = fpext half %adx_h_u0_3 to float
  %adx_h_u0_4 = load half, ptr addrspace(3) %asc_ptr_u0_4, align 2
  %adx_u0_4 = fpext half %adx_h_u0_4 to float
  %adx_h_u0_5 = load half, ptr addrspace(3) %asc_ptr_u0_5, align 2
  %adx_u0_5 = fpext half %adx_h_u0_5 to float
  %adx_h_u0_6 = load half, ptr addrspace(3) %asc_ptr_u0_6, align 2
  %adx_u0_6 = fpext half %adx_h_u0_6 to float
  %adx_h_u0_7 = load half, ptr addrspace(3) %asc_ptr_u0_7, align 2
  %adx_u0_7 = fpext half %adx_h_u0_7 to float
  %adxv_u0_0 = insertelement <8 x float> poison, float %adx_u0_0, i32 0
  %adxv_u0_1 = insertelement <8 x float> %adxv_u0_0, float %adx_u0_1, i32 1
  %adxv_u0_2 = insertelement <8 x float> %adxv_u0_1, float %adx_u0_2, i32 2
  %adxv_u0_3 = insertelement <8 x float> %adxv_u0_2, float %adx_u0_3, i32 3
  %adxv_u0_4 = insertelement <8 x float> %adxv_u0_3, float %adx_u0_4, i32 4
  %adxv_u0_5 = insertelement <8 x float> %adxv_u0_4, float %adx_u0_5, i32 5
  %adxv_u0_6 = insertelement <8 x float> %adxv_u0_5, float %adx_u0_6, i32 6
  %adxv_u0_7 = insertelement <8 x float> %adxv_u0_6, float %adx_u0_7, i32 7
  %adx_h_u1_0 = load half, ptr addrspace(3) %asc_ptr_u1_0, align 2
  %adx_u1_0 = fpext half %adx_h_u1_0 to float
  %adx_h_u1_1 = load half, ptr addrspace(3) %asc_ptr_u1_1, align 2
  %adx_u1_1 = fpext half %adx_h_u1_1 to float
  %adx_h_u1_2 = load half, ptr addrspace(3) %asc_ptr_u1_2, align 2
  %adx_u1_2 = fpext half %adx_h_u1_2 to float
  %adx_h_u1_3 = load half, ptr addrspace(3) %asc_ptr_u1_3, align 2
  %adx_u1_3 = fpext half %adx_h_u1_3 to float
  %adx_h_u1_4 = load half, ptr addrspace(3) %asc_ptr_u1_4, align 2
  %adx_u1_4 = fpext half %adx_h_u1_4 to float
  %adx_h_u1_5 = load half, ptr addrspace(3) %asc_ptr_u1_5, align 2
  %adx_u1_5 = fpext half %adx_h_u1_5 to float
  %adx_h_u1_6 = load half, ptr addrspace(3) %asc_ptr_u1_6, align 2
  %adx_u1_6 = fpext half %adx_h_u1_6 to float
  %adx_h_u1_7 = load half, ptr addrspace(3) %asc_ptr_u1_7, align 2
  %adx_u1_7 = fpext half %adx_h_u1_7 to float
  %adxv_u1_0 = insertelement <8 x float> poison, float %adx_u1_0, i32 0
  %adxv_u1_1 = insertelement <8 x float> %adxv_u1_0, float %adx_u1_1, i32 1
  %adxv_u1_2 = insertelement <8 x float> %adxv_u1_1, float %adx_u1_2, i32 2
  %adxv_u1_3 = insertelement <8 x float> %adxv_u1_2, float %adx_u1_3, i32 3
  %adxv_u1_4 = insertelement <8 x float> %adxv_u1_3, float %adx_u1_4, i32 4
  %adxv_u1_5 = insertelement <8 x float> %adxv_u1_4, float %adx_u1_5, i32 5
  %adxv_u1_6 = insertelement <8 x float> %adxv_u1_5, float %adx_u1_6, i32 6
  %adxv_u1_7 = insertelement <8 x float> %adxv_u1_6, float %adx_u1_7, i32 7
  %bsc_h_j0 = load half, ptr addrspace(3) %bsc_ptr_j0, align 2
  %bdw_j0 = fpext half %bsc_h_j0 to float
  %bsc_h_j1 = load half, ptr addrspace(3) %bsc_ptr_j1, align 2
  %bdw_j1 = fpext half %bsc_h_j1 to float
  %bsc_h_j2 = load half, ptr addrspace(3) %bsc_ptr_j2, align 2
  %bdw_j2 = fpext half %bsc_h_j2 to float
  %bsc_h_j3 = load half, ptr addrspace(3) %bsc_ptr_j3, align 2
  %bdw_j3 = fpext half %bsc_h_j3 to float
  %af_lo_u0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_u0, align 16
  %af_hi_u0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_u0, align 16
  %af_lo_u1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_u1, align 16
  %af_hi_u1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_u1, align 16
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_j0 = insertelement <8 x float> poison, float %bdw_j0, i32 0
  %bdwv_j0 = shufflevector <8 x float> %bdwv0_j0, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_j0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_j0, align 16
  %bf_hi_j0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_j0, align 16
  %dotlo_j0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u0, i1 true, <4 x i32> %bf_lo_j0, <8 x i32> zeroinitializer, i1 true)
  %dotlo_j0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u1, i1 true, <4 x i32> %bf_lo_j0, <8 x i32> zeroinitializer, i1 true)
  %doti_j0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u0, i1 true, <4 x i32> %bf_hi_j0, <8 x i32> %dotlo_j0_u0, i1 true)
  %dotf_j0_u0 = sitofp <8 x i32> %doti_j0_u0 to <8 x float>
  %scv_j0_u0 = fmul <8 x float> %adxv_u0_7, %bdwv_j0
  %prod_j0_u0 = fmul <8 x float> %dotf_j0_u0, %scv_j0_u0
  %acc_u0_0_out = fadd <8 x float> %acc_u0_0, %prod_j0_u0
  %doti_j0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u1, i1 true, <4 x i32> %bf_hi_j0, <8 x i32> %dotlo_j0_u1, i1 true)
  %dotf_j0_u1 = sitofp <8 x i32> %doti_j0_u1 to <8 x float>
  %scv_j0_u1 = fmul <8 x float> %adxv_u1_7, %bdwv_j0
  %prod_j0_u1 = fmul <8 x float> %dotf_j0_u1, %scv_j0_u1
  %acc_u1_0_out = fadd <8 x float> %acc_u1_0, %prod_j0_u1
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_j1 = insertelement <8 x float> poison, float %bdw_j1, i32 0
  %bdwv_j1 = shufflevector <8 x float> %bdwv0_j1, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_j1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_j1, align 16
  %bf_hi_j1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_j1, align 16
  %dotlo_j1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u0, i1 true, <4 x i32> %bf_lo_j1, <8 x i32> zeroinitializer, i1 true)
  %dotlo_j1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u1, i1 true, <4 x i32> %bf_lo_j1, <8 x i32> zeroinitializer, i1 true)
  %doti_j1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u0, i1 true, <4 x i32> %bf_hi_j1, <8 x i32> %dotlo_j1_u0, i1 true)
  %dotf_j1_u0 = sitofp <8 x i32> %doti_j1_u0 to <8 x float>
  %scv_j1_u0 = fmul <8 x float> %adxv_u0_7, %bdwv_j1
  %prod_j1_u0 = fmul <8 x float> %dotf_j1_u0, %scv_j1_u0
  %acc_u0_1_out = fadd <8 x float> %acc_u0_1, %prod_j1_u0
  %doti_j1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u1, i1 true, <4 x i32> %bf_hi_j1, <8 x i32> %dotlo_j1_u1, i1 true)
  %dotf_j1_u1 = sitofp <8 x i32> %doti_j1_u1 to <8 x float>
  %scv_j1_u1 = fmul <8 x float> %adxv_u1_7, %bdwv_j1
  %prod_j1_u1 = fmul <8 x float> %dotf_j1_u1, %scv_j1_u1
  %acc_u1_1_out = fadd <8 x float> %acc_u1_1, %prod_j1_u1
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_j2 = insertelement <8 x float> poison, float %bdw_j2, i32 0
  %bdwv_j2 = shufflevector <8 x float> %bdwv0_j2, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_j2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_j2, align 16
  %bf_hi_j2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_j2, align 16
  %dotlo_j2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u0, i1 true, <4 x i32> %bf_lo_j2, <8 x i32> zeroinitializer, i1 true)
  %dotlo_j2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u1, i1 true, <4 x i32> %bf_lo_j2, <8 x i32> zeroinitializer, i1 true)
  %doti_j2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u0, i1 true, <4 x i32> %bf_hi_j2, <8 x i32> %dotlo_j2_u0, i1 true)
  %dotf_j2_u0 = sitofp <8 x i32> %doti_j2_u0 to <8 x float>
  %scv_j2_u0 = fmul <8 x float> %adxv_u0_7, %bdwv_j2
  %prod_j2_u0 = fmul <8 x float> %dotf_j2_u0, %scv_j2_u0
  %acc_u0_2_out = fadd <8 x float> %acc_u0_2, %prod_j2_u0
  %doti_j2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u1, i1 true, <4 x i32> %bf_hi_j2, <8 x i32> %dotlo_j2_u1, i1 true)
  %dotf_j2_u1 = sitofp <8 x i32> %doti_j2_u1 to <8 x float>
  %scv_j2_u1 = fmul <8 x float> %adxv_u1_7, %bdwv_j2
  %prod_j2_u1 = fmul <8 x float> %dotf_j2_u1, %scv_j2_u1
  %acc_u1_2_out = fadd <8 x float> %acc_u1_2, %prod_j2_u1
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_j3 = insertelement <8 x float> poison, float %bdw_j3, i32 0
  %bdwv_j3 = shufflevector <8 x float> %bdwv0_j3, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_j3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_j3, align 16
  %bf_hi_j3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_j3, align 16
  %dotlo_j3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u0, i1 true, <4 x i32> %bf_lo_j3, <8 x i32> zeroinitializer, i1 true)
  %dotlo_j3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_u1, i1 true, <4 x i32> %bf_lo_j3, <8 x i32> zeroinitializer, i1 true)
  %doti_j3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u0, i1 true, <4 x i32> %bf_hi_j3, <8 x i32> %dotlo_j3_u0, i1 true)
  %dotf_j3_u0 = sitofp <8 x i32> %doti_j3_u0 to <8 x float>
  %scv_j3_u0 = fmul <8 x float> %adxv_u0_7, %bdwv_j3
  %prod_j3_u0 = fmul <8 x float> %dotf_j3_u0, %scv_j3_u0
  %acc_u0_3_out = fadd <8 x float> %acc_u0_3, %prod_j3_u0
  %doti_j3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_u1, i1 true, <4 x i32> %bf_hi_j3, <8 x i32> %dotlo_j3_u1, i1 true)
  %dotf_j3_u1 = sitofp <8 x i32> %doti_j3_u1 to <8 x float>
  %scv_j3_u1 = fmul <8 x float> %adxv_u1_7, %bdwv_j3
  %prod_j3_u1 = fmul <8 x float> %dotf_j3_u1, %scv_j3_u1
  %acc_u1_3_out = fadd <8 x float> %acc_u1_3, %prod_j3_u1
  call void @llvm.amdgcn.sched.barrier(i32 0)
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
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
  %erow_h = add i32 %erow_base, %odd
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
