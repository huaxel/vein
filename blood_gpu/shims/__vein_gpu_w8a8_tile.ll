define internal void @__vein_gpu_w8a8_tile(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {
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
  %a_rloc = and i32 %tid, 127
  %a_chunk = lshr i32 %tid, 7
  %a_row = add i32 %row0, %a_rloc
  %a_live = icmp slt i32 %a_row, %m
  %a_safe = select i1 %a_live, i32 %a_row, i32 0
  %a_safe64 = zext i32 %a_safe to i64
  %a_row_off = mul i64 %a_safe64, %q8row
  %abb = getelementptr i8, ptr addrspace(1) %al, i64 %a_row_off
  %a_cho = shl i32 %a_chunk, 4
  %a_qoff = add i32 2, %a_cho
  %a_qoff64 = zext i32 %a_qoff to i64
  %ab_qp = getelementptr i8, ptr addrspace(1) %abb, i64 %a_qoff64
  %b_rloc = and i32 %tid, 127
  %b_chunk = lshr i32 %tid, 7
  %b_col = add i32 %col0, %b_rloc
  %b_live = icmp slt i32 %b_col, %n
  %b_safe = select i1 %b_live, i32 %b_col, i32 0
  %b_tt = lshr i32 %b_safe, 4
  %b_tl = and i32 %b_safe, 15
  %b_tt64 = zext i32 %b_tt to i64
  %b_ttbase = mul i64 %b_tt64, %nq64
  %b_tileoff = mul i64 %b_ttbase, 576
  %b_cho = shl i32 %b_chunk, 8
  %b_cho64 = zext i32 %b_cho to i64
  %b_tl16 = shl i32 %b_tl, 4
  %b_tl16_64 = zext i32 %b_tl16 to i64
  %b_coff = add i64 %b_tileoff, %b_cho64
  %b_coff2 = add i64 %b_coff, %b_tl16_64
  %bb_qp = getelementptr i8, ptr addrspace(1) %bl, i64 %b_coff2
  %b_tl4 = shl i32 %b_tl, 2
  %b_tl4_64 = zext i32 %b_tl4 to i64
  %b_soff = add i64 %b_tileoff, 512
  %b_soff2 = add i64 %b_soff, %b_tl4_64
  %bb_sp = getelementptr i8, ptr addrspace(1) %bl, i64 %b_soff2
  %a_swt = lshr i32 %a_rloc, 2
  %a_sw = and i32 %a_swt, 1
  %a_csw = xor i32 %a_chunk, %a_sw
  %a_r2 = shl i32 %a_rloc, 1
  %a_widx = add i32 %a_r2, %a_csw
  %b_swt = lshr i32 %b_rloc, 2
  %b_sw = and i32 %b_swt, 1
  %b_csw = xor i32 %b_chunk, %b_sw
  %b_r2 = shl i32 %b_rloc, 1
  %b_widx = add i32 %b_r2, %b_csw
  %awidx_0 = add i32 %a_widx, 0
  %a_wptr_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %awidx_0
  %bwidx_0 = add i32 %b_widx, 256
  %b_wptr_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bwidx_0
  %awidx_1 = add i32 %a_widx, 576
  %a_wptr_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %awidx_1
  %bwidx_1 = add i32 %b_widx, 832
  %b_wptr_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bwidx_1
  %a_tile = lshr i32 %a_rloc, 4
  %a_rl = and i32 %a_rloc, 15
  %a_half = lshr i32 %a_rl, 1
  %a_par = and i32 %a_rl, 1
  %a_par8 = shl i32 %a_par, 3
  %a_tile16 = shl i32 %a_tile, 4
  %a_slot = add i32 %a_tile16, %a_half
  %a_slot2 = add i32 %a_slot, %a_par8
  %a_slotb = shl i32 %a_slot2, 2
  %b_sc_b = shl i32 %b_rloc, 2
  %a_sc_off_0 = add i32 %a_slotb, 8192
  %a_sc_ptr_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_sc_off_0
  %b_sc_off_0 = add i32 %b_sc_b, 8704
  %b_sc_ptr_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %b_sc_off_0
  %a_sc_off_1 = add i32 %a_slotb, 17408
  %a_sc_ptr_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_sc_off_1
  %b_sc_off_1 = add i32 %b_sc_b, 17920
  %b_sc_ptr_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %b_sc_off_1
  %wrow = lshr i32 %wave_id, 1
  %wtok = and i32 %wave_id, 1
  %wrow32 = shl i32 %wrow, 5
  %wtok64 = shl i32 %wtok, 6
  %apar_o = shl i32 %odd, 5
  %wrow2 = shl i32 %wrow, 1
  %arow_u0 = add i32 %wrow32, 0
  %arow_u0b = add i32 %arow_u0, %sub_lane
  %asw_u0 = lshr i32 %arow_u0b, 2
  %asw_u0b = and i32 %asw_u0, 1
  %asw1_u0 = xor i32 %asw_u0b, 1
  %ar2_u0 = shl i32 %arow_u0b, 1
  %aidx0_u0 = add i32 %ar2_u0, %asw_u0b
  %aidx1_u0 = add i32 %ar2_u0, %asw1_u0
  %atile_u0 = add i32 %wrow2, 0
  %atile_u0b = shl i32 %atile_u0, 6
  %asc_off_u0 = add i32 %atile_u0b, %apar_o
  %a_rd_000_idx = add i32 %aidx0_u0, 0
  %a_rd_ptr0_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_000_idx
  %a_rd_001_idx = add i32 %aidx1_u0, 0
  %a_rd_ptr1_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_001_idx
  %asc_off_0_0 = add i32 %asc_off_u0, 8192
  %asc_ptr_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_0_0
  %a_rd_100_idx = add i32 %aidx0_u0, 576
  %a_rd_ptr0_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_100_idx
  %a_rd_101_idx = add i32 %aidx1_u0, 576
  %a_rd_ptr1_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_101_idx
  %asc_off_1_0 = add i32 %asc_off_u0, 17408
  %asc_ptr_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_1_0
  %arow_u1 = add i32 %wrow32, 16
  %arow_u1b = add i32 %arow_u1, %sub_lane
  %asw_u1 = lshr i32 %arow_u1b, 2
  %asw_u1b = and i32 %asw_u1, 1
  %asw1_u1 = xor i32 %asw_u1b, 1
  %ar2_u1 = shl i32 %arow_u1b, 1
  %aidx0_u1 = add i32 %ar2_u1, %asw_u1b
  %aidx1_u1 = add i32 %ar2_u1, %asw1_u1
  %atile_u1 = add i32 %wrow2, 1
  %atile_u1b = shl i32 %atile_u1, 6
  %asc_off_u1 = add i32 %atile_u1b, %apar_o
  %a_rd_010_idx = add i32 %aidx0_u1, 0
  %a_rd_ptr0_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_010_idx
  %a_rd_011_idx = add i32 %aidx1_u1, 0
  %a_rd_ptr1_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_011_idx
  %asc_off_0_1 = add i32 %asc_off_u1, 8192
  %asc_ptr_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_0_1
  %a_rd_110_idx = add i32 %aidx0_u1, 576
  %a_rd_ptr0_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_110_idx
  %a_rd_111_idx = add i32 %aidx1_u1, 576
  %a_rd_ptr1_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %a_rd_111_idx
  %asc_off_1_1 = add i32 %asc_off_u1, 17408
  %asc_ptr_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %asc_off_1_1
  %brow_j0 = add i32 %wtok64, 0
  %brow_j0b = add i32 %brow_j0, %sub_lane
  %bsw_j0 = lshr i32 %brow_j0b, 2
  %bsw_j0b = and i32 %bsw_j0, 1
  %bsw1_j0 = xor i32 %bsw_j0b, 1
  %br2_j0 = shl i32 %brow_j0b, 1
  %bidx0_j0 = add i32 %br2_j0, %bsw_j0b
  %bidx1_j0 = add i32 %br2_j0, %bsw1_j0
  %bsc_b_j0 = shl i32 %brow_j0b, 2
  %bidx0_0_0 = add i32 %bidx0_j0, 256
  %b_rd_ptr0_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_0
  %bidx1_0_0 = add i32 %bidx1_j0, 256
  %b_rd_ptr1_0_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_0
  %bsc_off_0_0 = add i32 %bsc_b_j0, 8704
  %bsc_ptr_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_0
  %bidx0_1_0 = add i32 %bidx0_j0, 832
  %b_rd_ptr0_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_0
  %bidx1_1_0 = add i32 %bidx1_j0, 832
  %b_rd_ptr1_1_0 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_0
  %bsc_off_1_0 = add i32 %bsc_b_j0, 17920
  %bsc_ptr_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_0
  %brow_j1 = add i32 %wtok64, 16
  %brow_j1b = add i32 %brow_j1, %sub_lane
  %bsw_j1 = lshr i32 %brow_j1b, 2
  %bsw_j1b = and i32 %bsw_j1, 1
  %bsw1_j1 = xor i32 %bsw_j1b, 1
  %br2_j1 = shl i32 %brow_j1b, 1
  %bidx0_j1 = add i32 %br2_j1, %bsw_j1b
  %bidx1_j1 = add i32 %br2_j1, %bsw1_j1
  %bsc_b_j1 = shl i32 %brow_j1b, 2
  %bidx0_0_1 = add i32 %bidx0_j1, 256
  %b_rd_ptr0_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_1
  %bidx1_0_1 = add i32 %bidx1_j1, 256
  %b_rd_ptr1_0_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_1
  %bsc_off_0_1 = add i32 %bsc_b_j1, 8704
  %bsc_ptr_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_1
  %bidx0_1_1 = add i32 %bidx0_j1, 832
  %b_rd_ptr0_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_1
  %bidx1_1_1 = add i32 %bidx1_j1, 832
  %b_rd_ptr1_1_1 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_1
  %bsc_off_1_1 = add i32 %bsc_b_j1, 17920
  %bsc_ptr_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_1
  %brow_j2 = add i32 %wtok64, 32
  %brow_j2b = add i32 %brow_j2, %sub_lane
  %bsw_j2 = lshr i32 %brow_j2b, 2
  %bsw_j2b = and i32 %bsw_j2, 1
  %bsw1_j2 = xor i32 %bsw_j2b, 1
  %br2_j2 = shl i32 %brow_j2b, 1
  %bidx0_j2 = add i32 %br2_j2, %bsw_j2b
  %bidx1_j2 = add i32 %br2_j2, %bsw1_j2
  %bsc_b_j2 = shl i32 %brow_j2b, 2
  %bidx0_0_2 = add i32 %bidx0_j2, 256
  %b_rd_ptr0_0_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_2
  %bidx1_0_2 = add i32 %bidx1_j2, 256
  %b_rd_ptr1_0_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_2
  %bsc_off_0_2 = add i32 %bsc_b_j2, 8704
  %bsc_ptr_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_2
  %bidx0_1_2 = add i32 %bidx0_j2, 832
  %b_rd_ptr0_1_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_2
  %bidx1_1_2 = add i32 %bidx1_j2, 832
  %b_rd_ptr1_1_2 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_2
  %bsc_off_1_2 = add i32 %bsc_b_j2, 17920
  %bsc_ptr_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_2
  %brow_j3 = add i32 %wtok64, 48
  %brow_j3b = add i32 %brow_j3, %sub_lane
  %bsw_j3 = lshr i32 %brow_j3b, 2
  %bsw_j3b = and i32 %bsw_j3, 1
  %bsw1_j3 = xor i32 %bsw_j3b, 1
  %br2_j3 = shl i32 %brow_j3b, 1
  %bidx0_j3 = add i32 %br2_j3, %bsw_j3b
  %bidx1_j3 = add i32 %br2_j3, %bsw1_j3
  %bsc_b_j3 = shl i32 %brow_j3b, 2
  %bidx0_0_3 = add i32 %bidx0_j3, 256
  %b_rd_ptr0_0_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_0_3
  %bidx1_0_3 = add i32 %bidx1_j3, 256
  %b_rd_ptr1_0_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_0_3
  %bsc_off_0_3 = add i32 %bsc_b_j3, 8704
  %bsc_ptr_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_0_3
  %bidx0_1_3 = add i32 %bidx0_j3, 832
  %b_rd_ptr0_1_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx0_1_3
  %bidx1_1_3 = add i32 %bidx1_j3, 832
  %b_rd_ptr1_1_3 = getelementptr <4 x i32>, ptr addrspace(3) @__vein_w8a8_lds, i32 %bidx1_1_3
  %bsc_off_1_3 = add i32 %bsc_b_j3, 17920
  %bsc_ptr_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %bsc_off_1_3
  %nq_gt1 = icmp sgt i32 %nq, 1
  %s1i = select i1 %nq_gt1, i32 1, i32 0
  %s1i64 = zext i32 %s1i to i64
  %aoff_s1 = mul i64 %s1i64, 34
  %boff_s1 = mul i64 %s1i64, 576
  %pr_a0_d = load i16, ptr addrspace(1) %abb, align 2
  %pr_a0_q = load <4 x i32>, ptr addrspace(1) %ab_qp, align 16
  %pr_b0_s = load float, ptr addrspace(1) %bb_sp, align 4
  %pr_b0_q = load <4 x i32>, ptr addrspace(1) %bb_qp, align 16
  %pa1_dp = getelementptr i8, ptr addrspace(1) %abb, i64 %aoff_s1
  %pr_a1_d = load i16, ptr addrspace(1) %pa1_dp, align 2
  %pa1_qp = getelementptr i8, ptr addrspace(1) %ab_qp, i64 %aoff_s1
  %pr_a1_q = load <4 x i32>, ptr addrspace(1) %pa1_qp, align 16
  %pb1_sp = getelementptr i8, ptr addrspace(1) %bb_sp, i64 %boff_s1
  %pr_b1_s = load float, ptr addrspace(1) %pb1_sp, align 4
  %pb1_qp = getelementptr i8, ptr addrspace(1) %bb_qp, i64 %boff_s1
  %pr_b1_q = load <4 x i32>, ptr addrspace(1) %pb1_qp, align 16
  br label %stage_loop
stage_loop:
  %stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]
  %c0_a_d = phi i16 [ %pr_a0_d, %setup ], [ %n0_a_d, %stage_latch ]
  %c0_a_q = phi <4 x i32> [ %pr_a0_q, %setup ], [ %n0_a_q, %stage_latch ]
  %c0_b_s = phi float [ %pr_b0_s, %setup ], [ %n0_b_s, %stage_latch ]
  %c0_b_q = phi <4 x i32> [ %pr_b0_q, %setup ], [ %n0_b_q, %stage_latch ]
  %c1_a_d = phi i16 [ %pr_a1_d, %setup ], [ %n1_a_d, %stage_latch ]
  %c1_a_q = phi <4 x i32> [ %pr_a1_q, %setup ], [ %n1_a_q, %stage_latch ]
  %c1_b_s = phi float [ %pr_b1_s, %setup ], [ %n1_b_s, %stage_latch ]
  %c1_b_q = phi <4 x i32> [ %pr_b1_q, %setup ], [ %n1_b_q, %stage_latch ]
  %acc_u0_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_0_out, %stage_latch ]
  %acc_u0_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_1_out, %stage_latch ]
  %acc_u0_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_2_out, %stage_latch ]
  %acc_u0_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_3_out, %stage_latch ]
  %acc_u1_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_0_out, %stage_latch ]
  %acc_u1_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_1_out, %stage_latch ]
  %acc_u1_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_2_out, %stage_latch ]
  %acc_u1_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u1_3_out, %stage_latch ]
  %st1 = add i32 %stage, 1
  %ok1 = icmp slt i32 %st1, %nq
  %c0_ac = select i1 %a_live, <4 x i32> %c0_a_q, <4 x i32> zeroinitializer
  store <4 x i32> %c0_ac, ptr addrspace(3) %a_wptr_0, align 16
  %c0_ah = bitcast i16 %c0_a_d to half
  %c0_ahl = select i1 %a_live, half %c0_ah, half 0.0
  %c0_af = fpext half %c0_ahl to float
  store float %c0_af, ptr addrspace(3) %a_sc_ptr_0, align 4
  %c0_bc = select i1 %b_live, <4 x i32> %c0_b_q, <4 x i32> zeroinitializer
  store <4 x i32> %c0_bc, ptr addrspace(3) %b_wptr_0, align 16
  %c0_bf = select i1 %b_live, float %c0_b_s, float 0.0
  store float %c0_bf, ptr addrspace(3) %b_sc_ptr_0, align 4
  %a_live1 = and i1 %a_live, %ok1
  %b_live1 = and i1 %b_live, %ok1
  %c1_ac = select i1 %a_live, <4 x i32> %c1_a_q, <4 x i32> zeroinitializer
  store <4 x i32> %c1_ac, ptr addrspace(3) %a_wptr_1, align 16
  %c1_ah = bitcast i16 %c1_a_d to half
  %c1_ahl = select i1 %a_live, half %c1_ah, half 0.0
  %c1_af0 = fpext half %c1_ahl to float
  %c1_af = select i1 %ok1, float %c1_af0, float 0.0
  store float %c1_af, ptr addrspace(3) %a_sc_ptr_1, align 4
  %c1_bc = select i1 %b_live, <4 x i32> %c1_b_q, <4 x i32> zeroinitializer
  store <4 x i32> %c1_bc, ptr addrspace(3) %b_wptr_1, align 16
  %c1_bf0 = select i1 %b_live, float %c1_b_s, float 0.0
  %c1_bf = select i1 %ok1, float %c1_bf0, float 0.0
  store float %c1_bf, ptr addrspace(3) %b_sc_ptr_1, align 4
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %next_stage = add i32 %stage, 2
  %has_next = icmp slt i32 %next_stage, %nq
  br i1 %has_next, label %prefetch_next, label %compute_stage
prefetch_next:
  %last_i = sub i32 %nq, 1
  %last64 = zext i32 %last_i to i64
  %st3 = add i32 %next_stage, 1
  %v2 = icmp slt i32 %next_stage, %nq
  %idx2i = select i1 %v2, i32 %next_stage, i32 %last_i
  %v3 = icmp slt i32 %st3, %nq
  %idx3i = select i1 %v3, i32 %st3, i32 %last_i
  %idx2 = zext i32 %idx2i to i64
  %idx3 = zext i32 %idx3i to i64
  %pf0_ao = mul i64 %idx2, 34
  %pf0_bo = mul i64 %idx2, 576
  %pf0_adp = getelementptr i8, ptr addrspace(1) %abb, i64 %pf0_ao
  %pf0_a_d = load i16, ptr addrspace(1) %pf0_adp, align 2
  %pf0_aqp = getelementptr i8, ptr addrspace(1) %ab_qp, i64 %pf0_ao
  %pf0_a_q = load <4 x i32>, ptr addrspace(1) %pf0_aqp, align 16
  %pf0_bsp = getelementptr i8, ptr addrspace(1) %bb_sp, i64 %pf0_bo
  %pf0_b_s = load float, ptr addrspace(1) %pf0_bsp, align 4
  %pf0_bqp = getelementptr i8, ptr addrspace(1) %bb_qp, i64 %pf0_bo
  %pf0_b_q = load <4 x i32>, ptr addrspace(1) %pf0_bqp, align 16
  %pf1_ao = mul i64 %idx3, 34
  %pf1_bo = mul i64 %idx3, 576
  %pf1_adp = getelementptr i8, ptr addrspace(1) %abb, i64 %pf1_ao
  %pf1_a_d = load i16, ptr addrspace(1) %pf1_adp, align 2
  %pf1_aqp = getelementptr i8, ptr addrspace(1) %ab_qp, i64 %pf1_ao
  %pf1_a_q = load <4 x i32>, ptr addrspace(1) %pf1_aqp, align 16
  %pf1_bsp = getelementptr i8, ptr addrspace(1) %bb_sp, i64 %pf1_bo
  %pf1_b_s = load float, ptr addrspace(1) %pf1_bsp, align 4
  %pf1_bqp = getelementptr i8, ptr addrspace(1) %bb_qp, i64 %pf1_bo
  %pf1_b_q = load <4 x i32>, ptr addrspace(1) %pf1_bqp, align 16
  br label %compute_stage
compute_stage:
  %n0_a_d = phi i16 [ %pf0_a_d, %prefetch_next ], [ %c0_a_d, %stage_loop ]
  %n0_a_q = phi <4 x i32> [ %pf0_a_q, %prefetch_next ], [ %c0_a_q, %stage_loop ]
  %n0_b_s = phi float [ %pf0_b_s, %prefetch_next ], [ %c0_b_s, %stage_loop ]
  %n0_b_q = phi <4 x i32> [ %pf0_b_q, %prefetch_next ], [ %c0_b_q, %stage_loop ]
  %n1_a_d = phi i16 [ %pf1_a_d, %prefetch_next ], [ %c1_a_d, %stage_loop ]
  %n1_a_q = phi <4 x i32> [ %pf1_a_q, %prefetch_next ], [ %c1_a_q, %stage_loop ]
  %n1_b_s = phi float [ %pf1_b_s, %prefetch_next ], [ %c1_b_s, %stage_loop ]
  %n1_b_q = phi <4 x i32> [ %pf1_b_q, %prefetch_next ], [ %c1_b_q, %stage_loop ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %adxv_0_0 = load <8 x float>, ptr addrspace(3) %asc_ptr_0_0, align 16
  %adxv_0_1 = load <8 x float>, ptr addrspace(3) %asc_ptr_0_1, align 16
  %bdw_0_0 = load float, ptr addrspace(3) %bsc_ptr_0_0, align 4
  %bdw_0_1 = load float, ptr addrspace(3) %bsc_ptr_0_1, align 4
  %bdw_0_2 = load float, ptr addrspace(3) %bsc_ptr_0_2, align 4
  %bdw_0_3 = load float, ptr addrspace(3) %bsc_ptr_0_3, align 4
  %af_lo_0_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_0_0, align 16
  %af_hi_0_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_0_0, align 16
  %af_lo_0_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_0_1, align 16
  %af_hi_0_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_0_1, align 16
  %adxv_1_0 = load <8 x float>, ptr addrspace(3) %asc_ptr_1_0, align 16
  %adxv_1_1 = load <8 x float>, ptr addrspace(3) %asc_ptr_1_1, align 16
  %bdw_1_0 = load float, ptr addrspace(3) %bsc_ptr_1_0, align 4
  %bdw_1_1 = load float, ptr addrspace(3) %bsc_ptr_1_1, align 4
  %bdw_1_2 = load float, ptr addrspace(3) %bsc_ptr_1_2, align 4
  %bdw_1_3 = load float, ptr addrspace(3) %bsc_ptr_1_3, align 4
  %af_lo_1_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_1_0, align 16
  %af_hi_1_0 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_1_0, align 16
  %af_lo_1_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr0_1_1, align 16
  %af_hi_1_1 = load <4 x i32>, ptr addrspace(3) %a_rd_ptr1_1_1, align 16
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_0_0 = insertelement <8 x float> poison, float %bdw_0_0, i32 0
  %bdwv_0_0 = shufflevector <8 x float> %bdwv0_0_0, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_0_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_0, align 16
  %bf_hi_0_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_0, align 16
  %bdwv0_1_0 = insertelement <8 x float> poison, float %bdw_1_0, i32 0
  %bdwv_1_0 = shufflevector <8 x float> %bdwv0_1_0, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_1_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_0, align 16
  %bf_hi_1_0 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_0, align 16
  %dotlo_0_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_0_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_0_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_0, <8 x i32> %dotlo_0_0_u0, i1 true)
  %dotf_0_0_u0 = bitcast <8 x i32> %doti_0_0_u0 to <8 x float>
  %sum_0_0_u0 = fsub <8 x float> %dotf_0_0_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_0_u0 = fmul <8 x float> %bdwv_0_0, %sum_0_0_u0
  %acc0_u0_0 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_0_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_0)
  %doti_0_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_0, <8 x i32> %dotlo_0_0_u1, i1 true)
  %dotf_0_0_u1 = bitcast <8 x i32> %doti_0_0_u1 to <8 x float>
  %sum_0_0_u1 = fsub <8 x float> %dotf_0_0_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_0_u1 = fmul <8 x float> %bdwv_0_0, %sum_0_0_u1
  %acc0_u1_0 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_0_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_0)
  %dotlo_1_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_1_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_0, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_1_0_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_0, <8 x i32> %dotlo_1_0_u0, i1 true)
  %dotf_1_0_u0 = bitcast <8 x i32> %doti_1_0_u0 to <8 x float>
  %sum_1_0_u0 = fsub <8 x float> %dotf_1_0_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_0_u0 = fmul <8 x float> %bdwv_1_0, %sum_1_0_u0
  %acc_u0_0_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_0_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_0)
  %doti_1_0_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_0, <8 x i32> %dotlo_1_0_u1, i1 true)
  %dotf_1_0_u1 = bitcast <8 x i32> %doti_1_0_u1 to <8 x float>
  %sum_1_0_u1 = fsub <8 x float> %dotf_1_0_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_0_u1 = fmul <8 x float> %bdwv_1_0, %sum_1_0_u1
  %acc_u1_0_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_0_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_0_1 = insertelement <8 x float> poison, float %bdw_0_1, i32 0
  %bdwv_0_1 = shufflevector <8 x float> %bdwv0_0_1, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_0_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_1, align 16
  %bf_hi_0_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_1, align 16
  %bdwv0_1_1 = insertelement <8 x float> poison, float %bdw_1_1, i32 0
  %bdwv_1_1 = shufflevector <8 x float> %bdwv0_1_1, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_1_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_1, align 16
  %bf_hi_1_1 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_1, align 16
  %dotlo_0_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_0_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_0_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_1, <8 x i32> %dotlo_0_1_u0, i1 true)
  %dotf_0_1_u0 = bitcast <8 x i32> %doti_0_1_u0 to <8 x float>
  %sum_0_1_u0 = fsub <8 x float> %dotf_0_1_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_1_u0 = fmul <8 x float> %bdwv_0_1, %sum_0_1_u0
  %acc0_u0_1 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_1_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_1)
  %doti_0_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_1, <8 x i32> %dotlo_0_1_u1, i1 true)
  %dotf_0_1_u1 = bitcast <8 x i32> %doti_0_1_u1 to <8 x float>
  %sum_0_1_u1 = fsub <8 x float> %dotf_0_1_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_1_u1 = fmul <8 x float> %bdwv_0_1, %sum_0_1_u1
  %acc0_u1_1 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_1_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_1)
  %dotlo_1_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_1_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_1, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_1_1_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_1, <8 x i32> %dotlo_1_1_u0, i1 true)
  %dotf_1_1_u0 = bitcast <8 x i32> %doti_1_1_u0 to <8 x float>
  %sum_1_1_u0 = fsub <8 x float> %dotf_1_1_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_1_u0 = fmul <8 x float> %bdwv_1_1, %sum_1_1_u0
  %acc_u0_1_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_1_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_1)
  %doti_1_1_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_1, <8 x i32> %dotlo_1_1_u1, i1 true)
  %dotf_1_1_u1 = bitcast <8 x i32> %doti_1_1_u1 to <8 x float>
  %sum_1_1_u1 = fsub <8 x float> %dotf_1_1_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_1_u1 = fmul <8 x float> %bdwv_1_1, %sum_1_1_u1
  %acc_u1_1_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_1_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_0_2 = insertelement <8 x float> poison, float %bdw_0_2, i32 0
  %bdwv_0_2 = shufflevector <8 x float> %bdwv0_0_2, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_0_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_2, align 16
  %bf_hi_0_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_2, align 16
  %bdwv0_1_2 = insertelement <8 x float> poison, float %bdw_1_2, i32 0
  %bdwv_1_2 = shufflevector <8 x float> %bdwv0_1_2, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_1_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_2, align 16
  %bf_hi_1_2 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_2, align 16
  %dotlo_0_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_0_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_0_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_2, <8 x i32> %dotlo_0_2_u0, i1 true)
  %dotf_0_2_u0 = bitcast <8 x i32> %doti_0_2_u0 to <8 x float>
  %sum_0_2_u0 = fsub <8 x float> %dotf_0_2_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_2_u0 = fmul <8 x float> %bdwv_0_2, %sum_0_2_u0
  %acc0_u0_2 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_2_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_2)
  %doti_0_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_2, <8 x i32> %dotlo_0_2_u1, i1 true)
  %dotf_0_2_u1 = bitcast <8 x i32> %doti_0_2_u1 to <8 x float>
  %sum_0_2_u1 = fsub <8 x float> %dotf_0_2_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_2_u1 = fmul <8 x float> %bdwv_0_2, %sum_0_2_u1
  %acc0_u1_2 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_2_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_2)
  %dotlo_1_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_1_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_2, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_1_2_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_2, <8 x i32> %dotlo_1_2_u0, i1 true)
  %dotf_1_2_u0 = bitcast <8 x i32> %doti_1_2_u0 to <8 x float>
  %sum_1_2_u0 = fsub <8 x float> %dotf_1_2_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_2_u0 = fmul <8 x float> %bdwv_1_2, %sum_1_2_u0
  %acc_u0_2_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_2_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_2)
  %doti_1_2_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_2, <8 x i32> %dotlo_1_2_u1, i1 true)
  %dotf_1_2_u1 = bitcast <8 x i32> %doti_1_2_u1 to <8 x float>
  %sum_1_2_u1 = fsub <8 x float> %dotf_1_2_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_2_u1 = fmul <8 x float> %bdwv_1_2, %sum_1_2_u1
  %acc_u1_2_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_2_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_2)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bdwv0_0_3 = insertelement <8 x float> poison, float %bdw_0_3, i32 0
  %bdwv_0_3 = shufflevector <8 x float> %bdwv0_0_3, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_0_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_0_3, align 16
  %bf_hi_0_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_0_3, align 16
  %bdwv0_1_3 = insertelement <8 x float> poison, float %bdw_1_3, i32 0
  %bdwv_1_3 = shufflevector <8 x float> %bdwv0_1_3, <8 x float> poison, <8 x i32> zeroinitializer
  %bf_lo_1_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr0_1_3, align 16
  %bf_hi_1_3 = load <4 x i32>, ptr addrspace(3) %b_rd_ptr1_1_3, align 16
  %dotlo_0_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_0, i1 true, <4 x i32> %bf_lo_0_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_0_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_0_1, i1 true, <4 x i32> %bf_lo_0_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_0_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_0, i1 true, <4 x i32> %bf_hi_0_3, <8 x i32> %dotlo_0_3_u0, i1 true)
  %dotf_0_3_u0 = bitcast <8 x i32> %doti_0_3_u0 to <8 x float>
  %sum_0_3_u0 = fsub <8 x float> %dotf_0_3_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_3_u0 = fmul <8 x float> %bdwv_0_3, %sum_0_3_u0
  %acc0_u0_3 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_3_u0, <8 x float> %adxv_0_0, <8 x float> %acc_u0_3)
  %doti_0_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_0_1, i1 true, <4 x i32> %bf_hi_0_3, <8 x i32> %dotlo_0_3_u1, i1 true)
  %dotf_0_3_u1 = bitcast <8 x i32> %doti_0_3_u1 to <8 x float>
  %sum_0_3_u1 = fsub <8 x float> %dotf_0_3_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_0_3_u1 = fmul <8 x float> %bdwv_0_3, %sum_0_3_u1
  %acc0_u1_3 = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_0_3_u1, <8 x float> %adxv_0_1, <8 x float> %acc_u1_3)
  %dotlo_1_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_0, i1 true, <4 x i32> %bf_lo_1_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %dotlo_1_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_lo_1_1, i1 true, <4 x i32> %bf_lo_1_3, <8 x i32> <i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504, i32 1262485504>, i1 true)
  %doti_1_3_u0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_0, i1 true, <4 x i32> %bf_hi_1_3, <8 x i32> %dotlo_1_3_u0, i1 true)
  %dotf_1_3_u0 = bitcast <8 x i32> %doti_1_3_u0 to <8 x float>
  %sum_1_3_u0 = fsub <8 x float> %dotf_1_3_u0, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_3_u0 = fmul <8 x float> %bdwv_1_3, %sum_1_3_u0
  %acc_u0_3_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_3_u0, <8 x float> %adxv_1_0, <8 x float> %acc0_u0_3)
  %doti_1_3_u1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %af_hi_1_1, i1 true, <4 x i32> %bf_hi_1_3, <8 x i32> %dotlo_1_3_u1, i1 true)
  %dotf_1_3_u1 = bitcast <8 x i32> %doti_1_3_u1 to <8 x float>
  %sum_1_3_u1 = fsub <8 x float> %dotf_1_3_u1, <float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00, float 12582912.000000e+00>
  %dxs_1_3_u1 = fmul <8 x float> %bdwv_1_3, %sum_1_3_u1
  %acc_u1_3_out = call <8 x float> @llvm.fma.v8f32(<8 x float> %dxs_1_3_u1, <8 x float> %adxv_1_1, <8 x float> %acc0_u1_3)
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
  %ewrow = lshr i32 %wave_id, 1
  %ewtok = and i32 %wave_id, 1
  %ewrow32 = shl i32 %ewrow, 5
  %ewtok64 = shl i32 %ewtok, 6
  %erbase = add i32 %row0, %ewrow32
  %etbase = add i32 %col0, %ewtok64
  %sbase = mul i32 %wave_id, 2048
  %sbase_el = mul i32 %wave_id, 512
  %m64 = zext i32 %m to i64
  %n64 = zext i32 %n to i64
  %m_mod4 = and i32 %m, 3
  %m_al = icmp eq i32 %m_mod4, 0
  %sl32 = shl i32 %sub_lane, 5
  %sl32b = shl i32 %sl32, 2
  call void @llvm.amdgcn.s.barrier()
  %tokl = lshr i32 %lane, 1
  %rowhalf = and i32 %lane, 1
  %rowhalf16 = shl i32 %rowhalf, 4
  %wi_0_0_0 = add i32 %sl32b, %sbase
  %wi2_0_0_0 = add i32 %wi_0_0_0, 0
  %wodd_0_0_0 = shl i32 %odd, 2
  %wi3_0_0_0 = add i32 %wi2_0_0_0, %wodd_0_0_0
  %wptr_0_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_0
  %wval_0_0_0 = extractelement <8 x float> %eacc_u0_0, i32 0
  store float %wval_0_0_0, ptr addrspace(3) %wptr_0_0_0, align 4
  %wi_0_1_0 = add i32 %sl32b, %sbase
  %wi2_0_1_0 = add i32 %wi_0_1_0, 64
  %wodd_0_1_0 = shl i32 %odd, 2
  %wi3_0_1_0 = add i32 %wi2_0_1_0, %wodd_0_1_0
  %wptr_0_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_0
  %wval_0_1_0 = extractelement <8 x float> %eacc_u1_0, i32 0
  store float %wval_0_1_0, ptr addrspace(3) %wptr_0_1_0, align 4
  %wi_0_0_1 = add i32 %sl32b, %sbase
  %wi2_0_0_1 = add i32 %wi_0_0_1, 8
  %wodd_0_0_1 = shl i32 %odd, 2
  %wi3_0_0_1 = add i32 %wi2_0_0_1, %wodd_0_0_1
  %wptr_0_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_1
  %wval_0_0_1 = extractelement <8 x float> %eacc_u0_0, i32 1
  store float %wval_0_0_1, ptr addrspace(3) %wptr_0_0_1, align 4
  %wi_0_1_1 = add i32 %sl32b, %sbase
  %wi2_0_1_1 = add i32 %wi_0_1_1, 72
  %wodd_0_1_1 = shl i32 %odd, 2
  %wi3_0_1_1 = add i32 %wi2_0_1_1, %wodd_0_1_1
  %wptr_0_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_1
  %wval_0_1_1 = extractelement <8 x float> %eacc_u1_0, i32 1
  store float %wval_0_1_1, ptr addrspace(3) %wptr_0_1_1, align 4
  %wi_0_0_2 = add i32 %sl32b, %sbase
  %wi2_0_0_2 = add i32 %wi_0_0_2, 16
  %wodd_0_0_2 = shl i32 %odd, 2
  %wi3_0_0_2 = add i32 %wi2_0_0_2, %wodd_0_0_2
  %wptr_0_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_2
  %wval_0_0_2 = extractelement <8 x float> %eacc_u0_0, i32 2
  store float %wval_0_0_2, ptr addrspace(3) %wptr_0_0_2, align 4
  %wi_0_1_2 = add i32 %sl32b, %sbase
  %wi2_0_1_2 = add i32 %wi_0_1_2, 80
  %wodd_0_1_2 = shl i32 %odd, 2
  %wi3_0_1_2 = add i32 %wi2_0_1_2, %wodd_0_1_2
  %wptr_0_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_2
  %wval_0_1_2 = extractelement <8 x float> %eacc_u1_0, i32 2
  store float %wval_0_1_2, ptr addrspace(3) %wptr_0_1_2, align 4
  %wi_0_0_3 = add i32 %sl32b, %sbase
  %wi2_0_0_3 = add i32 %wi_0_0_3, 24
  %wodd_0_0_3 = shl i32 %odd, 2
  %wi3_0_0_3 = add i32 %wi2_0_0_3, %wodd_0_0_3
  %wptr_0_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_3
  %wval_0_0_3 = extractelement <8 x float> %eacc_u0_0, i32 3
  store float %wval_0_0_3, ptr addrspace(3) %wptr_0_0_3, align 4
  %wi_0_1_3 = add i32 %sl32b, %sbase
  %wi2_0_1_3 = add i32 %wi_0_1_3, 88
  %wodd_0_1_3 = shl i32 %odd, 2
  %wi3_0_1_3 = add i32 %wi2_0_1_3, %wodd_0_1_3
  %wptr_0_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_3
  %wval_0_1_3 = extractelement <8 x float> %eacc_u1_0, i32 3
  store float %wval_0_1_3, ptr addrspace(3) %wptr_0_1_3, align 4
  %wi_0_0_4 = add i32 %sl32b, %sbase
  %wi2_0_0_4 = add i32 %wi_0_0_4, 32
  %wodd_0_0_4 = shl i32 %odd, 2
  %wi3_0_0_4 = add i32 %wi2_0_0_4, %wodd_0_0_4
  %wptr_0_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_4
  %wval_0_0_4 = extractelement <8 x float> %eacc_u0_0, i32 4
  store float %wval_0_0_4, ptr addrspace(3) %wptr_0_0_4, align 4
  %wi_0_1_4 = add i32 %sl32b, %sbase
  %wi2_0_1_4 = add i32 %wi_0_1_4, 96
  %wodd_0_1_4 = shl i32 %odd, 2
  %wi3_0_1_4 = add i32 %wi2_0_1_4, %wodd_0_1_4
  %wptr_0_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_4
  %wval_0_1_4 = extractelement <8 x float> %eacc_u1_0, i32 4
  store float %wval_0_1_4, ptr addrspace(3) %wptr_0_1_4, align 4
  %wi_0_0_5 = add i32 %sl32b, %sbase
  %wi2_0_0_5 = add i32 %wi_0_0_5, 40
  %wodd_0_0_5 = shl i32 %odd, 2
  %wi3_0_0_5 = add i32 %wi2_0_0_5, %wodd_0_0_5
  %wptr_0_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_5
  %wval_0_0_5 = extractelement <8 x float> %eacc_u0_0, i32 5
  store float %wval_0_0_5, ptr addrspace(3) %wptr_0_0_5, align 4
  %wi_0_1_5 = add i32 %sl32b, %sbase
  %wi2_0_1_5 = add i32 %wi_0_1_5, 104
  %wodd_0_1_5 = shl i32 %odd, 2
  %wi3_0_1_5 = add i32 %wi2_0_1_5, %wodd_0_1_5
  %wptr_0_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_5
  %wval_0_1_5 = extractelement <8 x float> %eacc_u1_0, i32 5
  store float %wval_0_1_5, ptr addrspace(3) %wptr_0_1_5, align 4
  %wi_0_0_6 = add i32 %sl32b, %sbase
  %wi2_0_0_6 = add i32 %wi_0_0_6, 48
  %wodd_0_0_6 = shl i32 %odd, 2
  %wi3_0_0_6 = add i32 %wi2_0_0_6, %wodd_0_0_6
  %wptr_0_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_6
  %wval_0_0_6 = extractelement <8 x float> %eacc_u0_0, i32 6
  store float %wval_0_0_6, ptr addrspace(3) %wptr_0_0_6, align 4
  %wi_0_1_6 = add i32 %sl32b, %sbase
  %wi2_0_1_6 = add i32 %wi_0_1_6, 112
  %wodd_0_1_6 = shl i32 %odd, 2
  %wi3_0_1_6 = add i32 %wi2_0_1_6, %wodd_0_1_6
  %wptr_0_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_6
  %wval_0_1_6 = extractelement <8 x float> %eacc_u1_0, i32 6
  store float %wval_0_1_6, ptr addrspace(3) %wptr_0_1_6, align 4
  %wi_0_0_7 = add i32 %sl32b, %sbase
  %wi2_0_0_7 = add i32 %wi_0_0_7, 56
  %wodd_0_0_7 = shl i32 %odd, 2
  %wi3_0_0_7 = add i32 %wi2_0_0_7, %wodd_0_0_7
  %wptr_0_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_0_7
  %wval_0_0_7 = extractelement <8 x float> %eacc_u0_0, i32 7
  store float %wval_0_0_7, ptr addrspace(3) %wptr_0_0_7, align 4
  %wi_0_1_7 = add i32 %sl32b, %sbase
  %wi2_0_1_7 = add i32 %wi_0_1_7, 120
  %wodd_0_1_7 = shl i32 %odd, 2
  %wi3_0_1_7 = add i32 %wi2_0_1_7, %wodd_0_1_7
  %wptr_0_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_0_1_7
  %wval_0_1_7 = extractelement <8 x float> %eacc_u1_0, i32 7
  store float %wval_0_1_7, ptr addrspace(3) %wptr_0_1_7, align 4
  call void @llvm.amdgcn.wave.barrier()
  %jt0_j0 = add i32 %etbase, 0
  %tok_j0 = add i32 %jt0_j0, %tokl
  %tokok_j0 = icmp slt i32 %tok_j0, %n
  %rstart_j0 = add i32 %erbase, %rowhalf16
  %rend_j0 = add i32 %rstart_j0, 16
  %rowok_j0 = icmp sle i32 %rend_j0, %m
  %fast_j0 = and i1 %tokok_j0, %rowok_j0
  %fast2_j0 = and i1 %fast_j0, %m_al
  br i1 %fast2_j0, label %epi_fast_j0, label %epi_slow_j0
epi_fast_j0:
  %tok64_j0 = zext i32 %tok_j0 to i64
  %tokrow_j0 = mul i64 %tok64_j0, %m64
  %r64_j0 = zext i32 %rstart_j0 to i64
  %ybase_j0 = add i64 %tokrow_j0, %r64_j0
  %yptr0_j0 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j0
  %tokl32_j0 = mul i32 %tokl, 32
  %rhl_j0 = shl i32 %rowhalf, 4
  %sidx_j0 = add i32 %tokl32_j0, %rhl_j0
  %sidxb_j0 = shl i32 %sidx_j0, 2
  %sptr0i_j0 = add i32 %sbase, %sidxb_j0
  %sb_j0_0 = add i32 %sptr0i_j0, 0
  %sp_j0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_0
  %sv_j0_0 = load <4 x float>, ptr addrspace(3) %sp_j0_0, align 16
  %yp_j0_0 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 0
  store <4 x float> %sv_j0_0, ptr addrspace(1) %yp_j0_0, align 16
  %sb_j0_1 = add i32 %sptr0i_j0, 16
  %sp_j0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_1
  %sv_j0_1 = load <4 x float>, ptr addrspace(3) %sp_j0_1, align 16
  %yp_j0_1 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 4
  store <4 x float> %sv_j0_1, ptr addrspace(1) %yp_j0_1, align 16
  %sb_j0_2 = add i32 %sptr0i_j0, 32
  %sp_j0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_2
  %sv_j0_2 = load <4 x float>, ptr addrspace(3) %sp_j0_2, align 16
  %yp_j0_2 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 8
  store <4 x float> %sv_j0_2, ptr addrspace(1) %yp_j0_2, align 16
  %sb_j0_3 = add i32 %sptr0i_j0, 48
  %sp_j0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j0_3
  %sv_j0_3 = load <4 x float>, ptr addrspace(3) %sp_j0_3, align 16
  %yp_j0_3 = getelementptr float, ptr addrspace(1) %yptr0_j0, i64 12
  store <4 x float> %sv_j0_3, ptr addrspace(1) %yp_j0_3, align 16
  br label %epi_j0_done
epi_slow_j0:
  br i1 %tokok_j0, label %epi_slow_chk_j0, label %epi_j0_done
epi_slow_chk_j0:
  %tok64s_j0 = zext i32 %tok_j0 to i64
  %tokrows_j0 = mul i64 %tok64s_j0, %m64
  %st_t_j0 = mul i32 %tokl, 32
  %st_rh_j0 = shl i32 %rowhalf, 4
  %st_r0_j0 = add i32 %st_t_j0, %st_rh_j0
  %sr_j0_0 = add i32 %rstart_j0, 0
  %srok_j0_0 = icmp slt i32 %sr_j0_0, %m
  br i1 %srok_j0_0, label %epi_st_j0_0, label %epi_sk_j0_0
epi_st_j0_0:
  %st_r1_j0_0 = add i32 %st_r0_j0, 0
  %st_off_j0_0 = add i32 %st_r1_j0_0, %sbase_el
  %st_b_j0_0 = shl i32 %st_off_j0_0, 2
  %st_ptr_j0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_0
  %st_v_j0_0 = load float, ptr addrspace(3) %st_ptr_j0_0, align 4
  %sr64_j0_0 = zext i32 %sr_j0_0 to i64
  %yrow_j0_0 = add i64 %tokrows_j0, %sr64_j0_0
  %yptr_j0_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_0
  store float %st_v_j0_0, ptr addrspace(1) %yptr_j0_0, align 4
  br label %epi_sk_j0_0
epi_sk_j0_0:
  %sr_j0_1 = add i32 %rstart_j0, 1
  %srok_j0_1 = icmp slt i32 %sr_j0_1, %m
  br i1 %srok_j0_1, label %epi_st_j0_1, label %epi_sk_j0_1
epi_st_j0_1:
  %st_r1_j0_1 = add i32 %st_r0_j0, 1
  %st_off_j0_1 = add i32 %st_r1_j0_1, %sbase_el
  %st_b_j0_1 = shl i32 %st_off_j0_1, 2
  %st_ptr_j0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_1
  %st_v_j0_1 = load float, ptr addrspace(3) %st_ptr_j0_1, align 4
  %sr64_j0_1 = zext i32 %sr_j0_1 to i64
  %yrow_j0_1 = add i64 %tokrows_j0, %sr64_j0_1
  %yptr_j0_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_1
  store float %st_v_j0_1, ptr addrspace(1) %yptr_j0_1, align 4
  br label %epi_sk_j0_1
epi_sk_j0_1:
  %sr_j0_2 = add i32 %rstart_j0, 2
  %srok_j0_2 = icmp slt i32 %sr_j0_2, %m
  br i1 %srok_j0_2, label %epi_st_j0_2, label %epi_sk_j0_2
epi_st_j0_2:
  %st_r1_j0_2 = add i32 %st_r0_j0, 2
  %st_off_j0_2 = add i32 %st_r1_j0_2, %sbase_el
  %st_b_j0_2 = shl i32 %st_off_j0_2, 2
  %st_ptr_j0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_2
  %st_v_j0_2 = load float, ptr addrspace(3) %st_ptr_j0_2, align 4
  %sr64_j0_2 = zext i32 %sr_j0_2 to i64
  %yrow_j0_2 = add i64 %tokrows_j0, %sr64_j0_2
  %yptr_j0_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_2
  store float %st_v_j0_2, ptr addrspace(1) %yptr_j0_2, align 4
  br label %epi_sk_j0_2
epi_sk_j0_2:
  %sr_j0_3 = add i32 %rstart_j0, 3
  %srok_j0_3 = icmp slt i32 %sr_j0_3, %m
  br i1 %srok_j0_3, label %epi_st_j0_3, label %epi_sk_j0_3
epi_st_j0_3:
  %st_r1_j0_3 = add i32 %st_r0_j0, 3
  %st_off_j0_3 = add i32 %st_r1_j0_3, %sbase_el
  %st_b_j0_3 = shl i32 %st_off_j0_3, 2
  %st_ptr_j0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_3
  %st_v_j0_3 = load float, ptr addrspace(3) %st_ptr_j0_3, align 4
  %sr64_j0_3 = zext i32 %sr_j0_3 to i64
  %yrow_j0_3 = add i64 %tokrows_j0, %sr64_j0_3
  %yptr_j0_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_3
  store float %st_v_j0_3, ptr addrspace(1) %yptr_j0_3, align 4
  br label %epi_sk_j0_3
epi_sk_j0_3:
  %sr_j0_4 = add i32 %rstart_j0, 4
  %srok_j0_4 = icmp slt i32 %sr_j0_4, %m
  br i1 %srok_j0_4, label %epi_st_j0_4, label %epi_sk_j0_4
epi_st_j0_4:
  %st_r1_j0_4 = add i32 %st_r0_j0, 4
  %st_off_j0_4 = add i32 %st_r1_j0_4, %sbase_el
  %st_b_j0_4 = shl i32 %st_off_j0_4, 2
  %st_ptr_j0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_4
  %st_v_j0_4 = load float, ptr addrspace(3) %st_ptr_j0_4, align 4
  %sr64_j0_4 = zext i32 %sr_j0_4 to i64
  %yrow_j0_4 = add i64 %tokrows_j0, %sr64_j0_4
  %yptr_j0_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_4
  store float %st_v_j0_4, ptr addrspace(1) %yptr_j0_4, align 4
  br label %epi_sk_j0_4
epi_sk_j0_4:
  %sr_j0_5 = add i32 %rstart_j0, 5
  %srok_j0_5 = icmp slt i32 %sr_j0_5, %m
  br i1 %srok_j0_5, label %epi_st_j0_5, label %epi_sk_j0_5
epi_st_j0_5:
  %st_r1_j0_5 = add i32 %st_r0_j0, 5
  %st_off_j0_5 = add i32 %st_r1_j0_5, %sbase_el
  %st_b_j0_5 = shl i32 %st_off_j0_5, 2
  %st_ptr_j0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_5
  %st_v_j0_5 = load float, ptr addrspace(3) %st_ptr_j0_5, align 4
  %sr64_j0_5 = zext i32 %sr_j0_5 to i64
  %yrow_j0_5 = add i64 %tokrows_j0, %sr64_j0_5
  %yptr_j0_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_5
  store float %st_v_j0_5, ptr addrspace(1) %yptr_j0_5, align 4
  br label %epi_sk_j0_5
epi_sk_j0_5:
  %sr_j0_6 = add i32 %rstart_j0, 6
  %srok_j0_6 = icmp slt i32 %sr_j0_6, %m
  br i1 %srok_j0_6, label %epi_st_j0_6, label %epi_sk_j0_6
epi_st_j0_6:
  %st_r1_j0_6 = add i32 %st_r0_j0, 6
  %st_off_j0_6 = add i32 %st_r1_j0_6, %sbase_el
  %st_b_j0_6 = shl i32 %st_off_j0_6, 2
  %st_ptr_j0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_6
  %st_v_j0_6 = load float, ptr addrspace(3) %st_ptr_j0_6, align 4
  %sr64_j0_6 = zext i32 %sr_j0_6 to i64
  %yrow_j0_6 = add i64 %tokrows_j0, %sr64_j0_6
  %yptr_j0_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_6
  store float %st_v_j0_6, ptr addrspace(1) %yptr_j0_6, align 4
  br label %epi_sk_j0_6
epi_sk_j0_6:
  %sr_j0_7 = add i32 %rstart_j0, 7
  %srok_j0_7 = icmp slt i32 %sr_j0_7, %m
  br i1 %srok_j0_7, label %epi_st_j0_7, label %epi_sk_j0_7
epi_st_j0_7:
  %st_r1_j0_7 = add i32 %st_r0_j0, 7
  %st_off_j0_7 = add i32 %st_r1_j0_7, %sbase_el
  %st_b_j0_7 = shl i32 %st_off_j0_7, 2
  %st_ptr_j0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_7
  %st_v_j0_7 = load float, ptr addrspace(3) %st_ptr_j0_7, align 4
  %sr64_j0_7 = zext i32 %sr_j0_7 to i64
  %yrow_j0_7 = add i64 %tokrows_j0, %sr64_j0_7
  %yptr_j0_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_7
  store float %st_v_j0_7, ptr addrspace(1) %yptr_j0_7, align 4
  br label %epi_sk_j0_7
epi_sk_j0_7:
  %sr_j0_8 = add i32 %rstart_j0, 8
  %srok_j0_8 = icmp slt i32 %sr_j0_8, %m
  br i1 %srok_j0_8, label %epi_st_j0_8, label %epi_sk_j0_8
epi_st_j0_8:
  %st_r1_j0_8 = add i32 %st_r0_j0, 8
  %st_off_j0_8 = add i32 %st_r1_j0_8, %sbase_el
  %st_b_j0_8 = shl i32 %st_off_j0_8, 2
  %st_ptr_j0_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_8
  %st_v_j0_8 = load float, ptr addrspace(3) %st_ptr_j0_8, align 4
  %sr64_j0_8 = zext i32 %sr_j0_8 to i64
  %yrow_j0_8 = add i64 %tokrows_j0, %sr64_j0_8
  %yptr_j0_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_8
  store float %st_v_j0_8, ptr addrspace(1) %yptr_j0_8, align 4
  br label %epi_sk_j0_8
epi_sk_j0_8:
  %sr_j0_9 = add i32 %rstart_j0, 9
  %srok_j0_9 = icmp slt i32 %sr_j0_9, %m
  br i1 %srok_j0_9, label %epi_st_j0_9, label %epi_sk_j0_9
epi_st_j0_9:
  %st_r1_j0_9 = add i32 %st_r0_j0, 9
  %st_off_j0_9 = add i32 %st_r1_j0_9, %sbase_el
  %st_b_j0_9 = shl i32 %st_off_j0_9, 2
  %st_ptr_j0_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_9
  %st_v_j0_9 = load float, ptr addrspace(3) %st_ptr_j0_9, align 4
  %sr64_j0_9 = zext i32 %sr_j0_9 to i64
  %yrow_j0_9 = add i64 %tokrows_j0, %sr64_j0_9
  %yptr_j0_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_9
  store float %st_v_j0_9, ptr addrspace(1) %yptr_j0_9, align 4
  br label %epi_sk_j0_9
epi_sk_j0_9:
  %sr_j0_10 = add i32 %rstart_j0, 10
  %srok_j0_10 = icmp slt i32 %sr_j0_10, %m
  br i1 %srok_j0_10, label %epi_st_j0_10, label %epi_sk_j0_10
epi_st_j0_10:
  %st_r1_j0_10 = add i32 %st_r0_j0, 10
  %st_off_j0_10 = add i32 %st_r1_j0_10, %sbase_el
  %st_b_j0_10 = shl i32 %st_off_j0_10, 2
  %st_ptr_j0_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_10
  %st_v_j0_10 = load float, ptr addrspace(3) %st_ptr_j0_10, align 4
  %sr64_j0_10 = zext i32 %sr_j0_10 to i64
  %yrow_j0_10 = add i64 %tokrows_j0, %sr64_j0_10
  %yptr_j0_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_10
  store float %st_v_j0_10, ptr addrspace(1) %yptr_j0_10, align 4
  br label %epi_sk_j0_10
epi_sk_j0_10:
  %sr_j0_11 = add i32 %rstart_j0, 11
  %srok_j0_11 = icmp slt i32 %sr_j0_11, %m
  br i1 %srok_j0_11, label %epi_st_j0_11, label %epi_sk_j0_11
epi_st_j0_11:
  %st_r1_j0_11 = add i32 %st_r0_j0, 11
  %st_off_j0_11 = add i32 %st_r1_j0_11, %sbase_el
  %st_b_j0_11 = shl i32 %st_off_j0_11, 2
  %st_ptr_j0_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_11
  %st_v_j0_11 = load float, ptr addrspace(3) %st_ptr_j0_11, align 4
  %sr64_j0_11 = zext i32 %sr_j0_11 to i64
  %yrow_j0_11 = add i64 %tokrows_j0, %sr64_j0_11
  %yptr_j0_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_11
  store float %st_v_j0_11, ptr addrspace(1) %yptr_j0_11, align 4
  br label %epi_sk_j0_11
epi_sk_j0_11:
  %sr_j0_12 = add i32 %rstart_j0, 12
  %srok_j0_12 = icmp slt i32 %sr_j0_12, %m
  br i1 %srok_j0_12, label %epi_st_j0_12, label %epi_sk_j0_12
epi_st_j0_12:
  %st_r1_j0_12 = add i32 %st_r0_j0, 12
  %st_off_j0_12 = add i32 %st_r1_j0_12, %sbase_el
  %st_b_j0_12 = shl i32 %st_off_j0_12, 2
  %st_ptr_j0_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_12
  %st_v_j0_12 = load float, ptr addrspace(3) %st_ptr_j0_12, align 4
  %sr64_j0_12 = zext i32 %sr_j0_12 to i64
  %yrow_j0_12 = add i64 %tokrows_j0, %sr64_j0_12
  %yptr_j0_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_12
  store float %st_v_j0_12, ptr addrspace(1) %yptr_j0_12, align 4
  br label %epi_sk_j0_12
epi_sk_j0_12:
  %sr_j0_13 = add i32 %rstart_j0, 13
  %srok_j0_13 = icmp slt i32 %sr_j0_13, %m
  br i1 %srok_j0_13, label %epi_st_j0_13, label %epi_sk_j0_13
epi_st_j0_13:
  %st_r1_j0_13 = add i32 %st_r0_j0, 13
  %st_off_j0_13 = add i32 %st_r1_j0_13, %sbase_el
  %st_b_j0_13 = shl i32 %st_off_j0_13, 2
  %st_ptr_j0_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_13
  %st_v_j0_13 = load float, ptr addrspace(3) %st_ptr_j0_13, align 4
  %sr64_j0_13 = zext i32 %sr_j0_13 to i64
  %yrow_j0_13 = add i64 %tokrows_j0, %sr64_j0_13
  %yptr_j0_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_13
  store float %st_v_j0_13, ptr addrspace(1) %yptr_j0_13, align 4
  br label %epi_sk_j0_13
epi_sk_j0_13:
  %sr_j0_14 = add i32 %rstart_j0, 14
  %srok_j0_14 = icmp slt i32 %sr_j0_14, %m
  br i1 %srok_j0_14, label %epi_st_j0_14, label %epi_sk_j0_14
epi_st_j0_14:
  %st_r1_j0_14 = add i32 %st_r0_j0, 14
  %st_off_j0_14 = add i32 %st_r1_j0_14, %sbase_el
  %st_b_j0_14 = shl i32 %st_off_j0_14, 2
  %st_ptr_j0_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_14
  %st_v_j0_14 = load float, ptr addrspace(3) %st_ptr_j0_14, align 4
  %sr64_j0_14 = zext i32 %sr_j0_14 to i64
  %yrow_j0_14 = add i64 %tokrows_j0, %sr64_j0_14
  %yptr_j0_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_14
  store float %st_v_j0_14, ptr addrspace(1) %yptr_j0_14, align 4
  br label %epi_sk_j0_14
epi_sk_j0_14:
  %sr_j0_15 = add i32 %rstart_j0, 15
  %srok_j0_15 = icmp slt i32 %sr_j0_15, %m
  br i1 %srok_j0_15, label %epi_st_j0_15, label %epi_sk_j0_15
epi_st_j0_15:
  %st_r1_j0_15 = add i32 %st_r0_j0, 15
  %st_off_j0_15 = add i32 %st_r1_j0_15, %sbase_el
  %st_b_j0_15 = shl i32 %st_off_j0_15, 2
  %st_ptr_j0_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j0_15
  %st_v_j0_15 = load float, ptr addrspace(3) %st_ptr_j0_15, align 4
  %sr64_j0_15 = zext i32 %sr_j0_15 to i64
  %yrow_j0_15 = add i64 %tokrows_j0, %sr64_j0_15
  %yptr_j0_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j0_15
  store float %st_v_j0_15, ptr addrspace(1) %yptr_j0_15, align 4
  br label %epi_sk_j0_15
epi_sk_j0_15:
  br label %epi_j0_done
epi_j0_done:
  call void @llvm.amdgcn.wave.barrier()
  %wi_1_0_0 = add i32 %sl32b, %sbase
  %wi2_1_0_0 = add i32 %wi_1_0_0, 0
  %wodd_1_0_0 = shl i32 %odd, 2
  %wi3_1_0_0 = add i32 %wi2_1_0_0, %wodd_1_0_0
  %wptr_1_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_0
  %wval_1_0_0 = extractelement <8 x float> %eacc_u0_1, i32 0
  store float %wval_1_0_0, ptr addrspace(3) %wptr_1_0_0, align 4
  %wi_1_1_0 = add i32 %sl32b, %sbase
  %wi2_1_1_0 = add i32 %wi_1_1_0, 64
  %wodd_1_1_0 = shl i32 %odd, 2
  %wi3_1_1_0 = add i32 %wi2_1_1_0, %wodd_1_1_0
  %wptr_1_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_0
  %wval_1_1_0 = extractelement <8 x float> %eacc_u1_1, i32 0
  store float %wval_1_1_0, ptr addrspace(3) %wptr_1_1_0, align 4
  %wi_1_0_1 = add i32 %sl32b, %sbase
  %wi2_1_0_1 = add i32 %wi_1_0_1, 8
  %wodd_1_0_1 = shl i32 %odd, 2
  %wi3_1_0_1 = add i32 %wi2_1_0_1, %wodd_1_0_1
  %wptr_1_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_1
  %wval_1_0_1 = extractelement <8 x float> %eacc_u0_1, i32 1
  store float %wval_1_0_1, ptr addrspace(3) %wptr_1_0_1, align 4
  %wi_1_1_1 = add i32 %sl32b, %sbase
  %wi2_1_1_1 = add i32 %wi_1_1_1, 72
  %wodd_1_1_1 = shl i32 %odd, 2
  %wi3_1_1_1 = add i32 %wi2_1_1_1, %wodd_1_1_1
  %wptr_1_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_1
  %wval_1_1_1 = extractelement <8 x float> %eacc_u1_1, i32 1
  store float %wval_1_1_1, ptr addrspace(3) %wptr_1_1_1, align 4
  %wi_1_0_2 = add i32 %sl32b, %sbase
  %wi2_1_0_2 = add i32 %wi_1_0_2, 16
  %wodd_1_0_2 = shl i32 %odd, 2
  %wi3_1_0_2 = add i32 %wi2_1_0_2, %wodd_1_0_2
  %wptr_1_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_2
  %wval_1_0_2 = extractelement <8 x float> %eacc_u0_1, i32 2
  store float %wval_1_0_2, ptr addrspace(3) %wptr_1_0_2, align 4
  %wi_1_1_2 = add i32 %sl32b, %sbase
  %wi2_1_1_2 = add i32 %wi_1_1_2, 80
  %wodd_1_1_2 = shl i32 %odd, 2
  %wi3_1_1_2 = add i32 %wi2_1_1_2, %wodd_1_1_2
  %wptr_1_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_2
  %wval_1_1_2 = extractelement <8 x float> %eacc_u1_1, i32 2
  store float %wval_1_1_2, ptr addrspace(3) %wptr_1_1_2, align 4
  %wi_1_0_3 = add i32 %sl32b, %sbase
  %wi2_1_0_3 = add i32 %wi_1_0_3, 24
  %wodd_1_0_3 = shl i32 %odd, 2
  %wi3_1_0_3 = add i32 %wi2_1_0_3, %wodd_1_0_3
  %wptr_1_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_3
  %wval_1_0_3 = extractelement <8 x float> %eacc_u0_1, i32 3
  store float %wval_1_0_3, ptr addrspace(3) %wptr_1_0_3, align 4
  %wi_1_1_3 = add i32 %sl32b, %sbase
  %wi2_1_1_3 = add i32 %wi_1_1_3, 88
  %wodd_1_1_3 = shl i32 %odd, 2
  %wi3_1_1_3 = add i32 %wi2_1_1_3, %wodd_1_1_3
  %wptr_1_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_3
  %wval_1_1_3 = extractelement <8 x float> %eacc_u1_1, i32 3
  store float %wval_1_1_3, ptr addrspace(3) %wptr_1_1_3, align 4
  %wi_1_0_4 = add i32 %sl32b, %sbase
  %wi2_1_0_4 = add i32 %wi_1_0_4, 32
  %wodd_1_0_4 = shl i32 %odd, 2
  %wi3_1_0_4 = add i32 %wi2_1_0_4, %wodd_1_0_4
  %wptr_1_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_4
  %wval_1_0_4 = extractelement <8 x float> %eacc_u0_1, i32 4
  store float %wval_1_0_4, ptr addrspace(3) %wptr_1_0_4, align 4
  %wi_1_1_4 = add i32 %sl32b, %sbase
  %wi2_1_1_4 = add i32 %wi_1_1_4, 96
  %wodd_1_1_4 = shl i32 %odd, 2
  %wi3_1_1_4 = add i32 %wi2_1_1_4, %wodd_1_1_4
  %wptr_1_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_4
  %wval_1_1_4 = extractelement <8 x float> %eacc_u1_1, i32 4
  store float %wval_1_1_4, ptr addrspace(3) %wptr_1_1_4, align 4
  %wi_1_0_5 = add i32 %sl32b, %sbase
  %wi2_1_0_5 = add i32 %wi_1_0_5, 40
  %wodd_1_0_5 = shl i32 %odd, 2
  %wi3_1_0_5 = add i32 %wi2_1_0_5, %wodd_1_0_5
  %wptr_1_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_5
  %wval_1_0_5 = extractelement <8 x float> %eacc_u0_1, i32 5
  store float %wval_1_0_5, ptr addrspace(3) %wptr_1_0_5, align 4
  %wi_1_1_5 = add i32 %sl32b, %sbase
  %wi2_1_1_5 = add i32 %wi_1_1_5, 104
  %wodd_1_1_5 = shl i32 %odd, 2
  %wi3_1_1_5 = add i32 %wi2_1_1_5, %wodd_1_1_5
  %wptr_1_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_5
  %wval_1_1_5 = extractelement <8 x float> %eacc_u1_1, i32 5
  store float %wval_1_1_5, ptr addrspace(3) %wptr_1_1_5, align 4
  %wi_1_0_6 = add i32 %sl32b, %sbase
  %wi2_1_0_6 = add i32 %wi_1_0_6, 48
  %wodd_1_0_6 = shl i32 %odd, 2
  %wi3_1_0_6 = add i32 %wi2_1_0_6, %wodd_1_0_6
  %wptr_1_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_6
  %wval_1_0_6 = extractelement <8 x float> %eacc_u0_1, i32 6
  store float %wval_1_0_6, ptr addrspace(3) %wptr_1_0_6, align 4
  %wi_1_1_6 = add i32 %sl32b, %sbase
  %wi2_1_1_6 = add i32 %wi_1_1_6, 112
  %wodd_1_1_6 = shl i32 %odd, 2
  %wi3_1_1_6 = add i32 %wi2_1_1_6, %wodd_1_1_6
  %wptr_1_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_6
  %wval_1_1_6 = extractelement <8 x float> %eacc_u1_1, i32 6
  store float %wval_1_1_6, ptr addrspace(3) %wptr_1_1_6, align 4
  %wi_1_0_7 = add i32 %sl32b, %sbase
  %wi2_1_0_7 = add i32 %wi_1_0_7, 56
  %wodd_1_0_7 = shl i32 %odd, 2
  %wi3_1_0_7 = add i32 %wi2_1_0_7, %wodd_1_0_7
  %wptr_1_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_0_7
  %wval_1_0_7 = extractelement <8 x float> %eacc_u0_1, i32 7
  store float %wval_1_0_7, ptr addrspace(3) %wptr_1_0_7, align 4
  %wi_1_1_7 = add i32 %sl32b, %sbase
  %wi2_1_1_7 = add i32 %wi_1_1_7, 120
  %wodd_1_1_7 = shl i32 %odd, 2
  %wi3_1_1_7 = add i32 %wi2_1_1_7, %wodd_1_1_7
  %wptr_1_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_1_1_7
  %wval_1_1_7 = extractelement <8 x float> %eacc_u1_1, i32 7
  store float %wval_1_1_7, ptr addrspace(3) %wptr_1_1_7, align 4
  call void @llvm.amdgcn.wave.barrier()
  %jt0_j1 = add i32 %etbase, 16
  %tok_j1 = add i32 %jt0_j1, %tokl
  %tokok_j1 = icmp slt i32 %tok_j1, %n
  %rstart_j1 = add i32 %erbase, %rowhalf16
  %rend_j1 = add i32 %rstart_j1, 16
  %rowok_j1 = icmp sle i32 %rend_j1, %m
  %fast_j1 = and i1 %tokok_j1, %rowok_j1
  %fast2_j1 = and i1 %fast_j1, %m_al
  br i1 %fast2_j1, label %epi_fast_j1, label %epi_slow_j1
epi_fast_j1:
  %tok64_j1 = zext i32 %tok_j1 to i64
  %tokrow_j1 = mul i64 %tok64_j1, %m64
  %r64_j1 = zext i32 %rstart_j1 to i64
  %ybase_j1 = add i64 %tokrow_j1, %r64_j1
  %yptr0_j1 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j1
  %tokl32_j1 = mul i32 %tokl, 32
  %rhl_j1 = shl i32 %rowhalf, 4
  %sidx_j1 = add i32 %tokl32_j1, %rhl_j1
  %sidxb_j1 = shl i32 %sidx_j1, 2
  %sptr0i_j1 = add i32 %sbase, %sidxb_j1
  %sb_j1_0 = add i32 %sptr0i_j1, 0
  %sp_j1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_0
  %sv_j1_0 = load <4 x float>, ptr addrspace(3) %sp_j1_0, align 16
  %yp_j1_0 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 0
  store <4 x float> %sv_j1_0, ptr addrspace(1) %yp_j1_0, align 16
  %sb_j1_1 = add i32 %sptr0i_j1, 16
  %sp_j1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_1
  %sv_j1_1 = load <4 x float>, ptr addrspace(3) %sp_j1_1, align 16
  %yp_j1_1 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 4
  store <4 x float> %sv_j1_1, ptr addrspace(1) %yp_j1_1, align 16
  %sb_j1_2 = add i32 %sptr0i_j1, 32
  %sp_j1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_2
  %sv_j1_2 = load <4 x float>, ptr addrspace(3) %sp_j1_2, align 16
  %yp_j1_2 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 8
  store <4 x float> %sv_j1_2, ptr addrspace(1) %yp_j1_2, align 16
  %sb_j1_3 = add i32 %sptr0i_j1, 48
  %sp_j1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j1_3
  %sv_j1_3 = load <4 x float>, ptr addrspace(3) %sp_j1_3, align 16
  %yp_j1_3 = getelementptr float, ptr addrspace(1) %yptr0_j1, i64 12
  store <4 x float> %sv_j1_3, ptr addrspace(1) %yp_j1_3, align 16
  br label %epi_j1_done
epi_slow_j1:
  br i1 %tokok_j1, label %epi_slow_chk_j1, label %epi_j1_done
epi_slow_chk_j1:
  %tok64s_j1 = zext i32 %tok_j1 to i64
  %tokrows_j1 = mul i64 %tok64s_j1, %m64
  %st_t_j1 = mul i32 %tokl, 32
  %st_rh_j1 = shl i32 %rowhalf, 4
  %st_r0_j1 = add i32 %st_t_j1, %st_rh_j1
  %sr_j1_0 = add i32 %rstart_j1, 0
  %srok_j1_0 = icmp slt i32 %sr_j1_0, %m
  br i1 %srok_j1_0, label %epi_st_j1_0, label %epi_sk_j1_0
epi_st_j1_0:
  %st_r1_j1_0 = add i32 %st_r0_j1, 0
  %st_off_j1_0 = add i32 %st_r1_j1_0, %sbase_el
  %st_b_j1_0 = shl i32 %st_off_j1_0, 2
  %st_ptr_j1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_0
  %st_v_j1_0 = load float, ptr addrspace(3) %st_ptr_j1_0, align 4
  %sr64_j1_0 = zext i32 %sr_j1_0 to i64
  %yrow_j1_0 = add i64 %tokrows_j1, %sr64_j1_0
  %yptr_j1_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_0
  store float %st_v_j1_0, ptr addrspace(1) %yptr_j1_0, align 4
  br label %epi_sk_j1_0
epi_sk_j1_0:
  %sr_j1_1 = add i32 %rstart_j1, 1
  %srok_j1_1 = icmp slt i32 %sr_j1_1, %m
  br i1 %srok_j1_1, label %epi_st_j1_1, label %epi_sk_j1_1
epi_st_j1_1:
  %st_r1_j1_1 = add i32 %st_r0_j1, 1
  %st_off_j1_1 = add i32 %st_r1_j1_1, %sbase_el
  %st_b_j1_1 = shl i32 %st_off_j1_1, 2
  %st_ptr_j1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_1
  %st_v_j1_1 = load float, ptr addrspace(3) %st_ptr_j1_1, align 4
  %sr64_j1_1 = zext i32 %sr_j1_1 to i64
  %yrow_j1_1 = add i64 %tokrows_j1, %sr64_j1_1
  %yptr_j1_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_1
  store float %st_v_j1_1, ptr addrspace(1) %yptr_j1_1, align 4
  br label %epi_sk_j1_1
epi_sk_j1_1:
  %sr_j1_2 = add i32 %rstart_j1, 2
  %srok_j1_2 = icmp slt i32 %sr_j1_2, %m
  br i1 %srok_j1_2, label %epi_st_j1_2, label %epi_sk_j1_2
epi_st_j1_2:
  %st_r1_j1_2 = add i32 %st_r0_j1, 2
  %st_off_j1_2 = add i32 %st_r1_j1_2, %sbase_el
  %st_b_j1_2 = shl i32 %st_off_j1_2, 2
  %st_ptr_j1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_2
  %st_v_j1_2 = load float, ptr addrspace(3) %st_ptr_j1_2, align 4
  %sr64_j1_2 = zext i32 %sr_j1_2 to i64
  %yrow_j1_2 = add i64 %tokrows_j1, %sr64_j1_2
  %yptr_j1_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_2
  store float %st_v_j1_2, ptr addrspace(1) %yptr_j1_2, align 4
  br label %epi_sk_j1_2
epi_sk_j1_2:
  %sr_j1_3 = add i32 %rstart_j1, 3
  %srok_j1_3 = icmp slt i32 %sr_j1_3, %m
  br i1 %srok_j1_3, label %epi_st_j1_3, label %epi_sk_j1_3
epi_st_j1_3:
  %st_r1_j1_3 = add i32 %st_r0_j1, 3
  %st_off_j1_3 = add i32 %st_r1_j1_3, %sbase_el
  %st_b_j1_3 = shl i32 %st_off_j1_3, 2
  %st_ptr_j1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_3
  %st_v_j1_3 = load float, ptr addrspace(3) %st_ptr_j1_3, align 4
  %sr64_j1_3 = zext i32 %sr_j1_3 to i64
  %yrow_j1_3 = add i64 %tokrows_j1, %sr64_j1_3
  %yptr_j1_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_3
  store float %st_v_j1_3, ptr addrspace(1) %yptr_j1_3, align 4
  br label %epi_sk_j1_3
epi_sk_j1_3:
  %sr_j1_4 = add i32 %rstart_j1, 4
  %srok_j1_4 = icmp slt i32 %sr_j1_4, %m
  br i1 %srok_j1_4, label %epi_st_j1_4, label %epi_sk_j1_4
epi_st_j1_4:
  %st_r1_j1_4 = add i32 %st_r0_j1, 4
  %st_off_j1_4 = add i32 %st_r1_j1_4, %sbase_el
  %st_b_j1_4 = shl i32 %st_off_j1_4, 2
  %st_ptr_j1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_4
  %st_v_j1_4 = load float, ptr addrspace(3) %st_ptr_j1_4, align 4
  %sr64_j1_4 = zext i32 %sr_j1_4 to i64
  %yrow_j1_4 = add i64 %tokrows_j1, %sr64_j1_4
  %yptr_j1_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_4
  store float %st_v_j1_4, ptr addrspace(1) %yptr_j1_4, align 4
  br label %epi_sk_j1_4
epi_sk_j1_4:
  %sr_j1_5 = add i32 %rstart_j1, 5
  %srok_j1_5 = icmp slt i32 %sr_j1_5, %m
  br i1 %srok_j1_5, label %epi_st_j1_5, label %epi_sk_j1_5
epi_st_j1_5:
  %st_r1_j1_5 = add i32 %st_r0_j1, 5
  %st_off_j1_5 = add i32 %st_r1_j1_5, %sbase_el
  %st_b_j1_5 = shl i32 %st_off_j1_5, 2
  %st_ptr_j1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_5
  %st_v_j1_5 = load float, ptr addrspace(3) %st_ptr_j1_5, align 4
  %sr64_j1_5 = zext i32 %sr_j1_5 to i64
  %yrow_j1_5 = add i64 %tokrows_j1, %sr64_j1_5
  %yptr_j1_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_5
  store float %st_v_j1_5, ptr addrspace(1) %yptr_j1_5, align 4
  br label %epi_sk_j1_5
epi_sk_j1_5:
  %sr_j1_6 = add i32 %rstart_j1, 6
  %srok_j1_6 = icmp slt i32 %sr_j1_6, %m
  br i1 %srok_j1_6, label %epi_st_j1_6, label %epi_sk_j1_6
epi_st_j1_6:
  %st_r1_j1_6 = add i32 %st_r0_j1, 6
  %st_off_j1_6 = add i32 %st_r1_j1_6, %sbase_el
  %st_b_j1_6 = shl i32 %st_off_j1_6, 2
  %st_ptr_j1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_6
  %st_v_j1_6 = load float, ptr addrspace(3) %st_ptr_j1_6, align 4
  %sr64_j1_6 = zext i32 %sr_j1_6 to i64
  %yrow_j1_6 = add i64 %tokrows_j1, %sr64_j1_6
  %yptr_j1_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_6
  store float %st_v_j1_6, ptr addrspace(1) %yptr_j1_6, align 4
  br label %epi_sk_j1_6
epi_sk_j1_6:
  %sr_j1_7 = add i32 %rstart_j1, 7
  %srok_j1_7 = icmp slt i32 %sr_j1_7, %m
  br i1 %srok_j1_7, label %epi_st_j1_7, label %epi_sk_j1_7
epi_st_j1_7:
  %st_r1_j1_7 = add i32 %st_r0_j1, 7
  %st_off_j1_7 = add i32 %st_r1_j1_7, %sbase_el
  %st_b_j1_7 = shl i32 %st_off_j1_7, 2
  %st_ptr_j1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_7
  %st_v_j1_7 = load float, ptr addrspace(3) %st_ptr_j1_7, align 4
  %sr64_j1_7 = zext i32 %sr_j1_7 to i64
  %yrow_j1_7 = add i64 %tokrows_j1, %sr64_j1_7
  %yptr_j1_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_7
  store float %st_v_j1_7, ptr addrspace(1) %yptr_j1_7, align 4
  br label %epi_sk_j1_7
epi_sk_j1_7:
  %sr_j1_8 = add i32 %rstart_j1, 8
  %srok_j1_8 = icmp slt i32 %sr_j1_8, %m
  br i1 %srok_j1_8, label %epi_st_j1_8, label %epi_sk_j1_8
epi_st_j1_8:
  %st_r1_j1_8 = add i32 %st_r0_j1, 8
  %st_off_j1_8 = add i32 %st_r1_j1_8, %sbase_el
  %st_b_j1_8 = shl i32 %st_off_j1_8, 2
  %st_ptr_j1_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_8
  %st_v_j1_8 = load float, ptr addrspace(3) %st_ptr_j1_8, align 4
  %sr64_j1_8 = zext i32 %sr_j1_8 to i64
  %yrow_j1_8 = add i64 %tokrows_j1, %sr64_j1_8
  %yptr_j1_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_8
  store float %st_v_j1_8, ptr addrspace(1) %yptr_j1_8, align 4
  br label %epi_sk_j1_8
epi_sk_j1_8:
  %sr_j1_9 = add i32 %rstart_j1, 9
  %srok_j1_9 = icmp slt i32 %sr_j1_9, %m
  br i1 %srok_j1_9, label %epi_st_j1_9, label %epi_sk_j1_9
epi_st_j1_9:
  %st_r1_j1_9 = add i32 %st_r0_j1, 9
  %st_off_j1_9 = add i32 %st_r1_j1_9, %sbase_el
  %st_b_j1_9 = shl i32 %st_off_j1_9, 2
  %st_ptr_j1_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_9
  %st_v_j1_9 = load float, ptr addrspace(3) %st_ptr_j1_9, align 4
  %sr64_j1_9 = zext i32 %sr_j1_9 to i64
  %yrow_j1_9 = add i64 %tokrows_j1, %sr64_j1_9
  %yptr_j1_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_9
  store float %st_v_j1_9, ptr addrspace(1) %yptr_j1_9, align 4
  br label %epi_sk_j1_9
epi_sk_j1_9:
  %sr_j1_10 = add i32 %rstart_j1, 10
  %srok_j1_10 = icmp slt i32 %sr_j1_10, %m
  br i1 %srok_j1_10, label %epi_st_j1_10, label %epi_sk_j1_10
epi_st_j1_10:
  %st_r1_j1_10 = add i32 %st_r0_j1, 10
  %st_off_j1_10 = add i32 %st_r1_j1_10, %sbase_el
  %st_b_j1_10 = shl i32 %st_off_j1_10, 2
  %st_ptr_j1_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_10
  %st_v_j1_10 = load float, ptr addrspace(3) %st_ptr_j1_10, align 4
  %sr64_j1_10 = zext i32 %sr_j1_10 to i64
  %yrow_j1_10 = add i64 %tokrows_j1, %sr64_j1_10
  %yptr_j1_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_10
  store float %st_v_j1_10, ptr addrspace(1) %yptr_j1_10, align 4
  br label %epi_sk_j1_10
epi_sk_j1_10:
  %sr_j1_11 = add i32 %rstart_j1, 11
  %srok_j1_11 = icmp slt i32 %sr_j1_11, %m
  br i1 %srok_j1_11, label %epi_st_j1_11, label %epi_sk_j1_11
epi_st_j1_11:
  %st_r1_j1_11 = add i32 %st_r0_j1, 11
  %st_off_j1_11 = add i32 %st_r1_j1_11, %sbase_el
  %st_b_j1_11 = shl i32 %st_off_j1_11, 2
  %st_ptr_j1_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_11
  %st_v_j1_11 = load float, ptr addrspace(3) %st_ptr_j1_11, align 4
  %sr64_j1_11 = zext i32 %sr_j1_11 to i64
  %yrow_j1_11 = add i64 %tokrows_j1, %sr64_j1_11
  %yptr_j1_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_11
  store float %st_v_j1_11, ptr addrspace(1) %yptr_j1_11, align 4
  br label %epi_sk_j1_11
epi_sk_j1_11:
  %sr_j1_12 = add i32 %rstart_j1, 12
  %srok_j1_12 = icmp slt i32 %sr_j1_12, %m
  br i1 %srok_j1_12, label %epi_st_j1_12, label %epi_sk_j1_12
epi_st_j1_12:
  %st_r1_j1_12 = add i32 %st_r0_j1, 12
  %st_off_j1_12 = add i32 %st_r1_j1_12, %sbase_el
  %st_b_j1_12 = shl i32 %st_off_j1_12, 2
  %st_ptr_j1_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_12
  %st_v_j1_12 = load float, ptr addrspace(3) %st_ptr_j1_12, align 4
  %sr64_j1_12 = zext i32 %sr_j1_12 to i64
  %yrow_j1_12 = add i64 %tokrows_j1, %sr64_j1_12
  %yptr_j1_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_12
  store float %st_v_j1_12, ptr addrspace(1) %yptr_j1_12, align 4
  br label %epi_sk_j1_12
epi_sk_j1_12:
  %sr_j1_13 = add i32 %rstart_j1, 13
  %srok_j1_13 = icmp slt i32 %sr_j1_13, %m
  br i1 %srok_j1_13, label %epi_st_j1_13, label %epi_sk_j1_13
epi_st_j1_13:
  %st_r1_j1_13 = add i32 %st_r0_j1, 13
  %st_off_j1_13 = add i32 %st_r1_j1_13, %sbase_el
  %st_b_j1_13 = shl i32 %st_off_j1_13, 2
  %st_ptr_j1_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_13
  %st_v_j1_13 = load float, ptr addrspace(3) %st_ptr_j1_13, align 4
  %sr64_j1_13 = zext i32 %sr_j1_13 to i64
  %yrow_j1_13 = add i64 %tokrows_j1, %sr64_j1_13
  %yptr_j1_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_13
  store float %st_v_j1_13, ptr addrspace(1) %yptr_j1_13, align 4
  br label %epi_sk_j1_13
epi_sk_j1_13:
  %sr_j1_14 = add i32 %rstart_j1, 14
  %srok_j1_14 = icmp slt i32 %sr_j1_14, %m
  br i1 %srok_j1_14, label %epi_st_j1_14, label %epi_sk_j1_14
epi_st_j1_14:
  %st_r1_j1_14 = add i32 %st_r0_j1, 14
  %st_off_j1_14 = add i32 %st_r1_j1_14, %sbase_el
  %st_b_j1_14 = shl i32 %st_off_j1_14, 2
  %st_ptr_j1_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_14
  %st_v_j1_14 = load float, ptr addrspace(3) %st_ptr_j1_14, align 4
  %sr64_j1_14 = zext i32 %sr_j1_14 to i64
  %yrow_j1_14 = add i64 %tokrows_j1, %sr64_j1_14
  %yptr_j1_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_14
  store float %st_v_j1_14, ptr addrspace(1) %yptr_j1_14, align 4
  br label %epi_sk_j1_14
epi_sk_j1_14:
  %sr_j1_15 = add i32 %rstart_j1, 15
  %srok_j1_15 = icmp slt i32 %sr_j1_15, %m
  br i1 %srok_j1_15, label %epi_st_j1_15, label %epi_sk_j1_15
epi_st_j1_15:
  %st_r1_j1_15 = add i32 %st_r0_j1, 15
  %st_off_j1_15 = add i32 %st_r1_j1_15, %sbase_el
  %st_b_j1_15 = shl i32 %st_off_j1_15, 2
  %st_ptr_j1_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j1_15
  %st_v_j1_15 = load float, ptr addrspace(3) %st_ptr_j1_15, align 4
  %sr64_j1_15 = zext i32 %sr_j1_15 to i64
  %yrow_j1_15 = add i64 %tokrows_j1, %sr64_j1_15
  %yptr_j1_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j1_15
  store float %st_v_j1_15, ptr addrspace(1) %yptr_j1_15, align 4
  br label %epi_sk_j1_15
epi_sk_j1_15:
  br label %epi_j1_done
epi_j1_done:
  call void @llvm.amdgcn.wave.barrier()
  %wi_2_0_0 = add i32 %sl32b, %sbase
  %wi2_2_0_0 = add i32 %wi_2_0_0, 0
  %wodd_2_0_0 = shl i32 %odd, 2
  %wi3_2_0_0 = add i32 %wi2_2_0_0, %wodd_2_0_0
  %wptr_2_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_0
  %wval_2_0_0 = extractelement <8 x float> %eacc_u0_2, i32 0
  store float %wval_2_0_0, ptr addrspace(3) %wptr_2_0_0, align 4
  %wi_2_1_0 = add i32 %sl32b, %sbase
  %wi2_2_1_0 = add i32 %wi_2_1_0, 64
  %wodd_2_1_0 = shl i32 %odd, 2
  %wi3_2_1_0 = add i32 %wi2_2_1_0, %wodd_2_1_0
  %wptr_2_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_0
  %wval_2_1_0 = extractelement <8 x float> %eacc_u1_2, i32 0
  store float %wval_2_1_0, ptr addrspace(3) %wptr_2_1_0, align 4
  %wi_2_0_1 = add i32 %sl32b, %sbase
  %wi2_2_0_1 = add i32 %wi_2_0_1, 8
  %wodd_2_0_1 = shl i32 %odd, 2
  %wi3_2_0_1 = add i32 %wi2_2_0_1, %wodd_2_0_1
  %wptr_2_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_1
  %wval_2_0_1 = extractelement <8 x float> %eacc_u0_2, i32 1
  store float %wval_2_0_1, ptr addrspace(3) %wptr_2_0_1, align 4
  %wi_2_1_1 = add i32 %sl32b, %sbase
  %wi2_2_1_1 = add i32 %wi_2_1_1, 72
  %wodd_2_1_1 = shl i32 %odd, 2
  %wi3_2_1_1 = add i32 %wi2_2_1_1, %wodd_2_1_1
  %wptr_2_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_1
  %wval_2_1_1 = extractelement <8 x float> %eacc_u1_2, i32 1
  store float %wval_2_1_1, ptr addrspace(3) %wptr_2_1_1, align 4
  %wi_2_0_2 = add i32 %sl32b, %sbase
  %wi2_2_0_2 = add i32 %wi_2_0_2, 16
  %wodd_2_0_2 = shl i32 %odd, 2
  %wi3_2_0_2 = add i32 %wi2_2_0_2, %wodd_2_0_2
  %wptr_2_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_2
  %wval_2_0_2 = extractelement <8 x float> %eacc_u0_2, i32 2
  store float %wval_2_0_2, ptr addrspace(3) %wptr_2_0_2, align 4
  %wi_2_1_2 = add i32 %sl32b, %sbase
  %wi2_2_1_2 = add i32 %wi_2_1_2, 80
  %wodd_2_1_2 = shl i32 %odd, 2
  %wi3_2_1_2 = add i32 %wi2_2_1_2, %wodd_2_1_2
  %wptr_2_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_2
  %wval_2_1_2 = extractelement <8 x float> %eacc_u1_2, i32 2
  store float %wval_2_1_2, ptr addrspace(3) %wptr_2_1_2, align 4
  %wi_2_0_3 = add i32 %sl32b, %sbase
  %wi2_2_0_3 = add i32 %wi_2_0_3, 24
  %wodd_2_0_3 = shl i32 %odd, 2
  %wi3_2_0_3 = add i32 %wi2_2_0_3, %wodd_2_0_3
  %wptr_2_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_3
  %wval_2_0_3 = extractelement <8 x float> %eacc_u0_2, i32 3
  store float %wval_2_0_3, ptr addrspace(3) %wptr_2_0_3, align 4
  %wi_2_1_3 = add i32 %sl32b, %sbase
  %wi2_2_1_3 = add i32 %wi_2_1_3, 88
  %wodd_2_1_3 = shl i32 %odd, 2
  %wi3_2_1_3 = add i32 %wi2_2_1_3, %wodd_2_1_3
  %wptr_2_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_3
  %wval_2_1_3 = extractelement <8 x float> %eacc_u1_2, i32 3
  store float %wval_2_1_3, ptr addrspace(3) %wptr_2_1_3, align 4
  %wi_2_0_4 = add i32 %sl32b, %sbase
  %wi2_2_0_4 = add i32 %wi_2_0_4, 32
  %wodd_2_0_4 = shl i32 %odd, 2
  %wi3_2_0_4 = add i32 %wi2_2_0_4, %wodd_2_0_4
  %wptr_2_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_4
  %wval_2_0_4 = extractelement <8 x float> %eacc_u0_2, i32 4
  store float %wval_2_0_4, ptr addrspace(3) %wptr_2_0_4, align 4
  %wi_2_1_4 = add i32 %sl32b, %sbase
  %wi2_2_1_4 = add i32 %wi_2_1_4, 96
  %wodd_2_1_4 = shl i32 %odd, 2
  %wi3_2_1_4 = add i32 %wi2_2_1_4, %wodd_2_1_4
  %wptr_2_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_4
  %wval_2_1_4 = extractelement <8 x float> %eacc_u1_2, i32 4
  store float %wval_2_1_4, ptr addrspace(3) %wptr_2_1_4, align 4
  %wi_2_0_5 = add i32 %sl32b, %sbase
  %wi2_2_0_5 = add i32 %wi_2_0_5, 40
  %wodd_2_0_5 = shl i32 %odd, 2
  %wi3_2_0_5 = add i32 %wi2_2_0_5, %wodd_2_0_5
  %wptr_2_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_5
  %wval_2_0_5 = extractelement <8 x float> %eacc_u0_2, i32 5
  store float %wval_2_0_5, ptr addrspace(3) %wptr_2_0_5, align 4
  %wi_2_1_5 = add i32 %sl32b, %sbase
  %wi2_2_1_5 = add i32 %wi_2_1_5, 104
  %wodd_2_1_5 = shl i32 %odd, 2
  %wi3_2_1_5 = add i32 %wi2_2_1_5, %wodd_2_1_5
  %wptr_2_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_5
  %wval_2_1_5 = extractelement <8 x float> %eacc_u1_2, i32 5
  store float %wval_2_1_5, ptr addrspace(3) %wptr_2_1_5, align 4
  %wi_2_0_6 = add i32 %sl32b, %sbase
  %wi2_2_0_6 = add i32 %wi_2_0_6, 48
  %wodd_2_0_6 = shl i32 %odd, 2
  %wi3_2_0_6 = add i32 %wi2_2_0_6, %wodd_2_0_6
  %wptr_2_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_6
  %wval_2_0_6 = extractelement <8 x float> %eacc_u0_2, i32 6
  store float %wval_2_0_6, ptr addrspace(3) %wptr_2_0_6, align 4
  %wi_2_1_6 = add i32 %sl32b, %sbase
  %wi2_2_1_6 = add i32 %wi_2_1_6, 112
  %wodd_2_1_6 = shl i32 %odd, 2
  %wi3_2_1_6 = add i32 %wi2_2_1_6, %wodd_2_1_6
  %wptr_2_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_6
  %wval_2_1_6 = extractelement <8 x float> %eacc_u1_2, i32 6
  store float %wval_2_1_6, ptr addrspace(3) %wptr_2_1_6, align 4
  %wi_2_0_7 = add i32 %sl32b, %sbase
  %wi2_2_0_7 = add i32 %wi_2_0_7, 56
  %wodd_2_0_7 = shl i32 %odd, 2
  %wi3_2_0_7 = add i32 %wi2_2_0_7, %wodd_2_0_7
  %wptr_2_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_0_7
  %wval_2_0_7 = extractelement <8 x float> %eacc_u0_2, i32 7
  store float %wval_2_0_7, ptr addrspace(3) %wptr_2_0_7, align 4
  %wi_2_1_7 = add i32 %sl32b, %sbase
  %wi2_2_1_7 = add i32 %wi_2_1_7, 120
  %wodd_2_1_7 = shl i32 %odd, 2
  %wi3_2_1_7 = add i32 %wi2_2_1_7, %wodd_2_1_7
  %wptr_2_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_2_1_7
  %wval_2_1_7 = extractelement <8 x float> %eacc_u1_2, i32 7
  store float %wval_2_1_7, ptr addrspace(3) %wptr_2_1_7, align 4
  call void @llvm.amdgcn.wave.barrier()
  %jt0_j2 = add i32 %etbase, 32
  %tok_j2 = add i32 %jt0_j2, %tokl
  %tokok_j2 = icmp slt i32 %tok_j2, %n
  %rstart_j2 = add i32 %erbase, %rowhalf16
  %rend_j2 = add i32 %rstart_j2, 16
  %rowok_j2 = icmp sle i32 %rend_j2, %m
  %fast_j2 = and i1 %tokok_j2, %rowok_j2
  %fast2_j2 = and i1 %fast_j2, %m_al
  br i1 %fast2_j2, label %epi_fast_j2, label %epi_slow_j2
epi_fast_j2:
  %tok64_j2 = zext i32 %tok_j2 to i64
  %tokrow_j2 = mul i64 %tok64_j2, %m64
  %r64_j2 = zext i32 %rstart_j2 to i64
  %ybase_j2 = add i64 %tokrow_j2, %r64_j2
  %yptr0_j2 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j2
  %tokl32_j2 = mul i32 %tokl, 32
  %rhl_j2 = shl i32 %rowhalf, 4
  %sidx_j2 = add i32 %tokl32_j2, %rhl_j2
  %sidxb_j2 = shl i32 %sidx_j2, 2
  %sptr0i_j2 = add i32 %sbase, %sidxb_j2
  %sb_j2_0 = add i32 %sptr0i_j2, 0
  %sp_j2_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_0
  %sv_j2_0 = load <4 x float>, ptr addrspace(3) %sp_j2_0, align 16
  %yp_j2_0 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 0
  store <4 x float> %sv_j2_0, ptr addrspace(1) %yp_j2_0, align 16
  %sb_j2_1 = add i32 %sptr0i_j2, 16
  %sp_j2_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_1
  %sv_j2_1 = load <4 x float>, ptr addrspace(3) %sp_j2_1, align 16
  %yp_j2_1 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 4
  store <4 x float> %sv_j2_1, ptr addrspace(1) %yp_j2_1, align 16
  %sb_j2_2 = add i32 %sptr0i_j2, 32
  %sp_j2_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_2
  %sv_j2_2 = load <4 x float>, ptr addrspace(3) %sp_j2_2, align 16
  %yp_j2_2 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 8
  store <4 x float> %sv_j2_2, ptr addrspace(1) %yp_j2_2, align 16
  %sb_j2_3 = add i32 %sptr0i_j2, 48
  %sp_j2_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j2_3
  %sv_j2_3 = load <4 x float>, ptr addrspace(3) %sp_j2_3, align 16
  %yp_j2_3 = getelementptr float, ptr addrspace(1) %yptr0_j2, i64 12
  store <4 x float> %sv_j2_3, ptr addrspace(1) %yp_j2_3, align 16
  br label %epi_j2_done
epi_slow_j2:
  br i1 %tokok_j2, label %epi_slow_chk_j2, label %epi_j2_done
epi_slow_chk_j2:
  %tok64s_j2 = zext i32 %tok_j2 to i64
  %tokrows_j2 = mul i64 %tok64s_j2, %m64
  %st_t_j2 = mul i32 %tokl, 32
  %st_rh_j2 = shl i32 %rowhalf, 4
  %st_r0_j2 = add i32 %st_t_j2, %st_rh_j2
  %sr_j2_0 = add i32 %rstart_j2, 0
  %srok_j2_0 = icmp slt i32 %sr_j2_0, %m
  br i1 %srok_j2_0, label %epi_st_j2_0, label %epi_sk_j2_0
epi_st_j2_0:
  %st_r1_j2_0 = add i32 %st_r0_j2, 0
  %st_off_j2_0 = add i32 %st_r1_j2_0, %sbase_el
  %st_b_j2_0 = shl i32 %st_off_j2_0, 2
  %st_ptr_j2_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_0
  %st_v_j2_0 = load float, ptr addrspace(3) %st_ptr_j2_0, align 4
  %sr64_j2_0 = zext i32 %sr_j2_0 to i64
  %yrow_j2_0 = add i64 %tokrows_j2, %sr64_j2_0
  %yptr_j2_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_0
  store float %st_v_j2_0, ptr addrspace(1) %yptr_j2_0, align 4
  br label %epi_sk_j2_0
epi_sk_j2_0:
  %sr_j2_1 = add i32 %rstart_j2, 1
  %srok_j2_1 = icmp slt i32 %sr_j2_1, %m
  br i1 %srok_j2_1, label %epi_st_j2_1, label %epi_sk_j2_1
epi_st_j2_1:
  %st_r1_j2_1 = add i32 %st_r0_j2, 1
  %st_off_j2_1 = add i32 %st_r1_j2_1, %sbase_el
  %st_b_j2_1 = shl i32 %st_off_j2_1, 2
  %st_ptr_j2_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_1
  %st_v_j2_1 = load float, ptr addrspace(3) %st_ptr_j2_1, align 4
  %sr64_j2_1 = zext i32 %sr_j2_1 to i64
  %yrow_j2_1 = add i64 %tokrows_j2, %sr64_j2_1
  %yptr_j2_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_1
  store float %st_v_j2_1, ptr addrspace(1) %yptr_j2_1, align 4
  br label %epi_sk_j2_1
epi_sk_j2_1:
  %sr_j2_2 = add i32 %rstart_j2, 2
  %srok_j2_2 = icmp slt i32 %sr_j2_2, %m
  br i1 %srok_j2_2, label %epi_st_j2_2, label %epi_sk_j2_2
epi_st_j2_2:
  %st_r1_j2_2 = add i32 %st_r0_j2, 2
  %st_off_j2_2 = add i32 %st_r1_j2_2, %sbase_el
  %st_b_j2_2 = shl i32 %st_off_j2_2, 2
  %st_ptr_j2_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_2
  %st_v_j2_2 = load float, ptr addrspace(3) %st_ptr_j2_2, align 4
  %sr64_j2_2 = zext i32 %sr_j2_2 to i64
  %yrow_j2_2 = add i64 %tokrows_j2, %sr64_j2_2
  %yptr_j2_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_2
  store float %st_v_j2_2, ptr addrspace(1) %yptr_j2_2, align 4
  br label %epi_sk_j2_2
epi_sk_j2_2:
  %sr_j2_3 = add i32 %rstart_j2, 3
  %srok_j2_3 = icmp slt i32 %sr_j2_3, %m
  br i1 %srok_j2_3, label %epi_st_j2_3, label %epi_sk_j2_3
epi_st_j2_3:
  %st_r1_j2_3 = add i32 %st_r0_j2, 3
  %st_off_j2_3 = add i32 %st_r1_j2_3, %sbase_el
  %st_b_j2_3 = shl i32 %st_off_j2_3, 2
  %st_ptr_j2_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_3
  %st_v_j2_3 = load float, ptr addrspace(3) %st_ptr_j2_3, align 4
  %sr64_j2_3 = zext i32 %sr_j2_3 to i64
  %yrow_j2_3 = add i64 %tokrows_j2, %sr64_j2_3
  %yptr_j2_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_3
  store float %st_v_j2_3, ptr addrspace(1) %yptr_j2_3, align 4
  br label %epi_sk_j2_3
epi_sk_j2_3:
  %sr_j2_4 = add i32 %rstart_j2, 4
  %srok_j2_4 = icmp slt i32 %sr_j2_4, %m
  br i1 %srok_j2_4, label %epi_st_j2_4, label %epi_sk_j2_4
epi_st_j2_4:
  %st_r1_j2_4 = add i32 %st_r0_j2, 4
  %st_off_j2_4 = add i32 %st_r1_j2_4, %sbase_el
  %st_b_j2_4 = shl i32 %st_off_j2_4, 2
  %st_ptr_j2_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_4
  %st_v_j2_4 = load float, ptr addrspace(3) %st_ptr_j2_4, align 4
  %sr64_j2_4 = zext i32 %sr_j2_4 to i64
  %yrow_j2_4 = add i64 %tokrows_j2, %sr64_j2_4
  %yptr_j2_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_4
  store float %st_v_j2_4, ptr addrspace(1) %yptr_j2_4, align 4
  br label %epi_sk_j2_4
epi_sk_j2_4:
  %sr_j2_5 = add i32 %rstart_j2, 5
  %srok_j2_5 = icmp slt i32 %sr_j2_5, %m
  br i1 %srok_j2_5, label %epi_st_j2_5, label %epi_sk_j2_5
epi_st_j2_5:
  %st_r1_j2_5 = add i32 %st_r0_j2, 5
  %st_off_j2_5 = add i32 %st_r1_j2_5, %sbase_el
  %st_b_j2_5 = shl i32 %st_off_j2_5, 2
  %st_ptr_j2_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_5
  %st_v_j2_5 = load float, ptr addrspace(3) %st_ptr_j2_5, align 4
  %sr64_j2_5 = zext i32 %sr_j2_5 to i64
  %yrow_j2_5 = add i64 %tokrows_j2, %sr64_j2_5
  %yptr_j2_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_5
  store float %st_v_j2_5, ptr addrspace(1) %yptr_j2_5, align 4
  br label %epi_sk_j2_5
epi_sk_j2_5:
  %sr_j2_6 = add i32 %rstart_j2, 6
  %srok_j2_6 = icmp slt i32 %sr_j2_6, %m
  br i1 %srok_j2_6, label %epi_st_j2_6, label %epi_sk_j2_6
epi_st_j2_6:
  %st_r1_j2_6 = add i32 %st_r0_j2, 6
  %st_off_j2_6 = add i32 %st_r1_j2_6, %sbase_el
  %st_b_j2_6 = shl i32 %st_off_j2_6, 2
  %st_ptr_j2_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_6
  %st_v_j2_6 = load float, ptr addrspace(3) %st_ptr_j2_6, align 4
  %sr64_j2_6 = zext i32 %sr_j2_6 to i64
  %yrow_j2_6 = add i64 %tokrows_j2, %sr64_j2_6
  %yptr_j2_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_6
  store float %st_v_j2_6, ptr addrspace(1) %yptr_j2_6, align 4
  br label %epi_sk_j2_6
epi_sk_j2_6:
  %sr_j2_7 = add i32 %rstart_j2, 7
  %srok_j2_7 = icmp slt i32 %sr_j2_7, %m
  br i1 %srok_j2_7, label %epi_st_j2_7, label %epi_sk_j2_7
epi_st_j2_7:
  %st_r1_j2_7 = add i32 %st_r0_j2, 7
  %st_off_j2_7 = add i32 %st_r1_j2_7, %sbase_el
  %st_b_j2_7 = shl i32 %st_off_j2_7, 2
  %st_ptr_j2_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_7
  %st_v_j2_7 = load float, ptr addrspace(3) %st_ptr_j2_7, align 4
  %sr64_j2_7 = zext i32 %sr_j2_7 to i64
  %yrow_j2_7 = add i64 %tokrows_j2, %sr64_j2_7
  %yptr_j2_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_7
  store float %st_v_j2_7, ptr addrspace(1) %yptr_j2_7, align 4
  br label %epi_sk_j2_7
epi_sk_j2_7:
  %sr_j2_8 = add i32 %rstart_j2, 8
  %srok_j2_8 = icmp slt i32 %sr_j2_8, %m
  br i1 %srok_j2_8, label %epi_st_j2_8, label %epi_sk_j2_8
epi_st_j2_8:
  %st_r1_j2_8 = add i32 %st_r0_j2, 8
  %st_off_j2_8 = add i32 %st_r1_j2_8, %sbase_el
  %st_b_j2_8 = shl i32 %st_off_j2_8, 2
  %st_ptr_j2_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_8
  %st_v_j2_8 = load float, ptr addrspace(3) %st_ptr_j2_8, align 4
  %sr64_j2_8 = zext i32 %sr_j2_8 to i64
  %yrow_j2_8 = add i64 %tokrows_j2, %sr64_j2_8
  %yptr_j2_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_8
  store float %st_v_j2_8, ptr addrspace(1) %yptr_j2_8, align 4
  br label %epi_sk_j2_8
epi_sk_j2_8:
  %sr_j2_9 = add i32 %rstart_j2, 9
  %srok_j2_9 = icmp slt i32 %sr_j2_9, %m
  br i1 %srok_j2_9, label %epi_st_j2_9, label %epi_sk_j2_9
epi_st_j2_9:
  %st_r1_j2_9 = add i32 %st_r0_j2, 9
  %st_off_j2_9 = add i32 %st_r1_j2_9, %sbase_el
  %st_b_j2_9 = shl i32 %st_off_j2_9, 2
  %st_ptr_j2_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_9
  %st_v_j2_9 = load float, ptr addrspace(3) %st_ptr_j2_9, align 4
  %sr64_j2_9 = zext i32 %sr_j2_9 to i64
  %yrow_j2_9 = add i64 %tokrows_j2, %sr64_j2_9
  %yptr_j2_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_9
  store float %st_v_j2_9, ptr addrspace(1) %yptr_j2_9, align 4
  br label %epi_sk_j2_9
epi_sk_j2_9:
  %sr_j2_10 = add i32 %rstart_j2, 10
  %srok_j2_10 = icmp slt i32 %sr_j2_10, %m
  br i1 %srok_j2_10, label %epi_st_j2_10, label %epi_sk_j2_10
epi_st_j2_10:
  %st_r1_j2_10 = add i32 %st_r0_j2, 10
  %st_off_j2_10 = add i32 %st_r1_j2_10, %sbase_el
  %st_b_j2_10 = shl i32 %st_off_j2_10, 2
  %st_ptr_j2_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_10
  %st_v_j2_10 = load float, ptr addrspace(3) %st_ptr_j2_10, align 4
  %sr64_j2_10 = zext i32 %sr_j2_10 to i64
  %yrow_j2_10 = add i64 %tokrows_j2, %sr64_j2_10
  %yptr_j2_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_10
  store float %st_v_j2_10, ptr addrspace(1) %yptr_j2_10, align 4
  br label %epi_sk_j2_10
epi_sk_j2_10:
  %sr_j2_11 = add i32 %rstart_j2, 11
  %srok_j2_11 = icmp slt i32 %sr_j2_11, %m
  br i1 %srok_j2_11, label %epi_st_j2_11, label %epi_sk_j2_11
epi_st_j2_11:
  %st_r1_j2_11 = add i32 %st_r0_j2, 11
  %st_off_j2_11 = add i32 %st_r1_j2_11, %sbase_el
  %st_b_j2_11 = shl i32 %st_off_j2_11, 2
  %st_ptr_j2_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_11
  %st_v_j2_11 = load float, ptr addrspace(3) %st_ptr_j2_11, align 4
  %sr64_j2_11 = zext i32 %sr_j2_11 to i64
  %yrow_j2_11 = add i64 %tokrows_j2, %sr64_j2_11
  %yptr_j2_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_11
  store float %st_v_j2_11, ptr addrspace(1) %yptr_j2_11, align 4
  br label %epi_sk_j2_11
epi_sk_j2_11:
  %sr_j2_12 = add i32 %rstart_j2, 12
  %srok_j2_12 = icmp slt i32 %sr_j2_12, %m
  br i1 %srok_j2_12, label %epi_st_j2_12, label %epi_sk_j2_12
epi_st_j2_12:
  %st_r1_j2_12 = add i32 %st_r0_j2, 12
  %st_off_j2_12 = add i32 %st_r1_j2_12, %sbase_el
  %st_b_j2_12 = shl i32 %st_off_j2_12, 2
  %st_ptr_j2_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_12
  %st_v_j2_12 = load float, ptr addrspace(3) %st_ptr_j2_12, align 4
  %sr64_j2_12 = zext i32 %sr_j2_12 to i64
  %yrow_j2_12 = add i64 %tokrows_j2, %sr64_j2_12
  %yptr_j2_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_12
  store float %st_v_j2_12, ptr addrspace(1) %yptr_j2_12, align 4
  br label %epi_sk_j2_12
epi_sk_j2_12:
  %sr_j2_13 = add i32 %rstart_j2, 13
  %srok_j2_13 = icmp slt i32 %sr_j2_13, %m
  br i1 %srok_j2_13, label %epi_st_j2_13, label %epi_sk_j2_13
epi_st_j2_13:
  %st_r1_j2_13 = add i32 %st_r0_j2, 13
  %st_off_j2_13 = add i32 %st_r1_j2_13, %sbase_el
  %st_b_j2_13 = shl i32 %st_off_j2_13, 2
  %st_ptr_j2_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_13
  %st_v_j2_13 = load float, ptr addrspace(3) %st_ptr_j2_13, align 4
  %sr64_j2_13 = zext i32 %sr_j2_13 to i64
  %yrow_j2_13 = add i64 %tokrows_j2, %sr64_j2_13
  %yptr_j2_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_13
  store float %st_v_j2_13, ptr addrspace(1) %yptr_j2_13, align 4
  br label %epi_sk_j2_13
epi_sk_j2_13:
  %sr_j2_14 = add i32 %rstart_j2, 14
  %srok_j2_14 = icmp slt i32 %sr_j2_14, %m
  br i1 %srok_j2_14, label %epi_st_j2_14, label %epi_sk_j2_14
epi_st_j2_14:
  %st_r1_j2_14 = add i32 %st_r0_j2, 14
  %st_off_j2_14 = add i32 %st_r1_j2_14, %sbase_el
  %st_b_j2_14 = shl i32 %st_off_j2_14, 2
  %st_ptr_j2_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_14
  %st_v_j2_14 = load float, ptr addrspace(3) %st_ptr_j2_14, align 4
  %sr64_j2_14 = zext i32 %sr_j2_14 to i64
  %yrow_j2_14 = add i64 %tokrows_j2, %sr64_j2_14
  %yptr_j2_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_14
  store float %st_v_j2_14, ptr addrspace(1) %yptr_j2_14, align 4
  br label %epi_sk_j2_14
epi_sk_j2_14:
  %sr_j2_15 = add i32 %rstart_j2, 15
  %srok_j2_15 = icmp slt i32 %sr_j2_15, %m
  br i1 %srok_j2_15, label %epi_st_j2_15, label %epi_sk_j2_15
epi_st_j2_15:
  %st_r1_j2_15 = add i32 %st_r0_j2, 15
  %st_off_j2_15 = add i32 %st_r1_j2_15, %sbase_el
  %st_b_j2_15 = shl i32 %st_off_j2_15, 2
  %st_ptr_j2_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j2_15
  %st_v_j2_15 = load float, ptr addrspace(3) %st_ptr_j2_15, align 4
  %sr64_j2_15 = zext i32 %sr_j2_15 to i64
  %yrow_j2_15 = add i64 %tokrows_j2, %sr64_j2_15
  %yptr_j2_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j2_15
  store float %st_v_j2_15, ptr addrspace(1) %yptr_j2_15, align 4
  br label %epi_sk_j2_15
epi_sk_j2_15:
  br label %epi_j2_done
epi_j2_done:
  call void @llvm.amdgcn.wave.barrier()
  %wi_3_0_0 = add i32 %sl32b, %sbase
  %wi2_3_0_0 = add i32 %wi_3_0_0, 0
  %wodd_3_0_0 = shl i32 %odd, 2
  %wi3_3_0_0 = add i32 %wi2_3_0_0, %wodd_3_0_0
  %wptr_3_0_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_0
  %wval_3_0_0 = extractelement <8 x float> %eacc_u0_3, i32 0
  store float %wval_3_0_0, ptr addrspace(3) %wptr_3_0_0, align 4
  %wi_3_1_0 = add i32 %sl32b, %sbase
  %wi2_3_1_0 = add i32 %wi_3_1_0, 64
  %wodd_3_1_0 = shl i32 %odd, 2
  %wi3_3_1_0 = add i32 %wi2_3_1_0, %wodd_3_1_0
  %wptr_3_1_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_0
  %wval_3_1_0 = extractelement <8 x float> %eacc_u1_3, i32 0
  store float %wval_3_1_0, ptr addrspace(3) %wptr_3_1_0, align 4
  %wi_3_0_1 = add i32 %sl32b, %sbase
  %wi2_3_0_1 = add i32 %wi_3_0_1, 8
  %wodd_3_0_1 = shl i32 %odd, 2
  %wi3_3_0_1 = add i32 %wi2_3_0_1, %wodd_3_0_1
  %wptr_3_0_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_1
  %wval_3_0_1 = extractelement <8 x float> %eacc_u0_3, i32 1
  store float %wval_3_0_1, ptr addrspace(3) %wptr_3_0_1, align 4
  %wi_3_1_1 = add i32 %sl32b, %sbase
  %wi2_3_1_1 = add i32 %wi_3_1_1, 72
  %wodd_3_1_1 = shl i32 %odd, 2
  %wi3_3_1_1 = add i32 %wi2_3_1_1, %wodd_3_1_1
  %wptr_3_1_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_1
  %wval_3_1_1 = extractelement <8 x float> %eacc_u1_3, i32 1
  store float %wval_3_1_1, ptr addrspace(3) %wptr_3_1_1, align 4
  %wi_3_0_2 = add i32 %sl32b, %sbase
  %wi2_3_0_2 = add i32 %wi_3_0_2, 16
  %wodd_3_0_2 = shl i32 %odd, 2
  %wi3_3_0_2 = add i32 %wi2_3_0_2, %wodd_3_0_2
  %wptr_3_0_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_2
  %wval_3_0_2 = extractelement <8 x float> %eacc_u0_3, i32 2
  store float %wval_3_0_2, ptr addrspace(3) %wptr_3_0_2, align 4
  %wi_3_1_2 = add i32 %sl32b, %sbase
  %wi2_3_1_2 = add i32 %wi_3_1_2, 80
  %wodd_3_1_2 = shl i32 %odd, 2
  %wi3_3_1_2 = add i32 %wi2_3_1_2, %wodd_3_1_2
  %wptr_3_1_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_2
  %wval_3_1_2 = extractelement <8 x float> %eacc_u1_3, i32 2
  store float %wval_3_1_2, ptr addrspace(3) %wptr_3_1_2, align 4
  %wi_3_0_3 = add i32 %sl32b, %sbase
  %wi2_3_0_3 = add i32 %wi_3_0_3, 24
  %wodd_3_0_3 = shl i32 %odd, 2
  %wi3_3_0_3 = add i32 %wi2_3_0_3, %wodd_3_0_3
  %wptr_3_0_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_3
  %wval_3_0_3 = extractelement <8 x float> %eacc_u0_3, i32 3
  store float %wval_3_0_3, ptr addrspace(3) %wptr_3_0_3, align 4
  %wi_3_1_3 = add i32 %sl32b, %sbase
  %wi2_3_1_3 = add i32 %wi_3_1_3, 88
  %wodd_3_1_3 = shl i32 %odd, 2
  %wi3_3_1_3 = add i32 %wi2_3_1_3, %wodd_3_1_3
  %wptr_3_1_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_3
  %wval_3_1_3 = extractelement <8 x float> %eacc_u1_3, i32 3
  store float %wval_3_1_3, ptr addrspace(3) %wptr_3_1_3, align 4
  %wi_3_0_4 = add i32 %sl32b, %sbase
  %wi2_3_0_4 = add i32 %wi_3_0_4, 32
  %wodd_3_0_4 = shl i32 %odd, 2
  %wi3_3_0_4 = add i32 %wi2_3_0_4, %wodd_3_0_4
  %wptr_3_0_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_4
  %wval_3_0_4 = extractelement <8 x float> %eacc_u0_3, i32 4
  store float %wval_3_0_4, ptr addrspace(3) %wptr_3_0_4, align 4
  %wi_3_1_4 = add i32 %sl32b, %sbase
  %wi2_3_1_4 = add i32 %wi_3_1_4, 96
  %wodd_3_1_4 = shl i32 %odd, 2
  %wi3_3_1_4 = add i32 %wi2_3_1_4, %wodd_3_1_4
  %wptr_3_1_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_4
  %wval_3_1_4 = extractelement <8 x float> %eacc_u1_3, i32 4
  store float %wval_3_1_4, ptr addrspace(3) %wptr_3_1_4, align 4
  %wi_3_0_5 = add i32 %sl32b, %sbase
  %wi2_3_0_5 = add i32 %wi_3_0_5, 40
  %wodd_3_0_5 = shl i32 %odd, 2
  %wi3_3_0_5 = add i32 %wi2_3_0_5, %wodd_3_0_5
  %wptr_3_0_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_5
  %wval_3_0_5 = extractelement <8 x float> %eacc_u0_3, i32 5
  store float %wval_3_0_5, ptr addrspace(3) %wptr_3_0_5, align 4
  %wi_3_1_5 = add i32 %sl32b, %sbase
  %wi2_3_1_5 = add i32 %wi_3_1_5, 104
  %wodd_3_1_5 = shl i32 %odd, 2
  %wi3_3_1_5 = add i32 %wi2_3_1_5, %wodd_3_1_5
  %wptr_3_1_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_5
  %wval_3_1_5 = extractelement <8 x float> %eacc_u1_3, i32 5
  store float %wval_3_1_5, ptr addrspace(3) %wptr_3_1_5, align 4
  %wi_3_0_6 = add i32 %sl32b, %sbase
  %wi2_3_0_6 = add i32 %wi_3_0_6, 48
  %wodd_3_0_6 = shl i32 %odd, 2
  %wi3_3_0_6 = add i32 %wi2_3_0_6, %wodd_3_0_6
  %wptr_3_0_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_6
  %wval_3_0_6 = extractelement <8 x float> %eacc_u0_3, i32 6
  store float %wval_3_0_6, ptr addrspace(3) %wptr_3_0_6, align 4
  %wi_3_1_6 = add i32 %sl32b, %sbase
  %wi2_3_1_6 = add i32 %wi_3_1_6, 112
  %wodd_3_1_6 = shl i32 %odd, 2
  %wi3_3_1_6 = add i32 %wi2_3_1_6, %wodd_3_1_6
  %wptr_3_1_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_6
  %wval_3_1_6 = extractelement <8 x float> %eacc_u1_3, i32 6
  store float %wval_3_1_6, ptr addrspace(3) %wptr_3_1_6, align 4
  %wi_3_0_7 = add i32 %sl32b, %sbase
  %wi2_3_0_7 = add i32 %wi_3_0_7, 56
  %wodd_3_0_7 = shl i32 %odd, 2
  %wi3_3_0_7 = add i32 %wi2_3_0_7, %wodd_3_0_7
  %wptr_3_0_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_0_7
  %wval_3_0_7 = extractelement <8 x float> %eacc_u0_3, i32 7
  store float %wval_3_0_7, ptr addrspace(3) %wptr_3_0_7, align 4
  %wi_3_1_7 = add i32 %sl32b, %sbase
  %wi2_3_1_7 = add i32 %wi_3_1_7, 120
  %wodd_3_1_7 = shl i32 %odd, 2
  %wi3_3_1_7 = add i32 %wi2_3_1_7, %wodd_3_1_7
  %wptr_3_1_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %wi3_3_1_7
  %wval_3_1_7 = extractelement <8 x float> %eacc_u1_3, i32 7
  store float %wval_3_1_7, ptr addrspace(3) %wptr_3_1_7, align 4
  call void @llvm.amdgcn.wave.barrier()
  %jt0_j3 = add i32 %etbase, 48
  %tok_j3 = add i32 %jt0_j3, %tokl
  %tokok_j3 = icmp slt i32 %tok_j3, %n
  %rstart_j3 = add i32 %erbase, %rowhalf16
  %rend_j3 = add i32 %rstart_j3, 16
  %rowok_j3 = icmp sle i32 %rend_j3, %m
  %fast_j3 = and i1 %tokok_j3, %rowok_j3
  %fast2_j3 = and i1 %fast_j3, %m_al
  br i1 %fast2_j3, label %epi_fast_j3, label %epi_slow_j3
epi_fast_j3:
  %tok64_j3 = zext i32 %tok_j3 to i64
  %tokrow_j3 = mul i64 %tok64_j3, %m64
  %r64_j3 = zext i32 %rstart_j3 to i64
  %ybase_j3 = add i64 %tokrow_j3, %r64_j3
  %yptr0_j3 = getelementptr float, ptr addrspace(1) %yl, i64 %ybase_j3
  %tokl32_j3 = mul i32 %tokl, 32
  %rhl_j3 = shl i32 %rowhalf, 4
  %sidx_j3 = add i32 %tokl32_j3, %rhl_j3
  %sidxb_j3 = shl i32 %sidx_j3, 2
  %sptr0i_j3 = add i32 %sbase, %sidxb_j3
  %sb_j3_0 = add i32 %sptr0i_j3, 0
  %sp_j3_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_0
  %sv_j3_0 = load <4 x float>, ptr addrspace(3) %sp_j3_0, align 16
  %yp_j3_0 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 0
  store <4 x float> %sv_j3_0, ptr addrspace(1) %yp_j3_0, align 16
  %sb_j3_1 = add i32 %sptr0i_j3, 16
  %sp_j3_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_1
  %sv_j3_1 = load <4 x float>, ptr addrspace(3) %sp_j3_1, align 16
  %yp_j3_1 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 4
  store <4 x float> %sv_j3_1, ptr addrspace(1) %yp_j3_1, align 16
  %sb_j3_2 = add i32 %sptr0i_j3, 32
  %sp_j3_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_2
  %sv_j3_2 = load <4 x float>, ptr addrspace(3) %sp_j3_2, align 16
  %yp_j3_2 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 8
  store <4 x float> %sv_j3_2, ptr addrspace(1) %yp_j3_2, align 16
  %sb_j3_3 = add i32 %sptr0i_j3, 48
  %sp_j3_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %sb_j3_3
  %sv_j3_3 = load <4 x float>, ptr addrspace(3) %sp_j3_3, align 16
  %yp_j3_3 = getelementptr float, ptr addrspace(1) %yptr0_j3, i64 12
  store <4 x float> %sv_j3_3, ptr addrspace(1) %yp_j3_3, align 16
  br label %epi_j3_done
epi_slow_j3:
  br i1 %tokok_j3, label %epi_slow_chk_j3, label %epi_j3_done
epi_slow_chk_j3:
  %tok64s_j3 = zext i32 %tok_j3 to i64
  %tokrows_j3 = mul i64 %tok64s_j3, %m64
  %st_t_j3 = mul i32 %tokl, 32
  %st_rh_j3 = shl i32 %rowhalf, 4
  %st_r0_j3 = add i32 %st_t_j3, %st_rh_j3
  %sr_j3_0 = add i32 %rstart_j3, 0
  %srok_j3_0 = icmp slt i32 %sr_j3_0, %m
  br i1 %srok_j3_0, label %epi_st_j3_0, label %epi_sk_j3_0
epi_st_j3_0:
  %st_r1_j3_0 = add i32 %st_r0_j3, 0
  %st_off_j3_0 = add i32 %st_r1_j3_0, %sbase_el
  %st_b_j3_0 = shl i32 %st_off_j3_0, 2
  %st_ptr_j3_0 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_0
  %st_v_j3_0 = load float, ptr addrspace(3) %st_ptr_j3_0, align 4
  %sr64_j3_0 = zext i32 %sr_j3_0 to i64
  %yrow_j3_0 = add i64 %tokrows_j3, %sr64_j3_0
  %yptr_j3_0 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_0
  store float %st_v_j3_0, ptr addrspace(1) %yptr_j3_0, align 4
  br label %epi_sk_j3_0
epi_sk_j3_0:
  %sr_j3_1 = add i32 %rstart_j3, 1
  %srok_j3_1 = icmp slt i32 %sr_j3_1, %m
  br i1 %srok_j3_1, label %epi_st_j3_1, label %epi_sk_j3_1
epi_st_j3_1:
  %st_r1_j3_1 = add i32 %st_r0_j3, 1
  %st_off_j3_1 = add i32 %st_r1_j3_1, %sbase_el
  %st_b_j3_1 = shl i32 %st_off_j3_1, 2
  %st_ptr_j3_1 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_1
  %st_v_j3_1 = load float, ptr addrspace(3) %st_ptr_j3_1, align 4
  %sr64_j3_1 = zext i32 %sr_j3_1 to i64
  %yrow_j3_1 = add i64 %tokrows_j3, %sr64_j3_1
  %yptr_j3_1 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_1
  store float %st_v_j3_1, ptr addrspace(1) %yptr_j3_1, align 4
  br label %epi_sk_j3_1
epi_sk_j3_1:
  %sr_j3_2 = add i32 %rstart_j3, 2
  %srok_j3_2 = icmp slt i32 %sr_j3_2, %m
  br i1 %srok_j3_2, label %epi_st_j3_2, label %epi_sk_j3_2
epi_st_j3_2:
  %st_r1_j3_2 = add i32 %st_r0_j3, 2
  %st_off_j3_2 = add i32 %st_r1_j3_2, %sbase_el
  %st_b_j3_2 = shl i32 %st_off_j3_2, 2
  %st_ptr_j3_2 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_2
  %st_v_j3_2 = load float, ptr addrspace(3) %st_ptr_j3_2, align 4
  %sr64_j3_2 = zext i32 %sr_j3_2 to i64
  %yrow_j3_2 = add i64 %tokrows_j3, %sr64_j3_2
  %yptr_j3_2 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_2
  store float %st_v_j3_2, ptr addrspace(1) %yptr_j3_2, align 4
  br label %epi_sk_j3_2
epi_sk_j3_2:
  %sr_j3_3 = add i32 %rstart_j3, 3
  %srok_j3_3 = icmp slt i32 %sr_j3_3, %m
  br i1 %srok_j3_3, label %epi_st_j3_3, label %epi_sk_j3_3
epi_st_j3_3:
  %st_r1_j3_3 = add i32 %st_r0_j3, 3
  %st_off_j3_3 = add i32 %st_r1_j3_3, %sbase_el
  %st_b_j3_3 = shl i32 %st_off_j3_3, 2
  %st_ptr_j3_3 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_3
  %st_v_j3_3 = load float, ptr addrspace(3) %st_ptr_j3_3, align 4
  %sr64_j3_3 = zext i32 %sr_j3_3 to i64
  %yrow_j3_3 = add i64 %tokrows_j3, %sr64_j3_3
  %yptr_j3_3 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_3
  store float %st_v_j3_3, ptr addrspace(1) %yptr_j3_3, align 4
  br label %epi_sk_j3_3
epi_sk_j3_3:
  %sr_j3_4 = add i32 %rstart_j3, 4
  %srok_j3_4 = icmp slt i32 %sr_j3_4, %m
  br i1 %srok_j3_4, label %epi_st_j3_4, label %epi_sk_j3_4
epi_st_j3_4:
  %st_r1_j3_4 = add i32 %st_r0_j3, 4
  %st_off_j3_4 = add i32 %st_r1_j3_4, %sbase_el
  %st_b_j3_4 = shl i32 %st_off_j3_4, 2
  %st_ptr_j3_4 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_4
  %st_v_j3_4 = load float, ptr addrspace(3) %st_ptr_j3_4, align 4
  %sr64_j3_4 = zext i32 %sr_j3_4 to i64
  %yrow_j3_4 = add i64 %tokrows_j3, %sr64_j3_4
  %yptr_j3_4 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_4
  store float %st_v_j3_4, ptr addrspace(1) %yptr_j3_4, align 4
  br label %epi_sk_j3_4
epi_sk_j3_4:
  %sr_j3_5 = add i32 %rstart_j3, 5
  %srok_j3_5 = icmp slt i32 %sr_j3_5, %m
  br i1 %srok_j3_5, label %epi_st_j3_5, label %epi_sk_j3_5
epi_st_j3_5:
  %st_r1_j3_5 = add i32 %st_r0_j3, 5
  %st_off_j3_5 = add i32 %st_r1_j3_5, %sbase_el
  %st_b_j3_5 = shl i32 %st_off_j3_5, 2
  %st_ptr_j3_5 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_5
  %st_v_j3_5 = load float, ptr addrspace(3) %st_ptr_j3_5, align 4
  %sr64_j3_5 = zext i32 %sr_j3_5 to i64
  %yrow_j3_5 = add i64 %tokrows_j3, %sr64_j3_5
  %yptr_j3_5 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_5
  store float %st_v_j3_5, ptr addrspace(1) %yptr_j3_5, align 4
  br label %epi_sk_j3_5
epi_sk_j3_5:
  %sr_j3_6 = add i32 %rstart_j3, 6
  %srok_j3_6 = icmp slt i32 %sr_j3_6, %m
  br i1 %srok_j3_6, label %epi_st_j3_6, label %epi_sk_j3_6
epi_st_j3_6:
  %st_r1_j3_6 = add i32 %st_r0_j3, 6
  %st_off_j3_6 = add i32 %st_r1_j3_6, %sbase_el
  %st_b_j3_6 = shl i32 %st_off_j3_6, 2
  %st_ptr_j3_6 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_6
  %st_v_j3_6 = load float, ptr addrspace(3) %st_ptr_j3_6, align 4
  %sr64_j3_6 = zext i32 %sr_j3_6 to i64
  %yrow_j3_6 = add i64 %tokrows_j3, %sr64_j3_6
  %yptr_j3_6 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_6
  store float %st_v_j3_6, ptr addrspace(1) %yptr_j3_6, align 4
  br label %epi_sk_j3_6
epi_sk_j3_6:
  %sr_j3_7 = add i32 %rstart_j3, 7
  %srok_j3_7 = icmp slt i32 %sr_j3_7, %m
  br i1 %srok_j3_7, label %epi_st_j3_7, label %epi_sk_j3_7
epi_st_j3_7:
  %st_r1_j3_7 = add i32 %st_r0_j3, 7
  %st_off_j3_7 = add i32 %st_r1_j3_7, %sbase_el
  %st_b_j3_7 = shl i32 %st_off_j3_7, 2
  %st_ptr_j3_7 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_7
  %st_v_j3_7 = load float, ptr addrspace(3) %st_ptr_j3_7, align 4
  %sr64_j3_7 = zext i32 %sr_j3_7 to i64
  %yrow_j3_7 = add i64 %tokrows_j3, %sr64_j3_7
  %yptr_j3_7 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_7
  store float %st_v_j3_7, ptr addrspace(1) %yptr_j3_7, align 4
  br label %epi_sk_j3_7
epi_sk_j3_7:
  %sr_j3_8 = add i32 %rstart_j3, 8
  %srok_j3_8 = icmp slt i32 %sr_j3_8, %m
  br i1 %srok_j3_8, label %epi_st_j3_8, label %epi_sk_j3_8
epi_st_j3_8:
  %st_r1_j3_8 = add i32 %st_r0_j3, 8
  %st_off_j3_8 = add i32 %st_r1_j3_8, %sbase_el
  %st_b_j3_8 = shl i32 %st_off_j3_8, 2
  %st_ptr_j3_8 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_8
  %st_v_j3_8 = load float, ptr addrspace(3) %st_ptr_j3_8, align 4
  %sr64_j3_8 = zext i32 %sr_j3_8 to i64
  %yrow_j3_8 = add i64 %tokrows_j3, %sr64_j3_8
  %yptr_j3_8 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_8
  store float %st_v_j3_8, ptr addrspace(1) %yptr_j3_8, align 4
  br label %epi_sk_j3_8
epi_sk_j3_8:
  %sr_j3_9 = add i32 %rstart_j3, 9
  %srok_j3_9 = icmp slt i32 %sr_j3_9, %m
  br i1 %srok_j3_9, label %epi_st_j3_9, label %epi_sk_j3_9
epi_st_j3_9:
  %st_r1_j3_9 = add i32 %st_r0_j3, 9
  %st_off_j3_9 = add i32 %st_r1_j3_9, %sbase_el
  %st_b_j3_9 = shl i32 %st_off_j3_9, 2
  %st_ptr_j3_9 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_9
  %st_v_j3_9 = load float, ptr addrspace(3) %st_ptr_j3_9, align 4
  %sr64_j3_9 = zext i32 %sr_j3_9 to i64
  %yrow_j3_9 = add i64 %tokrows_j3, %sr64_j3_9
  %yptr_j3_9 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_9
  store float %st_v_j3_9, ptr addrspace(1) %yptr_j3_9, align 4
  br label %epi_sk_j3_9
epi_sk_j3_9:
  %sr_j3_10 = add i32 %rstart_j3, 10
  %srok_j3_10 = icmp slt i32 %sr_j3_10, %m
  br i1 %srok_j3_10, label %epi_st_j3_10, label %epi_sk_j3_10
epi_st_j3_10:
  %st_r1_j3_10 = add i32 %st_r0_j3, 10
  %st_off_j3_10 = add i32 %st_r1_j3_10, %sbase_el
  %st_b_j3_10 = shl i32 %st_off_j3_10, 2
  %st_ptr_j3_10 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_10
  %st_v_j3_10 = load float, ptr addrspace(3) %st_ptr_j3_10, align 4
  %sr64_j3_10 = zext i32 %sr_j3_10 to i64
  %yrow_j3_10 = add i64 %tokrows_j3, %sr64_j3_10
  %yptr_j3_10 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_10
  store float %st_v_j3_10, ptr addrspace(1) %yptr_j3_10, align 4
  br label %epi_sk_j3_10
epi_sk_j3_10:
  %sr_j3_11 = add i32 %rstart_j3, 11
  %srok_j3_11 = icmp slt i32 %sr_j3_11, %m
  br i1 %srok_j3_11, label %epi_st_j3_11, label %epi_sk_j3_11
epi_st_j3_11:
  %st_r1_j3_11 = add i32 %st_r0_j3, 11
  %st_off_j3_11 = add i32 %st_r1_j3_11, %sbase_el
  %st_b_j3_11 = shl i32 %st_off_j3_11, 2
  %st_ptr_j3_11 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_11
  %st_v_j3_11 = load float, ptr addrspace(3) %st_ptr_j3_11, align 4
  %sr64_j3_11 = zext i32 %sr_j3_11 to i64
  %yrow_j3_11 = add i64 %tokrows_j3, %sr64_j3_11
  %yptr_j3_11 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_11
  store float %st_v_j3_11, ptr addrspace(1) %yptr_j3_11, align 4
  br label %epi_sk_j3_11
epi_sk_j3_11:
  %sr_j3_12 = add i32 %rstart_j3, 12
  %srok_j3_12 = icmp slt i32 %sr_j3_12, %m
  br i1 %srok_j3_12, label %epi_st_j3_12, label %epi_sk_j3_12
epi_st_j3_12:
  %st_r1_j3_12 = add i32 %st_r0_j3, 12
  %st_off_j3_12 = add i32 %st_r1_j3_12, %sbase_el
  %st_b_j3_12 = shl i32 %st_off_j3_12, 2
  %st_ptr_j3_12 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_12
  %st_v_j3_12 = load float, ptr addrspace(3) %st_ptr_j3_12, align 4
  %sr64_j3_12 = zext i32 %sr_j3_12 to i64
  %yrow_j3_12 = add i64 %tokrows_j3, %sr64_j3_12
  %yptr_j3_12 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_12
  store float %st_v_j3_12, ptr addrspace(1) %yptr_j3_12, align 4
  br label %epi_sk_j3_12
epi_sk_j3_12:
  %sr_j3_13 = add i32 %rstart_j3, 13
  %srok_j3_13 = icmp slt i32 %sr_j3_13, %m
  br i1 %srok_j3_13, label %epi_st_j3_13, label %epi_sk_j3_13
epi_st_j3_13:
  %st_r1_j3_13 = add i32 %st_r0_j3, 13
  %st_off_j3_13 = add i32 %st_r1_j3_13, %sbase_el
  %st_b_j3_13 = shl i32 %st_off_j3_13, 2
  %st_ptr_j3_13 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_13
  %st_v_j3_13 = load float, ptr addrspace(3) %st_ptr_j3_13, align 4
  %sr64_j3_13 = zext i32 %sr_j3_13 to i64
  %yrow_j3_13 = add i64 %tokrows_j3, %sr64_j3_13
  %yptr_j3_13 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_13
  store float %st_v_j3_13, ptr addrspace(1) %yptr_j3_13, align 4
  br label %epi_sk_j3_13
epi_sk_j3_13:
  %sr_j3_14 = add i32 %rstart_j3, 14
  %srok_j3_14 = icmp slt i32 %sr_j3_14, %m
  br i1 %srok_j3_14, label %epi_st_j3_14, label %epi_sk_j3_14
epi_st_j3_14:
  %st_r1_j3_14 = add i32 %st_r0_j3, 14
  %st_off_j3_14 = add i32 %st_r1_j3_14, %sbase_el
  %st_b_j3_14 = shl i32 %st_off_j3_14, 2
  %st_ptr_j3_14 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_14
  %st_v_j3_14 = load float, ptr addrspace(3) %st_ptr_j3_14, align 4
  %sr64_j3_14 = zext i32 %sr_j3_14 to i64
  %yrow_j3_14 = add i64 %tokrows_j3, %sr64_j3_14
  %yptr_j3_14 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_14
  store float %st_v_j3_14, ptr addrspace(1) %yptr_j3_14, align 4
  br label %epi_sk_j3_14
epi_sk_j3_14:
  %sr_j3_15 = add i32 %rstart_j3, 15
  %srok_j3_15 = icmp slt i32 %sr_j3_15, %m
  br i1 %srok_j3_15, label %epi_st_j3_15, label %epi_sk_j3_15
epi_st_j3_15:
  %st_r1_j3_15 = add i32 %st_r0_j3, 15
  %st_off_j3_15 = add i32 %st_r1_j3_15, %sbase_el
  %st_b_j3_15 = shl i32 %st_off_j3_15, 2
  %st_ptr_j3_15 = getelementptr i8, ptr addrspace(3) @__vein_w8a8_lds, i32 %st_b_j3_15
  %st_v_j3_15 = load float, ptr addrspace(3) %st_ptr_j3_15, align 4
  %sr64_j3_15 = zext i32 %sr_j3_15 to i64
  %yrow_j3_15 = add i64 %tokrows_j3, %sr64_j3_15
  %yptr_j3_15 = getelementptr float, ptr addrspace(1) %yl, i64 %yrow_j3_15
  store float %st_v_j3_15, ptr addrspace(1) %yptr_j3_15, align 4
  br label %epi_sk_j3_15
epi_sk_j3_15:
  br label %epi_j3_done
epi_j3_done:
  call void @llvm.amdgcn.wave.barrier()
  ret void
}
