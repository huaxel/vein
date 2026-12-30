define internal void @__vein_gpu_q5kf16_tile_h(i64 %a, i64 %b, i64 %y, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {
entry:
  %m_ok = icmp sgt i32 %m, 0
  %n_ok = icmp sgt i32 %n, 0
  %mn_ok = and i1 %m_ok, %n_ok
  br i1 %mn_ok, label %active, label %ret_empty
ret_empty:
  ret void
active:
  %jlgt0 = icmp sgt i32 %live_j, 0
  %jlgt1 = icmp sgt i32 %live_j, 1
  %jlgt2 = icmp sgt i32 %live_j, 2
  %jlgt3 = icmp sgt i32 %live_j, 3
  %jlgt4 = icmp sgt i32 %live_j, 4
  %jlgt5 = icmp sgt i32 %live_j, 5
  %jlgt6 = icmp sgt i32 %live_j, 6
  %jlgt7 = icmp sgt i32 %live_j, 7
  %live_rows = shl i32 %live_j, 4
  %wave_id = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %sub_lane = and i32 %tid, 15
  %half_id = lshr i32 %lane, 4
  %nq = ashr i32 %k, 8
  %nstage = shl i32 %nq, 2
  %al = inttoptr i64 %a to ptr addrspace(1)
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %yl = inttoptr i64 %y to ptr addrspace(1)
  %has_k = icmp sgt i32 %nstage, 0
  br i1 %has_k, label %setup, label %epilogue
setup:
  %nq64 = zext i32 %nq to i64
  %q5row = mul i64 %nq64, 176
  %k64 = zext i32 %k to i64
  %brow = shl i64 %k64, 1
  %f_row0 = lshr i32 %tid, 1
  %f_c = and i32 %tid, 1
  %f_c16 = shl i32 %f_c, 4
  %f_c16_64 = zext i32 %f_c16 to i64
  %f_c256 = shl i32 %f_c, 7
  %f_row_u0 = add i32 %f_row0, 0
  %fr_u0 = add i32 %row0, %f_row_u0
  %f_live_u0 = icmp slt i32 %fr_u0, %m
  %fr_safe_u0 = select i1 %f_live_u0, i32 %fr_u0, i32 0
  %fr64_u0 = zext i32 %fr_safe_u0 to i64
  %f_row_off_u0 = mul i64 %fr64_u0, %q5row
  %f_base_u0 = getelementptr i8, ptr addrspace(1) %al, i64 %f_row_off_u0
  %f_sw_bit_u0 = lshr i32 %f_row_u0, 2
  %f_sw_b_u0 = and i32 %f_sw_bit_u0, 1
  %f_sw_c_u0 = xor i32 %f_c, %f_sw_b_u0
  %f_row4_u0 = shl i32 %f_row_u0, 2
  %f_idx0_u0 = add i32 %f_row4_u0, %f_sw_c_u0
  %f_idx1_u0 = add i32 %f_idx0_u0, 2
  %f_b0_u0 = shl i32 %f_idx0_u0, 4
  %f_b1_u0 = shl i32 %f_idx1_u0, 4
  %s_codes_wr0_u0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %f_b0_u0
  %s_codes_wr1_u0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %f_b1_u0
  %sc_idx_u0 = add i32 %f_c256, %f_row_u0
  %sc_b4_u0 = shl i32 %sc_idx_u0, 2
  %sc_boff_u0 = add i32 8192, %sc_b4_u0
  %s_scale_wr_u0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %sc_boff_u0
  %achk0 = add i32 %tid, 0
  %at0 = lshr i32 %achk0, 3
  %asub0 = and i32 %achk0, 7
  %acol0 = add i32 %col0, %at0
  %acol_in0 = icmp slt i32 %acol0, %n
  %at_in0 = icmp slt i32 %at0, %live_rows
  %alive0 = and i1 %acol_in0, %at_in0
  %acols0 = select i1 %alive0, i32 %acol0, i32 0
  %acol64_0 = zext i32 %acols0 to i64
  %abrow0 = mul i64 %acol64_0, %brow
  %asub16_0 = shl i32 %asub0, 4
  %asub64_0 = zext i32 %asub16_0 to i64
  %aboff0 = add i64 %abrow0, %asub64_0
  %abase0 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff0
  %aslot_m0 = mul i32 %asub0, 129
  %aslot0 = add i32 %aslot_m0, %at0
  %aslot16_0 = shl i32 %aslot0, 4
  %act_boff0 = add i32 9216, %aslot16_0
  %s_act_wr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %act_boff0
  %achk1 = add i32 %tid, 256
  %at1 = lshr i32 %achk1, 3
  %asub1 = and i32 %achk1, 7
  %acol1 = add i32 %col0, %at1
  %acol_in1 = icmp slt i32 %acol1, %n
  %at_in1 = icmp slt i32 %at1, %live_rows
  %alive1 = and i1 %acol_in1, %at_in1
  %acols1 = select i1 %alive1, i32 %acol1, i32 0
  %acol64_1 = zext i32 %acols1 to i64
  %abrow1 = mul i64 %acol64_1, %brow
  %asub16_1 = shl i32 %asub1, 4
  %asub64_1 = zext i32 %asub16_1 to i64
  %aboff1 = add i64 %abrow1, %asub64_1
  %abase1 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff1
  %aslot_m1 = mul i32 %asub1, 129
  %aslot1 = add i32 %aslot_m1, %at1
  %aslot16_1 = shl i32 %aslot1, 4
  %act_boff1 = add i32 9216, %aslot16_1
  %s_act_wr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %act_boff1
  %achk2 = add i32 %tid, 512
  %at2 = lshr i32 %achk2, 3
  %asub2 = and i32 %achk2, 7
  %acol2 = add i32 %col0, %at2
  %acol_in2 = icmp slt i32 %acol2, %n
  %at_in2 = icmp slt i32 %at2, %live_rows
  %alive2 = and i1 %acol_in2, %at_in2
  %acols2 = select i1 %alive2, i32 %acol2, i32 0
  %acol64_2 = zext i32 %acols2 to i64
  %abrow2 = mul i64 %acol64_2, %brow
  %asub16_2 = shl i32 %asub2, 4
  %asub64_2 = zext i32 %asub16_2 to i64
  %aboff2 = add i64 %abrow2, %asub64_2
  %abase2 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff2
  %aslot_m2 = mul i32 %asub2, 129
  %aslot2 = add i32 %aslot_m2, %at2
  %aslot16_2 = shl i32 %aslot2, 4
  %act_boff2 = add i32 9216, %aslot16_2
  %s_act_wr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %act_boff2
  %achk3 = add i32 %tid, 768
  %at3 = lshr i32 %achk3, 3
  %asub3 = and i32 %achk3, 7
  %acol3 = add i32 %col0, %at3
  %acol_in3 = icmp slt i32 %acol3, %n
  %at_in3 = icmp slt i32 %at3, %live_rows
  %alive3 = and i1 %acol_in3, %at_in3
  %acols3 = select i1 %alive3, i32 %acol3, i32 0
  %acol64_3 = zext i32 %acols3 to i64
  %abrow3 = mul i64 %acol64_3, %brow
  %asub16_3 = shl i32 %asub3, 4
  %asub64_3 = zext i32 %asub16_3 to i64
  %aboff3 = add i64 %abrow3, %asub64_3
  %abase3 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff3
  %aslot_m3 = mul i32 %asub3, 129
  %aslot3 = add i32 %aslot_m3, %at3
  %aslot16_3 = shl i32 %aslot3, 4
  %act_boff3 = add i32 9216, %aslot16_3
  %s_act_wr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %act_boff3
  %w16 = shl i32 %wave_id, 4
  %c_row_base = add i32 %w16, %sub_lane
  %half_xor = xor i32 %half_id, 1
  %b_first_q = mul i32 %half_id, 4128
  %b_second_q = mul i32 %half_xor, 4128
  %sub16 = shl i32 %sub_lane, 4
  %b_first_base = add i32 %b_first_q, %sub16
  %b_second_base = add i32 %b_second_q, %sub16
  %c_row_u0 = add i32 %c_row_base, 0
  %c_sw_bit_u0 = lshr i32 %c_row_u0, 2
  %c_sw_u0 = and i32 %c_sw_bit_u0, 1
  %c_sw_h_u0 = xor i32 %c_sw_u0, %half_id
  %c_row4_u0 = shl i32 %c_row_u0, 2
  %c_idx0_u0 = add i32 %c_row4_u0, %c_sw_h_u0
  %c_idx1_u0 = add i32 %c_idx0_u0, 2
  %c_b0_u0 = shl i32 %c_idx0_u0, 4
  %c_b1_u0 = shl i32 %c_idx1_u0, 4
  %s_codes_rd0_u0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_b0_u0
  %s_codes_rd1_u0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_b1_u0
  %c_row4b_u0 = shl i32 %c_row_u0, 2
  %c_sc0_off_u0 = add i32 8192, %c_row4b_u0
  %c_sc1_off_u0 = add i32 8704, %c_row4b_u0
  %s_scale_rd0_u0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_sc0_off_u0
  %s_scale_rd1_u0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %c_sc1_off_u0
  %magic2 = bitcast i32 -469703680 to <2 x half>
  %fc0_off = add i32 3, %f_c
  %fc0_b = shl i32 %fc0_off, 4
  %fc0_b64 = zext i32 %fc0_b to i64
  %qh0_off = add i64 16, %f_c16_64
  %hdr0_u0 = load <4 x i32>, ptr addrspace(1) %f_base_u0, align 16
  %qh0_ptr_u0 = getelementptr i8, ptr addrspace(1) %f_base_u0, i64 %qh0_off
  %qh0_u0 = load <4 x i32>, ptr addrspace(1) %qh0_ptr_u0, align 16
  %fc0_ptr_u0 = getelementptr i8, ptr addrspace(1) %f_base_u0, i64 %fc0_b64
  %fc0_u0 = load <4 x i32>, ptr addrspace(1) %fc0_ptr_u0, align 16
  %ad0_0 = load <4 x i32>, ptr addrspace(1) %abase0, align 16
  %ad0_1 = load <4 x i32>, ptr addrspace(1) %abase1, align 16
  %ad0_2 = load <4 x i32>, ptr addrspace(1) %abase2, align 16
  %ad0_3 = load <4 x i32>, ptr addrspace(1) %abase3, align 16
  br label %stage_loop
stage_loop:
  %stage = phi i32 [ 0, %setup ], [ %next_stage, %stage_latch ]
  %cur_hdr_u0 = phi <4 x i32> [ %hdr0_u0, %setup ], [ %next_hdr_u0, %stage_latch ]
  %cur_qh_u0 = phi <4 x i32> [ %qh0_u0, %setup ], [ %next_qh_u0, %stage_latch ]
  %cur_fc_u0 = phi <4 x i32> [ %fc0_u0, %setup ], [ %next_fc_u0, %stage_latch ]
  %cur_ad0 = phi <4 x i32> [ %ad0_0, %setup ], [ %next_ad0, %stage_latch ]
  %cur_ad1 = phi <4 x i32> [ %ad0_1, %setup ], [ %next_ad1, %stage_latch ]
  %cur_ad2 = phi <4 x i32> [ %ad0_2, %setup ], [ %next_ad2, %stage_latch ]
  %cur_ad3 = phi <4 x i32> [ %ad0_3, %setup ], [ %next_ad3, %stage_latch ]
  %acc_u0_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_0_k1, %stage_latch ]
  %acc_u0_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_1_k1, %stage_latch ]
  %acc_u0_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_2_k1, %stage_latch ]
  %acc_u0_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_3_k1, %stage_latch ]
  %acc_u0_4 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_4_k1, %stage_latch ]
  %acc_u0_5 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_5_k1, %stage_latch ]
  %acc_u0_6 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_6_k1, %stage_latch ]
  %acc_u0_7 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_u0_7_k1, %stage_latch ]
  %g = and i32 %stage, 3
  %g2 = shl i32 %g, 1
  %g2p1 = add i32 %g2, 1
  %vg2_0 = insertelement <4 x i32> poison, i32 %g2, i32 0
  %vg2 = shufflevector <4 x i32> %vg2_0, <4 x i32> poison, <4 x i32> zeroinitializer
  %vg2p1_0 = insertelement <4 x i32> poison, i32 %g2p1, i32 0
  %vg2p1 = shufflevector <4 x i32> %vg2p1_0, <4 x i32> poison, <4 x i32> zeroinitializer
  %sb32 = or i32 %g2, %f_c
  %sb_lo2 = and i32 %sb32, 3
  %sb_sh = shl i32 %sb_lo2, 3
  %is_hi = icmp uge i32 %sb32, 4
  %fc_lo_u0 = and <4 x i32> %cur_fc_u0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %fc_hi_s_u0 = lshr <4 x i32> %cur_fc_u0, <i32 4, i32 4, i32 4, i32 4>
  %fc_hi_u0 = and <4 x i32> %fc_hi_s_u0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %qhs0_u0 = lshr <4 x i32> %cur_qh_u0, %vg2
  %qhb0_u0 = and <4 x i32> %qhs0_u0, <i32 16843009, i32 16843009, i32 16843009, i32 16843009>
  %qhb0h_u0 = shl <4 x i32> %qhb0_u0, <i32 4, i32 4, i32 4, i32 4>
  %code0_u0 = or <4 x i32> %fc_lo_u0, %qhb0h_u0
  store <4 x i32> %code0_u0, ptr addrspace(3) %s_codes_wr0_u0, align 16
  %qhs1_u0 = lshr <4 x i32> %cur_qh_u0, %vg2p1
  %qhb1_u0 = and <4 x i32> %qhs1_u0, <i32 16843009, i32 16843009, i32 16843009, i32 16843009>
  %qhb1h_u0 = shl <4 x i32> %qhb1_u0, <i32 4, i32 4, i32 4, i32 4>
  %code1_u0 = or <4 x i32> %fc_hi_u0, %qhb1h_u0
  store <4 x i32> %code1_u0, ptr addrspace(3) %s_codes_wr1_u0, align 16
  %h0_u0 = extractelement <4 x i32> %cur_hdr_u0, i32 0
  %h1_u0 = extractelement <4 x i32> %cur_hdr_u0, i32 1
  %h2_u0 = extractelement <4 x i32> %cur_hdr_u0, i32 2
  %h3_u0 = extractelement <4 x i32> %cur_hdr_u0, i32 3
  %sc_b_u0 = lshr i32 %h1_u0, %sb_sh
  %mn_b_u0 = lshr i32 %h2_u0, %sb_sh
  %pk_b_u0 = lshr i32 %h3_u0, %sb_sh
  %sc_lo_u0 = and i32 %sc_b_u0, 63
  %mn_lo_u0 = and i32 %mn_b_u0, 63
  %pk_lo_u0 = and i32 %pk_b_u0, 15
  %sc_top_u0 = and i32 %sc_b_u0, 192
  %sc_top2_u0 = lshr i32 %sc_top_u0, 2
  %sc_hi_u0 = or i32 %pk_lo_u0, %sc_top2_u0
  %pk_hi4_u0 = lshr i32 %pk_b_u0, 4
  %pk_hi_u0 = and i32 %pk_hi4_u0, 15
  %mn_top_u0 = and i32 %mn_b_u0, 192
  %mn_top2_u0 = lshr i32 %mn_top_u0, 2
  %mn_hi_u0 = or i32 %pk_hi_u0, %mn_top2_u0
  %sc_i_u0 = select i1 %is_hi, i32 %sc_hi_u0, i32 %sc_lo_u0
  %mn_i_u0 = select i1 %is_hi, i32 %mn_hi_u0, i32 %mn_lo_u0
  %d_i16_u0 = trunc i32 %h0_u0 to i16
  %d_h_u0 = bitcast i16 %d_i16_u0 to half
  %d_f_u0 = fpext half %d_h_u0 to float
  %h0_hi_u0 = lshr i32 %h0_u0, 16
  %dm_i16_u0 = trunc i32 %h0_hi_u0 to i16
  %dm_h_u0 = bitcast i16 %dm_i16_u0 to half
  %dm_f_u0 = fpext half %dm_h_u0 to float
  %sc_f_u0 = uitofp i32 %sc_i_u0 to float
  %mn_f_u0 = uitofp i32 %mn_i_u0 to float
  %scale_f_u0 = fmul float %d_f_u0, %sc_f_u0
  %off_f_u0 = fmul float %dm_f_u0, %mn_f_u0
  %neg_off_u0 = fneg float %off_f_u0
  %scale_lv_u0 = select i1 %f_live_u0, float %scale_f_u0, float 0.0
  %bias_lv_u0 = select i1 %f_live_u0, float %neg_off_u0, float 0.0
  %scale_h_u0 = fptrunc float %scale_lv_u0 to half
  %bias_h_u0 = fptrunc float %bias_lv_u0 to half
  %sb_v0_u0 = insertelement <2 x half> poison, half %scale_h_u0, i32 0
  %sb_v1_u0 = insertelement <2 x half> %sb_v0_u0, half %bias_h_u0, i32 1
  %sb_u32_u0 = bitcast <2 x half> %sb_v1_u0 to i32
  store i32 %sb_u32_u0, ptr addrspace(3) %s_scale_wr_u0, align 4
  %cur_ad_m0 = select i1 %alive0, <4 x i32> %cur_ad0, <4 x i32> zeroinitializer
  store <4 x i32> %cur_ad_m0, ptr addrspace(3) %s_act_wr0, align 16
  %cur_ad_m1 = select i1 %alive1, <4 x i32> %cur_ad1, <4 x i32> zeroinitializer
  store <4 x i32> %cur_ad_m1, ptr addrspace(3) %s_act_wr1, align 16
  %cur_ad_m2 = select i1 %alive2, <4 x i32> %cur_ad2, <4 x i32> zeroinitializer
  store <4 x i32> %cur_ad_m2, ptr addrspace(3) %s_act_wr2, align 16
  %cur_ad_m3 = select i1 %alive3, <4 x i32> %cur_ad3, <4 x i32> zeroinitializer
  store <4 x i32> %cur_ad_m3, ptr addrspace(3) %s_act_wr3, align 16
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %next_stage = add i32 %stage, 1
  %has_next = icmp slt i32 %next_stage, %nstage
  br i1 %has_next, label %prefetch_next, label %compute_stage
prefetch_next:
  %nqb = lshr i32 %next_stage, 2
  %ng = and i32 %next_stage, 3
  %nqb64 = zext i32 %nqb to i64
  %nblk_off = mul i64 %nqb64, 176
  %need_hdr = icmp eq i32 %ng, 0
  br i1 %need_hdr, label %pf_hdr, label %pf_body
pf_hdr:
  %nhdr_ptr_u0 = getelementptr i8, ptr addrspace(1) %f_base_u0, i64 %nblk_off
  %nhdr_ld_u0 = load <4 x i32>, ptr addrspace(1) %nhdr_ptr_u0, align 16
  %nqh_off_u0 = add i64 %nblk_off, 16
  %nqh_offb_u0 = add i64 %nqh_off_u0, %f_c16_64
  %nqh_ptr_u0 = getelementptr i8, ptr addrspace(1) %f_base_u0, i64 %nqh_offb_u0
  %nqh_ld_u0 = load <4 x i32>, ptr addrspace(1) %nqh_ptr_u0, align 16
  br label %pf_body
pf_body:
  %pf_hdr_u0 = phi <4 x i32> [ %nhdr_ld_u0, %pf_hdr ], [ %cur_hdr_u0, %prefetch_next ]
  %pf_qh_u0 = phi <4 x i32> [ %nqh_ld_u0, %pf_hdr ], [ %cur_qh_u0, %prefetch_next ]
  %ng2 = shl i32 %ng, 1
  %nc_chk0 = add i32 3, %ng2
  %nc_chk = add i32 %nc_chk0, %f_c
  %nc_b = shl i32 %nc_chk, 4
  %nc_b64 = zext i32 %nc_b to i64
  %nfc_off = add i64 %nblk_off, %nc_b64
  %nfc_ptr_u0 = getelementptr i8, ptr addrspace(1) %f_base_u0, i64 %nfc_off
  %pf_fc_u0 = load <4 x i32>, ptr addrspace(1) %nfc_ptr_u0, align 16
  %nst64 = zext i32 %next_stage to i64
  %nact_off = shl i64 %nst64, 7
  %nab_ptr0 = getelementptr i8, ptr addrspace(1) %abase0, i64 %nact_off
  %pf_ad0 = load <4 x i32>, ptr addrspace(1) %nab_ptr0, align 16
  %nab_ptr1 = getelementptr i8, ptr addrspace(1) %abase1, i64 %nact_off
  %pf_ad1 = load <4 x i32>, ptr addrspace(1) %nab_ptr1, align 16
  %nab_ptr2 = getelementptr i8, ptr addrspace(1) %abase2, i64 %nact_off
  %pf_ad2 = load <4 x i32>, ptr addrspace(1) %nab_ptr2, align 16
  %nab_ptr3 = getelementptr i8, ptr addrspace(1) %abase3, i64 %nact_off
  %pf_ad3 = load <4 x i32>, ptr addrspace(1) %nab_ptr3, align 16
  br label %compute_stage
compute_stage:
  %next_hdr_u0 = phi <4 x i32> [ %pf_hdr_u0, %pf_body ], [ %cur_hdr_u0, %stage_loop ]
  %next_qh_u0 = phi <4 x i32> [ %pf_qh_u0, %pf_body ], [ %cur_qh_u0, %stage_loop ]
  %next_fc_u0 = phi <4 x i32> [ %pf_fc_u0, %pf_body ], [ %cur_fc_u0, %stage_loop ]
  %next_ad0 = phi <4 x i32> [ %pf_ad0, %pf_body ], [ %cur_ad0, %stage_loop ]
  %next_ad1 = phi <4 x i32> [ %pf_ad1, %pf_body ], [ %cur_ad1, %stage_loop ]
  %next_ad2 = phi <4 x i32> [ %pf_ad2, %pf_body ], [ %cur_ad2, %stage_loop ]
  %next_ad3 = phi <4 x i32> [ %pf_ad3, %pf_body ], [ %cur_ad3, %stage_loop ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %raw0_u0 = load <4 x i32>, ptr addrspace(3) %s_codes_rd0_u0, align 16
  %raw1_u0 = load <4 x i32>, ptr addrspace(3) %s_codes_rd1_u0, align 16
  %rw0_u0_0 = extractelement <4 x i32> %raw0_u0, i32 0
  %rw1_u0_0 = extractelement <4 x i32> %raw1_u0, i32 0
  %rw0_u0_1 = extractelement <4 x i32> %raw0_u0, i32 1
  %rw1_u0_1 = extractelement <4 x i32> %raw1_u0, i32 1
  %rw0_u0_2 = extractelement <4 x i32> %raw0_u0, i32 2
  %rw1_u0_2 = extractelement <4 x i32> %raw1_u0, i32 2
  %rw0_u0_3 = extractelement <4 x i32> %raw0_u0, i32 3
  %rw1_u0_3 = extractelement <4 x i32> %raw1_u0, i32 3
  %sbu_u0_k0 = load i32, ptr addrspace(3) %s_scale_rd0_u0, align 4
  %sb_u0_k0 = bitcast i32 %sbu_u0_k0 to <2 x half>
  %scale2_u0_k0 = shufflevector <2 x half> %sb_u0_k0, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %bias2_u0_k0 = shufflevector <2 x half> %sb_u0_k0, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %p0_u0_k0_0 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_0, i32 1684300900, i32 17104900)
  %p1_u0_k0_0 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_0, i32 1684300900, i32 50790918)
  %p0h_u0_k0_0 = bitcast i32 %p0_u0_k0_0 to <2 x half>
  %p1h_u0_k0_0 = bitcast i32 %p1_u0_k0_0 to <2 x half>
  %q0_u0_k0_0 = fadd <2 x half> %p0h_u0_k0_0, %magic2
  %q1_u0_k0_0 = fadd <2 x half> %p1h_u0_k0_0, %magic2
  %h0_u0_k0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k0_0, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %h1_u0_k0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k0_0, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %u0_u0_k0_0 = bitcast <2 x half> %h0_u0_k0_0 to i32
  %u1_u0_k0_0 = bitcast <2 x half> %h1_u0_k0_0 to i32
  %pu0_u0_k0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_0 = insertelement <8 x i32> poison, i32 %u0_u0_k0_0, i32 0
  %aown_u0_k0_1 = insertelement <8 x i32> %aown_u0_k0_0, i32 %u1_u0_k0_0, i32 1
  %apeer_u0_k0_0 = insertelement <8 x i32> poison, i32 %pu0_u0_k0_0, i32 0
  %apeer_u0_k0_1 = insertelement <8 x i32> %apeer_u0_k0_0, i32 %pu1_u0_k0_0, i32 1
  %p0_u0_k0_1 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_1, i32 1684300900, i32 17104900)
  %p1_u0_k0_1 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_1, i32 1684300900, i32 50790918)
  %p0h_u0_k0_1 = bitcast i32 %p0_u0_k0_1 to <2 x half>
  %p1h_u0_k0_1 = bitcast i32 %p1_u0_k0_1 to <2 x half>
  %q0_u0_k0_1 = fadd <2 x half> %p0h_u0_k0_1, %magic2
  %q1_u0_k0_1 = fadd <2 x half> %p1h_u0_k0_1, %magic2
  %h0_u0_k0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k0_1, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %h1_u0_k0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k0_1, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %u0_u0_k0_1 = bitcast <2 x half> %h0_u0_k0_1 to i32
  %u1_u0_k0_1 = bitcast <2 x half> %h1_u0_k0_1 to i32
  %pu0_u0_k0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_2 = insertelement <8 x i32> %aown_u0_k0_1, i32 %u0_u0_k0_1, i32 2
  %aown_u0_k0_3 = insertelement <8 x i32> %aown_u0_k0_2, i32 %u1_u0_k0_1, i32 3
  %apeer_u0_k0_2 = insertelement <8 x i32> %apeer_u0_k0_1, i32 %pu0_u0_k0_1, i32 2
  %apeer_u0_k0_3 = insertelement <8 x i32> %apeer_u0_k0_2, i32 %pu1_u0_k0_1, i32 3
  %p0_u0_k0_2 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_2, i32 1684300900, i32 17104900)
  %p1_u0_k0_2 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_2, i32 1684300900, i32 50790918)
  %p0h_u0_k0_2 = bitcast i32 %p0_u0_k0_2 to <2 x half>
  %p1h_u0_k0_2 = bitcast i32 %p1_u0_k0_2 to <2 x half>
  %q0_u0_k0_2 = fadd <2 x half> %p0h_u0_k0_2, %magic2
  %q1_u0_k0_2 = fadd <2 x half> %p1h_u0_k0_2, %magic2
  %h0_u0_k0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k0_2, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %h1_u0_k0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k0_2, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %u0_u0_k0_2 = bitcast <2 x half> %h0_u0_k0_2 to i32
  %u1_u0_k0_2 = bitcast <2 x half> %h1_u0_k0_2 to i32
  %pu0_u0_k0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_4 = insertelement <8 x i32> %aown_u0_k0_3, i32 %u0_u0_k0_2, i32 4
  %aown_u0_k0_5 = insertelement <8 x i32> %aown_u0_k0_4, i32 %u1_u0_k0_2, i32 5
  %apeer_u0_k0_4 = insertelement <8 x i32> %apeer_u0_k0_3, i32 %pu0_u0_k0_2, i32 4
  %apeer_u0_k0_5 = insertelement <8 x i32> %apeer_u0_k0_4, i32 %pu1_u0_k0_2, i32 5
  %p0_u0_k0_3 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_3, i32 1684300900, i32 17104900)
  %p1_u0_k0_3 = call i32 @llvm.amdgcn.perm(i32 %rw0_u0_3, i32 1684300900, i32 50790918)
  %p0h_u0_k0_3 = bitcast i32 %p0_u0_k0_3 to <2 x half>
  %p1h_u0_k0_3 = bitcast i32 %p1_u0_k0_3 to <2 x half>
  %q0_u0_k0_3 = fadd <2 x half> %p0h_u0_k0_3, %magic2
  %q1_u0_k0_3 = fadd <2 x half> %p1h_u0_k0_3, %magic2
  %h0_u0_k0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k0_3, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %h1_u0_k0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k0_3, <2 x half> %scale2_u0_k0, <2 x half> %bias2_u0_k0)
  %u0_u0_k0_3 = bitcast <2 x half> %h0_u0_k0_3 to i32
  %u1_u0_k0_3 = bitcast <2 x half> %h1_u0_k0_3 to i32
  %pu0_u0_k0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_6 = insertelement <8 x i32> %aown_u0_k0_5, i32 %u0_u0_k0_3, i32 6
  %aown_u0_k0_7 = insertelement <8 x i32> %aown_u0_k0_6, i32 %u1_u0_k0_3, i32 7
  %apeer_u0_k0_6 = insertelement <8 x i32> %apeer_u0_k0_5, i32 %pu0_u0_k0_3, i32 6
  %apeer_u0_k0_7 = insertelement <8 x i32> %apeer_u0_k0_6, i32 %pu1_u0_k0_3, i32 7
  %a_lo_u0_k0 = bitcast <8 x i32> %aown_u0_k0_7 to <16 x half>
  %a_hi_u0_k0 = bitcast <8 x i32> %apeer_u0_k0_7 to <16 x half>
  br i1 %jlgt0, label %ck0j0_live, label %ck0j0_skip
ck0j0_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_0_0 = add i32 %b_first_base, 9216
  %bptr_k0_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_0_0
  %bv_k0_0_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_0_0, align 16
  %boff_k0_0_1 = add i32 %b_first_base, 11280
  %bptr_k0_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_0_1
  %bv_k0_0_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_0_1, align 16
  %boff_k0_0_2 = add i32 %b_second_base, 9216
  %bptr_k0_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_0_2
  %bv_k0_0_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_0_2, align 16
  %boff_k0_0_3 = add i32 %b_second_base, 11280
  %bptr_k0_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_0_3
  %bv_k0_0_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_0_3, align 16
  %blo_u_k0_0 = shufflevector <4 x i32> %bv_k0_0_0, <4 x i32> %bv_k0_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_0 = shufflevector <4 x i32> %bv_k0_0_2, <4 x i32> %bv_k0_0_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_0 = bitcast <8 x i32> %blo_u_k0_0 to <16 x half>
  %b_hi_k0_0 = bitcast <8 x i32> %bhi_u_k0_0 to <16 x half>
  %acc_u0_0_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_0, <8 x float> %acc_u0_0)
  %acc_u0_0_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_0, <8 x float> %acc_u0_0_k0_m)
  br label %ck0j0_end
ck0j0_skip:
  br label %ck0j0_end
ck0j0_end:
  %acc_u0_0_k0 = phi <8 x float> [ %acc_u0_0_k0_own, %ck0j0_live ], [ %acc_u0_0, %ck0j0_skip ]
  br i1 %jlgt1, label %ck0j1_live, label %ck0j1_skip
ck0j1_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_1_0 = add i32 %b_first_base, 9472
  %bptr_k0_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_1_0
  %bv_k0_1_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_1_0, align 16
  %boff_k0_1_1 = add i32 %b_first_base, 11536
  %bptr_k0_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_1_1
  %bv_k0_1_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_1_1, align 16
  %boff_k0_1_2 = add i32 %b_second_base, 9472
  %bptr_k0_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_1_2
  %bv_k0_1_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_1_2, align 16
  %boff_k0_1_3 = add i32 %b_second_base, 11536
  %bptr_k0_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_1_3
  %bv_k0_1_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_1_3, align 16
  %blo_u_k0_1 = shufflevector <4 x i32> %bv_k0_1_0, <4 x i32> %bv_k0_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_1 = shufflevector <4 x i32> %bv_k0_1_2, <4 x i32> %bv_k0_1_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_1 = bitcast <8 x i32> %blo_u_k0_1 to <16 x half>
  %b_hi_k0_1 = bitcast <8 x i32> %bhi_u_k0_1 to <16 x half>
  %acc_u0_1_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_1, <8 x float> %acc_u0_1)
  %acc_u0_1_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_1, <8 x float> %acc_u0_1_k0_m)
  br label %ck0j1_end
ck0j1_skip:
  br label %ck0j1_end
ck0j1_end:
  %acc_u0_1_k0 = phi <8 x float> [ %acc_u0_1_k0_own, %ck0j1_live ], [ %acc_u0_1, %ck0j1_skip ]
  br i1 %jlgt2, label %ck0j2_live, label %ck0j2_skip
ck0j2_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_2_0 = add i32 %b_first_base, 9728
  %bptr_k0_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_2_0
  %bv_k0_2_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_2_0, align 16
  %boff_k0_2_1 = add i32 %b_first_base, 11792
  %bptr_k0_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_2_1
  %bv_k0_2_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_2_1, align 16
  %boff_k0_2_2 = add i32 %b_second_base, 9728
  %bptr_k0_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_2_2
  %bv_k0_2_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_2_2, align 16
  %boff_k0_2_3 = add i32 %b_second_base, 11792
  %bptr_k0_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_2_3
  %bv_k0_2_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_2_3, align 16
  %blo_u_k0_2 = shufflevector <4 x i32> %bv_k0_2_0, <4 x i32> %bv_k0_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_2 = shufflevector <4 x i32> %bv_k0_2_2, <4 x i32> %bv_k0_2_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_2 = bitcast <8 x i32> %blo_u_k0_2 to <16 x half>
  %b_hi_k0_2 = bitcast <8 x i32> %bhi_u_k0_2 to <16 x half>
  %acc_u0_2_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_2, <8 x float> %acc_u0_2)
  %acc_u0_2_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_2, <8 x float> %acc_u0_2_k0_m)
  br label %ck0j2_end
ck0j2_skip:
  br label %ck0j2_end
ck0j2_end:
  %acc_u0_2_k0 = phi <8 x float> [ %acc_u0_2_k0_own, %ck0j2_live ], [ %acc_u0_2, %ck0j2_skip ]
  br i1 %jlgt3, label %ck0j3_live, label %ck0j3_skip
ck0j3_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_3_0 = add i32 %b_first_base, 9984
  %bptr_k0_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_3_0
  %bv_k0_3_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_3_0, align 16
  %boff_k0_3_1 = add i32 %b_first_base, 12048
  %bptr_k0_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_3_1
  %bv_k0_3_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_3_1, align 16
  %boff_k0_3_2 = add i32 %b_second_base, 9984
  %bptr_k0_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_3_2
  %bv_k0_3_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_3_2, align 16
  %boff_k0_3_3 = add i32 %b_second_base, 12048
  %bptr_k0_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_3_3
  %bv_k0_3_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_3_3, align 16
  %blo_u_k0_3 = shufflevector <4 x i32> %bv_k0_3_0, <4 x i32> %bv_k0_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_3 = shufflevector <4 x i32> %bv_k0_3_2, <4 x i32> %bv_k0_3_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_3 = bitcast <8 x i32> %blo_u_k0_3 to <16 x half>
  %b_hi_k0_3 = bitcast <8 x i32> %bhi_u_k0_3 to <16 x half>
  %acc_u0_3_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_3, <8 x float> %acc_u0_3)
  %acc_u0_3_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_3, <8 x float> %acc_u0_3_k0_m)
  br label %ck0j3_end
ck0j3_skip:
  br label %ck0j3_end
ck0j3_end:
  %acc_u0_3_k0 = phi <8 x float> [ %acc_u0_3_k0_own, %ck0j3_live ], [ %acc_u0_3, %ck0j3_skip ]
  br i1 %jlgt4, label %ck0j4_live, label %ck0j4_skip
ck0j4_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_4_0 = add i32 %b_first_base, 10240
  %bptr_k0_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_4_0
  %bv_k0_4_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_4_0, align 16
  %boff_k0_4_1 = add i32 %b_first_base, 12304
  %bptr_k0_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_4_1
  %bv_k0_4_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_4_1, align 16
  %boff_k0_4_2 = add i32 %b_second_base, 10240
  %bptr_k0_4_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_4_2
  %bv_k0_4_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_4_2, align 16
  %boff_k0_4_3 = add i32 %b_second_base, 12304
  %bptr_k0_4_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_4_3
  %bv_k0_4_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_4_3, align 16
  %blo_u_k0_4 = shufflevector <4 x i32> %bv_k0_4_0, <4 x i32> %bv_k0_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_4 = shufflevector <4 x i32> %bv_k0_4_2, <4 x i32> %bv_k0_4_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_4 = bitcast <8 x i32> %blo_u_k0_4 to <16 x half>
  %b_hi_k0_4 = bitcast <8 x i32> %bhi_u_k0_4 to <16 x half>
  %acc_u0_4_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_4, <8 x float> %acc_u0_4)
  %acc_u0_4_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_4, <8 x float> %acc_u0_4_k0_m)
  br label %ck0j4_end
ck0j4_skip:
  br label %ck0j4_end
ck0j4_end:
  %acc_u0_4_k0 = phi <8 x float> [ %acc_u0_4_k0_own, %ck0j4_live ], [ %acc_u0_4, %ck0j4_skip ]
  br i1 %jlgt5, label %ck0j5_live, label %ck0j5_skip
ck0j5_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_5_0 = add i32 %b_first_base, 10496
  %bptr_k0_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_5_0
  %bv_k0_5_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_5_0, align 16
  %boff_k0_5_1 = add i32 %b_first_base, 12560
  %bptr_k0_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_5_1
  %bv_k0_5_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_5_1, align 16
  %boff_k0_5_2 = add i32 %b_second_base, 10496
  %bptr_k0_5_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_5_2
  %bv_k0_5_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_5_2, align 16
  %boff_k0_5_3 = add i32 %b_second_base, 12560
  %bptr_k0_5_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_5_3
  %bv_k0_5_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_5_3, align 16
  %blo_u_k0_5 = shufflevector <4 x i32> %bv_k0_5_0, <4 x i32> %bv_k0_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_5 = shufflevector <4 x i32> %bv_k0_5_2, <4 x i32> %bv_k0_5_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_5 = bitcast <8 x i32> %blo_u_k0_5 to <16 x half>
  %b_hi_k0_5 = bitcast <8 x i32> %bhi_u_k0_5 to <16 x half>
  %acc_u0_5_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_5, <8 x float> %acc_u0_5)
  %acc_u0_5_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_5, <8 x float> %acc_u0_5_k0_m)
  br label %ck0j5_end
ck0j5_skip:
  br label %ck0j5_end
ck0j5_end:
  %acc_u0_5_k0 = phi <8 x float> [ %acc_u0_5_k0_own, %ck0j5_live ], [ %acc_u0_5, %ck0j5_skip ]
  br i1 %jlgt6, label %ck0j6_live, label %ck0j6_skip
ck0j6_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_6_0 = add i32 %b_first_base, 10752
  %bptr_k0_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_6_0
  %bv_k0_6_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_6_0, align 16
  %boff_k0_6_1 = add i32 %b_first_base, 12816
  %bptr_k0_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_6_1
  %bv_k0_6_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_6_1, align 16
  %boff_k0_6_2 = add i32 %b_second_base, 10752
  %bptr_k0_6_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_6_2
  %bv_k0_6_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_6_2, align 16
  %boff_k0_6_3 = add i32 %b_second_base, 12816
  %bptr_k0_6_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_6_3
  %bv_k0_6_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_6_3, align 16
  %blo_u_k0_6 = shufflevector <4 x i32> %bv_k0_6_0, <4 x i32> %bv_k0_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_6 = shufflevector <4 x i32> %bv_k0_6_2, <4 x i32> %bv_k0_6_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_6 = bitcast <8 x i32> %blo_u_k0_6 to <16 x half>
  %b_hi_k0_6 = bitcast <8 x i32> %bhi_u_k0_6 to <16 x half>
  %acc_u0_6_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_6, <8 x float> %acc_u0_6)
  %acc_u0_6_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_6, <8 x float> %acc_u0_6_k0_m)
  br label %ck0j6_end
ck0j6_skip:
  br label %ck0j6_end
ck0j6_end:
  %acc_u0_6_k0 = phi <8 x float> [ %acc_u0_6_k0_own, %ck0j6_live ], [ %acc_u0_6, %ck0j6_skip ]
  br i1 %jlgt7, label %ck0j7_live, label %ck0j7_skip
ck0j7_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k0_7_0 = add i32 %b_first_base, 11008
  %bptr_k0_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_7_0
  %bv_k0_7_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0_7_0, align 16
  %boff_k0_7_1 = add i32 %b_first_base, 13072
  %bptr_k0_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_7_1
  %bv_k0_7_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0_7_1, align 16
  %boff_k0_7_2 = add i32 %b_second_base, 11008
  %bptr_k0_7_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_7_2
  %bv_k0_7_2 = load <4 x i32>, ptr addrspace(3) %bptr_k0_7_2, align 16
  %boff_k0_7_3 = add i32 %b_second_base, 13072
  %bptr_k0_7_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k0_7_3
  %bv_k0_7_3 = load <4 x i32>, ptr addrspace(3) %bptr_k0_7_3, align 16
  %blo_u_k0_7 = shufflevector <4 x i32> %bv_k0_7_0, <4 x i32> %bv_k0_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k0_7 = shufflevector <4 x i32> %bv_k0_7_2, <4 x i32> %bv_k0_7_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_7 = bitcast <8 x i32> %blo_u_k0_7 to <16 x half>
  %b_hi_k0_7 = bitcast <8 x i32> %bhi_u_k0_7 to <16 x half>
  %acc_u0_7_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_7, <8 x float> %acc_u0_7)
  %acc_u0_7_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_7, <8 x float> %acc_u0_7_k0_m)
  br label %ck0j7_end
ck0j7_skip:
  br label %ck0j7_end
ck0j7_end:
  %acc_u0_7_k0 = phi <8 x float> [ %acc_u0_7_k0_own, %ck0j7_live ], [ %acc_u0_7, %ck0j7_skip ]
  %sbu_u0_k1 = load i32, ptr addrspace(3) %s_scale_rd1_u0, align 4
  %sb_u0_k1 = bitcast i32 %sbu_u0_k1 to <2 x half>
  %scale2_u0_k1 = shufflevector <2 x half> %sb_u0_k1, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %bias2_u0_k1 = shufflevector <2 x half> %sb_u0_k1, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %p0_u0_k1_0 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_0, i32 1684300900, i32 17104900)
  %p1_u0_k1_0 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_0, i32 1684300900, i32 50790918)
  %p0h_u0_k1_0 = bitcast i32 %p0_u0_k1_0 to <2 x half>
  %p1h_u0_k1_0 = bitcast i32 %p1_u0_k1_0 to <2 x half>
  %q0_u0_k1_0 = fadd <2 x half> %p0h_u0_k1_0, %magic2
  %q1_u0_k1_0 = fadd <2 x half> %p1h_u0_k1_0, %magic2
  %h0_u0_k1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k1_0, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %h1_u0_k1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k1_0, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %u0_u0_k1_0 = bitcast <2 x half> %h0_u0_k1_0 to i32
  %u1_u0_k1_0 = bitcast <2 x half> %h1_u0_k1_0 to i32
  %pu0_u0_k1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_0 = insertelement <8 x i32> poison, i32 %u0_u0_k1_0, i32 0
  %aown_u0_k1_1 = insertelement <8 x i32> %aown_u0_k1_0, i32 %u1_u0_k1_0, i32 1
  %apeer_u0_k1_0 = insertelement <8 x i32> poison, i32 %pu0_u0_k1_0, i32 0
  %apeer_u0_k1_1 = insertelement <8 x i32> %apeer_u0_k1_0, i32 %pu1_u0_k1_0, i32 1
  %p0_u0_k1_1 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_1, i32 1684300900, i32 17104900)
  %p1_u0_k1_1 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_1, i32 1684300900, i32 50790918)
  %p0h_u0_k1_1 = bitcast i32 %p0_u0_k1_1 to <2 x half>
  %p1h_u0_k1_1 = bitcast i32 %p1_u0_k1_1 to <2 x half>
  %q0_u0_k1_1 = fadd <2 x half> %p0h_u0_k1_1, %magic2
  %q1_u0_k1_1 = fadd <2 x half> %p1h_u0_k1_1, %magic2
  %h0_u0_k1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k1_1, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %h1_u0_k1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k1_1, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %u0_u0_k1_1 = bitcast <2 x half> %h0_u0_k1_1 to i32
  %u1_u0_k1_1 = bitcast <2 x half> %h1_u0_k1_1 to i32
  %pu0_u0_k1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_2 = insertelement <8 x i32> %aown_u0_k1_1, i32 %u0_u0_k1_1, i32 2
  %aown_u0_k1_3 = insertelement <8 x i32> %aown_u0_k1_2, i32 %u1_u0_k1_1, i32 3
  %apeer_u0_k1_2 = insertelement <8 x i32> %apeer_u0_k1_1, i32 %pu0_u0_k1_1, i32 2
  %apeer_u0_k1_3 = insertelement <8 x i32> %apeer_u0_k1_2, i32 %pu1_u0_k1_1, i32 3
  %p0_u0_k1_2 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_2, i32 1684300900, i32 17104900)
  %p1_u0_k1_2 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_2, i32 1684300900, i32 50790918)
  %p0h_u0_k1_2 = bitcast i32 %p0_u0_k1_2 to <2 x half>
  %p1h_u0_k1_2 = bitcast i32 %p1_u0_k1_2 to <2 x half>
  %q0_u0_k1_2 = fadd <2 x half> %p0h_u0_k1_2, %magic2
  %q1_u0_k1_2 = fadd <2 x half> %p1h_u0_k1_2, %magic2
  %h0_u0_k1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k1_2, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %h1_u0_k1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k1_2, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %u0_u0_k1_2 = bitcast <2 x half> %h0_u0_k1_2 to i32
  %u1_u0_k1_2 = bitcast <2 x half> %h1_u0_k1_2 to i32
  %pu0_u0_k1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_4 = insertelement <8 x i32> %aown_u0_k1_3, i32 %u0_u0_k1_2, i32 4
  %aown_u0_k1_5 = insertelement <8 x i32> %aown_u0_k1_4, i32 %u1_u0_k1_2, i32 5
  %apeer_u0_k1_4 = insertelement <8 x i32> %apeer_u0_k1_3, i32 %pu0_u0_k1_2, i32 4
  %apeer_u0_k1_5 = insertelement <8 x i32> %apeer_u0_k1_4, i32 %pu1_u0_k1_2, i32 5
  %p0_u0_k1_3 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_3, i32 1684300900, i32 17104900)
  %p1_u0_k1_3 = call i32 @llvm.amdgcn.perm(i32 %rw1_u0_3, i32 1684300900, i32 50790918)
  %p0h_u0_k1_3 = bitcast i32 %p0_u0_k1_3 to <2 x half>
  %p1h_u0_k1_3 = bitcast i32 %p1_u0_k1_3 to <2 x half>
  %q0_u0_k1_3 = fadd <2 x half> %p0h_u0_k1_3, %magic2
  %q1_u0_k1_3 = fadd <2 x half> %p1h_u0_k1_3, %magic2
  %h0_u0_k1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_u0_k1_3, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %h1_u0_k1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_u0_k1_3, <2 x half> %scale2_u0_k1, <2 x half> %bias2_u0_k1)
  %u0_u0_k1_3 = bitcast <2 x half> %h0_u0_k1_3 to i32
  %u1_u0_k1_3 = bitcast <2 x half> %h1_u0_k1_3 to i32
  %pu0_u0_k1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_u0_k1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_u0_k1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_u0_k1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_6 = insertelement <8 x i32> %aown_u0_k1_5, i32 %u0_u0_k1_3, i32 6
  %aown_u0_k1_7 = insertelement <8 x i32> %aown_u0_k1_6, i32 %u1_u0_k1_3, i32 7
  %apeer_u0_k1_6 = insertelement <8 x i32> %apeer_u0_k1_5, i32 %pu0_u0_k1_3, i32 6
  %apeer_u0_k1_7 = insertelement <8 x i32> %apeer_u0_k1_6, i32 %pu1_u0_k1_3, i32 7
  %a_lo_u0_k1 = bitcast <8 x i32> %aown_u0_k1_7 to <16 x half>
  %a_hi_u0_k1 = bitcast <8 x i32> %apeer_u0_k1_7 to <16 x half>
  br i1 %jlgt0, label %ck1j0_live, label %ck1j0_skip
ck1j0_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_0_0 = add i32 %b_first_base, 17472
  %bptr_k1_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_0_0
  %bv_k1_0_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_0_0, align 16
  %boff_k1_0_1 = add i32 %b_first_base, 19536
  %bptr_k1_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_0_1
  %bv_k1_0_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_0_1, align 16
  %boff_k1_0_2 = add i32 %b_second_base, 17472
  %bptr_k1_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_0_2
  %bv_k1_0_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_0_2, align 16
  %boff_k1_0_3 = add i32 %b_second_base, 19536
  %bptr_k1_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_0_3
  %bv_k1_0_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_0_3, align 16
  %blo_u_k1_0 = shufflevector <4 x i32> %bv_k1_0_0, <4 x i32> %bv_k1_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_0 = shufflevector <4 x i32> %bv_k1_0_2, <4 x i32> %bv_k1_0_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_0 = bitcast <8 x i32> %blo_u_k1_0 to <16 x half>
  %b_hi_k1_0 = bitcast <8 x i32> %bhi_u_k1_0 to <16 x half>
  %acc_u0_0_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_0, <8 x float> %acc_u0_0_k0)
  %acc_u0_0_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_0, <8 x float> %acc_u0_0_k1_m)
  br label %ck1j0_end
ck1j0_skip:
  br label %ck1j0_end
ck1j0_end:
  %acc_u0_0_k1 = phi <8 x float> [ %acc_u0_0_k1_own, %ck1j0_live ], [ %acc_u0_0_k0, %ck1j0_skip ]
  br i1 %jlgt1, label %ck1j1_live, label %ck1j1_skip
ck1j1_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_1_0 = add i32 %b_first_base, 17728
  %bptr_k1_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_1_0
  %bv_k1_1_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_1_0, align 16
  %boff_k1_1_1 = add i32 %b_first_base, 19792
  %bptr_k1_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_1_1
  %bv_k1_1_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_1_1, align 16
  %boff_k1_1_2 = add i32 %b_second_base, 17728
  %bptr_k1_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_1_2
  %bv_k1_1_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_1_2, align 16
  %boff_k1_1_3 = add i32 %b_second_base, 19792
  %bptr_k1_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_1_3
  %bv_k1_1_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_1_3, align 16
  %blo_u_k1_1 = shufflevector <4 x i32> %bv_k1_1_0, <4 x i32> %bv_k1_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_1 = shufflevector <4 x i32> %bv_k1_1_2, <4 x i32> %bv_k1_1_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_1 = bitcast <8 x i32> %blo_u_k1_1 to <16 x half>
  %b_hi_k1_1 = bitcast <8 x i32> %bhi_u_k1_1 to <16 x half>
  %acc_u0_1_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_1, <8 x float> %acc_u0_1_k0)
  %acc_u0_1_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_1, <8 x float> %acc_u0_1_k1_m)
  br label %ck1j1_end
ck1j1_skip:
  br label %ck1j1_end
ck1j1_end:
  %acc_u0_1_k1 = phi <8 x float> [ %acc_u0_1_k1_own, %ck1j1_live ], [ %acc_u0_1_k0, %ck1j1_skip ]
  br i1 %jlgt2, label %ck1j2_live, label %ck1j2_skip
ck1j2_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_2_0 = add i32 %b_first_base, 17984
  %bptr_k1_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_2_0
  %bv_k1_2_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_2_0, align 16
  %boff_k1_2_1 = add i32 %b_first_base, 20048
  %bptr_k1_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_2_1
  %bv_k1_2_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_2_1, align 16
  %boff_k1_2_2 = add i32 %b_second_base, 17984
  %bptr_k1_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_2_2
  %bv_k1_2_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_2_2, align 16
  %boff_k1_2_3 = add i32 %b_second_base, 20048
  %bptr_k1_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_2_3
  %bv_k1_2_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_2_3, align 16
  %blo_u_k1_2 = shufflevector <4 x i32> %bv_k1_2_0, <4 x i32> %bv_k1_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_2 = shufflevector <4 x i32> %bv_k1_2_2, <4 x i32> %bv_k1_2_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_2 = bitcast <8 x i32> %blo_u_k1_2 to <16 x half>
  %b_hi_k1_2 = bitcast <8 x i32> %bhi_u_k1_2 to <16 x half>
  %acc_u0_2_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_2, <8 x float> %acc_u0_2_k0)
  %acc_u0_2_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_2, <8 x float> %acc_u0_2_k1_m)
  br label %ck1j2_end
ck1j2_skip:
  br label %ck1j2_end
ck1j2_end:
  %acc_u0_2_k1 = phi <8 x float> [ %acc_u0_2_k1_own, %ck1j2_live ], [ %acc_u0_2_k0, %ck1j2_skip ]
  br i1 %jlgt3, label %ck1j3_live, label %ck1j3_skip
ck1j3_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_3_0 = add i32 %b_first_base, 18240
  %bptr_k1_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_3_0
  %bv_k1_3_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_3_0, align 16
  %boff_k1_3_1 = add i32 %b_first_base, 20304
  %bptr_k1_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_3_1
  %bv_k1_3_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_3_1, align 16
  %boff_k1_3_2 = add i32 %b_second_base, 18240
  %bptr_k1_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_3_2
  %bv_k1_3_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_3_2, align 16
  %boff_k1_3_3 = add i32 %b_second_base, 20304
  %bptr_k1_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_3_3
  %bv_k1_3_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_3_3, align 16
  %blo_u_k1_3 = shufflevector <4 x i32> %bv_k1_3_0, <4 x i32> %bv_k1_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_3 = shufflevector <4 x i32> %bv_k1_3_2, <4 x i32> %bv_k1_3_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_3 = bitcast <8 x i32> %blo_u_k1_3 to <16 x half>
  %b_hi_k1_3 = bitcast <8 x i32> %bhi_u_k1_3 to <16 x half>
  %acc_u0_3_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_3, <8 x float> %acc_u0_3_k0)
  %acc_u0_3_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_3, <8 x float> %acc_u0_3_k1_m)
  br label %ck1j3_end
ck1j3_skip:
  br label %ck1j3_end
ck1j3_end:
  %acc_u0_3_k1 = phi <8 x float> [ %acc_u0_3_k1_own, %ck1j3_live ], [ %acc_u0_3_k0, %ck1j3_skip ]
  br i1 %jlgt4, label %ck1j4_live, label %ck1j4_skip
ck1j4_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_4_0 = add i32 %b_first_base, 18496
  %bptr_k1_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_4_0
  %bv_k1_4_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_4_0, align 16
  %boff_k1_4_1 = add i32 %b_first_base, 20560
  %bptr_k1_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_4_1
  %bv_k1_4_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_4_1, align 16
  %boff_k1_4_2 = add i32 %b_second_base, 18496
  %bptr_k1_4_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_4_2
  %bv_k1_4_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_4_2, align 16
  %boff_k1_4_3 = add i32 %b_second_base, 20560
  %bptr_k1_4_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_4_3
  %bv_k1_4_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_4_3, align 16
  %blo_u_k1_4 = shufflevector <4 x i32> %bv_k1_4_0, <4 x i32> %bv_k1_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_4 = shufflevector <4 x i32> %bv_k1_4_2, <4 x i32> %bv_k1_4_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_4 = bitcast <8 x i32> %blo_u_k1_4 to <16 x half>
  %b_hi_k1_4 = bitcast <8 x i32> %bhi_u_k1_4 to <16 x half>
  %acc_u0_4_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_4, <8 x float> %acc_u0_4_k0)
  %acc_u0_4_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_4, <8 x float> %acc_u0_4_k1_m)
  br label %ck1j4_end
ck1j4_skip:
  br label %ck1j4_end
ck1j4_end:
  %acc_u0_4_k1 = phi <8 x float> [ %acc_u0_4_k1_own, %ck1j4_live ], [ %acc_u0_4_k0, %ck1j4_skip ]
  br i1 %jlgt5, label %ck1j5_live, label %ck1j5_skip
ck1j5_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_5_0 = add i32 %b_first_base, 18752
  %bptr_k1_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_5_0
  %bv_k1_5_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_5_0, align 16
  %boff_k1_5_1 = add i32 %b_first_base, 20816
  %bptr_k1_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_5_1
  %bv_k1_5_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_5_1, align 16
  %boff_k1_5_2 = add i32 %b_second_base, 18752
  %bptr_k1_5_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_5_2
  %bv_k1_5_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_5_2, align 16
  %boff_k1_5_3 = add i32 %b_second_base, 20816
  %bptr_k1_5_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_5_3
  %bv_k1_5_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_5_3, align 16
  %blo_u_k1_5 = shufflevector <4 x i32> %bv_k1_5_0, <4 x i32> %bv_k1_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_5 = shufflevector <4 x i32> %bv_k1_5_2, <4 x i32> %bv_k1_5_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_5 = bitcast <8 x i32> %blo_u_k1_5 to <16 x half>
  %b_hi_k1_5 = bitcast <8 x i32> %bhi_u_k1_5 to <16 x half>
  %acc_u0_5_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_5, <8 x float> %acc_u0_5_k0)
  %acc_u0_5_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_5, <8 x float> %acc_u0_5_k1_m)
  br label %ck1j5_end
ck1j5_skip:
  br label %ck1j5_end
ck1j5_end:
  %acc_u0_5_k1 = phi <8 x float> [ %acc_u0_5_k1_own, %ck1j5_live ], [ %acc_u0_5_k0, %ck1j5_skip ]
  br i1 %jlgt6, label %ck1j6_live, label %ck1j6_skip
ck1j6_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_6_0 = add i32 %b_first_base, 19008
  %bptr_k1_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_6_0
  %bv_k1_6_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_6_0, align 16
  %boff_k1_6_1 = add i32 %b_first_base, 21072
  %bptr_k1_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_6_1
  %bv_k1_6_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_6_1, align 16
  %boff_k1_6_2 = add i32 %b_second_base, 19008
  %bptr_k1_6_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_6_2
  %bv_k1_6_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_6_2, align 16
  %boff_k1_6_3 = add i32 %b_second_base, 21072
  %bptr_k1_6_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_6_3
  %bv_k1_6_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_6_3, align 16
  %blo_u_k1_6 = shufflevector <4 x i32> %bv_k1_6_0, <4 x i32> %bv_k1_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_6 = shufflevector <4 x i32> %bv_k1_6_2, <4 x i32> %bv_k1_6_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_6 = bitcast <8 x i32> %blo_u_k1_6 to <16 x half>
  %b_hi_k1_6 = bitcast <8 x i32> %bhi_u_k1_6 to <16 x half>
  %acc_u0_6_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_6, <8 x float> %acc_u0_6_k0)
  %acc_u0_6_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_6, <8 x float> %acc_u0_6_k1_m)
  br label %ck1j6_end
ck1j6_skip:
  br label %ck1j6_end
ck1j6_end:
  %acc_u0_6_k1 = phi <8 x float> [ %acc_u0_6_k1_own, %ck1j6_live ], [ %acc_u0_6_k0, %ck1j6_skip ]
  br i1 %jlgt7, label %ck1j7_live, label %ck1j7_skip
ck1j7_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %boff_k1_7_0 = add i32 %b_first_base, 19264
  %bptr_k1_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_7_0
  %bv_k1_7_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1_7_0, align 16
  %boff_k1_7_1 = add i32 %b_first_base, 21328
  %bptr_k1_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_7_1
  %bv_k1_7_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1_7_1, align 16
  %boff_k1_7_2 = add i32 %b_second_base, 19264
  %bptr_k1_7_2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_7_2
  %bv_k1_7_2 = load <4 x i32>, ptr addrspace(3) %bptr_k1_7_2, align 16
  %boff_k1_7_3 = add i32 %b_second_base, 21328
  %bptr_k1_7_3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_lds, i32 %boff_k1_7_3
  %bv_k1_7_3 = load <4 x i32>, ptr addrspace(3) %bptr_k1_7_3, align 16
  %blo_u_k1_7 = shufflevector <4 x i32> %bv_k1_7_0, <4 x i32> %bv_k1_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bhi_u_k1_7 = shufflevector <4 x i32> %bv_k1_7_2, <4 x i32> %bv_k1_7_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_7 = bitcast <8 x i32> %blo_u_k1_7 to <16 x half>
  %b_hi_k1_7 = bitcast <8 x i32> %bhi_u_k1_7 to <16 x half>
  %acc_u0_7_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_7, <8 x float> %acc_u0_7_k0)
  %acc_u0_7_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_7, <8 x float> %acc_u0_7_k1_m)
  br label %ck1j7_end
ck1j7_skip:
  br label %ck1j7_end
ck1j7_end:
  %acc_u0_7_k1 = phi <8 x float> [ %acc_u0_7_k1_own, %ck1j7_live ], [ %acc_u0_7_k0, %ck1j7_skip ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  br label %stage_latch
stage_latch:
  br i1 %has_next, label %stage_loop, label %epilogue
epilogue:
  %eacc_u0_0 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_0_k1, %stage_latch ]
  %eacc_u0_1 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_1_k1, %stage_latch ]
  %eacc_u0_2 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_2_k1, %stage_latch ]
  %eacc_u0_3 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_3_k1, %stage_latch ]
  %eacc_u0_4 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_4_k1, %stage_latch ]
  %eacc_u0_5 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_5_k1, %stage_latch ]
  %eacc_u0_6 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_6_k1, %stage_latch ]
  %eacc_u0_7 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_7_k1, %stage_latch ]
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
  %ecol_b0 = add i32 %col0, 0
  %ecol0 = add i32 %ecol_b0, %sub_lane
  %ecol_n0 = icmp slt i32 %ecol0, %n
  %ecol_ok0 = and i1 %jlgt0, %ecol_n0
  %ecol64_0 = zext i32 %ecol0 to i64
  br i1 %ecol_ok0, label %epi_j0, label %epi_j0_end
epi_j0:
  br i1 %efull_u0, label %epi_fast_0_0, label %epi_slow_0_0
epi_fast_0_0:
  %efidx_0_0_0 = add i64 %eyrow_u0_0, %ecol64_0
  %efptr_0_0_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_0
  %efval_0_0_0 = extractelement <8 x float> %eacc_u0_0, i32 0
  %efval_0_0_0_h = fptrunc float %efval_0_0_0 to half
  store half %efval_0_0_0_h, ptr addrspace(1) %efptr_0_0_0, align 2
  %efidx_0_0_1 = add i64 %efidx_0_0_0, %n2_64
  %efptr_0_0_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_1
  %efval_0_0_1 = extractelement <8 x float> %eacc_u0_0, i32 1
  %efval_0_0_1_h = fptrunc float %efval_0_0_1 to half
  store half %efval_0_0_1_h, ptr addrspace(1) %efptr_0_0_1, align 2
  %efidx_0_0_2 = add i64 %efidx_0_0_1, %n2_64
  %efptr_0_0_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_2
  %efval_0_0_2 = extractelement <8 x float> %eacc_u0_0, i32 2
  %efval_0_0_2_h = fptrunc float %efval_0_0_2 to half
  store half %efval_0_0_2_h, ptr addrspace(1) %efptr_0_0_2, align 2
  %efidx_0_0_3 = add i64 %efidx_0_0_2, %n2_64
  %efptr_0_0_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_3
  %efval_0_0_3 = extractelement <8 x float> %eacc_u0_0, i32 3
  %efval_0_0_3_h = fptrunc float %efval_0_0_3 to half
  store half %efval_0_0_3_h, ptr addrspace(1) %efptr_0_0_3, align 2
  %efidx_0_0_4 = add i64 %efidx_0_0_3, %n2_64
  %efptr_0_0_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_4
  %efval_0_0_4 = extractelement <8 x float> %eacc_u0_0, i32 4
  %efval_0_0_4_h = fptrunc float %efval_0_0_4 to half
  store half %efval_0_0_4_h, ptr addrspace(1) %efptr_0_0_4, align 2
  %efidx_0_0_5 = add i64 %efidx_0_0_4, %n2_64
  %efptr_0_0_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_5
  %efval_0_0_5 = extractelement <8 x float> %eacc_u0_0, i32 5
  %efval_0_0_5_h = fptrunc float %efval_0_0_5 to half
  store half %efval_0_0_5_h, ptr addrspace(1) %efptr_0_0_5, align 2
  %efidx_0_0_6 = add i64 %efidx_0_0_5, %n2_64
  %efptr_0_0_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_6
  %efval_0_0_6 = extractelement <8 x float> %eacc_u0_0, i32 6
  %efval_0_0_6_h = fptrunc float %efval_0_0_6 to half
  store half %efval_0_0_6_h, ptr addrspace(1) %efptr_0_0_6, align 2
  %efidx_0_0_7 = add i64 %efidx_0_0_6, %n2_64
  %efptr_0_0_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_0_7
  %efval_0_0_7 = extractelement <8 x float> %eacc_u0_0, i32 7
  %efval_0_0_7_h = fptrunc float %efval_0_0_7 to half
  store half %efval_0_0_7_h, ptr addrspace(1) %efptr_0_0_7, align 2
  br label %epi_u_end_0_0
epi_slow_0_0:
  %er_0_0_0 = add i32 %erow_h, 0
  %erok_0_0_0 = icmp slt i32 %er_0_0_0, %m
  br i1 %erok_0_0_0, label %epi_s_0_0_0, label %epi_n_0_0_0
epi_s_0_0_0:
  %er64_0_0_0 = zext i32 %er_0_0_0 to i64
  %eyrow_0_0_0 = mul i64 %er64_0_0_0, %n64
  %eyidx_0_0_0 = add i64 %eyrow_0_0_0, %ecol64_0
  %eyptr_0_0_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_0
  %eval_0_0_0 = extractelement <8 x float> %eacc_u0_0, i32 0
  %eval_0_0_0_h = fptrunc float %eval_0_0_0 to half
  store half %eval_0_0_0_h, ptr addrspace(1) %eyptr_0_0_0, align 2
  br label %epi_n_0_0_0
epi_n_0_0_0:
  %er_0_0_1 = add i32 %erow_h, 2
  %erok_0_0_1 = icmp slt i32 %er_0_0_1, %m
  br i1 %erok_0_0_1, label %epi_s_0_0_1, label %epi_n_0_0_1
epi_s_0_0_1:
  %er64_0_0_1 = zext i32 %er_0_0_1 to i64
  %eyrow_0_0_1 = mul i64 %er64_0_0_1, %n64
  %eyidx_0_0_1 = add i64 %eyrow_0_0_1, %ecol64_0
  %eyptr_0_0_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_1
  %eval_0_0_1 = extractelement <8 x float> %eacc_u0_0, i32 1
  %eval_0_0_1_h = fptrunc float %eval_0_0_1 to half
  store half %eval_0_0_1_h, ptr addrspace(1) %eyptr_0_0_1, align 2
  br label %epi_n_0_0_1
epi_n_0_0_1:
  %er_0_0_2 = add i32 %erow_h, 4
  %erok_0_0_2 = icmp slt i32 %er_0_0_2, %m
  br i1 %erok_0_0_2, label %epi_s_0_0_2, label %epi_n_0_0_2
epi_s_0_0_2:
  %er64_0_0_2 = zext i32 %er_0_0_2 to i64
  %eyrow_0_0_2 = mul i64 %er64_0_0_2, %n64
  %eyidx_0_0_2 = add i64 %eyrow_0_0_2, %ecol64_0
  %eyptr_0_0_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_2
  %eval_0_0_2 = extractelement <8 x float> %eacc_u0_0, i32 2
  %eval_0_0_2_h = fptrunc float %eval_0_0_2 to half
  store half %eval_0_0_2_h, ptr addrspace(1) %eyptr_0_0_2, align 2
  br label %epi_n_0_0_2
epi_n_0_0_2:
  %er_0_0_3 = add i32 %erow_h, 6
  %erok_0_0_3 = icmp slt i32 %er_0_0_3, %m
  br i1 %erok_0_0_3, label %epi_s_0_0_3, label %epi_n_0_0_3
epi_s_0_0_3:
  %er64_0_0_3 = zext i32 %er_0_0_3 to i64
  %eyrow_0_0_3 = mul i64 %er64_0_0_3, %n64
  %eyidx_0_0_3 = add i64 %eyrow_0_0_3, %ecol64_0
  %eyptr_0_0_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_3
  %eval_0_0_3 = extractelement <8 x float> %eacc_u0_0, i32 3
  %eval_0_0_3_h = fptrunc float %eval_0_0_3 to half
  store half %eval_0_0_3_h, ptr addrspace(1) %eyptr_0_0_3, align 2
  br label %epi_n_0_0_3
epi_n_0_0_3:
  %er_0_0_4 = add i32 %erow_h, 8
  %erok_0_0_4 = icmp slt i32 %er_0_0_4, %m
  br i1 %erok_0_0_4, label %epi_s_0_0_4, label %epi_n_0_0_4
epi_s_0_0_4:
  %er64_0_0_4 = zext i32 %er_0_0_4 to i64
  %eyrow_0_0_4 = mul i64 %er64_0_0_4, %n64
  %eyidx_0_0_4 = add i64 %eyrow_0_0_4, %ecol64_0
  %eyptr_0_0_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_4
  %eval_0_0_4 = extractelement <8 x float> %eacc_u0_0, i32 4
  %eval_0_0_4_h = fptrunc float %eval_0_0_4 to half
  store half %eval_0_0_4_h, ptr addrspace(1) %eyptr_0_0_4, align 2
  br label %epi_n_0_0_4
epi_n_0_0_4:
  %er_0_0_5 = add i32 %erow_h, 10
  %erok_0_0_5 = icmp slt i32 %er_0_0_5, %m
  br i1 %erok_0_0_5, label %epi_s_0_0_5, label %epi_n_0_0_5
epi_s_0_0_5:
  %er64_0_0_5 = zext i32 %er_0_0_5 to i64
  %eyrow_0_0_5 = mul i64 %er64_0_0_5, %n64
  %eyidx_0_0_5 = add i64 %eyrow_0_0_5, %ecol64_0
  %eyptr_0_0_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_5
  %eval_0_0_5 = extractelement <8 x float> %eacc_u0_0, i32 5
  %eval_0_0_5_h = fptrunc float %eval_0_0_5 to half
  store half %eval_0_0_5_h, ptr addrspace(1) %eyptr_0_0_5, align 2
  br label %epi_n_0_0_5
epi_n_0_0_5:
  %er_0_0_6 = add i32 %erow_h, 12
  %erok_0_0_6 = icmp slt i32 %er_0_0_6, %m
  br i1 %erok_0_0_6, label %epi_s_0_0_6, label %epi_n_0_0_6
epi_s_0_0_6:
  %er64_0_0_6 = zext i32 %er_0_0_6 to i64
  %eyrow_0_0_6 = mul i64 %er64_0_0_6, %n64
  %eyidx_0_0_6 = add i64 %eyrow_0_0_6, %ecol64_0
  %eyptr_0_0_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_6
  %eval_0_0_6 = extractelement <8 x float> %eacc_u0_0, i32 6
  %eval_0_0_6_h = fptrunc float %eval_0_0_6 to half
  store half %eval_0_0_6_h, ptr addrspace(1) %eyptr_0_0_6, align 2
  br label %epi_n_0_0_6
epi_n_0_0_6:
  %er_0_0_7 = add i32 %erow_h, 14
  %erok_0_0_7 = icmp slt i32 %er_0_0_7, %m
  br i1 %erok_0_0_7, label %epi_s_0_0_7, label %epi_n_0_0_7
epi_s_0_0_7:
  %er64_0_0_7 = zext i32 %er_0_0_7 to i64
  %eyrow_0_0_7 = mul i64 %er64_0_0_7, %n64
  %eyidx_0_0_7 = add i64 %eyrow_0_0_7, %ecol64_0
  %eyptr_0_0_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_0_7
  %eval_0_0_7 = extractelement <8 x float> %eacc_u0_0, i32 7
  %eval_0_0_7_h = fptrunc float %eval_0_0_7 to half
  store half %eval_0_0_7_h, ptr addrspace(1) %eyptr_0_0_7, align 2
  br label %epi_n_0_0_7
epi_n_0_0_7:
  br label %epi_u_end_0_0
epi_u_end_0_0:
  br label %epi_j0_end
epi_j0_end:
  %ecol_b1 = add i32 %col0, 16
  %ecol1 = add i32 %ecol_b1, %sub_lane
  %ecol_n1 = icmp slt i32 %ecol1, %n
  %ecol_ok1 = and i1 %jlgt1, %ecol_n1
  %ecol64_1 = zext i32 %ecol1 to i64
  br i1 %ecol_ok1, label %epi_j1, label %epi_j1_end
epi_j1:
  br i1 %efull_u0, label %epi_fast_0_1, label %epi_slow_0_1
epi_fast_0_1:
  %efidx_0_1_0 = add i64 %eyrow_u0_0, %ecol64_1
  %efptr_0_1_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_0
  %efval_0_1_0 = extractelement <8 x float> %eacc_u0_1, i32 0
  %efval_0_1_0_h = fptrunc float %efval_0_1_0 to half
  store half %efval_0_1_0_h, ptr addrspace(1) %efptr_0_1_0, align 2
  %efidx_0_1_1 = add i64 %efidx_0_1_0, %n2_64
  %efptr_0_1_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_1
  %efval_0_1_1 = extractelement <8 x float> %eacc_u0_1, i32 1
  %efval_0_1_1_h = fptrunc float %efval_0_1_1 to half
  store half %efval_0_1_1_h, ptr addrspace(1) %efptr_0_1_1, align 2
  %efidx_0_1_2 = add i64 %efidx_0_1_1, %n2_64
  %efptr_0_1_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_2
  %efval_0_1_2 = extractelement <8 x float> %eacc_u0_1, i32 2
  %efval_0_1_2_h = fptrunc float %efval_0_1_2 to half
  store half %efval_0_1_2_h, ptr addrspace(1) %efptr_0_1_2, align 2
  %efidx_0_1_3 = add i64 %efidx_0_1_2, %n2_64
  %efptr_0_1_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_3
  %efval_0_1_3 = extractelement <8 x float> %eacc_u0_1, i32 3
  %efval_0_1_3_h = fptrunc float %efval_0_1_3 to half
  store half %efval_0_1_3_h, ptr addrspace(1) %efptr_0_1_3, align 2
  %efidx_0_1_4 = add i64 %efidx_0_1_3, %n2_64
  %efptr_0_1_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_4
  %efval_0_1_4 = extractelement <8 x float> %eacc_u0_1, i32 4
  %efval_0_1_4_h = fptrunc float %efval_0_1_4 to half
  store half %efval_0_1_4_h, ptr addrspace(1) %efptr_0_1_4, align 2
  %efidx_0_1_5 = add i64 %efidx_0_1_4, %n2_64
  %efptr_0_1_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_5
  %efval_0_1_5 = extractelement <8 x float> %eacc_u0_1, i32 5
  %efval_0_1_5_h = fptrunc float %efval_0_1_5 to half
  store half %efval_0_1_5_h, ptr addrspace(1) %efptr_0_1_5, align 2
  %efidx_0_1_6 = add i64 %efidx_0_1_5, %n2_64
  %efptr_0_1_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_6
  %efval_0_1_6 = extractelement <8 x float> %eacc_u0_1, i32 6
  %efval_0_1_6_h = fptrunc float %efval_0_1_6 to half
  store half %efval_0_1_6_h, ptr addrspace(1) %efptr_0_1_6, align 2
  %efidx_0_1_7 = add i64 %efidx_0_1_6, %n2_64
  %efptr_0_1_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_1_7
  %efval_0_1_7 = extractelement <8 x float> %eacc_u0_1, i32 7
  %efval_0_1_7_h = fptrunc float %efval_0_1_7 to half
  store half %efval_0_1_7_h, ptr addrspace(1) %efptr_0_1_7, align 2
  br label %epi_u_end_0_1
epi_slow_0_1:
  %er_0_1_0 = add i32 %erow_h, 0
  %erok_0_1_0 = icmp slt i32 %er_0_1_0, %m
  br i1 %erok_0_1_0, label %epi_s_0_1_0, label %epi_n_0_1_0
epi_s_0_1_0:
  %er64_0_1_0 = zext i32 %er_0_1_0 to i64
  %eyrow_0_1_0 = mul i64 %er64_0_1_0, %n64
  %eyidx_0_1_0 = add i64 %eyrow_0_1_0, %ecol64_1
  %eyptr_0_1_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_0
  %eval_0_1_0 = extractelement <8 x float> %eacc_u0_1, i32 0
  %eval_0_1_0_h = fptrunc float %eval_0_1_0 to half
  store half %eval_0_1_0_h, ptr addrspace(1) %eyptr_0_1_0, align 2
  br label %epi_n_0_1_0
epi_n_0_1_0:
  %er_0_1_1 = add i32 %erow_h, 2
  %erok_0_1_1 = icmp slt i32 %er_0_1_1, %m
  br i1 %erok_0_1_1, label %epi_s_0_1_1, label %epi_n_0_1_1
epi_s_0_1_1:
  %er64_0_1_1 = zext i32 %er_0_1_1 to i64
  %eyrow_0_1_1 = mul i64 %er64_0_1_1, %n64
  %eyidx_0_1_1 = add i64 %eyrow_0_1_1, %ecol64_1
  %eyptr_0_1_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_1
  %eval_0_1_1 = extractelement <8 x float> %eacc_u0_1, i32 1
  %eval_0_1_1_h = fptrunc float %eval_0_1_1 to half
  store half %eval_0_1_1_h, ptr addrspace(1) %eyptr_0_1_1, align 2
  br label %epi_n_0_1_1
epi_n_0_1_1:
  %er_0_1_2 = add i32 %erow_h, 4
  %erok_0_1_2 = icmp slt i32 %er_0_1_2, %m
  br i1 %erok_0_1_2, label %epi_s_0_1_2, label %epi_n_0_1_2
epi_s_0_1_2:
  %er64_0_1_2 = zext i32 %er_0_1_2 to i64
  %eyrow_0_1_2 = mul i64 %er64_0_1_2, %n64
  %eyidx_0_1_2 = add i64 %eyrow_0_1_2, %ecol64_1
  %eyptr_0_1_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_2
  %eval_0_1_2 = extractelement <8 x float> %eacc_u0_1, i32 2
  %eval_0_1_2_h = fptrunc float %eval_0_1_2 to half
  store half %eval_0_1_2_h, ptr addrspace(1) %eyptr_0_1_2, align 2
  br label %epi_n_0_1_2
epi_n_0_1_2:
  %er_0_1_3 = add i32 %erow_h, 6
  %erok_0_1_3 = icmp slt i32 %er_0_1_3, %m
  br i1 %erok_0_1_3, label %epi_s_0_1_3, label %epi_n_0_1_3
epi_s_0_1_3:
  %er64_0_1_3 = zext i32 %er_0_1_3 to i64
  %eyrow_0_1_3 = mul i64 %er64_0_1_3, %n64
  %eyidx_0_1_3 = add i64 %eyrow_0_1_3, %ecol64_1
  %eyptr_0_1_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_3
  %eval_0_1_3 = extractelement <8 x float> %eacc_u0_1, i32 3
  %eval_0_1_3_h = fptrunc float %eval_0_1_3 to half
  store half %eval_0_1_3_h, ptr addrspace(1) %eyptr_0_1_3, align 2
  br label %epi_n_0_1_3
epi_n_0_1_3:
  %er_0_1_4 = add i32 %erow_h, 8
  %erok_0_1_4 = icmp slt i32 %er_0_1_4, %m
  br i1 %erok_0_1_4, label %epi_s_0_1_4, label %epi_n_0_1_4
epi_s_0_1_4:
  %er64_0_1_4 = zext i32 %er_0_1_4 to i64
  %eyrow_0_1_4 = mul i64 %er64_0_1_4, %n64
  %eyidx_0_1_4 = add i64 %eyrow_0_1_4, %ecol64_1
  %eyptr_0_1_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_4
  %eval_0_1_4 = extractelement <8 x float> %eacc_u0_1, i32 4
  %eval_0_1_4_h = fptrunc float %eval_0_1_4 to half
  store half %eval_0_1_4_h, ptr addrspace(1) %eyptr_0_1_4, align 2
  br label %epi_n_0_1_4
epi_n_0_1_4:
  %er_0_1_5 = add i32 %erow_h, 10
  %erok_0_1_5 = icmp slt i32 %er_0_1_5, %m
  br i1 %erok_0_1_5, label %epi_s_0_1_5, label %epi_n_0_1_5
epi_s_0_1_5:
  %er64_0_1_5 = zext i32 %er_0_1_5 to i64
  %eyrow_0_1_5 = mul i64 %er64_0_1_5, %n64
  %eyidx_0_1_5 = add i64 %eyrow_0_1_5, %ecol64_1
  %eyptr_0_1_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_5
  %eval_0_1_5 = extractelement <8 x float> %eacc_u0_1, i32 5
  %eval_0_1_5_h = fptrunc float %eval_0_1_5 to half
  store half %eval_0_1_5_h, ptr addrspace(1) %eyptr_0_1_5, align 2
  br label %epi_n_0_1_5
epi_n_0_1_5:
  %er_0_1_6 = add i32 %erow_h, 12
  %erok_0_1_6 = icmp slt i32 %er_0_1_6, %m
  br i1 %erok_0_1_6, label %epi_s_0_1_6, label %epi_n_0_1_6
epi_s_0_1_6:
  %er64_0_1_6 = zext i32 %er_0_1_6 to i64
  %eyrow_0_1_6 = mul i64 %er64_0_1_6, %n64
  %eyidx_0_1_6 = add i64 %eyrow_0_1_6, %ecol64_1
  %eyptr_0_1_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_6
  %eval_0_1_6 = extractelement <8 x float> %eacc_u0_1, i32 6
  %eval_0_1_6_h = fptrunc float %eval_0_1_6 to half
  store half %eval_0_1_6_h, ptr addrspace(1) %eyptr_0_1_6, align 2
  br label %epi_n_0_1_6
epi_n_0_1_6:
  %er_0_1_7 = add i32 %erow_h, 14
  %erok_0_1_7 = icmp slt i32 %er_0_1_7, %m
  br i1 %erok_0_1_7, label %epi_s_0_1_7, label %epi_n_0_1_7
epi_s_0_1_7:
  %er64_0_1_7 = zext i32 %er_0_1_7 to i64
  %eyrow_0_1_7 = mul i64 %er64_0_1_7, %n64
  %eyidx_0_1_7 = add i64 %eyrow_0_1_7, %ecol64_1
  %eyptr_0_1_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_1_7
  %eval_0_1_7 = extractelement <8 x float> %eacc_u0_1, i32 7
  %eval_0_1_7_h = fptrunc float %eval_0_1_7 to half
  store half %eval_0_1_7_h, ptr addrspace(1) %eyptr_0_1_7, align 2
  br label %epi_n_0_1_7
epi_n_0_1_7:
  br label %epi_u_end_0_1
epi_u_end_0_1:
  br label %epi_j1_end
epi_j1_end:
  %ecol_b2 = add i32 %col0, 32
  %ecol2 = add i32 %ecol_b2, %sub_lane
  %ecol_n2 = icmp slt i32 %ecol2, %n
  %ecol_ok2 = and i1 %jlgt2, %ecol_n2
  %ecol64_2 = zext i32 %ecol2 to i64
  br i1 %ecol_ok2, label %epi_j2, label %epi_j2_end
epi_j2:
  br i1 %efull_u0, label %epi_fast_0_2, label %epi_slow_0_2
epi_fast_0_2:
  %efidx_0_2_0 = add i64 %eyrow_u0_0, %ecol64_2
  %efptr_0_2_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_0
  %efval_0_2_0 = extractelement <8 x float> %eacc_u0_2, i32 0
  %efval_0_2_0_h = fptrunc float %efval_0_2_0 to half
  store half %efval_0_2_0_h, ptr addrspace(1) %efptr_0_2_0, align 2
  %efidx_0_2_1 = add i64 %efidx_0_2_0, %n2_64
  %efptr_0_2_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_1
  %efval_0_2_1 = extractelement <8 x float> %eacc_u0_2, i32 1
  %efval_0_2_1_h = fptrunc float %efval_0_2_1 to half
  store half %efval_0_2_1_h, ptr addrspace(1) %efptr_0_2_1, align 2
  %efidx_0_2_2 = add i64 %efidx_0_2_1, %n2_64
  %efptr_0_2_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_2
  %efval_0_2_2 = extractelement <8 x float> %eacc_u0_2, i32 2
  %efval_0_2_2_h = fptrunc float %efval_0_2_2 to half
  store half %efval_0_2_2_h, ptr addrspace(1) %efptr_0_2_2, align 2
  %efidx_0_2_3 = add i64 %efidx_0_2_2, %n2_64
  %efptr_0_2_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_3
  %efval_0_2_3 = extractelement <8 x float> %eacc_u0_2, i32 3
  %efval_0_2_3_h = fptrunc float %efval_0_2_3 to half
  store half %efval_0_2_3_h, ptr addrspace(1) %efptr_0_2_3, align 2
  %efidx_0_2_4 = add i64 %efidx_0_2_3, %n2_64
  %efptr_0_2_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_4
  %efval_0_2_4 = extractelement <8 x float> %eacc_u0_2, i32 4
  %efval_0_2_4_h = fptrunc float %efval_0_2_4 to half
  store half %efval_0_2_4_h, ptr addrspace(1) %efptr_0_2_4, align 2
  %efidx_0_2_5 = add i64 %efidx_0_2_4, %n2_64
  %efptr_0_2_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_5
  %efval_0_2_5 = extractelement <8 x float> %eacc_u0_2, i32 5
  %efval_0_2_5_h = fptrunc float %efval_0_2_5 to half
  store half %efval_0_2_5_h, ptr addrspace(1) %efptr_0_2_5, align 2
  %efidx_0_2_6 = add i64 %efidx_0_2_5, %n2_64
  %efptr_0_2_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_6
  %efval_0_2_6 = extractelement <8 x float> %eacc_u0_2, i32 6
  %efval_0_2_6_h = fptrunc float %efval_0_2_6 to half
  store half %efval_0_2_6_h, ptr addrspace(1) %efptr_0_2_6, align 2
  %efidx_0_2_7 = add i64 %efidx_0_2_6, %n2_64
  %efptr_0_2_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_2_7
  %efval_0_2_7 = extractelement <8 x float> %eacc_u0_2, i32 7
  %efval_0_2_7_h = fptrunc float %efval_0_2_7 to half
  store half %efval_0_2_7_h, ptr addrspace(1) %efptr_0_2_7, align 2
  br label %epi_u_end_0_2
epi_slow_0_2:
  %er_0_2_0 = add i32 %erow_h, 0
  %erok_0_2_0 = icmp slt i32 %er_0_2_0, %m
  br i1 %erok_0_2_0, label %epi_s_0_2_0, label %epi_n_0_2_0
epi_s_0_2_0:
  %er64_0_2_0 = zext i32 %er_0_2_0 to i64
  %eyrow_0_2_0 = mul i64 %er64_0_2_0, %n64
  %eyidx_0_2_0 = add i64 %eyrow_0_2_0, %ecol64_2
  %eyptr_0_2_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_0
  %eval_0_2_0 = extractelement <8 x float> %eacc_u0_2, i32 0
  %eval_0_2_0_h = fptrunc float %eval_0_2_0 to half
  store half %eval_0_2_0_h, ptr addrspace(1) %eyptr_0_2_0, align 2
  br label %epi_n_0_2_0
epi_n_0_2_0:
  %er_0_2_1 = add i32 %erow_h, 2
  %erok_0_2_1 = icmp slt i32 %er_0_2_1, %m
  br i1 %erok_0_2_1, label %epi_s_0_2_1, label %epi_n_0_2_1
epi_s_0_2_1:
  %er64_0_2_1 = zext i32 %er_0_2_1 to i64
  %eyrow_0_2_1 = mul i64 %er64_0_2_1, %n64
  %eyidx_0_2_1 = add i64 %eyrow_0_2_1, %ecol64_2
  %eyptr_0_2_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_1
  %eval_0_2_1 = extractelement <8 x float> %eacc_u0_2, i32 1
  %eval_0_2_1_h = fptrunc float %eval_0_2_1 to half
  store half %eval_0_2_1_h, ptr addrspace(1) %eyptr_0_2_1, align 2
  br label %epi_n_0_2_1
epi_n_0_2_1:
  %er_0_2_2 = add i32 %erow_h, 4
  %erok_0_2_2 = icmp slt i32 %er_0_2_2, %m
  br i1 %erok_0_2_2, label %epi_s_0_2_2, label %epi_n_0_2_2
epi_s_0_2_2:
  %er64_0_2_2 = zext i32 %er_0_2_2 to i64
  %eyrow_0_2_2 = mul i64 %er64_0_2_2, %n64
  %eyidx_0_2_2 = add i64 %eyrow_0_2_2, %ecol64_2
  %eyptr_0_2_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_2
  %eval_0_2_2 = extractelement <8 x float> %eacc_u0_2, i32 2
  %eval_0_2_2_h = fptrunc float %eval_0_2_2 to half
  store half %eval_0_2_2_h, ptr addrspace(1) %eyptr_0_2_2, align 2
  br label %epi_n_0_2_2
epi_n_0_2_2:
  %er_0_2_3 = add i32 %erow_h, 6
  %erok_0_2_3 = icmp slt i32 %er_0_2_3, %m
  br i1 %erok_0_2_3, label %epi_s_0_2_3, label %epi_n_0_2_3
epi_s_0_2_3:
  %er64_0_2_3 = zext i32 %er_0_2_3 to i64
  %eyrow_0_2_3 = mul i64 %er64_0_2_3, %n64
  %eyidx_0_2_3 = add i64 %eyrow_0_2_3, %ecol64_2
  %eyptr_0_2_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_3
  %eval_0_2_3 = extractelement <8 x float> %eacc_u0_2, i32 3
  %eval_0_2_3_h = fptrunc float %eval_0_2_3 to half
  store half %eval_0_2_3_h, ptr addrspace(1) %eyptr_0_2_3, align 2
  br label %epi_n_0_2_3
epi_n_0_2_3:
  %er_0_2_4 = add i32 %erow_h, 8
  %erok_0_2_4 = icmp slt i32 %er_0_2_4, %m
  br i1 %erok_0_2_4, label %epi_s_0_2_4, label %epi_n_0_2_4
epi_s_0_2_4:
  %er64_0_2_4 = zext i32 %er_0_2_4 to i64
  %eyrow_0_2_4 = mul i64 %er64_0_2_4, %n64
  %eyidx_0_2_4 = add i64 %eyrow_0_2_4, %ecol64_2
  %eyptr_0_2_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_4
  %eval_0_2_4 = extractelement <8 x float> %eacc_u0_2, i32 4
  %eval_0_2_4_h = fptrunc float %eval_0_2_4 to half
  store half %eval_0_2_4_h, ptr addrspace(1) %eyptr_0_2_4, align 2
  br label %epi_n_0_2_4
epi_n_0_2_4:
  %er_0_2_5 = add i32 %erow_h, 10
  %erok_0_2_5 = icmp slt i32 %er_0_2_5, %m
  br i1 %erok_0_2_5, label %epi_s_0_2_5, label %epi_n_0_2_5
epi_s_0_2_5:
  %er64_0_2_5 = zext i32 %er_0_2_5 to i64
  %eyrow_0_2_5 = mul i64 %er64_0_2_5, %n64
  %eyidx_0_2_5 = add i64 %eyrow_0_2_5, %ecol64_2
  %eyptr_0_2_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_5
  %eval_0_2_5 = extractelement <8 x float> %eacc_u0_2, i32 5
  %eval_0_2_5_h = fptrunc float %eval_0_2_5 to half
  store half %eval_0_2_5_h, ptr addrspace(1) %eyptr_0_2_5, align 2
  br label %epi_n_0_2_5
epi_n_0_2_5:
  %er_0_2_6 = add i32 %erow_h, 12
  %erok_0_2_6 = icmp slt i32 %er_0_2_6, %m
  br i1 %erok_0_2_6, label %epi_s_0_2_6, label %epi_n_0_2_6
epi_s_0_2_6:
  %er64_0_2_6 = zext i32 %er_0_2_6 to i64
  %eyrow_0_2_6 = mul i64 %er64_0_2_6, %n64
  %eyidx_0_2_6 = add i64 %eyrow_0_2_6, %ecol64_2
  %eyptr_0_2_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_6
  %eval_0_2_6 = extractelement <8 x float> %eacc_u0_2, i32 6
  %eval_0_2_6_h = fptrunc float %eval_0_2_6 to half
  store half %eval_0_2_6_h, ptr addrspace(1) %eyptr_0_2_6, align 2
  br label %epi_n_0_2_6
epi_n_0_2_6:
  %er_0_2_7 = add i32 %erow_h, 14
  %erok_0_2_7 = icmp slt i32 %er_0_2_7, %m
  br i1 %erok_0_2_7, label %epi_s_0_2_7, label %epi_n_0_2_7
epi_s_0_2_7:
  %er64_0_2_7 = zext i32 %er_0_2_7 to i64
  %eyrow_0_2_7 = mul i64 %er64_0_2_7, %n64
  %eyidx_0_2_7 = add i64 %eyrow_0_2_7, %ecol64_2
  %eyptr_0_2_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_2_7
  %eval_0_2_7 = extractelement <8 x float> %eacc_u0_2, i32 7
  %eval_0_2_7_h = fptrunc float %eval_0_2_7 to half
  store half %eval_0_2_7_h, ptr addrspace(1) %eyptr_0_2_7, align 2
  br label %epi_n_0_2_7
epi_n_0_2_7:
  br label %epi_u_end_0_2
epi_u_end_0_2:
  br label %epi_j2_end
epi_j2_end:
  %ecol_b3 = add i32 %col0, 48
  %ecol3 = add i32 %ecol_b3, %sub_lane
  %ecol_n3 = icmp slt i32 %ecol3, %n
  %ecol_ok3 = and i1 %jlgt3, %ecol_n3
  %ecol64_3 = zext i32 %ecol3 to i64
  br i1 %ecol_ok3, label %epi_j3, label %epi_j3_end
epi_j3:
  br i1 %efull_u0, label %epi_fast_0_3, label %epi_slow_0_3
epi_fast_0_3:
  %efidx_0_3_0 = add i64 %eyrow_u0_0, %ecol64_3
  %efptr_0_3_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_0
  %efval_0_3_0 = extractelement <8 x float> %eacc_u0_3, i32 0
  %efval_0_3_0_h = fptrunc float %efval_0_3_0 to half
  store half %efval_0_3_0_h, ptr addrspace(1) %efptr_0_3_0, align 2
  %efidx_0_3_1 = add i64 %efidx_0_3_0, %n2_64
  %efptr_0_3_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_1
  %efval_0_3_1 = extractelement <8 x float> %eacc_u0_3, i32 1
  %efval_0_3_1_h = fptrunc float %efval_0_3_1 to half
  store half %efval_0_3_1_h, ptr addrspace(1) %efptr_0_3_1, align 2
  %efidx_0_3_2 = add i64 %efidx_0_3_1, %n2_64
  %efptr_0_3_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_2
  %efval_0_3_2 = extractelement <8 x float> %eacc_u0_3, i32 2
  %efval_0_3_2_h = fptrunc float %efval_0_3_2 to half
  store half %efval_0_3_2_h, ptr addrspace(1) %efptr_0_3_2, align 2
  %efidx_0_3_3 = add i64 %efidx_0_3_2, %n2_64
  %efptr_0_3_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_3
  %efval_0_3_3 = extractelement <8 x float> %eacc_u0_3, i32 3
  %efval_0_3_3_h = fptrunc float %efval_0_3_3 to half
  store half %efval_0_3_3_h, ptr addrspace(1) %efptr_0_3_3, align 2
  %efidx_0_3_4 = add i64 %efidx_0_3_3, %n2_64
  %efptr_0_3_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_4
  %efval_0_3_4 = extractelement <8 x float> %eacc_u0_3, i32 4
  %efval_0_3_4_h = fptrunc float %efval_0_3_4 to half
  store half %efval_0_3_4_h, ptr addrspace(1) %efptr_0_3_4, align 2
  %efidx_0_3_5 = add i64 %efidx_0_3_4, %n2_64
  %efptr_0_3_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_5
  %efval_0_3_5 = extractelement <8 x float> %eacc_u0_3, i32 5
  %efval_0_3_5_h = fptrunc float %efval_0_3_5 to half
  store half %efval_0_3_5_h, ptr addrspace(1) %efptr_0_3_5, align 2
  %efidx_0_3_6 = add i64 %efidx_0_3_5, %n2_64
  %efptr_0_3_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_6
  %efval_0_3_6 = extractelement <8 x float> %eacc_u0_3, i32 6
  %efval_0_3_6_h = fptrunc float %efval_0_3_6 to half
  store half %efval_0_3_6_h, ptr addrspace(1) %efptr_0_3_6, align 2
  %efidx_0_3_7 = add i64 %efidx_0_3_6, %n2_64
  %efptr_0_3_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_3_7
  %efval_0_3_7 = extractelement <8 x float> %eacc_u0_3, i32 7
  %efval_0_3_7_h = fptrunc float %efval_0_3_7 to half
  store half %efval_0_3_7_h, ptr addrspace(1) %efptr_0_3_7, align 2
  br label %epi_u_end_0_3
epi_slow_0_3:
  %er_0_3_0 = add i32 %erow_h, 0
  %erok_0_3_0 = icmp slt i32 %er_0_3_0, %m
  br i1 %erok_0_3_0, label %epi_s_0_3_0, label %epi_n_0_3_0
epi_s_0_3_0:
  %er64_0_3_0 = zext i32 %er_0_3_0 to i64
  %eyrow_0_3_0 = mul i64 %er64_0_3_0, %n64
  %eyidx_0_3_0 = add i64 %eyrow_0_3_0, %ecol64_3
  %eyptr_0_3_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_0
  %eval_0_3_0 = extractelement <8 x float> %eacc_u0_3, i32 0
  %eval_0_3_0_h = fptrunc float %eval_0_3_0 to half
  store half %eval_0_3_0_h, ptr addrspace(1) %eyptr_0_3_0, align 2
  br label %epi_n_0_3_0
epi_n_0_3_0:
  %er_0_3_1 = add i32 %erow_h, 2
  %erok_0_3_1 = icmp slt i32 %er_0_3_1, %m
  br i1 %erok_0_3_1, label %epi_s_0_3_1, label %epi_n_0_3_1
epi_s_0_3_1:
  %er64_0_3_1 = zext i32 %er_0_3_1 to i64
  %eyrow_0_3_1 = mul i64 %er64_0_3_1, %n64
  %eyidx_0_3_1 = add i64 %eyrow_0_3_1, %ecol64_3
  %eyptr_0_3_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_1
  %eval_0_3_1 = extractelement <8 x float> %eacc_u0_3, i32 1
  %eval_0_3_1_h = fptrunc float %eval_0_3_1 to half
  store half %eval_0_3_1_h, ptr addrspace(1) %eyptr_0_3_1, align 2
  br label %epi_n_0_3_1
epi_n_0_3_1:
  %er_0_3_2 = add i32 %erow_h, 4
  %erok_0_3_2 = icmp slt i32 %er_0_3_2, %m
  br i1 %erok_0_3_2, label %epi_s_0_3_2, label %epi_n_0_3_2
epi_s_0_3_2:
  %er64_0_3_2 = zext i32 %er_0_3_2 to i64
  %eyrow_0_3_2 = mul i64 %er64_0_3_2, %n64
  %eyidx_0_3_2 = add i64 %eyrow_0_3_2, %ecol64_3
  %eyptr_0_3_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_2
  %eval_0_3_2 = extractelement <8 x float> %eacc_u0_3, i32 2
  %eval_0_3_2_h = fptrunc float %eval_0_3_2 to half
  store half %eval_0_3_2_h, ptr addrspace(1) %eyptr_0_3_2, align 2
  br label %epi_n_0_3_2
epi_n_0_3_2:
  %er_0_3_3 = add i32 %erow_h, 6
  %erok_0_3_3 = icmp slt i32 %er_0_3_3, %m
  br i1 %erok_0_3_3, label %epi_s_0_3_3, label %epi_n_0_3_3
epi_s_0_3_3:
  %er64_0_3_3 = zext i32 %er_0_3_3 to i64
  %eyrow_0_3_3 = mul i64 %er64_0_3_3, %n64
  %eyidx_0_3_3 = add i64 %eyrow_0_3_3, %ecol64_3
  %eyptr_0_3_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_3
  %eval_0_3_3 = extractelement <8 x float> %eacc_u0_3, i32 3
  %eval_0_3_3_h = fptrunc float %eval_0_3_3 to half
  store half %eval_0_3_3_h, ptr addrspace(1) %eyptr_0_3_3, align 2
  br label %epi_n_0_3_3
epi_n_0_3_3:
  %er_0_3_4 = add i32 %erow_h, 8
  %erok_0_3_4 = icmp slt i32 %er_0_3_4, %m
  br i1 %erok_0_3_4, label %epi_s_0_3_4, label %epi_n_0_3_4
epi_s_0_3_4:
  %er64_0_3_4 = zext i32 %er_0_3_4 to i64
  %eyrow_0_3_4 = mul i64 %er64_0_3_4, %n64
  %eyidx_0_3_4 = add i64 %eyrow_0_3_4, %ecol64_3
  %eyptr_0_3_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_4
  %eval_0_3_4 = extractelement <8 x float> %eacc_u0_3, i32 4
  %eval_0_3_4_h = fptrunc float %eval_0_3_4 to half
  store half %eval_0_3_4_h, ptr addrspace(1) %eyptr_0_3_4, align 2
  br label %epi_n_0_3_4
epi_n_0_3_4:
  %er_0_3_5 = add i32 %erow_h, 10
  %erok_0_3_5 = icmp slt i32 %er_0_3_5, %m
  br i1 %erok_0_3_5, label %epi_s_0_3_5, label %epi_n_0_3_5
epi_s_0_3_5:
  %er64_0_3_5 = zext i32 %er_0_3_5 to i64
  %eyrow_0_3_5 = mul i64 %er64_0_3_5, %n64
  %eyidx_0_3_5 = add i64 %eyrow_0_3_5, %ecol64_3
  %eyptr_0_3_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_5
  %eval_0_3_5 = extractelement <8 x float> %eacc_u0_3, i32 5
  %eval_0_3_5_h = fptrunc float %eval_0_3_5 to half
  store half %eval_0_3_5_h, ptr addrspace(1) %eyptr_0_3_5, align 2
  br label %epi_n_0_3_5
epi_n_0_3_5:
  %er_0_3_6 = add i32 %erow_h, 12
  %erok_0_3_6 = icmp slt i32 %er_0_3_6, %m
  br i1 %erok_0_3_6, label %epi_s_0_3_6, label %epi_n_0_3_6
epi_s_0_3_6:
  %er64_0_3_6 = zext i32 %er_0_3_6 to i64
  %eyrow_0_3_6 = mul i64 %er64_0_3_6, %n64
  %eyidx_0_3_6 = add i64 %eyrow_0_3_6, %ecol64_3
  %eyptr_0_3_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_6
  %eval_0_3_6 = extractelement <8 x float> %eacc_u0_3, i32 6
  %eval_0_3_6_h = fptrunc float %eval_0_3_6 to half
  store half %eval_0_3_6_h, ptr addrspace(1) %eyptr_0_3_6, align 2
  br label %epi_n_0_3_6
epi_n_0_3_6:
  %er_0_3_7 = add i32 %erow_h, 14
  %erok_0_3_7 = icmp slt i32 %er_0_3_7, %m
  br i1 %erok_0_3_7, label %epi_s_0_3_7, label %epi_n_0_3_7
epi_s_0_3_7:
  %er64_0_3_7 = zext i32 %er_0_3_7 to i64
  %eyrow_0_3_7 = mul i64 %er64_0_3_7, %n64
  %eyidx_0_3_7 = add i64 %eyrow_0_3_7, %ecol64_3
  %eyptr_0_3_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_3_7
  %eval_0_3_7 = extractelement <8 x float> %eacc_u0_3, i32 7
  %eval_0_3_7_h = fptrunc float %eval_0_3_7 to half
  store half %eval_0_3_7_h, ptr addrspace(1) %eyptr_0_3_7, align 2
  br label %epi_n_0_3_7
epi_n_0_3_7:
  br label %epi_u_end_0_3
epi_u_end_0_3:
  br label %epi_j3_end
epi_j3_end:
  %ecol_b4 = add i32 %col0, 64
  %ecol4 = add i32 %ecol_b4, %sub_lane
  %ecol_n4 = icmp slt i32 %ecol4, %n
  %ecol_ok4 = and i1 %jlgt4, %ecol_n4
  %ecol64_4 = zext i32 %ecol4 to i64
  br i1 %ecol_ok4, label %epi_j4, label %epi_j4_end
epi_j4:
  br i1 %efull_u0, label %epi_fast_0_4, label %epi_slow_0_4
epi_fast_0_4:
  %efidx_0_4_0 = add i64 %eyrow_u0_0, %ecol64_4
  %efptr_0_4_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_0
  %efval_0_4_0 = extractelement <8 x float> %eacc_u0_4, i32 0
  %efval_0_4_0_h = fptrunc float %efval_0_4_0 to half
  store half %efval_0_4_0_h, ptr addrspace(1) %efptr_0_4_0, align 2
  %efidx_0_4_1 = add i64 %efidx_0_4_0, %n2_64
  %efptr_0_4_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_1
  %efval_0_4_1 = extractelement <8 x float> %eacc_u0_4, i32 1
  %efval_0_4_1_h = fptrunc float %efval_0_4_1 to half
  store half %efval_0_4_1_h, ptr addrspace(1) %efptr_0_4_1, align 2
  %efidx_0_4_2 = add i64 %efidx_0_4_1, %n2_64
  %efptr_0_4_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_2
  %efval_0_4_2 = extractelement <8 x float> %eacc_u0_4, i32 2
  %efval_0_4_2_h = fptrunc float %efval_0_4_2 to half
  store half %efval_0_4_2_h, ptr addrspace(1) %efptr_0_4_2, align 2
  %efidx_0_4_3 = add i64 %efidx_0_4_2, %n2_64
  %efptr_0_4_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_3
  %efval_0_4_3 = extractelement <8 x float> %eacc_u0_4, i32 3
  %efval_0_4_3_h = fptrunc float %efval_0_4_3 to half
  store half %efval_0_4_3_h, ptr addrspace(1) %efptr_0_4_3, align 2
  %efidx_0_4_4 = add i64 %efidx_0_4_3, %n2_64
  %efptr_0_4_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_4
  %efval_0_4_4 = extractelement <8 x float> %eacc_u0_4, i32 4
  %efval_0_4_4_h = fptrunc float %efval_0_4_4 to half
  store half %efval_0_4_4_h, ptr addrspace(1) %efptr_0_4_4, align 2
  %efidx_0_4_5 = add i64 %efidx_0_4_4, %n2_64
  %efptr_0_4_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_5
  %efval_0_4_5 = extractelement <8 x float> %eacc_u0_4, i32 5
  %efval_0_4_5_h = fptrunc float %efval_0_4_5 to half
  store half %efval_0_4_5_h, ptr addrspace(1) %efptr_0_4_5, align 2
  %efidx_0_4_6 = add i64 %efidx_0_4_5, %n2_64
  %efptr_0_4_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_6
  %efval_0_4_6 = extractelement <8 x float> %eacc_u0_4, i32 6
  %efval_0_4_6_h = fptrunc float %efval_0_4_6 to half
  store half %efval_0_4_6_h, ptr addrspace(1) %efptr_0_4_6, align 2
  %efidx_0_4_7 = add i64 %efidx_0_4_6, %n2_64
  %efptr_0_4_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_4_7
  %efval_0_4_7 = extractelement <8 x float> %eacc_u0_4, i32 7
  %efval_0_4_7_h = fptrunc float %efval_0_4_7 to half
  store half %efval_0_4_7_h, ptr addrspace(1) %efptr_0_4_7, align 2
  br label %epi_u_end_0_4
epi_slow_0_4:
  %er_0_4_0 = add i32 %erow_h, 0
  %erok_0_4_0 = icmp slt i32 %er_0_4_0, %m
  br i1 %erok_0_4_0, label %epi_s_0_4_0, label %epi_n_0_4_0
epi_s_0_4_0:
  %er64_0_4_0 = zext i32 %er_0_4_0 to i64
  %eyrow_0_4_0 = mul i64 %er64_0_4_0, %n64
  %eyidx_0_4_0 = add i64 %eyrow_0_4_0, %ecol64_4
  %eyptr_0_4_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_0
  %eval_0_4_0 = extractelement <8 x float> %eacc_u0_4, i32 0
  %eval_0_4_0_h = fptrunc float %eval_0_4_0 to half
  store half %eval_0_4_0_h, ptr addrspace(1) %eyptr_0_4_0, align 2
  br label %epi_n_0_4_0
epi_n_0_4_0:
  %er_0_4_1 = add i32 %erow_h, 2
  %erok_0_4_1 = icmp slt i32 %er_0_4_1, %m
  br i1 %erok_0_4_1, label %epi_s_0_4_1, label %epi_n_0_4_1
epi_s_0_4_1:
  %er64_0_4_1 = zext i32 %er_0_4_1 to i64
  %eyrow_0_4_1 = mul i64 %er64_0_4_1, %n64
  %eyidx_0_4_1 = add i64 %eyrow_0_4_1, %ecol64_4
  %eyptr_0_4_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_1
  %eval_0_4_1 = extractelement <8 x float> %eacc_u0_4, i32 1
  %eval_0_4_1_h = fptrunc float %eval_0_4_1 to half
  store half %eval_0_4_1_h, ptr addrspace(1) %eyptr_0_4_1, align 2
  br label %epi_n_0_4_1
epi_n_0_4_1:
  %er_0_4_2 = add i32 %erow_h, 4
  %erok_0_4_2 = icmp slt i32 %er_0_4_2, %m
  br i1 %erok_0_4_2, label %epi_s_0_4_2, label %epi_n_0_4_2
epi_s_0_4_2:
  %er64_0_4_2 = zext i32 %er_0_4_2 to i64
  %eyrow_0_4_2 = mul i64 %er64_0_4_2, %n64
  %eyidx_0_4_2 = add i64 %eyrow_0_4_2, %ecol64_4
  %eyptr_0_4_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_2
  %eval_0_4_2 = extractelement <8 x float> %eacc_u0_4, i32 2
  %eval_0_4_2_h = fptrunc float %eval_0_4_2 to half
  store half %eval_0_4_2_h, ptr addrspace(1) %eyptr_0_4_2, align 2
  br label %epi_n_0_4_2
epi_n_0_4_2:
  %er_0_4_3 = add i32 %erow_h, 6
  %erok_0_4_3 = icmp slt i32 %er_0_4_3, %m
  br i1 %erok_0_4_3, label %epi_s_0_4_3, label %epi_n_0_4_3
epi_s_0_4_3:
  %er64_0_4_3 = zext i32 %er_0_4_3 to i64
  %eyrow_0_4_3 = mul i64 %er64_0_4_3, %n64
  %eyidx_0_4_3 = add i64 %eyrow_0_4_3, %ecol64_4
  %eyptr_0_4_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_3
  %eval_0_4_3 = extractelement <8 x float> %eacc_u0_4, i32 3
  %eval_0_4_3_h = fptrunc float %eval_0_4_3 to half
  store half %eval_0_4_3_h, ptr addrspace(1) %eyptr_0_4_3, align 2
  br label %epi_n_0_4_3
epi_n_0_4_3:
  %er_0_4_4 = add i32 %erow_h, 8
  %erok_0_4_4 = icmp slt i32 %er_0_4_4, %m
  br i1 %erok_0_4_4, label %epi_s_0_4_4, label %epi_n_0_4_4
epi_s_0_4_4:
  %er64_0_4_4 = zext i32 %er_0_4_4 to i64
  %eyrow_0_4_4 = mul i64 %er64_0_4_4, %n64
  %eyidx_0_4_4 = add i64 %eyrow_0_4_4, %ecol64_4
  %eyptr_0_4_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_4
  %eval_0_4_4 = extractelement <8 x float> %eacc_u0_4, i32 4
  %eval_0_4_4_h = fptrunc float %eval_0_4_4 to half
  store half %eval_0_4_4_h, ptr addrspace(1) %eyptr_0_4_4, align 2
  br label %epi_n_0_4_4
epi_n_0_4_4:
  %er_0_4_5 = add i32 %erow_h, 10
  %erok_0_4_5 = icmp slt i32 %er_0_4_5, %m
  br i1 %erok_0_4_5, label %epi_s_0_4_5, label %epi_n_0_4_5
epi_s_0_4_5:
  %er64_0_4_5 = zext i32 %er_0_4_5 to i64
  %eyrow_0_4_5 = mul i64 %er64_0_4_5, %n64
  %eyidx_0_4_5 = add i64 %eyrow_0_4_5, %ecol64_4
  %eyptr_0_4_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_5
  %eval_0_4_5 = extractelement <8 x float> %eacc_u0_4, i32 5
  %eval_0_4_5_h = fptrunc float %eval_0_4_5 to half
  store half %eval_0_4_5_h, ptr addrspace(1) %eyptr_0_4_5, align 2
  br label %epi_n_0_4_5
epi_n_0_4_5:
  %er_0_4_6 = add i32 %erow_h, 12
  %erok_0_4_6 = icmp slt i32 %er_0_4_6, %m
  br i1 %erok_0_4_6, label %epi_s_0_4_6, label %epi_n_0_4_6
epi_s_0_4_6:
  %er64_0_4_6 = zext i32 %er_0_4_6 to i64
  %eyrow_0_4_6 = mul i64 %er64_0_4_6, %n64
  %eyidx_0_4_6 = add i64 %eyrow_0_4_6, %ecol64_4
  %eyptr_0_4_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_6
  %eval_0_4_6 = extractelement <8 x float> %eacc_u0_4, i32 6
  %eval_0_4_6_h = fptrunc float %eval_0_4_6 to half
  store half %eval_0_4_6_h, ptr addrspace(1) %eyptr_0_4_6, align 2
  br label %epi_n_0_4_6
epi_n_0_4_6:
  %er_0_4_7 = add i32 %erow_h, 14
  %erok_0_4_7 = icmp slt i32 %er_0_4_7, %m
  br i1 %erok_0_4_7, label %epi_s_0_4_7, label %epi_n_0_4_7
epi_s_0_4_7:
  %er64_0_4_7 = zext i32 %er_0_4_7 to i64
  %eyrow_0_4_7 = mul i64 %er64_0_4_7, %n64
  %eyidx_0_4_7 = add i64 %eyrow_0_4_7, %ecol64_4
  %eyptr_0_4_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_4_7
  %eval_0_4_7 = extractelement <8 x float> %eacc_u0_4, i32 7
  %eval_0_4_7_h = fptrunc float %eval_0_4_7 to half
  store half %eval_0_4_7_h, ptr addrspace(1) %eyptr_0_4_7, align 2
  br label %epi_n_0_4_7
epi_n_0_4_7:
  br label %epi_u_end_0_4
epi_u_end_0_4:
  br label %epi_j4_end
epi_j4_end:
  %ecol_b5 = add i32 %col0, 80
  %ecol5 = add i32 %ecol_b5, %sub_lane
  %ecol_n5 = icmp slt i32 %ecol5, %n
  %ecol_ok5 = and i1 %jlgt5, %ecol_n5
  %ecol64_5 = zext i32 %ecol5 to i64
  br i1 %ecol_ok5, label %epi_j5, label %epi_j5_end
epi_j5:
  br i1 %efull_u0, label %epi_fast_0_5, label %epi_slow_0_5
epi_fast_0_5:
  %efidx_0_5_0 = add i64 %eyrow_u0_0, %ecol64_5
  %efptr_0_5_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_0
  %efval_0_5_0 = extractelement <8 x float> %eacc_u0_5, i32 0
  %efval_0_5_0_h = fptrunc float %efval_0_5_0 to half
  store half %efval_0_5_0_h, ptr addrspace(1) %efptr_0_5_0, align 2
  %efidx_0_5_1 = add i64 %efidx_0_5_0, %n2_64
  %efptr_0_5_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_1
  %efval_0_5_1 = extractelement <8 x float> %eacc_u0_5, i32 1
  %efval_0_5_1_h = fptrunc float %efval_0_5_1 to half
  store half %efval_0_5_1_h, ptr addrspace(1) %efptr_0_5_1, align 2
  %efidx_0_5_2 = add i64 %efidx_0_5_1, %n2_64
  %efptr_0_5_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_2
  %efval_0_5_2 = extractelement <8 x float> %eacc_u0_5, i32 2
  %efval_0_5_2_h = fptrunc float %efval_0_5_2 to half
  store half %efval_0_5_2_h, ptr addrspace(1) %efptr_0_5_2, align 2
  %efidx_0_5_3 = add i64 %efidx_0_5_2, %n2_64
  %efptr_0_5_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_3
  %efval_0_5_3 = extractelement <8 x float> %eacc_u0_5, i32 3
  %efval_0_5_3_h = fptrunc float %efval_0_5_3 to half
  store half %efval_0_5_3_h, ptr addrspace(1) %efptr_0_5_3, align 2
  %efidx_0_5_4 = add i64 %efidx_0_5_3, %n2_64
  %efptr_0_5_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_4
  %efval_0_5_4 = extractelement <8 x float> %eacc_u0_5, i32 4
  %efval_0_5_4_h = fptrunc float %efval_0_5_4 to half
  store half %efval_0_5_4_h, ptr addrspace(1) %efptr_0_5_4, align 2
  %efidx_0_5_5 = add i64 %efidx_0_5_4, %n2_64
  %efptr_0_5_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_5
  %efval_0_5_5 = extractelement <8 x float> %eacc_u0_5, i32 5
  %efval_0_5_5_h = fptrunc float %efval_0_5_5 to half
  store half %efval_0_5_5_h, ptr addrspace(1) %efptr_0_5_5, align 2
  %efidx_0_5_6 = add i64 %efidx_0_5_5, %n2_64
  %efptr_0_5_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_6
  %efval_0_5_6 = extractelement <8 x float> %eacc_u0_5, i32 6
  %efval_0_5_6_h = fptrunc float %efval_0_5_6 to half
  store half %efval_0_5_6_h, ptr addrspace(1) %efptr_0_5_6, align 2
  %efidx_0_5_7 = add i64 %efidx_0_5_6, %n2_64
  %efptr_0_5_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_5_7
  %efval_0_5_7 = extractelement <8 x float> %eacc_u0_5, i32 7
  %efval_0_5_7_h = fptrunc float %efval_0_5_7 to half
  store half %efval_0_5_7_h, ptr addrspace(1) %efptr_0_5_7, align 2
  br label %epi_u_end_0_5
epi_slow_0_5:
  %er_0_5_0 = add i32 %erow_h, 0
  %erok_0_5_0 = icmp slt i32 %er_0_5_0, %m
  br i1 %erok_0_5_0, label %epi_s_0_5_0, label %epi_n_0_5_0
epi_s_0_5_0:
  %er64_0_5_0 = zext i32 %er_0_5_0 to i64
  %eyrow_0_5_0 = mul i64 %er64_0_5_0, %n64
  %eyidx_0_5_0 = add i64 %eyrow_0_5_0, %ecol64_5
  %eyptr_0_5_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_0
  %eval_0_5_0 = extractelement <8 x float> %eacc_u0_5, i32 0
  %eval_0_5_0_h = fptrunc float %eval_0_5_0 to half
  store half %eval_0_5_0_h, ptr addrspace(1) %eyptr_0_5_0, align 2
  br label %epi_n_0_5_0
epi_n_0_5_0:
  %er_0_5_1 = add i32 %erow_h, 2
  %erok_0_5_1 = icmp slt i32 %er_0_5_1, %m
  br i1 %erok_0_5_1, label %epi_s_0_5_1, label %epi_n_0_5_1
epi_s_0_5_1:
  %er64_0_5_1 = zext i32 %er_0_5_1 to i64
  %eyrow_0_5_1 = mul i64 %er64_0_5_1, %n64
  %eyidx_0_5_1 = add i64 %eyrow_0_5_1, %ecol64_5
  %eyptr_0_5_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_1
  %eval_0_5_1 = extractelement <8 x float> %eacc_u0_5, i32 1
  %eval_0_5_1_h = fptrunc float %eval_0_5_1 to half
  store half %eval_0_5_1_h, ptr addrspace(1) %eyptr_0_5_1, align 2
  br label %epi_n_0_5_1
epi_n_0_5_1:
  %er_0_5_2 = add i32 %erow_h, 4
  %erok_0_5_2 = icmp slt i32 %er_0_5_2, %m
  br i1 %erok_0_5_2, label %epi_s_0_5_2, label %epi_n_0_5_2
epi_s_0_5_2:
  %er64_0_5_2 = zext i32 %er_0_5_2 to i64
  %eyrow_0_5_2 = mul i64 %er64_0_5_2, %n64
  %eyidx_0_5_2 = add i64 %eyrow_0_5_2, %ecol64_5
  %eyptr_0_5_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_2
  %eval_0_5_2 = extractelement <8 x float> %eacc_u0_5, i32 2
  %eval_0_5_2_h = fptrunc float %eval_0_5_2 to half
  store half %eval_0_5_2_h, ptr addrspace(1) %eyptr_0_5_2, align 2
  br label %epi_n_0_5_2
epi_n_0_5_2:
  %er_0_5_3 = add i32 %erow_h, 6
  %erok_0_5_3 = icmp slt i32 %er_0_5_3, %m
  br i1 %erok_0_5_3, label %epi_s_0_5_3, label %epi_n_0_5_3
epi_s_0_5_3:
  %er64_0_5_3 = zext i32 %er_0_5_3 to i64
  %eyrow_0_5_3 = mul i64 %er64_0_5_3, %n64
  %eyidx_0_5_3 = add i64 %eyrow_0_5_3, %ecol64_5
  %eyptr_0_5_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_3
  %eval_0_5_3 = extractelement <8 x float> %eacc_u0_5, i32 3
  %eval_0_5_3_h = fptrunc float %eval_0_5_3 to half
  store half %eval_0_5_3_h, ptr addrspace(1) %eyptr_0_5_3, align 2
  br label %epi_n_0_5_3
epi_n_0_5_3:
  %er_0_5_4 = add i32 %erow_h, 8
  %erok_0_5_4 = icmp slt i32 %er_0_5_4, %m
  br i1 %erok_0_5_4, label %epi_s_0_5_4, label %epi_n_0_5_4
epi_s_0_5_4:
  %er64_0_5_4 = zext i32 %er_0_5_4 to i64
  %eyrow_0_5_4 = mul i64 %er64_0_5_4, %n64
  %eyidx_0_5_4 = add i64 %eyrow_0_5_4, %ecol64_5
  %eyptr_0_5_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_4
  %eval_0_5_4 = extractelement <8 x float> %eacc_u0_5, i32 4
  %eval_0_5_4_h = fptrunc float %eval_0_5_4 to half
  store half %eval_0_5_4_h, ptr addrspace(1) %eyptr_0_5_4, align 2
  br label %epi_n_0_5_4
epi_n_0_5_4:
  %er_0_5_5 = add i32 %erow_h, 10
  %erok_0_5_5 = icmp slt i32 %er_0_5_5, %m
  br i1 %erok_0_5_5, label %epi_s_0_5_5, label %epi_n_0_5_5
epi_s_0_5_5:
  %er64_0_5_5 = zext i32 %er_0_5_5 to i64
  %eyrow_0_5_5 = mul i64 %er64_0_5_5, %n64
  %eyidx_0_5_5 = add i64 %eyrow_0_5_5, %ecol64_5
  %eyptr_0_5_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_5
  %eval_0_5_5 = extractelement <8 x float> %eacc_u0_5, i32 5
  %eval_0_5_5_h = fptrunc float %eval_0_5_5 to half
  store half %eval_0_5_5_h, ptr addrspace(1) %eyptr_0_5_5, align 2
  br label %epi_n_0_5_5
epi_n_0_5_5:
  %er_0_5_6 = add i32 %erow_h, 12
  %erok_0_5_6 = icmp slt i32 %er_0_5_6, %m
  br i1 %erok_0_5_6, label %epi_s_0_5_6, label %epi_n_0_5_6
epi_s_0_5_6:
  %er64_0_5_6 = zext i32 %er_0_5_6 to i64
  %eyrow_0_5_6 = mul i64 %er64_0_5_6, %n64
  %eyidx_0_5_6 = add i64 %eyrow_0_5_6, %ecol64_5
  %eyptr_0_5_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_6
  %eval_0_5_6 = extractelement <8 x float> %eacc_u0_5, i32 6
  %eval_0_5_6_h = fptrunc float %eval_0_5_6 to half
  store half %eval_0_5_6_h, ptr addrspace(1) %eyptr_0_5_6, align 2
  br label %epi_n_0_5_6
epi_n_0_5_6:
  %er_0_5_7 = add i32 %erow_h, 14
  %erok_0_5_7 = icmp slt i32 %er_0_5_7, %m
  br i1 %erok_0_5_7, label %epi_s_0_5_7, label %epi_n_0_5_7
epi_s_0_5_7:
  %er64_0_5_7 = zext i32 %er_0_5_7 to i64
  %eyrow_0_5_7 = mul i64 %er64_0_5_7, %n64
  %eyidx_0_5_7 = add i64 %eyrow_0_5_7, %ecol64_5
  %eyptr_0_5_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_5_7
  %eval_0_5_7 = extractelement <8 x float> %eacc_u0_5, i32 7
  %eval_0_5_7_h = fptrunc float %eval_0_5_7 to half
  store half %eval_0_5_7_h, ptr addrspace(1) %eyptr_0_5_7, align 2
  br label %epi_n_0_5_7
epi_n_0_5_7:
  br label %epi_u_end_0_5
epi_u_end_0_5:
  br label %epi_j5_end
epi_j5_end:
  %ecol_b6 = add i32 %col0, 96
  %ecol6 = add i32 %ecol_b6, %sub_lane
  %ecol_n6 = icmp slt i32 %ecol6, %n
  %ecol_ok6 = and i1 %jlgt6, %ecol_n6
  %ecol64_6 = zext i32 %ecol6 to i64
  br i1 %ecol_ok6, label %epi_j6, label %epi_j6_end
epi_j6:
  br i1 %efull_u0, label %epi_fast_0_6, label %epi_slow_0_6
epi_fast_0_6:
  %efidx_0_6_0 = add i64 %eyrow_u0_0, %ecol64_6
  %efptr_0_6_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_0
  %efval_0_6_0 = extractelement <8 x float> %eacc_u0_6, i32 0
  %efval_0_6_0_h = fptrunc float %efval_0_6_0 to half
  store half %efval_0_6_0_h, ptr addrspace(1) %efptr_0_6_0, align 2
  %efidx_0_6_1 = add i64 %efidx_0_6_0, %n2_64
  %efptr_0_6_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_1
  %efval_0_6_1 = extractelement <8 x float> %eacc_u0_6, i32 1
  %efval_0_6_1_h = fptrunc float %efval_0_6_1 to half
  store half %efval_0_6_1_h, ptr addrspace(1) %efptr_0_6_1, align 2
  %efidx_0_6_2 = add i64 %efidx_0_6_1, %n2_64
  %efptr_0_6_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_2
  %efval_0_6_2 = extractelement <8 x float> %eacc_u0_6, i32 2
  %efval_0_6_2_h = fptrunc float %efval_0_6_2 to half
  store half %efval_0_6_2_h, ptr addrspace(1) %efptr_0_6_2, align 2
  %efidx_0_6_3 = add i64 %efidx_0_6_2, %n2_64
  %efptr_0_6_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_3
  %efval_0_6_3 = extractelement <8 x float> %eacc_u0_6, i32 3
  %efval_0_6_3_h = fptrunc float %efval_0_6_3 to half
  store half %efval_0_6_3_h, ptr addrspace(1) %efptr_0_6_3, align 2
  %efidx_0_6_4 = add i64 %efidx_0_6_3, %n2_64
  %efptr_0_6_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_4
  %efval_0_6_4 = extractelement <8 x float> %eacc_u0_6, i32 4
  %efval_0_6_4_h = fptrunc float %efval_0_6_4 to half
  store half %efval_0_6_4_h, ptr addrspace(1) %efptr_0_6_4, align 2
  %efidx_0_6_5 = add i64 %efidx_0_6_4, %n2_64
  %efptr_0_6_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_5
  %efval_0_6_5 = extractelement <8 x float> %eacc_u0_6, i32 5
  %efval_0_6_5_h = fptrunc float %efval_0_6_5 to half
  store half %efval_0_6_5_h, ptr addrspace(1) %efptr_0_6_5, align 2
  %efidx_0_6_6 = add i64 %efidx_0_6_5, %n2_64
  %efptr_0_6_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_6
  %efval_0_6_6 = extractelement <8 x float> %eacc_u0_6, i32 6
  %efval_0_6_6_h = fptrunc float %efval_0_6_6 to half
  store half %efval_0_6_6_h, ptr addrspace(1) %efptr_0_6_6, align 2
  %efidx_0_6_7 = add i64 %efidx_0_6_6, %n2_64
  %efptr_0_6_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_6_7
  %efval_0_6_7 = extractelement <8 x float> %eacc_u0_6, i32 7
  %efval_0_6_7_h = fptrunc float %efval_0_6_7 to half
  store half %efval_0_6_7_h, ptr addrspace(1) %efptr_0_6_7, align 2
  br label %epi_u_end_0_6
epi_slow_0_6:
  %er_0_6_0 = add i32 %erow_h, 0
  %erok_0_6_0 = icmp slt i32 %er_0_6_0, %m
  br i1 %erok_0_6_0, label %epi_s_0_6_0, label %epi_n_0_6_0
epi_s_0_6_0:
  %er64_0_6_0 = zext i32 %er_0_6_0 to i64
  %eyrow_0_6_0 = mul i64 %er64_0_6_0, %n64
  %eyidx_0_6_0 = add i64 %eyrow_0_6_0, %ecol64_6
  %eyptr_0_6_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_0
  %eval_0_6_0 = extractelement <8 x float> %eacc_u0_6, i32 0
  %eval_0_6_0_h = fptrunc float %eval_0_6_0 to half
  store half %eval_0_6_0_h, ptr addrspace(1) %eyptr_0_6_0, align 2
  br label %epi_n_0_6_0
epi_n_0_6_0:
  %er_0_6_1 = add i32 %erow_h, 2
  %erok_0_6_1 = icmp slt i32 %er_0_6_1, %m
  br i1 %erok_0_6_1, label %epi_s_0_6_1, label %epi_n_0_6_1
epi_s_0_6_1:
  %er64_0_6_1 = zext i32 %er_0_6_1 to i64
  %eyrow_0_6_1 = mul i64 %er64_0_6_1, %n64
  %eyidx_0_6_1 = add i64 %eyrow_0_6_1, %ecol64_6
  %eyptr_0_6_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_1
  %eval_0_6_1 = extractelement <8 x float> %eacc_u0_6, i32 1
  %eval_0_6_1_h = fptrunc float %eval_0_6_1 to half
  store half %eval_0_6_1_h, ptr addrspace(1) %eyptr_0_6_1, align 2
  br label %epi_n_0_6_1
epi_n_0_6_1:
  %er_0_6_2 = add i32 %erow_h, 4
  %erok_0_6_2 = icmp slt i32 %er_0_6_2, %m
  br i1 %erok_0_6_2, label %epi_s_0_6_2, label %epi_n_0_6_2
epi_s_0_6_2:
  %er64_0_6_2 = zext i32 %er_0_6_2 to i64
  %eyrow_0_6_2 = mul i64 %er64_0_6_2, %n64
  %eyidx_0_6_2 = add i64 %eyrow_0_6_2, %ecol64_6
  %eyptr_0_6_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_2
  %eval_0_6_2 = extractelement <8 x float> %eacc_u0_6, i32 2
  %eval_0_6_2_h = fptrunc float %eval_0_6_2 to half
  store half %eval_0_6_2_h, ptr addrspace(1) %eyptr_0_6_2, align 2
  br label %epi_n_0_6_2
epi_n_0_6_2:
  %er_0_6_3 = add i32 %erow_h, 6
  %erok_0_6_3 = icmp slt i32 %er_0_6_3, %m
  br i1 %erok_0_6_3, label %epi_s_0_6_3, label %epi_n_0_6_3
epi_s_0_6_3:
  %er64_0_6_3 = zext i32 %er_0_6_3 to i64
  %eyrow_0_6_3 = mul i64 %er64_0_6_3, %n64
  %eyidx_0_6_3 = add i64 %eyrow_0_6_3, %ecol64_6
  %eyptr_0_6_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_3
  %eval_0_6_3 = extractelement <8 x float> %eacc_u0_6, i32 3
  %eval_0_6_3_h = fptrunc float %eval_0_6_3 to half
  store half %eval_0_6_3_h, ptr addrspace(1) %eyptr_0_6_3, align 2
  br label %epi_n_0_6_3
epi_n_0_6_3:
  %er_0_6_4 = add i32 %erow_h, 8
  %erok_0_6_4 = icmp slt i32 %er_0_6_4, %m
  br i1 %erok_0_6_4, label %epi_s_0_6_4, label %epi_n_0_6_4
epi_s_0_6_4:
  %er64_0_6_4 = zext i32 %er_0_6_4 to i64
  %eyrow_0_6_4 = mul i64 %er64_0_6_4, %n64
  %eyidx_0_6_4 = add i64 %eyrow_0_6_4, %ecol64_6
  %eyptr_0_6_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_4
  %eval_0_6_4 = extractelement <8 x float> %eacc_u0_6, i32 4
  %eval_0_6_4_h = fptrunc float %eval_0_6_4 to half
  store half %eval_0_6_4_h, ptr addrspace(1) %eyptr_0_6_4, align 2
  br label %epi_n_0_6_4
epi_n_0_6_4:
  %er_0_6_5 = add i32 %erow_h, 10
  %erok_0_6_5 = icmp slt i32 %er_0_6_5, %m
  br i1 %erok_0_6_5, label %epi_s_0_6_5, label %epi_n_0_6_5
epi_s_0_6_5:
  %er64_0_6_5 = zext i32 %er_0_6_5 to i64
  %eyrow_0_6_5 = mul i64 %er64_0_6_5, %n64
  %eyidx_0_6_5 = add i64 %eyrow_0_6_5, %ecol64_6
  %eyptr_0_6_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_5
  %eval_0_6_5 = extractelement <8 x float> %eacc_u0_6, i32 5
  %eval_0_6_5_h = fptrunc float %eval_0_6_5 to half
  store half %eval_0_6_5_h, ptr addrspace(1) %eyptr_0_6_5, align 2
  br label %epi_n_0_6_5
epi_n_0_6_5:
  %er_0_6_6 = add i32 %erow_h, 12
  %erok_0_6_6 = icmp slt i32 %er_0_6_6, %m
  br i1 %erok_0_6_6, label %epi_s_0_6_6, label %epi_n_0_6_6
epi_s_0_6_6:
  %er64_0_6_6 = zext i32 %er_0_6_6 to i64
  %eyrow_0_6_6 = mul i64 %er64_0_6_6, %n64
  %eyidx_0_6_6 = add i64 %eyrow_0_6_6, %ecol64_6
  %eyptr_0_6_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_6
  %eval_0_6_6 = extractelement <8 x float> %eacc_u0_6, i32 6
  %eval_0_6_6_h = fptrunc float %eval_0_6_6 to half
  store half %eval_0_6_6_h, ptr addrspace(1) %eyptr_0_6_6, align 2
  br label %epi_n_0_6_6
epi_n_0_6_6:
  %er_0_6_7 = add i32 %erow_h, 14
  %erok_0_6_7 = icmp slt i32 %er_0_6_7, %m
  br i1 %erok_0_6_7, label %epi_s_0_6_7, label %epi_n_0_6_7
epi_s_0_6_7:
  %er64_0_6_7 = zext i32 %er_0_6_7 to i64
  %eyrow_0_6_7 = mul i64 %er64_0_6_7, %n64
  %eyidx_0_6_7 = add i64 %eyrow_0_6_7, %ecol64_6
  %eyptr_0_6_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_6_7
  %eval_0_6_7 = extractelement <8 x float> %eacc_u0_6, i32 7
  %eval_0_6_7_h = fptrunc float %eval_0_6_7 to half
  store half %eval_0_6_7_h, ptr addrspace(1) %eyptr_0_6_7, align 2
  br label %epi_n_0_6_7
epi_n_0_6_7:
  br label %epi_u_end_0_6
epi_u_end_0_6:
  br label %epi_j6_end
epi_j6_end:
  %ecol_b7 = add i32 %col0, 112
  %ecol7 = add i32 %ecol_b7, %sub_lane
  %ecol_n7 = icmp slt i32 %ecol7, %n
  %ecol_ok7 = and i1 %jlgt7, %ecol_n7
  %ecol64_7 = zext i32 %ecol7 to i64
  br i1 %ecol_ok7, label %epi_j7, label %epi_j7_end
epi_j7:
  br i1 %efull_u0, label %epi_fast_0_7, label %epi_slow_0_7
epi_fast_0_7:
  %efidx_0_7_0 = add i64 %eyrow_u0_0, %ecol64_7
  %efptr_0_7_0 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_0
  %efval_0_7_0 = extractelement <8 x float> %eacc_u0_7, i32 0
  %efval_0_7_0_h = fptrunc float %efval_0_7_0 to half
  store half %efval_0_7_0_h, ptr addrspace(1) %efptr_0_7_0, align 2
  %efidx_0_7_1 = add i64 %efidx_0_7_0, %n2_64
  %efptr_0_7_1 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_1
  %efval_0_7_1 = extractelement <8 x float> %eacc_u0_7, i32 1
  %efval_0_7_1_h = fptrunc float %efval_0_7_1 to half
  store half %efval_0_7_1_h, ptr addrspace(1) %efptr_0_7_1, align 2
  %efidx_0_7_2 = add i64 %efidx_0_7_1, %n2_64
  %efptr_0_7_2 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_2
  %efval_0_7_2 = extractelement <8 x float> %eacc_u0_7, i32 2
  %efval_0_7_2_h = fptrunc float %efval_0_7_2 to half
  store half %efval_0_7_2_h, ptr addrspace(1) %efptr_0_7_2, align 2
  %efidx_0_7_3 = add i64 %efidx_0_7_2, %n2_64
  %efptr_0_7_3 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_3
  %efval_0_7_3 = extractelement <8 x float> %eacc_u0_7, i32 3
  %efval_0_7_3_h = fptrunc float %efval_0_7_3 to half
  store half %efval_0_7_3_h, ptr addrspace(1) %efptr_0_7_3, align 2
  %efidx_0_7_4 = add i64 %efidx_0_7_3, %n2_64
  %efptr_0_7_4 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_4
  %efval_0_7_4 = extractelement <8 x float> %eacc_u0_7, i32 4
  %efval_0_7_4_h = fptrunc float %efval_0_7_4 to half
  store half %efval_0_7_4_h, ptr addrspace(1) %efptr_0_7_4, align 2
  %efidx_0_7_5 = add i64 %efidx_0_7_4, %n2_64
  %efptr_0_7_5 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_5
  %efval_0_7_5 = extractelement <8 x float> %eacc_u0_7, i32 5
  %efval_0_7_5_h = fptrunc float %efval_0_7_5 to half
  store half %efval_0_7_5_h, ptr addrspace(1) %efptr_0_7_5, align 2
  %efidx_0_7_6 = add i64 %efidx_0_7_5, %n2_64
  %efptr_0_7_6 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_6
  %efval_0_7_6 = extractelement <8 x float> %eacc_u0_7, i32 6
  %efval_0_7_6_h = fptrunc float %efval_0_7_6 to half
  store half %efval_0_7_6_h, ptr addrspace(1) %efptr_0_7_6, align 2
  %efidx_0_7_7 = add i64 %efidx_0_7_6, %n2_64
  %efptr_0_7_7 = getelementptr half, ptr addrspace(1) %yl, i64 %efidx_0_7_7
  %efval_0_7_7 = extractelement <8 x float> %eacc_u0_7, i32 7
  %efval_0_7_7_h = fptrunc float %efval_0_7_7 to half
  store half %efval_0_7_7_h, ptr addrspace(1) %efptr_0_7_7, align 2
  br label %epi_u_end_0_7
epi_slow_0_7:
  %er_0_7_0 = add i32 %erow_h, 0
  %erok_0_7_0 = icmp slt i32 %er_0_7_0, %m
  br i1 %erok_0_7_0, label %epi_s_0_7_0, label %epi_n_0_7_0
epi_s_0_7_0:
  %er64_0_7_0 = zext i32 %er_0_7_0 to i64
  %eyrow_0_7_0 = mul i64 %er64_0_7_0, %n64
  %eyidx_0_7_0 = add i64 %eyrow_0_7_0, %ecol64_7
  %eyptr_0_7_0 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_0
  %eval_0_7_0 = extractelement <8 x float> %eacc_u0_7, i32 0
  %eval_0_7_0_h = fptrunc float %eval_0_7_0 to half
  store half %eval_0_7_0_h, ptr addrspace(1) %eyptr_0_7_0, align 2
  br label %epi_n_0_7_0
epi_n_0_7_0:
  %er_0_7_1 = add i32 %erow_h, 2
  %erok_0_7_1 = icmp slt i32 %er_0_7_1, %m
  br i1 %erok_0_7_1, label %epi_s_0_7_1, label %epi_n_0_7_1
epi_s_0_7_1:
  %er64_0_7_1 = zext i32 %er_0_7_1 to i64
  %eyrow_0_7_1 = mul i64 %er64_0_7_1, %n64
  %eyidx_0_7_1 = add i64 %eyrow_0_7_1, %ecol64_7
  %eyptr_0_7_1 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_1
  %eval_0_7_1 = extractelement <8 x float> %eacc_u0_7, i32 1
  %eval_0_7_1_h = fptrunc float %eval_0_7_1 to half
  store half %eval_0_7_1_h, ptr addrspace(1) %eyptr_0_7_1, align 2
  br label %epi_n_0_7_1
epi_n_0_7_1:
  %er_0_7_2 = add i32 %erow_h, 4
  %erok_0_7_2 = icmp slt i32 %er_0_7_2, %m
  br i1 %erok_0_7_2, label %epi_s_0_7_2, label %epi_n_0_7_2
epi_s_0_7_2:
  %er64_0_7_2 = zext i32 %er_0_7_2 to i64
  %eyrow_0_7_2 = mul i64 %er64_0_7_2, %n64
  %eyidx_0_7_2 = add i64 %eyrow_0_7_2, %ecol64_7
  %eyptr_0_7_2 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_2
  %eval_0_7_2 = extractelement <8 x float> %eacc_u0_7, i32 2
  %eval_0_7_2_h = fptrunc float %eval_0_7_2 to half
  store half %eval_0_7_2_h, ptr addrspace(1) %eyptr_0_7_2, align 2
  br label %epi_n_0_7_2
epi_n_0_7_2:
  %er_0_7_3 = add i32 %erow_h, 6
  %erok_0_7_3 = icmp slt i32 %er_0_7_3, %m
  br i1 %erok_0_7_3, label %epi_s_0_7_3, label %epi_n_0_7_3
epi_s_0_7_3:
  %er64_0_7_3 = zext i32 %er_0_7_3 to i64
  %eyrow_0_7_3 = mul i64 %er64_0_7_3, %n64
  %eyidx_0_7_3 = add i64 %eyrow_0_7_3, %ecol64_7
  %eyptr_0_7_3 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_3
  %eval_0_7_3 = extractelement <8 x float> %eacc_u0_7, i32 3
  %eval_0_7_3_h = fptrunc float %eval_0_7_3 to half
  store half %eval_0_7_3_h, ptr addrspace(1) %eyptr_0_7_3, align 2
  br label %epi_n_0_7_3
epi_n_0_7_3:
  %er_0_7_4 = add i32 %erow_h, 8
  %erok_0_7_4 = icmp slt i32 %er_0_7_4, %m
  br i1 %erok_0_7_4, label %epi_s_0_7_4, label %epi_n_0_7_4
epi_s_0_7_4:
  %er64_0_7_4 = zext i32 %er_0_7_4 to i64
  %eyrow_0_7_4 = mul i64 %er64_0_7_4, %n64
  %eyidx_0_7_4 = add i64 %eyrow_0_7_4, %ecol64_7
  %eyptr_0_7_4 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_4
  %eval_0_7_4 = extractelement <8 x float> %eacc_u0_7, i32 4
  %eval_0_7_4_h = fptrunc float %eval_0_7_4 to half
  store half %eval_0_7_4_h, ptr addrspace(1) %eyptr_0_7_4, align 2
  br label %epi_n_0_7_4
epi_n_0_7_4:
  %er_0_7_5 = add i32 %erow_h, 10
  %erok_0_7_5 = icmp slt i32 %er_0_7_5, %m
  br i1 %erok_0_7_5, label %epi_s_0_7_5, label %epi_n_0_7_5
epi_s_0_7_5:
  %er64_0_7_5 = zext i32 %er_0_7_5 to i64
  %eyrow_0_7_5 = mul i64 %er64_0_7_5, %n64
  %eyidx_0_7_5 = add i64 %eyrow_0_7_5, %ecol64_7
  %eyptr_0_7_5 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_5
  %eval_0_7_5 = extractelement <8 x float> %eacc_u0_7, i32 5
  %eval_0_7_5_h = fptrunc float %eval_0_7_5 to half
  store half %eval_0_7_5_h, ptr addrspace(1) %eyptr_0_7_5, align 2
  br label %epi_n_0_7_5
epi_n_0_7_5:
  %er_0_7_6 = add i32 %erow_h, 12
  %erok_0_7_6 = icmp slt i32 %er_0_7_6, %m
  br i1 %erok_0_7_6, label %epi_s_0_7_6, label %epi_n_0_7_6
epi_s_0_7_6:
  %er64_0_7_6 = zext i32 %er_0_7_6 to i64
  %eyrow_0_7_6 = mul i64 %er64_0_7_6, %n64
  %eyidx_0_7_6 = add i64 %eyrow_0_7_6, %ecol64_7
  %eyptr_0_7_6 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_6
  %eval_0_7_6 = extractelement <8 x float> %eacc_u0_7, i32 6
  %eval_0_7_6_h = fptrunc float %eval_0_7_6 to half
  store half %eval_0_7_6_h, ptr addrspace(1) %eyptr_0_7_6, align 2
  br label %epi_n_0_7_6
epi_n_0_7_6:
  %er_0_7_7 = add i32 %erow_h, 14
  %erok_0_7_7 = icmp slt i32 %er_0_7_7, %m
  br i1 %erok_0_7_7, label %epi_s_0_7_7, label %epi_n_0_7_7
epi_s_0_7_7:
  %er64_0_7_7 = zext i32 %er_0_7_7 to i64
  %eyrow_0_7_7 = mul i64 %er64_0_7_7, %n64
  %eyidx_0_7_7 = add i64 %eyrow_0_7_7, %ecol64_7
  %eyptr_0_7_7 = getelementptr half, ptr addrspace(1) %yl, i64 %eyidx_0_7_7
  %eval_0_7_7 = extractelement <8 x float> %eacc_u0_7, i32 7
  %eval_0_7_7_h = fptrunc float %eval_0_7_7 to half
  store half %eval_0_7_7_h, ptr addrspace(1) %eyptr_0_7_7, align 2
  br label %epi_n_0_7_7
epi_n_0_7_7:
  br label %epi_u_end_0_7
epi_u_end_0_7:
  br label %epi_j7_end
epi_j7_end:
  ret void
}
