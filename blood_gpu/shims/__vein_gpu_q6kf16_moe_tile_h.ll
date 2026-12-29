define internal void @__vein_gpu_q6kf16_moe_tile_h(i64 %a, i64 %b, i64 %y, i64 %rows_in, i64 %rows_out, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {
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
  %sub_par = and i32 %sub_lane, 1
  %f_c = xor i32 %half_id, %sub_par
  %rb_first_base = add i32 %sub_lane, 0
  %rb_second_base = add i32 %sub_lane, 258
  %nq = ashr i32 %k, 8
  %nstage = shl i32 %nq, 2
  %al = inttoptr i64 %a to ptr addrspace(1)
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %yl = inttoptr i64 %y to ptr addrspace(1)
  %rol = inttoptr i64 %rows_out to ptr addrspace(1)
  %ril = inttoptr i64 %rows_in to ptr addrspace(1)
  %w16 = shl i32 %wave_id, 4
  %has_k = icmp sgt i32 %nstage, 0
  br i1 %has_k, label %setup, label %epilogue
setup:
  %nq64 = zext i32 %nq to i64
  %row_bytes = mul i64 %nq64, 210
  %rbase = add i32 %row0, %w16
  %row = add i32 %rbase, %sub_lane
  %row_live = icmp slt i32 %row, %m
  %row_safe = select i1 %row_live, i32 %row, i32 0
  %row_safe64 = zext i32 %row_safe to i64
  %row_off = mul i64 %row_safe64, %row_bytes
  %wrow = getelementptr i8, ptr addrspace(1) %al, i64 %row_off
  %f_c16 = shl i32 %f_c, 4
  %f_c16_64 = zext i32 %f_c16 to i64
  %f_c_sh0 = shl i32 %f_c, 3
  %f_c_sh1 = add i32 %f_c_sh0, 16
  %k64 = zext i32 %k to i64
  %brow = shl i64 %k64, 1
  %achk0 = add i32 %tid, 0
  %at0 = lshr i32 %achk0, 3
  %asub0 = and i32 %achk0, 7
  %acol0 = add i32 %col0, %at0
  %acol_in0 = icmp slt i32 %acol0, %n
  %at_in0 = icmp slt i32 %at0, %live_rows
  %ainok0 = and i1 %acol_in0, %at_in0
  %aridx0 = select i1 %ainok0, i32 %acol0, i32 0
  %aridx64_0 = zext i32 %aridx0 to i64
  %armap0 = getelementptr i32, ptr addrspace(1) %ril, i64 %aridx64_0
  %arsrc0 = load i32, ptr addrspace(1) %armap0, align 4
  %arsrc_ok0 = icmp sge i32 %arsrc0, 0
  %alive0 = and i1 %ainok0, %arsrc_ok0
  %acols0 = select i1 %alive0, i32 %arsrc0, i32 0
  %acol64_0 = zext i32 %acols0 to i64
  %abrow0 = mul i64 %acol64_0, %brow
  %asub16_0 = shl i32 %asub0, 4
  %asub64_0 = zext i32 %asub16_0 to i64
  %aboff0 = add i64 %abrow0, %asub64_0
  %abase0 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff0
  %aslot_m0 = mul i32 %asub0, 129
  %aslot0 = add i32 %aslot_m0, %at0
  %aslot16_0 = shl i32 %aslot0, 4
  %s_act_wr0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %aslot16_0
  %achk1 = add i32 %tid, 256
  %at1 = lshr i32 %achk1, 3
  %asub1 = and i32 %achk1, 7
  %acol1 = add i32 %col0, %at1
  %acol_in1 = icmp slt i32 %acol1, %n
  %at_in1 = icmp slt i32 %at1, %live_rows
  %ainok1 = and i1 %acol_in1, %at_in1
  %aridx1 = select i1 %ainok1, i32 %acol1, i32 0
  %aridx64_1 = zext i32 %aridx1 to i64
  %armap1 = getelementptr i32, ptr addrspace(1) %ril, i64 %aridx64_1
  %arsrc1 = load i32, ptr addrspace(1) %armap1, align 4
  %arsrc_ok1 = icmp sge i32 %arsrc1, 0
  %alive1 = and i1 %ainok1, %arsrc_ok1
  %acols1 = select i1 %alive1, i32 %arsrc1, i32 0
  %acol64_1 = zext i32 %acols1 to i64
  %abrow1 = mul i64 %acol64_1, %brow
  %asub16_1 = shl i32 %asub1, 4
  %asub64_1 = zext i32 %asub16_1 to i64
  %aboff1 = add i64 %abrow1, %asub64_1
  %abase1 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff1
  %aslot_m1 = mul i32 %asub1, 129
  %aslot1 = add i32 %aslot_m1, %at1
  %aslot16_1 = shl i32 %aslot1, 4
  %s_act_wr1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %aslot16_1
  %achk2 = add i32 %tid, 512
  %at2 = lshr i32 %achk2, 3
  %asub2 = and i32 %achk2, 7
  %acol2 = add i32 %col0, %at2
  %acol_in2 = icmp slt i32 %acol2, %n
  %at_in2 = icmp slt i32 %at2, %live_rows
  %ainok2 = and i1 %acol_in2, %at_in2
  %aridx2 = select i1 %ainok2, i32 %acol2, i32 0
  %aridx64_2 = zext i32 %aridx2 to i64
  %armap2 = getelementptr i32, ptr addrspace(1) %ril, i64 %aridx64_2
  %arsrc2 = load i32, ptr addrspace(1) %armap2, align 4
  %arsrc_ok2 = icmp sge i32 %arsrc2, 0
  %alive2 = and i1 %ainok2, %arsrc_ok2
  %acols2 = select i1 %alive2, i32 %arsrc2, i32 0
  %acol64_2 = zext i32 %acols2 to i64
  %abrow2 = mul i64 %acol64_2, %brow
  %asub16_2 = shl i32 %asub2, 4
  %asub64_2 = zext i32 %asub16_2 to i64
  %aboff2 = add i64 %abrow2, %asub64_2
  %abase2 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff2
  %aslot_m2 = mul i32 %asub2, 129
  %aslot2 = add i32 %aslot_m2, %at2
  %aslot16_2 = shl i32 %aslot2, 4
  %s_act_wr2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %aslot16_2
  %achk3 = add i32 %tid, 768
  %at3 = lshr i32 %achk3, 3
  %asub3 = and i32 %achk3, 7
  %acol3 = add i32 %col0, %at3
  %acol_in3 = icmp slt i32 %acol3, %n
  %at_in3 = icmp slt i32 %at3, %live_rows
  %ainok3 = and i1 %acol_in3, %at_in3
  %aridx3 = select i1 %ainok3, i32 %acol3, i32 0
  %aridx64_3 = zext i32 %aridx3 to i64
  %armap3 = getelementptr i32, ptr addrspace(1) %ril, i64 %aridx64_3
  %arsrc3 = load i32, ptr addrspace(1) %armap3, align 4
  %arsrc_ok3 = icmp sge i32 %arsrc3, 0
  %alive3 = and i1 %ainok3, %arsrc_ok3
  %acols3 = select i1 %alive3, i32 %arsrc3, i32 0
  %acol64_3 = zext i32 %acols3 to i64
  %abrow3 = mul i64 %acol64_3, %brow
  %asub16_3 = shl i32 %asub3, 4
  %asub64_3 = zext i32 %asub16_3 to i64
  %aboff3 = add i64 %abrow3, %asub64_3
  %abase3 = getelementptr i8, ptr addrspace(1) %bl, i64 %aboff3
  %aslot_m3 = mul i32 %asub3, 129
  %aslot3 = add i32 %aslot_m3, %at3
  %aslot16_3 = shl i32 %aslot3, 4
  %s_act_wr3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %aslot16_3
  %magic2 = bitcast i32 -467606496 to <2 x half>
  %zero_h = fptrunc float 0.0 to half
  %init_g = and i32 0, 3
  %init_sb = lshr i32 0, 2
  %init_sb64 = zext i32 %init_sb to i64
  %init_sboff = mul i64 %init_sb64, 210
  %init_base = getelementptr i8, ptr addrspace(1) %wrow, i64 %init_sboff
  %init_nh = lshr i32 %init_g, 1
  %init_nh32 = shl i32 %init_nh, 5
  %init_qh_off = add i32 %init_nh32, 128
  %init_qh_off2 = add i32 %init_qh_off, %f_c16
  %init_qh64 = zext i32 %init_qh_off2 to i64
  %init_qhptr = getelementptr i8, ptr addrspace(1) %init_base, i64 %init_qh64
  %init_qh = load <4 x i32>, ptr addrspace(1) %init_qhptr, align 2
  %init_cbase = mul i32 %init_nh, 64
  %init_c0_off = add i32 %init_cbase, 0
  %init_c0_off2 = add i32 %init_c0_off, %f_c16
  %init_c0_64 = zext i32 %init_c0_off2 to i64
  %init_c0_ptr = getelementptr i8, ptr addrspace(1) %init_base, i64 %init_c0_64
  %init_w0 = load <4 x i32>, ptr addrspace(1) %init_c0_ptr, align 2
  %init_c1_off = add i32 %init_cbase, 32
  %init_c1_off2 = add i32 %init_c1_off, %f_c16
  %init_c1_64 = zext i32 %init_c1_off2 to i64
  %init_c1_ptr = getelementptr i8, ptr addrspace(1) %init_base, i64 %init_c1_64
  %init_w1 = load <4 x i32>, ptr addrspace(1) %init_c1_ptr, align 2
  %init_scptr = getelementptr i8, ptr addrspace(1) %init_base, i64 192
  %init_scw = load <4 x i32>, ptr addrspace(1) %init_scptr, align 2
  %init_dptr = getelementptr i8, ptr addrspace(1) %init_base, i64 208
  %init_d = load i16, ptr addrspace(1) %init_dptr, align 2
  %init_stb = shl i32 0, 7
  %init_st64 = zext i32 %init_stb to i64
  br i1 %alive0, label %init_ld0, label %init_sk0
init_ld0:
  %init_aptr0 = getelementptr i8, ptr addrspace(1) %abase0, i64 %init_st64
  %init_ald0 = load <4 x i32>, ptr addrspace(1) %init_aptr0, align 16
  br label %init_jn0
init_sk0:
  br label %init_jn0
init_jn0:
  %init_ad0 = phi <4 x i32> [ %init_ald0, %init_ld0 ], [ zeroinitializer, %init_sk0 ]
  br i1 %alive1, label %init_ld1, label %init_sk1
init_ld1:
  %init_aptr1 = getelementptr i8, ptr addrspace(1) %abase1, i64 %init_st64
  %init_ald1 = load <4 x i32>, ptr addrspace(1) %init_aptr1, align 16
  br label %init_jn1
init_sk1:
  br label %init_jn1
init_jn1:
  %init_ad1 = phi <4 x i32> [ %init_ald1, %init_ld1 ], [ zeroinitializer, %init_sk1 ]
  br i1 %alive2, label %init_ld2, label %init_sk2
init_ld2:
  %init_aptr2 = getelementptr i8, ptr addrspace(1) %abase2, i64 %init_st64
  %init_ald2 = load <4 x i32>, ptr addrspace(1) %init_aptr2, align 16
  br label %init_jn2
init_sk2:
  br label %init_jn2
init_jn2:
  %init_ad2 = phi <4 x i32> [ %init_ald2, %init_ld2 ], [ zeroinitializer, %init_sk2 ]
  br i1 %alive3, label %init_ld3, label %init_sk3
init_ld3:
  %init_aptr3 = getelementptr i8, ptr addrspace(1) %abase3, i64 %init_st64
  %init_ald3 = load <4 x i32>, ptr addrspace(1) %init_aptr3, align 16
  br label %init_jn3
init_sk3:
  br label %init_jn3
init_jn3:
  %init_ad3 = phi <4 x i32> [ %init_ald3, %init_ld3 ], [ zeroinitializer, %init_sk3 ]
  br label %preload_done
preload_done:
  br label %stage_loop
stage_loop:
  %stage = phi i32 [ 0, %preload_done ], [ %stage1, %stage_latch ]
  %cur_qh = phi <4 x i32> [ %init_qh, %preload_done ], [ %next_qh, %stage_latch ]
  %cur_d = phi i16 [ %init_d, %preload_done ], [ %next_d, %stage_latch ]
  %cur_w0 = phi <4 x i32> [ %init_w0, %preload_done ], [ %next_w0, %stage_latch ]
  %cur_w1 = phi <4 x i32> [ %init_w1, %preload_done ], [ %next_w1, %stage_latch ]
  %cur_scw = phi <4 x i32> [ %init_scw, %preload_done ], [ %next_scw, %stage_latch ]
  %cur_ad0 = phi <4 x i32> [ %init_ad0, %preload_done ], [ %next_ad0, %stage_latch ]
  %cur_ad1 = phi <4 x i32> [ %init_ad1, %preload_done ], [ %next_ad1, %stage_latch ]
  %cur_ad2 = phi <4 x i32> [ %init_ad2, %preload_done ], [ %next_ad2, %stage_latch ]
  %cur_ad3 = phi <4 x i32> [ %init_ad3, %preload_done ], [ %next_ad3, %stage_latch ]
  %acc_u0_0 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_0_k1, %stage_latch ]
  %acc_u0_1 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_1_k1, %stage_latch ]
  %acc_u0_2 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_2_k1, %stage_latch ]
  %acc_u0_3 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_3_k1, %stage_latch ]
  %acc_u0_4 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_4_k1, %stage_latch ]
  %acc_u0_5 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_5_k1, %stage_latch ]
  %acc_u0_6 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_6_k1, %stage_latch ]
  %acc_u0_7 = phi <8 x float> [ zeroinitializer, %preload_done ], [ %acc_u0_7_k1, %stage_latch ]
  %stage1 = add i32 %stage, 1
  %has_next = icmp slt i32 %stage1, %nstage
  store <4 x i32> %cur_ad0, ptr addrspace(3) %s_act_wr0, align 16
  store <4 x i32> %cur_ad1, ptr addrspace(3) %s_act_wr1, align 16
  store <4 x i32> %cur_ad2, ptr addrspace(3) %s_act_wr2, align 16
  store <4 x i32> %cur_ad3, ptr addrspace(3) %s_act_wr3, align 16
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  br i1 %has_next, label %prefetch, label %prefetch_skip
prefetch:
  %pf_g = and i32 %stage1, 3
  %pf_odd = and i32 %pf_g, 1
  %pf_skip_w = icmp ne i32 %pf_odd, 0
  br i1 %pf_skip_w, label %pf_odd_blk, label %pf_even_blk
pf_odd_blk:
  br label %pf_w_done
pf_even_blk:
  %pf_even = icmp eq i32 %pf_g, 0
  br i1 %pf_even, label %pf_g0, label %pf_g2
pf_g0:
  %pf0_g = and i32 %stage1, 3
  %pf0_sb = lshr i32 %stage1, 2
  %pf0_sb64 = zext i32 %pf0_sb to i64
  %pf0_sboff = mul i64 %pf0_sb64, 210
  %pf0_base = getelementptr i8, ptr addrspace(1) %wrow, i64 %pf0_sboff
  %pf0_nh = lshr i32 %pf0_g, 1
  %pf0_nh32 = shl i32 %pf0_nh, 5
  %pf0_qh_off = add i32 %pf0_nh32, 128
  %pf0_qh_off2 = add i32 %pf0_qh_off, %f_c16
  %pf0_qh64 = zext i32 %pf0_qh_off2 to i64
  %pf0_qhptr = getelementptr i8, ptr addrspace(1) %pf0_base, i64 %pf0_qh64
  %pf0_qh = load <4 x i32>, ptr addrspace(1) %pf0_qhptr, align 2
  %pf0_cbase = mul i32 %pf0_nh, 64
  %pf0_c0_off = add i32 %pf0_cbase, 0
  %pf0_c0_off2 = add i32 %pf0_c0_off, %f_c16
  %pf0_c0_64 = zext i32 %pf0_c0_off2 to i64
  %pf0_c0_ptr = getelementptr i8, ptr addrspace(1) %pf0_base, i64 %pf0_c0_64
  %pf0_w0 = load <4 x i32>, ptr addrspace(1) %pf0_c0_ptr, align 2
  %pf0_c1_off = add i32 %pf0_cbase, 32
  %pf0_c1_off2 = add i32 %pf0_c1_off, %f_c16
  %pf0_c1_64 = zext i32 %pf0_c1_off2 to i64
  %pf0_c1_ptr = getelementptr i8, ptr addrspace(1) %pf0_base, i64 %pf0_c1_64
  %pf0_w1 = load <4 x i32>, ptr addrspace(1) %pf0_c1_ptr, align 2
  %pf0_scptr = getelementptr i8, ptr addrspace(1) %pf0_base, i64 192
  %pf0_scw = load <4 x i32>, ptr addrspace(1) %pf0_scptr, align 2
  %pf0_dptr = getelementptr i8, ptr addrspace(1) %pf0_base, i64 208
  %pf0_d = load i16, ptr addrspace(1) %pf0_dptr, align 2
  br label %pf_even_done
pf_g2:
  %pf2_g = and i32 %stage1, 3
  %pf2_sb = lshr i32 %stage1, 2
  %pf2_sb64 = zext i32 %pf2_sb to i64
  %pf2_sboff = mul i64 %pf2_sb64, 210
  %pf2_base = getelementptr i8, ptr addrspace(1) %wrow, i64 %pf2_sboff
  %pf2_nh = lshr i32 %pf2_g, 1
  %pf2_nh32 = shl i32 %pf2_nh, 5
  %pf2_qh_off = add i32 %pf2_nh32, 128
  %pf2_qh_off2 = add i32 %pf2_qh_off, %f_c16
  %pf2_qh64 = zext i32 %pf2_qh_off2 to i64
  %pf2_qhptr = getelementptr i8, ptr addrspace(1) %pf2_base, i64 %pf2_qh64
  %pf2_qh = load <4 x i32>, ptr addrspace(1) %pf2_qhptr, align 2
  %pf2_cbase = mul i32 %pf2_nh, 64
  %pf2_c0_off = add i32 %pf2_cbase, 0
  %pf2_c0_off2 = add i32 %pf2_c0_off, %f_c16
  %pf2_c0_64 = zext i32 %pf2_c0_off2 to i64
  %pf2_c0_ptr = getelementptr i8, ptr addrspace(1) %pf2_base, i64 %pf2_c0_64
  %pf2_w0 = load <4 x i32>, ptr addrspace(1) %pf2_c0_ptr, align 2
  %pf2_c1_off = add i32 %pf2_cbase, 32
  %pf2_c1_off2 = add i32 %pf2_c1_off, %f_c16
  %pf2_c1_64 = zext i32 %pf2_c1_off2 to i64
  %pf2_c1_ptr = getelementptr i8, ptr addrspace(1) %pf2_base, i64 %pf2_c1_64
  %pf2_w1 = load <4 x i32>, ptr addrspace(1) %pf2_c1_ptr, align 2
  br label %pf_even_done
pf_even_done:
  %pf_qh_e = phi <4 x i32> [ %pf0_qh, %pf_g0 ], [ %pf2_qh, %pf_g2 ]
  %pf_w0_e = phi <4 x i32> [ %pf0_w0, %pf_g0 ], [ %pf2_w0, %pf_g2 ]
  %pf_w1_e = phi <4 x i32> [ %pf0_w1, %pf_g0 ], [ %pf2_w1, %pf_g2 ]
  %pf_d_e = phi i16 [ %pf0_d, %pf_g0 ], [ %cur_d, %pf_g2 ]
  %pf_scw_e = phi <4 x i32> [ %pf0_scw, %pf_g0 ], [ %cur_scw, %pf_g2 ]
  br label %pf_w_done
pf_w_done:
  %pf_qh_m = phi <4 x i32> [ %pf_qh_e, %pf_even_done ], [ %cur_qh, %pf_odd_blk ]
  %pf_w0_m = phi <4 x i32> [ %pf_w0_e, %pf_even_done ], [ %cur_w0, %pf_odd_blk ]
  %pf_w1_m = phi <4 x i32> [ %pf_w1_e, %pf_even_done ], [ %cur_w1, %pf_odd_blk ]
  %pf_d_m = phi i16 [ %pf_d_e, %pf_even_done ], [ %cur_d, %pf_odd_blk ]
  %pf_scw_m = phi <4 x i32> [ %pf_scw_e, %pf_even_done ], [ %cur_scw, %pf_odd_blk ]
  %pf_stb = shl i32 %stage1, 7
  %pf_st64 = zext i32 %pf_stb to i64
  br i1 %alive0, label %pf_ld0, label %pf_sk0
pf_ld0:
  %pf_aptr0 = getelementptr i8, ptr addrspace(1) %abase0, i64 %pf_st64
  %pf_ald0 = load <4 x i32>, ptr addrspace(1) %pf_aptr0, align 16
  br label %pf_jn0
pf_sk0:
  br label %pf_jn0
pf_jn0:
  %pf_ad0 = phi <4 x i32> [ %pf_ald0, %pf_ld0 ], [ zeroinitializer, %pf_sk0 ]
  br i1 %alive1, label %pf_ld1, label %pf_sk1
pf_ld1:
  %pf_aptr1 = getelementptr i8, ptr addrspace(1) %abase1, i64 %pf_st64
  %pf_ald1 = load <4 x i32>, ptr addrspace(1) %pf_aptr1, align 16
  br label %pf_jn1
pf_sk1:
  br label %pf_jn1
pf_jn1:
  %pf_ad1 = phi <4 x i32> [ %pf_ald1, %pf_ld1 ], [ zeroinitializer, %pf_sk1 ]
  br i1 %alive2, label %pf_ld2, label %pf_sk2
pf_ld2:
  %pf_aptr2 = getelementptr i8, ptr addrspace(1) %abase2, i64 %pf_st64
  %pf_ald2 = load <4 x i32>, ptr addrspace(1) %pf_aptr2, align 16
  br label %pf_jn2
pf_sk2:
  br label %pf_jn2
pf_jn2:
  %pf_ad2 = phi <4 x i32> [ %pf_ald2, %pf_ld2 ], [ zeroinitializer, %pf_sk2 ]
  br i1 %alive3, label %pf_ld3, label %pf_sk3
pf_ld3:
  %pf_aptr3 = getelementptr i8, ptr addrspace(1) %abase3, i64 %pf_st64
  %pf_ald3 = load <4 x i32>, ptr addrspace(1) %pf_aptr3, align 16
  br label %pf_jn3
pf_sk3:
  br label %pf_jn3
pf_jn3:
  %pf_ad3 = phi <4 x i32> [ %pf_ald3, %pf_ld3 ], [ zeroinitializer, %pf_sk3 ]
  br label %merge
prefetch_skip:
  br label %merge
merge:
  %next_qh = phi <4 x i32> [ %pf_qh_m, %pf_jn3 ], [ %cur_qh, %prefetch_skip ]
  %next_d = phi i16 [ %pf_d_m, %pf_jn3 ], [ %cur_d, %prefetch_skip ]
  %next_w0 = phi <4 x i32> [ %pf_w0_m, %pf_jn3 ], [ %cur_w0, %prefetch_skip ]
  %next_w1 = phi <4 x i32> [ %pf_w1_m, %pf_jn3 ], [ %cur_w1, %prefetch_skip ]
  %next_scw = phi <4 x i32> [ %pf_scw_m, %pf_jn3 ], [ %cur_scw, %prefetch_skip ]
  %next_ad0 = phi <4 x i32> [ %pf_ad0, %pf_jn3 ], [ %cur_ad0, %prefetch_skip ]
  %next_ad1 = phi <4 x i32> [ %pf_ad1, %pf_jn3 ], [ %cur_ad1, %prefetch_skip ]
  %next_ad2 = phi <4 x i32> [ %pf_ad2, %pf_jn3 ], [ %cur_ad2, %prefetch_skip ]
  %next_ad3 = phi <4 x i32> [ %pf_ad3, %pf_jn3 ], [ %cur_ad3, %prefetch_skip ]
  %g = and i32 %stage, 3
  %d_h = bitcast i16 %cur_d to half
  %d_f = fpext half %d_h to float
  %godd = and i32 %g, 1
  %sh_lo_s = shl i32 %godd, 2
  %sh_hi0_s = shl i32 %godd, 2
  %sh_hi1_s = add i32 %sh_hi0_s, 2
  %sh_lo_v0 = insertelement <4 x i32> poison, i32 %sh_lo_s, i32 0
  %sh_lo = shufflevector <4 x i32> %sh_lo_v0, <4 x i32> poison, <4 x i32> zeroinitializer
  %sh_hi0_v0 = insertelement <4 x i32> poison, i32 %sh_hi0_s, i32 0
  %sh_hi0 = shufflevector <4 x i32> %sh_hi0_v0, <4 x i32> poison, <4 x i32> zeroinitializer
  %sh_hi1_v0 = insertelement <4 x i32> poison, i32 %sh_hi1_s, i32 0
  %sh_hi1 = shufflevector <4 x i32> %sh_hi1_v0, <4 x i32> poison, <4 x i32> zeroinitializer
  %qh_w0 = extractelement <4 x i32> %cur_qh, i32 0
  %qh_w1 = extractelement <4 x i32> %cur_qh, i32 1
  %qh_w2 = extractelement <4 x i32> %cur_qh, i32 2
  %qh_w3 = extractelement <4 x i32> %cur_qh, i32 3
  %scw_w = extractelement <4 x i32> %cur_scw, i32 %g
  %sc0_sh = lshr i32 %scw_w, %f_c_sh0
  %sc_i8_k0 = trunc i32 %sc0_sh to i8
  %sc_i32_k0 = sext i8 %sc_i8_k0 to i32
  %sc_f_k0 = sitofp i32 %sc_i32_k0 to float
  %scalef_k0 = fmul float %d_f, %sc_f_k0
  %scalelv_k0 = select i1 %row_live, float %scalef_k0, float 0.0
  %sch_k0 = fptrunc float %scalelv_k0 to half
  %sb_v0_k0 = insertelement <2 x half> poison, half %sch_k0, i32 0
  %sb_v1_k0 = insertelement <2 x half> %sb_v0_k0, half %zero_h, i32 1
  %scale2_k0 = shufflevector <2 x half> %sb_v1_k0, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %bias2_k0 = shufflevector <2 x half> %sb_v1_k0, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %q6_lo_s_k0 = lshr <4 x i32> %cur_w0, %sh_lo
  %q6_lo_m_k0 = and <4 x i32> %q6_lo_s_k0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %q6_hi_s_k0 = lshr <4 x i32> %cur_qh, %sh_hi0
  %q6_hi_m_k0 = and <4 x i32> %q6_hi_s_k0, <i32 50529027, i32 50529027, i32 50529027, i32 50529027>
  %q6_hi_sh_k0 = shl <4 x i32> %q6_hi_m_k0, <i32 4, i32 4, i32 4, i32 4>
  %c_all_k0 = or <4 x i32> %q6_lo_m_k0, %q6_hi_sh_k0
  %cw_k0_0 = extractelement <4 x i32> %c_all_k0, i32 0
  %p0_k0_0 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_0, i32 1684300900, i32 17104900)
  %p1_k0_0 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_0, i32 1684300900, i32 50790918)
  %p0h_k0_0 = bitcast i32 %p0_k0_0 to <2 x half>
  %p1h_k0_0 = bitcast i32 %p1_k0_0 to <2 x half>
  %q0_k0_0 = fadd <2 x half> %p0h_k0_0, %magic2
  %q1_k0_0 = fadd <2 x half> %p1h_k0_0, %magic2
  %h0_k0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k0_0, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %h1_k0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k0_0, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %u0_k0_0 = bitcast <2 x half> %h0_k0_0 to i32
  %u1_k0_0 = bitcast <2 x half> %h1_k0_0 to i32
  %pu0_k0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_0 = insertelement <8 x i32> poison, i32 %u0_k0_0, i32 0
  %aown_u0_k0_1 = insertelement <8 x i32> %aown_u0_k0_0, i32 %u1_k0_0, i32 1
  %apeer_u0_k0_0 = insertelement <8 x i32> poison, i32 %pu0_k0_0, i32 0
  %apeer_u0_k0_1 = insertelement <8 x i32> %apeer_u0_k0_0, i32 %pu1_k0_0, i32 1
  %cw_k0_1 = extractelement <4 x i32> %c_all_k0, i32 1
  %p0_k0_1 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_1, i32 1684300900, i32 17104900)
  %p1_k0_1 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_1, i32 1684300900, i32 50790918)
  %p0h_k0_1 = bitcast i32 %p0_k0_1 to <2 x half>
  %p1h_k0_1 = bitcast i32 %p1_k0_1 to <2 x half>
  %q0_k0_1 = fadd <2 x half> %p0h_k0_1, %magic2
  %q1_k0_1 = fadd <2 x half> %p1h_k0_1, %magic2
  %h0_k0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k0_1, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %h1_k0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k0_1, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %u0_k0_1 = bitcast <2 x half> %h0_k0_1 to i32
  %u1_k0_1 = bitcast <2 x half> %h1_k0_1 to i32
  %pu0_k0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_2 = insertelement <8 x i32> %aown_u0_k0_1, i32 %u0_k0_1, i32 2
  %aown_u0_k0_3 = insertelement <8 x i32> %aown_u0_k0_2, i32 %u1_k0_1, i32 3
  %apeer_u0_k0_2 = insertelement <8 x i32> %apeer_u0_k0_1, i32 %pu0_k0_1, i32 2
  %apeer_u0_k0_3 = insertelement <8 x i32> %apeer_u0_k0_2, i32 %pu1_k0_1, i32 3
  %cw_k0_2 = extractelement <4 x i32> %c_all_k0, i32 2
  %p0_k0_2 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_2, i32 1684300900, i32 17104900)
  %p1_k0_2 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_2, i32 1684300900, i32 50790918)
  %p0h_k0_2 = bitcast i32 %p0_k0_2 to <2 x half>
  %p1h_k0_2 = bitcast i32 %p1_k0_2 to <2 x half>
  %q0_k0_2 = fadd <2 x half> %p0h_k0_2, %magic2
  %q1_k0_2 = fadd <2 x half> %p1h_k0_2, %magic2
  %h0_k0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k0_2, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %h1_k0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k0_2, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %u0_k0_2 = bitcast <2 x half> %h0_k0_2 to i32
  %u1_k0_2 = bitcast <2 x half> %h1_k0_2 to i32
  %pu0_k0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_4 = insertelement <8 x i32> %aown_u0_k0_3, i32 %u0_k0_2, i32 4
  %aown_u0_k0_5 = insertelement <8 x i32> %aown_u0_k0_4, i32 %u1_k0_2, i32 5
  %apeer_u0_k0_4 = insertelement <8 x i32> %apeer_u0_k0_3, i32 %pu0_k0_2, i32 4
  %apeer_u0_k0_5 = insertelement <8 x i32> %apeer_u0_k0_4, i32 %pu1_k0_2, i32 5
  %cw_k0_3 = extractelement <4 x i32> %c_all_k0, i32 3
  %p0_k0_3 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_3, i32 1684300900, i32 17104900)
  %p1_k0_3 = call i32 @llvm.amdgcn.perm(i32 %cw_k0_3, i32 1684300900, i32 50790918)
  %p0h_k0_3 = bitcast i32 %p0_k0_3 to <2 x half>
  %p1h_k0_3 = bitcast i32 %p1_k0_3 to <2 x half>
  %q0_k0_3 = fadd <2 x half> %p0h_k0_3, %magic2
  %q1_k0_3 = fadd <2 x half> %p1h_k0_3, %magic2
  %h0_k0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k0_3, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %h1_k0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k0_3, <2 x half> %scale2_k0, <2 x half> %bias2_k0)
  %u0_k0_3 = bitcast <2 x half> %h0_k0_3 to i32
  %u1_k0_3 = bitcast <2 x half> %h1_k0_3 to i32
  %pu0_k0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k0_6 = insertelement <8 x i32> %aown_u0_k0_5, i32 %u0_k0_3, i32 6
  %aown_u0_k0_7 = insertelement <8 x i32> %aown_u0_k0_6, i32 %u1_k0_3, i32 7
  %apeer_u0_k0_6 = insertelement <8 x i32> %apeer_u0_k0_5, i32 %pu0_k0_3, i32 6
  %apeer_u0_k0_7 = insertelement <8 x i32> %apeer_u0_k0_6, i32 %pu1_k0_3, i32 7
  %a_lo_u0_k0 = bitcast <8 x i32> %aown_u0_k0_7 to <16 x half>
  %a_hi_u0_k0 = bitcast <8 x i32> %apeer_u0_k0_7 to <16 x half>
  br i1 %jlgt0, label %ld0j0_live, label %ld0j0_skip
ld0j0_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_0_0 = add i32 %rb_first_base, 0
  %lb_idx_k0_0_0 = shl i32 %lb_off_k0_0_0, 4
  %lb_ptr_k0_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_0_0
  %lb_v_k0_0_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_0_0, align 16
  %lb_off_k0_0_1 = add i32 %rb_first_base, 129
  %lb_idx_k0_0_1 = shl i32 %lb_off_k0_0_1, 4
  %lb_ptr_k0_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_0_1
  %lb_v_k0_0_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_0_1, align 16
  %lb_off_k0_0_2 = add i32 %rb_second_base, 0
  %lb_idx_k0_0_2 = shl i32 %lb_off_k0_0_2, 4
  %lb_ptr_k0_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_0_2
  %lb_v_k0_0_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_0_2, align 16
  %lb_off_k0_0_3 = add i32 %rb_second_base, 129
  %lb_idx_k0_0_3 = shl i32 %lb_off_k0_0_3, 4
  %lb_ptr_k0_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_0_3
  %lb_v_k0_0_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_0_3, align 16
  %lb_lo_k0_0 = shufflevector <4 x i32> %lb_v_k0_0_0, <4 x i32> %lb_v_k0_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_0 = shufflevector <4 x i32> %lb_v_k0_0_2, <4 x i32> %lb_v_k0_0_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_0 = bitcast <8 x i32> %lb_lo_k0_0 to <16 x half>
  %b_hi_k0_0 = bitcast <8 x i32> %lb_hi_k0_0 to <16 x half>
  %acc_u0_0_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_0, <8 x float> %acc_u0_0)
  %acc_u0_0_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_0, <8 x float> %acc_u0_0_k0_m)
  br label %ld0j0_end
ld0j0_skip:
  br label %ld0j0_end
ld0j0_end:
  %acc_u0_0_k0 = phi <8 x float> [ %acc_u0_0_k0_own, %ld0j0_live ], [ %acc_u0_0, %ld0j0_skip ]
  br i1 %jlgt1, label %ld0j1_live, label %ld0j1_skip
ld0j1_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_1_0 = add i32 %rb_first_base, 16
  %lb_idx_k0_1_0 = shl i32 %lb_off_k0_1_0, 4
  %lb_ptr_k0_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_1_0
  %lb_v_k0_1_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_1_0, align 16
  %lb_off_k0_1_1 = add i32 %rb_first_base, 145
  %lb_idx_k0_1_1 = shl i32 %lb_off_k0_1_1, 4
  %lb_ptr_k0_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_1_1
  %lb_v_k0_1_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_1_1, align 16
  %lb_off_k0_1_2 = add i32 %rb_second_base, 16
  %lb_idx_k0_1_2 = shl i32 %lb_off_k0_1_2, 4
  %lb_ptr_k0_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_1_2
  %lb_v_k0_1_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_1_2, align 16
  %lb_off_k0_1_3 = add i32 %rb_second_base, 145
  %lb_idx_k0_1_3 = shl i32 %lb_off_k0_1_3, 4
  %lb_ptr_k0_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_1_3
  %lb_v_k0_1_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_1_3, align 16
  %lb_lo_k0_1 = shufflevector <4 x i32> %lb_v_k0_1_0, <4 x i32> %lb_v_k0_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_1 = shufflevector <4 x i32> %lb_v_k0_1_2, <4 x i32> %lb_v_k0_1_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_1 = bitcast <8 x i32> %lb_lo_k0_1 to <16 x half>
  %b_hi_k0_1 = bitcast <8 x i32> %lb_hi_k0_1 to <16 x half>
  %acc_u0_1_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_1, <8 x float> %acc_u0_1)
  %acc_u0_1_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_1, <8 x float> %acc_u0_1_k0_m)
  br label %ld0j1_end
ld0j1_skip:
  br label %ld0j1_end
ld0j1_end:
  %acc_u0_1_k0 = phi <8 x float> [ %acc_u0_1_k0_own, %ld0j1_live ], [ %acc_u0_1, %ld0j1_skip ]
  br i1 %jlgt2, label %ld0j2_live, label %ld0j2_skip
ld0j2_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_2_0 = add i32 %rb_first_base, 32
  %lb_idx_k0_2_0 = shl i32 %lb_off_k0_2_0, 4
  %lb_ptr_k0_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_2_0
  %lb_v_k0_2_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_2_0, align 16
  %lb_off_k0_2_1 = add i32 %rb_first_base, 161
  %lb_idx_k0_2_1 = shl i32 %lb_off_k0_2_1, 4
  %lb_ptr_k0_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_2_1
  %lb_v_k0_2_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_2_1, align 16
  %lb_off_k0_2_2 = add i32 %rb_second_base, 32
  %lb_idx_k0_2_2 = shl i32 %lb_off_k0_2_2, 4
  %lb_ptr_k0_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_2_2
  %lb_v_k0_2_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_2_2, align 16
  %lb_off_k0_2_3 = add i32 %rb_second_base, 161
  %lb_idx_k0_2_3 = shl i32 %lb_off_k0_2_3, 4
  %lb_ptr_k0_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_2_3
  %lb_v_k0_2_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_2_3, align 16
  %lb_lo_k0_2 = shufflevector <4 x i32> %lb_v_k0_2_0, <4 x i32> %lb_v_k0_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_2 = shufflevector <4 x i32> %lb_v_k0_2_2, <4 x i32> %lb_v_k0_2_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_2 = bitcast <8 x i32> %lb_lo_k0_2 to <16 x half>
  %b_hi_k0_2 = bitcast <8 x i32> %lb_hi_k0_2 to <16 x half>
  %acc_u0_2_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_2, <8 x float> %acc_u0_2)
  %acc_u0_2_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_2, <8 x float> %acc_u0_2_k0_m)
  br label %ld0j2_end
ld0j2_skip:
  br label %ld0j2_end
ld0j2_end:
  %acc_u0_2_k0 = phi <8 x float> [ %acc_u0_2_k0_own, %ld0j2_live ], [ %acc_u0_2, %ld0j2_skip ]
  br i1 %jlgt3, label %ld0j3_live, label %ld0j3_skip
ld0j3_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_3_0 = add i32 %rb_first_base, 48
  %lb_idx_k0_3_0 = shl i32 %lb_off_k0_3_0, 4
  %lb_ptr_k0_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_3_0
  %lb_v_k0_3_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_3_0, align 16
  %lb_off_k0_3_1 = add i32 %rb_first_base, 177
  %lb_idx_k0_3_1 = shl i32 %lb_off_k0_3_1, 4
  %lb_ptr_k0_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_3_1
  %lb_v_k0_3_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_3_1, align 16
  %lb_off_k0_3_2 = add i32 %rb_second_base, 48
  %lb_idx_k0_3_2 = shl i32 %lb_off_k0_3_2, 4
  %lb_ptr_k0_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_3_2
  %lb_v_k0_3_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_3_2, align 16
  %lb_off_k0_3_3 = add i32 %rb_second_base, 177
  %lb_idx_k0_3_3 = shl i32 %lb_off_k0_3_3, 4
  %lb_ptr_k0_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_3_3
  %lb_v_k0_3_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_3_3, align 16
  %lb_lo_k0_3 = shufflevector <4 x i32> %lb_v_k0_3_0, <4 x i32> %lb_v_k0_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_3 = shufflevector <4 x i32> %lb_v_k0_3_2, <4 x i32> %lb_v_k0_3_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_3 = bitcast <8 x i32> %lb_lo_k0_3 to <16 x half>
  %b_hi_k0_3 = bitcast <8 x i32> %lb_hi_k0_3 to <16 x half>
  %acc_u0_3_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_3, <8 x float> %acc_u0_3)
  %acc_u0_3_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_3, <8 x float> %acc_u0_3_k0_m)
  br label %ld0j3_end
ld0j3_skip:
  br label %ld0j3_end
ld0j3_end:
  %acc_u0_3_k0 = phi <8 x float> [ %acc_u0_3_k0_own, %ld0j3_live ], [ %acc_u0_3, %ld0j3_skip ]
  br i1 %jlgt4, label %ld0j4_live, label %ld0j4_skip
ld0j4_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_4_0 = add i32 %rb_first_base, 64
  %lb_idx_k0_4_0 = shl i32 %lb_off_k0_4_0, 4
  %lb_ptr_k0_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_4_0
  %lb_v_k0_4_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_4_0, align 16
  %lb_off_k0_4_1 = add i32 %rb_first_base, 193
  %lb_idx_k0_4_1 = shl i32 %lb_off_k0_4_1, 4
  %lb_ptr_k0_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_4_1
  %lb_v_k0_4_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_4_1, align 16
  %lb_off_k0_4_2 = add i32 %rb_second_base, 64
  %lb_idx_k0_4_2 = shl i32 %lb_off_k0_4_2, 4
  %lb_ptr_k0_4_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_4_2
  %lb_v_k0_4_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_4_2, align 16
  %lb_off_k0_4_3 = add i32 %rb_second_base, 193
  %lb_idx_k0_4_3 = shl i32 %lb_off_k0_4_3, 4
  %lb_ptr_k0_4_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_4_3
  %lb_v_k0_4_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_4_3, align 16
  %lb_lo_k0_4 = shufflevector <4 x i32> %lb_v_k0_4_0, <4 x i32> %lb_v_k0_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_4 = shufflevector <4 x i32> %lb_v_k0_4_2, <4 x i32> %lb_v_k0_4_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_4 = bitcast <8 x i32> %lb_lo_k0_4 to <16 x half>
  %b_hi_k0_4 = bitcast <8 x i32> %lb_hi_k0_4 to <16 x half>
  %acc_u0_4_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_4, <8 x float> %acc_u0_4)
  %acc_u0_4_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_4, <8 x float> %acc_u0_4_k0_m)
  br label %ld0j4_end
ld0j4_skip:
  br label %ld0j4_end
ld0j4_end:
  %acc_u0_4_k0 = phi <8 x float> [ %acc_u0_4_k0_own, %ld0j4_live ], [ %acc_u0_4, %ld0j4_skip ]
  br i1 %jlgt5, label %ld0j5_live, label %ld0j5_skip
ld0j5_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_5_0 = add i32 %rb_first_base, 80
  %lb_idx_k0_5_0 = shl i32 %lb_off_k0_5_0, 4
  %lb_ptr_k0_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_5_0
  %lb_v_k0_5_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_5_0, align 16
  %lb_off_k0_5_1 = add i32 %rb_first_base, 209
  %lb_idx_k0_5_1 = shl i32 %lb_off_k0_5_1, 4
  %lb_ptr_k0_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_5_1
  %lb_v_k0_5_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_5_1, align 16
  %lb_off_k0_5_2 = add i32 %rb_second_base, 80
  %lb_idx_k0_5_2 = shl i32 %lb_off_k0_5_2, 4
  %lb_ptr_k0_5_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_5_2
  %lb_v_k0_5_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_5_2, align 16
  %lb_off_k0_5_3 = add i32 %rb_second_base, 209
  %lb_idx_k0_5_3 = shl i32 %lb_off_k0_5_3, 4
  %lb_ptr_k0_5_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_5_3
  %lb_v_k0_5_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_5_3, align 16
  %lb_lo_k0_5 = shufflevector <4 x i32> %lb_v_k0_5_0, <4 x i32> %lb_v_k0_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_5 = shufflevector <4 x i32> %lb_v_k0_5_2, <4 x i32> %lb_v_k0_5_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_5 = bitcast <8 x i32> %lb_lo_k0_5 to <16 x half>
  %b_hi_k0_5 = bitcast <8 x i32> %lb_hi_k0_5 to <16 x half>
  %acc_u0_5_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_5, <8 x float> %acc_u0_5)
  %acc_u0_5_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_5, <8 x float> %acc_u0_5_k0_m)
  br label %ld0j5_end
ld0j5_skip:
  br label %ld0j5_end
ld0j5_end:
  %acc_u0_5_k0 = phi <8 x float> [ %acc_u0_5_k0_own, %ld0j5_live ], [ %acc_u0_5, %ld0j5_skip ]
  br i1 %jlgt6, label %ld0j6_live, label %ld0j6_skip
ld0j6_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_6_0 = add i32 %rb_first_base, 96
  %lb_idx_k0_6_0 = shl i32 %lb_off_k0_6_0, 4
  %lb_ptr_k0_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_6_0
  %lb_v_k0_6_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_6_0, align 16
  %lb_off_k0_6_1 = add i32 %rb_first_base, 225
  %lb_idx_k0_6_1 = shl i32 %lb_off_k0_6_1, 4
  %lb_ptr_k0_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_6_1
  %lb_v_k0_6_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_6_1, align 16
  %lb_off_k0_6_2 = add i32 %rb_second_base, 96
  %lb_idx_k0_6_2 = shl i32 %lb_off_k0_6_2, 4
  %lb_ptr_k0_6_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_6_2
  %lb_v_k0_6_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_6_2, align 16
  %lb_off_k0_6_3 = add i32 %rb_second_base, 225
  %lb_idx_k0_6_3 = shl i32 %lb_off_k0_6_3, 4
  %lb_ptr_k0_6_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_6_3
  %lb_v_k0_6_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_6_3, align 16
  %lb_lo_k0_6 = shufflevector <4 x i32> %lb_v_k0_6_0, <4 x i32> %lb_v_k0_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_6 = shufflevector <4 x i32> %lb_v_k0_6_2, <4 x i32> %lb_v_k0_6_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_6 = bitcast <8 x i32> %lb_lo_k0_6 to <16 x half>
  %b_hi_k0_6 = bitcast <8 x i32> %lb_hi_k0_6 to <16 x half>
  %acc_u0_6_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_6, <8 x float> %acc_u0_6)
  %acc_u0_6_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_6, <8 x float> %acc_u0_6_k0_m)
  br label %ld0j6_end
ld0j6_skip:
  br label %ld0j6_end
ld0j6_end:
  %acc_u0_6_k0 = phi <8 x float> [ %acc_u0_6_k0_own, %ld0j6_live ], [ %acc_u0_6, %ld0j6_skip ]
  br i1 %jlgt7, label %ld0j7_live, label %ld0j7_skip
ld0j7_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k0_7_0 = add i32 %rb_first_base, 112
  %lb_idx_k0_7_0 = shl i32 %lb_off_k0_7_0, 4
  %lb_ptr_k0_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_7_0
  %lb_v_k0_7_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_7_0, align 16
  %lb_off_k0_7_1 = add i32 %rb_first_base, 241
  %lb_idx_k0_7_1 = shl i32 %lb_off_k0_7_1, 4
  %lb_ptr_k0_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_7_1
  %lb_v_k0_7_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_7_1, align 16
  %lb_off_k0_7_2 = add i32 %rb_second_base, 112
  %lb_idx_k0_7_2 = shl i32 %lb_off_k0_7_2, 4
  %lb_ptr_k0_7_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_7_2
  %lb_v_k0_7_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_7_2, align 16
  %lb_off_k0_7_3 = add i32 %rb_second_base, 241
  %lb_idx_k0_7_3 = shl i32 %lb_off_k0_7_3, 4
  %lb_ptr_k0_7_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k0_7_3
  %lb_v_k0_7_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k0_7_3, align 16
  %lb_lo_k0_7 = shufflevector <4 x i32> %lb_v_k0_7_0, <4 x i32> %lb_v_k0_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k0_7 = shufflevector <4 x i32> %lb_v_k0_7_2, <4 x i32> %lb_v_k0_7_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k0_7 = bitcast <8 x i32> %lb_lo_k0_7 to <16 x half>
  %b_hi_k0_7 = bitcast <8 x i32> %lb_hi_k0_7 to <16 x half>
  %acc_u0_7_k0_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k0, <16 x half> %b_lo_k0_7, <8 x float> %acc_u0_7)
  %acc_u0_7_k0_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k0, <16 x half> %b_hi_k0_7, <8 x float> %acc_u0_7_k0_m)
  br label %ld0j7_end
ld0j7_skip:
  br label %ld0j7_end
ld0j7_end:
  %acc_u0_7_k0 = phi <8 x float> [ %acc_u0_7_k0_own, %ld0j7_live ], [ %acc_u0_7, %ld0j7_skip ]
  %scw_w1 = extractelement <4 x i32> %cur_scw, i32 %g
  %sc1_sh = lshr i32 %scw_w1, %f_c_sh1
  %sc_i8_k1 = trunc i32 %sc1_sh to i8
  %sc_i32_k1 = sext i8 %sc_i8_k1 to i32
  %sc_f_k1 = sitofp i32 %sc_i32_k1 to float
  %scalef_k1 = fmul float %d_f, %sc_f_k1
  %scalelv_k1 = select i1 %row_live, float %scalef_k1, float 0.0
  %sch_k1 = fptrunc float %scalelv_k1 to half
  %sb_v0_k1 = insertelement <2 x half> poison, half %sch_k1, i32 0
  %sb_v1_k1 = insertelement <2 x half> %sb_v0_k1, half %zero_h, i32 1
  %scale2_k1 = shufflevector <2 x half> %sb_v1_k1, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %bias2_k1 = shufflevector <2 x half> %sb_v1_k1, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %q6_lo_s_k1 = lshr <4 x i32> %cur_w1, %sh_lo
  %q6_lo_m_k1 = and <4 x i32> %q6_lo_s_k1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %q6_hi_s_k1 = lshr <4 x i32> %cur_qh, %sh_hi1
  %q6_hi_m_k1 = and <4 x i32> %q6_hi_s_k1, <i32 50529027, i32 50529027, i32 50529027, i32 50529027>
  %q6_hi_sh_k1 = shl <4 x i32> %q6_hi_m_k1, <i32 4, i32 4, i32 4, i32 4>
  %c_all_k1 = or <4 x i32> %q6_lo_m_k1, %q6_hi_sh_k1
  %cw_k1_0 = extractelement <4 x i32> %c_all_k1, i32 0
  %p0_k1_0 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_0, i32 1684300900, i32 17104900)
  %p1_k1_0 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_0, i32 1684300900, i32 50790918)
  %p0h_k1_0 = bitcast i32 %p0_k1_0 to <2 x half>
  %p1h_k1_0 = bitcast i32 %p1_k1_0 to <2 x half>
  %q0_k1_0 = fadd <2 x half> %p0h_k1_0, %magic2
  %q1_k1_0 = fadd <2 x half> %p1h_k1_0, %magic2
  %h0_k1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k1_0, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %h1_k1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k1_0, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %u0_k1_0 = bitcast <2 x half> %h0_k1_0 to i32
  %u1_k1_0 = bitcast <2 x half> %h1_k1_0 to i32
  %pu0_k1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_0 = insertelement <8 x i32> poison, i32 %u0_k1_0, i32 0
  %aown_u0_k1_1 = insertelement <8 x i32> %aown_u0_k1_0, i32 %u1_k1_0, i32 1
  %apeer_u0_k1_0 = insertelement <8 x i32> poison, i32 %pu0_k1_0, i32 0
  %apeer_u0_k1_1 = insertelement <8 x i32> %apeer_u0_k1_0, i32 %pu1_k1_0, i32 1
  %cw_k1_1 = extractelement <4 x i32> %c_all_k1, i32 1
  %p0_k1_1 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_1, i32 1684300900, i32 17104900)
  %p1_k1_1 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_1, i32 1684300900, i32 50790918)
  %p0h_k1_1 = bitcast i32 %p0_k1_1 to <2 x half>
  %p1h_k1_1 = bitcast i32 %p1_k1_1 to <2 x half>
  %q0_k1_1 = fadd <2 x half> %p0h_k1_1, %magic2
  %q1_k1_1 = fadd <2 x half> %p1h_k1_1, %magic2
  %h0_k1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k1_1, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %h1_k1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k1_1, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %u0_k1_1 = bitcast <2 x half> %h0_k1_1 to i32
  %u1_k1_1 = bitcast <2 x half> %h1_k1_1 to i32
  %pu0_k1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_2 = insertelement <8 x i32> %aown_u0_k1_1, i32 %u0_k1_1, i32 2
  %aown_u0_k1_3 = insertelement <8 x i32> %aown_u0_k1_2, i32 %u1_k1_1, i32 3
  %apeer_u0_k1_2 = insertelement <8 x i32> %apeer_u0_k1_1, i32 %pu0_k1_1, i32 2
  %apeer_u0_k1_3 = insertelement <8 x i32> %apeer_u0_k1_2, i32 %pu1_k1_1, i32 3
  %cw_k1_2 = extractelement <4 x i32> %c_all_k1, i32 2
  %p0_k1_2 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_2, i32 1684300900, i32 17104900)
  %p1_k1_2 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_2, i32 1684300900, i32 50790918)
  %p0h_k1_2 = bitcast i32 %p0_k1_2 to <2 x half>
  %p1h_k1_2 = bitcast i32 %p1_k1_2 to <2 x half>
  %q0_k1_2 = fadd <2 x half> %p0h_k1_2, %magic2
  %q1_k1_2 = fadd <2 x half> %p1h_k1_2, %magic2
  %h0_k1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k1_2, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %h1_k1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k1_2, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %u0_k1_2 = bitcast <2 x half> %h0_k1_2 to i32
  %u1_k1_2 = bitcast <2 x half> %h1_k1_2 to i32
  %pu0_k1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_4 = insertelement <8 x i32> %aown_u0_k1_3, i32 %u0_k1_2, i32 4
  %aown_u0_k1_5 = insertelement <8 x i32> %aown_u0_k1_4, i32 %u1_k1_2, i32 5
  %apeer_u0_k1_4 = insertelement <8 x i32> %apeer_u0_k1_3, i32 %pu0_k1_2, i32 4
  %apeer_u0_k1_5 = insertelement <8 x i32> %apeer_u0_k1_4, i32 %pu1_k1_2, i32 5
  %cw_k1_3 = extractelement <4 x i32> %c_all_k1, i32 3
  %p0_k1_3 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_3, i32 1684300900, i32 17104900)
  %p1_k1_3 = call i32 @llvm.amdgcn.perm(i32 %cw_k1_3, i32 1684300900, i32 50790918)
  %p0h_k1_3 = bitcast i32 %p0_k1_3 to <2 x half>
  %p1h_k1_3 = bitcast i32 %p1_k1_3 to <2 x half>
  %q0_k1_3 = fadd <2 x half> %p0h_k1_3, %magic2
  %q1_k1_3 = fadd <2 x half> %p1h_k1_3, %magic2
  %h0_k1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q0_k1_3, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %h1_k1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %q1_k1_3, <2 x half> %scale2_k1, <2 x half> %bias2_k1)
  %u0_k1_3 = bitcast <2 x half> %h0_k1_3 to i32
  %u1_k1_3 = bitcast <2 x half> %h1_k1_3 to i32
  %pu0_k1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %aown_u0_k1_6 = insertelement <8 x i32> %aown_u0_k1_5, i32 %u0_k1_3, i32 6
  %aown_u0_k1_7 = insertelement <8 x i32> %aown_u0_k1_6, i32 %u1_k1_3, i32 7
  %apeer_u0_k1_6 = insertelement <8 x i32> %apeer_u0_k1_5, i32 %pu0_k1_3, i32 6
  %apeer_u0_k1_7 = insertelement <8 x i32> %apeer_u0_k1_6, i32 %pu1_k1_3, i32 7
  %a_lo_u0_k1 = bitcast <8 x i32> %aown_u0_k1_7 to <16 x half>
  %a_hi_u0_k1 = bitcast <8 x i32> %apeer_u0_k1_7 to <16 x half>
  br i1 %jlgt0, label %ld1j0_live, label %ld1j0_skip
ld1j0_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_0_0 = add i32 %rb_first_base, 516
  %lb_idx_k1_0_0 = shl i32 %lb_off_k1_0_0, 4
  %lb_ptr_k1_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_0_0
  %lb_v_k1_0_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_0_0, align 16
  %lb_off_k1_0_1 = add i32 %rb_first_base, 645
  %lb_idx_k1_0_1 = shl i32 %lb_off_k1_0_1, 4
  %lb_ptr_k1_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_0_1
  %lb_v_k1_0_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_0_1, align 16
  %lb_off_k1_0_2 = add i32 %rb_second_base, 516
  %lb_idx_k1_0_2 = shl i32 %lb_off_k1_0_2, 4
  %lb_ptr_k1_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_0_2
  %lb_v_k1_0_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_0_2, align 16
  %lb_off_k1_0_3 = add i32 %rb_second_base, 645
  %lb_idx_k1_0_3 = shl i32 %lb_off_k1_0_3, 4
  %lb_ptr_k1_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_0_3
  %lb_v_k1_0_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_0_3, align 16
  %lb_lo_k1_0 = shufflevector <4 x i32> %lb_v_k1_0_0, <4 x i32> %lb_v_k1_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_0 = shufflevector <4 x i32> %lb_v_k1_0_2, <4 x i32> %lb_v_k1_0_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_0 = bitcast <8 x i32> %lb_lo_k1_0 to <16 x half>
  %b_hi_k1_0 = bitcast <8 x i32> %lb_hi_k1_0 to <16 x half>
  %acc_u0_0_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_0, <8 x float> %acc_u0_0_k0)
  %acc_u0_0_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_0, <8 x float> %acc_u0_0_k1_m)
  br label %ld1j0_end
ld1j0_skip:
  br label %ld1j0_end
ld1j0_end:
  %acc_u0_0_k1 = phi <8 x float> [ %acc_u0_0_k1_own, %ld1j0_live ], [ %acc_u0_0_k0, %ld1j0_skip ]
  br i1 %jlgt1, label %ld1j1_live, label %ld1j1_skip
ld1j1_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_1_0 = add i32 %rb_first_base, 532
  %lb_idx_k1_1_0 = shl i32 %lb_off_k1_1_0, 4
  %lb_ptr_k1_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_1_0
  %lb_v_k1_1_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_1_0, align 16
  %lb_off_k1_1_1 = add i32 %rb_first_base, 661
  %lb_idx_k1_1_1 = shl i32 %lb_off_k1_1_1, 4
  %lb_ptr_k1_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_1_1
  %lb_v_k1_1_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_1_1, align 16
  %lb_off_k1_1_2 = add i32 %rb_second_base, 532
  %lb_idx_k1_1_2 = shl i32 %lb_off_k1_1_2, 4
  %lb_ptr_k1_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_1_2
  %lb_v_k1_1_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_1_2, align 16
  %lb_off_k1_1_3 = add i32 %rb_second_base, 661
  %lb_idx_k1_1_3 = shl i32 %lb_off_k1_1_3, 4
  %lb_ptr_k1_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_1_3
  %lb_v_k1_1_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_1_3, align 16
  %lb_lo_k1_1 = shufflevector <4 x i32> %lb_v_k1_1_0, <4 x i32> %lb_v_k1_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_1 = shufflevector <4 x i32> %lb_v_k1_1_2, <4 x i32> %lb_v_k1_1_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_1 = bitcast <8 x i32> %lb_lo_k1_1 to <16 x half>
  %b_hi_k1_1 = bitcast <8 x i32> %lb_hi_k1_1 to <16 x half>
  %acc_u0_1_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_1, <8 x float> %acc_u0_1_k0)
  %acc_u0_1_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_1, <8 x float> %acc_u0_1_k1_m)
  br label %ld1j1_end
ld1j1_skip:
  br label %ld1j1_end
ld1j1_end:
  %acc_u0_1_k1 = phi <8 x float> [ %acc_u0_1_k1_own, %ld1j1_live ], [ %acc_u0_1_k0, %ld1j1_skip ]
  br i1 %jlgt2, label %ld1j2_live, label %ld1j2_skip
ld1j2_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_2_0 = add i32 %rb_first_base, 548
  %lb_idx_k1_2_0 = shl i32 %lb_off_k1_2_0, 4
  %lb_ptr_k1_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_2_0
  %lb_v_k1_2_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_2_0, align 16
  %lb_off_k1_2_1 = add i32 %rb_first_base, 677
  %lb_idx_k1_2_1 = shl i32 %lb_off_k1_2_1, 4
  %lb_ptr_k1_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_2_1
  %lb_v_k1_2_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_2_1, align 16
  %lb_off_k1_2_2 = add i32 %rb_second_base, 548
  %lb_idx_k1_2_2 = shl i32 %lb_off_k1_2_2, 4
  %lb_ptr_k1_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_2_2
  %lb_v_k1_2_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_2_2, align 16
  %lb_off_k1_2_3 = add i32 %rb_second_base, 677
  %lb_idx_k1_2_3 = shl i32 %lb_off_k1_2_3, 4
  %lb_ptr_k1_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_2_3
  %lb_v_k1_2_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_2_3, align 16
  %lb_lo_k1_2 = shufflevector <4 x i32> %lb_v_k1_2_0, <4 x i32> %lb_v_k1_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_2 = shufflevector <4 x i32> %lb_v_k1_2_2, <4 x i32> %lb_v_k1_2_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_2 = bitcast <8 x i32> %lb_lo_k1_2 to <16 x half>
  %b_hi_k1_2 = bitcast <8 x i32> %lb_hi_k1_2 to <16 x half>
  %acc_u0_2_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_2, <8 x float> %acc_u0_2_k0)
  %acc_u0_2_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_2, <8 x float> %acc_u0_2_k1_m)
  br label %ld1j2_end
ld1j2_skip:
  br label %ld1j2_end
ld1j2_end:
  %acc_u0_2_k1 = phi <8 x float> [ %acc_u0_2_k1_own, %ld1j2_live ], [ %acc_u0_2_k0, %ld1j2_skip ]
  br i1 %jlgt3, label %ld1j3_live, label %ld1j3_skip
ld1j3_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_3_0 = add i32 %rb_first_base, 564
  %lb_idx_k1_3_0 = shl i32 %lb_off_k1_3_0, 4
  %lb_ptr_k1_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_3_0
  %lb_v_k1_3_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_3_0, align 16
  %lb_off_k1_3_1 = add i32 %rb_first_base, 693
  %lb_idx_k1_3_1 = shl i32 %lb_off_k1_3_1, 4
  %lb_ptr_k1_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_3_1
  %lb_v_k1_3_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_3_1, align 16
  %lb_off_k1_3_2 = add i32 %rb_second_base, 564
  %lb_idx_k1_3_2 = shl i32 %lb_off_k1_3_2, 4
  %lb_ptr_k1_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_3_2
  %lb_v_k1_3_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_3_2, align 16
  %lb_off_k1_3_3 = add i32 %rb_second_base, 693
  %lb_idx_k1_3_3 = shl i32 %lb_off_k1_3_3, 4
  %lb_ptr_k1_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_3_3
  %lb_v_k1_3_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_3_3, align 16
  %lb_lo_k1_3 = shufflevector <4 x i32> %lb_v_k1_3_0, <4 x i32> %lb_v_k1_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_3 = shufflevector <4 x i32> %lb_v_k1_3_2, <4 x i32> %lb_v_k1_3_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_3 = bitcast <8 x i32> %lb_lo_k1_3 to <16 x half>
  %b_hi_k1_3 = bitcast <8 x i32> %lb_hi_k1_3 to <16 x half>
  %acc_u0_3_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_3, <8 x float> %acc_u0_3_k0)
  %acc_u0_3_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_3, <8 x float> %acc_u0_3_k1_m)
  br label %ld1j3_end
ld1j3_skip:
  br label %ld1j3_end
ld1j3_end:
  %acc_u0_3_k1 = phi <8 x float> [ %acc_u0_3_k1_own, %ld1j3_live ], [ %acc_u0_3_k0, %ld1j3_skip ]
  br i1 %jlgt4, label %ld1j4_live, label %ld1j4_skip
ld1j4_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_4_0 = add i32 %rb_first_base, 580
  %lb_idx_k1_4_0 = shl i32 %lb_off_k1_4_0, 4
  %lb_ptr_k1_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_4_0
  %lb_v_k1_4_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_4_0, align 16
  %lb_off_k1_4_1 = add i32 %rb_first_base, 709
  %lb_idx_k1_4_1 = shl i32 %lb_off_k1_4_1, 4
  %lb_ptr_k1_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_4_1
  %lb_v_k1_4_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_4_1, align 16
  %lb_off_k1_4_2 = add i32 %rb_second_base, 580
  %lb_idx_k1_4_2 = shl i32 %lb_off_k1_4_2, 4
  %lb_ptr_k1_4_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_4_2
  %lb_v_k1_4_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_4_2, align 16
  %lb_off_k1_4_3 = add i32 %rb_second_base, 709
  %lb_idx_k1_4_3 = shl i32 %lb_off_k1_4_3, 4
  %lb_ptr_k1_4_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_4_3
  %lb_v_k1_4_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_4_3, align 16
  %lb_lo_k1_4 = shufflevector <4 x i32> %lb_v_k1_4_0, <4 x i32> %lb_v_k1_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_4 = shufflevector <4 x i32> %lb_v_k1_4_2, <4 x i32> %lb_v_k1_4_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_4 = bitcast <8 x i32> %lb_lo_k1_4 to <16 x half>
  %b_hi_k1_4 = bitcast <8 x i32> %lb_hi_k1_4 to <16 x half>
  %acc_u0_4_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_4, <8 x float> %acc_u0_4_k0)
  %acc_u0_4_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_4, <8 x float> %acc_u0_4_k1_m)
  br label %ld1j4_end
ld1j4_skip:
  br label %ld1j4_end
ld1j4_end:
  %acc_u0_4_k1 = phi <8 x float> [ %acc_u0_4_k1_own, %ld1j4_live ], [ %acc_u0_4_k0, %ld1j4_skip ]
  br i1 %jlgt5, label %ld1j5_live, label %ld1j5_skip
ld1j5_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_5_0 = add i32 %rb_first_base, 596
  %lb_idx_k1_5_0 = shl i32 %lb_off_k1_5_0, 4
  %lb_ptr_k1_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_5_0
  %lb_v_k1_5_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_5_0, align 16
  %lb_off_k1_5_1 = add i32 %rb_first_base, 725
  %lb_idx_k1_5_1 = shl i32 %lb_off_k1_5_1, 4
  %lb_ptr_k1_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_5_1
  %lb_v_k1_5_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_5_1, align 16
  %lb_off_k1_5_2 = add i32 %rb_second_base, 596
  %lb_idx_k1_5_2 = shl i32 %lb_off_k1_5_2, 4
  %lb_ptr_k1_5_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_5_2
  %lb_v_k1_5_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_5_2, align 16
  %lb_off_k1_5_3 = add i32 %rb_second_base, 725
  %lb_idx_k1_5_3 = shl i32 %lb_off_k1_5_3, 4
  %lb_ptr_k1_5_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_5_3
  %lb_v_k1_5_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_5_3, align 16
  %lb_lo_k1_5 = shufflevector <4 x i32> %lb_v_k1_5_0, <4 x i32> %lb_v_k1_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_5 = shufflevector <4 x i32> %lb_v_k1_5_2, <4 x i32> %lb_v_k1_5_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_5 = bitcast <8 x i32> %lb_lo_k1_5 to <16 x half>
  %b_hi_k1_5 = bitcast <8 x i32> %lb_hi_k1_5 to <16 x half>
  %acc_u0_5_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_5, <8 x float> %acc_u0_5_k0)
  %acc_u0_5_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_5, <8 x float> %acc_u0_5_k1_m)
  br label %ld1j5_end
ld1j5_skip:
  br label %ld1j5_end
ld1j5_end:
  %acc_u0_5_k1 = phi <8 x float> [ %acc_u0_5_k1_own, %ld1j5_live ], [ %acc_u0_5_k0, %ld1j5_skip ]
  br i1 %jlgt6, label %ld1j6_live, label %ld1j6_skip
ld1j6_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_6_0 = add i32 %rb_first_base, 612
  %lb_idx_k1_6_0 = shl i32 %lb_off_k1_6_0, 4
  %lb_ptr_k1_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_6_0
  %lb_v_k1_6_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_6_0, align 16
  %lb_off_k1_6_1 = add i32 %rb_first_base, 741
  %lb_idx_k1_6_1 = shl i32 %lb_off_k1_6_1, 4
  %lb_ptr_k1_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_6_1
  %lb_v_k1_6_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_6_1, align 16
  %lb_off_k1_6_2 = add i32 %rb_second_base, 612
  %lb_idx_k1_6_2 = shl i32 %lb_off_k1_6_2, 4
  %lb_ptr_k1_6_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_6_2
  %lb_v_k1_6_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_6_2, align 16
  %lb_off_k1_6_3 = add i32 %rb_second_base, 741
  %lb_idx_k1_6_3 = shl i32 %lb_off_k1_6_3, 4
  %lb_ptr_k1_6_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_6_3
  %lb_v_k1_6_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_6_3, align 16
  %lb_lo_k1_6 = shufflevector <4 x i32> %lb_v_k1_6_0, <4 x i32> %lb_v_k1_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_6 = shufflevector <4 x i32> %lb_v_k1_6_2, <4 x i32> %lb_v_k1_6_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_6 = bitcast <8 x i32> %lb_lo_k1_6 to <16 x half>
  %b_hi_k1_6 = bitcast <8 x i32> %lb_hi_k1_6 to <16 x half>
  %acc_u0_6_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_6, <8 x float> %acc_u0_6_k0)
  %acc_u0_6_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_6, <8 x float> %acc_u0_6_k1_m)
  br label %ld1j6_end
ld1j6_skip:
  br label %ld1j6_end
ld1j6_end:
  %acc_u0_6_k1 = phi <8 x float> [ %acc_u0_6_k1_own, %ld1j6_live ], [ %acc_u0_6_k0, %ld1j6_skip ]
  br i1 %jlgt7, label %ld1j7_live, label %ld1j7_skip
ld1j7_live:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %lb_off_k1_7_0 = add i32 %rb_first_base, 628
  %lb_idx_k1_7_0 = shl i32 %lb_off_k1_7_0, 4
  %lb_ptr_k1_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_7_0
  %lb_v_k1_7_0 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_7_0, align 16
  %lb_off_k1_7_1 = add i32 %rb_first_base, 757
  %lb_idx_k1_7_1 = shl i32 %lb_off_k1_7_1, 4
  %lb_ptr_k1_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_7_1
  %lb_v_k1_7_1 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_7_1, align 16
  %lb_off_k1_7_2 = add i32 %rb_second_base, 628
  %lb_idx_k1_7_2 = shl i32 %lb_off_k1_7_2, 4
  %lb_ptr_k1_7_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_7_2
  %lb_v_k1_7_2 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_7_2, align 16
  %lb_off_k1_7_3 = add i32 %rb_second_base, 757
  %lb_idx_k1_7_3 = shl i32 %lb_off_k1_7_3, 4
  %lb_ptr_k1_7_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %lb_idx_k1_7_3
  %lb_v_k1_7_3 = load <4 x i32>, ptr addrspace(3) %lb_ptr_k1_7_3, align 16
  %lb_lo_k1_7 = shufflevector <4 x i32> %lb_v_k1_7_0, <4 x i32> %lb_v_k1_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %lb_hi_k1_7 = shufflevector <4 x i32> %lb_v_k1_7_2, <4 x i32> %lb_v_k1_7_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo_k1_7 = bitcast <8 x i32> %lb_lo_k1_7 to <16 x half>
  %b_hi_k1_7 = bitcast <8 x i32> %lb_hi_k1_7 to <16 x half>
  %acc_u0_7_k1_m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_lo_u0_k1, <16 x half> %b_lo_k1_7, <8 x float> %acc_u0_7_k0)
  %acc_u0_7_k1_own = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_hi_u0_k1, <16 x half> %b_hi_k1_7, <8 x float> %acc_u0_7_k1_m)
  br label %ld1j7_end
ld1j7_skip:
  br label %ld1j7_end
ld1j7_end:
  %acc_u0_7_k1 = phi <8 x float> [ %acc_u0_7_k1_own, %ld1j7_live ], [ %acc_u0_7_k0, %ld1j7_skip ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  br label %stage_latch
stage_latch:
  br i1 %has_next, label %stage_loop, label %epilogue
epilogue:
  %mx_eacc_0 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_0_k1, %stage_latch ]
  %mx_eacc_1 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_1_k1, %stage_latch ]
  %mx_eacc_2 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_2_k1, %stage_latch ]
  %mx_eacc_3 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_3_k1, %stage_latch ]
  %mx_eacc_4 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_4_k1, %stage_latch ]
  %mx_eacc_5 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_5_k1, %stage_latch ]
  %mx_eacc_6 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_6_k1, %stage_latch ]
  %mx_eacc_7 = phi <8 x float> [ zeroinitializer, %active ], [ %acc_u0_7_k1, %stage_latch ]
  %mx_m64 = zext i32 %m to i64
  %mx_lwave = shl i32 %wave_id, 4
  %mx_lbase = add i32 %mx_lwave, %half_id
  %mx_m7 = and i32 %m, 7
  %mx_mal = icmp eq i32 %mx_m7, 0
  %mx_srow_0 = add i32 %mx_lbase, 0
  %mx_srow2_0 = shl i32 %mx_srow_0, 1
  %mx_srow_1 = add i32 %mx_lbase, 2
  %mx_srow2_1 = shl i32 %mx_srow_1, 1
  %mx_srow_2 = add i32 %mx_lbase, 4
  %mx_srow2_2 = shl i32 %mx_srow_2, 1
  %mx_srow_3 = add i32 %mx_lbase, 6
  %mx_srow2_3 = shl i32 %mx_srow_3, 1
  %mx_srow_4 = add i32 %mx_lbase, 8
  %mx_srow2_4 = shl i32 %mx_srow_4, 1
  %mx_srow_5 = add i32 %mx_lbase, 10
  %mx_srow2_5 = shl i32 %mx_srow_5, 1
  %mx_srow_6 = add i32 %mx_lbase, 12
  %mx_srow2_6 = shl i32 %mx_srow_6, 1
  %mx_srow_7 = add i32 %mx_lbase, 14
  %mx_srow2_7 = shl i32 %mx_srow_7, 1
  br label %mx_part0_check
mx_part0_check:
  br i1 %jlgt0, label %mx_part0, label %mx_epi_done
mx_part0:
  br i1 %jlgt0, label %mx_wj0, label %mx_wj0_end
mx_wj0:
  %mx_tl_0 = add i32 %sub_lane, 0
  %mx_tb_0 = mul i32 %mx_tl_0, 272
  %mx_soff_0_0 = add i32 %mx_tb_0, %mx_srow2_0
  %mx_wsptr_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_0
  %mx_vf_0_0 = extractelement <8 x float> %mx_eacc_0, i32 0
  %mx_vh_0_0 = fptrunc float %mx_vf_0_0 to half
  store half %mx_vh_0_0, ptr addrspace(3) %mx_wsptr_0_0, align 2
  %mx_soff_0_1 = add i32 %mx_tb_0, %mx_srow2_1
  %mx_wsptr_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_1
  %mx_vf_0_1 = extractelement <8 x float> %mx_eacc_0, i32 1
  %mx_vh_0_1 = fptrunc float %mx_vf_0_1 to half
  store half %mx_vh_0_1, ptr addrspace(3) %mx_wsptr_0_1, align 2
  %mx_soff_0_2 = add i32 %mx_tb_0, %mx_srow2_2
  %mx_wsptr_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_2
  %mx_vf_0_2 = extractelement <8 x float> %mx_eacc_0, i32 2
  %mx_vh_0_2 = fptrunc float %mx_vf_0_2 to half
  store half %mx_vh_0_2, ptr addrspace(3) %mx_wsptr_0_2, align 2
  %mx_soff_0_3 = add i32 %mx_tb_0, %mx_srow2_3
  %mx_wsptr_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_3
  %mx_vf_0_3 = extractelement <8 x float> %mx_eacc_0, i32 3
  %mx_vh_0_3 = fptrunc float %mx_vf_0_3 to half
  store half %mx_vh_0_3, ptr addrspace(3) %mx_wsptr_0_3, align 2
  %mx_soff_0_4 = add i32 %mx_tb_0, %mx_srow2_4
  %mx_wsptr_0_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_4
  %mx_vf_0_4 = extractelement <8 x float> %mx_eacc_0, i32 4
  %mx_vh_0_4 = fptrunc float %mx_vf_0_4 to half
  store half %mx_vh_0_4, ptr addrspace(3) %mx_wsptr_0_4, align 2
  %mx_soff_0_5 = add i32 %mx_tb_0, %mx_srow2_5
  %mx_wsptr_0_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_5
  %mx_vf_0_5 = extractelement <8 x float> %mx_eacc_0, i32 5
  %mx_vh_0_5 = fptrunc float %mx_vf_0_5 to half
  store half %mx_vh_0_5, ptr addrspace(3) %mx_wsptr_0_5, align 2
  %mx_soff_0_6 = add i32 %mx_tb_0, %mx_srow2_6
  %mx_wsptr_0_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_6
  %mx_vf_0_6 = extractelement <8 x float> %mx_eacc_0, i32 6
  %mx_vh_0_6 = fptrunc float %mx_vf_0_6 to half
  store half %mx_vh_0_6, ptr addrspace(3) %mx_wsptr_0_6, align 2
  %mx_soff_0_7 = add i32 %mx_tb_0, %mx_srow2_7
  %mx_wsptr_0_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_0_7
  %mx_vf_0_7 = extractelement <8 x float> %mx_eacc_0, i32 7
  %mx_vh_0_7 = fptrunc float %mx_vf_0_7 to half
  store half %mx_vh_0_7, ptr addrspace(3) %mx_wsptr_0_7, align 2
  br label %mx_wj0_end
mx_wj0_end:
  br i1 %jlgt1, label %mx_wj1, label %mx_wj1_end
mx_wj1:
  %mx_tl_1 = add i32 %sub_lane, 16
  %mx_tb_1 = mul i32 %mx_tl_1, 272
  %mx_soff_1_0 = add i32 %mx_tb_1, %mx_srow2_0
  %mx_wsptr_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_0
  %mx_vf_1_0 = extractelement <8 x float> %mx_eacc_1, i32 0
  %mx_vh_1_0 = fptrunc float %mx_vf_1_0 to half
  store half %mx_vh_1_0, ptr addrspace(3) %mx_wsptr_1_0, align 2
  %mx_soff_1_1 = add i32 %mx_tb_1, %mx_srow2_1
  %mx_wsptr_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_1
  %mx_vf_1_1 = extractelement <8 x float> %mx_eacc_1, i32 1
  %mx_vh_1_1 = fptrunc float %mx_vf_1_1 to half
  store half %mx_vh_1_1, ptr addrspace(3) %mx_wsptr_1_1, align 2
  %mx_soff_1_2 = add i32 %mx_tb_1, %mx_srow2_2
  %mx_wsptr_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_2
  %mx_vf_1_2 = extractelement <8 x float> %mx_eacc_1, i32 2
  %mx_vh_1_2 = fptrunc float %mx_vf_1_2 to half
  store half %mx_vh_1_2, ptr addrspace(3) %mx_wsptr_1_2, align 2
  %mx_soff_1_3 = add i32 %mx_tb_1, %mx_srow2_3
  %mx_wsptr_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_3
  %mx_vf_1_3 = extractelement <8 x float> %mx_eacc_1, i32 3
  %mx_vh_1_3 = fptrunc float %mx_vf_1_3 to half
  store half %mx_vh_1_3, ptr addrspace(3) %mx_wsptr_1_3, align 2
  %mx_soff_1_4 = add i32 %mx_tb_1, %mx_srow2_4
  %mx_wsptr_1_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_4
  %mx_vf_1_4 = extractelement <8 x float> %mx_eacc_1, i32 4
  %mx_vh_1_4 = fptrunc float %mx_vf_1_4 to half
  store half %mx_vh_1_4, ptr addrspace(3) %mx_wsptr_1_4, align 2
  %mx_soff_1_5 = add i32 %mx_tb_1, %mx_srow2_5
  %mx_wsptr_1_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_5
  %mx_vf_1_5 = extractelement <8 x float> %mx_eacc_1, i32 5
  %mx_vh_1_5 = fptrunc float %mx_vf_1_5 to half
  store half %mx_vh_1_5, ptr addrspace(3) %mx_wsptr_1_5, align 2
  %mx_soff_1_6 = add i32 %mx_tb_1, %mx_srow2_6
  %mx_wsptr_1_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_6
  %mx_vf_1_6 = extractelement <8 x float> %mx_eacc_1, i32 6
  %mx_vh_1_6 = fptrunc float %mx_vf_1_6 to half
  store half %mx_vh_1_6, ptr addrspace(3) %mx_wsptr_1_6, align 2
  %mx_soff_1_7 = add i32 %mx_tb_1, %mx_srow2_7
  %mx_wsptr_1_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_1_7
  %mx_vf_1_7 = extractelement <8 x float> %mx_eacc_1, i32 7
  %mx_vh_1_7 = fptrunc float %mx_vf_1_7 to half
  store half %mx_vh_1_7, ptr addrspace(3) %mx_wsptr_1_7, align 2
  br label %mx_wj1_end
mx_wj1_end:
  br i1 %jlgt2, label %mx_wj2, label %mx_wj2_end
mx_wj2:
  %mx_tl_2 = add i32 %sub_lane, 32
  %mx_tb_2 = mul i32 %mx_tl_2, 272
  %mx_soff_2_0 = add i32 %mx_tb_2, %mx_srow2_0
  %mx_wsptr_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_0
  %mx_vf_2_0 = extractelement <8 x float> %mx_eacc_2, i32 0
  %mx_vh_2_0 = fptrunc float %mx_vf_2_0 to half
  store half %mx_vh_2_0, ptr addrspace(3) %mx_wsptr_2_0, align 2
  %mx_soff_2_1 = add i32 %mx_tb_2, %mx_srow2_1
  %mx_wsptr_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_1
  %mx_vf_2_1 = extractelement <8 x float> %mx_eacc_2, i32 1
  %mx_vh_2_1 = fptrunc float %mx_vf_2_1 to half
  store half %mx_vh_2_1, ptr addrspace(3) %mx_wsptr_2_1, align 2
  %mx_soff_2_2 = add i32 %mx_tb_2, %mx_srow2_2
  %mx_wsptr_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_2
  %mx_vf_2_2 = extractelement <8 x float> %mx_eacc_2, i32 2
  %mx_vh_2_2 = fptrunc float %mx_vf_2_2 to half
  store half %mx_vh_2_2, ptr addrspace(3) %mx_wsptr_2_2, align 2
  %mx_soff_2_3 = add i32 %mx_tb_2, %mx_srow2_3
  %mx_wsptr_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_3
  %mx_vf_2_3 = extractelement <8 x float> %mx_eacc_2, i32 3
  %mx_vh_2_3 = fptrunc float %mx_vf_2_3 to half
  store half %mx_vh_2_3, ptr addrspace(3) %mx_wsptr_2_3, align 2
  %mx_soff_2_4 = add i32 %mx_tb_2, %mx_srow2_4
  %mx_wsptr_2_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_4
  %mx_vf_2_4 = extractelement <8 x float> %mx_eacc_2, i32 4
  %mx_vh_2_4 = fptrunc float %mx_vf_2_4 to half
  store half %mx_vh_2_4, ptr addrspace(3) %mx_wsptr_2_4, align 2
  %mx_soff_2_5 = add i32 %mx_tb_2, %mx_srow2_5
  %mx_wsptr_2_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_5
  %mx_vf_2_5 = extractelement <8 x float> %mx_eacc_2, i32 5
  %mx_vh_2_5 = fptrunc float %mx_vf_2_5 to half
  store half %mx_vh_2_5, ptr addrspace(3) %mx_wsptr_2_5, align 2
  %mx_soff_2_6 = add i32 %mx_tb_2, %mx_srow2_6
  %mx_wsptr_2_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_6
  %mx_vf_2_6 = extractelement <8 x float> %mx_eacc_2, i32 6
  %mx_vh_2_6 = fptrunc float %mx_vf_2_6 to half
  store half %mx_vh_2_6, ptr addrspace(3) %mx_wsptr_2_6, align 2
  %mx_soff_2_7 = add i32 %mx_tb_2, %mx_srow2_7
  %mx_wsptr_2_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_2_7
  %mx_vf_2_7 = extractelement <8 x float> %mx_eacc_2, i32 7
  %mx_vh_2_7 = fptrunc float %mx_vf_2_7 to half
  store half %mx_vh_2_7, ptr addrspace(3) %mx_wsptr_2_7, align 2
  br label %mx_wj2_end
mx_wj2_end:
  br i1 %jlgt3, label %mx_wj3, label %mx_wj3_end
mx_wj3:
  %mx_tl_3 = add i32 %sub_lane, 48
  %mx_tb_3 = mul i32 %mx_tl_3, 272
  %mx_soff_3_0 = add i32 %mx_tb_3, %mx_srow2_0
  %mx_wsptr_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_0
  %mx_vf_3_0 = extractelement <8 x float> %mx_eacc_3, i32 0
  %mx_vh_3_0 = fptrunc float %mx_vf_3_0 to half
  store half %mx_vh_3_0, ptr addrspace(3) %mx_wsptr_3_0, align 2
  %mx_soff_3_1 = add i32 %mx_tb_3, %mx_srow2_1
  %mx_wsptr_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_1
  %mx_vf_3_1 = extractelement <8 x float> %mx_eacc_3, i32 1
  %mx_vh_3_1 = fptrunc float %mx_vf_3_1 to half
  store half %mx_vh_3_1, ptr addrspace(3) %mx_wsptr_3_1, align 2
  %mx_soff_3_2 = add i32 %mx_tb_3, %mx_srow2_2
  %mx_wsptr_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_2
  %mx_vf_3_2 = extractelement <8 x float> %mx_eacc_3, i32 2
  %mx_vh_3_2 = fptrunc float %mx_vf_3_2 to half
  store half %mx_vh_3_2, ptr addrspace(3) %mx_wsptr_3_2, align 2
  %mx_soff_3_3 = add i32 %mx_tb_3, %mx_srow2_3
  %mx_wsptr_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_3
  %mx_vf_3_3 = extractelement <8 x float> %mx_eacc_3, i32 3
  %mx_vh_3_3 = fptrunc float %mx_vf_3_3 to half
  store half %mx_vh_3_3, ptr addrspace(3) %mx_wsptr_3_3, align 2
  %mx_soff_3_4 = add i32 %mx_tb_3, %mx_srow2_4
  %mx_wsptr_3_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_4
  %mx_vf_3_4 = extractelement <8 x float> %mx_eacc_3, i32 4
  %mx_vh_3_4 = fptrunc float %mx_vf_3_4 to half
  store half %mx_vh_3_4, ptr addrspace(3) %mx_wsptr_3_4, align 2
  %mx_soff_3_5 = add i32 %mx_tb_3, %mx_srow2_5
  %mx_wsptr_3_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_5
  %mx_vf_3_5 = extractelement <8 x float> %mx_eacc_3, i32 5
  %mx_vh_3_5 = fptrunc float %mx_vf_3_5 to half
  store half %mx_vh_3_5, ptr addrspace(3) %mx_wsptr_3_5, align 2
  %mx_soff_3_6 = add i32 %mx_tb_3, %mx_srow2_6
  %mx_wsptr_3_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_6
  %mx_vf_3_6 = extractelement <8 x float> %mx_eacc_3, i32 6
  %mx_vh_3_6 = fptrunc float %mx_vf_3_6 to half
  store half %mx_vh_3_6, ptr addrspace(3) %mx_wsptr_3_6, align 2
  %mx_soff_3_7 = add i32 %mx_tb_3, %mx_srow2_7
  %mx_wsptr_3_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_3_7
  %mx_vf_3_7 = extractelement <8 x float> %mx_eacc_3, i32 7
  %mx_vh_3_7 = fptrunc float %mx_vf_3_7 to half
  store half %mx_vh_3_7, ptr addrspace(3) %mx_wsptr_3_7, align 2
  br label %mx_wj3_end
mx_wj3_end:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %mx_flat_0_0 = add i32 %tid, 0
  %mx_tr_0_0 = lshr i32 %mx_flat_0_0, 4
  %mx_ch_0_0 = and i32 %mx_flat_0_0, 15
  %mx_lt_0_0 = add i32 %mx_tr_0_0, 0
  %mx_col_0_0 = add i32 %col0, %mx_lt_0_0
  %mx_lok_0_0 = icmp slt i32 %mx_lt_0_0, %live_rows
  %mx_cok_0_0 = icmp slt i32 %mx_col_0_0, %n
  %mx_ok_0_0 = and i1 %mx_lok_0_0, %mx_cok_0_0
  br i1 %mx_ok_0_0, label %mx_ro_0_0, label %mx_ce_0_0
mx_ro_0_0:
  %mx_col64_0_0 = zext i32 %mx_col_0_0 to i64
  %mx_rop_0_0 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_0_0
  %mx_dst_0_0 = load i32, ptr addrspace(1) %mx_rop_0_0, align 4
  %mx_dstok_0_0 = icmp sge i32 %mx_dst_0_0, 0
  br i1 %mx_dstok_0_0, label %mx_st_0_0, label %mx_ce_0_0
mx_st_0_0:
  %mx_ch8_0_0 = shl i32 %mx_ch_0_0, 3
  %mx_r0_0_0 = add i32 %row0, %mx_ch8_0_0
  %mx_rok_0_0 = icmp slt i32 %mx_r0_0_0, %m
  br i1 %mx_rok_0_0, label %mx_rowst_0_0, label %mx_ce_0_0
mx_rowst_0_0:
  %mx_spoff1_0_0 = mul i32 %mx_tr_0_0, 272
  %mx_spoff2_0_0 = shl i32 %mx_ch_0_0, 4
  %mx_spoff_0_0 = add i32 %mx_spoff1_0_0, %mx_spoff2_0_0
  %mx_rsptr_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_0_0
  %mx_r8_0_0 = add i32 %mx_r0_0_0, 8
  %mx_rfull_0_0 = icmp sle i32 %mx_r8_0_0, %m
  %mx_vecok_0_0 = and i1 %mx_rfull_0_0, %mx_mal
  br i1 %mx_vecok_0_0, label %mx_vst_0_0, label %mx_scl_0_0
mx_vst_0_0:
  %mx_vraw_0_0 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_0_0, align 16
  %mx_vhalf_0_0 = bitcast <4 x i32> %mx_vraw_0_0 to <8 x half>
  %mx_dst64_0_0 = zext i32 %mx_dst_0_0 to i64
  %mx_r64_0_0 = zext i32 %mx_r0_0_0 to i64
  %mx_gbase_0_0 = mul i64 %mx_dst64_0_0, %mx_m64
  %mx_gidx_0_0 = add i64 %mx_gbase_0_0, %mx_r64_0_0
  %mx_gptr_0_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_0_0
  store <8 x half> %mx_vhalf_0_0, ptr addrspace(1) %mx_gptr_0_0, align 16
  br label %mx_ce_0_0
mx_scl_0_0:
  %mx_er_0_0_0 = add i32 %mx_r0_0_0, 0
  %mx_erok_0_0_0 = icmp slt i32 %mx_er_0_0_0, %m
  br i1 %mx_erok_0_0_0, label %mx_es_0_0_0, label %mx_ee_0_0_0
mx_es_0_0_0:
  %mx_eoff_0_0_0 = add i32 %mx_spoff_0_0, 0
  %mx_eptr_0_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_0
  %mx_eh_0_0_0 = load half, ptr addrspace(3) %mx_eptr_0_0_0, align 2
  %mx_edst64_0_0_0 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_0 = zext i32 %mx_er_0_0_0 to i64
  %mx_eb_0_0_0 = mul i64 %mx_edst64_0_0_0, %mx_m64
  %mx_ei_0_0_0 = add i64 %mx_eb_0_0_0, %mx_er64_0_0_0
  %mx_egptr_0_0_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_0
  store half %mx_eh_0_0_0, ptr addrspace(1) %mx_egptr_0_0_0, align 2
  br label %mx_ee_0_0_0
mx_ee_0_0_0:
  %mx_er_0_0_1 = add i32 %mx_r0_0_0, 1
  %mx_erok_0_0_1 = icmp slt i32 %mx_er_0_0_1, %m
  br i1 %mx_erok_0_0_1, label %mx_es_0_0_1, label %mx_ee_0_0_1
mx_es_0_0_1:
  %mx_eoff_0_0_1 = add i32 %mx_spoff_0_0, 2
  %mx_eptr_0_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_1
  %mx_eh_0_0_1 = load half, ptr addrspace(3) %mx_eptr_0_0_1, align 2
  %mx_edst64_0_0_1 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_1 = zext i32 %mx_er_0_0_1 to i64
  %mx_eb_0_0_1 = mul i64 %mx_edst64_0_0_1, %mx_m64
  %mx_ei_0_0_1 = add i64 %mx_eb_0_0_1, %mx_er64_0_0_1
  %mx_egptr_0_0_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_1
  store half %mx_eh_0_0_1, ptr addrspace(1) %mx_egptr_0_0_1, align 2
  br label %mx_ee_0_0_1
mx_ee_0_0_1:
  %mx_er_0_0_2 = add i32 %mx_r0_0_0, 2
  %mx_erok_0_0_2 = icmp slt i32 %mx_er_0_0_2, %m
  br i1 %mx_erok_0_0_2, label %mx_es_0_0_2, label %mx_ee_0_0_2
mx_es_0_0_2:
  %mx_eoff_0_0_2 = add i32 %mx_spoff_0_0, 4
  %mx_eptr_0_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_2
  %mx_eh_0_0_2 = load half, ptr addrspace(3) %mx_eptr_0_0_2, align 2
  %mx_edst64_0_0_2 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_2 = zext i32 %mx_er_0_0_2 to i64
  %mx_eb_0_0_2 = mul i64 %mx_edst64_0_0_2, %mx_m64
  %mx_ei_0_0_2 = add i64 %mx_eb_0_0_2, %mx_er64_0_0_2
  %mx_egptr_0_0_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_2
  store half %mx_eh_0_0_2, ptr addrspace(1) %mx_egptr_0_0_2, align 2
  br label %mx_ee_0_0_2
mx_ee_0_0_2:
  %mx_er_0_0_3 = add i32 %mx_r0_0_0, 3
  %mx_erok_0_0_3 = icmp slt i32 %mx_er_0_0_3, %m
  br i1 %mx_erok_0_0_3, label %mx_es_0_0_3, label %mx_ee_0_0_3
mx_es_0_0_3:
  %mx_eoff_0_0_3 = add i32 %mx_spoff_0_0, 6
  %mx_eptr_0_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_3
  %mx_eh_0_0_3 = load half, ptr addrspace(3) %mx_eptr_0_0_3, align 2
  %mx_edst64_0_0_3 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_3 = zext i32 %mx_er_0_0_3 to i64
  %mx_eb_0_0_3 = mul i64 %mx_edst64_0_0_3, %mx_m64
  %mx_ei_0_0_3 = add i64 %mx_eb_0_0_3, %mx_er64_0_0_3
  %mx_egptr_0_0_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_3
  store half %mx_eh_0_0_3, ptr addrspace(1) %mx_egptr_0_0_3, align 2
  br label %mx_ee_0_0_3
mx_ee_0_0_3:
  %mx_er_0_0_4 = add i32 %mx_r0_0_0, 4
  %mx_erok_0_0_4 = icmp slt i32 %mx_er_0_0_4, %m
  br i1 %mx_erok_0_0_4, label %mx_es_0_0_4, label %mx_ee_0_0_4
mx_es_0_0_4:
  %mx_eoff_0_0_4 = add i32 %mx_spoff_0_0, 8
  %mx_eptr_0_0_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_4
  %mx_eh_0_0_4 = load half, ptr addrspace(3) %mx_eptr_0_0_4, align 2
  %mx_edst64_0_0_4 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_4 = zext i32 %mx_er_0_0_4 to i64
  %mx_eb_0_0_4 = mul i64 %mx_edst64_0_0_4, %mx_m64
  %mx_ei_0_0_4 = add i64 %mx_eb_0_0_4, %mx_er64_0_0_4
  %mx_egptr_0_0_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_4
  store half %mx_eh_0_0_4, ptr addrspace(1) %mx_egptr_0_0_4, align 2
  br label %mx_ee_0_0_4
mx_ee_0_0_4:
  %mx_er_0_0_5 = add i32 %mx_r0_0_0, 5
  %mx_erok_0_0_5 = icmp slt i32 %mx_er_0_0_5, %m
  br i1 %mx_erok_0_0_5, label %mx_es_0_0_5, label %mx_ee_0_0_5
mx_es_0_0_5:
  %mx_eoff_0_0_5 = add i32 %mx_spoff_0_0, 10
  %mx_eptr_0_0_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_5
  %mx_eh_0_0_5 = load half, ptr addrspace(3) %mx_eptr_0_0_5, align 2
  %mx_edst64_0_0_5 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_5 = zext i32 %mx_er_0_0_5 to i64
  %mx_eb_0_0_5 = mul i64 %mx_edst64_0_0_5, %mx_m64
  %mx_ei_0_0_5 = add i64 %mx_eb_0_0_5, %mx_er64_0_0_5
  %mx_egptr_0_0_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_5
  store half %mx_eh_0_0_5, ptr addrspace(1) %mx_egptr_0_0_5, align 2
  br label %mx_ee_0_0_5
mx_ee_0_0_5:
  %mx_er_0_0_6 = add i32 %mx_r0_0_0, 6
  %mx_erok_0_0_6 = icmp slt i32 %mx_er_0_0_6, %m
  br i1 %mx_erok_0_0_6, label %mx_es_0_0_6, label %mx_ee_0_0_6
mx_es_0_0_6:
  %mx_eoff_0_0_6 = add i32 %mx_spoff_0_0, 12
  %mx_eptr_0_0_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_6
  %mx_eh_0_0_6 = load half, ptr addrspace(3) %mx_eptr_0_0_6, align 2
  %mx_edst64_0_0_6 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_6 = zext i32 %mx_er_0_0_6 to i64
  %mx_eb_0_0_6 = mul i64 %mx_edst64_0_0_6, %mx_m64
  %mx_ei_0_0_6 = add i64 %mx_eb_0_0_6, %mx_er64_0_0_6
  %mx_egptr_0_0_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_6
  store half %mx_eh_0_0_6, ptr addrspace(1) %mx_egptr_0_0_6, align 2
  br label %mx_ee_0_0_6
mx_ee_0_0_6:
  %mx_er_0_0_7 = add i32 %mx_r0_0_0, 7
  %mx_erok_0_0_7 = icmp slt i32 %mx_er_0_0_7, %m
  br i1 %mx_erok_0_0_7, label %mx_es_0_0_7, label %mx_ee_0_0_7
mx_es_0_0_7:
  %mx_eoff_0_0_7 = add i32 %mx_spoff_0_0, 14
  %mx_eptr_0_0_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_0_7
  %mx_eh_0_0_7 = load half, ptr addrspace(3) %mx_eptr_0_0_7, align 2
  %mx_edst64_0_0_7 = zext i32 %mx_dst_0_0 to i64
  %mx_er64_0_0_7 = zext i32 %mx_er_0_0_7 to i64
  %mx_eb_0_0_7 = mul i64 %mx_edst64_0_0_7, %mx_m64
  %mx_ei_0_0_7 = add i64 %mx_eb_0_0_7, %mx_er64_0_0_7
  %mx_egptr_0_0_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_0_7
  store half %mx_eh_0_0_7, ptr addrspace(1) %mx_egptr_0_0_7, align 2
  br label %mx_ee_0_0_7
mx_ee_0_0_7:
  br label %mx_ce_0_0
mx_ce_0_0:
  %mx_flat_0_1 = add i32 %tid, 256
  %mx_tr_0_1 = lshr i32 %mx_flat_0_1, 4
  %mx_ch_0_1 = and i32 %mx_flat_0_1, 15
  %mx_lt_0_1 = add i32 %mx_tr_0_1, 0
  %mx_col_0_1 = add i32 %col0, %mx_lt_0_1
  %mx_lok_0_1 = icmp slt i32 %mx_lt_0_1, %live_rows
  %mx_cok_0_1 = icmp slt i32 %mx_col_0_1, %n
  %mx_ok_0_1 = and i1 %mx_lok_0_1, %mx_cok_0_1
  br i1 %mx_ok_0_1, label %mx_ro_0_1, label %mx_ce_0_1
mx_ro_0_1:
  %mx_col64_0_1 = zext i32 %mx_col_0_1 to i64
  %mx_rop_0_1 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_0_1
  %mx_dst_0_1 = load i32, ptr addrspace(1) %mx_rop_0_1, align 4
  %mx_dstok_0_1 = icmp sge i32 %mx_dst_0_1, 0
  br i1 %mx_dstok_0_1, label %mx_st_0_1, label %mx_ce_0_1
mx_st_0_1:
  %mx_ch8_0_1 = shl i32 %mx_ch_0_1, 3
  %mx_r0_0_1 = add i32 %row0, %mx_ch8_0_1
  %mx_rok_0_1 = icmp slt i32 %mx_r0_0_1, %m
  br i1 %mx_rok_0_1, label %mx_rowst_0_1, label %mx_ce_0_1
mx_rowst_0_1:
  %mx_spoff1_0_1 = mul i32 %mx_tr_0_1, 272
  %mx_spoff2_0_1 = shl i32 %mx_ch_0_1, 4
  %mx_spoff_0_1 = add i32 %mx_spoff1_0_1, %mx_spoff2_0_1
  %mx_rsptr_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_0_1
  %mx_r8_0_1 = add i32 %mx_r0_0_1, 8
  %mx_rfull_0_1 = icmp sle i32 %mx_r8_0_1, %m
  %mx_vecok_0_1 = and i1 %mx_rfull_0_1, %mx_mal
  br i1 %mx_vecok_0_1, label %mx_vst_0_1, label %mx_scl_0_1
mx_vst_0_1:
  %mx_vraw_0_1 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_0_1, align 16
  %mx_vhalf_0_1 = bitcast <4 x i32> %mx_vraw_0_1 to <8 x half>
  %mx_dst64_0_1 = zext i32 %mx_dst_0_1 to i64
  %mx_r64_0_1 = zext i32 %mx_r0_0_1 to i64
  %mx_gbase_0_1 = mul i64 %mx_dst64_0_1, %mx_m64
  %mx_gidx_0_1 = add i64 %mx_gbase_0_1, %mx_r64_0_1
  %mx_gptr_0_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_0_1
  store <8 x half> %mx_vhalf_0_1, ptr addrspace(1) %mx_gptr_0_1, align 16
  br label %mx_ce_0_1
mx_scl_0_1:
  %mx_er_0_1_0 = add i32 %mx_r0_0_1, 0
  %mx_erok_0_1_0 = icmp slt i32 %mx_er_0_1_0, %m
  br i1 %mx_erok_0_1_0, label %mx_es_0_1_0, label %mx_ee_0_1_0
mx_es_0_1_0:
  %mx_eoff_0_1_0 = add i32 %mx_spoff_0_1, 0
  %mx_eptr_0_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_0
  %mx_eh_0_1_0 = load half, ptr addrspace(3) %mx_eptr_0_1_0, align 2
  %mx_edst64_0_1_0 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_0 = zext i32 %mx_er_0_1_0 to i64
  %mx_eb_0_1_0 = mul i64 %mx_edst64_0_1_0, %mx_m64
  %mx_ei_0_1_0 = add i64 %mx_eb_0_1_0, %mx_er64_0_1_0
  %mx_egptr_0_1_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_0
  store half %mx_eh_0_1_0, ptr addrspace(1) %mx_egptr_0_1_0, align 2
  br label %mx_ee_0_1_0
mx_ee_0_1_0:
  %mx_er_0_1_1 = add i32 %mx_r0_0_1, 1
  %mx_erok_0_1_1 = icmp slt i32 %mx_er_0_1_1, %m
  br i1 %mx_erok_0_1_1, label %mx_es_0_1_1, label %mx_ee_0_1_1
mx_es_0_1_1:
  %mx_eoff_0_1_1 = add i32 %mx_spoff_0_1, 2
  %mx_eptr_0_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_1
  %mx_eh_0_1_1 = load half, ptr addrspace(3) %mx_eptr_0_1_1, align 2
  %mx_edst64_0_1_1 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_1 = zext i32 %mx_er_0_1_1 to i64
  %mx_eb_0_1_1 = mul i64 %mx_edst64_0_1_1, %mx_m64
  %mx_ei_0_1_1 = add i64 %mx_eb_0_1_1, %mx_er64_0_1_1
  %mx_egptr_0_1_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_1
  store half %mx_eh_0_1_1, ptr addrspace(1) %mx_egptr_0_1_1, align 2
  br label %mx_ee_0_1_1
mx_ee_0_1_1:
  %mx_er_0_1_2 = add i32 %mx_r0_0_1, 2
  %mx_erok_0_1_2 = icmp slt i32 %mx_er_0_1_2, %m
  br i1 %mx_erok_0_1_2, label %mx_es_0_1_2, label %mx_ee_0_1_2
mx_es_0_1_2:
  %mx_eoff_0_1_2 = add i32 %mx_spoff_0_1, 4
  %mx_eptr_0_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_2
  %mx_eh_0_1_2 = load half, ptr addrspace(3) %mx_eptr_0_1_2, align 2
  %mx_edst64_0_1_2 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_2 = zext i32 %mx_er_0_1_2 to i64
  %mx_eb_0_1_2 = mul i64 %mx_edst64_0_1_2, %mx_m64
  %mx_ei_0_1_2 = add i64 %mx_eb_0_1_2, %mx_er64_0_1_2
  %mx_egptr_0_1_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_2
  store half %mx_eh_0_1_2, ptr addrspace(1) %mx_egptr_0_1_2, align 2
  br label %mx_ee_0_1_2
mx_ee_0_1_2:
  %mx_er_0_1_3 = add i32 %mx_r0_0_1, 3
  %mx_erok_0_1_3 = icmp slt i32 %mx_er_0_1_3, %m
  br i1 %mx_erok_0_1_3, label %mx_es_0_1_3, label %mx_ee_0_1_3
mx_es_0_1_3:
  %mx_eoff_0_1_3 = add i32 %mx_spoff_0_1, 6
  %mx_eptr_0_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_3
  %mx_eh_0_1_3 = load half, ptr addrspace(3) %mx_eptr_0_1_3, align 2
  %mx_edst64_0_1_3 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_3 = zext i32 %mx_er_0_1_3 to i64
  %mx_eb_0_1_3 = mul i64 %mx_edst64_0_1_3, %mx_m64
  %mx_ei_0_1_3 = add i64 %mx_eb_0_1_3, %mx_er64_0_1_3
  %mx_egptr_0_1_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_3
  store half %mx_eh_0_1_3, ptr addrspace(1) %mx_egptr_0_1_3, align 2
  br label %mx_ee_0_1_3
mx_ee_0_1_3:
  %mx_er_0_1_4 = add i32 %mx_r0_0_1, 4
  %mx_erok_0_1_4 = icmp slt i32 %mx_er_0_1_4, %m
  br i1 %mx_erok_0_1_4, label %mx_es_0_1_4, label %mx_ee_0_1_4
mx_es_0_1_4:
  %mx_eoff_0_1_4 = add i32 %mx_spoff_0_1, 8
  %mx_eptr_0_1_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_4
  %mx_eh_0_1_4 = load half, ptr addrspace(3) %mx_eptr_0_1_4, align 2
  %mx_edst64_0_1_4 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_4 = zext i32 %mx_er_0_1_4 to i64
  %mx_eb_0_1_4 = mul i64 %mx_edst64_0_1_4, %mx_m64
  %mx_ei_0_1_4 = add i64 %mx_eb_0_1_4, %mx_er64_0_1_4
  %mx_egptr_0_1_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_4
  store half %mx_eh_0_1_4, ptr addrspace(1) %mx_egptr_0_1_4, align 2
  br label %mx_ee_0_1_4
mx_ee_0_1_4:
  %mx_er_0_1_5 = add i32 %mx_r0_0_1, 5
  %mx_erok_0_1_5 = icmp slt i32 %mx_er_0_1_5, %m
  br i1 %mx_erok_0_1_5, label %mx_es_0_1_5, label %mx_ee_0_1_5
mx_es_0_1_5:
  %mx_eoff_0_1_5 = add i32 %mx_spoff_0_1, 10
  %mx_eptr_0_1_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_5
  %mx_eh_0_1_5 = load half, ptr addrspace(3) %mx_eptr_0_1_5, align 2
  %mx_edst64_0_1_5 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_5 = zext i32 %mx_er_0_1_5 to i64
  %mx_eb_0_1_5 = mul i64 %mx_edst64_0_1_5, %mx_m64
  %mx_ei_0_1_5 = add i64 %mx_eb_0_1_5, %mx_er64_0_1_5
  %mx_egptr_0_1_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_5
  store half %mx_eh_0_1_5, ptr addrspace(1) %mx_egptr_0_1_5, align 2
  br label %mx_ee_0_1_5
mx_ee_0_1_5:
  %mx_er_0_1_6 = add i32 %mx_r0_0_1, 6
  %mx_erok_0_1_6 = icmp slt i32 %mx_er_0_1_6, %m
  br i1 %mx_erok_0_1_6, label %mx_es_0_1_6, label %mx_ee_0_1_6
mx_es_0_1_6:
  %mx_eoff_0_1_6 = add i32 %mx_spoff_0_1, 12
  %mx_eptr_0_1_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_6
  %mx_eh_0_1_6 = load half, ptr addrspace(3) %mx_eptr_0_1_6, align 2
  %mx_edst64_0_1_6 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_6 = zext i32 %mx_er_0_1_6 to i64
  %mx_eb_0_1_6 = mul i64 %mx_edst64_0_1_6, %mx_m64
  %mx_ei_0_1_6 = add i64 %mx_eb_0_1_6, %mx_er64_0_1_6
  %mx_egptr_0_1_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_6
  store half %mx_eh_0_1_6, ptr addrspace(1) %mx_egptr_0_1_6, align 2
  br label %mx_ee_0_1_6
mx_ee_0_1_6:
  %mx_er_0_1_7 = add i32 %mx_r0_0_1, 7
  %mx_erok_0_1_7 = icmp slt i32 %mx_er_0_1_7, %m
  br i1 %mx_erok_0_1_7, label %mx_es_0_1_7, label %mx_ee_0_1_7
mx_es_0_1_7:
  %mx_eoff_0_1_7 = add i32 %mx_spoff_0_1, 14
  %mx_eptr_0_1_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_1_7
  %mx_eh_0_1_7 = load half, ptr addrspace(3) %mx_eptr_0_1_7, align 2
  %mx_edst64_0_1_7 = zext i32 %mx_dst_0_1 to i64
  %mx_er64_0_1_7 = zext i32 %mx_er_0_1_7 to i64
  %mx_eb_0_1_7 = mul i64 %mx_edst64_0_1_7, %mx_m64
  %mx_ei_0_1_7 = add i64 %mx_eb_0_1_7, %mx_er64_0_1_7
  %mx_egptr_0_1_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_1_7
  store half %mx_eh_0_1_7, ptr addrspace(1) %mx_egptr_0_1_7, align 2
  br label %mx_ee_0_1_7
mx_ee_0_1_7:
  br label %mx_ce_0_1
mx_ce_0_1:
  %mx_flat_0_2 = add i32 %tid, 512
  %mx_tr_0_2 = lshr i32 %mx_flat_0_2, 4
  %mx_ch_0_2 = and i32 %mx_flat_0_2, 15
  %mx_lt_0_2 = add i32 %mx_tr_0_2, 0
  %mx_col_0_2 = add i32 %col0, %mx_lt_0_2
  %mx_lok_0_2 = icmp slt i32 %mx_lt_0_2, %live_rows
  %mx_cok_0_2 = icmp slt i32 %mx_col_0_2, %n
  %mx_ok_0_2 = and i1 %mx_lok_0_2, %mx_cok_0_2
  br i1 %mx_ok_0_2, label %mx_ro_0_2, label %mx_ce_0_2
mx_ro_0_2:
  %mx_col64_0_2 = zext i32 %mx_col_0_2 to i64
  %mx_rop_0_2 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_0_2
  %mx_dst_0_2 = load i32, ptr addrspace(1) %mx_rop_0_2, align 4
  %mx_dstok_0_2 = icmp sge i32 %mx_dst_0_2, 0
  br i1 %mx_dstok_0_2, label %mx_st_0_2, label %mx_ce_0_2
mx_st_0_2:
  %mx_ch8_0_2 = shl i32 %mx_ch_0_2, 3
  %mx_r0_0_2 = add i32 %row0, %mx_ch8_0_2
  %mx_rok_0_2 = icmp slt i32 %mx_r0_0_2, %m
  br i1 %mx_rok_0_2, label %mx_rowst_0_2, label %mx_ce_0_2
mx_rowst_0_2:
  %mx_spoff1_0_2 = mul i32 %mx_tr_0_2, 272
  %mx_spoff2_0_2 = shl i32 %mx_ch_0_2, 4
  %mx_spoff_0_2 = add i32 %mx_spoff1_0_2, %mx_spoff2_0_2
  %mx_rsptr_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_0_2
  %mx_r8_0_2 = add i32 %mx_r0_0_2, 8
  %mx_rfull_0_2 = icmp sle i32 %mx_r8_0_2, %m
  %mx_vecok_0_2 = and i1 %mx_rfull_0_2, %mx_mal
  br i1 %mx_vecok_0_2, label %mx_vst_0_2, label %mx_scl_0_2
mx_vst_0_2:
  %mx_vraw_0_2 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_0_2, align 16
  %mx_vhalf_0_2 = bitcast <4 x i32> %mx_vraw_0_2 to <8 x half>
  %mx_dst64_0_2 = zext i32 %mx_dst_0_2 to i64
  %mx_r64_0_2 = zext i32 %mx_r0_0_2 to i64
  %mx_gbase_0_2 = mul i64 %mx_dst64_0_2, %mx_m64
  %mx_gidx_0_2 = add i64 %mx_gbase_0_2, %mx_r64_0_2
  %mx_gptr_0_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_0_2
  store <8 x half> %mx_vhalf_0_2, ptr addrspace(1) %mx_gptr_0_2, align 16
  br label %mx_ce_0_2
mx_scl_0_2:
  %mx_er_0_2_0 = add i32 %mx_r0_0_2, 0
  %mx_erok_0_2_0 = icmp slt i32 %mx_er_0_2_0, %m
  br i1 %mx_erok_0_2_0, label %mx_es_0_2_0, label %mx_ee_0_2_0
mx_es_0_2_0:
  %mx_eoff_0_2_0 = add i32 %mx_spoff_0_2, 0
  %mx_eptr_0_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_0
  %mx_eh_0_2_0 = load half, ptr addrspace(3) %mx_eptr_0_2_0, align 2
  %mx_edst64_0_2_0 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_0 = zext i32 %mx_er_0_2_0 to i64
  %mx_eb_0_2_0 = mul i64 %mx_edst64_0_2_0, %mx_m64
  %mx_ei_0_2_0 = add i64 %mx_eb_0_2_0, %mx_er64_0_2_0
  %mx_egptr_0_2_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_0
  store half %mx_eh_0_2_0, ptr addrspace(1) %mx_egptr_0_2_0, align 2
  br label %mx_ee_0_2_0
mx_ee_0_2_0:
  %mx_er_0_2_1 = add i32 %mx_r0_0_2, 1
  %mx_erok_0_2_1 = icmp slt i32 %mx_er_0_2_1, %m
  br i1 %mx_erok_0_2_1, label %mx_es_0_2_1, label %mx_ee_0_2_1
mx_es_0_2_1:
  %mx_eoff_0_2_1 = add i32 %mx_spoff_0_2, 2
  %mx_eptr_0_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_1
  %mx_eh_0_2_1 = load half, ptr addrspace(3) %mx_eptr_0_2_1, align 2
  %mx_edst64_0_2_1 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_1 = zext i32 %mx_er_0_2_1 to i64
  %mx_eb_0_2_1 = mul i64 %mx_edst64_0_2_1, %mx_m64
  %mx_ei_0_2_1 = add i64 %mx_eb_0_2_1, %mx_er64_0_2_1
  %mx_egptr_0_2_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_1
  store half %mx_eh_0_2_1, ptr addrspace(1) %mx_egptr_0_2_1, align 2
  br label %mx_ee_0_2_1
mx_ee_0_2_1:
  %mx_er_0_2_2 = add i32 %mx_r0_0_2, 2
  %mx_erok_0_2_2 = icmp slt i32 %mx_er_0_2_2, %m
  br i1 %mx_erok_0_2_2, label %mx_es_0_2_2, label %mx_ee_0_2_2
mx_es_0_2_2:
  %mx_eoff_0_2_2 = add i32 %mx_spoff_0_2, 4
  %mx_eptr_0_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_2
  %mx_eh_0_2_2 = load half, ptr addrspace(3) %mx_eptr_0_2_2, align 2
  %mx_edst64_0_2_2 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_2 = zext i32 %mx_er_0_2_2 to i64
  %mx_eb_0_2_2 = mul i64 %mx_edst64_0_2_2, %mx_m64
  %mx_ei_0_2_2 = add i64 %mx_eb_0_2_2, %mx_er64_0_2_2
  %mx_egptr_0_2_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_2
  store half %mx_eh_0_2_2, ptr addrspace(1) %mx_egptr_0_2_2, align 2
  br label %mx_ee_0_2_2
mx_ee_0_2_2:
  %mx_er_0_2_3 = add i32 %mx_r0_0_2, 3
  %mx_erok_0_2_3 = icmp slt i32 %mx_er_0_2_3, %m
  br i1 %mx_erok_0_2_3, label %mx_es_0_2_3, label %mx_ee_0_2_3
mx_es_0_2_3:
  %mx_eoff_0_2_3 = add i32 %mx_spoff_0_2, 6
  %mx_eptr_0_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_3
  %mx_eh_0_2_3 = load half, ptr addrspace(3) %mx_eptr_0_2_3, align 2
  %mx_edst64_0_2_3 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_3 = zext i32 %mx_er_0_2_3 to i64
  %mx_eb_0_2_3 = mul i64 %mx_edst64_0_2_3, %mx_m64
  %mx_ei_0_2_3 = add i64 %mx_eb_0_2_3, %mx_er64_0_2_3
  %mx_egptr_0_2_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_3
  store half %mx_eh_0_2_3, ptr addrspace(1) %mx_egptr_0_2_3, align 2
  br label %mx_ee_0_2_3
mx_ee_0_2_3:
  %mx_er_0_2_4 = add i32 %mx_r0_0_2, 4
  %mx_erok_0_2_4 = icmp slt i32 %mx_er_0_2_4, %m
  br i1 %mx_erok_0_2_4, label %mx_es_0_2_4, label %mx_ee_0_2_4
mx_es_0_2_4:
  %mx_eoff_0_2_4 = add i32 %mx_spoff_0_2, 8
  %mx_eptr_0_2_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_4
  %mx_eh_0_2_4 = load half, ptr addrspace(3) %mx_eptr_0_2_4, align 2
  %mx_edst64_0_2_4 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_4 = zext i32 %mx_er_0_2_4 to i64
  %mx_eb_0_2_4 = mul i64 %mx_edst64_0_2_4, %mx_m64
  %mx_ei_0_2_4 = add i64 %mx_eb_0_2_4, %mx_er64_0_2_4
  %mx_egptr_0_2_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_4
  store half %mx_eh_0_2_4, ptr addrspace(1) %mx_egptr_0_2_4, align 2
  br label %mx_ee_0_2_4
mx_ee_0_2_4:
  %mx_er_0_2_5 = add i32 %mx_r0_0_2, 5
  %mx_erok_0_2_5 = icmp slt i32 %mx_er_0_2_5, %m
  br i1 %mx_erok_0_2_5, label %mx_es_0_2_5, label %mx_ee_0_2_5
mx_es_0_2_5:
  %mx_eoff_0_2_5 = add i32 %mx_spoff_0_2, 10
  %mx_eptr_0_2_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_5
  %mx_eh_0_2_5 = load half, ptr addrspace(3) %mx_eptr_0_2_5, align 2
  %mx_edst64_0_2_5 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_5 = zext i32 %mx_er_0_2_5 to i64
  %mx_eb_0_2_5 = mul i64 %mx_edst64_0_2_5, %mx_m64
  %mx_ei_0_2_5 = add i64 %mx_eb_0_2_5, %mx_er64_0_2_5
  %mx_egptr_0_2_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_5
  store half %mx_eh_0_2_5, ptr addrspace(1) %mx_egptr_0_2_5, align 2
  br label %mx_ee_0_2_5
mx_ee_0_2_5:
  %mx_er_0_2_6 = add i32 %mx_r0_0_2, 6
  %mx_erok_0_2_6 = icmp slt i32 %mx_er_0_2_6, %m
  br i1 %mx_erok_0_2_6, label %mx_es_0_2_6, label %mx_ee_0_2_6
mx_es_0_2_6:
  %mx_eoff_0_2_6 = add i32 %mx_spoff_0_2, 12
  %mx_eptr_0_2_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_6
  %mx_eh_0_2_6 = load half, ptr addrspace(3) %mx_eptr_0_2_6, align 2
  %mx_edst64_0_2_6 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_6 = zext i32 %mx_er_0_2_6 to i64
  %mx_eb_0_2_6 = mul i64 %mx_edst64_0_2_6, %mx_m64
  %mx_ei_0_2_6 = add i64 %mx_eb_0_2_6, %mx_er64_0_2_6
  %mx_egptr_0_2_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_6
  store half %mx_eh_0_2_6, ptr addrspace(1) %mx_egptr_0_2_6, align 2
  br label %mx_ee_0_2_6
mx_ee_0_2_6:
  %mx_er_0_2_7 = add i32 %mx_r0_0_2, 7
  %mx_erok_0_2_7 = icmp slt i32 %mx_er_0_2_7, %m
  br i1 %mx_erok_0_2_7, label %mx_es_0_2_7, label %mx_ee_0_2_7
mx_es_0_2_7:
  %mx_eoff_0_2_7 = add i32 %mx_spoff_0_2, 14
  %mx_eptr_0_2_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_2_7
  %mx_eh_0_2_7 = load half, ptr addrspace(3) %mx_eptr_0_2_7, align 2
  %mx_edst64_0_2_7 = zext i32 %mx_dst_0_2 to i64
  %mx_er64_0_2_7 = zext i32 %mx_er_0_2_7 to i64
  %mx_eb_0_2_7 = mul i64 %mx_edst64_0_2_7, %mx_m64
  %mx_ei_0_2_7 = add i64 %mx_eb_0_2_7, %mx_er64_0_2_7
  %mx_egptr_0_2_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_2_7
  store half %mx_eh_0_2_7, ptr addrspace(1) %mx_egptr_0_2_7, align 2
  br label %mx_ee_0_2_7
mx_ee_0_2_7:
  br label %mx_ce_0_2
mx_ce_0_2:
  %mx_flat_0_3 = add i32 %tid, 768
  %mx_tr_0_3 = lshr i32 %mx_flat_0_3, 4
  %mx_ch_0_3 = and i32 %mx_flat_0_3, 15
  %mx_lt_0_3 = add i32 %mx_tr_0_3, 0
  %mx_col_0_3 = add i32 %col0, %mx_lt_0_3
  %mx_lok_0_3 = icmp slt i32 %mx_lt_0_3, %live_rows
  %mx_cok_0_3 = icmp slt i32 %mx_col_0_3, %n
  %mx_ok_0_3 = and i1 %mx_lok_0_3, %mx_cok_0_3
  br i1 %mx_ok_0_3, label %mx_ro_0_3, label %mx_ce_0_3
mx_ro_0_3:
  %mx_col64_0_3 = zext i32 %mx_col_0_3 to i64
  %mx_rop_0_3 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_0_3
  %mx_dst_0_3 = load i32, ptr addrspace(1) %mx_rop_0_3, align 4
  %mx_dstok_0_3 = icmp sge i32 %mx_dst_0_3, 0
  br i1 %mx_dstok_0_3, label %mx_st_0_3, label %mx_ce_0_3
mx_st_0_3:
  %mx_ch8_0_3 = shl i32 %mx_ch_0_3, 3
  %mx_r0_0_3 = add i32 %row0, %mx_ch8_0_3
  %mx_rok_0_3 = icmp slt i32 %mx_r0_0_3, %m
  br i1 %mx_rok_0_3, label %mx_rowst_0_3, label %mx_ce_0_3
mx_rowst_0_3:
  %mx_spoff1_0_3 = mul i32 %mx_tr_0_3, 272
  %mx_spoff2_0_3 = shl i32 %mx_ch_0_3, 4
  %mx_spoff_0_3 = add i32 %mx_spoff1_0_3, %mx_spoff2_0_3
  %mx_rsptr_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_0_3
  %mx_r8_0_3 = add i32 %mx_r0_0_3, 8
  %mx_rfull_0_3 = icmp sle i32 %mx_r8_0_3, %m
  %mx_vecok_0_3 = and i1 %mx_rfull_0_3, %mx_mal
  br i1 %mx_vecok_0_3, label %mx_vst_0_3, label %mx_scl_0_3
mx_vst_0_3:
  %mx_vraw_0_3 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_0_3, align 16
  %mx_vhalf_0_3 = bitcast <4 x i32> %mx_vraw_0_3 to <8 x half>
  %mx_dst64_0_3 = zext i32 %mx_dst_0_3 to i64
  %mx_r64_0_3 = zext i32 %mx_r0_0_3 to i64
  %mx_gbase_0_3 = mul i64 %mx_dst64_0_3, %mx_m64
  %mx_gidx_0_3 = add i64 %mx_gbase_0_3, %mx_r64_0_3
  %mx_gptr_0_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_0_3
  store <8 x half> %mx_vhalf_0_3, ptr addrspace(1) %mx_gptr_0_3, align 16
  br label %mx_ce_0_3
mx_scl_0_3:
  %mx_er_0_3_0 = add i32 %mx_r0_0_3, 0
  %mx_erok_0_3_0 = icmp slt i32 %mx_er_0_3_0, %m
  br i1 %mx_erok_0_3_0, label %mx_es_0_3_0, label %mx_ee_0_3_0
mx_es_0_3_0:
  %mx_eoff_0_3_0 = add i32 %mx_spoff_0_3, 0
  %mx_eptr_0_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_0
  %mx_eh_0_3_0 = load half, ptr addrspace(3) %mx_eptr_0_3_0, align 2
  %mx_edst64_0_3_0 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_0 = zext i32 %mx_er_0_3_0 to i64
  %mx_eb_0_3_0 = mul i64 %mx_edst64_0_3_0, %mx_m64
  %mx_ei_0_3_0 = add i64 %mx_eb_0_3_0, %mx_er64_0_3_0
  %mx_egptr_0_3_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_0
  store half %mx_eh_0_3_0, ptr addrspace(1) %mx_egptr_0_3_0, align 2
  br label %mx_ee_0_3_0
mx_ee_0_3_0:
  %mx_er_0_3_1 = add i32 %mx_r0_0_3, 1
  %mx_erok_0_3_1 = icmp slt i32 %mx_er_0_3_1, %m
  br i1 %mx_erok_0_3_1, label %mx_es_0_3_1, label %mx_ee_0_3_1
mx_es_0_3_1:
  %mx_eoff_0_3_1 = add i32 %mx_spoff_0_3, 2
  %mx_eptr_0_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_1
  %mx_eh_0_3_1 = load half, ptr addrspace(3) %mx_eptr_0_3_1, align 2
  %mx_edst64_0_3_1 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_1 = zext i32 %mx_er_0_3_1 to i64
  %mx_eb_0_3_1 = mul i64 %mx_edst64_0_3_1, %mx_m64
  %mx_ei_0_3_1 = add i64 %mx_eb_0_3_1, %mx_er64_0_3_1
  %mx_egptr_0_3_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_1
  store half %mx_eh_0_3_1, ptr addrspace(1) %mx_egptr_0_3_1, align 2
  br label %mx_ee_0_3_1
mx_ee_0_3_1:
  %mx_er_0_3_2 = add i32 %mx_r0_0_3, 2
  %mx_erok_0_3_2 = icmp slt i32 %mx_er_0_3_2, %m
  br i1 %mx_erok_0_3_2, label %mx_es_0_3_2, label %mx_ee_0_3_2
mx_es_0_3_2:
  %mx_eoff_0_3_2 = add i32 %mx_spoff_0_3, 4
  %mx_eptr_0_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_2
  %mx_eh_0_3_2 = load half, ptr addrspace(3) %mx_eptr_0_3_2, align 2
  %mx_edst64_0_3_2 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_2 = zext i32 %mx_er_0_3_2 to i64
  %mx_eb_0_3_2 = mul i64 %mx_edst64_0_3_2, %mx_m64
  %mx_ei_0_3_2 = add i64 %mx_eb_0_3_2, %mx_er64_0_3_2
  %mx_egptr_0_3_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_2
  store half %mx_eh_0_3_2, ptr addrspace(1) %mx_egptr_0_3_2, align 2
  br label %mx_ee_0_3_2
mx_ee_0_3_2:
  %mx_er_0_3_3 = add i32 %mx_r0_0_3, 3
  %mx_erok_0_3_3 = icmp slt i32 %mx_er_0_3_3, %m
  br i1 %mx_erok_0_3_3, label %mx_es_0_3_3, label %mx_ee_0_3_3
mx_es_0_3_3:
  %mx_eoff_0_3_3 = add i32 %mx_spoff_0_3, 6
  %mx_eptr_0_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_3
  %mx_eh_0_3_3 = load half, ptr addrspace(3) %mx_eptr_0_3_3, align 2
  %mx_edst64_0_3_3 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_3 = zext i32 %mx_er_0_3_3 to i64
  %mx_eb_0_3_3 = mul i64 %mx_edst64_0_3_3, %mx_m64
  %mx_ei_0_3_3 = add i64 %mx_eb_0_3_3, %mx_er64_0_3_3
  %mx_egptr_0_3_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_3
  store half %mx_eh_0_3_3, ptr addrspace(1) %mx_egptr_0_3_3, align 2
  br label %mx_ee_0_3_3
mx_ee_0_3_3:
  %mx_er_0_3_4 = add i32 %mx_r0_0_3, 4
  %mx_erok_0_3_4 = icmp slt i32 %mx_er_0_3_4, %m
  br i1 %mx_erok_0_3_4, label %mx_es_0_3_4, label %mx_ee_0_3_4
mx_es_0_3_4:
  %mx_eoff_0_3_4 = add i32 %mx_spoff_0_3, 8
  %mx_eptr_0_3_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_4
  %mx_eh_0_3_4 = load half, ptr addrspace(3) %mx_eptr_0_3_4, align 2
  %mx_edst64_0_3_4 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_4 = zext i32 %mx_er_0_3_4 to i64
  %mx_eb_0_3_4 = mul i64 %mx_edst64_0_3_4, %mx_m64
  %mx_ei_0_3_4 = add i64 %mx_eb_0_3_4, %mx_er64_0_3_4
  %mx_egptr_0_3_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_4
  store half %mx_eh_0_3_4, ptr addrspace(1) %mx_egptr_0_3_4, align 2
  br label %mx_ee_0_3_4
mx_ee_0_3_4:
  %mx_er_0_3_5 = add i32 %mx_r0_0_3, 5
  %mx_erok_0_3_5 = icmp slt i32 %mx_er_0_3_5, %m
  br i1 %mx_erok_0_3_5, label %mx_es_0_3_5, label %mx_ee_0_3_5
mx_es_0_3_5:
  %mx_eoff_0_3_5 = add i32 %mx_spoff_0_3, 10
  %mx_eptr_0_3_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_5
  %mx_eh_0_3_5 = load half, ptr addrspace(3) %mx_eptr_0_3_5, align 2
  %mx_edst64_0_3_5 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_5 = zext i32 %mx_er_0_3_5 to i64
  %mx_eb_0_3_5 = mul i64 %mx_edst64_0_3_5, %mx_m64
  %mx_ei_0_3_5 = add i64 %mx_eb_0_3_5, %mx_er64_0_3_5
  %mx_egptr_0_3_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_5
  store half %mx_eh_0_3_5, ptr addrspace(1) %mx_egptr_0_3_5, align 2
  br label %mx_ee_0_3_5
mx_ee_0_3_5:
  %mx_er_0_3_6 = add i32 %mx_r0_0_3, 6
  %mx_erok_0_3_6 = icmp slt i32 %mx_er_0_3_6, %m
  br i1 %mx_erok_0_3_6, label %mx_es_0_3_6, label %mx_ee_0_3_6
mx_es_0_3_6:
  %mx_eoff_0_3_6 = add i32 %mx_spoff_0_3, 12
  %mx_eptr_0_3_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_6
  %mx_eh_0_3_6 = load half, ptr addrspace(3) %mx_eptr_0_3_6, align 2
  %mx_edst64_0_3_6 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_6 = zext i32 %mx_er_0_3_6 to i64
  %mx_eb_0_3_6 = mul i64 %mx_edst64_0_3_6, %mx_m64
  %mx_ei_0_3_6 = add i64 %mx_eb_0_3_6, %mx_er64_0_3_6
  %mx_egptr_0_3_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_6
  store half %mx_eh_0_3_6, ptr addrspace(1) %mx_egptr_0_3_6, align 2
  br label %mx_ee_0_3_6
mx_ee_0_3_6:
  %mx_er_0_3_7 = add i32 %mx_r0_0_3, 7
  %mx_erok_0_3_7 = icmp slt i32 %mx_er_0_3_7, %m
  br i1 %mx_erok_0_3_7, label %mx_es_0_3_7, label %mx_ee_0_3_7
mx_es_0_3_7:
  %mx_eoff_0_3_7 = add i32 %mx_spoff_0_3, 14
  %mx_eptr_0_3_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_0_3_7
  %mx_eh_0_3_7 = load half, ptr addrspace(3) %mx_eptr_0_3_7, align 2
  %mx_edst64_0_3_7 = zext i32 %mx_dst_0_3 to i64
  %mx_er64_0_3_7 = zext i32 %mx_er_0_3_7 to i64
  %mx_eb_0_3_7 = mul i64 %mx_edst64_0_3_7, %mx_m64
  %mx_ei_0_3_7 = add i64 %mx_eb_0_3_7, %mx_er64_0_3_7
  %mx_egptr_0_3_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_0_3_7
  store half %mx_eh_0_3_7, ptr addrspace(1) %mx_egptr_0_3_7, align 2
  br label %mx_ee_0_3_7
mx_ee_0_3_7:
  br label %mx_ce_0_3
mx_ce_0_3:
  br label %mx_part1_check
mx_part1_check:
  %mx_p1live = and i1 %jlgt0, %jlgt4
  br i1 %mx_p1live, label %mx_part1_enter, label %mx_epi_done
mx_part1_enter:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  br label %mx_part1
mx_part1:
  br i1 %jlgt4, label %mx_wj4, label %mx_wj4_end
mx_wj4:
  %mx_tl_4 = add i32 %sub_lane, 0
  %mx_tb_4 = mul i32 %mx_tl_4, 272
  %mx_soff_4_0 = add i32 %mx_tb_4, %mx_srow2_0
  %mx_wsptr_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_0
  %mx_vf_4_0 = extractelement <8 x float> %mx_eacc_4, i32 0
  %mx_vh_4_0 = fptrunc float %mx_vf_4_0 to half
  store half %mx_vh_4_0, ptr addrspace(3) %mx_wsptr_4_0, align 2
  %mx_soff_4_1 = add i32 %mx_tb_4, %mx_srow2_1
  %mx_wsptr_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_1
  %mx_vf_4_1 = extractelement <8 x float> %mx_eacc_4, i32 1
  %mx_vh_4_1 = fptrunc float %mx_vf_4_1 to half
  store half %mx_vh_4_1, ptr addrspace(3) %mx_wsptr_4_1, align 2
  %mx_soff_4_2 = add i32 %mx_tb_4, %mx_srow2_2
  %mx_wsptr_4_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_2
  %mx_vf_4_2 = extractelement <8 x float> %mx_eacc_4, i32 2
  %mx_vh_4_2 = fptrunc float %mx_vf_4_2 to half
  store half %mx_vh_4_2, ptr addrspace(3) %mx_wsptr_4_2, align 2
  %mx_soff_4_3 = add i32 %mx_tb_4, %mx_srow2_3
  %mx_wsptr_4_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_3
  %mx_vf_4_3 = extractelement <8 x float> %mx_eacc_4, i32 3
  %mx_vh_4_3 = fptrunc float %mx_vf_4_3 to half
  store half %mx_vh_4_3, ptr addrspace(3) %mx_wsptr_4_3, align 2
  %mx_soff_4_4 = add i32 %mx_tb_4, %mx_srow2_4
  %mx_wsptr_4_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_4
  %mx_vf_4_4 = extractelement <8 x float> %mx_eacc_4, i32 4
  %mx_vh_4_4 = fptrunc float %mx_vf_4_4 to half
  store half %mx_vh_4_4, ptr addrspace(3) %mx_wsptr_4_4, align 2
  %mx_soff_4_5 = add i32 %mx_tb_4, %mx_srow2_5
  %mx_wsptr_4_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_5
  %mx_vf_4_5 = extractelement <8 x float> %mx_eacc_4, i32 5
  %mx_vh_4_5 = fptrunc float %mx_vf_4_5 to half
  store half %mx_vh_4_5, ptr addrspace(3) %mx_wsptr_4_5, align 2
  %mx_soff_4_6 = add i32 %mx_tb_4, %mx_srow2_6
  %mx_wsptr_4_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_6
  %mx_vf_4_6 = extractelement <8 x float> %mx_eacc_4, i32 6
  %mx_vh_4_6 = fptrunc float %mx_vf_4_6 to half
  store half %mx_vh_4_6, ptr addrspace(3) %mx_wsptr_4_6, align 2
  %mx_soff_4_7 = add i32 %mx_tb_4, %mx_srow2_7
  %mx_wsptr_4_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_4_7
  %mx_vf_4_7 = extractelement <8 x float> %mx_eacc_4, i32 7
  %mx_vh_4_7 = fptrunc float %mx_vf_4_7 to half
  store half %mx_vh_4_7, ptr addrspace(3) %mx_wsptr_4_7, align 2
  br label %mx_wj4_end
mx_wj4_end:
  br i1 %jlgt5, label %mx_wj5, label %mx_wj5_end
mx_wj5:
  %mx_tl_5 = add i32 %sub_lane, 16
  %mx_tb_5 = mul i32 %mx_tl_5, 272
  %mx_soff_5_0 = add i32 %mx_tb_5, %mx_srow2_0
  %mx_wsptr_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_0
  %mx_vf_5_0 = extractelement <8 x float> %mx_eacc_5, i32 0
  %mx_vh_5_0 = fptrunc float %mx_vf_5_0 to half
  store half %mx_vh_5_0, ptr addrspace(3) %mx_wsptr_5_0, align 2
  %mx_soff_5_1 = add i32 %mx_tb_5, %mx_srow2_1
  %mx_wsptr_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_1
  %mx_vf_5_1 = extractelement <8 x float> %mx_eacc_5, i32 1
  %mx_vh_5_1 = fptrunc float %mx_vf_5_1 to half
  store half %mx_vh_5_1, ptr addrspace(3) %mx_wsptr_5_1, align 2
  %mx_soff_5_2 = add i32 %mx_tb_5, %mx_srow2_2
  %mx_wsptr_5_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_2
  %mx_vf_5_2 = extractelement <8 x float> %mx_eacc_5, i32 2
  %mx_vh_5_2 = fptrunc float %mx_vf_5_2 to half
  store half %mx_vh_5_2, ptr addrspace(3) %mx_wsptr_5_2, align 2
  %mx_soff_5_3 = add i32 %mx_tb_5, %mx_srow2_3
  %mx_wsptr_5_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_3
  %mx_vf_5_3 = extractelement <8 x float> %mx_eacc_5, i32 3
  %mx_vh_5_3 = fptrunc float %mx_vf_5_3 to half
  store half %mx_vh_5_3, ptr addrspace(3) %mx_wsptr_5_3, align 2
  %mx_soff_5_4 = add i32 %mx_tb_5, %mx_srow2_4
  %mx_wsptr_5_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_4
  %mx_vf_5_4 = extractelement <8 x float> %mx_eacc_5, i32 4
  %mx_vh_5_4 = fptrunc float %mx_vf_5_4 to half
  store half %mx_vh_5_4, ptr addrspace(3) %mx_wsptr_5_4, align 2
  %mx_soff_5_5 = add i32 %mx_tb_5, %mx_srow2_5
  %mx_wsptr_5_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_5
  %mx_vf_5_5 = extractelement <8 x float> %mx_eacc_5, i32 5
  %mx_vh_5_5 = fptrunc float %mx_vf_5_5 to half
  store half %mx_vh_5_5, ptr addrspace(3) %mx_wsptr_5_5, align 2
  %mx_soff_5_6 = add i32 %mx_tb_5, %mx_srow2_6
  %mx_wsptr_5_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_6
  %mx_vf_5_6 = extractelement <8 x float> %mx_eacc_5, i32 6
  %mx_vh_5_6 = fptrunc float %mx_vf_5_6 to half
  store half %mx_vh_5_6, ptr addrspace(3) %mx_wsptr_5_6, align 2
  %mx_soff_5_7 = add i32 %mx_tb_5, %mx_srow2_7
  %mx_wsptr_5_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_5_7
  %mx_vf_5_7 = extractelement <8 x float> %mx_eacc_5, i32 7
  %mx_vh_5_7 = fptrunc float %mx_vf_5_7 to half
  store half %mx_vh_5_7, ptr addrspace(3) %mx_wsptr_5_7, align 2
  br label %mx_wj5_end
mx_wj5_end:
  br i1 %jlgt6, label %mx_wj6, label %mx_wj6_end
mx_wj6:
  %mx_tl_6 = add i32 %sub_lane, 32
  %mx_tb_6 = mul i32 %mx_tl_6, 272
  %mx_soff_6_0 = add i32 %mx_tb_6, %mx_srow2_0
  %mx_wsptr_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_0
  %mx_vf_6_0 = extractelement <8 x float> %mx_eacc_6, i32 0
  %mx_vh_6_0 = fptrunc float %mx_vf_6_0 to half
  store half %mx_vh_6_0, ptr addrspace(3) %mx_wsptr_6_0, align 2
  %mx_soff_6_1 = add i32 %mx_tb_6, %mx_srow2_1
  %mx_wsptr_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_1
  %mx_vf_6_1 = extractelement <8 x float> %mx_eacc_6, i32 1
  %mx_vh_6_1 = fptrunc float %mx_vf_6_1 to half
  store half %mx_vh_6_1, ptr addrspace(3) %mx_wsptr_6_1, align 2
  %mx_soff_6_2 = add i32 %mx_tb_6, %mx_srow2_2
  %mx_wsptr_6_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_2
  %mx_vf_6_2 = extractelement <8 x float> %mx_eacc_6, i32 2
  %mx_vh_6_2 = fptrunc float %mx_vf_6_2 to half
  store half %mx_vh_6_2, ptr addrspace(3) %mx_wsptr_6_2, align 2
  %mx_soff_6_3 = add i32 %mx_tb_6, %mx_srow2_3
  %mx_wsptr_6_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_3
  %mx_vf_6_3 = extractelement <8 x float> %mx_eacc_6, i32 3
  %mx_vh_6_3 = fptrunc float %mx_vf_6_3 to half
  store half %mx_vh_6_3, ptr addrspace(3) %mx_wsptr_6_3, align 2
  %mx_soff_6_4 = add i32 %mx_tb_6, %mx_srow2_4
  %mx_wsptr_6_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_4
  %mx_vf_6_4 = extractelement <8 x float> %mx_eacc_6, i32 4
  %mx_vh_6_4 = fptrunc float %mx_vf_6_4 to half
  store half %mx_vh_6_4, ptr addrspace(3) %mx_wsptr_6_4, align 2
  %mx_soff_6_5 = add i32 %mx_tb_6, %mx_srow2_5
  %mx_wsptr_6_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_5
  %mx_vf_6_5 = extractelement <8 x float> %mx_eacc_6, i32 5
  %mx_vh_6_5 = fptrunc float %mx_vf_6_5 to half
  store half %mx_vh_6_5, ptr addrspace(3) %mx_wsptr_6_5, align 2
  %mx_soff_6_6 = add i32 %mx_tb_6, %mx_srow2_6
  %mx_wsptr_6_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_6
  %mx_vf_6_6 = extractelement <8 x float> %mx_eacc_6, i32 6
  %mx_vh_6_6 = fptrunc float %mx_vf_6_6 to half
  store half %mx_vh_6_6, ptr addrspace(3) %mx_wsptr_6_6, align 2
  %mx_soff_6_7 = add i32 %mx_tb_6, %mx_srow2_7
  %mx_wsptr_6_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_6_7
  %mx_vf_6_7 = extractelement <8 x float> %mx_eacc_6, i32 7
  %mx_vh_6_7 = fptrunc float %mx_vf_6_7 to half
  store half %mx_vh_6_7, ptr addrspace(3) %mx_wsptr_6_7, align 2
  br label %mx_wj6_end
mx_wj6_end:
  br i1 %jlgt7, label %mx_wj7, label %mx_wj7_end
mx_wj7:
  %mx_tl_7 = add i32 %sub_lane, 48
  %mx_tb_7 = mul i32 %mx_tl_7, 272
  %mx_soff_7_0 = add i32 %mx_tb_7, %mx_srow2_0
  %mx_wsptr_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_0
  %mx_vf_7_0 = extractelement <8 x float> %mx_eacc_7, i32 0
  %mx_vh_7_0 = fptrunc float %mx_vf_7_0 to half
  store half %mx_vh_7_0, ptr addrspace(3) %mx_wsptr_7_0, align 2
  %mx_soff_7_1 = add i32 %mx_tb_7, %mx_srow2_1
  %mx_wsptr_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_1
  %mx_vf_7_1 = extractelement <8 x float> %mx_eacc_7, i32 1
  %mx_vh_7_1 = fptrunc float %mx_vf_7_1 to half
  store half %mx_vh_7_1, ptr addrspace(3) %mx_wsptr_7_1, align 2
  %mx_soff_7_2 = add i32 %mx_tb_7, %mx_srow2_2
  %mx_wsptr_7_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_2
  %mx_vf_7_2 = extractelement <8 x float> %mx_eacc_7, i32 2
  %mx_vh_7_2 = fptrunc float %mx_vf_7_2 to half
  store half %mx_vh_7_2, ptr addrspace(3) %mx_wsptr_7_2, align 2
  %mx_soff_7_3 = add i32 %mx_tb_7, %mx_srow2_3
  %mx_wsptr_7_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_3
  %mx_vf_7_3 = extractelement <8 x float> %mx_eacc_7, i32 3
  %mx_vh_7_3 = fptrunc float %mx_vf_7_3 to half
  store half %mx_vh_7_3, ptr addrspace(3) %mx_wsptr_7_3, align 2
  %mx_soff_7_4 = add i32 %mx_tb_7, %mx_srow2_4
  %mx_wsptr_7_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_4
  %mx_vf_7_4 = extractelement <8 x float> %mx_eacc_7, i32 4
  %mx_vh_7_4 = fptrunc float %mx_vf_7_4 to half
  store half %mx_vh_7_4, ptr addrspace(3) %mx_wsptr_7_4, align 2
  %mx_soff_7_5 = add i32 %mx_tb_7, %mx_srow2_5
  %mx_wsptr_7_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_5
  %mx_vf_7_5 = extractelement <8 x float> %mx_eacc_7, i32 5
  %mx_vh_7_5 = fptrunc float %mx_vf_7_5 to half
  store half %mx_vh_7_5, ptr addrspace(3) %mx_wsptr_7_5, align 2
  %mx_soff_7_6 = add i32 %mx_tb_7, %mx_srow2_6
  %mx_wsptr_7_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_6
  %mx_vf_7_6 = extractelement <8 x float> %mx_eacc_7, i32 6
  %mx_vh_7_6 = fptrunc float %mx_vf_7_6 to half
  store half %mx_vh_7_6, ptr addrspace(3) %mx_wsptr_7_6, align 2
  %mx_soff_7_7 = add i32 %mx_tb_7, %mx_srow2_7
  %mx_wsptr_7_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_soff_7_7
  %mx_vf_7_7 = extractelement <8 x float> %mx_eacc_7, i32 7
  %mx_vh_7_7 = fptrunc float %mx_vf_7_7 to half
  store half %mx_vh_7_7, ptr addrspace(3) %mx_wsptr_7_7, align 2
  br label %mx_wj7_end
mx_wj7_end:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %mx_flat_1_0 = add i32 %tid, 0
  %mx_tr_1_0 = lshr i32 %mx_flat_1_0, 4
  %mx_ch_1_0 = and i32 %mx_flat_1_0, 15
  %mx_lt_1_0 = add i32 %mx_tr_1_0, 64
  %mx_col_1_0 = add i32 %col0, %mx_lt_1_0
  %mx_lok_1_0 = icmp slt i32 %mx_lt_1_0, %live_rows
  %mx_cok_1_0 = icmp slt i32 %mx_col_1_0, %n
  %mx_ok_1_0 = and i1 %mx_lok_1_0, %mx_cok_1_0
  br i1 %mx_ok_1_0, label %mx_ro_1_0, label %mx_ce_1_0
mx_ro_1_0:
  %mx_col64_1_0 = zext i32 %mx_col_1_0 to i64
  %mx_rop_1_0 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_1_0
  %mx_dst_1_0 = load i32, ptr addrspace(1) %mx_rop_1_0, align 4
  %mx_dstok_1_0 = icmp sge i32 %mx_dst_1_0, 0
  br i1 %mx_dstok_1_0, label %mx_st_1_0, label %mx_ce_1_0
mx_st_1_0:
  %mx_ch8_1_0 = shl i32 %mx_ch_1_0, 3
  %mx_r0_1_0 = add i32 %row0, %mx_ch8_1_0
  %mx_rok_1_0 = icmp slt i32 %mx_r0_1_0, %m
  br i1 %mx_rok_1_0, label %mx_rowst_1_0, label %mx_ce_1_0
mx_rowst_1_0:
  %mx_spoff1_1_0 = mul i32 %mx_tr_1_0, 272
  %mx_spoff2_1_0 = shl i32 %mx_ch_1_0, 4
  %mx_spoff_1_0 = add i32 %mx_spoff1_1_0, %mx_spoff2_1_0
  %mx_rsptr_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_1_0
  %mx_r8_1_0 = add i32 %mx_r0_1_0, 8
  %mx_rfull_1_0 = icmp sle i32 %mx_r8_1_0, %m
  %mx_vecok_1_0 = and i1 %mx_rfull_1_0, %mx_mal
  br i1 %mx_vecok_1_0, label %mx_vst_1_0, label %mx_scl_1_0
mx_vst_1_0:
  %mx_vraw_1_0 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_1_0, align 16
  %mx_vhalf_1_0 = bitcast <4 x i32> %mx_vraw_1_0 to <8 x half>
  %mx_dst64_1_0 = zext i32 %mx_dst_1_0 to i64
  %mx_r64_1_0 = zext i32 %mx_r0_1_0 to i64
  %mx_gbase_1_0 = mul i64 %mx_dst64_1_0, %mx_m64
  %mx_gidx_1_0 = add i64 %mx_gbase_1_0, %mx_r64_1_0
  %mx_gptr_1_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_1_0
  store <8 x half> %mx_vhalf_1_0, ptr addrspace(1) %mx_gptr_1_0, align 16
  br label %mx_ce_1_0
mx_scl_1_0:
  %mx_er_1_0_0 = add i32 %mx_r0_1_0, 0
  %mx_erok_1_0_0 = icmp slt i32 %mx_er_1_0_0, %m
  br i1 %mx_erok_1_0_0, label %mx_es_1_0_0, label %mx_ee_1_0_0
mx_es_1_0_0:
  %mx_eoff_1_0_0 = add i32 %mx_spoff_1_0, 0
  %mx_eptr_1_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_0
  %mx_eh_1_0_0 = load half, ptr addrspace(3) %mx_eptr_1_0_0, align 2
  %mx_edst64_1_0_0 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_0 = zext i32 %mx_er_1_0_0 to i64
  %mx_eb_1_0_0 = mul i64 %mx_edst64_1_0_0, %mx_m64
  %mx_ei_1_0_0 = add i64 %mx_eb_1_0_0, %mx_er64_1_0_0
  %mx_egptr_1_0_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_0
  store half %mx_eh_1_0_0, ptr addrspace(1) %mx_egptr_1_0_0, align 2
  br label %mx_ee_1_0_0
mx_ee_1_0_0:
  %mx_er_1_0_1 = add i32 %mx_r0_1_0, 1
  %mx_erok_1_0_1 = icmp slt i32 %mx_er_1_0_1, %m
  br i1 %mx_erok_1_0_1, label %mx_es_1_0_1, label %mx_ee_1_0_1
mx_es_1_0_1:
  %mx_eoff_1_0_1 = add i32 %mx_spoff_1_0, 2
  %mx_eptr_1_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_1
  %mx_eh_1_0_1 = load half, ptr addrspace(3) %mx_eptr_1_0_1, align 2
  %mx_edst64_1_0_1 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_1 = zext i32 %mx_er_1_0_1 to i64
  %mx_eb_1_0_1 = mul i64 %mx_edst64_1_0_1, %mx_m64
  %mx_ei_1_0_1 = add i64 %mx_eb_1_0_1, %mx_er64_1_0_1
  %mx_egptr_1_0_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_1
  store half %mx_eh_1_0_1, ptr addrspace(1) %mx_egptr_1_0_1, align 2
  br label %mx_ee_1_0_1
mx_ee_1_0_1:
  %mx_er_1_0_2 = add i32 %mx_r0_1_0, 2
  %mx_erok_1_0_2 = icmp slt i32 %mx_er_1_0_2, %m
  br i1 %mx_erok_1_0_2, label %mx_es_1_0_2, label %mx_ee_1_0_2
mx_es_1_0_2:
  %mx_eoff_1_0_2 = add i32 %mx_spoff_1_0, 4
  %mx_eptr_1_0_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_2
  %mx_eh_1_0_2 = load half, ptr addrspace(3) %mx_eptr_1_0_2, align 2
  %mx_edst64_1_0_2 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_2 = zext i32 %mx_er_1_0_2 to i64
  %mx_eb_1_0_2 = mul i64 %mx_edst64_1_0_2, %mx_m64
  %mx_ei_1_0_2 = add i64 %mx_eb_1_0_2, %mx_er64_1_0_2
  %mx_egptr_1_0_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_2
  store half %mx_eh_1_0_2, ptr addrspace(1) %mx_egptr_1_0_2, align 2
  br label %mx_ee_1_0_2
mx_ee_1_0_2:
  %mx_er_1_0_3 = add i32 %mx_r0_1_0, 3
  %mx_erok_1_0_3 = icmp slt i32 %mx_er_1_0_3, %m
  br i1 %mx_erok_1_0_3, label %mx_es_1_0_3, label %mx_ee_1_0_3
mx_es_1_0_3:
  %mx_eoff_1_0_3 = add i32 %mx_spoff_1_0, 6
  %mx_eptr_1_0_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_3
  %mx_eh_1_0_3 = load half, ptr addrspace(3) %mx_eptr_1_0_3, align 2
  %mx_edst64_1_0_3 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_3 = zext i32 %mx_er_1_0_3 to i64
  %mx_eb_1_0_3 = mul i64 %mx_edst64_1_0_3, %mx_m64
  %mx_ei_1_0_3 = add i64 %mx_eb_1_0_3, %mx_er64_1_0_3
  %mx_egptr_1_0_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_3
  store half %mx_eh_1_0_3, ptr addrspace(1) %mx_egptr_1_0_3, align 2
  br label %mx_ee_1_0_3
mx_ee_1_0_3:
  %mx_er_1_0_4 = add i32 %mx_r0_1_0, 4
  %mx_erok_1_0_4 = icmp slt i32 %mx_er_1_0_4, %m
  br i1 %mx_erok_1_0_4, label %mx_es_1_0_4, label %mx_ee_1_0_4
mx_es_1_0_4:
  %mx_eoff_1_0_4 = add i32 %mx_spoff_1_0, 8
  %mx_eptr_1_0_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_4
  %mx_eh_1_0_4 = load half, ptr addrspace(3) %mx_eptr_1_0_4, align 2
  %mx_edst64_1_0_4 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_4 = zext i32 %mx_er_1_0_4 to i64
  %mx_eb_1_0_4 = mul i64 %mx_edst64_1_0_4, %mx_m64
  %mx_ei_1_0_4 = add i64 %mx_eb_1_0_4, %mx_er64_1_0_4
  %mx_egptr_1_0_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_4
  store half %mx_eh_1_0_4, ptr addrspace(1) %mx_egptr_1_0_4, align 2
  br label %mx_ee_1_0_4
mx_ee_1_0_4:
  %mx_er_1_0_5 = add i32 %mx_r0_1_0, 5
  %mx_erok_1_0_5 = icmp slt i32 %mx_er_1_0_5, %m
  br i1 %mx_erok_1_0_5, label %mx_es_1_0_5, label %mx_ee_1_0_5
mx_es_1_0_5:
  %mx_eoff_1_0_5 = add i32 %mx_spoff_1_0, 10
  %mx_eptr_1_0_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_5
  %mx_eh_1_0_5 = load half, ptr addrspace(3) %mx_eptr_1_0_5, align 2
  %mx_edst64_1_0_5 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_5 = zext i32 %mx_er_1_0_5 to i64
  %mx_eb_1_0_5 = mul i64 %mx_edst64_1_0_5, %mx_m64
  %mx_ei_1_0_5 = add i64 %mx_eb_1_0_5, %mx_er64_1_0_5
  %mx_egptr_1_0_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_5
  store half %mx_eh_1_0_5, ptr addrspace(1) %mx_egptr_1_0_5, align 2
  br label %mx_ee_1_0_5
mx_ee_1_0_5:
  %mx_er_1_0_6 = add i32 %mx_r0_1_0, 6
  %mx_erok_1_0_6 = icmp slt i32 %mx_er_1_0_6, %m
  br i1 %mx_erok_1_0_6, label %mx_es_1_0_6, label %mx_ee_1_0_6
mx_es_1_0_6:
  %mx_eoff_1_0_6 = add i32 %mx_spoff_1_0, 12
  %mx_eptr_1_0_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_6
  %mx_eh_1_0_6 = load half, ptr addrspace(3) %mx_eptr_1_0_6, align 2
  %mx_edst64_1_0_6 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_6 = zext i32 %mx_er_1_0_6 to i64
  %mx_eb_1_0_6 = mul i64 %mx_edst64_1_0_6, %mx_m64
  %mx_ei_1_0_6 = add i64 %mx_eb_1_0_6, %mx_er64_1_0_6
  %mx_egptr_1_0_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_6
  store half %mx_eh_1_0_6, ptr addrspace(1) %mx_egptr_1_0_6, align 2
  br label %mx_ee_1_0_6
mx_ee_1_0_6:
  %mx_er_1_0_7 = add i32 %mx_r0_1_0, 7
  %mx_erok_1_0_7 = icmp slt i32 %mx_er_1_0_7, %m
  br i1 %mx_erok_1_0_7, label %mx_es_1_0_7, label %mx_ee_1_0_7
mx_es_1_0_7:
  %mx_eoff_1_0_7 = add i32 %mx_spoff_1_0, 14
  %mx_eptr_1_0_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_0_7
  %mx_eh_1_0_7 = load half, ptr addrspace(3) %mx_eptr_1_0_7, align 2
  %mx_edst64_1_0_7 = zext i32 %mx_dst_1_0 to i64
  %mx_er64_1_0_7 = zext i32 %mx_er_1_0_7 to i64
  %mx_eb_1_0_7 = mul i64 %mx_edst64_1_0_7, %mx_m64
  %mx_ei_1_0_7 = add i64 %mx_eb_1_0_7, %mx_er64_1_0_7
  %mx_egptr_1_0_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_0_7
  store half %mx_eh_1_0_7, ptr addrspace(1) %mx_egptr_1_0_7, align 2
  br label %mx_ee_1_0_7
mx_ee_1_0_7:
  br label %mx_ce_1_0
mx_ce_1_0:
  %mx_flat_1_1 = add i32 %tid, 256
  %mx_tr_1_1 = lshr i32 %mx_flat_1_1, 4
  %mx_ch_1_1 = and i32 %mx_flat_1_1, 15
  %mx_lt_1_1 = add i32 %mx_tr_1_1, 64
  %mx_col_1_1 = add i32 %col0, %mx_lt_1_1
  %mx_lok_1_1 = icmp slt i32 %mx_lt_1_1, %live_rows
  %mx_cok_1_1 = icmp slt i32 %mx_col_1_1, %n
  %mx_ok_1_1 = and i1 %mx_lok_1_1, %mx_cok_1_1
  br i1 %mx_ok_1_1, label %mx_ro_1_1, label %mx_ce_1_1
mx_ro_1_1:
  %mx_col64_1_1 = zext i32 %mx_col_1_1 to i64
  %mx_rop_1_1 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_1_1
  %mx_dst_1_1 = load i32, ptr addrspace(1) %mx_rop_1_1, align 4
  %mx_dstok_1_1 = icmp sge i32 %mx_dst_1_1, 0
  br i1 %mx_dstok_1_1, label %mx_st_1_1, label %mx_ce_1_1
mx_st_1_1:
  %mx_ch8_1_1 = shl i32 %mx_ch_1_1, 3
  %mx_r0_1_1 = add i32 %row0, %mx_ch8_1_1
  %mx_rok_1_1 = icmp slt i32 %mx_r0_1_1, %m
  br i1 %mx_rok_1_1, label %mx_rowst_1_1, label %mx_ce_1_1
mx_rowst_1_1:
  %mx_spoff1_1_1 = mul i32 %mx_tr_1_1, 272
  %mx_spoff2_1_1 = shl i32 %mx_ch_1_1, 4
  %mx_spoff_1_1 = add i32 %mx_spoff1_1_1, %mx_spoff2_1_1
  %mx_rsptr_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_1_1
  %mx_r8_1_1 = add i32 %mx_r0_1_1, 8
  %mx_rfull_1_1 = icmp sle i32 %mx_r8_1_1, %m
  %mx_vecok_1_1 = and i1 %mx_rfull_1_1, %mx_mal
  br i1 %mx_vecok_1_1, label %mx_vst_1_1, label %mx_scl_1_1
mx_vst_1_1:
  %mx_vraw_1_1 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_1_1, align 16
  %mx_vhalf_1_1 = bitcast <4 x i32> %mx_vraw_1_1 to <8 x half>
  %mx_dst64_1_1 = zext i32 %mx_dst_1_1 to i64
  %mx_r64_1_1 = zext i32 %mx_r0_1_1 to i64
  %mx_gbase_1_1 = mul i64 %mx_dst64_1_1, %mx_m64
  %mx_gidx_1_1 = add i64 %mx_gbase_1_1, %mx_r64_1_1
  %mx_gptr_1_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_1_1
  store <8 x half> %mx_vhalf_1_1, ptr addrspace(1) %mx_gptr_1_1, align 16
  br label %mx_ce_1_1
mx_scl_1_1:
  %mx_er_1_1_0 = add i32 %mx_r0_1_1, 0
  %mx_erok_1_1_0 = icmp slt i32 %mx_er_1_1_0, %m
  br i1 %mx_erok_1_1_0, label %mx_es_1_1_0, label %mx_ee_1_1_0
mx_es_1_1_0:
  %mx_eoff_1_1_0 = add i32 %mx_spoff_1_1, 0
  %mx_eptr_1_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_0
  %mx_eh_1_1_0 = load half, ptr addrspace(3) %mx_eptr_1_1_0, align 2
  %mx_edst64_1_1_0 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_0 = zext i32 %mx_er_1_1_0 to i64
  %mx_eb_1_1_0 = mul i64 %mx_edst64_1_1_0, %mx_m64
  %mx_ei_1_1_0 = add i64 %mx_eb_1_1_0, %mx_er64_1_1_0
  %mx_egptr_1_1_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_0
  store half %mx_eh_1_1_0, ptr addrspace(1) %mx_egptr_1_1_0, align 2
  br label %mx_ee_1_1_0
mx_ee_1_1_0:
  %mx_er_1_1_1 = add i32 %mx_r0_1_1, 1
  %mx_erok_1_1_1 = icmp slt i32 %mx_er_1_1_1, %m
  br i1 %mx_erok_1_1_1, label %mx_es_1_1_1, label %mx_ee_1_1_1
mx_es_1_1_1:
  %mx_eoff_1_1_1 = add i32 %mx_spoff_1_1, 2
  %mx_eptr_1_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_1
  %mx_eh_1_1_1 = load half, ptr addrspace(3) %mx_eptr_1_1_1, align 2
  %mx_edst64_1_1_1 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_1 = zext i32 %mx_er_1_1_1 to i64
  %mx_eb_1_1_1 = mul i64 %mx_edst64_1_1_1, %mx_m64
  %mx_ei_1_1_1 = add i64 %mx_eb_1_1_1, %mx_er64_1_1_1
  %mx_egptr_1_1_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_1
  store half %mx_eh_1_1_1, ptr addrspace(1) %mx_egptr_1_1_1, align 2
  br label %mx_ee_1_1_1
mx_ee_1_1_1:
  %mx_er_1_1_2 = add i32 %mx_r0_1_1, 2
  %mx_erok_1_1_2 = icmp slt i32 %mx_er_1_1_2, %m
  br i1 %mx_erok_1_1_2, label %mx_es_1_1_2, label %mx_ee_1_1_2
mx_es_1_1_2:
  %mx_eoff_1_1_2 = add i32 %mx_spoff_1_1, 4
  %mx_eptr_1_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_2
  %mx_eh_1_1_2 = load half, ptr addrspace(3) %mx_eptr_1_1_2, align 2
  %mx_edst64_1_1_2 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_2 = zext i32 %mx_er_1_1_2 to i64
  %mx_eb_1_1_2 = mul i64 %mx_edst64_1_1_2, %mx_m64
  %mx_ei_1_1_2 = add i64 %mx_eb_1_1_2, %mx_er64_1_1_2
  %mx_egptr_1_1_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_2
  store half %mx_eh_1_1_2, ptr addrspace(1) %mx_egptr_1_1_2, align 2
  br label %mx_ee_1_1_2
mx_ee_1_1_2:
  %mx_er_1_1_3 = add i32 %mx_r0_1_1, 3
  %mx_erok_1_1_3 = icmp slt i32 %mx_er_1_1_3, %m
  br i1 %mx_erok_1_1_3, label %mx_es_1_1_3, label %mx_ee_1_1_3
mx_es_1_1_3:
  %mx_eoff_1_1_3 = add i32 %mx_spoff_1_1, 6
  %mx_eptr_1_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_3
  %mx_eh_1_1_3 = load half, ptr addrspace(3) %mx_eptr_1_1_3, align 2
  %mx_edst64_1_1_3 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_3 = zext i32 %mx_er_1_1_3 to i64
  %mx_eb_1_1_3 = mul i64 %mx_edst64_1_1_3, %mx_m64
  %mx_ei_1_1_3 = add i64 %mx_eb_1_1_3, %mx_er64_1_1_3
  %mx_egptr_1_1_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_3
  store half %mx_eh_1_1_3, ptr addrspace(1) %mx_egptr_1_1_3, align 2
  br label %mx_ee_1_1_3
mx_ee_1_1_3:
  %mx_er_1_1_4 = add i32 %mx_r0_1_1, 4
  %mx_erok_1_1_4 = icmp slt i32 %mx_er_1_1_4, %m
  br i1 %mx_erok_1_1_4, label %mx_es_1_1_4, label %mx_ee_1_1_4
mx_es_1_1_4:
  %mx_eoff_1_1_4 = add i32 %mx_spoff_1_1, 8
  %mx_eptr_1_1_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_4
  %mx_eh_1_1_4 = load half, ptr addrspace(3) %mx_eptr_1_1_4, align 2
  %mx_edst64_1_1_4 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_4 = zext i32 %mx_er_1_1_4 to i64
  %mx_eb_1_1_4 = mul i64 %mx_edst64_1_1_4, %mx_m64
  %mx_ei_1_1_4 = add i64 %mx_eb_1_1_4, %mx_er64_1_1_4
  %mx_egptr_1_1_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_4
  store half %mx_eh_1_1_4, ptr addrspace(1) %mx_egptr_1_1_4, align 2
  br label %mx_ee_1_1_4
mx_ee_1_1_4:
  %mx_er_1_1_5 = add i32 %mx_r0_1_1, 5
  %mx_erok_1_1_5 = icmp slt i32 %mx_er_1_1_5, %m
  br i1 %mx_erok_1_1_5, label %mx_es_1_1_5, label %mx_ee_1_1_5
mx_es_1_1_5:
  %mx_eoff_1_1_5 = add i32 %mx_spoff_1_1, 10
  %mx_eptr_1_1_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_5
  %mx_eh_1_1_5 = load half, ptr addrspace(3) %mx_eptr_1_1_5, align 2
  %mx_edst64_1_1_5 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_5 = zext i32 %mx_er_1_1_5 to i64
  %mx_eb_1_1_5 = mul i64 %mx_edst64_1_1_5, %mx_m64
  %mx_ei_1_1_5 = add i64 %mx_eb_1_1_5, %mx_er64_1_1_5
  %mx_egptr_1_1_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_5
  store half %mx_eh_1_1_5, ptr addrspace(1) %mx_egptr_1_1_5, align 2
  br label %mx_ee_1_1_5
mx_ee_1_1_5:
  %mx_er_1_1_6 = add i32 %mx_r0_1_1, 6
  %mx_erok_1_1_6 = icmp slt i32 %mx_er_1_1_6, %m
  br i1 %mx_erok_1_1_6, label %mx_es_1_1_6, label %mx_ee_1_1_6
mx_es_1_1_6:
  %mx_eoff_1_1_6 = add i32 %mx_spoff_1_1, 12
  %mx_eptr_1_1_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_6
  %mx_eh_1_1_6 = load half, ptr addrspace(3) %mx_eptr_1_1_6, align 2
  %mx_edst64_1_1_6 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_6 = zext i32 %mx_er_1_1_6 to i64
  %mx_eb_1_1_6 = mul i64 %mx_edst64_1_1_6, %mx_m64
  %mx_ei_1_1_6 = add i64 %mx_eb_1_1_6, %mx_er64_1_1_6
  %mx_egptr_1_1_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_6
  store half %mx_eh_1_1_6, ptr addrspace(1) %mx_egptr_1_1_6, align 2
  br label %mx_ee_1_1_6
mx_ee_1_1_6:
  %mx_er_1_1_7 = add i32 %mx_r0_1_1, 7
  %mx_erok_1_1_7 = icmp slt i32 %mx_er_1_1_7, %m
  br i1 %mx_erok_1_1_7, label %mx_es_1_1_7, label %mx_ee_1_1_7
mx_es_1_1_7:
  %mx_eoff_1_1_7 = add i32 %mx_spoff_1_1, 14
  %mx_eptr_1_1_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_1_7
  %mx_eh_1_1_7 = load half, ptr addrspace(3) %mx_eptr_1_1_7, align 2
  %mx_edst64_1_1_7 = zext i32 %mx_dst_1_1 to i64
  %mx_er64_1_1_7 = zext i32 %mx_er_1_1_7 to i64
  %mx_eb_1_1_7 = mul i64 %mx_edst64_1_1_7, %mx_m64
  %mx_ei_1_1_7 = add i64 %mx_eb_1_1_7, %mx_er64_1_1_7
  %mx_egptr_1_1_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_1_7
  store half %mx_eh_1_1_7, ptr addrspace(1) %mx_egptr_1_1_7, align 2
  br label %mx_ee_1_1_7
mx_ee_1_1_7:
  br label %mx_ce_1_1
mx_ce_1_1:
  %mx_flat_1_2 = add i32 %tid, 512
  %mx_tr_1_2 = lshr i32 %mx_flat_1_2, 4
  %mx_ch_1_2 = and i32 %mx_flat_1_2, 15
  %mx_lt_1_2 = add i32 %mx_tr_1_2, 64
  %mx_col_1_2 = add i32 %col0, %mx_lt_1_2
  %mx_lok_1_2 = icmp slt i32 %mx_lt_1_2, %live_rows
  %mx_cok_1_2 = icmp slt i32 %mx_col_1_2, %n
  %mx_ok_1_2 = and i1 %mx_lok_1_2, %mx_cok_1_2
  br i1 %mx_ok_1_2, label %mx_ro_1_2, label %mx_ce_1_2
mx_ro_1_2:
  %mx_col64_1_2 = zext i32 %mx_col_1_2 to i64
  %mx_rop_1_2 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_1_2
  %mx_dst_1_2 = load i32, ptr addrspace(1) %mx_rop_1_2, align 4
  %mx_dstok_1_2 = icmp sge i32 %mx_dst_1_2, 0
  br i1 %mx_dstok_1_2, label %mx_st_1_2, label %mx_ce_1_2
mx_st_1_2:
  %mx_ch8_1_2 = shl i32 %mx_ch_1_2, 3
  %mx_r0_1_2 = add i32 %row0, %mx_ch8_1_2
  %mx_rok_1_2 = icmp slt i32 %mx_r0_1_2, %m
  br i1 %mx_rok_1_2, label %mx_rowst_1_2, label %mx_ce_1_2
mx_rowst_1_2:
  %mx_spoff1_1_2 = mul i32 %mx_tr_1_2, 272
  %mx_spoff2_1_2 = shl i32 %mx_ch_1_2, 4
  %mx_spoff_1_2 = add i32 %mx_spoff1_1_2, %mx_spoff2_1_2
  %mx_rsptr_1_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_1_2
  %mx_r8_1_2 = add i32 %mx_r0_1_2, 8
  %mx_rfull_1_2 = icmp sle i32 %mx_r8_1_2, %m
  %mx_vecok_1_2 = and i1 %mx_rfull_1_2, %mx_mal
  br i1 %mx_vecok_1_2, label %mx_vst_1_2, label %mx_scl_1_2
mx_vst_1_2:
  %mx_vraw_1_2 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_1_2, align 16
  %mx_vhalf_1_2 = bitcast <4 x i32> %mx_vraw_1_2 to <8 x half>
  %mx_dst64_1_2 = zext i32 %mx_dst_1_2 to i64
  %mx_r64_1_2 = zext i32 %mx_r0_1_2 to i64
  %mx_gbase_1_2 = mul i64 %mx_dst64_1_2, %mx_m64
  %mx_gidx_1_2 = add i64 %mx_gbase_1_2, %mx_r64_1_2
  %mx_gptr_1_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_1_2
  store <8 x half> %mx_vhalf_1_2, ptr addrspace(1) %mx_gptr_1_2, align 16
  br label %mx_ce_1_2
mx_scl_1_2:
  %mx_er_1_2_0 = add i32 %mx_r0_1_2, 0
  %mx_erok_1_2_0 = icmp slt i32 %mx_er_1_2_0, %m
  br i1 %mx_erok_1_2_0, label %mx_es_1_2_0, label %mx_ee_1_2_0
mx_es_1_2_0:
  %mx_eoff_1_2_0 = add i32 %mx_spoff_1_2, 0
  %mx_eptr_1_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_0
  %mx_eh_1_2_0 = load half, ptr addrspace(3) %mx_eptr_1_2_0, align 2
  %mx_edst64_1_2_0 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_0 = zext i32 %mx_er_1_2_0 to i64
  %mx_eb_1_2_0 = mul i64 %mx_edst64_1_2_0, %mx_m64
  %mx_ei_1_2_0 = add i64 %mx_eb_1_2_0, %mx_er64_1_2_0
  %mx_egptr_1_2_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_0
  store half %mx_eh_1_2_0, ptr addrspace(1) %mx_egptr_1_2_0, align 2
  br label %mx_ee_1_2_0
mx_ee_1_2_0:
  %mx_er_1_2_1 = add i32 %mx_r0_1_2, 1
  %mx_erok_1_2_1 = icmp slt i32 %mx_er_1_2_1, %m
  br i1 %mx_erok_1_2_1, label %mx_es_1_2_1, label %mx_ee_1_2_1
mx_es_1_2_1:
  %mx_eoff_1_2_1 = add i32 %mx_spoff_1_2, 2
  %mx_eptr_1_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_1
  %mx_eh_1_2_1 = load half, ptr addrspace(3) %mx_eptr_1_2_1, align 2
  %mx_edst64_1_2_1 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_1 = zext i32 %mx_er_1_2_1 to i64
  %mx_eb_1_2_1 = mul i64 %mx_edst64_1_2_1, %mx_m64
  %mx_ei_1_2_1 = add i64 %mx_eb_1_2_1, %mx_er64_1_2_1
  %mx_egptr_1_2_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_1
  store half %mx_eh_1_2_1, ptr addrspace(1) %mx_egptr_1_2_1, align 2
  br label %mx_ee_1_2_1
mx_ee_1_2_1:
  %mx_er_1_2_2 = add i32 %mx_r0_1_2, 2
  %mx_erok_1_2_2 = icmp slt i32 %mx_er_1_2_2, %m
  br i1 %mx_erok_1_2_2, label %mx_es_1_2_2, label %mx_ee_1_2_2
mx_es_1_2_2:
  %mx_eoff_1_2_2 = add i32 %mx_spoff_1_2, 4
  %mx_eptr_1_2_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_2
  %mx_eh_1_2_2 = load half, ptr addrspace(3) %mx_eptr_1_2_2, align 2
  %mx_edst64_1_2_2 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_2 = zext i32 %mx_er_1_2_2 to i64
  %mx_eb_1_2_2 = mul i64 %mx_edst64_1_2_2, %mx_m64
  %mx_ei_1_2_2 = add i64 %mx_eb_1_2_2, %mx_er64_1_2_2
  %mx_egptr_1_2_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_2
  store half %mx_eh_1_2_2, ptr addrspace(1) %mx_egptr_1_2_2, align 2
  br label %mx_ee_1_2_2
mx_ee_1_2_2:
  %mx_er_1_2_3 = add i32 %mx_r0_1_2, 3
  %mx_erok_1_2_3 = icmp slt i32 %mx_er_1_2_3, %m
  br i1 %mx_erok_1_2_3, label %mx_es_1_2_3, label %mx_ee_1_2_3
mx_es_1_2_3:
  %mx_eoff_1_2_3 = add i32 %mx_spoff_1_2, 6
  %mx_eptr_1_2_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_3
  %mx_eh_1_2_3 = load half, ptr addrspace(3) %mx_eptr_1_2_3, align 2
  %mx_edst64_1_2_3 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_3 = zext i32 %mx_er_1_2_3 to i64
  %mx_eb_1_2_3 = mul i64 %mx_edst64_1_2_3, %mx_m64
  %mx_ei_1_2_3 = add i64 %mx_eb_1_2_3, %mx_er64_1_2_3
  %mx_egptr_1_2_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_3
  store half %mx_eh_1_2_3, ptr addrspace(1) %mx_egptr_1_2_3, align 2
  br label %mx_ee_1_2_3
mx_ee_1_2_3:
  %mx_er_1_2_4 = add i32 %mx_r0_1_2, 4
  %mx_erok_1_2_4 = icmp slt i32 %mx_er_1_2_4, %m
  br i1 %mx_erok_1_2_4, label %mx_es_1_2_4, label %mx_ee_1_2_4
mx_es_1_2_4:
  %mx_eoff_1_2_4 = add i32 %mx_spoff_1_2, 8
  %mx_eptr_1_2_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_4
  %mx_eh_1_2_4 = load half, ptr addrspace(3) %mx_eptr_1_2_4, align 2
  %mx_edst64_1_2_4 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_4 = zext i32 %mx_er_1_2_4 to i64
  %mx_eb_1_2_4 = mul i64 %mx_edst64_1_2_4, %mx_m64
  %mx_ei_1_2_4 = add i64 %mx_eb_1_2_4, %mx_er64_1_2_4
  %mx_egptr_1_2_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_4
  store half %mx_eh_1_2_4, ptr addrspace(1) %mx_egptr_1_2_4, align 2
  br label %mx_ee_1_2_4
mx_ee_1_2_4:
  %mx_er_1_2_5 = add i32 %mx_r0_1_2, 5
  %mx_erok_1_2_5 = icmp slt i32 %mx_er_1_2_5, %m
  br i1 %mx_erok_1_2_5, label %mx_es_1_2_5, label %mx_ee_1_2_5
mx_es_1_2_5:
  %mx_eoff_1_2_5 = add i32 %mx_spoff_1_2, 10
  %mx_eptr_1_2_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_5
  %mx_eh_1_2_5 = load half, ptr addrspace(3) %mx_eptr_1_2_5, align 2
  %mx_edst64_1_2_5 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_5 = zext i32 %mx_er_1_2_5 to i64
  %mx_eb_1_2_5 = mul i64 %mx_edst64_1_2_5, %mx_m64
  %mx_ei_1_2_5 = add i64 %mx_eb_1_2_5, %mx_er64_1_2_5
  %mx_egptr_1_2_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_5
  store half %mx_eh_1_2_5, ptr addrspace(1) %mx_egptr_1_2_5, align 2
  br label %mx_ee_1_2_5
mx_ee_1_2_5:
  %mx_er_1_2_6 = add i32 %mx_r0_1_2, 6
  %mx_erok_1_2_6 = icmp slt i32 %mx_er_1_2_6, %m
  br i1 %mx_erok_1_2_6, label %mx_es_1_2_6, label %mx_ee_1_2_6
mx_es_1_2_6:
  %mx_eoff_1_2_6 = add i32 %mx_spoff_1_2, 12
  %mx_eptr_1_2_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_6
  %mx_eh_1_2_6 = load half, ptr addrspace(3) %mx_eptr_1_2_6, align 2
  %mx_edst64_1_2_6 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_6 = zext i32 %mx_er_1_2_6 to i64
  %mx_eb_1_2_6 = mul i64 %mx_edst64_1_2_6, %mx_m64
  %mx_ei_1_2_6 = add i64 %mx_eb_1_2_6, %mx_er64_1_2_6
  %mx_egptr_1_2_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_6
  store half %mx_eh_1_2_6, ptr addrspace(1) %mx_egptr_1_2_6, align 2
  br label %mx_ee_1_2_6
mx_ee_1_2_6:
  %mx_er_1_2_7 = add i32 %mx_r0_1_2, 7
  %mx_erok_1_2_7 = icmp slt i32 %mx_er_1_2_7, %m
  br i1 %mx_erok_1_2_7, label %mx_es_1_2_7, label %mx_ee_1_2_7
mx_es_1_2_7:
  %mx_eoff_1_2_7 = add i32 %mx_spoff_1_2, 14
  %mx_eptr_1_2_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_2_7
  %mx_eh_1_2_7 = load half, ptr addrspace(3) %mx_eptr_1_2_7, align 2
  %mx_edst64_1_2_7 = zext i32 %mx_dst_1_2 to i64
  %mx_er64_1_2_7 = zext i32 %mx_er_1_2_7 to i64
  %mx_eb_1_2_7 = mul i64 %mx_edst64_1_2_7, %mx_m64
  %mx_ei_1_2_7 = add i64 %mx_eb_1_2_7, %mx_er64_1_2_7
  %mx_egptr_1_2_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_2_7
  store half %mx_eh_1_2_7, ptr addrspace(1) %mx_egptr_1_2_7, align 2
  br label %mx_ee_1_2_7
mx_ee_1_2_7:
  br label %mx_ce_1_2
mx_ce_1_2:
  %mx_flat_1_3 = add i32 %tid, 768
  %mx_tr_1_3 = lshr i32 %mx_flat_1_3, 4
  %mx_ch_1_3 = and i32 %mx_flat_1_3, 15
  %mx_lt_1_3 = add i32 %mx_tr_1_3, 64
  %mx_col_1_3 = add i32 %col0, %mx_lt_1_3
  %mx_lok_1_3 = icmp slt i32 %mx_lt_1_3, %live_rows
  %mx_cok_1_3 = icmp slt i32 %mx_col_1_3, %n
  %mx_ok_1_3 = and i1 %mx_lok_1_3, %mx_cok_1_3
  br i1 %mx_ok_1_3, label %mx_ro_1_3, label %mx_ce_1_3
mx_ro_1_3:
  %mx_col64_1_3 = zext i32 %mx_col_1_3 to i64
  %mx_rop_1_3 = getelementptr i32, ptr addrspace(1) %rol, i64 %mx_col64_1_3
  %mx_dst_1_3 = load i32, ptr addrspace(1) %mx_rop_1_3, align 4
  %mx_dstok_1_3 = icmp sge i32 %mx_dst_1_3, 0
  br i1 %mx_dstok_1_3, label %mx_st_1_3, label %mx_ce_1_3
mx_st_1_3:
  %mx_ch8_1_3 = shl i32 %mx_ch_1_3, 3
  %mx_r0_1_3 = add i32 %row0, %mx_ch8_1_3
  %mx_rok_1_3 = icmp slt i32 %mx_r0_1_3, %m
  br i1 %mx_rok_1_3, label %mx_rowst_1_3, label %mx_ce_1_3
mx_rowst_1_3:
  %mx_spoff1_1_3 = mul i32 %mx_tr_1_3, 272
  %mx_spoff2_1_3 = shl i32 %mx_ch_1_3, 4
  %mx_spoff_1_3 = add i32 %mx_spoff1_1_3, %mx_spoff2_1_3
  %mx_rsptr_1_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_spoff_1_3
  %mx_r8_1_3 = add i32 %mx_r0_1_3, 8
  %mx_rfull_1_3 = icmp sle i32 %mx_r8_1_3, %m
  %mx_vecok_1_3 = and i1 %mx_rfull_1_3, %mx_mal
  br i1 %mx_vecok_1_3, label %mx_vst_1_3, label %mx_scl_1_3
mx_vst_1_3:
  %mx_vraw_1_3 = load <4 x i32>, ptr addrspace(3) %mx_rsptr_1_3, align 16
  %mx_vhalf_1_3 = bitcast <4 x i32> %mx_vraw_1_3 to <8 x half>
  %mx_dst64_1_3 = zext i32 %mx_dst_1_3 to i64
  %mx_r64_1_3 = zext i32 %mx_r0_1_3 to i64
  %mx_gbase_1_3 = mul i64 %mx_dst64_1_3, %mx_m64
  %mx_gidx_1_3 = add i64 %mx_gbase_1_3, %mx_r64_1_3
  %mx_gptr_1_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_gidx_1_3
  store <8 x half> %mx_vhalf_1_3, ptr addrspace(1) %mx_gptr_1_3, align 16
  br label %mx_ce_1_3
mx_scl_1_3:
  %mx_er_1_3_0 = add i32 %mx_r0_1_3, 0
  %mx_erok_1_3_0 = icmp slt i32 %mx_er_1_3_0, %m
  br i1 %mx_erok_1_3_0, label %mx_es_1_3_0, label %mx_ee_1_3_0
mx_es_1_3_0:
  %mx_eoff_1_3_0 = add i32 %mx_spoff_1_3, 0
  %mx_eptr_1_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_0
  %mx_eh_1_3_0 = load half, ptr addrspace(3) %mx_eptr_1_3_0, align 2
  %mx_edst64_1_3_0 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_0 = zext i32 %mx_er_1_3_0 to i64
  %mx_eb_1_3_0 = mul i64 %mx_edst64_1_3_0, %mx_m64
  %mx_ei_1_3_0 = add i64 %mx_eb_1_3_0, %mx_er64_1_3_0
  %mx_egptr_1_3_0 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_0
  store half %mx_eh_1_3_0, ptr addrspace(1) %mx_egptr_1_3_0, align 2
  br label %mx_ee_1_3_0
mx_ee_1_3_0:
  %mx_er_1_3_1 = add i32 %mx_r0_1_3, 1
  %mx_erok_1_3_1 = icmp slt i32 %mx_er_1_3_1, %m
  br i1 %mx_erok_1_3_1, label %mx_es_1_3_1, label %mx_ee_1_3_1
mx_es_1_3_1:
  %mx_eoff_1_3_1 = add i32 %mx_spoff_1_3, 2
  %mx_eptr_1_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_1
  %mx_eh_1_3_1 = load half, ptr addrspace(3) %mx_eptr_1_3_1, align 2
  %mx_edst64_1_3_1 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_1 = zext i32 %mx_er_1_3_1 to i64
  %mx_eb_1_3_1 = mul i64 %mx_edst64_1_3_1, %mx_m64
  %mx_ei_1_3_1 = add i64 %mx_eb_1_3_1, %mx_er64_1_3_1
  %mx_egptr_1_3_1 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_1
  store half %mx_eh_1_3_1, ptr addrspace(1) %mx_egptr_1_3_1, align 2
  br label %mx_ee_1_3_1
mx_ee_1_3_1:
  %mx_er_1_3_2 = add i32 %mx_r0_1_3, 2
  %mx_erok_1_3_2 = icmp slt i32 %mx_er_1_3_2, %m
  br i1 %mx_erok_1_3_2, label %mx_es_1_3_2, label %mx_ee_1_3_2
mx_es_1_3_2:
  %mx_eoff_1_3_2 = add i32 %mx_spoff_1_3, 4
  %mx_eptr_1_3_2 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_2
  %mx_eh_1_3_2 = load half, ptr addrspace(3) %mx_eptr_1_3_2, align 2
  %mx_edst64_1_3_2 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_2 = zext i32 %mx_er_1_3_2 to i64
  %mx_eb_1_3_2 = mul i64 %mx_edst64_1_3_2, %mx_m64
  %mx_ei_1_3_2 = add i64 %mx_eb_1_3_2, %mx_er64_1_3_2
  %mx_egptr_1_3_2 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_2
  store half %mx_eh_1_3_2, ptr addrspace(1) %mx_egptr_1_3_2, align 2
  br label %mx_ee_1_3_2
mx_ee_1_3_2:
  %mx_er_1_3_3 = add i32 %mx_r0_1_3, 3
  %mx_erok_1_3_3 = icmp slt i32 %mx_er_1_3_3, %m
  br i1 %mx_erok_1_3_3, label %mx_es_1_3_3, label %mx_ee_1_3_3
mx_es_1_3_3:
  %mx_eoff_1_3_3 = add i32 %mx_spoff_1_3, 6
  %mx_eptr_1_3_3 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_3
  %mx_eh_1_3_3 = load half, ptr addrspace(3) %mx_eptr_1_3_3, align 2
  %mx_edst64_1_3_3 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_3 = zext i32 %mx_er_1_3_3 to i64
  %mx_eb_1_3_3 = mul i64 %mx_edst64_1_3_3, %mx_m64
  %mx_ei_1_3_3 = add i64 %mx_eb_1_3_3, %mx_er64_1_3_3
  %mx_egptr_1_3_3 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_3
  store half %mx_eh_1_3_3, ptr addrspace(1) %mx_egptr_1_3_3, align 2
  br label %mx_ee_1_3_3
mx_ee_1_3_3:
  %mx_er_1_3_4 = add i32 %mx_r0_1_3, 4
  %mx_erok_1_3_4 = icmp slt i32 %mx_er_1_3_4, %m
  br i1 %mx_erok_1_3_4, label %mx_es_1_3_4, label %mx_ee_1_3_4
mx_es_1_3_4:
  %mx_eoff_1_3_4 = add i32 %mx_spoff_1_3, 8
  %mx_eptr_1_3_4 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_4
  %mx_eh_1_3_4 = load half, ptr addrspace(3) %mx_eptr_1_3_4, align 2
  %mx_edst64_1_3_4 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_4 = zext i32 %mx_er_1_3_4 to i64
  %mx_eb_1_3_4 = mul i64 %mx_edst64_1_3_4, %mx_m64
  %mx_ei_1_3_4 = add i64 %mx_eb_1_3_4, %mx_er64_1_3_4
  %mx_egptr_1_3_4 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_4
  store half %mx_eh_1_3_4, ptr addrspace(1) %mx_egptr_1_3_4, align 2
  br label %mx_ee_1_3_4
mx_ee_1_3_4:
  %mx_er_1_3_5 = add i32 %mx_r0_1_3, 5
  %mx_erok_1_3_5 = icmp slt i32 %mx_er_1_3_5, %m
  br i1 %mx_erok_1_3_5, label %mx_es_1_3_5, label %mx_ee_1_3_5
mx_es_1_3_5:
  %mx_eoff_1_3_5 = add i32 %mx_spoff_1_3, 10
  %mx_eptr_1_3_5 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_5
  %mx_eh_1_3_5 = load half, ptr addrspace(3) %mx_eptr_1_3_5, align 2
  %mx_edst64_1_3_5 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_5 = zext i32 %mx_er_1_3_5 to i64
  %mx_eb_1_3_5 = mul i64 %mx_edst64_1_3_5, %mx_m64
  %mx_ei_1_3_5 = add i64 %mx_eb_1_3_5, %mx_er64_1_3_5
  %mx_egptr_1_3_5 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_5
  store half %mx_eh_1_3_5, ptr addrspace(1) %mx_egptr_1_3_5, align 2
  br label %mx_ee_1_3_5
mx_ee_1_3_5:
  %mx_er_1_3_6 = add i32 %mx_r0_1_3, 6
  %mx_erok_1_3_6 = icmp slt i32 %mx_er_1_3_6, %m
  br i1 %mx_erok_1_3_6, label %mx_es_1_3_6, label %mx_ee_1_3_6
mx_es_1_3_6:
  %mx_eoff_1_3_6 = add i32 %mx_spoff_1_3, 12
  %mx_eptr_1_3_6 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_6
  %mx_eh_1_3_6 = load half, ptr addrspace(3) %mx_eptr_1_3_6, align 2
  %mx_edst64_1_3_6 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_6 = zext i32 %mx_er_1_3_6 to i64
  %mx_eb_1_3_6 = mul i64 %mx_edst64_1_3_6, %mx_m64
  %mx_ei_1_3_6 = add i64 %mx_eb_1_3_6, %mx_er64_1_3_6
  %mx_egptr_1_3_6 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_6
  store half %mx_eh_1_3_6, ptr addrspace(1) %mx_egptr_1_3_6, align 2
  br label %mx_ee_1_3_6
mx_ee_1_3_6:
  %mx_er_1_3_7 = add i32 %mx_r0_1_3, 7
  %mx_erok_1_3_7 = icmp slt i32 %mx_er_1_3_7, %m
  br i1 %mx_erok_1_3_7, label %mx_es_1_3_7, label %mx_ee_1_3_7
mx_es_1_3_7:
  %mx_eoff_1_3_7 = add i32 %mx_spoff_1_3, 14
  %mx_eptr_1_3_7 = getelementptr i8, ptr addrspace(3) @__vein_q6kf16_reg_lds, i32 %mx_eoff_1_3_7
  %mx_eh_1_3_7 = load half, ptr addrspace(3) %mx_eptr_1_3_7, align 2
  %mx_edst64_1_3_7 = zext i32 %mx_dst_1_3 to i64
  %mx_er64_1_3_7 = zext i32 %mx_er_1_3_7 to i64
  %mx_eb_1_3_7 = mul i64 %mx_edst64_1_3_7, %mx_m64
  %mx_ei_1_3_7 = add i64 %mx_eb_1_3_7, %mx_er64_1_3_7
  %mx_egptr_1_3_7 = getelementptr half, ptr addrspace(1) %yl, i64 %mx_ei_1_3_7
  store half %mx_eh_1_3_7, ptr addrspace(1) %mx_egptr_1_3_7, align 2
  br label %mx_ee_1_3_7
mx_ee_1_3_7:
  br label %mx_ce_1_3
mx_ce_1_3:
  br label %mx_epi_done
mx_epi_done:
  ret void
}
