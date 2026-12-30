define internal void @__vein_gpu_q5kf16_pair_mapped_swiglu_h(i64 %a_gate, i64 %a_up, i64 %b, i64 %y, i64 %rows_in, i64 %rows_out, i32 %row0, i32 %col0, i32 %m, i32 %n, i32 %k, i32 %live_j, i32 %tid) #902 {
entry:
  %m_ok = icmp sgt i32 %m, 0
  %n_ok = icmp sgt i32 %n, 0
  %mn_ok = and i1 %m_ok, %n_ok
  br i1 %mn_ok, label %setup, label %ret_empty
ret_empty:
  ret void
setup:
  %wave_id = lshr i32 %tid, 5
  %sub_lane = and i32 %tid, 15
  %t4 = lshr i32 %tid, 4
  %half_id = and i32 %t4, 1
  %pair = and i32 %sub_lane, 7
  %is_up_i = ashr i32 %sub_lane, 3
  %is_up = icmp ne i32 %is_up_i, 0
  %w8 = shl i32 %wave_id, 3
  %r_base = add i32 %row0, %w8
  %r = add i32 %r_base, %pair
  %r_live = icmp slt i32 %r, %m
  %r_safe = select i1 %r_live, i32 %r, i32 0
  %sl1 = and i32 %sub_lane, 1
  %f_c = xor i32 %half_id, %sl1
  %nq = ashr i32 %k, 8
  %nq_ok = icmp sgt i32 %nq, 0
  %nq64 = zext i32 %nq to i64
  %q4row = mul i64 %nq64, 176
  %f_c16 = shl i32 %f_c, 4
  %r64 = zext i32 %r_safe to i64
  %row_off = mul i64 %r64, %q4row
  %wbase_i = select i1 %is_up, i64 %a_up, i64 %a_gate
  %wbase = inttoptr i64 %wbase_i to ptr addrspace(1)
  %wrow = getelementptr i8, ptr addrspace(1) %wbase, i64 %row_off
  %m64 = zext i32 %m to i64
  %k64 = zext i32 %k to i64
  %brow = shl i64 %k64, 1
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %yl = inttoptr i64 %y to ptr addrspace(1)
  %ril = inttoptr i64 %rows_in to ptr addrspace(1)
  %rol = inttoptr i64 %rows_out to ptr addrspace(1)
  %live_rows = shl i32 %live_j, 4
  %jlgt0 = icmp sgt i32 %live_j, 0
  %jlgt1 = icmp sgt i32 %live_j, 1
  %jlgt2 = icmp sgt i32 %live_j, 2
  %jlgt3 = icmp sgt i32 %live_j, 3
  %jlgt4 = icmp sgt i32 %live_j, 4
  %jlgt5 = icmp sgt i32 %live_j, 5
  %jlgt6 = icmp sgt i32 %live_j, 6
  %jlgt7 = icmp sgt i32 %live_j, 7
  %magic2 = bitcast i32 -469703680 to <2 x half>
  %neg_log2e = bitcast i32 -1078416837 to float
  %m_and7 = and i32 %m, 7
  %m_al8 = icmp eq i32 %m_and7, 0
  %achk0 = add i32 %tid, 0
  %at0 = lshr i32 %achk0, 3
  %asub0 = and i32 %achk0, 7
  %gcol0 = add i32 %col0, %at0
  %gn0 = icmp slt i32 %gcol0, %n
  %lt0 = icmp slt i32 %at0, %live_rows
  %inok0 = and i1 %gn0, %lt0
  %ridx0 = select i1 %inok0, i32 %gcol0, i32 0
  %ridx64_0 = zext i32 %ridx0 to i64
  %rmap0 = getelementptr i32, ptr addrspace(1) %ril, i64 %ridx64_0
  %rsrc0 = load i32, ptr addrspace(1) %rmap0, align 4
  %rsrc_ok0 = icmp sge i32 %rsrc0, 0
  %alive0 = and i1 %inok0, %rsrc_ok0
  %tsafe0 = select i1 %alive0, i32 %rsrc0, i32 0
  %ts64_0 = zext i32 %tsafe0 to i64
  %boff0 = mul i64 %ts64_0, %brow
  %asub16_0 = shl i32 %asub0, 4
  %asub64_0 = zext i32 %asub16_0 to i64
  %aoff0 = add i64 %boff0, %asub64_0
  %aptr0 = getelementptr i8, ptr addrspace(1) %bl, i64 %aoff0
  %aplane0 = mul i32 %asub0, 129
  %aslot0 = add i32 %aplane0, %at0
  %aslotb0 = shl i32 %aslot0, 4
  %asptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %aslotb0
  %achk1 = add i32 %tid, 256
  %at1 = lshr i32 %achk1, 3
  %asub1 = and i32 %achk1, 7
  %gcol1 = add i32 %col0, %at1
  %gn1 = icmp slt i32 %gcol1, %n
  %lt1 = icmp slt i32 %at1, %live_rows
  %inok1 = and i1 %gn1, %lt1
  %ridx1 = select i1 %inok1, i32 %gcol1, i32 0
  %ridx64_1 = zext i32 %ridx1 to i64
  %rmap1 = getelementptr i32, ptr addrspace(1) %ril, i64 %ridx64_1
  %rsrc1 = load i32, ptr addrspace(1) %rmap1, align 4
  %rsrc_ok1 = icmp sge i32 %rsrc1, 0
  %alive1 = and i1 %inok1, %rsrc_ok1
  %tsafe1 = select i1 %alive1, i32 %rsrc1, i32 0
  %ts64_1 = zext i32 %tsafe1 to i64
  %boff1 = mul i64 %ts64_1, %brow
  %asub16_1 = shl i32 %asub1, 4
  %asub64_1 = zext i32 %asub16_1 to i64
  %aoff1 = add i64 %boff1, %asub64_1
  %aptr1 = getelementptr i8, ptr addrspace(1) %bl, i64 %aoff1
  %aplane1 = mul i32 %asub1, 129
  %aslot1 = add i32 %aplane1, %at1
  %aslotb1 = shl i32 %aslot1, 4
  %asptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %aslotb1
  %achk2 = add i32 %tid, 512
  %at2 = lshr i32 %achk2, 3
  %asub2 = and i32 %achk2, 7
  %gcol2 = add i32 %col0, %at2
  %gn2 = icmp slt i32 %gcol2, %n
  %lt2 = icmp slt i32 %at2, %live_rows
  %inok2 = and i1 %gn2, %lt2
  %ridx2 = select i1 %inok2, i32 %gcol2, i32 0
  %ridx64_2 = zext i32 %ridx2 to i64
  %rmap2 = getelementptr i32, ptr addrspace(1) %ril, i64 %ridx64_2
  %rsrc2 = load i32, ptr addrspace(1) %rmap2, align 4
  %rsrc_ok2 = icmp sge i32 %rsrc2, 0
  %alive2 = and i1 %inok2, %rsrc_ok2
  %tsafe2 = select i1 %alive2, i32 %rsrc2, i32 0
  %ts64_2 = zext i32 %tsafe2 to i64
  %boff2 = mul i64 %ts64_2, %brow
  %asub16_2 = shl i32 %asub2, 4
  %asub64_2 = zext i32 %asub16_2 to i64
  %aoff2 = add i64 %boff2, %asub64_2
  %aptr2 = getelementptr i8, ptr addrspace(1) %bl, i64 %aoff2
  %aplane2 = mul i32 %asub2, 129
  %aslot2 = add i32 %aplane2, %at2
  %aslotb2 = shl i32 %aslot2, 4
  %asptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %aslotb2
  %achk3 = add i32 %tid, 768
  %at3 = lshr i32 %achk3, 3
  %asub3 = and i32 %achk3, 7
  %gcol3 = add i32 %col0, %at3
  %gn3 = icmp slt i32 %gcol3, %n
  %lt3 = icmp slt i32 %at3, %live_rows
  %inok3 = and i1 %gn3, %lt3
  %ridx3 = select i1 %inok3, i32 %gcol3, i32 0
  %ridx64_3 = zext i32 %ridx3 to i64
  %rmap3 = getelementptr i32, ptr addrspace(1) %ril, i64 %ridx64_3
  %rsrc3 = load i32, ptr addrspace(1) %rmap3, align 4
  %rsrc_ok3 = icmp sge i32 %rsrc3, 0
  %alive3 = and i1 %inok3, %rsrc_ok3
  %tsafe3 = select i1 %alive3, i32 %rsrc3, i32 0
  %ts64_3 = zext i32 %tsafe3 to i64
  %boff3 = mul i64 %ts64_3, %brow
  %asub16_3 = shl i32 %asub3, 4
  %asub64_3 = zext i32 %asub16_3 to i64
  %aoff3 = add i64 %boff3, %asub64_3
  %aptr3 = getelementptr i8, ptr addrspace(1) %bl, i64 %aoff3
  %aplane3 = mul i32 %asub3, 129
  %aslot3 = add i32 %aplane3, %at3
  %aslotb3 = shl i32 %aslot3, 4
  %asptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %aslotb3
  br i1 %nq_ok, label %preload, label %epilogue
preload:
  %init_sb_off = mul i32 0, 176
  %init_sb64 = zext i32 %init_sb_off to i64
  %init_hptr = getelementptr i8, ptr addrspace(1) %wrow, i64 %init_sb64
  %init_hdr = load <4 x i32>, ptr addrspace(1) %init_hptr, align 16
  %init_qh_off = add i32 %f_c16, 16
  %init_qh64 = zext i32 %init_qh_off to i64
  %init_qh_coff = add i64 %init_sb64, %init_qh64
  %init_qhptr = getelementptr i8, ptr addrspace(1) %wrow, i64 %init_qh_coff
  %init_qh = load <4 x i32>, ptr addrspace(1) %init_qhptr, align 16
  %init_chk0 = add i32 %f_c, 3
  %init_cb0 = shl i32 %init_chk0, 4
  %init_cb64_0 = zext i32 %init_cb0 to i64
  %init_coff0 = add i64 %init_sb64, %init_cb64_0
  %init_cptr0 = getelementptr i8, ptr addrspace(1) %wrow, i64 %init_coff0
  %init_code0 = load <4 x i32>, ptr addrspace(1) %init_cptr0, align 16
  %init_chk1 = add i32 %f_c, 5
  %init_cb1 = shl i32 %init_chk1, 4
  %init_cb64_1 = zext i32 %init_cb1 to i64
  %init_coff1 = add i64 %init_sb64, %init_cb64_1
  %init_cptr1 = getelementptr i8, ptr addrspace(1) %wrow, i64 %init_coff1
  %init_code1 = load <4 x i32>, ptr addrspace(1) %init_cptr1, align 16
  %init_chk2 = add i32 %f_c, 7
  %init_cb2 = shl i32 %init_chk2, 4
  %init_cb64_2 = zext i32 %init_cb2 to i64
  %init_coff2 = add i64 %init_sb64, %init_cb64_2
  %init_cptr2 = getelementptr i8, ptr addrspace(1) %wrow, i64 %init_coff2
  %init_code2 = load <4 x i32>, ptr addrspace(1) %init_cptr2, align 16
  %init_chk3 = add i32 %f_c, 9
  %init_cb3 = shl i32 %init_chk3, 4
  %init_cb64_3 = zext i32 %init_cb3 to i64
  %init_coff3 = add i64 %init_sb64, %init_cb64_3
  %init_cptr3 = getelementptr i8, ptr addrspace(1) %wrow, i64 %init_coff3
  %init_code3 = load <4 x i32>, ptr addrspace(1) %init_cptr3, align 16
  %init_stb = mul i32 0, 128
  %init_st64 = zext i32 %init_stb to i64
  br i1 %alive0, label %init_a0_ld, label %init_a0_sk
init_a0_ld:
  %init_aptr0 = getelementptr i8, ptr addrspace(1) %aptr0, i64 %init_st64
  %init_ald0 = load <4 x i32>, ptr addrspace(1) %init_aptr0, align 16
  br label %init_a0_join
init_a0_sk:
  br label %init_a0_join
init_a0_join:
  %init_ad0 = phi <4 x i32> [ %init_ald0, %init_a0_ld ], [ zeroinitializer, %init_a0_sk ]
  br i1 %alive1, label %init_a1_ld, label %init_a1_sk
init_a1_ld:
  %init_aptr1 = getelementptr i8, ptr addrspace(1) %aptr1, i64 %init_st64
  %init_ald1 = load <4 x i32>, ptr addrspace(1) %init_aptr1, align 16
  br label %init_a1_join
init_a1_sk:
  br label %init_a1_join
init_a1_join:
  %init_ad1 = phi <4 x i32> [ %init_ald1, %init_a1_ld ], [ zeroinitializer, %init_a1_sk ]
  br i1 %alive2, label %init_a2_ld, label %init_a2_sk
init_a2_ld:
  %init_aptr2 = getelementptr i8, ptr addrspace(1) %aptr2, i64 %init_st64
  %init_ald2 = load <4 x i32>, ptr addrspace(1) %init_aptr2, align 16
  br label %init_a2_join
init_a2_sk:
  br label %init_a2_join
init_a2_join:
  %init_ad2 = phi <4 x i32> [ %init_ald2, %init_a2_ld ], [ zeroinitializer, %init_a2_sk ]
  br i1 %alive3, label %init_a3_ld, label %init_a3_sk
init_a3_ld:
  %init_aptr3 = getelementptr i8, ptr addrspace(1) %aptr3, i64 %init_st64
  %init_ald3 = load <4 x i32>, ptr addrspace(1) %init_aptr3, align 16
  br label %init_a3_join
init_a3_sk:
  br label %init_a3_join
init_a3_join:
  %init_ad3 = phi <4 x i32> [ %init_ald3, %init_a3_ld ], [ zeroinitializer, %init_a3_sk ]
  br label %init_done
init_done:
  br label %sb_loop
sb_loop:
  %sb = phi i32 [ 0, %init_done ], [ %sb1, %sb_latch ]
  %raw_hdr = phi <4 x i32> [ %init_hdr, %init_done ], [ %nx_hdr, %sb_latch ]
  %raw_qh = phi <4 x i32> [ %init_qh, %init_done ], [ %nx_qh, %sb_latch ]
  %raw_code0 = phi <4 x i32> [ %init_code0, %init_done ], [ %nx_code0, %sb_latch ]
  %raw_code1 = phi <4 x i32> [ %init_code1, %init_done ], [ %nx_code1, %sb_latch ]
  %raw_code2 = phi <4 x i32> [ %init_code2, %init_done ], [ %nx_code2, %sb_latch ]
  %raw_code3 = phi <4 x i32> [ %init_code3, %init_done ], [ %nx_code3, %sb_latch ]
  %adG0_0 = phi <4 x i32> [ %init_ad0, %init_done ], [ %nx_ad0, %sb_latch ]
  %adG0_1 = phi <4 x i32> [ %init_ad1, %init_done ], [ %nx_ad1, %sb_latch ]
  %adG0_2 = phi <4 x i32> [ %init_ad2, %init_done ], [ %nx_ad2, %sb_latch ]
  %adG0_3 = phi <4 x i32> [ %init_ad3, %init_done ], [ %nx_ad3, %sb_latch ]
  %acc_in_0 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_0, %sb_latch ]
  %acc_in_1 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_1, %sb_latch ]
  %acc_in_2 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_2, %sb_latch ]
  %acc_in_3 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_3, %sb_latch ]
  %acc_in_4 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_4, %sb_latch ]
  %acc_in_5 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_5, %sb_latch ]
  %acc_in_6 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_6, %sb_latch ]
  %acc_in_7 = phi <8 x float> [ zeroinitializer, %init_done ], [ %acc_final_7, %sb_latch ]
  %sb4 = shl i32 %sb, 2
  %g0_h0 = extractelement <4 x i32> %raw_hdr, i32 0
  %g0_h1 = extractelement <4 x i32> %raw_hdr, i32 1
  %g0_h2 = extractelement <4 x i32> %raw_hdr, i32 2
  %g0_h3 = extractelement <4 x i32> %raw_hdr, i32 3
  %g0_sb32 = add i32 %f_c, 0
  %g0_sb3 = and i32 %g0_sb32, 3
  %g0_sh = shl i32 %g0_sb3, 3
  %g0_scb = lshr i32 %g0_h1, %g0_sh
  %g0_mnb = lshr i32 %g0_h2, %g0_sh
  %g0_pk = lshr i32 %g0_h3, %g0_sh
  %g0_sclo = and i32 %g0_scb, 63
  %g0_mnlo = and i32 %g0_mnb, 63
  %g0_pklo = and i32 %g0_pk, 15
  %g0_sctop = and i32 %g0_scb, 192
  %g0_sctop2 = lshr i32 %g0_sctop, 2
  %g0_schi = or i32 %g0_pklo, %g0_sctop2
  %g0_pkhi4 = lshr i32 %g0_pk, 4
  %g0_pkhi = and i32 %g0_pkhi4, 15
  %g0_mntop = and i32 %g0_mnb, 192
  %g0_mntop2 = lshr i32 %g0_mntop, 2
  %g0_mnhi = or i32 %g0_pkhi, %g0_mntop2
  %g0_ishi = icmp uge i32 %g0_sb32, 4
  %g0_sci = select i1 %g0_ishi, i32 %g0_schi, i32 %g0_sclo
  %g0_mni = select i1 %g0_ishi, i32 %g0_mnhi, i32 %g0_mnlo
  %g0_d16 = trunc i32 %g0_h0 to i16
  %g0_dh = bitcast i16 %g0_d16 to half
  %g0_df = fpext half %g0_dh to float
  %g0_h0hi = lshr i32 %g0_h0, 16
  %g0_dm16 = trunc i32 %g0_h0hi to i16
  %g0_dmh = bitcast i16 %g0_dm16 to half
  %g0_dmf = fpext half %g0_dmh to float
  %g0_scf = uitofp i32 %g0_sci to float
  %g0_mnf = uitofp i32 %g0_mni to float
  %g0_scalef = fmul float %g0_df, %g0_scf
  %g0_offf = fmul float %g0_dmf, %g0_mnf
  %g0_negoff = fneg float %g0_offf
  %g0_scalelv = select i1 %r_live, float %g0_scalef, float 0.0
  %g0_biaslv = select i1 %r_live, float %g0_negoff, float 0.0
  %g0_sch = fptrunc float %g0_scalelv to half
  %g0_bh = fptrunc float %g0_biaslv to half
  %g0_v0 = insertelement <2 x half> poison, half %g0_sch, i32 0
  %g0_v1 = insertelement <2 x half> %g0_v0, half %g0_bh, i32 1
  %g0_scale = bitcast <2 x half> %g0_v1 to i32
  store <4 x i32> %adG0_0, ptr addrspace(3) %asptr0, align 16
  store <4 x i32> %adG0_1, ptr addrspace(3) %asptr1, align 16
  store <4 x i32> %adG0_2, ptr addrspace(3) %asptr2, align 16
  store <4 x i32> %adG0_3, ptr addrspace(3) %asptr3, align 16
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %stg0 = add i32 %sb4, 1
  %pf0_stb = mul i32 %stg0, 128
  %pf0_st64 = zext i32 %pf0_stb to i64
  br i1 %alive0, label %pf0_a0_ld, label %pf0_a0_sk
pf0_a0_ld:
  %pf0_aptr0 = getelementptr i8, ptr addrspace(1) %aptr0, i64 %pf0_st64
  %pf0_ald0 = load <4 x i32>, ptr addrspace(1) %pf0_aptr0, align 16
  br label %pf0_a0_join
pf0_a0_sk:
  br label %pf0_a0_join
pf0_a0_join:
  %pf0_ad0 = phi <4 x i32> [ %pf0_ald0, %pf0_a0_ld ], [ zeroinitializer, %pf0_a0_sk ]
  br i1 %alive1, label %pf0_a1_ld, label %pf0_a1_sk
pf0_a1_ld:
  %pf0_aptr1 = getelementptr i8, ptr addrspace(1) %aptr1, i64 %pf0_st64
  %pf0_ald1 = load <4 x i32>, ptr addrspace(1) %pf0_aptr1, align 16
  br label %pf0_a1_join
pf0_a1_sk:
  br label %pf0_a1_join
pf0_a1_join:
  %pf0_ad1 = phi <4 x i32> [ %pf0_ald1, %pf0_a1_ld ], [ zeroinitializer, %pf0_a1_sk ]
  br i1 %alive2, label %pf0_a2_ld, label %pf0_a2_sk
pf0_a2_ld:
  %pf0_aptr2 = getelementptr i8, ptr addrspace(1) %aptr2, i64 %pf0_st64
  %pf0_ald2 = load <4 x i32>, ptr addrspace(1) %pf0_aptr2, align 16
  br label %pf0_a2_join
pf0_a2_sk:
  br label %pf0_a2_join
pf0_a2_join:
  %pf0_ad2 = phi <4 x i32> [ %pf0_ald2, %pf0_a2_ld ], [ zeroinitializer, %pf0_a2_sk ]
  br i1 %alive3, label %pf0_a3_ld, label %pf0_a3_sk
pf0_a3_ld:
  %pf0_aptr3 = getelementptr i8, ptr addrspace(1) %aptr3, i64 %pf0_st64
  %pf0_ald3 = load <4 x i32>, ptr addrspace(1) %pf0_aptr3, align 16
  br label %pf0_a3_join
pf0_a3_sk:
  br label %pf0_a3_join
pf0_a3_join:
  %pf0_ad3 = phi <4 x i32> [ %pf0_ald3, %pf0_a3_ld ], [ zeroinitializer, %pf0_a3_sk ]
  br label %pf0_done
pf0_done:
  %g0_peer_scale = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0_scale, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0_qhw0 = extractelement <4 x i32> %raw_qh, i32 0
  %g0_qhw1 = extractelement <4 x i32> %raw_qh, i32 1
  %g0_qhw2 = extractelement <4 x i32> %raw_qh, i32 2
  %g0_qhw3 = extractelement <4 x i32> %raw_qh, i32 3
  %g0k0_eq = icmp eq i32 %f_c, 0
  %g0k0_sb = select i1 %g0k0_eq, i32 %g0_scale, i32 %g0_peer_scale
  %g0k0_sbh = bitcast i32 %g0k0_sb to <2 x half>
  %g0k0_s2 = shufflevector <2 x half> %g0k0_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g0k0_b2 = shufflevector <2 x half> %g0k0_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g0k0_w0 = extractelement <4 x i32> %raw_code0, i32 0
  %g0k0_n0 = and i32 %g0k0_w0, 252645135
  %g0k0_qhm0 = and i32 %g0_qhw0, 16843009
  %g0k0_qhsh0 = shl i32 %g0k0_qhm0, 4
  %g0k0_cw0 = or i32 %g0k0_n0, %g0k0_qhsh0
  %g0k0_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw0, i32 1684300900, i32 17104900)
  %g0k0_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw0, i32 1684300900, i32 50790918)
  %g0k0_p0h0 = bitcast i32 %g0k0_p0_0 to <2 x half>
  %g0k0_p1h0 = bitcast i32 %g0k0_p1_0 to <2 x half>
  %g0k0_q0_0 = fadd <2 x half> %g0k0_p0h0, %magic2
  %g0k0_q1_0 = fadd <2 x half> %g0k0_p1h0, %magic2
  %g0k0_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q0_0, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q1_0, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_u0_0 = bitcast <2 x half> %g0k0_h0_0 to i32
  %g0k0_u1_0 = bitcast <2 x half> %g0k0_h1_0 to i32
  %g0k0_a0_0 = insertelement <8 x i32> poison, i32 %g0k0_u0_0, i32 0
  %g0k0_a1_0 = insertelement <8 x i32> %g0k0_a0_0, i32 %g0k0_u1_0, i32 1
  %g0k0_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_p0s_0 = insertelement <8 x i32> poison, i32 %g0k0_pu0_0, i32 0
  %g0k0_p1s_0 = insertelement <8 x i32> %g0k0_p0s_0, i32 %g0k0_pu1_0, i32 1
  %g0k0_w1 = extractelement <4 x i32> %raw_code0, i32 1
  %g0k0_n1 = and i32 %g0k0_w1, 252645135
  %g0k0_qhm1 = and i32 %g0_qhw1, 16843009
  %g0k0_qhsh1 = shl i32 %g0k0_qhm1, 4
  %g0k0_cw1 = or i32 %g0k0_n1, %g0k0_qhsh1
  %g0k0_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw1, i32 1684300900, i32 17104900)
  %g0k0_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw1, i32 1684300900, i32 50790918)
  %g0k0_p0h1 = bitcast i32 %g0k0_p0_1 to <2 x half>
  %g0k0_p1h1 = bitcast i32 %g0k0_p1_1 to <2 x half>
  %g0k0_q0_1 = fadd <2 x half> %g0k0_p0h1, %magic2
  %g0k0_q1_1 = fadd <2 x half> %g0k0_p1h1, %magic2
  %g0k0_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q0_1, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q1_1, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_u0_1 = bitcast <2 x half> %g0k0_h0_1 to i32
  %g0k0_u1_1 = bitcast <2 x half> %g0k0_h1_1 to i32
  %g0k0_a0_1 = insertelement <8 x i32> %g0k0_a1_0, i32 %g0k0_u0_1, i32 2
  %g0k0_a1_1 = insertelement <8 x i32> %g0k0_a0_1, i32 %g0k0_u1_1, i32 3
  %g0k0_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_p0s_1 = insertelement <8 x i32> %g0k0_p1s_0, i32 %g0k0_pu0_1, i32 2
  %g0k0_p1s_1 = insertelement <8 x i32> %g0k0_p0s_1, i32 %g0k0_pu1_1, i32 3
  %g0k0_w2 = extractelement <4 x i32> %raw_code0, i32 2
  %g0k0_n2 = and i32 %g0k0_w2, 252645135
  %g0k0_qhm2 = and i32 %g0_qhw2, 16843009
  %g0k0_qhsh2 = shl i32 %g0k0_qhm2, 4
  %g0k0_cw2 = or i32 %g0k0_n2, %g0k0_qhsh2
  %g0k0_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw2, i32 1684300900, i32 17104900)
  %g0k0_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw2, i32 1684300900, i32 50790918)
  %g0k0_p0h2 = bitcast i32 %g0k0_p0_2 to <2 x half>
  %g0k0_p1h2 = bitcast i32 %g0k0_p1_2 to <2 x half>
  %g0k0_q0_2 = fadd <2 x half> %g0k0_p0h2, %magic2
  %g0k0_q1_2 = fadd <2 x half> %g0k0_p1h2, %magic2
  %g0k0_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q0_2, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q1_2, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_u0_2 = bitcast <2 x half> %g0k0_h0_2 to i32
  %g0k0_u1_2 = bitcast <2 x half> %g0k0_h1_2 to i32
  %g0k0_a0_2 = insertelement <8 x i32> %g0k0_a1_1, i32 %g0k0_u0_2, i32 4
  %g0k0_a1_2 = insertelement <8 x i32> %g0k0_a0_2, i32 %g0k0_u1_2, i32 5
  %g0k0_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_p0s_2 = insertelement <8 x i32> %g0k0_p1s_1, i32 %g0k0_pu0_2, i32 4
  %g0k0_p1s_2 = insertelement <8 x i32> %g0k0_p0s_2, i32 %g0k0_pu1_2, i32 5
  %g0k0_w3 = extractelement <4 x i32> %raw_code0, i32 3
  %g0k0_n3 = and i32 %g0k0_w3, 252645135
  %g0k0_qhm3 = and i32 %g0_qhw3, 16843009
  %g0k0_qhsh3 = shl i32 %g0k0_qhm3, 4
  %g0k0_cw3 = or i32 %g0k0_n3, %g0k0_qhsh3
  %g0k0_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw3, i32 1684300900, i32 17104900)
  %g0k0_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g0k0_cw3, i32 1684300900, i32 50790918)
  %g0k0_p0h3 = bitcast i32 %g0k0_p0_3 to <2 x half>
  %g0k0_p1h3 = bitcast i32 %g0k0_p1_3 to <2 x half>
  %g0k0_q0_3 = fadd <2 x half> %g0k0_p0h3, %magic2
  %g0k0_q1_3 = fadd <2 x half> %g0k0_p1h3, %magic2
  %g0k0_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q0_3, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k0_q1_3, <2 x half> %g0k0_s2, <2 x half> %g0k0_b2)
  %g0k0_u0_3 = bitcast <2 x half> %g0k0_h0_3 to i32
  %g0k0_u1_3 = bitcast <2 x half> %g0k0_h1_3 to i32
  %g0k0_a0_3 = insertelement <8 x i32> %g0k0_a1_2, i32 %g0k0_u0_3, i32 6
  %g0k0_a1_3 = insertelement <8 x i32> %g0k0_a0_3, i32 %g0k0_u1_3, i32 7
  %g0k0_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k0_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k0_p0s_3 = insertelement <8 x i32> %g0k0_p1s_2, i32 %g0k0_pu0_3, i32 6
  %g0k0_p1s_3 = insertelement <8 x i32> %g0k0_p0s_3, i32 %g0k0_pu1_3, i32 7
  %g0k0_alo = bitcast <8 x i32> %g0k0_a1_3 to <16 x half>
  %g0k0_ahi = bitcast <8 x i32> %g0k0_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g0k0j0_act, label %g0k0j0_skip
g0k0j0_act:
  %g0k0j0_idx0 = add i32 %sub_lane, 0
  %g0k0j0_b0 = shl i32 %g0k0j0_idx0, 4
  %g0k0j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j0_b0
  %g0k0j0_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j0_p0, align 16
  %g0k0j0_idx1 = add i32 %sub_lane, 129
  %g0k0j0_b1 = shl i32 %g0k0j0_idx1, 4
  %g0k0j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j0_b1
  %g0k0j0_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j0_p1, align 16
  %g0k0j0_idx2 = add i32 %sub_lane, 258
  %g0k0j0_b2 = shl i32 %g0k0j0_idx2, 4
  %g0k0j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j0_b2
  %g0k0j0_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j0_p2, align 16
  %g0k0j0_idx3 = add i32 %sub_lane, 387
  %g0k0j0_b3 = shl i32 %g0k0j0_idx3, 4
  %g0k0j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j0_b3
  %g0k0j0_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j0_p3, align 16
  %g0k0j0_lo8 = shufflevector <4 x i32> %g0k0j0_v0, <4 x i32> %g0k0j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j0_hi8 = shufflevector <4 x i32> %g0k0j0_v2, <4 x i32> %g0k0j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j0_blo = bitcast <8 x i32> %g0k0j0_lo8 to <16 x half>
  %g0k0j0_bhi = bitcast <8 x i32> %g0k0j0_hi8 to <16 x half>
  %g0k0j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j0_blo, <8 x float> %acc_in_0)
  %g0k0j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j0_bhi, <8 x float> %g0k0j0_w0)
  br label %g0k0j0_join
g0k0j0_skip:
  br label %g0k0j0_join
g0k0j0_join:
  %g0k0j0_res = phi <8 x float> [ %g0k0j0_w1, %g0k0j0_act ], [ %acc_in_0, %g0k0j0_skip ]
  br i1 %jlgt1, label %g0k0j1_act, label %g0k0j1_skip
g0k0j1_act:
  %g0k0j1_idx0 = add i32 %sub_lane, 16
  %g0k0j1_b0 = shl i32 %g0k0j1_idx0, 4
  %g0k0j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j1_b0
  %g0k0j1_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j1_p0, align 16
  %g0k0j1_idx1 = add i32 %sub_lane, 145
  %g0k0j1_b1 = shl i32 %g0k0j1_idx1, 4
  %g0k0j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j1_b1
  %g0k0j1_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j1_p1, align 16
  %g0k0j1_idx2 = add i32 %sub_lane, 274
  %g0k0j1_b2 = shl i32 %g0k0j1_idx2, 4
  %g0k0j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j1_b2
  %g0k0j1_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j1_p2, align 16
  %g0k0j1_idx3 = add i32 %sub_lane, 403
  %g0k0j1_b3 = shl i32 %g0k0j1_idx3, 4
  %g0k0j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j1_b3
  %g0k0j1_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j1_p3, align 16
  %g0k0j1_lo8 = shufflevector <4 x i32> %g0k0j1_v0, <4 x i32> %g0k0j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j1_hi8 = shufflevector <4 x i32> %g0k0j1_v2, <4 x i32> %g0k0j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j1_blo = bitcast <8 x i32> %g0k0j1_lo8 to <16 x half>
  %g0k0j1_bhi = bitcast <8 x i32> %g0k0j1_hi8 to <16 x half>
  %g0k0j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j1_blo, <8 x float> %acc_in_1)
  %g0k0j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j1_bhi, <8 x float> %g0k0j1_w0)
  br label %g0k0j1_join
g0k0j1_skip:
  br label %g0k0j1_join
g0k0j1_join:
  %g0k0j1_res = phi <8 x float> [ %g0k0j1_w1, %g0k0j1_act ], [ %acc_in_1, %g0k0j1_skip ]
  br i1 %jlgt2, label %g0k0j2_act, label %g0k0j2_skip
g0k0j2_act:
  %g0k0j2_idx0 = add i32 %sub_lane, 32
  %g0k0j2_b0 = shl i32 %g0k0j2_idx0, 4
  %g0k0j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j2_b0
  %g0k0j2_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j2_p0, align 16
  %g0k0j2_idx1 = add i32 %sub_lane, 161
  %g0k0j2_b1 = shl i32 %g0k0j2_idx1, 4
  %g0k0j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j2_b1
  %g0k0j2_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j2_p1, align 16
  %g0k0j2_idx2 = add i32 %sub_lane, 290
  %g0k0j2_b2 = shl i32 %g0k0j2_idx2, 4
  %g0k0j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j2_b2
  %g0k0j2_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j2_p2, align 16
  %g0k0j2_idx3 = add i32 %sub_lane, 419
  %g0k0j2_b3 = shl i32 %g0k0j2_idx3, 4
  %g0k0j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j2_b3
  %g0k0j2_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j2_p3, align 16
  %g0k0j2_lo8 = shufflevector <4 x i32> %g0k0j2_v0, <4 x i32> %g0k0j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j2_hi8 = shufflevector <4 x i32> %g0k0j2_v2, <4 x i32> %g0k0j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j2_blo = bitcast <8 x i32> %g0k0j2_lo8 to <16 x half>
  %g0k0j2_bhi = bitcast <8 x i32> %g0k0j2_hi8 to <16 x half>
  %g0k0j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j2_blo, <8 x float> %acc_in_2)
  %g0k0j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j2_bhi, <8 x float> %g0k0j2_w0)
  br label %g0k0j2_join
g0k0j2_skip:
  br label %g0k0j2_join
g0k0j2_join:
  %g0k0j2_res = phi <8 x float> [ %g0k0j2_w1, %g0k0j2_act ], [ %acc_in_2, %g0k0j2_skip ]
  br i1 %jlgt3, label %g0k0j3_act, label %g0k0j3_skip
g0k0j3_act:
  %g0k0j3_idx0 = add i32 %sub_lane, 48
  %g0k0j3_b0 = shl i32 %g0k0j3_idx0, 4
  %g0k0j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j3_b0
  %g0k0j3_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j3_p0, align 16
  %g0k0j3_idx1 = add i32 %sub_lane, 177
  %g0k0j3_b1 = shl i32 %g0k0j3_idx1, 4
  %g0k0j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j3_b1
  %g0k0j3_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j3_p1, align 16
  %g0k0j3_idx2 = add i32 %sub_lane, 306
  %g0k0j3_b2 = shl i32 %g0k0j3_idx2, 4
  %g0k0j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j3_b2
  %g0k0j3_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j3_p2, align 16
  %g0k0j3_idx3 = add i32 %sub_lane, 435
  %g0k0j3_b3 = shl i32 %g0k0j3_idx3, 4
  %g0k0j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j3_b3
  %g0k0j3_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j3_p3, align 16
  %g0k0j3_lo8 = shufflevector <4 x i32> %g0k0j3_v0, <4 x i32> %g0k0j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j3_hi8 = shufflevector <4 x i32> %g0k0j3_v2, <4 x i32> %g0k0j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j3_blo = bitcast <8 x i32> %g0k0j3_lo8 to <16 x half>
  %g0k0j3_bhi = bitcast <8 x i32> %g0k0j3_hi8 to <16 x half>
  %g0k0j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j3_blo, <8 x float> %acc_in_3)
  %g0k0j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j3_bhi, <8 x float> %g0k0j3_w0)
  br label %g0k0j3_join
g0k0j3_skip:
  br label %g0k0j3_join
g0k0j3_join:
  %g0k0j3_res = phi <8 x float> [ %g0k0j3_w1, %g0k0j3_act ], [ %acc_in_3, %g0k0j3_skip ]
  br i1 %jlgt4, label %g0k0j4_act, label %g0k0j4_skip
g0k0j4_act:
  %g0k0j4_idx0 = add i32 %sub_lane, 64
  %g0k0j4_b0 = shl i32 %g0k0j4_idx0, 4
  %g0k0j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j4_b0
  %g0k0j4_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j4_p0, align 16
  %g0k0j4_idx1 = add i32 %sub_lane, 193
  %g0k0j4_b1 = shl i32 %g0k0j4_idx1, 4
  %g0k0j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j4_b1
  %g0k0j4_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j4_p1, align 16
  %g0k0j4_idx2 = add i32 %sub_lane, 322
  %g0k0j4_b2 = shl i32 %g0k0j4_idx2, 4
  %g0k0j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j4_b2
  %g0k0j4_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j4_p2, align 16
  %g0k0j4_idx3 = add i32 %sub_lane, 451
  %g0k0j4_b3 = shl i32 %g0k0j4_idx3, 4
  %g0k0j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j4_b3
  %g0k0j4_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j4_p3, align 16
  %g0k0j4_lo8 = shufflevector <4 x i32> %g0k0j4_v0, <4 x i32> %g0k0j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j4_hi8 = shufflevector <4 x i32> %g0k0j4_v2, <4 x i32> %g0k0j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j4_blo = bitcast <8 x i32> %g0k0j4_lo8 to <16 x half>
  %g0k0j4_bhi = bitcast <8 x i32> %g0k0j4_hi8 to <16 x half>
  %g0k0j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j4_blo, <8 x float> %acc_in_4)
  %g0k0j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j4_bhi, <8 x float> %g0k0j4_w0)
  br label %g0k0j4_join
g0k0j4_skip:
  br label %g0k0j4_join
g0k0j4_join:
  %g0k0j4_res = phi <8 x float> [ %g0k0j4_w1, %g0k0j4_act ], [ %acc_in_4, %g0k0j4_skip ]
  br i1 %jlgt5, label %g0k0j5_act, label %g0k0j5_skip
g0k0j5_act:
  %g0k0j5_idx0 = add i32 %sub_lane, 80
  %g0k0j5_b0 = shl i32 %g0k0j5_idx0, 4
  %g0k0j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j5_b0
  %g0k0j5_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j5_p0, align 16
  %g0k0j5_idx1 = add i32 %sub_lane, 209
  %g0k0j5_b1 = shl i32 %g0k0j5_idx1, 4
  %g0k0j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j5_b1
  %g0k0j5_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j5_p1, align 16
  %g0k0j5_idx2 = add i32 %sub_lane, 338
  %g0k0j5_b2 = shl i32 %g0k0j5_idx2, 4
  %g0k0j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j5_b2
  %g0k0j5_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j5_p2, align 16
  %g0k0j5_idx3 = add i32 %sub_lane, 467
  %g0k0j5_b3 = shl i32 %g0k0j5_idx3, 4
  %g0k0j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j5_b3
  %g0k0j5_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j5_p3, align 16
  %g0k0j5_lo8 = shufflevector <4 x i32> %g0k0j5_v0, <4 x i32> %g0k0j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j5_hi8 = shufflevector <4 x i32> %g0k0j5_v2, <4 x i32> %g0k0j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j5_blo = bitcast <8 x i32> %g0k0j5_lo8 to <16 x half>
  %g0k0j5_bhi = bitcast <8 x i32> %g0k0j5_hi8 to <16 x half>
  %g0k0j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j5_blo, <8 x float> %acc_in_5)
  %g0k0j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j5_bhi, <8 x float> %g0k0j5_w0)
  br label %g0k0j5_join
g0k0j5_skip:
  br label %g0k0j5_join
g0k0j5_join:
  %g0k0j5_res = phi <8 x float> [ %g0k0j5_w1, %g0k0j5_act ], [ %acc_in_5, %g0k0j5_skip ]
  br i1 %jlgt6, label %g0k0j6_act, label %g0k0j6_skip
g0k0j6_act:
  %g0k0j6_idx0 = add i32 %sub_lane, 96
  %g0k0j6_b0 = shl i32 %g0k0j6_idx0, 4
  %g0k0j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j6_b0
  %g0k0j6_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j6_p0, align 16
  %g0k0j6_idx1 = add i32 %sub_lane, 225
  %g0k0j6_b1 = shl i32 %g0k0j6_idx1, 4
  %g0k0j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j6_b1
  %g0k0j6_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j6_p1, align 16
  %g0k0j6_idx2 = add i32 %sub_lane, 354
  %g0k0j6_b2 = shl i32 %g0k0j6_idx2, 4
  %g0k0j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j6_b2
  %g0k0j6_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j6_p2, align 16
  %g0k0j6_idx3 = add i32 %sub_lane, 483
  %g0k0j6_b3 = shl i32 %g0k0j6_idx3, 4
  %g0k0j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j6_b3
  %g0k0j6_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j6_p3, align 16
  %g0k0j6_lo8 = shufflevector <4 x i32> %g0k0j6_v0, <4 x i32> %g0k0j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j6_hi8 = shufflevector <4 x i32> %g0k0j6_v2, <4 x i32> %g0k0j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j6_blo = bitcast <8 x i32> %g0k0j6_lo8 to <16 x half>
  %g0k0j6_bhi = bitcast <8 x i32> %g0k0j6_hi8 to <16 x half>
  %g0k0j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j6_blo, <8 x float> %acc_in_6)
  %g0k0j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j6_bhi, <8 x float> %g0k0j6_w0)
  br label %g0k0j6_join
g0k0j6_skip:
  br label %g0k0j6_join
g0k0j6_join:
  %g0k0j6_res = phi <8 x float> [ %g0k0j6_w1, %g0k0j6_act ], [ %acc_in_6, %g0k0j6_skip ]
  br i1 %jlgt7, label %g0k0j7_act, label %g0k0j7_skip
g0k0j7_act:
  %g0k0j7_idx0 = add i32 %sub_lane, 112
  %g0k0j7_b0 = shl i32 %g0k0j7_idx0, 4
  %g0k0j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j7_b0
  %g0k0j7_v0 = load <4 x i32>, ptr addrspace(3) %g0k0j7_p0, align 16
  %g0k0j7_idx1 = add i32 %sub_lane, 241
  %g0k0j7_b1 = shl i32 %g0k0j7_idx1, 4
  %g0k0j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j7_b1
  %g0k0j7_v1 = load <4 x i32>, ptr addrspace(3) %g0k0j7_p1, align 16
  %g0k0j7_idx2 = add i32 %sub_lane, 370
  %g0k0j7_b2 = shl i32 %g0k0j7_idx2, 4
  %g0k0j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j7_b2
  %g0k0j7_v2 = load <4 x i32>, ptr addrspace(3) %g0k0j7_p2, align 16
  %g0k0j7_idx3 = add i32 %sub_lane, 499
  %g0k0j7_b3 = shl i32 %g0k0j7_idx3, 4
  %g0k0j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k0j7_b3
  %g0k0j7_v3 = load <4 x i32>, ptr addrspace(3) %g0k0j7_p3, align 16
  %g0k0j7_lo8 = shufflevector <4 x i32> %g0k0j7_v0, <4 x i32> %g0k0j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j7_hi8 = shufflevector <4 x i32> %g0k0j7_v2, <4 x i32> %g0k0j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k0j7_blo = bitcast <8 x i32> %g0k0j7_lo8 to <16 x half>
  %g0k0j7_bhi = bitcast <8 x i32> %g0k0j7_hi8 to <16 x half>
  %g0k0j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_alo, <16 x half> %g0k0j7_blo, <8 x float> %acc_in_7)
  %g0k0j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k0_ahi, <16 x half> %g0k0j7_bhi, <8 x float> %g0k0j7_w0)
  br label %g0k0j7_join
g0k0j7_skip:
  br label %g0k0j7_join
g0k0j7_join:
  %g0k0j7_res = phi <8 x float> [ %g0k0j7_w1, %g0k0j7_act ], [ %acc_in_7, %g0k0j7_skip ]
  %g0k1_eq = icmp eq i32 %f_c, 1
  %g0k1_sb = select i1 %g0k1_eq, i32 %g0_scale, i32 %g0_peer_scale
  %g0k1_sbh = bitcast i32 %g0k1_sb to <2 x half>
  %g0k1_s2 = shufflevector <2 x half> %g0k1_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g0k1_b2 = shufflevector <2 x half> %g0k1_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g0k1_w0 = extractelement <4 x i32> %raw_code0, i32 0
  %g0k1_ws0 = lshr i32 %g0k1_w0, 4
  %g0k1_n0 = and i32 %g0k1_ws0, 252645135
  %g0k1_qhs0 = lshr i32 %g0_qhw0, 1
  %g0k1_qhm0 = and i32 %g0k1_qhs0, 16843009
  %g0k1_qhsh0 = shl i32 %g0k1_qhm0, 4
  %g0k1_cw0 = or i32 %g0k1_n0, %g0k1_qhsh0
  %g0k1_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw0, i32 1684300900, i32 17104900)
  %g0k1_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw0, i32 1684300900, i32 50790918)
  %g0k1_p0h0 = bitcast i32 %g0k1_p0_0 to <2 x half>
  %g0k1_p1h0 = bitcast i32 %g0k1_p1_0 to <2 x half>
  %g0k1_q0_0 = fadd <2 x half> %g0k1_p0h0, %magic2
  %g0k1_q1_0 = fadd <2 x half> %g0k1_p1h0, %magic2
  %g0k1_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q0_0, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q1_0, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_u0_0 = bitcast <2 x half> %g0k1_h0_0 to i32
  %g0k1_u1_0 = bitcast <2 x half> %g0k1_h1_0 to i32
  %g0k1_a0_0 = insertelement <8 x i32> poison, i32 %g0k1_u0_0, i32 0
  %g0k1_a1_0 = insertelement <8 x i32> %g0k1_a0_0, i32 %g0k1_u1_0, i32 1
  %g0k1_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_p0s_0 = insertelement <8 x i32> poison, i32 %g0k1_pu0_0, i32 0
  %g0k1_p1s_0 = insertelement <8 x i32> %g0k1_p0s_0, i32 %g0k1_pu1_0, i32 1
  %g0k1_w1 = extractelement <4 x i32> %raw_code0, i32 1
  %g0k1_ws1 = lshr i32 %g0k1_w1, 4
  %g0k1_n1 = and i32 %g0k1_ws1, 252645135
  %g0k1_qhs1 = lshr i32 %g0_qhw1, 1
  %g0k1_qhm1 = and i32 %g0k1_qhs1, 16843009
  %g0k1_qhsh1 = shl i32 %g0k1_qhm1, 4
  %g0k1_cw1 = or i32 %g0k1_n1, %g0k1_qhsh1
  %g0k1_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw1, i32 1684300900, i32 17104900)
  %g0k1_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw1, i32 1684300900, i32 50790918)
  %g0k1_p0h1 = bitcast i32 %g0k1_p0_1 to <2 x half>
  %g0k1_p1h1 = bitcast i32 %g0k1_p1_1 to <2 x half>
  %g0k1_q0_1 = fadd <2 x half> %g0k1_p0h1, %magic2
  %g0k1_q1_1 = fadd <2 x half> %g0k1_p1h1, %magic2
  %g0k1_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q0_1, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q1_1, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_u0_1 = bitcast <2 x half> %g0k1_h0_1 to i32
  %g0k1_u1_1 = bitcast <2 x half> %g0k1_h1_1 to i32
  %g0k1_a0_1 = insertelement <8 x i32> %g0k1_a1_0, i32 %g0k1_u0_1, i32 2
  %g0k1_a1_1 = insertelement <8 x i32> %g0k1_a0_1, i32 %g0k1_u1_1, i32 3
  %g0k1_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_p0s_1 = insertelement <8 x i32> %g0k1_p1s_0, i32 %g0k1_pu0_1, i32 2
  %g0k1_p1s_1 = insertelement <8 x i32> %g0k1_p0s_1, i32 %g0k1_pu1_1, i32 3
  %g0k1_w2 = extractelement <4 x i32> %raw_code0, i32 2
  %g0k1_ws2 = lshr i32 %g0k1_w2, 4
  %g0k1_n2 = and i32 %g0k1_ws2, 252645135
  %g0k1_qhs2 = lshr i32 %g0_qhw2, 1
  %g0k1_qhm2 = and i32 %g0k1_qhs2, 16843009
  %g0k1_qhsh2 = shl i32 %g0k1_qhm2, 4
  %g0k1_cw2 = or i32 %g0k1_n2, %g0k1_qhsh2
  %g0k1_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw2, i32 1684300900, i32 17104900)
  %g0k1_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw2, i32 1684300900, i32 50790918)
  %g0k1_p0h2 = bitcast i32 %g0k1_p0_2 to <2 x half>
  %g0k1_p1h2 = bitcast i32 %g0k1_p1_2 to <2 x half>
  %g0k1_q0_2 = fadd <2 x half> %g0k1_p0h2, %magic2
  %g0k1_q1_2 = fadd <2 x half> %g0k1_p1h2, %magic2
  %g0k1_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q0_2, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q1_2, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_u0_2 = bitcast <2 x half> %g0k1_h0_2 to i32
  %g0k1_u1_2 = bitcast <2 x half> %g0k1_h1_2 to i32
  %g0k1_a0_2 = insertelement <8 x i32> %g0k1_a1_1, i32 %g0k1_u0_2, i32 4
  %g0k1_a1_2 = insertelement <8 x i32> %g0k1_a0_2, i32 %g0k1_u1_2, i32 5
  %g0k1_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_p0s_2 = insertelement <8 x i32> %g0k1_p1s_1, i32 %g0k1_pu0_2, i32 4
  %g0k1_p1s_2 = insertelement <8 x i32> %g0k1_p0s_2, i32 %g0k1_pu1_2, i32 5
  %g0k1_w3 = extractelement <4 x i32> %raw_code0, i32 3
  %g0k1_ws3 = lshr i32 %g0k1_w3, 4
  %g0k1_n3 = and i32 %g0k1_ws3, 252645135
  %g0k1_qhs3 = lshr i32 %g0_qhw3, 1
  %g0k1_qhm3 = and i32 %g0k1_qhs3, 16843009
  %g0k1_qhsh3 = shl i32 %g0k1_qhm3, 4
  %g0k1_cw3 = or i32 %g0k1_n3, %g0k1_qhsh3
  %g0k1_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw3, i32 1684300900, i32 17104900)
  %g0k1_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g0k1_cw3, i32 1684300900, i32 50790918)
  %g0k1_p0h3 = bitcast i32 %g0k1_p0_3 to <2 x half>
  %g0k1_p1h3 = bitcast i32 %g0k1_p1_3 to <2 x half>
  %g0k1_q0_3 = fadd <2 x half> %g0k1_p0h3, %magic2
  %g0k1_q1_3 = fadd <2 x half> %g0k1_p1h3, %magic2
  %g0k1_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q0_3, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g0k1_q1_3, <2 x half> %g0k1_s2, <2 x half> %g0k1_b2)
  %g0k1_u0_3 = bitcast <2 x half> %g0k1_h0_3 to i32
  %g0k1_u1_3 = bitcast <2 x half> %g0k1_h1_3 to i32
  %g0k1_a0_3 = insertelement <8 x i32> %g0k1_a1_2, i32 %g0k1_u0_3, i32 6
  %g0k1_a1_3 = insertelement <8 x i32> %g0k1_a0_3, i32 %g0k1_u1_3, i32 7
  %g0k1_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g0k1_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g0k1_p0s_3 = insertelement <8 x i32> %g0k1_p1s_2, i32 %g0k1_pu0_3, i32 6
  %g0k1_p1s_3 = insertelement <8 x i32> %g0k1_p0s_3, i32 %g0k1_pu1_3, i32 7
  %g0k1_alo = bitcast <8 x i32> %g0k1_a1_3 to <16 x half>
  %g0k1_ahi = bitcast <8 x i32> %g0k1_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g0k1j0_act, label %g0k1j0_skip
g0k1j0_act:
  %g0k1j0_idx0 = add i32 %sub_lane, 516
  %g0k1j0_b0 = shl i32 %g0k1j0_idx0, 4
  %g0k1j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j0_b0
  %g0k1j0_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j0_p0, align 16
  %g0k1j0_idx1 = add i32 %sub_lane, 645
  %g0k1j0_b1 = shl i32 %g0k1j0_idx1, 4
  %g0k1j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j0_b1
  %g0k1j0_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j0_p1, align 16
  %g0k1j0_idx2 = add i32 %sub_lane, 774
  %g0k1j0_b2 = shl i32 %g0k1j0_idx2, 4
  %g0k1j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j0_b2
  %g0k1j0_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j0_p2, align 16
  %g0k1j0_idx3 = add i32 %sub_lane, 903
  %g0k1j0_b3 = shl i32 %g0k1j0_idx3, 4
  %g0k1j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j0_b3
  %g0k1j0_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j0_p3, align 16
  %g0k1j0_lo8 = shufflevector <4 x i32> %g0k1j0_v0, <4 x i32> %g0k1j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j0_hi8 = shufflevector <4 x i32> %g0k1j0_v2, <4 x i32> %g0k1j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j0_blo = bitcast <8 x i32> %g0k1j0_lo8 to <16 x half>
  %g0k1j0_bhi = bitcast <8 x i32> %g0k1j0_hi8 to <16 x half>
  %g0k1j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j0_blo, <8 x float> %g0k0j0_res)
  %g0k1j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j0_bhi, <8 x float> %g0k1j0_w0)
  br label %g0k1j0_join
g0k1j0_skip:
  br label %g0k1j0_join
g0k1j0_join:
  %g0k1j0_res = phi <8 x float> [ %g0k1j0_w1, %g0k1j0_act ], [ %g0k0j0_res, %g0k1j0_skip ]
  br i1 %jlgt1, label %g0k1j1_act, label %g0k1j1_skip
g0k1j1_act:
  %g0k1j1_idx0 = add i32 %sub_lane, 532
  %g0k1j1_b0 = shl i32 %g0k1j1_idx0, 4
  %g0k1j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j1_b0
  %g0k1j1_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j1_p0, align 16
  %g0k1j1_idx1 = add i32 %sub_lane, 661
  %g0k1j1_b1 = shl i32 %g0k1j1_idx1, 4
  %g0k1j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j1_b1
  %g0k1j1_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j1_p1, align 16
  %g0k1j1_idx2 = add i32 %sub_lane, 790
  %g0k1j1_b2 = shl i32 %g0k1j1_idx2, 4
  %g0k1j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j1_b2
  %g0k1j1_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j1_p2, align 16
  %g0k1j1_idx3 = add i32 %sub_lane, 919
  %g0k1j1_b3 = shl i32 %g0k1j1_idx3, 4
  %g0k1j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j1_b3
  %g0k1j1_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j1_p3, align 16
  %g0k1j1_lo8 = shufflevector <4 x i32> %g0k1j1_v0, <4 x i32> %g0k1j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j1_hi8 = shufflevector <4 x i32> %g0k1j1_v2, <4 x i32> %g0k1j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j1_blo = bitcast <8 x i32> %g0k1j1_lo8 to <16 x half>
  %g0k1j1_bhi = bitcast <8 x i32> %g0k1j1_hi8 to <16 x half>
  %g0k1j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j1_blo, <8 x float> %g0k0j1_res)
  %g0k1j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j1_bhi, <8 x float> %g0k1j1_w0)
  br label %g0k1j1_join
g0k1j1_skip:
  br label %g0k1j1_join
g0k1j1_join:
  %g0k1j1_res = phi <8 x float> [ %g0k1j1_w1, %g0k1j1_act ], [ %g0k0j1_res, %g0k1j1_skip ]
  br i1 %jlgt2, label %g0k1j2_act, label %g0k1j2_skip
g0k1j2_act:
  %g0k1j2_idx0 = add i32 %sub_lane, 548
  %g0k1j2_b0 = shl i32 %g0k1j2_idx0, 4
  %g0k1j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j2_b0
  %g0k1j2_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j2_p0, align 16
  %g0k1j2_idx1 = add i32 %sub_lane, 677
  %g0k1j2_b1 = shl i32 %g0k1j2_idx1, 4
  %g0k1j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j2_b1
  %g0k1j2_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j2_p1, align 16
  %g0k1j2_idx2 = add i32 %sub_lane, 806
  %g0k1j2_b2 = shl i32 %g0k1j2_idx2, 4
  %g0k1j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j2_b2
  %g0k1j2_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j2_p2, align 16
  %g0k1j2_idx3 = add i32 %sub_lane, 935
  %g0k1j2_b3 = shl i32 %g0k1j2_idx3, 4
  %g0k1j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j2_b3
  %g0k1j2_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j2_p3, align 16
  %g0k1j2_lo8 = shufflevector <4 x i32> %g0k1j2_v0, <4 x i32> %g0k1j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j2_hi8 = shufflevector <4 x i32> %g0k1j2_v2, <4 x i32> %g0k1j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j2_blo = bitcast <8 x i32> %g0k1j2_lo8 to <16 x half>
  %g0k1j2_bhi = bitcast <8 x i32> %g0k1j2_hi8 to <16 x half>
  %g0k1j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j2_blo, <8 x float> %g0k0j2_res)
  %g0k1j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j2_bhi, <8 x float> %g0k1j2_w0)
  br label %g0k1j2_join
g0k1j2_skip:
  br label %g0k1j2_join
g0k1j2_join:
  %g0k1j2_res = phi <8 x float> [ %g0k1j2_w1, %g0k1j2_act ], [ %g0k0j2_res, %g0k1j2_skip ]
  br i1 %jlgt3, label %g0k1j3_act, label %g0k1j3_skip
g0k1j3_act:
  %g0k1j3_idx0 = add i32 %sub_lane, 564
  %g0k1j3_b0 = shl i32 %g0k1j3_idx0, 4
  %g0k1j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j3_b0
  %g0k1j3_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j3_p0, align 16
  %g0k1j3_idx1 = add i32 %sub_lane, 693
  %g0k1j3_b1 = shl i32 %g0k1j3_idx1, 4
  %g0k1j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j3_b1
  %g0k1j3_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j3_p1, align 16
  %g0k1j3_idx2 = add i32 %sub_lane, 822
  %g0k1j3_b2 = shl i32 %g0k1j3_idx2, 4
  %g0k1j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j3_b2
  %g0k1j3_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j3_p2, align 16
  %g0k1j3_idx3 = add i32 %sub_lane, 951
  %g0k1j3_b3 = shl i32 %g0k1j3_idx3, 4
  %g0k1j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j3_b3
  %g0k1j3_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j3_p3, align 16
  %g0k1j3_lo8 = shufflevector <4 x i32> %g0k1j3_v0, <4 x i32> %g0k1j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j3_hi8 = shufflevector <4 x i32> %g0k1j3_v2, <4 x i32> %g0k1j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j3_blo = bitcast <8 x i32> %g0k1j3_lo8 to <16 x half>
  %g0k1j3_bhi = bitcast <8 x i32> %g0k1j3_hi8 to <16 x half>
  %g0k1j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j3_blo, <8 x float> %g0k0j3_res)
  %g0k1j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j3_bhi, <8 x float> %g0k1j3_w0)
  br label %g0k1j3_join
g0k1j3_skip:
  br label %g0k1j3_join
g0k1j3_join:
  %g0k1j3_res = phi <8 x float> [ %g0k1j3_w1, %g0k1j3_act ], [ %g0k0j3_res, %g0k1j3_skip ]
  br i1 %jlgt4, label %g0k1j4_act, label %g0k1j4_skip
g0k1j4_act:
  %g0k1j4_idx0 = add i32 %sub_lane, 580
  %g0k1j4_b0 = shl i32 %g0k1j4_idx0, 4
  %g0k1j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j4_b0
  %g0k1j4_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j4_p0, align 16
  %g0k1j4_idx1 = add i32 %sub_lane, 709
  %g0k1j4_b1 = shl i32 %g0k1j4_idx1, 4
  %g0k1j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j4_b1
  %g0k1j4_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j4_p1, align 16
  %g0k1j4_idx2 = add i32 %sub_lane, 838
  %g0k1j4_b2 = shl i32 %g0k1j4_idx2, 4
  %g0k1j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j4_b2
  %g0k1j4_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j4_p2, align 16
  %g0k1j4_idx3 = add i32 %sub_lane, 967
  %g0k1j4_b3 = shl i32 %g0k1j4_idx3, 4
  %g0k1j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j4_b3
  %g0k1j4_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j4_p3, align 16
  %g0k1j4_lo8 = shufflevector <4 x i32> %g0k1j4_v0, <4 x i32> %g0k1j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j4_hi8 = shufflevector <4 x i32> %g0k1j4_v2, <4 x i32> %g0k1j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j4_blo = bitcast <8 x i32> %g0k1j4_lo8 to <16 x half>
  %g0k1j4_bhi = bitcast <8 x i32> %g0k1j4_hi8 to <16 x half>
  %g0k1j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j4_blo, <8 x float> %g0k0j4_res)
  %g0k1j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j4_bhi, <8 x float> %g0k1j4_w0)
  br label %g0k1j4_join
g0k1j4_skip:
  br label %g0k1j4_join
g0k1j4_join:
  %g0k1j4_res = phi <8 x float> [ %g0k1j4_w1, %g0k1j4_act ], [ %g0k0j4_res, %g0k1j4_skip ]
  br i1 %jlgt5, label %g0k1j5_act, label %g0k1j5_skip
g0k1j5_act:
  %g0k1j5_idx0 = add i32 %sub_lane, 596
  %g0k1j5_b0 = shl i32 %g0k1j5_idx0, 4
  %g0k1j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j5_b0
  %g0k1j5_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j5_p0, align 16
  %g0k1j5_idx1 = add i32 %sub_lane, 725
  %g0k1j5_b1 = shl i32 %g0k1j5_idx1, 4
  %g0k1j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j5_b1
  %g0k1j5_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j5_p1, align 16
  %g0k1j5_idx2 = add i32 %sub_lane, 854
  %g0k1j5_b2 = shl i32 %g0k1j5_idx2, 4
  %g0k1j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j5_b2
  %g0k1j5_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j5_p2, align 16
  %g0k1j5_idx3 = add i32 %sub_lane, 983
  %g0k1j5_b3 = shl i32 %g0k1j5_idx3, 4
  %g0k1j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j5_b3
  %g0k1j5_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j5_p3, align 16
  %g0k1j5_lo8 = shufflevector <4 x i32> %g0k1j5_v0, <4 x i32> %g0k1j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j5_hi8 = shufflevector <4 x i32> %g0k1j5_v2, <4 x i32> %g0k1j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j5_blo = bitcast <8 x i32> %g0k1j5_lo8 to <16 x half>
  %g0k1j5_bhi = bitcast <8 x i32> %g0k1j5_hi8 to <16 x half>
  %g0k1j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j5_blo, <8 x float> %g0k0j5_res)
  %g0k1j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j5_bhi, <8 x float> %g0k1j5_w0)
  br label %g0k1j5_join
g0k1j5_skip:
  br label %g0k1j5_join
g0k1j5_join:
  %g0k1j5_res = phi <8 x float> [ %g0k1j5_w1, %g0k1j5_act ], [ %g0k0j5_res, %g0k1j5_skip ]
  br i1 %jlgt6, label %g0k1j6_act, label %g0k1j6_skip
g0k1j6_act:
  %g0k1j6_idx0 = add i32 %sub_lane, 612
  %g0k1j6_b0 = shl i32 %g0k1j6_idx0, 4
  %g0k1j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j6_b0
  %g0k1j6_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j6_p0, align 16
  %g0k1j6_idx1 = add i32 %sub_lane, 741
  %g0k1j6_b1 = shl i32 %g0k1j6_idx1, 4
  %g0k1j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j6_b1
  %g0k1j6_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j6_p1, align 16
  %g0k1j6_idx2 = add i32 %sub_lane, 870
  %g0k1j6_b2 = shl i32 %g0k1j6_idx2, 4
  %g0k1j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j6_b2
  %g0k1j6_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j6_p2, align 16
  %g0k1j6_idx3 = add i32 %sub_lane, 999
  %g0k1j6_b3 = shl i32 %g0k1j6_idx3, 4
  %g0k1j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j6_b3
  %g0k1j6_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j6_p3, align 16
  %g0k1j6_lo8 = shufflevector <4 x i32> %g0k1j6_v0, <4 x i32> %g0k1j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j6_hi8 = shufflevector <4 x i32> %g0k1j6_v2, <4 x i32> %g0k1j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j6_blo = bitcast <8 x i32> %g0k1j6_lo8 to <16 x half>
  %g0k1j6_bhi = bitcast <8 x i32> %g0k1j6_hi8 to <16 x half>
  %g0k1j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j6_blo, <8 x float> %g0k0j6_res)
  %g0k1j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j6_bhi, <8 x float> %g0k1j6_w0)
  br label %g0k1j6_join
g0k1j6_skip:
  br label %g0k1j6_join
g0k1j6_join:
  %g0k1j6_res = phi <8 x float> [ %g0k1j6_w1, %g0k1j6_act ], [ %g0k0j6_res, %g0k1j6_skip ]
  br i1 %jlgt7, label %g0k1j7_act, label %g0k1j7_skip
g0k1j7_act:
  %g0k1j7_idx0 = add i32 %sub_lane, 628
  %g0k1j7_b0 = shl i32 %g0k1j7_idx0, 4
  %g0k1j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j7_b0
  %g0k1j7_v0 = load <4 x i32>, ptr addrspace(3) %g0k1j7_p0, align 16
  %g0k1j7_idx1 = add i32 %sub_lane, 757
  %g0k1j7_b1 = shl i32 %g0k1j7_idx1, 4
  %g0k1j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j7_b1
  %g0k1j7_v1 = load <4 x i32>, ptr addrspace(3) %g0k1j7_p1, align 16
  %g0k1j7_idx2 = add i32 %sub_lane, 886
  %g0k1j7_b2 = shl i32 %g0k1j7_idx2, 4
  %g0k1j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j7_b2
  %g0k1j7_v2 = load <4 x i32>, ptr addrspace(3) %g0k1j7_p2, align 16
  %g0k1j7_idx3 = add i32 %sub_lane, 1015
  %g0k1j7_b3 = shl i32 %g0k1j7_idx3, 4
  %g0k1j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g0k1j7_b3
  %g0k1j7_v3 = load <4 x i32>, ptr addrspace(3) %g0k1j7_p3, align 16
  %g0k1j7_lo8 = shufflevector <4 x i32> %g0k1j7_v0, <4 x i32> %g0k1j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j7_hi8 = shufflevector <4 x i32> %g0k1j7_v2, <4 x i32> %g0k1j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g0k1j7_blo = bitcast <8 x i32> %g0k1j7_lo8 to <16 x half>
  %g0k1j7_bhi = bitcast <8 x i32> %g0k1j7_hi8 to <16 x half>
  %g0k1j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_alo, <16 x half> %g0k1j7_blo, <8 x float> %g0k0j7_res)
  %g0k1j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g0k1_ahi, <16 x half> %g0k1j7_bhi, <8 x float> %g0k1j7_w0)
  br label %g0k1j7_join
g0k1j7_skip:
  br label %g0k1j7_join
g0k1j7_join:
  %g0k1j7_res = phi <8 x float> [ %g0k1j7_w1, %g0k1j7_act ], [ %g0k0j7_res, %g0k1j7_skip ]
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %g1_h0 = extractelement <4 x i32> %raw_hdr, i32 0
  %g1_h1 = extractelement <4 x i32> %raw_hdr, i32 1
  %g1_h2 = extractelement <4 x i32> %raw_hdr, i32 2
  %g1_h3 = extractelement <4 x i32> %raw_hdr, i32 3
  %g1_sb32 = add i32 %f_c, 2
  %g1_sb3 = and i32 %g1_sb32, 3
  %g1_sh = shl i32 %g1_sb3, 3
  %g1_scb = lshr i32 %g1_h1, %g1_sh
  %g1_mnb = lshr i32 %g1_h2, %g1_sh
  %g1_pk = lshr i32 %g1_h3, %g1_sh
  %g1_sclo = and i32 %g1_scb, 63
  %g1_mnlo = and i32 %g1_mnb, 63
  %g1_pklo = and i32 %g1_pk, 15
  %g1_sctop = and i32 %g1_scb, 192
  %g1_sctop2 = lshr i32 %g1_sctop, 2
  %g1_schi = or i32 %g1_pklo, %g1_sctop2
  %g1_pkhi4 = lshr i32 %g1_pk, 4
  %g1_pkhi = and i32 %g1_pkhi4, 15
  %g1_mntop = and i32 %g1_mnb, 192
  %g1_mntop2 = lshr i32 %g1_mntop, 2
  %g1_mnhi = or i32 %g1_pkhi, %g1_mntop2
  %g1_ishi = icmp uge i32 %g1_sb32, 4
  %g1_sci = select i1 %g1_ishi, i32 %g1_schi, i32 %g1_sclo
  %g1_mni = select i1 %g1_ishi, i32 %g1_mnhi, i32 %g1_mnlo
  %g1_d16 = trunc i32 %g1_h0 to i16
  %g1_dh = bitcast i16 %g1_d16 to half
  %g1_df = fpext half %g1_dh to float
  %g1_h0hi = lshr i32 %g1_h0, 16
  %g1_dm16 = trunc i32 %g1_h0hi to i16
  %g1_dmh = bitcast i16 %g1_dm16 to half
  %g1_dmf = fpext half %g1_dmh to float
  %g1_scf = uitofp i32 %g1_sci to float
  %g1_mnf = uitofp i32 %g1_mni to float
  %g1_scalef = fmul float %g1_df, %g1_scf
  %g1_offf = fmul float %g1_dmf, %g1_mnf
  %g1_negoff = fneg float %g1_offf
  %g1_scalelv = select i1 %r_live, float %g1_scalef, float 0.0
  %g1_biaslv = select i1 %r_live, float %g1_negoff, float 0.0
  %g1_sch = fptrunc float %g1_scalelv to half
  %g1_bh = fptrunc float %g1_biaslv to half
  %g1_v0 = insertelement <2 x half> poison, half %g1_sch, i32 0
  %g1_v1 = insertelement <2 x half> %g1_v0, half %g1_bh, i32 1
  %g1_scale = bitcast <2 x half> %g1_v1 to i32
  store <4 x i32> %pf0_ad0, ptr addrspace(3) %asptr0, align 16
  store <4 x i32> %pf0_ad1, ptr addrspace(3) %asptr1, align 16
  store <4 x i32> %pf0_ad2, ptr addrspace(3) %asptr2, align 16
  store <4 x i32> %pf0_ad3, ptr addrspace(3) %asptr3, align 16
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %stg1 = add i32 %sb4, 2
  %pf1_stb = mul i32 %stg1, 128
  %pf1_st64 = zext i32 %pf1_stb to i64
  br i1 %alive0, label %pf1_a0_ld, label %pf1_a0_sk
pf1_a0_ld:
  %pf1_aptr0 = getelementptr i8, ptr addrspace(1) %aptr0, i64 %pf1_st64
  %pf1_ald0 = load <4 x i32>, ptr addrspace(1) %pf1_aptr0, align 16
  br label %pf1_a0_join
pf1_a0_sk:
  br label %pf1_a0_join
pf1_a0_join:
  %pf1_ad0 = phi <4 x i32> [ %pf1_ald0, %pf1_a0_ld ], [ zeroinitializer, %pf1_a0_sk ]
  br i1 %alive1, label %pf1_a1_ld, label %pf1_a1_sk
pf1_a1_ld:
  %pf1_aptr1 = getelementptr i8, ptr addrspace(1) %aptr1, i64 %pf1_st64
  %pf1_ald1 = load <4 x i32>, ptr addrspace(1) %pf1_aptr1, align 16
  br label %pf1_a1_join
pf1_a1_sk:
  br label %pf1_a1_join
pf1_a1_join:
  %pf1_ad1 = phi <4 x i32> [ %pf1_ald1, %pf1_a1_ld ], [ zeroinitializer, %pf1_a1_sk ]
  br i1 %alive2, label %pf1_a2_ld, label %pf1_a2_sk
pf1_a2_ld:
  %pf1_aptr2 = getelementptr i8, ptr addrspace(1) %aptr2, i64 %pf1_st64
  %pf1_ald2 = load <4 x i32>, ptr addrspace(1) %pf1_aptr2, align 16
  br label %pf1_a2_join
pf1_a2_sk:
  br label %pf1_a2_join
pf1_a2_join:
  %pf1_ad2 = phi <4 x i32> [ %pf1_ald2, %pf1_a2_ld ], [ zeroinitializer, %pf1_a2_sk ]
  br i1 %alive3, label %pf1_a3_ld, label %pf1_a3_sk
pf1_a3_ld:
  %pf1_aptr3 = getelementptr i8, ptr addrspace(1) %aptr3, i64 %pf1_st64
  %pf1_ald3 = load <4 x i32>, ptr addrspace(1) %pf1_aptr3, align 16
  br label %pf1_a3_join
pf1_a3_sk:
  br label %pf1_a3_join
pf1_a3_join:
  %pf1_ad3 = phi <4 x i32> [ %pf1_ald3, %pf1_a3_ld ], [ zeroinitializer, %pf1_a3_sk ]
  br label %pf1_done
pf1_done:
  %g1_peer_scale = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1_scale, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1_qhw0 = extractelement <4 x i32> %raw_qh, i32 0
  %g1_qhw1 = extractelement <4 x i32> %raw_qh, i32 1
  %g1_qhw2 = extractelement <4 x i32> %raw_qh, i32 2
  %g1_qhw3 = extractelement <4 x i32> %raw_qh, i32 3
  %g1k0_eq = icmp eq i32 %f_c, 0
  %g1k0_sb = select i1 %g1k0_eq, i32 %g1_scale, i32 %g1_peer_scale
  %g1k0_sbh = bitcast i32 %g1k0_sb to <2 x half>
  %g1k0_s2 = shufflevector <2 x half> %g1k0_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g1k0_b2 = shufflevector <2 x half> %g1k0_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g1k0_w0 = extractelement <4 x i32> %raw_code1, i32 0
  %g1k0_n0 = and i32 %g1k0_w0, 252645135
  %g1k0_qhs0 = lshr i32 %g1_qhw0, 2
  %g1k0_qhm0 = and i32 %g1k0_qhs0, 16843009
  %g1k0_qhsh0 = shl i32 %g1k0_qhm0, 4
  %g1k0_cw0 = or i32 %g1k0_n0, %g1k0_qhsh0
  %g1k0_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw0, i32 1684300900, i32 17104900)
  %g1k0_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw0, i32 1684300900, i32 50790918)
  %g1k0_p0h0 = bitcast i32 %g1k0_p0_0 to <2 x half>
  %g1k0_p1h0 = bitcast i32 %g1k0_p1_0 to <2 x half>
  %g1k0_q0_0 = fadd <2 x half> %g1k0_p0h0, %magic2
  %g1k0_q1_0 = fadd <2 x half> %g1k0_p1h0, %magic2
  %g1k0_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q0_0, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q1_0, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_u0_0 = bitcast <2 x half> %g1k0_h0_0 to i32
  %g1k0_u1_0 = bitcast <2 x half> %g1k0_h1_0 to i32
  %g1k0_a0_0 = insertelement <8 x i32> poison, i32 %g1k0_u0_0, i32 0
  %g1k0_a1_0 = insertelement <8 x i32> %g1k0_a0_0, i32 %g1k0_u1_0, i32 1
  %g1k0_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_p0s_0 = insertelement <8 x i32> poison, i32 %g1k0_pu0_0, i32 0
  %g1k0_p1s_0 = insertelement <8 x i32> %g1k0_p0s_0, i32 %g1k0_pu1_0, i32 1
  %g1k0_w1 = extractelement <4 x i32> %raw_code1, i32 1
  %g1k0_n1 = and i32 %g1k0_w1, 252645135
  %g1k0_qhs1 = lshr i32 %g1_qhw1, 2
  %g1k0_qhm1 = and i32 %g1k0_qhs1, 16843009
  %g1k0_qhsh1 = shl i32 %g1k0_qhm1, 4
  %g1k0_cw1 = or i32 %g1k0_n1, %g1k0_qhsh1
  %g1k0_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw1, i32 1684300900, i32 17104900)
  %g1k0_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw1, i32 1684300900, i32 50790918)
  %g1k0_p0h1 = bitcast i32 %g1k0_p0_1 to <2 x half>
  %g1k0_p1h1 = bitcast i32 %g1k0_p1_1 to <2 x half>
  %g1k0_q0_1 = fadd <2 x half> %g1k0_p0h1, %magic2
  %g1k0_q1_1 = fadd <2 x half> %g1k0_p1h1, %magic2
  %g1k0_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q0_1, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q1_1, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_u0_1 = bitcast <2 x half> %g1k0_h0_1 to i32
  %g1k0_u1_1 = bitcast <2 x half> %g1k0_h1_1 to i32
  %g1k0_a0_1 = insertelement <8 x i32> %g1k0_a1_0, i32 %g1k0_u0_1, i32 2
  %g1k0_a1_1 = insertelement <8 x i32> %g1k0_a0_1, i32 %g1k0_u1_1, i32 3
  %g1k0_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_p0s_1 = insertelement <8 x i32> %g1k0_p1s_0, i32 %g1k0_pu0_1, i32 2
  %g1k0_p1s_1 = insertelement <8 x i32> %g1k0_p0s_1, i32 %g1k0_pu1_1, i32 3
  %g1k0_w2 = extractelement <4 x i32> %raw_code1, i32 2
  %g1k0_n2 = and i32 %g1k0_w2, 252645135
  %g1k0_qhs2 = lshr i32 %g1_qhw2, 2
  %g1k0_qhm2 = and i32 %g1k0_qhs2, 16843009
  %g1k0_qhsh2 = shl i32 %g1k0_qhm2, 4
  %g1k0_cw2 = or i32 %g1k0_n2, %g1k0_qhsh2
  %g1k0_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw2, i32 1684300900, i32 17104900)
  %g1k0_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw2, i32 1684300900, i32 50790918)
  %g1k0_p0h2 = bitcast i32 %g1k0_p0_2 to <2 x half>
  %g1k0_p1h2 = bitcast i32 %g1k0_p1_2 to <2 x half>
  %g1k0_q0_2 = fadd <2 x half> %g1k0_p0h2, %magic2
  %g1k0_q1_2 = fadd <2 x half> %g1k0_p1h2, %magic2
  %g1k0_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q0_2, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q1_2, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_u0_2 = bitcast <2 x half> %g1k0_h0_2 to i32
  %g1k0_u1_2 = bitcast <2 x half> %g1k0_h1_2 to i32
  %g1k0_a0_2 = insertelement <8 x i32> %g1k0_a1_1, i32 %g1k0_u0_2, i32 4
  %g1k0_a1_2 = insertelement <8 x i32> %g1k0_a0_2, i32 %g1k0_u1_2, i32 5
  %g1k0_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_p0s_2 = insertelement <8 x i32> %g1k0_p1s_1, i32 %g1k0_pu0_2, i32 4
  %g1k0_p1s_2 = insertelement <8 x i32> %g1k0_p0s_2, i32 %g1k0_pu1_2, i32 5
  %g1k0_w3 = extractelement <4 x i32> %raw_code1, i32 3
  %g1k0_n3 = and i32 %g1k0_w3, 252645135
  %g1k0_qhs3 = lshr i32 %g1_qhw3, 2
  %g1k0_qhm3 = and i32 %g1k0_qhs3, 16843009
  %g1k0_qhsh3 = shl i32 %g1k0_qhm3, 4
  %g1k0_cw3 = or i32 %g1k0_n3, %g1k0_qhsh3
  %g1k0_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw3, i32 1684300900, i32 17104900)
  %g1k0_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g1k0_cw3, i32 1684300900, i32 50790918)
  %g1k0_p0h3 = bitcast i32 %g1k0_p0_3 to <2 x half>
  %g1k0_p1h3 = bitcast i32 %g1k0_p1_3 to <2 x half>
  %g1k0_q0_3 = fadd <2 x half> %g1k0_p0h3, %magic2
  %g1k0_q1_3 = fadd <2 x half> %g1k0_p1h3, %magic2
  %g1k0_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q0_3, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k0_q1_3, <2 x half> %g1k0_s2, <2 x half> %g1k0_b2)
  %g1k0_u0_3 = bitcast <2 x half> %g1k0_h0_3 to i32
  %g1k0_u1_3 = bitcast <2 x half> %g1k0_h1_3 to i32
  %g1k0_a0_3 = insertelement <8 x i32> %g1k0_a1_2, i32 %g1k0_u0_3, i32 6
  %g1k0_a1_3 = insertelement <8 x i32> %g1k0_a0_3, i32 %g1k0_u1_3, i32 7
  %g1k0_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k0_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k0_p0s_3 = insertelement <8 x i32> %g1k0_p1s_2, i32 %g1k0_pu0_3, i32 6
  %g1k0_p1s_3 = insertelement <8 x i32> %g1k0_p0s_3, i32 %g1k0_pu1_3, i32 7
  %g1k0_alo = bitcast <8 x i32> %g1k0_a1_3 to <16 x half>
  %g1k0_ahi = bitcast <8 x i32> %g1k0_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g1k0j0_act, label %g1k0j0_skip
g1k0j0_act:
  %g1k0j0_idx0 = add i32 %sub_lane, 0
  %g1k0j0_b0 = shl i32 %g1k0j0_idx0, 4
  %g1k0j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j0_b0
  %g1k0j0_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j0_p0, align 16
  %g1k0j0_idx1 = add i32 %sub_lane, 129
  %g1k0j0_b1 = shl i32 %g1k0j0_idx1, 4
  %g1k0j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j0_b1
  %g1k0j0_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j0_p1, align 16
  %g1k0j0_idx2 = add i32 %sub_lane, 258
  %g1k0j0_b2 = shl i32 %g1k0j0_idx2, 4
  %g1k0j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j0_b2
  %g1k0j0_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j0_p2, align 16
  %g1k0j0_idx3 = add i32 %sub_lane, 387
  %g1k0j0_b3 = shl i32 %g1k0j0_idx3, 4
  %g1k0j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j0_b3
  %g1k0j0_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j0_p3, align 16
  %g1k0j0_lo8 = shufflevector <4 x i32> %g1k0j0_v0, <4 x i32> %g1k0j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j0_hi8 = shufflevector <4 x i32> %g1k0j0_v2, <4 x i32> %g1k0j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j0_blo = bitcast <8 x i32> %g1k0j0_lo8 to <16 x half>
  %g1k0j0_bhi = bitcast <8 x i32> %g1k0j0_hi8 to <16 x half>
  %g1k0j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j0_blo, <8 x float> %g0k1j0_res)
  %g1k0j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j0_bhi, <8 x float> %g1k0j0_w0)
  br label %g1k0j0_join
g1k0j0_skip:
  br label %g1k0j0_join
g1k0j0_join:
  %g1k0j0_res = phi <8 x float> [ %g1k0j0_w1, %g1k0j0_act ], [ %g0k1j0_res, %g1k0j0_skip ]
  br i1 %jlgt1, label %g1k0j1_act, label %g1k0j1_skip
g1k0j1_act:
  %g1k0j1_idx0 = add i32 %sub_lane, 16
  %g1k0j1_b0 = shl i32 %g1k0j1_idx0, 4
  %g1k0j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j1_b0
  %g1k0j1_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j1_p0, align 16
  %g1k0j1_idx1 = add i32 %sub_lane, 145
  %g1k0j1_b1 = shl i32 %g1k0j1_idx1, 4
  %g1k0j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j1_b1
  %g1k0j1_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j1_p1, align 16
  %g1k0j1_idx2 = add i32 %sub_lane, 274
  %g1k0j1_b2 = shl i32 %g1k0j1_idx2, 4
  %g1k0j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j1_b2
  %g1k0j1_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j1_p2, align 16
  %g1k0j1_idx3 = add i32 %sub_lane, 403
  %g1k0j1_b3 = shl i32 %g1k0j1_idx3, 4
  %g1k0j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j1_b3
  %g1k0j1_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j1_p3, align 16
  %g1k0j1_lo8 = shufflevector <4 x i32> %g1k0j1_v0, <4 x i32> %g1k0j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j1_hi8 = shufflevector <4 x i32> %g1k0j1_v2, <4 x i32> %g1k0j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j1_blo = bitcast <8 x i32> %g1k0j1_lo8 to <16 x half>
  %g1k0j1_bhi = bitcast <8 x i32> %g1k0j1_hi8 to <16 x half>
  %g1k0j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j1_blo, <8 x float> %g0k1j1_res)
  %g1k0j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j1_bhi, <8 x float> %g1k0j1_w0)
  br label %g1k0j1_join
g1k0j1_skip:
  br label %g1k0j1_join
g1k0j1_join:
  %g1k0j1_res = phi <8 x float> [ %g1k0j1_w1, %g1k0j1_act ], [ %g0k1j1_res, %g1k0j1_skip ]
  br i1 %jlgt2, label %g1k0j2_act, label %g1k0j2_skip
g1k0j2_act:
  %g1k0j2_idx0 = add i32 %sub_lane, 32
  %g1k0j2_b0 = shl i32 %g1k0j2_idx0, 4
  %g1k0j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j2_b0
  %g1k0j2_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j2_p0, align 16
  %g1k0j2_idx1 = add i32 %sub_lane, 161
  %g1k0j2_b1 = shl i32 %g1k0j2_idx1, 4
  %g1k0j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j2_b1
  %g1k0j2_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j2_p1, align 16
  %g1k0j2_idx2 = add i32 %sub_lane, 290
  %g1k0j2_b2 = shl i32 %g1k0j2_idx2, 4
  %g1k0j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j2_b2
  %g1k0j2_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j2_p2, align 16
  %g1k0j2_idx3 = add i32 %sub_lane, 419
  %g1k0j2_b3 = shl i32 %g1k0j2_idx3, 4
  %g1k0j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j2_b3
  %g1k0j2_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j2_p3, align 16
  %g1k0j2_lo8 = shufflevector <4 x i32> %g1k0j2_v0, <4 x i32> %g1k0j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j2_hi8 = shufflevector <4 x i32> %g1k0j2_v2, <4 x i32> %g1k0j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j2_blo = bitcast <8 x i32> %g1k0j2_lo8 to <16 x half>
  %g1k0j2_bhi = bitcast <8 x i32> %g1k0j2_hi8 to <16 x half>
  %g1k0j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j2_blo, <8 x float> %g0k1j2_res)
  %g1k0j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j2_bhi, <8 x float> %g1k0j2_w0)
  br label %g1k0j2_join
g1k0j2_skip:
  br label %g1k0j2_join
g1k0j2_join:
  %g1k0j2_res = phi <8 x float> [ %g1k0j2_w1, %g1k0j2_act ], [ %g0k1j2_res, %g1k0j2_skip ]
  br i1 %jlgt3, label %g1k0j3_act, label %g1k0j3_skip
g1k0j3_act:
  %g1k0j3_idx0 = add i32 %sub_lane, 48
  %g1k0j3_b0 = shl i32 %g1k0j3_idx0, 4
  %g1k0j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j3_b0
  %g1k0j3_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j3_p0, align 16
  %g1k0j3_idx1 = add i32 %sub_lane, 177
  %g1k0j3_b1 = shl i32 %g1k0j3_idx1, 4
  %g1k0j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j3_b1
  %g1k0j3_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j3_p1, align 16
  %g1k0j3_idx2 = add i32 %sub_lane, 306
  %g1k0j3_b2 = shl i32 %g1k0j3_idx2, 4
  %g1k0j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j3_b2
  %g1k0j3_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j3_p2, align 16
  %g1k0j3_idx3 = add i32 %sub_lane, 435
  %g1k0j3_b3 = shl i32 %g1k0j3_idx3, 4
  %g1k0j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j3_b3
  %g1k0j3_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j3_p3, align 16
  %g1k0j3_lo8 = shufflevector <4 x i32> %g1k0j3_v0, <4 x i32> %g1k0j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j3_hi8 = shufflevector <4 x i32> %g1k0j3_v2, <4 x i32> %g1k0j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j3_blo = bitcast <8 x i32> %g1k0j3_lo8 to <16 x half>
  %g1k0j3_bhi = bitcast <8 x i32> %g1k0j3_hi8 to <16 x half>
  %g1k0j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j3_blo, <8 x float> %g0k1j3_res)
  %g1k0j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j3_bhi, <8 x float> %g1k0j3_w0)
  br label %g1k0j3_join
g1k0j3_skip:
  br label %g1k0j3_join
g1k0j3_join:
  %g1k0j3_res = phi <8 x float> [ %g1k0j3_w1, %g1k0j3_act ], [ %g0k1j3_res, %g1k0j3_skip ]
  br i1 %jlgt4, label %g1k0j4_act, label %g1k0j4_skip
g1k0j4_act:
  %g1k0j4_idx0 = add i32 %sub_lane, 64
  %g1k0j4_b0 = shl i32 %g1k0j4_idx0, 4
  %g1k0j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j4_b0
  %g1k0j4_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j4_p0, align 16
  %g1k0j4_idx1 = add i32 %sub_lane, 193
  %g1k0j4_b1 = shl i32 %g1k0j4_idx1, 4
  %g1k0j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j4_b1
  %g1k0j4_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j4_p1, align 16
  %g1k0j4_idx2 = add i32 %sub_lane, 322
  %g1k0j4_b2 = shl i32 %g1k0j4_idx2, 4
  %g1k0j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j4_b2
  %g1k0j4_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j4_p2, align 16
  %g1k0j4_idx3 = add i32 %sub_lane, 451
  %g1k0j4_b3 = shl i32 %g1k0j4_idx3, 4
  %g1k0j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j4_b3
  %g1k0j4_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j4_p3, align 16
  %g1k0j4_lo8 = shufflevector <4 x i32> %g1k0j4_v0, <4 x i32> %g1k0j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j4_hi8 = shufflevector <4 x i32> %g1k0j4_v2, <4 x i32> %g1k0j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j4_blo = bitcast <8 x i32> %g1k0j4_lo8 to <16 x half>
  %g1k0j4_bhi = bitcast <8 x i32> %g1k0j4_hi8 to <16 x half>
  %g1k0j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j4_blo, <8 x float> %g0k1j4_res)
  %g1k0j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j4_bhi, <8 x float> %g1k0j4_w0)
  br label %g1k0j4_join
g1k0j4_skip:
  br label %g1k0j4_join
g1k0j4_join:
  %g1k0j4_res = phi <8 x float> [ %g1k0j4_w1, %g1k0j4_act ], [ %g0k1j4_res, %g1k0j4_skip ]
  br i1 %jlgt5, label %g1k0j5_act, label %g1k0j5_skip
g1k0j5_act:
  %g1k0j5_idx0 = add i32 %sub_lane, 80
  %g1k0j5_b0 = shl i32 %g1k0j5_idx0, 4
  %g1k0j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j5_b0
  %g1k0j5_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j5_p0, align 16
  %g1k0j5_idx1 = add i32 %sub_lane, 209
  %g1k0j5_b1 = shl i32 %g1k0j5_idx1, 4
  %g1k0j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j5_b1
  %g1k0j5_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j5_p1, align 16
  %g1k0j5_idx2 = add i32 %sub_lane, 338
  %g1k0j5_b2 = shl i32 %g1k0j5_idx2, 4
  %g1k0j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j5_b2
  %g1k0j5_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j5_p2, align 16
  %g1k0j5_idx3 = add i32 %sub_lane, 467
  %g1k0j5_b3 = shl i32 %g1k0j5_idx3, 4
  %g1k0j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j5_b3
  %g1k0j5_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j5_p3, align 16
  %g1k0j5_lo8 = shufflevector <4 x i32> %g1k0j5_v0, <4 x i32> %g1k0j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j5_hi8 = shufflevector <4 x i32> %g1k0j5_v2, <4 x i32> %g1k0j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j5_blo = bitcast <8 x i32> %g1k0j5_lo8 to <16 x half>
  %g1k0j5_bhi = bitcast <8 x i32> %g1k0j5_hi8 to <16 x half>
  %g1k0j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j5_blo, <8 x float> %g0k1j5_res)
  %g1k0j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j5_bhi, <8 x float> %g1k0j5_w0)
  br label %g1k0j5_join
g1k0j5_skip:
  br label %g1k0j5_join
g1k0j5_join:
  %g1k0j5_res = phi <8 x float> [ %g1k0j5_w1, %g1k0j5_act ], [ %g0k1j5_res, %g1k0j5_skip ]
  br i1 %jlgt6, label %g1k0j6_act, label %g1k0j6_skip
g1k0j6_act:
  %g1k0j6_idx0 = add i32 %sub_lane, 96
  %g1k0j6_b0 = shl i32 %g1k0j6_idx0, 4
  %g1k0j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j6_b0
  %g1k0j6_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j6_p0, align 16
  %g1k0j6_idx1 = add i32 %sub_lane, 225
  %g1k0j6_b1 = shl i32 %g1k0j6_idx1, 4
  %g1k0j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j6_b1
  %g1k0j6_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j6_p1, align 16
  %g1k0j6_idx2 = add i32 %sub_lane, 354
  %g1k0j6_b2 = shl i32 %g1k0j6_idx2, 4
  %g1k0j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j6_b2
  %g1k0j6_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j6_p2, align 16
  %g1k0j6_idx3 = add i32 %sub_lane, 483
  %g1k0j6_b3 = shl i32 %g1k0j6_idx3, 4
  %g1k0j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j6_b3
  %g1k0j6_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j6_p3, align 16
  %g1k0j6_lo8 = shufflevector <4 x i32> %g1k0j6_v0, <4 x i32> %g1k0j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j6_hi8 = shufflevector <4 x i32> %g1k0j6_v2, <4 x i32> %g1k0j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j6_blo = bitcast <8 x i32> %g1k0j6_lo8 to <16 x half>
  %g1k0j6_bhi = bitcast <8 x i32> %g1k0j6_hi8 to <16 x half>
  %g1k0j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j6_blo, <8 x float> %g0k1j6_res)
  %g1k0j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j6_bhi, <8 x float> %g1k0j6_w0)
  br label %g1k0j6_join
g1k0j6_skip:
  br label %g1k0j6_join
g1k0j6_join:
  %g1k0j6_res = phi <8 x float> [ %g1k0j6_w1, %g1k0j6_act ], [ %g0k1j6_res, %g1k0j6_skip ]
  br i1 %jlgt7, label %g1k0j7_act, label %g1k0j7_skip
g1k0j7_act:
  %g1k0j7_idx0 = add i32 %sub_lane, 112
  %g1k0j7_b0 = shl i32 %g1k0j7_idx0, 4
  %g1k0j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j7_b0
  %g1k0j7_v0 = load <4 x i32>, ptr addrspace(3) %g1k0j7_p0, align 16
  %g1k0j7_idx1 = add i32 %sub_lane, 241
  %g1k0j7_b1 = shl i32 %g1k0j7_idx1, 4
  %g1k0j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j7_b1
  %g1k0j7_v1 = load <4 x i32>, ptr addrspace(3) %g1k0j7_p1, align 16
  %g1k0j7_idx2 = add i32 %sub_lane, 370
  %g1k0j7_b2 = shl i32 %g1k0j7_idx2, 4
  %g1k0j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j7_b2
  %g1k0j7_v2 = load <4 x i32>, ptr addrspace(3) %g1k0j7_p2, align 16
  %g1k0j7_idx3 = add i32 %sub_lane, 499
  %g1k0j7_b3 = shl i32 %g1k0j7_idx3, 4
  %g1k0j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k0j7_b3
  %g1k0j7_v3 = load <4 x i32>, ptr addrspace(3) %g1k0j7_p3, align 16
  %g1k0j7_lo8 = shufflevector <4 x i32> %g1k0j7_v0, <4 x i32> %g1k0j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j7_hi8 = shufflevector <4 x i32> %g1k0j7_v2, <4 x i32> %g1k0j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k0j7_blo = bitcast <8 x i32> %g1k0j7_lo8 to <16 x half>
  %g1k0j7_bhi = bitcast <8 x i32> %g1k0j7_hi8 to <16 x half>
  %g1k0j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_alo, <16 x half> %g1k0j7_blo, <8 x float> %g0k1j7_res)
  %g1k0j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k0_ahi, <16 x half> %g1k0j7_bhi, <8 x float> %g1k0j7_w0)
  br label %g1k0j7_join
g1k0j7_skip:
  br label %g1k0j7_join
g1k0j7_join:
  %g1k0j7_res = phi <8 x float> [ %g1k0j7_w1, %g1k0j7_act ], [ %g0k1j7_res, %g1k0j7_skip ]
  %g1k1_eq = icmp eq i32 %f_c, 1
  %g1k1_sb = select i1 %g1k1_eq, i32 %g1_scale, i32 %g1_peer_scale
  %g1k1_sbh = bitcast i32 %g1k1_sb to <2 x half>
  %g1k1_s2 = shufflevector <2 x half> %g1k1_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g1k1_b2 = shufflevector <2 x half> %g1k1_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g1k1_w0 = extractelement <4 x i32> %raw_code1, i32 0
  %g1k1_ws0 = lshr i32 %g1k1_w0, 4
  %g1k1_n0 = and i32 %g1k1_ws0, 252645135
  %g1k1_qhs0 = lshr i32 %g1_qhw0, 3
  %g1k1_qhm0 = and i32 %g1k1_qhs0, 16843009
  %g1k1_qhsh0 = shl i32 %g1k1_qhm0, 4
  %g1k1_cw0 = or i32 %g1k1_n0, %g1k1_qhsh0
  %g1k1_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw0, i32 1684300900, i32 17104900)
  %g1k1_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw0, i32 1684300900, i32 50790918)
  %g1k1_p0h0 = bitcast i32 %g1k1_p0_0 to <2 x half>
  %g1k1_p1h0 = bitcast i32 %g1k1_p1_0 to <2 x half>
  %g1k1_q0_0 = fadd <2 x half> %g1k1_p0h0, %magic2
  %g1k1_q1_0 = fadd <2 x half> %g1k1_p1h0, %magic2
  %g1k1_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q0_0, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q1_0, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_u0_0 = bitcast <2 x half> %g1k1_h0_0 to i32
  %g1k1_u1_0 = bitcast <2 x half> %g1k1_h1_0 to i32
  %g1k1_a0_0 = insertelement <8 x i32> poison, i32 %g1k1_u0_0, i32 0
  %g1k1_a1_0 = insertelement <8 x i32> %g1k1_a0_0, i32 %g1k1_u1_0, i32 1
  %g1k1_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_p0s_0 = insertelement <8 x i32> poison, i32 %g1k1_pu0_0, i32 0
  %g1k1_p1s_0 = insertelement <8 x i32> %g1k1_p0s_0, i32 %g1k1_pu1_0, i32 1
  %g1k1_w1 = extractelement <4 x i32> %raw_code1, i32 1
  %g1k1_ws1 = lshr i32 %g1k1_w1, 4
  %g1k1_n1 = and i32 %g1k1_ws1, 252645135
  %g1k1_qhs1 = lshr i32 %g1_qhw1, 3
  %g1k1_qhm1 = and i32 %g1k1_qhs1, 16843009
  %g1k1_qhsh1 = shl i32 %g1k1_qhm1, 4
  %g1k1_cw1 = or i32 %g1k1_n1, %g1k1_qhsh1
  %g1k1_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw1, i32 1684300900, i32 17104900)
  %g1k1_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw1, i32 1684300900, i32 50790918)
  %g1k1_p0h1 = bitcast i32 %g1k1_p0_1 to <2 x half>
  %g1k1_p1h1 = bitcast i32 %g1k1_p1_1 to <2 x half>
  %g1k1_q0_1 = fadd <2 x half> %g1k1_p0h1, %magic2
  %g1k1_q1_1 = fadd <2 x half> %g1k1_p1h1, %magic2
  %g1k1_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q0_1, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q1_1, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_u0_1 = bitcast <2 x half> %g1k1_h0_1 to i32
  %g1k1_u1_1 = bitcast <2 x half> %g1k1_h1_1 to i32
  %g1k1_a0_1 = insertelement <8 x i32> %g1k1_a1_0, i32 %g1k1_u0_1, i32 2
  %g1k1_a1_1 = insertelement <8 x i32> %g1k1_a0_1, i32 %g1k1_u1_1, i32 3
  %g1k1_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_p0s_1 = insertelement <8 x i32> %g1k1_p1s_0, i32 %g1k1_pu0_1, i32 2
  %g1k1_p1s_1 = insertelement <8 x i32> %g1k1_p0s_1, i32 %g1k1_pu1_1, i32 3
  %g1k1_w2 = extractelement <4 x i32> %raw_code1, i32 2
  %g1k1_ws2 = lshr i32 %g1k1_w2, 4
  %g1k1_n2 = and i32 %g1k1_ws2, 252645135
  %g1k1_qhs2 = lshr i32 %g1_qhw2, 3
  %g1k1_qhm2 = and i32 %g1k1_qhs2, 16843009
  %g1k1_qhsh2 = shl i32 %g1k1_qhm2, 4
  %g1k1_cw2 = or i32 %g1k1_n2, %g1k1_qhsh2
  %g1k1_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw2, i32 1684300900, i32 17104900)
  %g1k1_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw2, i32 1684300900, i32 50790918)
  %g1k1_p0h2 = bitcast i32 %g1k1_p0_2 to <2 x half>
  %g1k1_p1h2 = bitcast i32 %g1k1_p1_2 to <2 x half>
  %g1k1_q0_2 = fadd <2 x half> %g1k1_p0h2, %magic2
  %g1k1_q1_2 = fadd <2 x half> %g1k1_p1h2, %magic2
  %g1k1_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q0_2, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q1_2, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_u0_2 = bitcast <2 x half> %g1k1_h0_2 to i32
  %g1k1_u1_2 = bitcast <2 x half> %g1k1_h1_2 to i32
  %g1k1_a0_2 = insertelement <8 x i32> %g1k1_a1_1, i32 %g1k1_u0_2, i32 4
  %g1k1_a1_2 = insertelement <8 x i32> %g1k1_a0_2, i32 %g1k1_u1_2, i32 5
  %g1k1_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_p0s_2 = insertelement <8 x i32> %g1k1_p1s_1, i32 %g1k1_pu0_2, i32 4
  %g1k1_p1s_2 = insertelement <8 x i32> %g1k1_p0s_2, i32 %g1k1_pu1_2, i32 5
  %g1k1_w3 = extractelement <4 x i32> %raw_code1, i32 3
  %g1k1_ws3 = lshr i32 %g1k1_w3, 4
  %g1k1_n3 = and i32 %g1k1_ws3, 252645135
  %g1k1_qhs3 = lshr i32 %g1_qhw3, 3
  %g1k1_qhm3 = and i32 %g1k1_qhs3, 16843009
  %g1k1_qhsh3 = shl i32 %g1k1_qhm3, 4
  %g1k1_cw3 = or i32 %g1k1_n3, %g1k1_qhsh3
  %g1k1_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw3, i32 1684300900, i32 17104900)
  %g1k1_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g1k1_cw3, i32 1684300900, i32 50790918)
  %g1k1_p0h3 = bitcast i32 %g1k1_p0_3 to <2 x half>
  %g1k1_p1h3 = bitcast i32 %g1k1_p1_3 to <2 x half>
  %g1k1_q0_3 = fadd <2 x half> %g1k1_p0h3, %magic2
  %g1k1_q1_3 = fadd <2 x half> %g1k1_p1h3, %magic2
  %g1k1_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q0_3, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g1k1_q1_3, <2 x half> %g1k1_s2, <2 x half> %g1k1_b2)
  %g1k1_u0_3 = bitcast <2 x half> %g1k1_h0_3 to i32
  %g1k1_u1_3 = bitcast <2 x half> %g1k1_h1_3 to i32
  %g1k1_a0_3 = insertelement <8 x i32> %g1k1_a1_2, i32 %g1k1_u0_3, i32 6
  %g1k1_a1_3 = insertelement <8 x i32> %g1k1_a0_3, i32 %g1k1_u1_3, i32 7
  %g1k1_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g1k1_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g1k1_p0s_3 = insertelement <8 x i32> %g1k1_p1s_2, i32 %g1k1_pu0_3, i32 6
  %g1k1_p1s_3 = insertelement <8 x i32> %g1k1_p0s_3, i32 %g1k1_pu1_3, i32 7
  %g1k1_alo = bitcast <8 x i32> %g1k1_a1_3 to <16 x half>
  %g1k1_ahi = bitcast <8 x i32> %g1k1_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g1k1j0_act, label %g1k1j0_skip
g1k1j0_act:
  %g1k1j0_idx0 = add i32 %sub_lane, 516
  %g1k1j0_b0 = shl i32 %g1k1j0_idx0, 4
  %g1k1j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j0_b0
  %g1k1j0_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j0_p0, align 16
  %g1k1j0_idx1 = add i32 %sub_lane, 645
  %g1k1j0_b1 = shl i32 %g1k1j0_idx1, 4
  %g1k1j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j0_b1
  %g1k1j0_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j0_p1, align 16
  %g1k1j0_idx2 = add i32 %sub_lane, 774
  %g1k1j0_b2 = shl i32 %g1k1j0_idx2, 4
  %g1k1j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j0_b2
  %g1k1j0_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j0_p2, align 16
  %g1k1j0_idx3 = add i32 %sub_lane, 903
  %g1k1j0_b3 = shl i32 %g1k1j0_idx3, 4
  %g1k1j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j0_b3
  %g1k1j0_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j0_p3, align 16
  %g1k1j0_lo8 = shufflevector <4 x i32> %g1k1j0_v0, <4 x i32> %g1k1j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j0_hi8 = shufflevector <4 x i32> %g1k1j0_v2, <4 x i32> %g1k1j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j0_blo = bitcast <8 x i32> %g1k1j0_lo8 to <16 x half>
  %g1k1j0_bhi = bitcast <8 x i32> %g1k1j0_hi8 to <16 x half>
  %g1k1j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j0_blo, <8 x float> %g1k0j0_res)
  %g1k1j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j0_bhi, <8 x float> %g1k1j0_w0)
  br label %g1k1j0_join
g1k1j0_skip:
  br label %g1k1j0_join
g1k1j0_join:
  %g1k1j0_res = phi <8 x float> [ %g1k1j0_w1, %g1k1j0_act ], [ %g1k0j0_res, %g1k1j0_skip ]
  br i1 %jlgt1, label %g1k1j1_act, label %g1k1j1_skip
g1k1j1_act:
  %g1k1j1_idx0 = add i32 %sub_lane, 532
  %g1k1j1_b0 = shl i32 %g1k1j1_idx0, 4
  %g1k1j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j1_b0
  %g1k1j1_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j1_p0, align 16
  %g1k1j1_idx1 = add i32 %sub_lane, 661
  %g1k1j1_b1 = shl i32 %g1k1j1_idx1, 4
  %g1k1j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j1_b1
  %g1k1j1_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j1_p1, align 16
  %g1k1j1_idx2 = add i32 %sub_lane, 790
  %g1k1j1_b2 = shl i32 %g1k1j1_idx2, 4
  %g1k1j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j1_b2
  %g1k1j1_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j1_p2, align 16
  %g1k1j1_idx3 = add i32 %sub_lane, 919
  %g1k1j1_b3 = shl i32 %g1k1j1_idx3, 4
  %g1k1j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j1_b3
  %g1k1j1_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j1_p3, align 16
  %g1k1j1_lo8 = shufflevector <4 x i32> %g1k1j1_v0, <4 x i32> %g1k1j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j1_hi8 = shufflevector <4 x i32> %g1k1j1_v2, <4 x i32> %g1k1j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j1_blo = bitcast <8 x i32> %g1k1j1_lo8 to <16 x half>
  %g1k1j1_bhi = bitcast <8 x i32> %g1k1j1_hi8 to <16 x half>
  %g1k1j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j1_blo, <8 x float> %g1k0j1_res)
  %g1k1j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j1_bhi, <8 x float> %g1k1j1_w0)
  br label %g1k1j1_join
g1k1j1_skip:
  br label %g1k1j1_join
g1k1j1_join:
  %g1k1j1_res = phi <8 x float> [ %g1k1j1_w1, %g1k1j1_act ], [ %g1k0j1_res, %g1k1j1_skip ]
  br i1 %jlgt2, label %g1k1j2_act, label %g1k1j2_skip
g1k1j2_act:
  %g1k1j2_idx0 = add i32 %sub_lane, 548
  %g1k1j2_b0 = shl i32 %g1k1j2_idx0, 4
  %g1k1j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j2_b0
  %g1k1j2_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j2_p0, align 16
  %g1k1j2_idx1 = add i32 %sub_lane, 677
  %g1k1j2_b1 = shl i32 %g1k1j2_idx1, 4
  %g1k1j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j2_b1
  %g1k1j2_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j2_p1, align 16
  %g1k1j2_idx2 = add i32 %sub_lane, 806
  %g1k1j2_b2 = shl i32 %g1k1j2_idx2, 4
  %g1k1j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j2_b2
  %g1k1j2_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j2_p2, align 16
  %g1k1j2_idx3 = add i32 %sub_lane, 935
  %g1k1j2_b3 = shl i32 %g1k1j2_idx3, 4
  %g1k1j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j2_b3
  %g1k1j2_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j2_p3, align 16
  %g1k1j2_lo8 = shufflevector <4 x i32> %g1k1j2_v0, <4 x i32> %g1k1j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j2_hi8 = shufflevector <4 x i32> %g1k1j2_v2, <4 x i32> %g1k1j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j2_blo = bitcast <8 x i32> %g1k1j2_lo8 to <16 x half>
  %g1k1j2_bhi = bitcast <8 x i32> %g1k1j2_hi8 to <16 x half>
  %g1k1j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j2_blo, <8 x float> %g1k0j2_res)
  %g1k1j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j2_bhi, <8 x float> %g1k1j2_w0)
  br label %g1k1j2_join
g1k1j2_skip:
  br label %g1k1j2_join
g1k1j2_join:
  %g1k1j2_res = phi <8 x float> [ %g1k1j2_w1, %g1k1j2_act ], [ %g1k0j2_res, %g1k1j2_skip ]
  br i1 %jlgt3, label %g1k1j3_act, label %g1k1j3_skip
g1k1j3_act:
  %g1k1j3_idx0 = add i32 %sub_lane, 564
  %g1k1j3_b0 = shl i32 %g1k1j3_idx0, 4
  %g1k1j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j3_b0
  %g1k1j3_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j3_p0, align 16
  %g1k1j3_idx1 = add i32 %sub_lane, 693
  %g1k1j3_b1 = shl i32 %g1k1j3_idx1, 4
  %g1k1j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j3_b1
  %g1k1j3_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j3_p1, align 16
  %g1k1j3_idx2 = add i32 %sub_lane, 822
  %g1k1j3_b2 = shl i32 %g1k1j3_idx2, 4
  %g1k1j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j3_b2
  %g1k1j3_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j3_p2, align 16
  %g1k1j3_idx3 = add i32 %sub_lane, 951
  %g1k1j3_b3 = shl i32 %g1k1j3_idx3, 4
  %g1k1j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j3_b3
  %g1k1j3_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j3_p3, align 16
  %g1k1j3_lo8 = shufflevector <4 x i32> %g1k1j3_v0, <4 x i32> %g1k1j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j3_hi8 = shufflevector <4 x i32> %g1k1j3_v2, <4 x i32> %g1k1j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j3_blo = bitcast <8 x i32> %g1k1j3_lo8 to <16 x half>
  %g1k1j3_bhi = bitcast <8 x i32> %g1k1j3_hi8 to <16 x half>
  %g1k1j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j3_blo, <8 x float> %g1k0j3_res)
  %g1k1j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j3_bhi, <8 x float> %g1k1j3_w0)
  br label %g1k1j3_join
g1k1j3_skip:
  br label %g1k1j3_join
g1k1j3_join:
  %g1k1j3_res = phi <8 x float> [ %g1k1j3_w1, %g1k1j3_act ], [ %g1k0j3_res, %g1k1j3_skip ]
  br i1 %jlgt4, label %g1k1j4_act, label %g1k1j4_skip
g1k1j4_act:
  %g1k1j4_idx0 = add i32 %sub_lane, 580
  %g1k1j4_b0 = shl i32 %g1k1j4_idx0, 4
  %g1k1j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j4_b0
  %g1k1j4_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j4_p0, align 16
  %g1k1j4_idx1 = add i32 %sub_lane, 709
  %g1k1j4_b1 = shl i32 %g1k1j4_idx1, 4
  %g1k1j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j4_b1
  %g1k1j4_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j4_p1, align 16
  %g1k1j4_idx2 = add i32 %sub_lane, 838
  %g1k1j4_b2 = shl i32 %g1k1j4_idx2, 4
  %g1k1j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j4_b2
  %g1k1j4_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j4_p2, align 16
  %g1k1j4_idx3 = add i32 %sub_lane, 967
  %g1k1j4_b3 = shl i32 %g1k1j4_idx3, 4
  %g1k1j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j4_b3
  %g1k1j4_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j4_p3, align 16
  %g1k1j4_lo8 = shufflevector <4 x i32> %g1k1j4_v0, <4 x i32> %g1k1j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j4_hi8 = shufflevector <4 x i32> %g1k1j4_v2, <4 x i32> %g1k1j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j4_blo = bitcast <8 x i32> %g1k1j4_lo8 to <16 x half>
  %g1k1j4_bhi = bitcast <8 x i32> %g1k1j4_hi8 to <16 x half>
  %g1k1j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j4_blo, <8 x float> %g1k0j4_res)
  %g1k1j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j4_bhi, <8 x float> %g1k1j4_w0)
  br label %g1k1j4_join
g1k1j4_skip:
  br label %g1k1j4_join
g1k1j4_join:
  %g1k1j4_res = phi <8 x float> [ %g1k1j4_w1, %g1k1j4_act ], [ %g1k0j4_res, %g1k1j4_skip ]
  br i1 %jlgt5, label %g1k1j5_act, label %g1k1j5_skip
g1k1j5_act:
  %g1k1j5_idx0 = add i32 %sub_lane, 596
  %g1k1j5_b0 = shl i32 %g1k1j5_idx0, 4
  %g1k1j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j5_b0
  %g1k1j5_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j5_p0, align 16
  %g1k1j5_idx1 = add i32 %sub_lane, 725
  %g1k1j5_b1 = shl i32 %g1k1j5_idx1, 4
  %g1k1j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j5_b1
  %g1k1j5_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j5_p1, align 16
  %g1k1j5_idx2 = add i32 %sub_lane, 854
  %g1k1j5_b2 = shl i32 %g1k1j5_idx2, 4
  %g1k1j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j5_b2
  %g1k1j5_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j5_p2, align 16
  %g1k1j5_idx3 = add i32 %sub_lane, 983
  %g1k1j5_b3 = shl i32 %g1k1j5_idx3, 4
  %g1k1j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j5_b3
  %g1k1j5_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j5_p3, align 16
  %g1k1j5_lo8 = shufflevector <4 x i32> %g1k1j5_v0, <4 x i32> %g1k1j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j5_hi8 = shufflevector <4 x i32> %g1k1j5_v2, <4 x i32> %g1k1j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j5_blo = bitcast <8 x i32> %g1k1j5_lo8 to <16 x half>
  %g1k1j5_bhi = bitcast <8 x i32> %g1k1j5_hi8 to <16 x half>
  %g1k1j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j5_blo, <8 x float> %g1k0j5_res)
  %g1k1j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j5_bhi, <8 x float> %g1k1j5_w0)
  br label %g1k1j5_join
g1k1j5_skip:
  br label %g1k1j5_join
g1k1j5_join:
  %g1k1j5_res = phi <8 x float> [ %g1k1j5_w1, %g1k1j5_act ], [ %g1k0j5_res, %g1k1j5_skip ]
  br i1 %jlgt6, label %g1k1j6_act, label %g1k1j6_skip
g1k1j6_act:
  %g1k1j6_idx0 = add i32 %sub_lane, 612
  %g1k1j6_b0 = shl i32 %g1k1j6_idx0, 4
  %g1k1j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j6_b0
  %g1k1j6_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j6_p0, align 16
  %g1k1j6_idx1 = add i32 %sub_lane, 741
  %g1k1j6_b1 = shl i32 %g1k1j6_idx1, 4
  %g1k1j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j6_b1
  %g1k1j6_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j6_p1, align 16
  %g1k1j6_idx2 = add i32 %sub_lane, 870
  %g1k1j6_b2 = shl i32 %g1k1j6_idx2, 4
  %g1k1j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j6_b2
  %g1k1j6_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j6_p2, align 16
  %g1k1j6_idx3 = add i32 %sub_lane, 999
  %g1k1j6_b3 = shl i32 %g1k1j6_idx3, 4
  %g1k1j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j6_b3
  %g1k1j6_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j6_p3, align 16
  %g1k1j6_lo8 = shufflevector <4 x i32> %g1k1j6_v0, <4 x i32> %g1k1j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j6_hi8 = shufflevector <4 x i32> %g1k1j6_v2, <4 x i32> %g1k1j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j6_blo = bitcast <8 x i32> %g1k1j6_lo8 to <16 x half>
  %g1k1j6_bhi = bitcast <8 x i32> %g1k1j6_hi8 to <16 x half>
  %g1k1j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j6_blo, <8 x float> %g1k0j6_res)
  %g1k1j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j6_bhi, <8 x float> %g1k1j6_w0)
  br label %g1k1j6_join
g1k1j6_skip:
  br label %g1k1j6_join
g1k1j6_join:
  %g1k1j6_res = phi <8 x float> [ %g1k1j6_w1, %g1k1j6_act ], [ %g1k0j6_res, %g1k1j6_skip ]
  br i1 %jlgt7, label %g1k1j7_act, label %g1k1j7_skip
g1k1j7_act:
  %g1k1j7_idx0 = add i32 %sub_lane, 628
  %g1k1j7_b0 = shl i32 %g1k1j7_idx0, 4
  %g1k1j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j7_b0
  %g1k1j7_v0 = load <4 x i32>, ptr addrspace(3) %g1k1j7_p0, align 16
  %g1k1j7_idx1 = add i32 %sub_lane, 757
  %g1k1j7_b1 = shl i32 %g1k1j7_idx1, 4
  %g1k1j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j7_b1
  %g1k1j7_v1 = load <4 x i32>, ptr addrspace(3) %g1k1j7_p1, align 16
  %g1k1j7_idx2 = add i32 %sub_lane, 886
  %g1k1j7_b2 = shl i32 %g1k1j7_idx2, 4
  %g1k1j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j7_b2
  %g1k1j7_v2 = load <4 x i32>, ptr addrspace(3) %g1k1j7_p2, align 16
  %g1k1j7_idx3 = add i32 %sub_lane, 1015
  %g1k1j7_b3 = shl i32 %g1k1j7_idx3, 4
  %g1k1j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g1k1j7_b3
  %g1k1j7_v3 = load <4 x i32>, ptr addrspace(3) %g1k1j7_p3, align 16
  %g1k1j7_lo8 = shufflevector <4 x i32> %g1k1j7_v0, <4 x i32> %g1k1j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j7_hi8 = shufflevector <4 x i32> %g1k1j7_v2, <4 x i32> %g1k1j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g1k1j7_blo = bitcast <8 x i32> %g1k1j7_lo8 to <16 x half>
  %g1k1j7_bhi = bitcast <8 x i32> %g1k1j7_hi8 to <16 x half>
  %g1k1j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_alo, <16 x half> %g1k1j7_blo, <8 x float> %g1k0j7_res)
  %g1k1j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g1k1_ahi, <16 x half> %g1k1j7_bhi, <8 x float> %g1k1j7_w0)
  br label %g1k1j7_join
g1k1j7_skip:
  br label %g1k1j7_join
g1k1j7_join:
  %g1k1j7_res = phi <8 x float> [ %g1k1j7_w1, %g1k1j7_act ], [ %g1k0j7_res, %g1k1j7_skip ]
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %g2_h0 = extractelement <4 x i32> %raw_hdr, i32 0
  %g2_h1 = extractelement <4 x i32> %raw_hdr, i32 1
  %g2_h2 = extractelement <4 x i32> %raw_hdr, i32 2
  %g2_h3 = extractelement <4 x i32> %raw_hdr, i32 3
  %g2_sb32 = add i32 %f_c, 4
  %g2_sb3 = and i32 %g2_sb32, 3
  %g2_sh = shl i32 %g2_sb3, 3
  %g2_scb = lshr i32 %g2_h1, %g2_sh
  %g2_mnb = lshr i32 %g2_h2, %g2_sh
  %g2_pk = lshr i32 %g2_h3, %g2_sh
  %g2_sclo = and i32 %g2_scb, 63
  %g2_mnlo = and i32 %g2_mnb, 63
  %g2_pklo = and i32 %g2_pk, 15
  %g2_sctop = and i32 %g2_scb, 192
  %g2_sctop2 = lshr i32 %g2_sctop, 2
  %g2_schi = or i32 %g2_pklo, %g2_sctop2
  %g2_pkhi4 = lshr i32 %g2_pk, 4
  %g2_pkhi = and i32 %g2_pkhi4, 15
  %g2_mntop = and i32 %g2_mnb, 192
  %g2_mntop2 = lshr i32 %g2_mntop, 2
  %g2_mnhi = or i32 %g2_pkhi, %g2_mntop2
  %g2_ishi = icmp uge i32 %g2_sb32, 4
  %g2_sci = select i1 %g2_ishi, i32 %g2_schi, i32 %g2_sclo
  %g2_mni = select i1 %g2_ishi, i32 %g2_mnhi, i32 %g2_mnlo
  %g2_d16 = trunc i32 %g2_h0 to i16
  %g2_dh = bitcast i16 %g2_d16 to half
  %g2_df = fpext half %g2_dh to float
  %g2_h0hi = lshr i32 %g2_h0, 16
  %g2_dm16 = trunc i32 %g2_h0hi to i16
  %g2_dmh = bitcast i16 %g2_dm16 to half
  %g2_dmf = fpext half %g2_dmh to float
  %g2_scf = uitofp i32 %g2_sci to float
  %g2_mnf = uitofp i32 %g2_mni to float
  %g2_scalef = fmul float %g2_df, %g2_scf
  %g2_offf = fmul float %g2_dmf, %g2_mnf
  %g2_negoff = fneg float %g2_offf
  %g2_scalelv = select i1 %r_live, float %g2_scalef, float 0.0
  %g2_biaslv = select i1 %r_live, float %g2_negoff, float 0.0
  %g2_sch = fptrunc float %g2_scalelv to half
  %g2_bh = fptrunc float %g2_biaslv to half
  %g2_v0 = insertelement <2 x half> poison, half %g2_sch, i32 0
  %g2_v1 = insertelement <2 x half> %g2_v0, half %g2_bh, i32 1
  %g2_scale = bitcast <2 x half> %g2_v1 to i32
  store <4 x i32> %pf1_ad0, ptr addrspace(3) %asptr0, align 16
  store <4 x i32> %pf1_ad1, ptr addrspace(3) %asptr1, align 16
  store <4 x i32> %pf1_ad2, ptr addrspace(3) %asptr2, align 16
  store <4 x i32> %pf1_ad3, ptr addrspace(3) %asptr3, align 16
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %stg2 = add i32 %sb4, 3
  %pf2_stb = mul i32 %stg2, 128
  %pf2_st64 = zext i32 %pf2_stb to i64
  br i1 %alive0, label %pf2_a0_ld, label %pf2_a0_sk
pf2_a0_ld:
  %pf2_aptr0 = getelementptr i8, ptr addrspace(1) %aptr0, i64 %pf2_st64
  %pf2_ald0 = load <4 x i32>, ptr addrspace(1) %pf2_aptr0, align 16
  br label %pf2_a0_join
pf2_a0_sk:
  br label %pf2_a0_join
pf2_a0_join:
  %pf2_ad0 = phi <4 x i32> [ %pf2_ald0, %pf2_a0_ld ], [ zeroinitializer, %pf2_a0_sk ]
  br i1 %alive1, label %pf2_a1_ld, label %pf2_a1_sk
pf2_a1_ld:
  %pf2_aptr1 = getelementptr i8, ptr addrspace(1) %aptr1, i64 %pf2_st64
  %pf2_ald1 = load <4 x i32>, ptr addrspace(1) %pf2_aptr1, align 16
  br label %pf2_a1_join
pf2_a1_sk:
  br label %pf2_a1_join
pf2_a1_join:
  %pf2_ad1 = phi <4 x i32> [ %pf2_ald1, %pf2_a1_ld ], [ zeroinitializer, %pf2_a1_sk ]
  br i1 %alive2, label %pf2_a2_ld, label %pf2_a2_sk
pf2_a2_ld:
  %pf2_aptr2 = getelementptr i8, ptr addrspace(1) %aptr2, i64 %pf2_st64
  %pf2_ald2 = load <4 x i32>, ptr addrspace(1) %pf2_aptr2, align 16
  br label %pf2_a2_join
pf2_a2_sk:
  br label %pf2_a2_join
pf2_a2_join:
  %pf2_ad2 = phi <4 x i32> [ %pf2_ald2, %pf2_a2_ld ], [ zeroinitializer, %pf2_a2_sk ]
  br i1 %alive3, label %pf2_a3_ld, label %pf2_a3_sk
pf2_a3_ld:
  %pf2_aptr3 = getelementptr i8, ptr addrspace(1) %aptr3, i64 %pf2_st64
  %pf2_ald3 = load <4 x i32>, ptr addrspace(1) %pf2_aptr3, align 16
  br label %pf2_a3_join
pf2_a3_sk:
  br label %pf2_a3_join
pf2_a3_join:
  %pf2_ad3 = phi <4 x i32> [ %pf2_ald3, %pf2_a3_ld ], [ zeroinitializer, %pf2_a3_sk ]
  br label %pf2_done
pf2_done:
  %g2_peer_scale = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2_scale, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2_qhw0 = extractelement <4 x i32> %raw_qh, i32 0
  %g2_qhw1 = extractelement <4 x i32> %raw_qh, i32 1
  %g2_qhw2 = extractelement <4 x i32> %raw_qh, i32 2
  %g2_qhw3 = extractelement <4 x i32> %raw_qh, i32 3
  %g2k0_eq = icmp eq i32 %f_c, 0
  %g2k0_sb = select i1 %g2k0_eq, i32 %g2_scale, i32 %g2_peer_scale
  %g2k0_sbh = bitcast i32 %g2k0_sb to <2 x half>
  %g2k0_s2 = shufflevector <2 x half> %g2k0_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g2k0_b2 = shufflevector <2 x half> %g2k0_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g2k0_w0 = extractelement <4 x i32> %raw_code2, i32 0
  %g2k0_n0 = and i32 %g2k0_w0, 252645135
  %g2k0_qhs0 = lshr i32 %g2_qhw0, 4
  %g2k0_qhm0 = and i32 %g2k0_qhs0, 16843009
  %g2k0_qhsh0 = shl i32 %g2k0_qhm0, 4
  %g2k0_cw0 = or i32 %g2k0_n0, %g2k0_qhsh0
  %g2k0_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw0, i32 1684300900, i32 17104900)
  %g2k0_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw0, i32 1684300900, i32 50790918)
  %g2k0_p0h0 = bitcast i32 %g2k0_p0_0 to <2 x half>
  %g2k0_p1h0 = bitcast i32 %g2k0_p1_0 to <2 x half>
  %g2k0_q0_0 = fadd <2 x half> %g2k0_p0h0, %magic2
  %g2k0_q1_0 = fadd <2 x half> %g2k0_p1h0, %magic2
  %g2k0_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q0_0, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q1_0, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_u0_0 = bitcast <2 x half> %g2k0_h0_0 to i32
  %g2k0_u1_0 = bitcast <2 x half> %g2k0_h1_0 to i32
  %g2k0_a0_0 = insertelement <8 x i32> poison, i32 %g2k0_u0_0, i32 0
  %g2k0_a1_0 = insertelement <8 x i32> %g2k0_a0_0, i32 %g2k0_u1_0, i32 1
  %g2k0_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_p0s_0 = insertelement <8 x i32> poison, i32 %g2k0_pu0_0, i32 0
  %g2k0_p1s_0 = insertelement <8 x i32> %g2k0_p0s_0, i32 %g2k0_pu1_0, i32 1
  %g2k0_w1 = extractelement <4 x i32> %raw_code2, i32 1
  %g2k0_n1 = and i32 %g2k0_w1, 252645135
  %g2k0_qhs1 = lshr i32 %g2_qhw1, 4
  %g2k0_qhm1 = and i32 %g2k0_qhs1, 16843009
  %g2k0_qhsh1 = shl i32 %g2k0_qhm1, 4
  %g2k0_cw1 = or i32 %g2k0_n1, %g2k0_qhsh1
  %g2k0_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw1, i32 1684300900, i32 17104900)
  %g2k0_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw1, i32 1684300900, i32 50790918)
  %g2k0_p0h1 = bitcast i32 %g2k0_p0_1 to <2 x half>
  %g2k0_p1h1 = bitcast i32 %g2k0_p1_1 to <2 x half>
  %g2k0_q0_1 = fadd <2 x half> %g2k0_p0h1, %magic2
  %g2k0_q1_1 = fadd <2 x half> %g2k0_p1h1, %magic2
  %g2k0_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q0_1, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q1_1, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_u0_1 = bitcast <2 x half> %g2k0_h0_1 to i32
  %g2k0_u1_1 = bitcast <2 x half> %g2k0_h1_1 to i32
  %g2k0_a0_1 = insertelement <8 x i32> %g2k0_a1_0, i32 %g2k0_u0_1, i32 2
  %g2k0_a1_1 = insertelement <8 x i32> %g2k0_a0_1, i32 %g2k0_u1_1, i32 3
  %g2k0_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_p0s_1 = insertelement <8 x i32> %g2k0_p1s_0, i32 %g2k0_pu0_1, i32 2
  %g2k0_p1s_1 = insertelement <8 x i32> %g2k0_p0s_1, i32 %g2k0_pu1_1, i32 3
  %g2k0_w2 = extractelement <4 x i32> %raw_code2, i32 2
  %g2k0_n2 = and i32 %g2k0_w2, 252645135
  %g2k0_qhs2 = lshr i32 %g2_qhw2, 4
  %g2k0_qhm2 = and i32 %g2k0_qhs2, 16843009
  %g2k0_qhsh2 = shl i32 %g2k0_qhm2, 4
  %g2k0_cw2 = or i32 %g2k0_n2, %g2k0_qhsh2
  %g2k0_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw2, i32 1684300900, i32 17104900)
  %g2k0_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw2, i32 1684300900, i32 50790918)
  %g2k0_p0h2 = bitcast i32 %g2k0_p0_2 to <2 x half>
  %g2k0_p1h2 = bitcast i32 %g2k0_p1_2 to <2 x half>
  %g2k0_q0_2 = fadd <2 x half> %g2k0_p0h2, %magic2
  %g2k0_q1_2 = fadd <2 x half> %g2k0_p1h2, %magic2
  %g2k0_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q0_2, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q1_2, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_u0_2 = bitcast <2 x half> %g2k0_h0_2 to i32
  %g2k0_u1_2 = bitcast <2 x half> %g2k0_h1_2 to i32
  %g2k0_a0_2 = insertelement <8 x i32> %g2k0_a1_1, i32 %g2k0_u0_2, i32 4
  %g2k0_a1_2 = insertelement <8 x i32> %g2k0_a0_2, i32 %g2k0_u1_2, i32 5
  %g2k0_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_p0s_2 = insertelement <8 x i32> %g2k0_p1s_1, i32 %g2k0_pu0_2, i32 4
  %g2k0_p1s_2 = insertelement <8 x i32> %g2k0_p0s_2, i32 %g2k0_pu1_2, i32 5
  %g2k0_w3 = extractelement <4 x i32> %raw_code2, i32 3
  %g2k0_n3 = and i32 %g2k0_w3, 252645135
  %g2k0_qhs3 = lshr i32 %g2_qhw3, 4
  %g2k0_qhm3 = and i32 %g2k0_qhs3, 16843009
  %g2k0_qhsh3 = shl i32 %g2k0_qhm3, 4
  %g2k0_cw3 = or i32 %g2k0_n3, %g2k0_qhsh3
  %g2k0_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw3, i32 1684300900, i32 17104900)
  %g2k0_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g2k0_cw3, i32 1684300900, i32 50790918)
  %g2k0_p0h3 = bitcast i32 %g2k0_p0_3 to <2 x half>
  %g2k0_p1h3 = bitcast i32 %g2k0_p1_3 to <2 x half>
  %g2k0_q0_3 = fadd <2 x half> %g2k0_p0h3, %magic2
  %g2k0_q1_3 = fadd <2 x half> %g2k0_p1h3, %magic2
  %g2k0_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q0_3, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k0_q1_3, <2 x half> %g2k0_s2, <2 x half> %g2k0_b2)
  %g2k0_u0_3 = bitcast <2 x half> %g2k0_h0_3 to i32
  %g2k0_u1_3 = bitcast <2 x half> %g2k0_h1_3 to i32
  %g2k0_a0_3 = insertelement <8 x i32> %g2k0_a1_2, i32 %g2k0_u0_3, i32 6
  %g2k0_a1_3 = insertelement <8 x i32> %g2k0_a0_3, i32 %g2k0_u1_3, i32 7
  %g2k0_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k0_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k0_p0s_3 = insertelement <8 x i32> %g2k0_p1s_2, i32 %g2k0_pu0_3, i32 6
  %g2k0_p1s_3 = insertelement <8 x i32> %g2k0_p0s_3, i32 %g2k0_pu1_3, i32 7
  %g2k0_alo = bitcast <8 x i32> %g2k0_a1_3 to <16 x half>
  %g2k0_ahi = bitcast <8 x i32> %g2k0_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g2k0j0_act, label %g2k0j0_skip
g2k0j0_act:
  %g2k0j0_idx0 = add i32 %sub_lane, 0
  %g2k0j0_b0 = shl i32 %g2k0j0_idx0, 4
  %g2k0j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j0_b0
  %g2k0j0_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j0_p0, align 16
  %g2k0j0_idx1 = add i32 %sub_lane, 129
  %g2k0j0_b1 = shl i32 %g2k0j0_idx1, 4
  %g2k0j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j0_b1
  %g2k0j0_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j0_p1, align 16
  %g2k0j0_idx2 = add i32 %sub_lane, 258
  %g2k0j0_b2 = shl i32 %g2k0j0_idx2, 4
  %g2k0j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j0_b2
  %g2k0j0_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j0_p2, align 16
  %g2k0j0_idx3 = add i32 %sub_lane, 387
  %g2k0j0_b3 = shl i32 %g2k0j0_idx3, 4
  %g2k0j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j0_b3
  %g2k0j0_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j0_p3, align 16
  %g2k0j0_lo8 = shufflevector <4 x i32> %g2k0j0_v0, <4 x i32> %g2k0j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j0_hi8 = shufflevector <4 x i32> %g2k0j0_v2, <4 x i32> %g2k0j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j0_blo = bitcast <8 x i32> %g2k0j0_lo8 to <16 x half>
  %g2k0j0_bhi = bitcast <8 x i32> %g2k0j0_hi8 to <16 x half>
  %g2k0j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j0_blo, <8 x float> %g1k1j0_res)
  %g2k0j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j0_bhi, <8 x float> %g2k0j0_w0)
  br label %g2k0j0_join
g2k0j0_skip:
  br label %g2k0j0_join
g2k0j0_join:
  %g2k0j0_res = phi <8 x float> [ %g2k0j0_w1, %g2k0j0_act ], [ %g1k1j0_res, %g2k0j0_skip ]
  br i1 %jlgt1, label %g2k0j1_act, label %g2k0j1_skip
g2k0j1_act:
  %g2k0j1_idx0 = add i32 %sub_lane, 16
  %g2k0j1_b0 = shl i32 %g2k0j1_idx0, 4
  %g2k0j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j1_b0
  %g2k0j1_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j1_p0, align 16
  %g2k0j1_idx1 = add i32 %sub_lane, 145
  %g2k0j1_b1 = shl i32 %g2k0j1_idx1, 4
  %g2k0j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j1_b1
  %g2k0j1_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j1_p1, align 16
  %g2k0j1_idx2 = add i32 %sub_lane, 274
  %g2k0j1_b2 = shl i32 %g2k0j1_idx2, 4
  %g2k0j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j1_b2
  %g2k0j1_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j1_p2, align 16
  %g2k0j1_idx3 = add i32 %sub_lane, 403
  %g2k0j1_b3 = shl i32 %g2k0j1_idx3, 4
  %g2k0j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j1_b3
  %g2k0j1_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j1_p3, align 16
  %g2k0j1_lo8 = shufflevector <4 x i32> %g2k0j1_v0, <4 x i32> %g2k0j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j1_hi8 = shufflevector <4 x i32> %g2k0j1_v2, <4 x i32> %g2k0j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j1_blo = bitcast <8 x i32> %g2k0j1_lo8 to <16 x half>
  %g2k0j1_bhi = bitcast <8 x i32> %g2k0j1_hi8 to <16 x half>
  %g2k0j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j1_blo, <8 x float> %g1k1j1_res)
  %g2k0j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j1_bhi, <8 x float> %g2k0j1_w0)
  br label %g2k0j1_join
g2k0j1_skip:
  br label %g2k0j1_join
g2k0j1_join:
  %g2k0j1_res = phi <8 x float> [ %g2k0j1_w1, %g2k0j1_act ], [ %g1k1j1_res, %g2k0j1_skip ]
  br i1 %jlgt2, label %g2k0j2_act, label %g2k0j2_skip
g2k0j2_act:
  %g2k0j2_idx0 = add i32 %sub_lane, 32
  %g2k0j2_b0 = shl i32 %g2k0j2_idx0, 4
  %g2k0j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j2_b0
  %g2k0j2_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j2_p0, align 16
  %g2k0j2_idx1 = add i32 %sub_lane, 161
  %g2k0j2_b1 = shl i32 %g2k0j2_idx1, 4
  %g2k0j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j2_b1
  %g2k0j2_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j2_p1, align 16
  %g2k0j2_idx2 = add i32 %sub_lane, 290
  %g2k0j2_b2 = shl i32 %g2k0j2_idx2, 4
  %g2k0j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j2_b2
  %g2k0j2_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j2_p2, align 16
  %g2k0j2_idx3 = add i32 %sub_lane, 419
  %g2k0j2_b3 = shl i32 %g2k0j2_idx3, 4
  %g2k0j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j2_b3
  %g2k0j2_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j2_p3, align 16
  %g2k0j2_lo8 = shufflevector <4 x i32> %g2k0j2_v0, <4 x i32> %g2k0j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j2_hi8 = shufflevector <4 x i32> %g2k0j2_v2, <4 x i32> %g2k0j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j2_blo = bitcast <8 x i32> %g2k0j2_lo8 to <16 x half>
  %g2k0j2_bhi = bitcast <8 x i32> %g2k0j2_hi8 to <16 x half>
  %g2k0j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j2_blo, <8 x float> %g1k1j2_res)
  %g2k0j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j2_bhi, <8 x float> %g2k0j2_w0)
  br label %g2k0j2_join
g2k0j2_skip:
  br label %g2k0j2_join
g2k0j2_join:
  %g2k0j2_res = phi <8 x float> [ %g2k0j2_w1, %g2k0j2_act ], [ %g1k1j2_res, %g2k0j2_skip ]
  br i1 %jlgt3, label %g2k0j3_act, label %g2k0j3_skip
g2k0j3_act:
  %g2k0j3_idx0 = add i32 %sub_lane, 48
  %g2k0j3_b0 = shl i32 %g2k0j3_idx0, 4
  %g2k0j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j3_b0
  %g2k0j3_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j3_p0, align 16
  %g2k0j3_idx1 = add i32 %sub_lane, 177
  %g2k0j3_b1 = shl i32 %g2k0j3_idx1, 4
  %g2k0j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j3_b1
  %g2k0j3_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j3_p1, align 16
  %g2k0j3_idx2 = add i32 %sub_lane, 306
  %g2k0j3_b2 = shl i32 %g2k0j3_idx2, 4
  %g2k0j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j3_b2
  %g2k0j3_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j3_p2, align 16
  %g2k0j3_idx3 = add i32 %sub_lane, 435
  %g2k0j3_b3 = shl i32 %g2k0j3_idx3, 4
  %g2k0j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j3_b3
  %g2k0j3_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j3_p3, align 16
  %g2k0j3_lo8 = shufflevector <4 x i32> %g2k0j3_v0, <4 x i32> %g2k0j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j3_hi8 = shufflevector <4 x i32> %g2k0j3_v2, <4 x i32> %g2k0j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j3_blo = bitcast <8 x i32> %g2k0j3_lo8 to <16 x half>
  %g2k0j3_bhi = bitcast <8 x i32> %g2k0j3_hi8 to <16 x half>
  %g2k0j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j3_blo, <8 x float> %g1k1j3_res)
  %g2k0j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j3_bhi, <8 x float> %g2k0j3_w0)
  br label %g2k0j3_join
g2k0j3_skip:
  br label %g2k0j3_join
g2k0j3_join:
  %g2k0j3_res = phi <8 x float> [ %g2k0j3_w1, %g2k0j3_act ], [ %g1k1j3_res, %g2k0j3_skip ]
  br i1 %jlgt4, label %g2k0j4_act, label %g2k0j4_skip
g2k0j4_act:
  %g2k0j4_idx0 = add i32 %sub_lane, 64
  %g2k0j4_b0 = shl i32 %g2k0j4_idx0, 4
  %g2k0j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j4_b0
  %g2k0j4_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j4_p0, align 16
  %g2k0j4_idx1 = add i32 %sub_lane, 193
  %g2k0j4_b1 = shl i32 %g2k0j4_idx1, 4
  %g2k0j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j4_b1
  %g2k0j4_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j4_p1, align 16
  %g2k0j4_idx2 = add i32 %sub_lane, 322
  %g2k0j4_b2 = shl i32 %g2k0j4_idx2, 4
  %g2k0j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j4_b2
  %g2k0j4_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j4_p2, align 16
  %g2k0j4_idx3 = add i32 %sub_lane, 451
  %g2k0j4_b3 = shl i32 %g2k0j4_idx3, 4
  %g2k0j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j4_b3
  %g2k0j4_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j4_p3, align 16
  %g2k0j4_lo8 = shufflevector <4 x i32> %g2k0j4_v0, <4 x i32> %g2k0j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j4_hi8 = shufflevector <4 x i32> %g2k0j4_v2, <4 x i32> %g2k0j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j4_blo = bitcast <8 x i32> %g2k0j4_lo8 to <16 x half>
  %g2k0j4_bhi = bitcast <8 x i32> %g2k0j4_hi8 to <16 x half>
  %g2k0j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j4_blo, <8 x float> %g1k1j4_res)
  %g2k0j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j4_bhi, <8 x float> %g2k0j4_w0)
  br label %g2k0j4_join
g2k0j4_skip:
  br label %g2k0j4_join
g2k0j4_join:
  %g2k0j4_res = phi <8 x float> [ %g2k0j4_w1, %g2k0j4_act ], [ %g1k1j4_res, %g2k0j4_skip ]
  br i1 %jlgt5, label %g2k0j5_act, label %g2k0j5_skip
g2k0j5_act:
  %g2k0j5_idx0 = add i32 %sub_lane, 80
  %g2k0j5_b0 = shl i32 %g2k0j5_idx0, 4
  %g2k0j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j5_b0
  %g2k0j5_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j5_p0, align 16
  %g2k0j5_idx1 = add i32 %sub_lane, 209
  %g2k0j5_b1 = shl i32 %g2k0j5_idx1, 4
  %g2k0j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j5_b1
  %g2k0j5_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j5_p1, align 16
  %g2k0j5_idx2 = add i32 %sub_lane, 338
  %g2k0j5_b2 = shl i32 %g2k0j5_idx2, 4
  %g2k0j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j5_b2
  %g2k0j5_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j5_p2, align 16
  %g2k0j5_idx3 = add i32 %sub_lane, 467
  %g2k0j5_b3 = shl i32 %g2k0j5_idx3, 4
  %g2k0j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j5_b3
  %g2k0j5_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j5_p3, align 16
  %g2k0j5_lo8 = shufflevector <4 x i32> %g2k0j5_v0, <4 x i32> %g2k0j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j5_hi8 = shufflevector <4 x i32> %g2k0j5_v2, <4 x i32> %g2k0j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j5_blo = bitcast <8 x i32> %g2k0j5_lo8 to <16 x half>
  %g2k0j5_bhi = bitcast <8 x i32> %g2k0j5_hi8 to <16 x half>
  %g2k0j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j5_blo, <8 x float> %g1k1j5_res)
  %g2k0j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j5_bhi, <8 x float> %g2k0j5_w0)
  br label %g2k0j5_join
g2k0j5_skip:
  br label %g2k0j5_join
g2k0j5_join:
  %g2k0j5_res = phi <8 x float> [ %g2k0j5_w1, %g2k0j5_act ], [ %g1k1j5_res, %g2k0j5_skip ]
  br i1 %jlgt6, label %g2k0j6_act, label %g2k0j6_skip
g2k0j6_act:
  %g2k0j6_idx0 = add i32 %sub_lane, 96
  %g2k0j6_b0 = shl i32 %g2k0j6_idx0, 4
  %g2k0j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j6_b0
  %g2k0j6_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j6_p0, align 16
  %g2k0j6_idx1 = add i32 %sub_lane, 225
  %g2k0j6_b1 = shl i32 %g2k0j6_idx1, 4
  %g2k0j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j6_b1
  %g2k0j6_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j6_p1, align 16
  %g2k0j6_idx2 = add i32 %sub_lane, 354
  %g2k0j6_b2 = shl i32 %g2k0j6_idx2, 4
  %g2k0j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j6_b2
  %g2k0j6_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j6_p2, align 16
  %g2k0j6_idx3 = add i32 %sub_lane, 483
  %g2k0j6_b3 = shl i32 %g2k0j6_idx3, 4
  %g2k0j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j6_b3
  %g2k0j6_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j6_p3, align 16
  %g2k0j6_lo8 = shufflevector <4 x i32> %g2k0j6_v0, <4 x i32> %g2k0j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j6_hi8 = shufflevector <4 x i32> %g2k0j6_v2, <4 x i32> %g2k0j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j6_blo = bitcast <8 x i32> %g2k0j6_lo8 to <16 x half>
  %g2k0j6_bhi = bitcast <8 x i32> %g2k0j6_hi8 to <16 x half>
  %g2k0j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j6_blo, <8 x float> %g1k1j6_res)
  %g2k0j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j6_bhi, <8 x float> %g2k0j6_w0)
  br label %g2k0j6_join
g2k0j6_skip:
  br label %g2k0j6_join
g2k0j6_join:
  %g2k0j6_res = phi <8 x float> [ %g2k0j6_w1, %g2k0j6_act ], [ %g1k1j6_res, %g2k0j6_skip ]
  br i1 %jlgt7, label %g2k0j7_act, label %g2k0j7_skip
g2k0j7_act:
  %g2k0j7_idx0 = add i32 %sub_lane, 112
  %g2k0j7_b0 = shl i32 %g2k0j7_idx0, 4
  %g2k0j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j7_b0
  %g2k0j7_v0 = load <4 x i32>, ptr addrspace(3) %g2k0j7_p0, align 16
  %g2k0j7_idx1 = add i32 %sub_lane, 241
  %g2k0j7_b1 = shl i32 %g2k0j7_idx1, 4
  %g2k0j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j7_b1
  %g2k0j7_v1 = load <4 x i32>, ptr addrspace(3) %g2k0j7_p1, align 16
  %g2k0j7_idx2 = add i32 %sub_lane, 370
  %g2k0j7_b2 = shl i32 %g2k0j7_idx2, 4
  %g2k0j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j7_b2
  %g2k0j7_v2 = load <4 x i32>, ptr addrspace(3) %g2k0j7_p2, align 16
  %g2k0j7_idx3 = add i32 %sub_lane, 499
  %g2k0j7_b3 = shl i32 %g2k0j7_idx3, 4
  %g2k0j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k0j7_b3
  %g2k0j7_v3 = load <4 x i32>, ptr addrspace(3) %g2k0j7_p3, align 16
  %g2k0j7_lo8 = shufflevector <4 x i32> %g2k0j7_v0, <4 x i32> %g2k0j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j7_hi8 = shufflevector <4 x i32> %g2k0j7_v2, <4 x i32> %g2k0j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k0j7_blo = bitcast <8 x i32> %g2k0j7_lo8 to <16 x half>
  %g2k0j7_bhi = bitcast <8 x i32> %g2k0j7_hi8 to <16 x half>
  %g2k0j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_alo, <16 x half> %g2k0j7_blo, <8 x float> %g1k1j7_res)
  %g2k0j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k0_ahi, <16 x half> %g2k0j7_bhi, <8 x float> %g2k0j7_w0)
  br label %g2k0j7_join
g2k0j7_skip:
  br label %g2k0j7_join
g2k0j7_join:
  %g2k0j7_res = phi <8 x float> [ %g2k0j7_w1, %g2k0j7_act ], [ %g1k1j7_res, %g2k0j7_skip ]
  %g2k1_eq = icmp eq i32 %f_c, 1
  %g2k1_sb = select i1 %g2k1_eq, i32 %g2_scale, i32 %g2_peer_scale
  %g2k1_sbh = bitcast i32 %g2k1_sb to <2 x half>
  %g2k1_s2 = shufflevector <2 x half> %g2k1_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g2k1_b2 = shufflevector <2 x half> %g2k1_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g2k1_w0 = extractelement <4 x i32> %raw_code2, i32 0
  %g2k1_ws0 = lshr i32 %g2k1_w0, 4
  %g2k1_n0 = and i32 %g2k1_ws0, 252645135
  %g2k1_qhs0 = lshr i32 %g2_qhw0, 5
  %g2k1_qhm0 = and i32 %g2k1_qhs0, 16843009
  %g2k1_qhsh0 = shl i32 %g2k1_qhm0, 4
  %g2k1_cw0 = or i32 %g2k1_n0, %g2k1_qhsh0
  %g2k1_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw0, i32 1684300900, i32 17104900)
  %g2k1_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw0, i32 1684300900, i32 50790918)
  %g2k1_p0h0 = bitcast i32 %g2k1_p0_0 to <2 x half>
  %g2k1_p1h0 = bitcast i32 %g2k1_p1_0 to <2 x half>
  %g2k1_q0_0 = fadd <2 x half> %g2k1_p0h0, %magic2
  %g2k1_q1_0 = fadd <2 x half> %g2k1_p1h0, %magic2
  %g2k1_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q0_0, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q1_0, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_u0_0 = bitcast <2 x half> %g2k1_h0_0 to i32
  %g2k1_u1_0 = bitcast <2 x half> %g2k1_h1_0 to i32
  %g2k1_a0_0 = insertelement <8 x i32> poison, i32 %g2k1_u0_0, i32 0
  %g2k1_a1_0 = insertelement <8 x i32> %g2k1_a0_0, i32 %g2k1_u1_0, i32 1
  %g2k1_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_p0s_0 = insertelement <8 x i32> poison, i32 %g2k1_pu0_0, i32 0
  %g2k1_p1s_0 = insertelement <8 x i32> %g2k1_p0s_0, i32 %g2k1_pu1_0, i32 1
  %g2k1_w1 = extractelement <4 x i32> %raw_code2, i32 1
  %g2k1_ws1 = lshr i32 %g2k1_w1, 4
  %g2k1_n1 = and i32 %g2k1_ws1, 252645135
  %g2k1_qhs1 = lshr i32 %g2_qhw1, 5
  %g2k1_qhm1 = and i32 %g2k1_qhs1, 16843009
  %g2k1_qhsh1 = shl i32 %g2k1_qhm1, 4
  %g2k1_cw1 = or i32 %g2k1_n1, %g2k1_qhsh1
  %g2k1_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw1, i32 1684300900, i32 17104900)
  %g2k1_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw1, i32 1684300900, i32 50790918)
  %g2k1_p0h1 = bitcast i32 %g2k1_p0_1 to <2 x half>
  %g2k1_p1h1 = bitcast i32 %g2k1_p1_1 to <2 x half>
  %g2k1_q0_1 = fadd <2 x half> %g2k1_p0h1, %magic2
  %g2k1_q1_1 = fadd <2 x half> %g2k1_p1h1, %magic2
  %g2k1_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q0_1, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q1_1, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_u0_1 = bitcast <2 x half> %g2k1_h0_1 to i32
  %g2k1_u1_1 = bitcast <2 x half> %g2k1_h1_1 to i32
  %g2k1_a0_1 = insertelement <8 x i32> %g2k1_a1_0, i32 %g2k1_u0_1, i32 2
  %g2k1_a1_1 = insertelement <8 x i32> %g2k1_a0_1, i32 %g2k1_u1_1, i32 3
  %g2k1_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_p0s_1 = insertelement <8 x i32> %g2k1_p1s_0, i32 %g2k1_pu0_1, i32 2
  %g2k1_p1s_1 = insertelement <8 x i32> %g2k1_p0s_1, i32 %g2k1_pu1_1, i32 3
  %g2k1_w2 = extractelement <4 x i32> %raw_code2, i32 2
  %g2k1_ws2 = lshr i32 %g2k1_w2, 4
  %g2k1_n2 = and i32 %g2k1_ws2, 252645135
  %g2k1_qhs2 = lshr i32 %g2_qhw2, 5
  %g2k1_qhm2 = and i32 %g2k1_qhs2, 16843009
  %g2k1_qhsh2 = shl i32 %g2k1_qhm2, 4
  %g2k1_cw2 = or i32 %g2k1_n2, %g2k1_qhsh2
  %g2k1_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw2, i32 1684300900, i32 17104900)
  %g2k1_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw2, i32 1684300900, i32 50790918)
  %g2k1_p0h2 = bitcast i32 %g2k1_p0_2 to <2 x half>
  %g2k1_p1h2 = bitcast i32 %g2k1_p1_2 to <2 x half>
  %g2k1_q0_2 = fadd <2 x half> %g2k1_p0h2, %magic2
  %g2k1_q1_2 = fadd <2 x half> %g2k1_p1h2, %magic2
  %g2k1_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q0_2, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q1_2, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_u0_2 = bitcast <2 x half> %g2k1_h0_2 to i32
  %g2k1_u1_2 = bitcast <2 x half> %g2k1_h1_2 to i32
  %g2k1_a0_2 = insertelement <8 x i32> %g2k1_a1_1, i32 %g2k1_u0_2, i32 4
  %g2k1_a1_2 = insertelement <8 x i32> %g2k1_a0_2, i32 %g2k1_u1_2, i32 5
  %g2k1_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_p0s_2 = insertelement <8 x i32> %g2k1_p1s_1, i32 %g2k1_pu0_2, i32 4
  %g2k1_p1s_2 = insertelement <8 x i32> %g2k1_p0s_2, i32 %g2k1_pu1_2, i32 5
  %g2k1_w3 = extractelement <4 x i32> %raw_code2, i32 3
  %g2k1_ws3 = lshr i32 %g2k1_w3, 4
  %g2k1_n3 = and i32 %g2k1_ws3, 252645135
  %g2k1_qhs3 = lshr i32 %g2_qhw3, 5
  %g2k1_qhm3 = and i32 %g2k1_qhs3, 16843009
  %g2k1_qhsh3 = shl i32 %g2k1_qhm3, 4
  %g2k1_cw3 = or i32 %g2k1_n3, %g2k1_qhsh3
  %g2k1_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw3, i32 1684300900, i32 17104900)
  %g2k1_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g2k1_cw3, i32 1684300900, i32 50790918)
  %g2k1_p0h3 = bitcast i32 %g2k1_p0_3 to <2 x half>
  %g2k1_p1h3 = bitcast i32 %g2k1_p1_3 to <2 x half>
  %g2k1_q0_3 = fadd <2 x half> %g2k1_p0h3, %magic2
  %g2k1_q1_3 = fadd <2 x half> %g2k1_p1h3, %magic2
  %g2k1_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q0_3, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g2k1_q1_3, <2 x half> %g2k1_s2, <2 x half> %g2k1_b2)
  %g2k1_u0_3 = bitcast <2 x half> %g2k1_h0_3 to i32
  %g2k1_u1_3 = bitcast <2 x half> %g2k1_h1_3 to i32
  %g2k1_a0_3 = insertelement <8 x i32> %g2k1_a1_2, i32 %g2k1_u0_3, i32 6
  %g2k1_a1_3 = insertelement <8 x i32> %g2k1_a0_3, i32 %g2k1_u1_3, i32 7
  %g2k1_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g2k1_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g2k1_p0s_3 = insertelement <8 x i32> %g2k1_p1s_2, i32 %g2k1_pu0_3, i32 6
  %g2k1_p1s_3 = insertelement <8 x i32> %g2k1_p0s_3, i32 %g2k1_pu1_3, i32 7
  %g2k1_alo = bitcast <8 x i32> %g2k1_a1_3 to <16 x half>
  %g2k1_ahi = bitcast <8 x i32> %g2k1_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g2k1j0_act, label %g2k1j0_skip
g2k1j0_act:
  %g2k1j0_idx0 = add i32 %sub_lane, 516
  %g2k1j0_b0 = shl i32 %g2k1j0_idx0, 4
  %g2k1j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j0_b0
  %g2k1j0_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j0_p0, align 16
  %g2k1j0_idx1 = add i32 %sub_lane, 645
  %g2k1j0_b1 = shl i32 %g2k1j0_idx1, 4
  %g2k1j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j0_b1
  %g2k1j0_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j0_p1, align 16
  %g2k1j0_idx2 = add i32 %sub_lane, 774
  %g2k1j0_b2 = shl i32 %g2k1j0_idx2, 4
  %g2k1j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j0_b2
  %g2k1j0_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j0_p2, align 16
  %g2k1j0_idx3 = add i32 %sub_lane, 903
  %g2k1j0_b3 = shl i32 %g2k1j0_idx3, 4
  %g2k1j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j0_b3
  %g2k1j0_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j0_p3, align 16
  %g2k1j0_lo8 = shufflevector <4 x i32> %g2k1j0_v0, <4 x i32> %g2k1j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j0_hi8 = shufflevector <4 x i32> %g2k1j0_v2, <4 x i32> %g2k1j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j0_blo = bitcast <8 x i32> %g2k1j0_lo8 to <16 x half>
  %g2k1j0_bhi = bitcast <8 x i32> %g2k1j0_hi8 to <16 x half>
  %g2k1j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j0_blo, <8 x float> %g2k0j0_res)
  %g2k1j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j0_bhi, <8 x float> %g2k1j0_w0)
  br label %g2k1j0_join
g2k1j0_skip:
  br label %g2k1j0_join
g2k1j0_join:
  %g2k1j0_res = phi <8 x float> [ %g2k1j0_w1, %g2k1j0_act ], [ %g2k0j0_res, %g2k1j0_skip ]
  br i1 %jlgt1, label %g2k1j1_act, label %g2k1j1_skip
g2k1j1_act:
  %g2k1j1_idx0 = add i32 %sub_lane, 532
  %g2k1j1_b0 = shl i32 %g2k1j1_idx0, 4
  %g2k1j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j1_b0
  %g2k1j1_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j1_p0, align 16
  %g2k1j1_idx1 = add i32 %sub_lane, 661
  %g2k1j1_b1 = shl i32 %g2k1j1_idx1, 4
  %g2k1j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j1_b1
  %g2k1j1_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j1_p1, align 16
  %g2k1j1_idx2 = add i32 %sub_lane, 790
  %g2k1j1_b2 = shl i32 %g2k1j1_idx2, 4
  %g2k1j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j1_b2
  %g2k1j1_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j1_p2, align 16
  %g2k1j1_idx3 = add i32 %sub_lane, 919
  %g2k1j1_b3 = shl i32 %g2k1j1_idx3, 4
  %g2k1j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j1_b3
  %g2k1j1_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j1_p3, align 16
  %g2k1j1_lo8 = shufflevector <4 x i32> %g2k1j1_v0, <4 x i32> %g2k1j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j1_hi8 = shufflevector <4 x i32> %g2k1j1_v2, <4 x i32> %g2k1j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j1_blo = bitcast <8 x i32> %g2k1j1_lo8 to <16 x half>
  %g2k1j1_bhi = bitcast <8 x i32> %g2k1j1_hi8 to <16 x half>
  %g2k1j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j1_blo, <8 x float> %g2k0j1_res)
  %g2k1j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j1_bhi, <8 x float> %g2k1j1_w0)
  br label %g2k1j1_join
g2k1j1_skip:
  br label %g2k1j1_join
g2k1j1_join:
  %g2k1j1_res = phi <8 x float> [ %g2k1j1_w1, %g2k1j1_act ], [ %g2k0j1_res, %g2k1j1_skip ]
  br i1 %jlgt2, label %g2k1j2_act, label %g2k1j2_skip
g2k1j2_act:
  %g2k1j2_idx0 = add i32 %sub_lane, 548
  %g2k1j2_b0 = shl i32 %g2k1j2_idx0, 4
  %g2k1j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j2_b0
  %g2k1j2_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j2_p0, align 16
  %g2k1j2_idx1 = add i32 %sub_lane, 677
  %g2k1j2_b1 = shl i32 %g2k1j2_idx1, 4
  %g2k1j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j2_b1
  %g2k1j2_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j2_p1, align 16
  %g2k1j2_idx2 = add i32 %sub_lane, 806
  %g2k1j2_b2 = shl i32 %g2k1j2_idx2, 4
  %g2k1j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j2_b2
  %g2k1j2_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j2_p2, align 16
  %g2k1j2_idx3 = add i32 %sub_lane, 935
  %g2k1j2_b3 = shl i32 %g2k1j2_idx3, 4
  %g2k1j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j2_b3
  %g2k1j2_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j2_p3, align 16
  %g2k1j2_lo8 = shufflevector <4 x i32> %g2k1j2_v0, <4 x i32> %g2k1j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j2_hi8 = shufflevector <4 x i32> %g2k1j2_v2, <4 x i32> %g2k1j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j2_blo = bitcast <8 x i32> %g2k1j2_lo8 to <16 x half>
  %g2k1j2_bhi = bitcast <8 x i32> %g2k1j2_hi8 to <16 x half>
  %g2k1j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j2_blo, <8 x float> %g2k0j2_res)
  %g2k1j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j2_bhi, <8 x float> %g2k1j2_w0)
  br label %g2k1j2_join
g2k1j2_skip:
  br label %g2k1j2_join
g2k1j2_join:
  %g2k1j2_res = phi <8 x float> [ %g2k1j2_w1, %g2k1j2_act ], [ %g2k0j2_res, %g2k1j2_skip ]
  br i1 %jlgt3, label %g2k1j3_act, label %g2k1j3_skip
g2k1j3_act:
  %g2k1j3_idx0 = add i32 %sub_lane, 564
  %g2k1j3_b0 = shl i32 %g2k1j3_idx0, 4
  %g2k1j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j3_b0
  %g2k1j3_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j3_p0, align 16
  %g2k1j3_idx1 = add i32 %sub_lane, 693
  %g2k1j3_b1 = shl i32 %g2k1j3_idx1, 4
  %g2k1j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j3_b1
  %g2k1j3_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j3_p1, align 16
  %g2k1j3_idx2 = add i32 %sub_lane, 822
  %g2k1j3_b2 = shl i32 %g2k1j3_idx2, 4
  %g2k1j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j3_b2
  %g2k1j3_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j3_p2, align 16
  %g2k1j3_idx3 = add i32 %sub_lane, 951
  %g2k1j3_b3 = shl i32 %g2k1j3_idx3, 4
  %g2k1j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j3_b3
  %g2k1j3_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j3_p3, align 16
  %g2k1j3_lo8 = shufflevector <4 x i32> %g2k1j3_v0, <4 x i32> %g2k1j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j3_hi8 = shufflevector <4 x i32> %g2k1j3_v2, <4 x i32> %g2k1j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j3_blo = bitcast <8 x i32> %g2k1j3_lo8 to <16 x half>
  %g2k1j3_bhi = bitcast <8 x i32> %g2k1j3_hi8 to <16 x half>
  %g2k1j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j3_blo, <8 x float> %g2k0j3_res)
  %g2k1j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j3_bhi, <8 x float> %g2k1j3_w0)
  br label %g2k1j3_join
g2k1j3_skip:
  br label %g2k1j3_join
g2k1j3_join:
  %g2k1j3_res = phi <8 x float> [ %g2k1j3_w1, %g2k1j3_act ], [ %g2k0j3_res, %g2k1j3_skip ]
  br i1 %jlgt4, label %g2k1j4_act, label %g2k1j4_skip
g2k1j4_act:
  %g2k1j4_idx0 = add i32 %sub_lane, 580
  %g2k1j4_b0 = shl i32 %g2k1j4_idx0, 4
  %g2k1j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j4_b0
  %g2k1j4_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j4_p0, align 16
  %g2k1j4_idx1 = add i32 %sub_lane, 709
  %g2k1j4_b1 = shl i32 %g2k1j4_idx1, 4
  %g2k1j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j4_b1
  %g2k1j4_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j4_p1, align 16
  %g2k1j4_idx2 = add i32 %sub_lane, 838
  %g2k1j4_b2 = shl i32 %g2k1j4_idx2, 4
  %g2k1j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j4_b2
  %g2k1j4_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j4_p2, align 16
  %g2k1j4_idx3 = add i32 %sub_lane, 967
  %g2k1j4_b3 = shl i32 %g2k1j4_idx3, 4
  %g2k1j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j4_b3
  %g2k1j4_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j4_p3, align 16
  %g2k1j4_lo8 = shufflevector <4 x i32> %g2k1j4_v0, <4 x i32> %g2k1j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j4_hi8 = shufflevector <4 x i32> %g2k1j4_v2, <4 x i32> %g2k1j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j4_blo = bitcast <8 x i32> %g2k1j4_lo8 to <16 x half>
  %g2k1j4_bhi = bitcast <8 x i32> %g2k1j4_hi8 to <16 x half>
  %g2k1j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j4_blo, <8 x float> %g2k0j4_res)
  %g2k1j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j4_bhi, <8 x float> %g2k1j4_w0)
  br label %g2k1j4_join
g2k1j4_skip:
  br label %g2k1j4_join
g2k1j4_join:
  %g2k1j4_res = phi <8 x float> [ %g2k1j4_w1, %g2k1j4_act ], [ %g2k0j4_res, %g2k1j4_skip ]
  br i1 %jlgt5, label %g2k1j5_act, label %g2k1j5_skip
g2k1j5_act:
  %g2k1j5_idx0 = add i32 %sub_lane, 596
  %g2k1j5_b0 = shl i32 %g2k1j5_idx0, 4
  %g2k1j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j5_b0
  %g2k1j5_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j5_p0, align 16
  %g2k1j5_idx1 = add i32 %sub_lane, 725
  %g2k1j5_b1 = shl i32 %g2k1j5_idx1, 4
  %g2k1j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j5_b1
  %g2k1j5_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j5_p1, align 16
  %g2k1j5_idx2 = add i32 %sub_lane, 854
  %g2k1j5_b2 = shl i32 %g2k1j5_idx2, 4
  %g2k1j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j5_b2
  %g2k1j5_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j5_p2, align 16
  %g2k1j5_idx3 = add i32 %sub_lane, 983
  %g2k1j5_b3 = shl i32 %g2k1j5_idx3, 4
  %g2k1j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j5_b3
  %g2k1j5_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j5_p3, align 16
  %g2k1j5_lo8 = shufflevector <4 x i32> %g2k1j5_v0, <4 x i32> %g2k1j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j5_hi8 = shufflevector <4 x i32> %g2k1j5_v2, <4 x i32> %g2k1j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j5_blo = bitcast <8 x i32> %g2k1j5_lo8 to <16 x half>
  %g2k1j5_bhi = bitcast <8 x i32> %g2k1j5_hi8 to <16 x half>
  %g2k1j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j5_blo, <8 x float> %g2k0j5_res)
  %g2k1j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j5_bhi, <8 x float> %g2k1j5_w0)
  br label %g2k1j5_join
g2k1j5_skip:
  br label %g2k1j5_join
g2k1j5_join:
  %g2k1j5_res = phi <8 x float> [ %g2k1j5_w1, %g2k1j5_act ], [ %g2k0j5_res, %g2k1j5_skip ]
  br i1 %jlgt6, label %g2k1j6_act, label %g2k1j6_skip
g2k1j6_act:
  %g2k1j6_idx0 = add i32 %sub_lane, 612
  %g2k1j6_b0 = shl i32 %g2k1j6_idx0, 4
  %g2k1j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j6_b0
  %g2k1j6_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j6_p0, align 16
  %g2k1j6_idx1 = add i32 %sub_lane, 741
  %g2k1j6_b1 = shl i32 %g2k1j6_idx1, 4
  %g2k1j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j6_b1
  %g2k1j6_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j6_p1, align 16
  %g2k1j6_idx2 = add i32 %sub_lane, 870
  %g2k1j6_b2 = shl i32 %g2k1j6_idx2, 4
  %g2k1j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j6_b2
  %g2k1j6_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j6_p2, align 16
  %g2k1j6_idx3 = add i32 %sub_lane, 999
  %g2k1j6_b3 = shl i32 %g2k1j6_idx3, 4
  %g2k1j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j6_b3
  %g2k1j6_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j6_p3, align 16
  %g2k1j6_lo8 = shufflevector <4 x i32> %g2k1j6_v0, <4 x i32> %g2k1j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j6_hi8 = shufflevector <4 x i32> %g2k1j6_v2, <4 x i32> %g2k1j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j6_blo = bitcast <8 x i32> %g2k1j6_lo8 to <16 x half>
  %g2k1j6_bhi = bitcast <8 x i32> %g2k1j6_hi8 to <16 x half>
  %g2k1j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j6_blo, <8 x float> %g2k0j6_res)
  %g2k1j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j6_bhi, <8 x float> %g2k1j6_w0)
  br label %g2k1j6_join
g2k1j6_skip:
  br label %g2k1j6_join
g2k1j6_join:
  %g2k1j6_res = phi <8 x float> [ %g2k1j6_w1, %g2k1j6_act ], [ %g2k0j6_res, %g2k1j6_skip ]
  br i1 %jlgt7, label %g2k1j7_act, label %g2k1j7_skip
g2k1j7_act:
  %g2k1j7_idx0 = add i32 %sub_lane, 628
  %g2k1j7_b0 = shl i32 %g2k1j7_idx0, 4
  %g2k1j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j7_b0
  %g2k1j7_v0 = load <4 x i32>, ptr addrspace(3) %g2k1j7_p0, align 16
  %g2k1j7_idx1 = add i32 %sub_lane, 757
  %g2k1j7_b1 = shl i32 %g2k1j7_idx1, 4
  %g2k1j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j7_b1
  %g2k1j7_v1 = load <4 x i32>, ptr addrspace(3) %g2k1j7_p1, align 16
  %g2k1j7_idx2 = add i32 %sub_lane, 886
  %g2k1j7_b2 = shl i32 %g2k1j7_idx2, 4
  %g2k1j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j7_b2
  %g2k1j7_v2 = load <4 x i32>, ptr addrspace(3) %g2k1j7_p2, align 16
  %g2k1j7_idx3 = add i32 %sub_lane, 1015
  %g2k1j7_b3 = shl i32 %g2k1j7_idx3, 4
  %g2k1j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g2k1j7_b3
  %g2k1j7_v3 = load <4 x i32>, ptr addrspace(3) %g2k1j7_p3, align 16
  %g2k1j7_lo8 = shufflevector <4 x i32> %g2k1j7_v0, <4 x i32> %g2k1j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j7_hi8 = shufflevector <4 x i32> %g2k1j7_v2, <4 x i32> %g2k1j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g2k1j7_blo = bitcast <8 x i32> %g2k1j7_lo8 to <16 x half>
  %g2k1j7_bhi = bitcast <8 x i32> %g2k1j7_hi8 to <16 x half>
  %g2k1j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_alo, <16 x half> %g2k1j7_blo, <8 x float> %g2k0j7_res)
  %g2k1j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g2k1_ahi, <16 x half> %g2k1j7_bhi, <8 x float> %g2k1j7_w0)
  br label %g2k1j7_join
g2k1j7_skip:
  br label %g2k1j7_join
g2k1j7_join:
  %g2k1j7_res = phi <8 x float> [ %g2k1j7_w1, %g2k1j7_act ], [ %g2k0j7_res, %g2k1j7_skip ]
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %g3_h0 = extractelement <4 x i32> %raw_hdr, i32 0
  %g3_h1 = extractelement <4 x i32> %raw_hdr, i32 1
  %g3_h2 = extractelement <4 x i32> %raw_hdr, i32 2
  %g3_h3 = extractelement <4 x i32> %raw_hdr, i32 3
  %g3_sb32 = add i32 %f_c, 6
  %g3_sb3 = and i32 %g3_sb32, 3
  %g3_sh = shl i32 %g3_sb3, 3
  %g3_scb = lshr i32 %g3_h1, %g3_sh
  %g3_mnb = lshr i32 %g3_h2, %g3_sh
  %g3_pk = lshr i32 %g3_h3, %g3_sh
  %g3_sclo = and i32 %g3_scb, 63
  %g3_mnlo = and i32 %g3_mnb, 63
  %g3_pklo = and i32 %g3_pk, 15
  %g3_sctop = and i32 %g3_scb, 192
  %g3_sctop2 = lshr i32 %g3_sctop, 2
  %g3_schi = or i32 %g3_pklo, %g3_sctop2
  %g3_pkhi4 = lshr i32 %g3_pk, 4
  %g3_pkhi = and i32 %g3_pkhi4, 15
  %g3_mntop = and i32 %g3_mnb, 192
  %g3_mntop2 = lshr i32 %g3_mntop, 2
  %g3_mnhi = or i32 %g3_pkhi, %g3_mntop2
  %g3_ishi = icmp uge i32 %g3_sb32, 4
  %g3_sci = select i1 %g3_ishi, i32 %g3_schi, i32 %g3_sclo
  %g3_mni = select i1 %g3_ishi, i32 %g3_mnhi, i32 %g3_mnlo
  %g3_d16 = trunc i32 %g3_h0 to i16
  %g3_dh = bitcast i16 %g3_d16 to half
  %g3_df = fpext half %g3_dh to float
  %g3_h0hi = lshr i32 %g3_h0, 16
  %g3_dm16 = trunc i32 %g3_h0hi to i16
  %g3_dmh = bitcast i16 %g3_dm16 to half
  %g3_dmf = fpext half %g3_dmh to float
  %g3_scf = uitofp i32 %g3_sci to float
  %g3_mnf = uitofp i32 %g3_mni to float
  %g3_scalef = fmul float %g3_df, %g3_scf
  %g3_offf = fmul float %g3_dmf, %g3_mnf
  %g3_negoff = fneg float %g3_offf
  %g3_scalelv = select i1 %r_live, float %g3_scalef, float 0.0
  %g3_biaslv = select i1 %r_live, float %g3_negoff, float 0.0
  %g3_sch = fptrunc float %g3_scalelv to half
  %g3_bh = fptrunc float %g3_biaslv to half
  %g3_v0 = insertelement <2 x half> poison, half %g3_sch, i32 0
  %g3_v1 = insertelement <2 x half> %g3_v0, half %g3_bh, i32 1
  %g3_scale = bitcast <2 x half> %g3_v1 to i32
  store <4 x i32> %pf2_ad0, ptr addrspace(3) %asptr0, align 16
  store <4 x i32> %pf2_ad1, ptr addrspace(3) %asptr1, align 16
  store <4 x i32> %pf2_ad2, ptr addrspace(3) %asptr2, align 16
  store <4 x i32> %pf2_ad3, ptr addrspace(3) %asptr3, align 16
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %sb1 = add i32 %sb, 1
  %has_next = icmp slt i32 %sb1, %nq
  br i1 %has_next, label %pf3_next, label %pf3_skip
pf3_next:
  %nxw_sb_off = mul i32 %sb1, 176
  %nxw_sb64 = zext i32 %nxw_sb_off to i64
  %nxw_hptr = getelementptr i8, ptr addrspace(1) %wrow, i64 %nxw_sb64
  %nxw_hdr = load <4 x i32>, ptr addrspace(1) %nxw_hptr, align 16
  %nxw_qh_off = add i32 %f_c16, 16
  %nxw_qh64 = zext i32 %nxw_qh_off to i64
  %nxw_qh_coff = add i64 %nxw_sb64, %nxw_qh64
  %nxw_qhptr = getelementptr i8, ptr addrspace(1) %wrow, i64 %nxw_qh_coff
  %nxw_qh = load <4 x i32>, ptr addrspace(1) %nxw_qhptr, align 16
  %nxw_chk0 = add i32 %f_c, 3
  %nxw_cb0 = shl i32 %nxw_chk0, 4
  %nxw_cb64_0 = zext i32 %nxw_cb0 to i64
  %nxw_coff0 = add i64 %nxw_sb64, %nxw_cb64_0
  %nxw_cptr0 = getelementptr i8, ptr addrspace(1) %wrow, i64 %nxw_coff0
  %nxw_code0 = load <4 x i32>, ptr addrspace(1) %nxw_cptr0, align 16
  %nxw_chk1 = add i32 %f_c, 5
  %nxw_cb1 = shl i32 %nxw_chk1, 4
  %nxw_cb64_1 = zext i32 %nxw_cb1 to i64
  %nxw_coff1 = add i64 %nxw_sb64, %nxw_cb64_1
  %nxw_cptr1 = getelementptr i8, ptr addrspace(1) %wrow, i64 %nxw_coff1
  %nxw_code1 = load <4 x i32>, ptr addrspace(1) %nxw_cptr1, align 16
  %nxw_chk2 = add i32 %f_c, 7
  %nxw_cb2 = shl i32 %nxw_chk2, 4
  %nxw_cb64_2 = zext i32 %nxw_cb2 to i64
  %nxw_coff2 = add i64 %nxw_sb64, %nxw_cb64_2
  %nxw_cptr2 = getelementptr i8, ptr addrspace(1) %wrow, i64 %nxw_coff2
  %nxw_code2 = load <4 x i32>, ptr addrspace(1) %nxw_cptr2, align 16
  %nxw_chk3 = add i32 %f_c, 9
  %nxw_cb3 = shl i32 %nxw_chk3, 4
  %nxw_cb64_3 = zext i32 %nxw_cb3 to i64
  %nxw_coff3 = add i64 %nxw_sb64, %nxw_cb64_3
  %nxw_cptr3 = getelementptr i8, ptr addrspace(1) %wrow, i64 %nxw_coff3
  %nxw_code3 = load <4 x i32>, ptr addrspace(1) %nxw_cptr3, align 16
  %sb1_4 = shl i32 %sb1, 2
  %nxa_stb = mul i32 %sb1_4, 128
  %nxa_st64 = zext i32 %nxa_stb to i64
  br i1 %alive0, label %nxa_a0_ld, label %nxa_a0_sk
nxa_a0_ld:
  %nxa_aptr0 = getelementptr i8, ptr addrspace(1) %aptr0, i64 %nxa_st64
  %nxa_ald0 = load <4 x i32>, ptr addrspace(1) %nxa_aptr0, align 16
  br label %nxa_a0_join
nxa_a0_sk:
  br label %nxa_a0_join
nxa_a0_join:
  %nxa_ad0 = phi <4 x i32> [ %nxa_ald0, %nxa_a0_ld ], [ zeroinitializer, %nxa_a0_sk ]
  br i1 %alive1, label %nxa_a1_ld, label %nxa_a1_sk
nxa_a1_ld:
  %nxa_aptr1 = getelementptr i8, ptr addrspace(1) %aptr1, i64 %nxa_st64
  %nxa_ald1 = load <4 x i32>, ptr addrspace(1) %nxa_aptr1, align 16
  br label %nxa_a1_join
nxa_a1_sk:
  br label %nxa_a1_join
nxa_a1_join:
  %nxa_ad1 = phi <4 x i32> [ %nxa_ald1, %nxa_a1_ld ], [ zeroinitializer, %nxa_a1_sk ]
  br i1 %alive2, label %nxa_a2_ld, label %nxa_a2_sk
nxa_a2_ld:
  %nxa_aptr2 = getelementptr i8, ptr addrspace(1) %aptr2, i64 %nxa_st64
  %nxa_ald2 = load <4 x i32>, ptr addrspace(1) %nxa_aptr2, align 16
  br label %nxa_a2_join
nxa_a2_sk:
  br label %nxa_a2_join
nxa_a2_join:
  %nxa_ad2 = phi <4 x i32> [ %nxa_ald2, %nxa_a2_ld ], [ zeroinitializer, %nxa_a2_sk ]
  br i1 %alive3, label %nxa_a3_ld, label %nxa_a3_sk
nxa_a3_ld:
  %nxa_aptr3 = getelementptr i8, ptr addrspace(1) %aptr3, i64 %nxa_st64
  %nxa_ald3 = load <4 x i32>, ptr addrspace(1) %nxa_aptr3, align 16
  br label %nxa_a3_join
nxa_a3_sk:
  br label %nxa_a3_join
nxa_a3_join:
  %nxa_ad3 = phi <4 x i32> [ %nxa_ald3, %nxa_a3_ld ], [ zeroinitializer, %nxa_a3_sk ]
  br label %nxa_done
nxa_done:
  br label %pf3_merge
pf3_skip:
  br label %pf3_merge
pf3_merge:
  %nx_hdr = phi <4 x i32> [ %nxw_hdr, %nxa_done ], [ %raw_hdr, %pf3_skip ]
  %nx_qh = phi <4 x i32> [ %nxw_qh, %nxa_done ], [ %raw_qh, %pf3_skip ]
  %nx_code0 = phi <4 x i32> [ %nxw_code0, %nxa_done ], [ %raw_code0, %pf3_skip ]
  %nx_code1 = phi <4 x i32> [ %nxw_code1, %nxa_done ], [ %raw_code1, %pf3_skip ]
  %nx_code2 = phi <4 x i32> [ %nxw_code2, %nxa_done ], [ %raw_code2, %pf3_skip ]
  %nx_code3 = phi <4 x i32> [ %nxw_code3, %nxa_done ], [ %raw_code3, %pf3_skip ]
  %nx_ad0 = phi <4 x i32> [ %nxa_ad0, %nxa_done ], [ %pf2_ad0, %pf3_skip ]
  %nx_ad1 = phi <4 x i32> [ %nxa_ad1, %nxa_done ], [ %pf2_ad1, %pf3_skip ]
  %nx_ad2 = phi <4 x i32> [ %nxa_ad2, %nxa_done ], [ %pf2_ad2, %pf3_skip ]
  %nx_ad3 = phi <4 x i32> [ %nxa_ad3, %nxa_done ], [ %pf2_ad3, %pf3_skip ]
  %g3_peer_scale = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3_scale, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3_qhw0 = extractelement <4 x i32> %raw_qh, i32 0
  %g3_qhw1 = extractelement <4 x i32> %raw_qh, i32 1
  %g3_qhw2 = extractelement <4 x i32> %raw_qh, i32 2
  %g3_qhw3 = extractelement <4 x i32> %raw_qh, i32 3
  %g3k0_eq = icmp eq i32 %f_c, 0
  %g3k0_sb = select i1 %g3k0_eq, i32 %g3_scale, i32 %g3_peer_scale
  %g3k0_sbh = bitcast i32 %g3k0_sb to <2 x half>
  %g3k0_s2 = shufflevector <2 x half> %g3k0_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g3k0_b2 = shufflevector <2 x half> %g3k0_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g3k0_w0 = extractelement <4 x i32> %raw_code3, i32 0
  %g3k0_n0 = and i32 %g3k0_w0, 252645135
  %g3k0_qhs0 = lshr i32 %g3_qhw0, 6
  %g3k0_qhm0 = and i32 %g3k0_qhs0, 16843009
  %g3k0_qhsh0 = shl i32 %g3k0_qhm0, 4
  %g3k0_cw0 = or i32 %g3k0_n0, %g3k0_qhsh0
  %g3k0_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw0, i32 1684300900, i32 17104900)
  %g3k0_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw0, i32 1684300900, i32 50790918)
  %g3k0_p0h0 = bitcast i32 %g3k0_p0_0 to <2 x half>
  %g3k0_p1h0 = bitcast i32 %g3k0_p1_0 to <2 x half>
  %g3k0_q0_0 = fadd <2 x half> %g3k0_p0h0, %magic2
  %g3k0_q1_0 = fadd <2 x half> %g3k0_p1h0, %magic2
  %g3k0_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q0_0, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q1_0, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_u0_0 = bitcast <2 x half> %g3k0_h0_0 to i32
  %g3k0_u1_0 = bitcast <2 x half> %g3k0_h1_0 to i32
  %g3k0_a0_0 = insertelement <8 x i32> poison, i32 %g3k0_u0_0, i32 0
  %g3k0_a1_0 = insertelement <8 x i32> %g3k0_a0_0, i32 %g3k0_u1_0, i32 1
  %g3k0_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_p0s_0 = insertelement <8 x i32> poison, i32 %g3k0_pu0_0, i32 0
  %g3k0_p1s_0 = insertelement <8 x i32> %g3k0_p0s_0, i32 %g3k0_pu1_0, i32 1
  %g3k0_w1 = extractelement <4 x i32> %raw_code3, i32 1
  %g3k0_n1 = and i32 %g3k0_w1, 252645135
  %g3k0_qhs1 = lshr i32 %g3_qhw1, 6
  %g3k0_qhm1 = and i32 %g3k0_qhs1, 16843009
  %g3k0_qhsh1 = shl i32 %g3k0_qhm1, 4
  %g3k0_cw1 = or i32 %g3k0_n1, %g3k0_qhsh1
  %g3k0_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw1, i32 1684300900, i32 17104900)
  %g3k0_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw1, i32 1684300900, i32 50790918)
  %g3k0_p0h1 = bitcast i32 %g3k0_p0_1 to <2 x half>
  %g3k0_p1h1 = bitcast i32 %g3k0_p1_1 to <2 x half>
  %g3k0_q0_1 = fadd <2 x half> %g3k0_p0h1, %magic2
  %g3k0_q1_1 = fadd <2 x half> %g3k0_p1h1, %magic2
  %g3k0_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q0_1, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q1_1, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_u0_1 = bitcast <2 x half> %g3k0_h0_1 to i32
  %g3k0_u1_1 = bitcast <2 x half> %g3k0_h1_1 to i32
  %g3k0_a0_1 = insertelement <8 x i32> %g3k0_a1_0, i32 %g3k0_u0_1, i32 2
  %g3k0_a1_1 = insertelement <8 x i32> %g3k0_a0_1, i32 %g3k0_u1_1, i32 3
  %g3k0_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_p0s_1 = insertelement <8 x i32> %g3k0_p1s_0, i32 %g3k0_pu0_1, i32 2
  %g3k0_p1s_1 = insertelement <8 x i32> %g3k0_p0s_1, i32 %g3k0_pu1_1, i32 3
  %g3k0_w2 = extractelement <4 x i32> %raw_code3, i32 2
  %g3k0_n2 = and i32 %g3k0_w2, 252645135
  %g3k0_qhs2 = lshr i32 %g3_qhw2, 6
  %g3k0_qhm2 = and i32 %g3k0_qhs2, 16843009
  %g3k0_qhsh2 = shl i32 %g3k0_qhm2, 4
  %g3k0_cw2 = or i32 %g3k0_n2, %g3k0_qhsh2
  %g3k0_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw2, i32 1684300900, i32 17104900)
  %g3k0_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw2, i32 1684300900, i32 50790918)
  %g3k0_p0h2 = bitcast i32 %g3k0_p0_2 to <2 x half>
  %g3k0_p1h2 = bitcast i32 %g3k0_p1_2 to <2 x half>
  %g3k0_q0_2 = fadd <2 x half> %g3k0_p0h2, %magic2
  %g3k0_q1_2 = fadd <2 x half> %g3k0_p1h2, %magic2
  %g3k0_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q0_2, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q1_2, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_u0_2 = bitcast <2 x half> %g3k0_h0_2 to i32
  %g3k0_u1_2 = bitcast <2 x half> %g3k0_h1_2 to i32
  %g3k0_a0_2 = insertelement <8 x i32> %g3k0_a1_1, i32 %g3k0_u0_2, i32 4
  %g3k0_a1_2 = insertelement <8 x i32> %g3k0_a0_2, i32 %g3k0_u1_2, i32 5
  %g3k0_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_p0s_2 = insertelement <8 x i32> %g3k0_p1s_1, i32 %g3k0_pu0_2, i32 4
  %g3k0_p1s_2 = insertelement <8 x i32> %g3k0_p0s_2, i32 %g3k0_pu1_2, i32 5
  %g3k0_w3 = extractelement <4 x i32> %raw_code3, i32 3
  %g3k0_n3 = and i32 %g3k0_w3, 252645135
  %g3k0_qhs3 = lshr i32 %g3_qhw3, 6
  %g3k0_qhm3 = and i32 %g3k0_qhs3, 16843009
  %g3k0_qhsh3 = shl i32 %g3k0_qhm3, 4
  %g3k0_cw3 = or i32 %g3k0_n3, %g3k0_qhsh3
  %g3k0_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw3, i32 1684300900, i32 17104900)
  %g3k0_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g3k0_cw3, i32 1684300900, i32 50790918)
  %g3k0_p0h3 = bitcast i32 %g3k0_p0_3 to <2 x half>
  %g3k0_p1h3 = bitcast i32 %g3k0_p1_3 to <2 x half>
  %g3k0_q0_3 = fadd <2 x half> %g3k0_p0h3, %magic2
  %g3k0_q1_3 = fadd <2 x half> %g3k0_p1h3, %magic2
  %g3k0_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q0_3, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k0_q1_3, <2 x half> %g3k0_s2, <2 x half> %g3k0_b2)
  %g3k0_u0_3 = bitcast <2 x half> %g3k0_h0_3 to i32
  %g3k0_u1_3 = bitcast <2 x half> %g3k0_h1_3 to i32
  %g3k0_a0_3 = insertelement <8 x i32> %g3k0_a1_2, i32 %g3k0_u0_3, i32 6
  %g3k0_a1_3 = insertelement <8 x i32> %g3k0_a0_3, i32 %g3k0_u1_3, i32 7
  %g3k0_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k0_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k0_p0s_3 = insertelement <8 x i32> %g3k0_p1s_2, i32 %g3k0_pu0_3, i32 6
  %g3k0_p1s_3 = insertelement <8 x i32> %g3k0_p0s_3, i32 %g3k0_pu1_3, i32 7
  %g3k0_alo = bitcast <8 x i32> %g3k0_a1_3 to <16 x half>
  %g3k0_ahi = bitcast <8 x i32> %g3k0_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g3k0j0_act, label %g3k0j0_skip
g3k0j0_act:
  %g3k0j0_idx0 = add i32 %sub_lane, 0
  %g3k0j0_b0 = shl i32 %g3k0j0_idx0, 4
  %g3k0j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j0_b0
  %g3k0j0_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j0_p0, align 16
  %g3k0j0_idx1 = add i32 %sub_lane, 129
  %g3k0j0_b1 = shl i32 %g3k0j0_idx1, 4
  %g3k0j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j0_b1
  %g3k0j0_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j0_p1, align 16
  %g3k0j0_idx2 = add i32 %sub_lane, 258
  %g3k0j0_b2 = shl i32 %g3k0j0_idx2, 4
  %g3k0j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j0_b2
  %g3k0j0_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j0_p2, align 16
  %g3k0j0_idx3 = add i32 %sub_lane, 387
  %g3k0j0_b3 = shl i32 %g3k0j0_idx3, 4
  %g3k0j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j0_b3
  %g3k0j0_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j0_p3, align 16
  %g3k0j0_lo8 = shufflevector <4 x i32> %g3k0j0_v0, <4 x i32> %g3k0j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j0_hi8 = shufflevector <4 x i32> %g3k0j0_v2, <4 x i32> %g3k0j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j0_blo = bitcast <8 x i32> %g3k0j0_lo8 to <16 x half>
  %g3k0j0_bhi = bitcast <8 x i32> %g3k0j0_hi8 to <16 x half>
  %g3k0j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j0_blo, <8 x float> %g2k1j0_res)
  %g3k0j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j0_bhi, <8 x float> %g3k0j0_w0)
  br label %g3k0j0_join
g3k0j0_skip:
  br label %g3k0j0_join
g3k0j0_join:
  %g3k0j0_res = phi <8 x float> [ %g3k0j0_w1, %g3k0j0_act ], [ %g2k1j0_res, %g3k0j0_skip ]
  br i1 %jlgt1, label %g3k0j1_act, label %g3k0j1_skip
g3k0j1_act:
  %g3k0j1_idx0 = add i32 %sub_lane, 16
  %g3k0j1_b0 = shl i32 %g3k0j1_idx0, 4
  %g3k0j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j1_b0
  %g3k0j1_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j1_p0, align 16
  %g3k0j1_idx1 = add i32 %sub_lane, 145
  %g3k0j1_b1 = shl i32 %g3k0j1_idx1, 4
  %g3k0j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j1_b1
  %g3k0j1_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j1_p1, align 16
  %g3k0j1_idx2 = add i32 %sub_lane, 274
  %g3k0j1_b2 = shl i32 %g3k0j1_idx2, 4
  %g3k0j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j1_b2
  %g3k0j1_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j1_p2, align 16
  %g3k0j1_idx3 = add i32 %sub_lane, 403
  %g3k0j1_b3 = shl i32 %g3k0j1_idx3, 4
  %g3k0j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j1_b3
  %g3k0j1_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j1_p3, align 16
  %g3k0j1_lo8 = shufflevector <4 x i32> %g3k0j1_v0, <4 x i32> %g3k0j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j1_hi8 = shufflevector <4 x i32> %g3k0j1_v2, <4 x i32> %g3k0j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j1_blo = bitcast <8 x i32> %g3k0j1_lo8 to <16 x half>
  %g3k0j1_bhi = bitcast <8 x i32> %g3k0j1_hi8 to <16 x half>
  %g3k0j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j1_blo, <8 x float> %g2k1j1_res)
  %g3k0j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j1_bhi, <8 x float> %g3k0j1_w0)
  br label %g3k0j1_join
g3k0j1_skip:
  br label %g3k0j1_join
g3k0j1_join:
  %g3k0j1_res = phi <8 x float> [ %g3k0j1_w1, %g3k0j1_act ], [ %g2k1j1_res, %g3k0j1_skip ]
  br i1 %jlgt2, label %g3k0j2_act, label %g3k0j2_skip
g3k0j2_act:
  %g3k0j2_idx0 = add i32 %sub_lane, 32
  %g3k0j2_b0 = shl i32 %g3k0j2_idx0, 4
  %g3k0j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j2_b0
  %g3k0j2_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j2_p0, align 16
  %g3k0j2_idx1 = add i32 %sub_lane, 161
  %g3k0j2_b1 = shl i32 %g3k0j2_idx1, 4
  %g3k0j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j2_b1
  %g3k0j2_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j2_p1, align 16
  %g3k0j2_idx2 = add i32 %sub_lane, 290
  %g3k0j2_b2 = shl i32 %g3k0j2_idx2, 4
  %g3k0j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j2_b2
  %g3k0j2_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j2_p2, align 16
  %g3k0j2_idx3 = add i32 %sub_lane, 419
  %g3k0j2_b3 = shl i32 %g3k0j2_idx3, 4
  %g3k0j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j2_b3
  %g3k0j2_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j2_p3, align 16
  %g3k0j2_lo8 = shufflevector <4 x i32> %g3k0j2_v0, <4 x i32> %g3k0j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j2_hi8 = shufflevector <4 x i32> %g3k0j2_v2, <4 x i32> %g3k0j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j2_blo = bitcast <8 x i32> %g3k0j2_lo8 to <16 x half>
  %g3k0j2_bhi = bitcast <8 x i32> %g3k0j2_hi8 to <16 x half>
  %g3k0j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j2_blo, <8 x float> %g2k1j2_res)
  %g3k0j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j2_bhi, <8 x float> %g3k0j2_w0)
  br label %g3k0j2_join
g3k0j2_skip:
  br label %g3k0j2_join
g3k0j2_join:
  %g3k0j2_res = phi <8 x float> [ %g3k0j2_w1, %g3k0j2_act ], [ %g2k1j2_res, %g3k0j2_skip ]
  br i1 %jlgt3, label %g3k0j3_act, label %g3k0j3_skip
g3k0j3_act:
  %g3k0j3_idx0 = add i32 %sub_lane, 48
  %g3k0j3_b0 = shl i32 %g3k0j3_idx0, 4
  %g3k0j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j3_b0
  %g3k0j3_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j3_p0, align 16
  %g3k0j3_idx1 = add i32 %sub_lane, 177
  %g3k0j3_b1 = shl i32 %g3k0j3_idx1, 4
  %g3k0j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j3_b1
  %g3k0j3_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j3_p1, align 16
  %g3k0j3_idx2 = add i32 %sub_lane, 306
  %g3k0j3_b2 = shl i32 %g3k0j3_idx2, 4
  %g3k0j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j3_b2
  %g3k0j3_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j3_p2, align 16
  %g3k0j3_idx3 = add i32 %sub_lane, 435
  %g3k0j3_b3 = shl i32 %g3k0j3_idx3, 4
  %g3k0j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j3_b3
  %g3k0j3_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j3_p3, align 16
  %g3k0j3_lo8 = shufflevector <4 x i32> %g3k0j3_v0, <4 x i32> %g3k0j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j3_hi8 = shufflevector <4 x i32> %g3k0j3_v2, <4 x i32> %g3k0j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j3_blo = bitcast <8 x i32> %g3k0j3_lo8 to <16 x half>
  %g3k0j3_bhi = bitcast <8 x i32> %g3k0j3_hi8 to <16 x half>
  %g3k0j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j3_blo, <8 x float> %g2k1j3_res)
  %g3k0j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j3_bhi, <8 x float> %g3k0j3_w0)
  br label %g3k0j3_join
g3k0j3_skip:
  br label %g3k0j3_join
g3k0j3_join:
  %g3k0j3_res = phi <8 x float> [ %g3k0j3_w1, %g3k0j3_act ], [ %g2k1j3_res, %g3k0j3_skip ]
  br i1 %jlgt4, label %g3k0j4_act, label %g3k0j4_skip
g3k0j4_act:
  %g3k0j4_idx0 = add i32 %sub_lane, 64
  %g3k0j4_b0 = shl i32 %g3k0j4_idx0, 4
  %g3k0j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j4_b0
  %g3k0j4_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j4_p0, align 16
  %g3k0j4_idx1 = add i32 %sub_lane, 193
  %g3k0j4_b1 = shl i32 %g3k0j4_idx1, 4
  %g3k0j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j4_b1
  %g3k0j4_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j4_p1, align 16
  %g3k0j4_idx2 = add i32 %sub_lane, 322
  %g3k0j4_b2 = shl i32 %g3k0j4_idx2, 4
  %g3k0j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j4_b2
  %g3k0j4_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j4_p2, align 16
  %g3k0j4_idx3 = add i32 %sub_lane, 451
  %g3k0j4_b3 = shl i32 %g3k0j4_idx3, 4
  %g3k0j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j4_b3
  %g3k0j4_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j4_p3, align 16
  %g3k0j4_lo8 = shufflevector <4 x i32> %g3k0j4_v0, <4 x i32> %g3k0j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j4_hi8 = shufflevector <4 x i32> %g3k0j4_v2, <4 x i32> %g3k0j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j4_blo = bitcast <8 x i32> %g3k0j4_lo8 to <16 x half>
  %g3k0j4_bhi = bitcast <8 x i32> %g3k0j4_hi8 to <16 x half>
  %g3k0j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j4_blo, <8 x float> %g2k1j4_res)
  %g3k0j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j4_bhi, <8 x float> %g3k0j4_w0)
  br label %g3k0j4_join
g3k0j4_skip:
  br label %g3k0j4_join
g3k0j4_join:
  %g3k0j4_res = phi <8 x float> [ %g3k0j4_w1, %g3k0j4_act ], [ %g2k1j4_res, %g3k0j4_skip ]
  br i1 %jlgt5, label %g3k0j5_act, label %g3k0j5_skip
g3k0j5_act:
  %g3k0j5_idx0 = add i32 %sub_lane, 80
  %g3k0j5_b0 = shl i32 %g3k0j5_idx0, 4
  %g3k0j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j5_b0
  %g3k0j5_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j5_p0, align 16
  %g3k0j5_idx1 = add i32 %sub_lane, 209
  %g3k0j5_b1 = shl i32 %g3k0j5_idx1, 4
  %g3k0j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j5_b1
  %g3k0j5_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j5_p1, align 16
  %g3k0j5_idx2 = add i32 %sub_lane, 338
  %g3k0j5_b2 = shl i32 %g3k0j5_idx2, 4
  %g3k0j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j5_b2
  %g3k0j5_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j5_p2, align 16
  %g3k0j5_idx3 = add i32 %sub_lane, 467
  %g3k0j5_b3 = shl i32 %g3k0j5_idx3, 4
  %g3k0j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j5_b3
  %g3k0j5_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j5_p3, align 16
  %g3k0j5_lo8 = shufflevector <4 x i32> %g3k0j5_v0, <4 x i32> %g3k0j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j5_hi8 = shufflevector <4 x i32> %g3k0j5_v2, <4 x i32> %g3k0j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j5_blo = bitcast <8 x i32> %g3k0j5_lo8 to <16 x half>
  %g3k0j5_bhi = bitcast <8 x i32> %g3k0j5_hi8 to <16 x half>
  %g3k0j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j5_blo, <8 x float> %g2k1j5_res)
  %g3k0j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j5_bhi, <8 x float> %g3k0j5_w0)
  br label %g3k0j5_join
g3k0j5_skip:
  br label %g3k0j5_join
g3k0j5_join:
  %g3k0j5_res = phi <8 x float> [ %g3k0j5_w1, %g3k0j5_act ], [ %g2k1j5_res, %g3k0j5_skip ]
  br i1 %jlgt6, label %g3k0j6_act, label %g3k0j6_skip
g3k0j6_act:
  %g3k0j6_idx0 = add i32 %sub_lane, 96
  %g3k0j6_b0 = shl i32 %g3k0j6_idx0, 4
  %g3k0j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j6_b0
  %g3k0j6_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j6_p0, align 16
  %g3k0j6_idx1 = add i32 %sub_lane, 225
  %g3k0j6_b1 = shl i32 %g3k0j6_idx1, 4
  %g3k0j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j6_b1
  %g3k0j6_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j6_p1, align 16
  %g3k0j6_idx2 = add i32 %sub_lane, 354
  %g3k0j6_b2 = shl i32 %g3k0j6_idx2, 4
  %g3k0j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j6_b2
  %g3k0j6_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j6_p2, align 16
  %g3k0j6_idx3 = add i32 %sub_lane, 483
  %g3k0j6_b3 = shl i32 %g3k0j6_idx3, 4
  %g3k0j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j6_b3
  %g3k0j6_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j6_p3, align 16
  %g3k0j6_lo8 = shufflevector <4 x i32> %g3k0j6_v0, <4 x i32> %g3k0j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j6_hi8 = shufflevector <4 x i32> %g3k0j6_v2, <4 x i32> %g3k0j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j6_blo = bitcast <8 x i32> %g3k0j6_lo8 to <16 x half>
  %g3k0j6_bhi = bitcast <8 x i32> %g3k0j6_hi8 to <16 x half>
  %g3k0j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j6_blo, <8 x float> %g2k1j6_res)
  %g3k0j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j6_bhi, <8 x float> %g3k0j6_w0)
  br label %g3k0j6_join
g3k0j6_skip:
  br label %g3k0j6_join
g3k0j6_join:
  %g3k0j6_res = phi <8 x float> [ %g3k0j6_w1, %g3k0j6_act ], [ %g2k1j6_res, %g3k0j6_skip ]
  br i1 %jlgt7, label %g3k0j7_act, label %g3k0j7_skip
g3k0j7_act:
  %g3k0j7_idx0 = add i32 %sub_lane, 112
  %g3k0j7_b0 = shl i32 %g3k0j7_idx0, 4
  %g3k0j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j7_b0
  %g3k0j7_v0 = load <4 x i32>, ptr addrspace(3) %g3k0j7_p0, align 16
  %g3k0j7_idx1 = add i32 %sub_lane, 241
  %g3k0j7_b1 = shl i32 %g3k0j7_idx1, 4
  %g3k0j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j7_b1
  %g3k0j7_v1 = load <4 x i32>, ptr addrspace(3) %g3k0j7_p1, align 16
  %g3k0j7_idx2 = add i32 %sub_lane, 370
  %g3k0j7_b2 = shl i32 %g3k0j7_idx2, 4
  %g3k0j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j7_b2
  %g3k0j7_v2 = load <4 x i32>, ptr addrspace(3) %g3k0j7_p2, align 16
  %g3k0j7_idx3 = add i32 %sub_lane, 499
  %g3k0j7_b3 = shl i32 %g3k0j7_idx3, 4
  %g3k0j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k0j7_b3
  %g3k0j7_v3 = load <4 x i32>, ptr addrspace(3) %g3k0j7_p3, align 16
  %g3k0j7_lo8 = shufflevector <4 x i32> %g3k0j7_v0, <4 x i32> %g3k0j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j7_hi8 = shufflevector <4 x i32> %g3k0j7_v2, <4 x i32> %g3k0j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k0j7_blo = bitcast <8 x i32> %g3k0j7_lo8 to <16 x half>
  %g3k0j7_bhi = bitcast <8 x i32> %g3k0j7_hi8 to <16 x half>
  %g3k0j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_alo, <16 x half> %g3k0j7_blo, <8 x float> %g2k1j7_res)
  %g3k0j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k0_ahi, <16 x half> %g3k0j7_bhi, <8 x float> %g3k0j7_w0)
  br label %g3k0j7_join
g3k0j7_skip:
  br label %g3k0j7_join
g3k0j7_join:
  %g3k0j7_res = phi <8 x float> [ %g3k0j7_w1, %g3k0j7_act ], [ %g2k1j7_res, %g3k0j7_skip ]
  %g3k1_eq = icmp eq i32 %f_c, 1
  %g3k1_sb = select i1 %g3k1_eq, i32 %g3_scale, i32 %g3_peer_scale
  %g3k1_sbh = bitcast i32 %g3k1_sb to <2 x half>
  %g3k1_s2 = shufflevector <2 x half> %g3k1_sbh, <2 x half> poison, <2 x i32> <i32 0, i32 0>
  %g3k1_b2 = shufflevector <2 x half> %g3k1_sbh, <2 x half> poison, <2 x i32> <i32 1, i32 1>
  %g3k1_w0 = extractelement <4 x i32> %raw_code3, i32 0
  %g3k1_ws0 = lshr i32 %g3k1_w0, 4
  %g3k1_n0 = and i32 %g3k1_ws0, 252645135
  %g3k1_qhs0 = lshr i32 %g3_qhw0, 7
  %g3k1_qhm0 = and i32 %g3k1_qhs0, 16843009
  %g3k1_qhsh0 = shl i32 %g3k1_qhm0, 4
  %g3k1_cw0 = or i32 %g3k1_n0, %g3k1_qhsh0
  %g3k1_p0_0 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw0, i32 1684300900, i32 17104900)
  %g3k1_p1_0 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw0, i32 1684300900, i32 50790918)
  %g3k1_p0h0 = bitcast i32 %g3k1_p0_0 to <2 x half>
  %g3k1_p1h0 = bitcast i32 %g3k1_p1_0 to <2 x half>
  %g3k1_q0_0 = fadd <2 x half> %g3k1_p0h0, %magic2
  %g3k1_q1_0 = fadd <2 x half> %g3k1_p1h0, %magic2
  %g3k1_h0_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q0_0, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_h1_0 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q1_0, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_u0_0 = bitcast <2 x half> %g3k1_h0_0 to i32
  %g3k1_u1_0 = bitcast <2 x half> %g3k1_h1_0 to i32
  %g3k1_a0_0 = insertelement <8 x i32> poison, i32 %g3k1_u0_0, i32 0
  %g3k1_a1_0 = insertelement <8 x i32> %g3k1_a0_0, i32 %g3k1_u1_0, i32 1
  %g3k1_pu0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_pu1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_p0s_0 = insertelement <8 x i32> poison, i32 %g3k1_pu0_0, i32 0
  %g3k1_p1s_0 = insertelement <8 x i32> %g3k1_p0s_0, i32 %g3k1_pu1_0, i32 1
  %g3k1_w1 = extractelement <4 x i32> %raw_code3, i32 1
  %g3k1_ws1 = lshr i32 %g3k1_w1, 4
  %g3k1_n1 = and i32 %g3k1_ws1, 252645135
  %g3k1_qhs1 = lshr i32 %g3_qhw1, 7
  %g3k1_qhm1 = and i32 %g3k1_qhs1, 16843009
  %g3k1_qhsh1 = shl i32 %g3k1_qhm1, 4
  %g3k1_cw1 = or i32 %g3k1_n1, %g3k1_qhsh1
  %g3k1_p0_1 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw1, i32 1684300900, i32 17104900)
  %g3k1_p1_1 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw1, i32 1684300900, i32 50790918)
  %g3k1_p0h1 = bitcast i32 %g3k1_p0_1 to <2 x half>
  %g3k1_p1h1 = bitcast i32 %g3k1_p1_1 to <2 x half>
  %g3k1_q0_1 = fadd <2 x half> %g3k1_p0h1, %magic2
  %g3k1_q1_1 = fadd <2 x half> %g3k1_p1h1, %magic2
  %g3k1_h0_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q0_1, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_h1_1 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q1_1, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_u0_1 = bitcast <2 x half> %g3k1_h0_1 to i32
  %g3k1_u1_1 = bitcast <2 x half> %g3k1_h1_1 to i32
  %g3k1_a0_1 = insertelement <8 x i32> %g3k1_a1_0, i32 %g3k1_u0_1, i32 2
  %g3k1_a1_1 = insertelement <8 x i32> %g3k1_a0_1, i32 %g3k1_u1_1, i32 3
  %g3k1_pu0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_pu1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_p0s_1 = insertelement <8 x i32> %g3k1_p1s_0, i32 %g3k1_pu0_1, i32 2
  %g3k1_p1s_1 = insertelement <8 x i32> %g3k1_p0s_1, i32 %g3k1_pu1_1, i32 3
  %g3k1_w2 = extractelement <4 x i32> %raw_code3, i32 2
  %g3k1_ws2 = lshr i32 %g3k1_w2, 4
  %g3k1_n2 = and i32 %g3k1_ws2, 252645135
  %g3k1_qhs2 = lshr i32 %g3_qhw2, 7
  %g3k1_qhm2 = and i32 %g3k1_qhs2, 16843009
  %g3k1_qhsh2 = shl i32 %g3k1_qhm2, 4
  %g3k1_cw2 = or i32 %g3k1_n2, %g3k1_qhsh2
  %g3k1_p0_2 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw2, i32 1684300900, i32 17104900)
  %g3k1_p1_2 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw2, i32 1684300900, i32 50790918)
  %g3k1_p0h2 = bitcast i32 %g3k1_p0_2 to <2 x half>
  %g3k1_p1h2 = bitcast i32 %g3k1_p1_2 to <2 x half>
  %g3k1_q0_2 = fadd <2 x half> %g3k1_p0h2, %magic2
  %g3k1_q1_2 = fadd <2 x half> %g3k1_p1h2, %magic2
  %g3k1_h0_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q0_2, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_h1_2 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q1_2, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_u0_2 = bitcast <2 x half> %g3k1_h0_2 to i32
  %g3k1_u1_2 = bitcast <2 x half> %g3k1_h1_2 to i32
  %g3k1_a0_2 = insertelement <8 x i32> %g3k1_a1_1, i32 %g3k1_u0_2, i32 4
  %g3k1_a1_2 = insertelement <8 x i32> %g3k1_a0_2, i32 %g3k1_u1_2, i32 5
  %g3k1_pu0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_pu1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_p0s_2 = insertelement <8 x i32> %g3k1_p1s_1, i32 %g3k1_pu0_2, i32 4
  %g3k1_p1s_2 = insertelement <8 x i32> %g3k1_p0s_2, i32 %g3k1_pu1_2, i32 5
  %g3k1_w3 = extractelement <4 x i32> %raw_code3, i32 3
  %g3k1_ws3 = lshr i32 %g3k1_w3, 4
  %g3k1_n3 = and i32 %g3k1_ws3, 252645135
  %g3k1_qhs3 = lshr i32 %g3_qhw3, 7
  %g3k1_qhm3 = and i32 %g3k1_qhs3, 16843009
  %g3k1_qhsh3 = shl i32 %g3k1_qhm3, 4
  %g3k1_cw3 = or i32 %g3k1_n3, %g3k1_qhsh3
  %g3k1_p0_3 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw3, i32 1684300900, i32 17104900)
  %g3k1_p1_3 = call i32 @llvm.amdgcn.perm(i32 %g3k1_cw3, i32 1684300900, i32 50790918)
  %g3k1_p0h3 = bitcast i32 %g3k1_p0_3 to <2 x half>
  %g3k1_p1h3 = bitcast i32 %g3k1_p1_3 to <2 x half>
  %g3k1_q0_3 = fadd <2 x half> %g3k1_p0h3, %magic2
  %g3k1_q1_3 = fadd <2 x half> %g3k1_p1h3, %magic2
  %g3k1_h0_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q0_3, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_h1_3 = call <2 x half> @llvm.fma.v2f16(<2 x half> %g3k1_q1_3, <2 x half> %g3k1_s2, <2 x half> %g3k1_b2)
  %g3k1_u0_3 = bitcast <2 x half> %g3k1_h0_3 to i32
  %g3k1_u1_3 = bitcast <2 x half> %g3k1_h1_3 to i32
  %g3k1_a0_3 = insertelement <8 x i32> %g3k1_a1_2, i32 %g3k1_u0_3, i32 6
  %g3k1_a1_3 = insertelement <8 x i32> %g3k1_a0_3, i32 %g3k1_u1_3, i32 7
  %g3k1_pu0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_pu1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %g3k1_u1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %g3k1_p0s_3 = insertelement <8 x i32> %g3k1_p1s_2, i32 %g3k1_pu0_3, i32 6
  %g3k1_p1s_3 = insertelement <8 x i32> %g3k1_p0s_3, i32 %g3k1_pu1_3, i32 7
  %g3k1_alo = bitcast <8 x i32> %g3k1_a1_3 to <16 x half>
  %g3k1_ahi = bitcast <8 x i32> %g3k1_p1s_3 to <16 x half>
  br i1 %jlgt0, label %g3k1j0_act, label %g3k1j0_skip
g3k1j0_act:
  %g3k1j0_idx0 = add i32 %sub_lane, 516
  %g3k1j0_b0 = shl i32 %g3k1j0_idx0, 4
  %g3k1j0_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j0_b0
  %g3k1j0_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j0_p0, align 16
  %g3k1j0_idx1 = add i32 %sub_lane, 645
  %g3k1j0_b1 = shl i32 %g3k1j0_idx1, 4
  %g3k1j0_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j0_b1
  %g3k1j0_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j0_p1, align 16
  %g3k1j0_idx2 = add i32 %sub_lane, 774
  %g3k1j0_b2 = shl i32 %g3k1j0_idx2, 4
  %g3k1j0_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j0_b2
  %g3k1j0_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j0_p2, align 16
  %g3k1j0_idx3 = add i32 %sub_lane, 903
  %g3k1j0_b3 = shl i32 %g3k1j0_idx3, 4
  %g3k1j0_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j0_b3
  %g3k1j0_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j0_p3, align 16
  %g3k1j0_lo8 = shufflevector <4 x i32> %g3k1j0_v0, <4 x i32> %g3k1j0_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j0_hi8 = shufflevector <4 x i32> %g3k1j0_v2, <4 x i32> %g3k1j0_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j0_blo = bitcast <8 x i32> %g3k1j0_lo8 to <16 x half>
  %g3k1j0_bhi = bitcast <8 x i32> %g3k1j0_hi8 to <16 x half>
  %g3k1j0_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j0_blo, <8 x float> %g3k0j0_res)
  %g3k1j0_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j0_bhi, <8 x float> %g3k1j0_w0)
  br label %g3k1j0_join
g3k1j0_skip:
  br label %g3k1j0_join
g3k1j0_join:
  %acc_final_0 = phi <8 x float> [ %g3k1j0_w1, %g3k1j0_act ], [ %g3k0j0_res, %g3k1j0_skip ]
  br i1 %jlgt1, label %g3k1j1_act, label %g3k1j1_skip
g3k1j1_act:
  %g3k1j1_idx0 = add i32 %sub_lane, 532
  %g3k1j1_b0 = shl i32 %g3k1j1_idx0, 4
  %g3k1j1_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j1_b0
  %g3k1j1_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j1_p0, align 16
  %g3k1j1_idx1 = add i32 %sub_lane, 661
  %g3k1j1_b1 = shl i32 %g3k1j1_idx1, 4
  %g3k1j1_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j1_b1
  %g3k1j1_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j1_p1, align 16
  %g3k1j1_idx2 = add i32 %sub_lane, 790
  %g3k1j1_b2 = shl i32 %g3k1j1_idx2, 4
  %g3k1j1_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j1_b2
  %g3k1j1_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j1_p2, align 16
  %g3k1j1_idx3 = add i32 %sub_lane, 919
  %g3k1j1_b3 = shl i32 %g3k1j1_idx3, 4
  %g3k1j1_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j1_b3
  %g3k1j1_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j1_p3, align 16
  %g3k1j1_lo8 = shufflevector <4 x i32> %g3k1j1_v0, <4 x i32> %g3k1j1_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j1_hi8 = shufflevector <4 x i32> %g3k1j1_v2, <4 x i32> %g3k1j1_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j1_blo = bitcast <8 x i32> %g3k1j1_lo8 to <16 x half>
  %g3k1j1_bhi = bitcast <8 x i32> %g3k1j1_hi8 to <16 x half>
  %g3k1j1_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j1_blo, <8 x float> %g3k0j1_res)
  %g3k1j1_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j1_bhi, <8 x float> %g3k1j1_w0)
  br label %g3k1j1_join
g3k1j1_skip:
  br label %g3k1j1_join
g3k1j1_join:
  %acc_final_1 = phi <8 x float> [ %g3k1j1_w1, %g3k1j1_act ], [ %g3k0j1_res, %g3k1j1_skip ]
  br i1 %jlgt2, label %g3k1j2_act, label %g3k1j2_skip
g3k1j2_act:
  %g3k1j2_idx0 = add i32 %sub_lane, 548
  %g3k1j2_b0 = shl i32 %g3k1j2_idx0, 4
  %g3k1j2_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j2_b0
  %g3k1j2_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j2_p0, align 16
  %g3k1j2_idx1 = add i32 %sub_lane, 677
  %g3k1j2_b1 = shl i32 %g3k1j2_idx1, 4
  %g3k1j2_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j2_b1
  %g3k1j2_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j2_p1, align 16
  %g3k1j2_idx2 = add i32 %sub_lane, 806
  %g3k1j2_b2 = shl i32 %g3k1j2_idx2, 4
  %g3k1j2_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j2_b2
  %g3k1j2_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j2_p2, align 16
  %g3k1j2_idx3 = add i32 %sub_lane, 935
  %g3k1j2_b3 = shl i32 %g3k1j2_idx3, 4
  %g3k1j2_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j2_b3
  %g3k1j2_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j2_p3, align 16
  %g3k1j2_lo8 = shufflevector <4 x i32> %g3k1j2_v0, <4 x i32> %g3k1j2_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j2_hi8 = shufflevector <4 x i32> %g3k1j2_v2, <4 x i32> %g3k1j2_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j2_blo = bitcast <8 x i32> %g3k1j2_lo8 to <16 x half>
  %g3k1j2_bhi = bitcast <8 x i32> %g3k1j2_hi8 to <16 x half>
  %g3k1j2_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j2_blo, <8 x float> %g3k0j2_res)
  %g3k1j2_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j2_bhi, <8 x float> %g3k1j2_w0)
  br label %g3k1j2_join
g3k1j2_skip:
  br label %g3k1j2_join
g3k1j2_join:
  %acc_final_2 = phi <8 x float> [ %g3k1j2_w1, %g3k1j2_act ], [ %g3k0j2_res, %g3k1j2_skip ]
  br i1 %jlgt3, label %g3k1j3_act, label %g3k1j3_skip
g3k1j3_act:
  %g3k1j3_idx0 = add i32 %sub_lane, 564
  %g3k1j3_b0 = shl i32 %g3k1j3_idx0, 4
  %g3k1j3_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j3_b0
  %g3k1j3_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j3_p0, align 16
  %g3k1j3_idx1 = add i32 %sub_lane, 693
  %g3k1j3_b1 = shl i32 %g3k1j3_idx1, 4
  %g3k1j3_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j3_b1
  %g3k1j3_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j3_p1, align 16
  %g3k1j3_idx2 = add i32 %sub_lane, 822
  %g3k1j3_b2 = shl i32 %g3k1j3_idx2, 4
  %g3k1j3_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j3_b2
  %g3k1j3_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j3_p2, align 16
  %g3k1j3_idx3 = add i32 %sub_lane, 951
  %g3k1j3_b3 = shl i32 %g3k1j3_idx3, 4
  %g3k1j3_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j3_b3
  %g3k1j3_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j3_p3, align 16
  %g3k1j3_lo8 = shufflevector <4 x i32> %g3k1j3_v0, <4 x i32> %g3k1j3_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j3_hi8 = shufflevector <4 x i32> %g3k1j3_v2, <4 x i32> %g3k1j3_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j3_blo = bitcast <8 x i32> %g3k1j3_lo8 to <16 x half>
  %g3k1j3_bhi = bitcast <8 x i32> %g3k1j3_hi8 to <16 x half>
  %g3k1j3_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j3_blo, <8 x float> %g3k0j3_res)
  %g3k1j3_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j3_bhi, <8 x float> %g3k1j3_w0)
  br label %g3k1j3_join
g3k1j3_skip:
  br label %g3k1j3_join
g3k1j3_join:
  %acc_final_3 = phi <8 x float> [ %g3k1j3_w1, %g3k1j3_act ], [ %g3k0j3_res, %g3k1j3_skip ]
  br i1 %jlgt4, label %g3k1j4_act, label %g3k1j4_skip
g3k1j4_act:
  %g3k1j4_idx0 = add i32 %sub_lane, 580
  %g3k1j4_b0 = shl i32 %g3k1j4_idx0, 4
  %g3k1j4_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j4_b0
  %g3k1j4_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j4_p0, align 16
  %g3k1j4_idx1 = add i32 %sub_lane, 709
  %g3k1j4_b1 = shl i32 %g3k1j4_idx1, 4
  %g3k1j4_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j4_b1
  %g3k1j4_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j4_p1, align 16
  %g3k1j4_idx2 = add i32 %sub_lane, 838
  %g3k1j4_b2 = shl i32 %g3k1j4_idx2, 4
  %g3k1j4_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j4_b2
  %g3k1j4_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j4_p2, align 16
  %g3k1j4_idx3 = add i32 %sub_lane, 967
  %g3k1j4_b3 = shl i32 %g3k1j4_idx3, 4
  %g3k1j4_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j4_b3
  %g3k1j4_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j4_p3, align 16
  %g3k1j4_lo8 = shufflevector <4 x i32> %g3k1j4_v0, <4 x i32> %g3k1j4_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j4_hi8 = shufflevector <4 x i32> %g3k1j4_v2, <4 x i32> %g3k1j4_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j4_blo = bitcast <8 x i32> %g3k1j4_lo8 to <16 x half>
  %g3k1j4_bhi = bitcast <8 x i32> %g3k1j4_hi8 to <16 x half>
  %g3k1j4_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j4_blo, <8 x float> %g3k0j4_res)
  %g3k1j4_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j4_bhi, <8 x float> %g3k1j4_w0)
  br label %g3k1j4_join
g3k1j4_skip:
  br label %g3k1j4_join
g3k1j4_join:
  %acc_final_4 = phi <8 x float> [ %g3k1j4_w1, %g3k1j4_act ], [ %g3k0j4_res, %g3k1j4_skip ]
  br i1 %jlgt5, label %g3k1j5_act, label %g3k1j5_skip
g3k1j5_act:
  %g3k1j5_idx0 = add i32 %sub_lane, 596
  %g3k1j5_b0 = shl i32 %g3k1j5_idx0, 4
  %g3k1j5_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j5_b0
  %g3k1j5_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j5_p0, align 16
  %g3k1j5_idx1 = add i32 %sub_lane, 725
  %g3k1j5_b1 = shl i32 %g3k1j5_idx1, 4
  %g3k1j5_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j5_b1
  %g3k1j5_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j5_p1, align 16
  %g3k1j5_idx2 = add i32 %sub_lane, 854
  %g3k1j5_b2 = shl i32 %g3k1j5_idx2, 4
  %g3k1j5_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j5_b2
  %g3k1j5_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j5_p2, align 16
  %g3k1j5_idx3 = add i32 %sub_lane, 983
  %g3k1j5_b3 = shl i32 %g3k1j5_idx3, 4
  %g3k1j5_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j5_b3
  %g3k1j5_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j5_p3, align 16
  %g3k1j5_lo8 = shufflevector <4 x i32> %g3k1j5_v0, <4 x i32> %g3k1j5_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j5_hi8 = shufflevector <4 x i32> %g3k1j5_v2, <4 x i32> %g3k1j5_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j5_blo = bitcast <8 x i32> %g3k1j5_lo8 to <16 x half>
  %g3k1j5_bhi = bitcast <8 x i32> %g3k1j5_hi8 to <16 x half>
  %g3k1j5_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j5_blo, <8 x float> %g3k0j5_res)
  %g3k1j5_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j5_bhi, <8 x float> %g3k1j5_w0)
  br label %g3k1j5_join
g3k1j5_skip:
  br label %g3k1j5_join
g3k1j5_join:
  %acc_final_5 = phi <8 x float> [ %g3k1j5_w1, %g3k1j5_act ], [ %g3k0j5_res, %g3k1j5_skip ]
  br i1 %jlgt6, label %g3k1j6_act, label %g3k1j6_skip
g3k1j6_act:
  %g3k1j6_idx0 = add i32 %sub_lane, 612
  %g3k1j6_b0 = shl i32 %g3k1j6_idx0, 4
  %g3k1j6_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j6_b0
  %g3k1j6_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j6_p0, align 16
  %g3k1j6_idx1 = add i32 %sub_lane, 741
  %g3k1j6_b1 = shl i32 %g3k1j6_idx1, 4
  %g3k1j6_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j6_b1
  %g3k1j6_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j6_p1, align 16
  %g3k1j6_idx2 = add i32 %sub_lane, 870
  %g3k1j6_b2 = shl i32 %g3k1j6_idx2, 4
  %g3k1j6_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j6_b2
  %g3k1j6_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j6_p2, align 16
  %g3k1j6_idx3 = add i32 %sub_lane, 999
  %g3k1j6_b3 = shl i32 %g3k1j6_idx3, 4
  %g3k1j6_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j6_b3
  %g3k1j6_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j6_p3, align 16
  %g3k1j6_lo8 = shufflevector <4 x i32> %g3k1j6_v0, <4 x i32> %g3k1j6_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j6_hi8 = shufflevector <4 x i32> %g3k1j6_v2, <4 x i32> %g3k1j6_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j6_blo = bitcast <8 x i32> %g3k1j6_lo8 to <16 x half>
  %g3k1j6_bhi = bitcast <8 x i32> %g3k1j6_hi8 to <16 x half>
  %g3k1j6_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j6_blo, <8 x float> %g3k0j6_res)
  %g3k1j6_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j6_bhi, <8 x float> %g3k1j6_w0)
  br label %g3k1j6_join
g3k1j6_skip:
  br label %g3k1j6_join
g3k1j6_join:
  %acc_final_6 = phi <8 x float> [ %g3k1j6_w1, %g3k1j6_act ], [ %g3k0j6_res, %g3k1j6_skip ]
  br i1 %jlgt7, label %g3k1j7_act, label %g3k1j7_skip
g3k1j7_act:
  %g3k1j7_idx0 = add i32 %sub_lane, 628
  %g3k1j7_b0 = shl i32 %g3k1j7_idx0, 4
  %g3k1j7_p0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j7_b0
  %g3k1j7_v0 = load <4 x i32>, ptr addrspace(3) %g3k1j7_p0, align 16
  %g3k1j7_idx1 = add i32 %sub_lane, 757
  %g3k1j7_b1 = shl i32 %g3k1j7_idx1, 4
  %g3k1j7_p1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j7_b1
  %g3k1j7_v1 = load <4 x i32>, ptr addrspace(3) %g3k1j7_p1, align 16
  %g3k1j7_idx2 = add i32 %sub_lane, 886
  %g3k1j7_b2 = shl i32 %g3k1j7_idx2, 4
  %g3k1j7_p2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j7_b2
  %g3k1j7_v2 = load <4 x i32>, ptr addrspace(3) %g3k1j7_p2, align 16
  %g3k1j7_idx3 = add i32 %sub_lane, 1015
  %g3k1j7_b3 = shl i32 %g3k1j7_idx3, 4
  %g3k1j7_p3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %g3k1j7_b3
  %g3k1j7_v3 = load <4 x i32>, ptr addrspace(3) %g3k1j7_p3, align 16
  %g3k1j7_lo8 = shufflevector <4 x i32> %g3k1j7_v0, <4 x i32> %g3k1j7_v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j7_hi8 = shufflevector <4 x i32> %g3k1j7_v2, <4 x i32> %g3k1j7_v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %g3k1j7_blo = bitcast <8 x i32> %g3k1j7_lo8 to <16 x half>
  %g3k1j7_bhi = bitcast <8 x i32> %g3k1j7_hi8 to <16 x half>
  %g3k1j7_w0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_alo, <16 x half> %g3k1j7_blo, <8 x float> %g3k0j7_res)
  %g3k1j7_w1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %g3k1_ahi, <16 x half> %g3k1j7_bhi, <8 x float> %g3k1j7_w0)
  br label %g3k1j7_join
g3k1j7_skip:
  br label %g3k1j7_join
g3k1j7_join:
  %acc_final_7 = phi <8 x float> [ %g3k1j7_w1, %g3k1j7_act ], [ %g3k0j7_res, %g3k1j7_skip ]
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  br label %sb_latch
sb_latch:
  br i1 %has_next, label %sb_loop, label %epilogue
epilogue:
  %eacc_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_0, %sb_latch ]
  %eacc_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_1, %sb_latch ]
  %eacc_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_2, %sb_latch ]
  %eacc_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_3, %sb_latch ]
  %eacc_4 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_4, %sb_latch ]
  %eacc_5 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_5, %sb_latch ]
  %eacc_6 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_6, %sb_latch ]
  %eacc_7 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc_final_7, %sb_latch ]
  %erow_base = add i32 %w8, %half_id
  br i1 %jlgt0, label %epi0_act, label %epi0_skip
epi0_act:
  %epi0_tok = add i32 0, %sub_lane
  %epi0_tokoff = mul i32 %epi0_tok, 144
  %epi0_g0 = extractelement <8 x float> %eacc_0, i32 0
  %epi0_u0 = extractelement <8 x float> %eacc_0, i32 4
  %epi0_eng0 = fmul float %epi0_g0, %neg_log2e
  %epi0_ex0 = call float @llvm.exp2.f32(float %epi0_eng0)
  %epi0_den0 = fadd float %epi0_ex0, 1.0
  %epi0_sig0 = fdiv float %epi0_g0, %epi0_den0
  %epi0_sw0 = fmul float %epi0_sig0, %epi0_u0
  %epi0_h0 = fptrunc float %epi0_sw0 to half
  %epi0_rowoff0 = add i32 %erow_base, 0
  %epi0_rb0 = shl i32 %epi0_rowoff0, 1
  %epi0_off0 = add i32 %epi0_tokoff, %epi0_rb0
  %epi0_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi0_off0
  store half %epi0_h0, ptr addrspace(3) %epi0_ptr0, align 2
  %epi0_g1 = extractelement <8 x float> %eacc_0, i32 1
  %epi0_u1 = extractelement <8 x float> %eacc_0, i32 5
  %epi0_eng1 = fmul float %epi0_g1, %neg_log2e
  %epi0_ex1 = call float @llvm.exp2.f32(float %epi0_eng1)
  %epi0_den1 = fadd float %epi0_ex1, 1.0
  %epi0_sig1 = fdiv float %epi0_g1, %epi0_den1
  %epi0_sw1 = fmul float %epi0_sig1, %epi0_u1
  %epi0_h1 = fptrunc float %epi0_sw1 to half
  %epi0_rowoff1 = add i32 %erow_base, 2
  %epi0_rb1 = shl i32 %epi0_rowoff1, 1
  %epi0_off1 = add i32 %epi0_tokoff, %epi0_rb1
  %epi0_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi0_off1
  store half %epi0_h1, ptr addrspace(3) %epi0_ptr1, align 2
  %epi0_g2 = extractelement <8 x float> %eacc_0, i32 2
  %epi0_u2 = extractelement <8 x float> %eacc_0, i32 6
  %epi0_eng2 = fmul float %epi0_g2, %neg_log2e
  %epi0_ex2 = call float @llvm.exp2.f32(float %epi0_eng2)
  %epi0_den2 = fadd float %epi0_ex2, 1.0
  %epi0_sig2 = fdiv float %epi0_g2, %epi0_den2
  %epi0_sw2 = fmul float %epi0_sig2, %epi0_u2
  %epi0_h2 = fptrunc float %epi0_sw2 to half
  %epi0_rowoff2 = add i32 %erow_base, 4
  %epi0_rb2 = shl i32 %epi0_rowoff2, 1
  %epi0_off2 = add i32 %epi0_tokoff, %epi0_rb2
  %epi0_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi0_off2
  store half %epi0_h2, ptr addrspace(3) %epi0_ptr2, align 2
  %epi0_g3 = extractelement <8 x float> %eacc_0, i32 3
  %epi0_u3 = extractelement <8 x float> %eacc_0, i32 7
  %epi0_eng3 = fmul float %epi0_g3, %neg_log2e
  %epi0_ex3 = call float @llvm.exp2.f32(float %epi0_eng3)
  %epi0_den3 = fadd float %epi0_ex3, 1.0
  %epi0_sig3 = fdiv float %epi0_g3, %epi0_den3
  %epi0_sw3 = fmul float %epi0_sig3, %epi0_u3
  %epi0_h3 = fptrunc float %epi0_sw3 to half
  %epi0_rowoff3 = add i32 %erow_base, 6
  %epi0_rb3 = shl i32 %epi0_rowoff3, 1
  %epi0_off3 = add i32 %epi0_tokoff, %epi0_rb3
  %epi0_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi0_off3
  store half %epi0_h3, ptr addrspace(3) %epi0_ptr3, align 2
  br label %epi0_join
epi0_skip:
  br label %epi0_join
epi0_join:
  br i1 %jlgt1, label %epi1_act, label %epi1_skip
epi1_act:
  %epi1_tok = add i32 16, %sub_lane
  %epi1_tokoff = mul i32 %epi1_tok, 144
  %epi1_g0 = extractelement <8 x float> %eacc_1, i32 0
  %epi1_u0 = extractelement <8 x float> %eacc_1, i32 4
  %epi1_eng0 = fmul float %epi1_g0, %neg_log2e
  %epi1_ex0 = call float @llvm.exp2.f32(float %epi1_eng0)
  %epi1_den0 = fadd float %epi1_ex0, 1.0
  %epi1_sig0 = fdiv float %epi1_g0, %epi1_den0
  %epi1_sw0 = fmul float %epi1_sig0, %epi1_u0
  %epi1_h0 = fptrunc float %epi1_sw0 to half
  %epi1_rowoff0 = add i32 %erow_base, 0
  %epi1_rb0 = shl i32 %epi1_rowoff0, 1
  %epi1_off0 = add i32 %epi1_tokoff, %epi1_rb0
  %epi1_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi1_off0
  store half %epi1_h0, ptr addrspace(3) %epi1_ptr0, align 2
  %epi1_g1 = extractelement <8 x float> %eacc_1, i32 1
  %epi1_u1 = extractelement <8 x float> %eacc_1, i32 5
  %epi1_eng1 = fmul float %epi1_g1, %neg_log2e
  %epi1_ex1 = call float @llvm.exp2.f32(float %epi1_eng1)
  %epi1_den1 = fadd float %epi1_ex1, 1.0
  %epi1_sig1 = fdiv float %epi1_g1, %epi1_den1
  %epi1_sw1 = fmul float %epi1_sig1, %epi1_u1
  %epi1_h1 = fptrunc float %epi1_sw1 to half
  %epi1_rowoff1 = add i32 %erow_base, 2
  %epi1_rb1 = shl i32 %epi1_rowoff1, 1
  %epi1_off1 = add i32 %epi1_tokoff, %epi1_rb1
  %epi1_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi1_off1
  store half %epi1_h1, ptr addrspace(3) %epi1_ptr1, align 2
  %epi1_g2 = extractelement <8 x float> %eacc_1, i32 2
  %epi1_u2 = extractelement <8 x float> %eacc_1, i32 6
  %epi1_eng2 = fmul float %epi1_g2, %neg_log2e
  %epi1_ex2 = call float @llvm.exp2.f32(float %epi1_eng2)
  %epi1_den2 = fadd float %epi1_ex2, 1.0
  %epi1_sig2 = fdiv float %epi1_g2, %epi1_den2
  %epi1_sw2 = fmul float %epi1_sig2, %epi1_u2
  %epi1_h2 = fptrunc float %epi1_sw2 to half
  %epi1_rowoff2 = add i32 %erow_base, 4
  %epi1_rb2 = shl i32 %epi1_rowoff2, 1
  %epi1_off2 = add i32 %epi1_tokoff, %epi1_rb2
  %epi1_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi1_off2
  store half %epi1_h2, ptr addrspace(3) %epi1_ptr2, align 2
  %epi1_g3 = extractelement <8 x float> %eacc_1, i32 3
  %epi1_u3 = extractelement <8 x float> %eacc_1, i32 7
  %epi1_eng3 = fmul float %epi1_g3, %neg_log2e
  %epi1_ex3 = call float @llvm.exp2.f32(float %epi1_eng3)
  %epi1_den3 = fadd float %epi1_ex3, 1.0
  %epi1_sig3 = fdiv float %epi1_g3, %epi1_den3
  %epi1_sw3 = fmul float %epi1_sig3, %epi1_u3
  %epi1_h3 = fptrunc float %epi1_sw3 to half
  %epi1_rowoff3 = add i32 %erow_base, 6
  %epi1_rb3 = shl i32 %epi1_rowoff3, 1
  %epi1_off3 = add i32 %epi1_tokoff, %epi1_rb3
  %epi1_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi1_off3
  store half %epi1_h3, ptr addrspace(3) %epi1_ptr3, align 2
  br label %epi1_join
epi1_skip:
  br label %epi1_join
epi1_join:
  br i1 %jlgt2, label %epi2_act, label %epi2_skip
epi2_act:
  %epi2_tok = add i32 32, %sub_lane
  %epi2_tokoff = mul i32 %epi2_tok, 144
  %epi2_g0 = extractelement <8 x float> %eacc_2, i32 0
  %epi2_u0 = extractelement <8 x float> %eacc_2, i32 4
  %epi2_eng0 = fmul float %epi2_g0, %neg_log2e
  %epi2_ex0 = call float @llvm.exp2.f32(float %epi2_eng0)
  %epi2_den0 = fadd float %epi2_ex0, 1.0
  %epi2_sig0 = fdiv float %epi2_g0, %epi2_den0
  %epi2_sw0 = fmul float %epi2_sig0, %epi2_u0
  %epi2_h0 = fptrunc float %epi2_sw0 to half
  %epi2_rowoff0 = add i32 %erow_base, 0
  %epi2_rb0 = shl i32 %epi2_rowoff0, 1
  %epi2_off0 = add i32 %epi2_tokoff, %epi2_rb0
  %epi2_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi2_off0
  store half %epi2_h0, ptr addrspace(3) %epi2_ptr0, align 2
  %epi2_g1 = extractelement <8 x float> %eacc_2, i32 1
  %epi2_u1 = extractelement <8 x float> %eacc_2, i32 5
  %epi2_eng1 = fmul float %epi2_g1, %neg_log2e
  %epi2_ex1 = call float @llvm.exp2.f32(float %epi2_eng1)
  %epi2_den1 = fadd float %epi2_ex1, 1.0
  %epi2_sig1 = fdiv float %epi2_g1, %epi2_den1
  %epi2_sw1 = fmul float %epi2_sig1, %epi2_u1
  %epi2_h1 = fptrunc float %epi2_sw1 to half
  %epi2_rowoff1 = add i32 %erow_base, 2
  %epi2_rb1 = shl i32 %epi2_rowoff1, 1
  %epi2_off1 = add i32 %epi2_tokoff, %epi2_rb1
  %epi2_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi2_off1
  store half %epi2_h1, ptr addrspace(3) %epi2_ptr1, align 2
  %epi2_g2 = extractelement <8 x float> %eacc_2, i32 2
  %epi2_u2 = extractelement <8 x float> %eacc_2, i32 6
  %epi2_eng2 = fmul float %epi2_g2, %neg_log2e
  %epi2_ex2 = call float @llvm.exp2.f32(float %epi2_eng2)
  %epi2_den2 = fadd float %epi2_ex2, 1.0
  %epi2_sig2 = fdiv float %epi2_g2, %epi2_den2
  %epi2_sw2 = fmul float %epi2_sig2, %epi2_u2
  %epi2_h2 = fptrunc float %epi2_sw2 to half
  %epi2_rowoff2 = add i32 %erow_base, 4
  %epi2_rb2 = shl i32 %epi2_rowoff2, 1
  %epi2_off2 = add i32 %epi2_tokoff, %epi2_rb2
  %epi2_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi2_off2
  store half %epi2_h2, ptr addrspace(3) %epi2_ptr2, align 2
  %epi2_g3 = extractelement <8 x float> %eacc_2, i32 3
  %epi2_u3 = extractelement <8 x float> %eacc_2, i32 7
  %epi2_eng3 = fmul float %epi2_g3, %neg_log2e
  %epi2_ex3 = call float @llvm.exp2.f32(float %epi2_eng3)
  %epi2_den3 = fadd float %epi2_ex3, 1.0
  %epi2_sig3 = fdiv float %epi2_g3, %epi2_den3
  %epi2_sw3 = fmul float %epi2_sig3, %epi2_u3
  %epi2_h3 = fptrunc float %epi2_sw3 to half
  %epi2_rowoff3 = add i32 %erow_base, 6
  %epi2_rb3 = shl i32 %epi2_rowoff3, 1
  %epi2_off3 = add i32 %epi2_tokoff, %epi2_rb3
  %epi2_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi2_off3
  store half %epi2_h3, ptr addrspace(3) %epi2_ptr3, align 2
  br label %epi2_join
epi2_skip:
  br label %epi2_join
epi2_join:
  br i1 %jlgt3, label %epi3_act, label %epi3_skip
epi3_act:
  %epi3_tok = add i32 48, %sub_lane
  %epi3_tokoff = mul i32 %epi3_tok, 144
  %epi3_g0 = extractelement <8 x float> %eacc_3, i32 0
  %epi3_u0 = extractelement <8 x float> %eacc_3, i32 4
  %epi3_eng0 = fmul float %epi3_g0, %neg_log2e
  %epi3_ex0 = call float @llvm.exp2.f32(float %epi3_eng0)
  %epi3_den0 = fadd float %epi3_ex0, 1.0
  %epi3_sig0 = fdiv float %epi3_g0, %epi3_den0
  %epi3_sw0 = fmul float %epi3_sig0, %epi3_u0
  %epi3_h0 = fptrunc float %epi3_sw0 to half
  %epi3_rowoff0 = add i32 %erow_base, 0
  %epi3_rb0 = shl i32 %epi3_rowoff0, 1
  %epi3_off0 = add i32 %epi3_tokoff, %epi3_rb0
  %epi3_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi3_off0
  store half %epi3_h0, ptr addrspace(3) %epi3_ptr0, align 2
  %epi3_g1 = extractelement <8 x float> %eacc_3, i32 1
  %epi3_u1 = extractelement <8 x float> %eacc_3, i32 5
  %epi3_eng1 = fmul float %epi3_g1, %neg_log2e
  %epi3_ex1 = call float @llvm.exp2.f32(float %epi3_eng1)
  %epi3_den1 = fadd float %epi3_ex1, 1.0
  %epi3_sig1 = fdiv float %epi3_g1, %epi3_den1
  %epi3_sw1 = fmul float %epi3_sig1, %epi3_u1
  %epi3_h1 = fptrunc float %epi3_sw1 to half
  %epi3_rowoff1 = add i32 %erow_base, 2
  %epi3_rb1 = shl i32 %epi3_rowoff1, 1
  %epi3_off1 = add i32 %epi3_tokoff, %epi3_rb1
  %epi3_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi3_off1
  store half %epi3_h1, ptr addrspace(3) %epi3_ptr1, align 2
  %epi3_g2 = extractelement <8 x float> %eacc_3, i32 2
  %epi3_u2 = extractelement <8 x float> %eacc_3, i32 6
  %epi3_eng2 = fmul float %epi3_g2, %neg_log2e
  %epi3_ex2 = call float @llvm.exp2.f32(float %epi3_eng2)
  %epi3_den2 = fadd float %epi3_ex2, 1.0
  %epi3_sig2 = fdiv float %epi3_g2, %epi3_den2
  %epi3_sw2 = fmul float %epi3_sig2, %epi3_u2
  %epi3_h2 = fptrunc float %epi3_sw2 to half
  %epi3_rowoff2 = add i32 %erow_base, 4
  %epi3_rb2 = shl i32 %epi3_rowoff2, 1
  %epi3_off2 = add i32 %epi3_tokoff, %epi3_rb2
  %epi3_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi3_off2
  store half %epi3_h2, ptr addrspace(3) %epi3_ptr2, align 2
  %epi3_g3 = extractelement <8 x float> %eacc_3, i32 3
  %epi3_u3 = extractelement <8 x float> %eacc_3, i32 7
  %epi3_eng3 = fmul float %epi3_g3, %neg_log2e
  %epi3_ex3 = call float @llvm.exp2.f32(float %epi3_eng3)
  %epi3_den3 = fadd float %epi3_ex3, 1.0
  %epi3_sig3 = fdiv float %epi3_g3, %epi3_den3
  %epi3_sw3 = fmul float %epi3_sig3, %epi3_u3
  %epi3_h3 = fptrunc float %epi3_sw3 to half
  %epi3_rowoff3 = add i32 %erow_base, 6
  %epi3_rb3 = shl i32 %epi3_rowoff3, 1
  %epi3_off3 = add i32 %epi3_tokoff, %epi3_rb3
  %epi3_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi3_off3
  store half %epi3_h3, ptr addrspace(3) %epi3_ptr3, align 2
  br label %epi3_join
epi3_skip:
  br label %epi3_join
epi3_join:
  br i1 %jlgt4, label %epi4_act, label %epi4_skip
epi4_act:
  %epi4_tok = add i32 64, %sub_lane
  %epi4_tokoff = mul i32 %epi4_tok, 144
  %epi4_g0 = extractelement <8 x float> %eacc_4, i32 0
  %epi4_u0 = extractelement <8 x float> %eacc_4, i32 4
  %epi4_eng0 = fmul float %epi4_g0, %neg_log2e
  %epi4_ex0 = call float @llvm.exp2.f32(float %epi4_eng0)
  %epi4_den0 = fadd float %epi4_ex0, 1.0
  %epi4_sig0 = fdiv float %epi4_g0, %epi4_den0
  %epi4_sw0 = fmul float %epi4_sig0, %epi4_u0
  %epi4_h0 = fptrunc float %epi4_sw0 to half
  %epi4_rowoff0 = add i32 %erow_base, 0
  %epi4_rb0 = shl i32 %epi4_rowoff0, 1
  %epi4_off0 = add i32 %epi4_tokoff, %epi4_rb0
  %epi4_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi4_off0
  store half %epi4_h0, ptr addrspace(3) %epi4_ptr0, align 2
  %epi4_g1 = extractelement <8 x float> %eacc_4, i32 1
  %epi4_u1 = extractelement <8 x float> %eacc_4, i32 5
  %epi4_eng1 = fmul float %epi4_g1, %neg_log2e
  %epi4_ex1 = call float @llvm.exp2.f32(float %epi4_eng1)
  %epi4_den1 = fadd float %epi4_ex1, 1.0
  %epi4_sig1 = fdiv float %epi4_g1, %epi4_den1
  %epi4_sw1 = fmul float %epi4_sig1, %epi4_u1
  %epi4_h1 = fptrunc float %epi4_sw1 to half
  %epi4_rowoff1 = add i32 %erow_base, 2
  %epi4_rb1 = shl i32 %epi4_rowoff1, 1
  %epi4_off1 = add i32 %epi4_tokoff, %epi4_rb1
  %epi4_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi4_off1
  store half %epi4_h1, ptr addrspace(3) %epi4_ptr1, align 2
  %epi4_g2 = extractelement <8 x float> %eacc_4, i32 2
  %epi4_u2 = extractelement <8 x float> %eacc_4, i32 6
  %epi4_eng2 = fmul float %epi4_g2, %neg_log2e
  %epi4_ex2 = call float @llvm.exp2.f32(float %epi4_eng2)
  %epi4_den2 = fadd float %epi4_ex2, 1.0
  %epi4_sig2 = fdiv float %epi4_g2, %epi4_den2
  %epi4_sw2 = fmul float %epi4_sig2, %epi4_u2
  %epi4_h2 = fptrunc float %epi4_sw2 to half
  %epi4_rowoff2 = add i32 %erow_base, 4
  %epi4_rb2 = shl i32 %epi4_rowoff2, 1
  %epi4_off2 = add i32 %epi4_tokoff, %epi4_rb2
  %epi4_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi4_off2
  store half %epi4_h2, ptr addrspace(3) %epi4_ptr2, align 2
  %epi4_g3 = extractelement <8 x float> %eacc_4, i32 3
  %epi4_u3 = extractelement <8 x float> %eacc_4, i32 7
  %epi4_eng3 = fmul float %epi4_g3, %neg_log2e
  %epi4_ex3 = call float @llvm.exp2.f32(float %epi4_eng3)
  %epi4_den3 = fadd float %epi4_ex3, 1.0
  %epi4_sig3 = fdiv float %epi4_g3, %epi4_den3
  %epi4_sw3 = fmul float %epi4_sig3, %epi4_u3
  %epi4_h3 = fptrunc float %epi4_sw3 to half
  %epi4_rowoff3 = add i32 %erow_base, 6
  %epi4_rb3 = shl i32 %epi4_rowoff3, 1
  %epi4_off3 = add i32 %epi4_tokoff, %epi4_rb3
  %epi4_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi4_off3
  store half %epi4_h3, ptr addrspace(3) %epi4_ptr3, align 2
  br label %epi4_join
epi4_skip:
  br label %epi4_join
epi4_join:
  br i1 %jlgt5, label %epi5_act, label %epi5_skip
epi5_act:
  %epi5_tok = add i32 80, %sub_lane
  %epi5_tokoff = mul i32 %epi5_tok, 144
  %epi5_g0 = extractelement <8 x float> %eacc_5, i32 0
  %epi5_u0 = extractelement <8 x float> %eacc_5, i32 4
  %epi5_eng0 = fmul float %epi5_g0, %neg_log2e
  %epi5_ex0 = call float @llvm.exp2.f32(float %epi5_eng0)
  %epi5_den0 = fadd float %epi5_ex0, 1.0
  %epi5_sig0 = fdiv float %epi5_g0, %epi5_den0
  %epi5_sw0 = fmul float %epi5_sig0, %epi5_u0
  %epi5_h0 = fptrunc float %epi5_sw0 to half
  %epi5_rowoff0 = add i32 %erow_base, 0
  %epi5_rb0 = shl i32 %epi5_rowoff0, 1
  %epi5_off0 = add i32 %epi5_tokoff, %epi5_rb0
  %epi5_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi5_off0
  store half %epi5_h0, ptr addrspace(3) %epi5_ptr0, align 2
  %epi5_g1 = extractelement <8 x float> %eacc_5, i32 1
  %epi5_u1 = extractelement <8 x float> %eacc_5, i32 5
  %epi5_eng1 = fmul float %epi5_g1, %neg_log2e
  %epi5_ex1 = call float @llvm.exp2.f32(float %epi5_eng1)
  %epi5_den1 = fadd float %epi5_ex1, 1.0
  %epi5_sig1 = fdiv float %epi5_g1, %epi5_den1
  %epi5_sw1 = fmul float %epi5_sig1, %epi5_u1
  %epi5_h1 = fptrunc float %epi5_sw1 to half
  %epi5_rowoff1 = add i32 %erow_base, 2
  %epi5_rb1 = shl i32 %epi5_rowoff1, 1
  %epi5_off1 = add i32 %epi5_tokoff, %epi5_rb1
  %epi5_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi5_off1
  store half %epi5_h1, ptr addrspace(3) %epi5_ptr1, align 2
  %epi5_g2 = extractelement <8 x float> %eacc_5, i32 2
  %epi5_u2 = extractelement <8 x float> %eacc_5, i32 6
  %epi5_eng2 = fmul float %epi5_g2, %neg_log2e
  %epi5_ex2 = call float @llvm.exp2.f32(float %epi5_eng2)
  %epi5_den2 = fadd float %epi5_ex2, 1.0
  %epi5_sig2 = fdiv float %epi5_g2, %epi5_den2
  %epi5_sw2 = fmul float %epi5_sig2, %epi5_u2
  %epi5_h2 = fptrunc float %epi5_sw2 to half
  %epi5_rowoff2 = add i32 %erow_base, 4
  %epi5_rb2 = shl i32 %epi5_rowoff2, 1
  %epi5_off2 = add i32 %epi5_tokoff, %epi5_rb2
  %epi5_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi5_off2
  store half %epi5_h2, ptr addrspace(3) %epi5_ptr2, align 2
  %epi5_g3 = extractelement <8 x float> %eacc_5, i32 3
  %epi5_u3 = extractelement <8 x float> %eacc_5, i32 7
  %epi5_eng3 = fmul float %epi5_g3, %neg_log2e
  %epi5_ex3 = call float @llvm.exp2.f32(float %epi5_eng3)
  %epi5_den3 = fadd float %epi5_ex3, 1.0
  %epi5_sig3 = fdiv float %epi5_g3, %epi5_den3
  %epi5_sw3 = fmul float %epi5_sig3, %epi5_u3
  %epi5_h3 = fptrunc float %epi5_sw3 to half
  %epi5_rowoff3 = add i32 %erow_base, 6
  %epi5_rb3 = shl i32 %epi5_rowoff3, 1
  %epi5_off3 = add i32 %epi5_tokoff, %epi5_rb3
  %epi5_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi5_off3
  store half %epi5_h3, ptr addrspace(3) %epi5_ptr3, align 2
  br label %epi5_join
epi5_skip:
  br label %epi5_join
epi5_join:
  br i1 %jlgt6, label %epi6_act, label %epi6_skip
epi6_act:
  %epi6_tok = add i32 96, %sub_lane
  %epi6_tokoff = mul i32 %epi6_tok, 144
  %epi6_g0 = extractelement <8 x float> %eacc_6, i32 0
  %epi6_u0 = extractelement <8 x float> %eacc_6, i32 4
  %epi6_eng0 = fmul float %epi6_g0, %neg_log2e
  %epi6_ex0 = call float @llvm.exp2.f32(float %epi6_eng0)
  %epi6_den0 = fadd float %epi6_ex0, 1.0
  %epi6_sig0 = fdiv float %epi6_g0, %epi6_den0
  %epi6_sw0 = fmul float %epi6_sig0, %epi6_u0
  %epi6_h0 = fptrunc float %epi6_sw0 to half
  %epi6_rowoff0 = add i32 %erow_base, 0
  %epi6_rb0 = shl i32 %epi6_rowoff0, 1
  %epi6_off0 = add i32 %epi6_tokoff, %epi6_rb0
  %epi6_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi6_off0
  store half %epi6_h0, ptr addrspace(3) %epi6_ptr0, align 2
  %epi6_g1 = extractelement <8 x float> %eacc_6, i32 1
  %epi6_u1 = extractelement <8 x float> %eacc_6, i32 5
  %epi6_eng1 = fmul float %epi6_g1, %neg_log2e
  %epi6_ex1 = call float @llvm.exp2.f32(float %epi6_eng1)
  %epi6_den1 = fadd float %epi6_ex1, 1.0
  %epi6_sig1 = fdiv float %epi6_g1, %epi6_den1
  %epi6_sw1 = fmul float %epi6_sig1, %epi6_u1
  %epi6_h1 = fptrunc float %epi6_sw1 to half
  %epi6_rowoff1 = add i32 %erow_base, 2
  %epi6_rb1 = shl i32 %epi6_rowoff1, 1
  %epi6_off1 = add i32 %epi6_tokoff, %epi6_rb1
  %epi6_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi6_off1
  store half %epi6_h1, ptr addrspace(3) %epi6_ptr1, align 2
  %epi6_g2 = extractelement <8 x float> %eacc_6, i32 2
  %epi6_u2 = extractelement <8 x float> %eacc_6, i32 6
  %epi6_eng2 = fmul float %epi6_g2, %neg_log2e
  %epi6_ex2 = call float @llvm.exp2.f32(float %epi6_eng2)
  %epi6_den2 = fadd float %epi6_ex2, 1.0
  %epi6_sig2 = fdiv float %epi6_g2, %epi6_den2
  %epi6_sw2 = fmul float %epi6_sig2, %epi6_u2
  %epi6_h2 = fptrunc float %epi6_sw2 to half
  %epi6_rowoff2 = add i32 %erow_base, 4
  %epi6_rb2 = shl i32 %epi6_rowoff2, 1
  %epi6_off2 = add i32 %epi6_tokoff, %epi6_rb2
  %epi6_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi6_off2
  store half %epi6_h2, ptr addrspace(3) %epi6_ptr2, align 2
  %epi6_g3 = extractelement <8 x float> %eacc_6, i32 3
  %epi6_u3 = extractelement <8 x float> %eacc_6, i32 7
  %epi6_eng3 = fmul float %epi6_g3, %neg_log2e
  %epi6_ex3 = call float @llvm.exp2.f32(float %epi6_eng3)
  %epi6_den3 = fadd float %epi6_ex3, 1.0
  %epi6_sig3 = fdiv float %epi6_g3, %epi6_den3
  %epi6_sw3 = fmul float %epi6_sig3, %epi6_u3
  %epi6_h3 = fptrunc float %epi6_sw3 to half
  %epi6_rowoff3 = add i32 %erow_base, 6
  %epi6_rb3 = shl i32 %epi6_rowoff3, 1
  %epi6_off3 = add i32 %epi6_tokoff, %epi6_rb3
  %epi6_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi6_off3
  store half %epi6_h3, ptr addrspace(3) %epi6_ptr3, align 2
  br label %epi6_join
epi6_skip:
  br label %epi6_join
epi6_join:
  br i1 %jlgt7, label %epi7_act, label %epi7_skip
epi7_act:
  %epi7_tok = add i32 112, %sub_lane
  %epi7_tokoff = mul i32 %epi7_tok, 144
  %epi7_g0 = extractelement <8 x float> %eacc_7, i32 0
  %epi7_u0 = extractelement <8 x float> %eacc_7, i32 4
  %epi7_eng0 = fmul float %epi7_g0, %neg_log2e
  %epi7_ex0 = call float @llvm.exp2.f32(float %epi7_eng0)
  %epi7_den0 = fadd float %epi7_ex0, 1.0
  %epi7_sig0 = fdiv float %epi7_g0, %epi7_den0
  %epi7_sw0 = fmul float %epi7_sig0, %epi7_u0
  %epi7_h0 = fptrunc float %epi7_sw0 to half
  %epi7_rowoff0 = add i32 %erow_base, 0
  %epi7_rb0 = shl i32 %epi7_rowoff0, 1
  %epi7_off0 = add i32 %epi7_tokoff, %epi7_rb0
  %epi7_ptr0 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi7_off0
  store half %epi7_h0, ptr addrspace(3) %epi7_ptr0, align 2
  %epi7_g1 = extractelement <8 x float> %eacc_7, i32 1
  %epi7_u1 = extractelement <8 x float> %eacc_7, i32 5
  %epi7_eng1 = fmul float %epi7_g1, %neg_log2e
  %epi7_ex1 = call float @llvm.exp2.f32(float %epi7_eng1)
  %epi7_den1 = fadd float %epi7_ex1, 1.0
  %epi7_sig1 = fdiv float %epi7_g1, %epi7_den1
  %epi7_sw1 = fmul float %epi7_sig1, %epi7_u1
  %epi7_h1 = fptrunc float %epi7_sw1 to half
  %epi7_rowoff1 = add i32 %erow_base, 2
  %epi7_rb1 = shl i32 %epi7_rowoff1, 1
  %epi7_off1 = add i32 %epi7_tokoff, %epi7_rb1
  %epi7_ptr1 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi7_off1
  store half %epi7_h1, ptr addrspace(3) %epi7_ptr1, align 2
  %epi7_g2 = extractelement <8 x float> %eacc_7, i32 2
  %epi7_u2 = extractelement <8 x float> %eacc_7, i32 6
  %epi7_eng2 = fmul float %epi7_g2, %neg_log2e
  %epi7_ex2 = call float @llvm.exp2.f32(float %epi7_eng2)
  %epi7_den2 = fadd float %epi7_ex2, 1.0
  %epi7_sig2 = fdiv float %epi7_g2, %epi7_den2
  %epi7_sw2 = fmul float %epi7_sig2, %epi7_u2
  %epi7_h2 = fptrunc float %epi7_sw2 to half
  %epi7_rowoff2 = add i32 %erow_base, 4
  %epi7_rb2 = shl i32 %epi7_rowoff2, 1
  %epi7_off2 = add i32 %epi7_tokoff, %epi7_rb2
  %epi7_ptr2 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi7_off2
  store half %epi7_h2, ptr addrspace(3) %epi7_ptr2, align 2
  %epi7_g3 = extractelement <8 x float> %eacc_7, i32 3
  %epi7_u3 = extractelement <8 x float> %eacc_7, i32 7
  %epi7_eng3 = fmul float %epi7_g3, %neg_log2e
  %epi7_ex3 = call float @llvm.exp2.f32(float %epi7_eng3)
  %epi7_den3 = fadd float %epi7_ex3, 1.0
  %epi7_sig3 = fdiv float %epi7_g3, %epi7_den3
  %epi7_sw3 = fmul float %epi7_sig3, %epi7_u3
  %epi7_h3 = fptrunc float %epi7_sw3 to half
  %epi7_rowoff3 = add i32 %erow_base, 6
  %epi7_rb3 = shl i32 %epi7_rowoff3, 1
  %epi7_off3 = add i32 %epi7_tokoff, %epi7_rb3
  %epi7_ptr3 = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %epi7_off3
  store half %epi7_h3, ptr addrspace(3) %epi7_ptr3, align 2
  br label %epi7_join
epi7_skip:
  br label %epi7_join
epi7_join:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %st0_chk = add i32 %tid, 0
  %st0_lc = lshr i32 %st0_chk, 3
  %st0_lr8 = and i32 %st0_chk, 7
  %st0_gc = add i32 %col0, %st0_lc
  %st0_gr0 = shl i32 %st0_lr8, 3
  %st0_gr = add i32 %st0_gr0, %row0
  %st0_ok1 = icmp slt i32 %st0_lc, %live_rows
  %st0_ok2 = icmp slt i32 %st0_gc, %n
  %st0_ok3 = icmp slt i32 %st0_gr, %m
  %st0_ok12 = and i1 %st0_ok1, %st0_ok2
  %st0_ok = and i1 %st0_ok12, %st0_ok3
  br i1 %st0_ok, label %st0_body, label %st0_end
st0_body:
  %st0_ldsoff0 = mul i32 %st0_lc, 144
  %st0_lr16 = shl i32 %st0_lr8, 4
  %st0_ldsoff = add i32 %st0_ldsoff0, %st0_lr16
  %st0_gc64 = zext i32 %st0_gc to i64
  %st0_rop = getelementptr i32, ptr addrspace(1) %rol, i64 %st0_gc64
  %st0_dst = load i32, ptr addrspace(1) %st0_rop, align 4
  %st0_dstok = icmp sge i32 %st0_dst, 0
  br i1 %st0_dstok, label %st0_mapped, label %st0_end
st0_mapped:
  %st0_dst64 = zext i32 %st0_dst to i64
  %st0_row = mul i64 %st0_dst64, %m64
  %st0_gr7 = add i32 %st0_gr, 7
  %st0_full = icmp slt i32 %st0_gr7, %m
  %st0_isfast = and i1 %m_al8, %st0_full
  br i1 %st0_isfast, label %st0_fast, label %st0_slow
st0_fast:
  %st0_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_ldsoff
  %st0_sv = load <4 x i32>, ptr addrspace(3) %st0_lp, align 16
  %st0_gr64 = zext i32 %st0_gr to i64
  %st0_yidx = add i64 %st0_row, %st0_gr64
  %st0_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_yidx
  store <4 x i32> %st0_sv, ptr addrspace(1) %st0_yp, align 16
  br label %st0_end
st0_slow:
  %st0_rt0 = add i32 %st0_gr, 0
  %st0_rok0 = icmp slt i32 %st0_rt0, %m
  br i1 %st0_rok0, label %st0_s0, label %st0_n0
st0_s0:
  %st0_t0_off = add i32 %st0_ldsoff, 0
  %st0_t0_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t0_off
  %st0_t0_h = load half, ptr addrspace(3) %st0_t0_lp, align 2
  %st0_t0_rt64 = zext i32 %st0_rt0 to i64
  %st0_t0_yi = add i64 %st0_row, %st0_t0_rt64
  %st0_t0_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t0_yi
  store half %st0_t0_h, ptr addrspace(1) %st0_t0_yp, align 2
  br label %st0_n0
st0_n0:
  %st0_rt1 = add i32 %st0_gr, 1
  %st0_rok1 = icmp slt i32 %st0_rt1, %m
  br i1 %st0_rok1, label %st0_s1, label %st0_n1
st0_s1:
  %st0_t1_off = add i32 %st0_ldsoff, 2
  %st0_t1_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t1_off
  %st0_t1_h = load half, ptr addrspace(3) %st0_t1_lp, align 2
  %st0_t1_rt64 = zext i32 %st0_rt1 to i64
  %st0_t1_yi = add i64 %st0_row, %st0_t1_rt64
  %st0_t1_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t1_yi
  store half %st0_t1_h, ptr addrspace(1) %st0_t1_yp, align 2
  br label %st0_n1
st0_n1:
  %st0_rt2 = add i32 %st0_gr, 2
  %st0_rok2 = icmp slt i32 %st0_rt2, %m
  br i1 %st0_rok2, label %st0_s2, label %st0_n2
st0_s2:
  %st0_t2_off = add i32 %st0_ldsoff, 4
  %st0_t2_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t2_off
  %st0_t2_h = load half, ptr addrspace(3) %st0_t2_lp, align 2
  %st0_t2_rt64 = zext i32 %st0_rt2 to i64
  %st0_t2_yi = add i64 %st0_row, %st0_t2_rt64
  %st0_t2_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t2_yi
  store half %st0_t2_h, ptr addrspace(1) %st0_t2_yp, align 2
  br label %st0_n2
st0_n2:
  %st0_rt3 = add i32 %st0_gr, 3
  %st0_rok3 = icmp slt i32 %st0_rt3, %m
  br i1 %st0_rok3, label %st0_s3, label %st0_n3
st0_s3:
  %st0_t3_off = add i32 %st0_ldsoff, 6
  %st0_t3_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t3_off
  %st0_t3_h = load half, ptr addrspace(3) %st0_t3_lp, align 2
  %st0_t3_rt64 = zext i32 %st0_rt3 to i64
  %st0_t3_yi = add i64 %st0_row, %st0_t3_rt64
  %st0_t3_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t3_yi
  store half %st0_t3_h, ptr addrspace(1) %st0_t3_yp, align 2
  br label %st0_n3
st0_n3:
  %st0_rt4 = add i32 %st0_gr, 4
  %st0_rok4 = icmp slt i32 %st0_rt4, %m
  br i1 %st0_rok4, label %st0_s4, label %st0_n4
st0_s4:
  %st0_t4_off = add i32 %st0_ldsoff, 8
  %st0_t4_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t4_off
  %st0_t4_h = load half, ptr addrspace(3) %st0_t4_lp, align 2
  %st0_t4_rt64 = zext i32 %st0_rt4 to i64
  %st0_t4_yi = add i64 %st0_row, %st0_t4_rt64
  %st0_t4_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t4_yi
  store half %st0_t4_h, ptr addrspace(1) %st0_t4_yp, align 2
  br label %st0_n4
st0_n4:
  %st0_rt5 = add i32 %st0_gr, 5
  %st0_rok5 = icmp slt i32 %st0_rt5, %m
  br i1 %st0_rok5, label %st0_s5, label %st0_n5
st0_s5:
  %st0_t5_off = add i32 %st0_ldsoff, 10
  %st0_t5_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t5_off
  %st0_t5_h = load half, ptr addrspace(3) %st0_t5_lp, align 2
  %st0_t5_rt64 = zext i32 %st0_rt5 to i64
  %st0_t5_yi = add i64 %st0_row, %st0_t5_rt64
  %st0_t5_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t5_yi
  store half %st0_t5_h, ptr addrspace(1) %st0_t5_yp, align 2
  br label %st0_n5
st0_n5:
  %st0_rt6 = add i32 %st0_gr, 6
  %st0_rok6 = icmp slt i32 %st0_rt6, %m
  br i1 %st0_rok6, label %st0_s6, label %st0_n6
st0_s6:
  %st0_t6_off = add i32 %st0_ldsoff, 12
  %st0_t6_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t6_off
  %st0_t6_h = load half, ptr addrspace(3) %st0_t6_lp, align 2
  %st0_t6_rt64 = zext i32 %st0_rt6 to i64
  %st0_t6_yi = add i64 %st0_row, %st0_t6_rt64
  %st0_t6_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t6_yi
  store half %st0_t6_h, ptr addrspace(1) %st0_t6_yp, align 2
  br label %st0_n6
st0_n6:
  %st0_rt7 = add i32 %st0_gr, 7
  %st0_rok7 = icmp slt i32 %st0_rt7, %m
  br i1 %st0_rok7, label %st0_s7, label %st0_n7
st0_s7:
  %st0_t7_off = add i32 %st0_ldsoff, 14
  %st0_t7_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st0_t7_off
  %st0_t7_h = load half, ptr addrspace(3) %st0_t7_lp, align 2
  %st0_t7_rt64 = zext i32 %st0_rt7 to i64
  %st0_t7_yi = add i64 %st0_row, %st0_t7_rt64
  %st0_t7_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st0_t7_yi
  store half %st0_t7_h, ptr addrspace(1) %st0_t7_yp, align 2
  br label %st0_n7
st0_n7:
  br label %st0_end
st0_end:
  %st1_chk = add i32 %tid, 256
  %st1_lc = lshr i32 %st1_chk, 3
  %st1_lr8 = and i32 %st1_chk, 7
  %st1_gc = add i32 %col0, %st1_lc
  %st1_gr0 = shl i32 %st1_lr8, 3
  %st1_gr = add i32 %st1_gr0, %row0
  %st1_ok1 = icmp slt i32 %st1_lc, %live_rows
  %st1_ok2 = icmp slt i32 %st1_gc, %n
  %st1_ok3 = icmp slt i32 %st1_gr, %m
  %st1_ok12 = and i1 %st1_ok1, %st1_ok2
  %st1_ok = and i1 %st1_ok12, %st1_ok3
  br i1 %st1_ok, label %st1_body, label %st1_end
st1_body:
  %st1_ldsoff0 = mul i32 %st1_lc, 144
  %st1_lr16 = shl i32 %st1_lr8, 4
  %st1_ldsoff = add i32 %st1_ldsoff0, %st1_lr16
  %st1_gc64 = zext i32 %st1_gc to i64
  %st1_rop = getelementptr i32, ptr addrspace(1) %rol, i64 %st1_gc64
  %st1_dst = load i32, ptr addrspace(1) %st1_rop, align 4
  %st1_dstok = icmp sge i32 %st1_dst, 0
  br i1 %st1_dstok, label %st1_mapped, label %st1_end
st1_mapped:
  %st1_dst64 = zext i32 %st1_dst to i64
  %st1_row = mul i64 %st1_dst64, %m64
  %st1_gr7 = add i32 %st1_gr, 7
  %st1_full = icmp slt i32 %st1_gr7, %m
  %st1_isfast = and i1 %m_al8, %st1_full
  br i1 %st1_isfast, label %st1_fast, label %st1_slow
st1_fast:
  %st1_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_ldsoff
  %st1_sv = load <4 x i32>, ptr addrspace(3) %st1_lp, align 16
  %st1_gr64 = zext i32 %st1_gr to i64
  %st1_yidx = add i64 %st1_row, %st1_gr64
  %st1_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_yidx
  store <4 x i32> %st1_sv, ptr addrspace(1) %st1_yp, align 16
  br label %st1_end
st1_slow:
  %st1_rt0 = add i32 %st1_gr, 0
  %st1_rok0 = icmp slt i32 %st1_rt0, %m
  br i1 %st1_rok0, label %st1_s0, label %st1_n0
st1_s0:
  %st1_t0_off = add i32 %st1_ldsoff, 0
  %st1_t0_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t0_off
  %st1_t0_h = load half, ptr addrspace(3) %st1_t0_lp, align 2
  %st1_t0_rt64 = zext i32 %st1_rt0 to i64
  %st1_t0_yi = add i64 %st1_row, %st1_t0_rt64
  %st1_t0_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t0_yi
  store half %st1_t0_h, ptr addrspace(1) %st1_t0_yp, align 2
  br label %st1_n0
st1_n0:
  %st1_rt1 = add i32 %st1_gr, 1
  %st1_rok1 = icmp slt i32 %st1_rt1, %m
  br i1 %st1_rok1, label %st1_s1, label %st1_n1
st1_s1:
  %st1_t1_off = add i32 %st1_ldsoff, 2
  %st1_t1_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t1_off
  %st1_t1_h = load half, ptr addrspace(3) %st1_t1_lp, align 2
  %st1_t1_rt64 = zext i32 %st1_rt1 to i64
  %st1_t1_yi = add i64 %st1_row, %st1_t1_rt64
  %st1_t1_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t1_yi
  store half %st1_t1_h, ptr addrspace(1) %st1_t1_yp, align 2
  br label %st1_n1
st1_n1:
  %st1_rt2 = add i32 %st1_gr, 2
  %st1_rok2 = icmp slt i32 %st1_rt2, %m
  br i1 %st1_rok2, label %st1_s2, label %st1_n2
st1_s2:
  %st1_t2_off = add i32 %st1_ldsoff, 4
  %st1_t2_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t2_off
  %st1_t2_h = load half, ptr addrspace(3) %st1_t2_lp, align 2
  %st1_t2_rt64 = zext i32 %st1_rt2 to i64
  %st1_t2_yi = add i64 %st1_row, %st1_t2_rt64
  %st1_t2_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t2_yi
  store half %st1_t2_h, ptr addrspace(1) %st1_t2_yp, align 2
  br label %st1_n2
st1_n2:
  %st1_rt3 = add i32 %st1_gr, 3
  %st1_rok3 = icmp slt i32 %st1_rt3, %m
  br i1 %st1_rok3, label %st1_s3, label %st1_n3
st1_s3:
  %st1_t3_off = add i32 %st1_ldsoff, 6
  %st1_t3_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t3_off
  %st1_t3_h = load half, ptr addrspace(3) %st1_t3_lp, align 2
  %st1_t3_rt64 = zext i32 %st1_rt3 to i64
  %st1_t3_yi = add i64 %st1_row, %st1_t3_rt64
  %st1_t3_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t3_yi
  store half %st1_t3_h, ptr addrspace(1) %st1_t3_yp, align 2
  br label %st1_n3
st1_n3:
  %st1_rt4 = add i32 %st1_gr, 4
  %st1_rok4 = icmp slt i32 %st1_rt4, %m
  br i1 %st1_rok4, label %st1_s4, label %st1_n4
st1_s4:
  %st1_t4_off = add i32 %st1_ldsoff, 8
  %st1_t4_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t4_off
  %st1_t4_h = load half, ptr addrspace(3) %st1_t4_lp, align 2
  %st1_t4_rt64 = zext i32 %st1_rt4 to i64
  %st1_t4_yi = add i64 %st1_row, %st1_t4_rt64
  %st1_t4_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t4_yi
  store half %st1_t4_h, ptr addrspace(1) %st1_t4_yp, align 2
  br label %st1_n4
st1_n4:
  %st1_rt5 = add i32 %st1_gr, 5
  %st1_rok5 = icmp slt i32 %st1_rt5, %m
  br i1 %st1_rok5, label %st1_s5, label %st1_n5
st1_s5:
  %st1_t5_off = add i32 %st1_ldsoff, 10
  %st1_t5_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t5_off
  %st1_t5_h = load half, ptr addrspace(3) %st1_t5_lp, align 2
  %st1_t5_rt64 = zext i32 %st1_rt5 to i64
  %st1_t5_yi = add i64 %st1_row, %st1_t5_rt64
  %st1_t5_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t5_yi
  store half %st1_t5_h, ptr addrspace(1) %st1_t5_yp, align 2
  br label %st1_n5
st1_n5:
  %st1_rt6 = add i32 %st1_gr, 6
  %st1_rok6 = icmp slt i32 %st1_rt6, %m
  br i1 %st1_rok6, label %st1_s6, label %st1_n6
st1_s6:
  %st1_t6_off = add i32 %st1_ldsoff, 12
  %st1_t6_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t6_off
  %st1_t6_h = load half, ptr addrspace(3) %st1_t6_lp, align 2
  %st1_t6_rt64 = zext i32 %st1_rt6 to i64
  %st1_t6_yi = add i64 %st1_row, %st1_t6_rt64
  %st1_t6_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t6_yi
  store half %st1_t6_h, ptr addrspace(1) %st1_t6_yp, align 2
  br label %st1_n6
st1_n6:
  %st1_rt7 = add i32 %st1_gr, 7
  %st1_rok7 = icmp slt i32 %st1_rt7, %m
  br i1 %st1_rok7, label %st1_s7, label %st1_n7
st1_s7:
  %st1_t7_off = add i32 %st1_ldsoff, 14
  %st1_t7_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st1_t7_off
  %st1_t7_h = load half, ptr addrspace(3) %st1_t7_lp, align 2
  %st1_t7_rt64 = zext i32 %st1_rt7 to i64
  %st1_t7_yi = add i64 %st1_row, %st1_t7_rt64
  %st1_t7_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st1_t7_yi
  store half %st1_t7_h, ptr addrspace(1) %st1_t7_yp, align 2
  br label %st1_n7
st1_n7:
  br label %st1_end
st1_end:
  %st2_chk = add i32 %tid, 512
  %st2_lc = lshr i32 %st2_chk, 3
  %st2_lr8 = and i32 %st2_chk, 7
  %st2_gc = add i32 %col0, %st2_lc
  %st2_gr0 = shl i32 %st2_lr8, 3
  %st2_gr = add i32 %st2_gr0, %row0
  %st2_ok1 = icmp slt i32 %st2_lc, %live_rows
  %st2_ok2 = icmp slt i32 %st2_gc, %n
  %st2_ok3 = icmp slt i32 %st2_gr, %m
  %st2_ok12 = and i1 %st2_ok1, %st2_ok2
  %st2_ok = and i1 %st2_ok12, %st2_ok3
  br i1 %st2_ok, label %st2_body, label %st2_end
st2_body:
  %st2_ldsoff0 = mul i32 %st2_lc, 144
  %st2_lr16 = shl i32 %st2_lr8, 4
  %st2_ldsoff = add i32 %st2_ldsoff0, %st2_lr16
  %st2_gc64 = zext i32 %st2_gc to i64
  %st2_rop = getelementptr i32, ptr addrspace(1) %rol, i64 %st2_gc64
  %st2_dst = load i32, ptr addrspace(1) %st2_rop, align 4
  %st2_dstok = icmp sge i32 %st2_dst, 0
  br i1 %st2_dstok, label %st2_mapped, label %st2_end
st2_mapped:
  %st2_dst64 = zext i32 %st2_dst to i64
  %st2_row = mul i64 %st2_dst64, %m64
  %st2_gr7 = add i32 %st2_gr, 7
  %st2_full = icmp slt i32 %st2_gr7, %m
  %st2_isfast = and i1 %m_al8, %st2_full
  br i1 %st2_isfast, label %st2_fast, label %st2_slow
st2_fast:
  %st2_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_ldsoff
  %st2_sv = load <4 x i32>, ptr addrspace(3) %st2_lp, align 16
  %st2_gr64 = zext i32 %st2_gr to i64
  %st2_yidx = add i64 %st2_row, %st2_gr64
  %st2_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_yidx
  store <4 x i32> %st2_sv, ptr addrspace(1) %st2_yp, align 16
  br label %st2_end
st2_slow:
  %st2_rt0 = add i32 %st2_gr, 0
  %st2_rok0 = icmp slt i32 %st2_rt0, %m
  br i1 %st2_rok0, label %st2_s0, label %st2_n0
st2_s0:
  %st2_t0_off = add i32 %st2_ldsoff, 0
  %st2_t0_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t0_off
  %st2_t0_h = load half, ptr addrspace(3) %st2_t0_lp, align 2
  %st2_t0_rt64 = zext i32 %st2_rt0 to i64
  %st2_t0_yi = add i64 %st2_row, %st2_t0_rt64
  %st2_t0_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t0_yi
  store half %st2_t0_h, ptr addrspace(1) %st2_t0_yp, align 2
  br label %st2_n0
st2_n0:
  %st2_rt1 = add i32 %st2_gr, 1
  %st2_rok1 = icmp slt i32 %st2_rt1, %m
  br i1 %st2_rok1, label %st2_s1, label %st2_n1
st2_s1:
  %st2_t1_off = add i32 %st2_ldsoff, 2
  %st2_t1_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t1_off
  %st2_t1_h = load half, ptr addrspace(3) %st2_t1_lp, align 2
  %st2_t1_rt64 = zext i32 %st2_rt1 to i64
  %st2_t1_yi = add i64 %st2_row, %st2_t1_rt64
  %st2_t1_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t1_yi
  store half %st2_t1_h, ptr addrspace(1) %st2_t1_yp, align 2
  br label %st2_n1
st2_n1:
  %st2_rt2 = add i32 %st2_gr, 2
  %st2_rok2 = icmp slt i32 %st2_rt2, %m
  br i1 %st2_rok2, label %st2_s2, label %st2_n2
st2_s2:
  %st2_t2_off = add i32 %st2_ldsoff, 4
  %st2_t2_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t2_off
  %st2_t2_h = load half, ptr addrspace(3) %st2_t2_lp, align 2
  %st2_t2_rt64 = zext i32 %st2_rt2 to i64
  %st2_t2_yi = add i64 %st2_row, %st2_t2_rt64
  %st2_t2_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t2_yi
  store half %st2_t2_h, ptr addrspace(1) %st2_t2_yp, align 2
  br label %st2_n2
st2_n2:
  %st2_rt3 = add i32 %st2_gr, 3
  %st2_rok3 = icmp slt i32 %st2_rt3, %m
  br i1 %st2_rok3, label %st2_s3, label %st2_n3
st2_s3:
  %st2_t3_off = add i32 %st2_ldsoff, 6
  %st2_t3_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t3_off
  %st2_t3_h = load half, ptr addrspace(3) %st2_t3_lp, align 2
  %st2_t3_rt64 = zext i32 %st2_rt3 to i64
  %st2_t3_yi = add i64 %st2_row, %st2_t3_rt64
  %st2_t3_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t3_yi
  store half %st2_t3_h, ptr addrspace(1) %st2_t3_yp, align 2
  br label %st2_n3
st2_n3:
  %st2_rt4 = add i32 %st2_gr, 4
  %st2_rok4 = icmp slt i32 %st2_rt4, %m
  br i1 %st2_rok4, label %st2_s4, label %st2_n4
st2_s4:
  %st2_t4_off = add i32 %st2_ldsoff, 8
  %st2_t4_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t4_off
  %st2_t4_h = load half, ptr addrspace(3) %st2_t4_lp, align 2
  %st2_t4_rt64 = zext i32 %st2_rt4 to i64
  %st2_t4_yi = add i64 %st2_row, %st2_t4_rt64
  %st2_t4_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t4_yi
  store half %st2_t4_h, ptr addrspace(1) %st2_t4_yp, align 2
  br label %st2_n4
st2_n4:
  %st2_rt5 = add i32 %st2_gr, 5
  %st2_rok5 = icmp slt i32 %st2_rt5, %m
  br i1 %st2_rok5, label %st2_s5, label %st2_n5
st2_s5:
  %st2_t5_off = add i32 %st2_ldsoff, 10
  %st2_t5_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t5_off
  %st2_t5_h = load half, ptr addrspace(3) %st2_t5_lp, align 2
  %st2_t5_rt64 = zext i32 %st2_rt5 to i64
  %st2_t5_yi = add i64 %st2_row, %st2_t5_rt64
  %st2_t5_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t5_yi
  store half %st2_t5_h, ptr addrspace(1) %st2_t5_yp, align 2
  br label %st2_n5
st2_n5:
  %st2_rt6 = add i32 %st2_gr, 6
  %st2_rok6 = icmp slt i32 %st2_rt6, %m
  br i1 %st2_rok6, label %st2_s6, label %st2_n6
st2_s6:
  %st2_t6_off = add i32 %st2_ldsoff, 12
  %st2_t6_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t6_off
  %st2_t6_h = load half, ptr addrspace(3) %st2_t6_lp, align 2
  %st2_t6_rt64 = zext i32 %st2_rt6 to i64
  %st2_t6_yi = add i64 %st2_row, %st2_t6_rt64
  %st2_t6_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t6_yi
  store half %st2_t6_h, ptr addrspace(1) %st2_t6_yp, align 2
  br label %st2_n6
st2_n6:
  %st2_rt7 = add i32 %st2_gr, 7
  %st2_rok7 = icmp slt i32 %st2_rt7, %m
  br i1 %st2_rok7, label %st2_s7, label %st2_n7
st2_s7:
  %st2_t7_off = add i32 %st2_ldsoff, 14
  %st2_t7_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st2_t7_off
  %st2_t7_h = load half, ptr addrspace(3) %st2_t7_lp, align 2
  %st2_t7_rt64 = zext i32 %st2_rt7 to i64
  %st2_t7_yi = add i64 %st2_row, %st2_t7_rt64
  %st2_t7_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st2_t7_yi
  store half %st2_t7_h, ptr addrspace(1) %st2_t7_yp, align 2
  br label %st2_n7
st2_n7:
  br label %st2_end
st2_end:
  %st3_chk = add i32 %tid, 768
  %st3_lc = lshr i32 %st3_chk, 3
  %st3_lr8 = and i32 %st3_chk, 7
  %st3_gc = add i32 %col0, %st3_lc
  %st3_gr0 = shl i32 %st3_lr8, 3
  %st3_gr = add i32 %st3_gr0, %row0
  %st3_ok1 = icmp slt i32 %st3_lc, %live_rows
  %st3_ok2 = icmp slt i32 %st3_gc, %n
  %st3_ok3 = icmp slt i32 %st3_gr, %m
  %st3_ok12 = and i1 %st3_ok1, %st3_ok2
  %st3_ok = and i1 %st3_ok12, %st3_ok3
  br i1 %st3_ok, label %st3_body, label %st3_end
st3_body:
  %st3_ldsoff0 = mul i32 %st3_lc, 144
  %st3_lr16 = shl i32 %st3_lr8, 4
  %st3_ldsoff = add i32 %st3_ldsoff0, %st3_lr16
  %st3_gc64 = zext i32 %st3_gc to i64
  %st3_rop = getelementptr i32, ptr addrspace(1) %rol, i64 %st3_gc64
  %st3_dst = load i32, ptr addrspace(1) %st3_rop, align 4
  %st3_dstok = icmp sge i32 %st3_dst, 0
  br i1 %st3_dstok, label %st3_mapped, label %st3_end
st3_mapped:
  %st3_dst64 = zext i32 %st3_dst to i64
  %st3_row = mul i64 %st3_dst64, %m64
  %st3_gr7 = add i32 %st3_gr, 7
  %st3_full = icmp slt i32 %st3_gr7, %m
  %st3_isfast = and i1 %m_al8, %st3_full
  br i1 %st3_isfast, label %st3_fast, label %st3_slow
st3_fast:
  %st3_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_ldsoff
  %st3_sv = load <4 x i32>, ptr addrspace(3) %st3_lp, align 16
  %st3_gr64 = zext i32 %st3_gr to i64
  %st3_yidx = add i64 %st3_row, %st3_gr64
  %st3_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_yidx
  store <4 x i32> %st3_sv, ptr addrspace(1) %st3_yp, align 16
  br label %st3_end
st3_slow:
  %st3_rt0 = add i32 %st3_gr, 0
  %st3_rok0 = icmp slt i32 %st3_rt0, %m
  br i1 %st3_rok0, label %st3_s0, label %st3_n0
st3_s0:
  %st3_t0_off = add i32 %st3_ldsoff, 0
  %st3_t0_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t0_off
  %st3_t0_h = load half, ptr addrspace(3) %st3_t0_lp, align 2
  %st3_t0_rt64 = zext i32 %st3_rt0 to i64
  %st3_t0_yi = add i64 %st3_row, %st3_t0_rt64
  %st3_t0_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t0_yi
  store half %st3_t0_h, ptr addrspace(1) %st3_t0_yp, align 2
  br label %st3_n0
st3_n0:
  %st3_rt1 = add i32 %st3_gr, 1
  %st3_rok1 = icmp slt i32 %st3_rt1, %m
  br i1 %st3_rok1, label %st3_s1, label %st3_n1
st3_s1:
  %st3_t1_off = add i32 %st3_ldsoff, 2
  %st3_t1_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t1_off
  %st3_t1_h = load half, ptr addrspace(3) %st3_t1_lp, align 2
  %st3_t1_rt64 = zext i32 %st3_rt1 to i64
  %st3_t1_yi = add i64 %st3_row, %st3_t1_rt64
  %st3_t1_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t1_yi
  store half %st3_t1_h, ptr addrspace(1) %st3_t1_yp, align 2
  br label %st3_n1
st3_n1:
  %st3_rt2 = add i32 %st3_gr, 2
  %st3_rok2 = icmp slt i32 %st3_rt2, %m
  br i1 %st3_rok2, label %st3_s2, label %st3_n2
st3_s2:
  %st3_t2_off = add i32 %st3_ldsoff, 4
  %st3_t2_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t2_off
  %st3_t2_h = load half, ptr addrspace(3) %st3_t2_lp, align 2
  %st3_t2_rt64 = zext i32 %st3_rt2 to i64
  %st3_t2_yi = add i64 %st3_row, %st3_t2_rt64
  %st3_t2_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t2_yi
  store half %st3_t2_h, ptr addrspace(1) %st3_t2_yp, align 2
  br label %st3_n2
st3_n2:
  %st3_rt3 = add i32 %st3_gr, 3
  %st3_rok3 = icmp slt i32 %st3_rt3, %m
  br i1 %st3_rok3, label %st3_s3, label %st3_n3
st3_s3:
  %st3_t3_off = add i32 %st3_ldsoff, 6
  %st3_t3_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t3_off
  %st3_t3_h = load half, ptr addrspace(3) %st3_t3_lp, align 2
  %st3_t3_rt64 = zext i32 %st3_rt3 to i64
  %st3_t3_yi = add i64 %st3_row, %st3_t3_rt64
  %st3_t3_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t3_yi
  store half %st3_t3_h, ptr addrspace(1) %st3_t3_yp, align 2
  br label %st3_n3
st3_n3:
  %st3_rt4 = add i32 %st3_gr, 4
  %st3_rok4 = icmp slt i32 %st3_rt4, %m
  br i1 %st3_rok4, label %st3_s4, label %st3_n4
st3_s4:
  %st3_t4_off = add i32 %st3_ldsoff, 8
  %st3_t4_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t4_off
  %st3_t4_h = load half, ptr addrspace(3) %st3_t4_lp, align 2
  %st3_t4_rt64 = zext i32 %st3_rt4 to i64
  %st3_t4_yi = add i64 %st3_row, %st3_t4_rt64
  %st3_t4_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t4_yi
  store half %st3_t4_h, ptr addrspace(1) %st3_t4_yp, align 2
  br label %st3_n4
st3_n4:
  %st3_rt5 = add i32 %st3_gr, 5
  %st3_rok5 = icmp slt i32 %st3_rt5, %m
  br i1 %st3_rok5, label %st3_s5, label %st3_n5
st3_s5:
  %st3_t5_off = add i32 %st3_ldsoff, 10
  %st3_t5_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t5_off
  %st3_t5_h = load half, ptr addrspace(3) %st3_t5_lp, align 2
  %st3_t5_rt64 = zext i32 %st3_rt5 to i64
  %st3_t5_yi = add i64 %st3_row, %st3_t5_rt64
  %st3_t5_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t5_yi
  store half %st3_t5_h, ptr addrspace(1) %st3_t5_yp, align 2
  br label %st3_n5
st3_n5:
  %st3_rt6 = add i32 %st3_gr, 6
  %st3_rok6 = icmp slt i32 %st3_rt6, %m
  br i1 %st3_rok6, label %st3_s6, label %st3_n6
st3_s6:
  %st3_t6_off = add i32 %st3_ldsoff, 12
  %st3_t6_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t6_off
  %st3_t6_h = load half, ptr addrspace(3) %st3_t6_lp, align 2
  %st3_t6_rt64 = zext i32 %st3_rt6 to i64
  %st3_t6_yi = add i64 %st3_row, %st3_t6_rt64
  %st3_t6_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t6_yi
  store half %st3_t6_h, ptr addrspace(1) %st3_t6_yp, align 2
  br label %st3_n6
st3_n6:
  %st3_rt7 = add i32 %st3_gr, 7
  %st3_rok7 = icmp slt i32 %st3_rt7, %m
  br i1 %st3_rok7, label %st3_s7, label %st3_n7
st3_s7:
  %st3_t7_off = add i32 %st3_ldsoff, 14
  %st3_t7_lp = getelementptr i8, ptr addrspace(3) @__vein_q5kf16_pair_mapped_lds, i32 %st3_t7_off
  %st3_t7_h = load half, ptr addrspace(3) %st3_t7_lp, align 2
  %st3_t7_rt64 = zext i32 %st3_rt7 to i64
  %st3_t7_yi = add i64 %st3_row, %st3_t7_rt64
  %st3_t7_yp = getelementptr half, ptr addrspace(1) %yl, i64 %st3_t7_yi
  store half %st3_t7_h, ptr addrspace(1) %st3_t7_yp, align 2
  br label %st3_n7
st3_n7:
  br label %st3_end
st3_end:
  ret void
}
