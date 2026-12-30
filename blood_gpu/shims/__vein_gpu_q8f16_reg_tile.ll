define internal void @__vein_gpu_q8f16_reg_tile(i64 %a, i64 %b, i64 %y, i32 %bx, i32 %by, i32 %m, i32 %n, i32 %k, i32 %tid) #902 {
entry:
  %m_ok = icmp sgt i32 %m, 0
  %n_ok = icmp sgt i32 %n, 0
  %mn_ok = and i1 %m_ok, %n_ok
  br i1 %mn_ok, label %active, label %ret_empty
ret_empty:
  ret void
active:
  %al = inttoptr i64 %a to ptr addrspace(1)
  %bl = inttoptr i64 %b to ptr addrspace(1)
  %yl = inttoptr i64 %y to ptr addrspace(1)
  %lane = and i32 %tid, 31
  %sub_lane = and i32 %lane, 15
  %half_id = lshr i32 %lane, 4
  %half_b = icmp ne i32 %half_id, 0
  %rt_add = add i32 %m, 255
  %row_tiles = lshr i32 %rt_add, 8
  %tt_add = add i32 %n, 127
  %tok_tiles = lshr i32 %tt_add, 7
  %linear = mul i32 %by, %row_tiles
  %linear2 = add i32 %linear, %bx
  %k32 = lshr i32 %k, 5
  %k32_64 = zext i32 %k32 to i64
  %m64_wb = zext i32 %m to i64
  %wb0 = mul i64 %m64_wb, %k32_64
  %wb = mul i64 %wb0, 34
  %small = icmp ule i64 %wb, 8388608
  %big = icmp uge i32 %n, 4096
  %large_gt = select i1 %big, i32 1024, i32 4096
  %gt = select i1 %small, i32 256, i32 %large_gt
  %group_tiles = lshr i32 %gt, 7
  %per_group = mul i32 %group_tiles, %row_tiles
  %group = udiv i32 %linear2, %per_group
  %first = mul i32 %group, %group_tiles
  %rem_tok = sub i32 %tok_tiles, %first
  %width_lt = icmp slt i32 %rem_tok, %group_tiles
  %width = select i1 %width_lt, i32 %rem_tok, i32 %group_tiles
  %group_base = mul i32 %group, %per_group
  %rem = sub i32 %linear2, %group_base
  %token_off = urem i32 %rem, %width
  %row_tile = udiv i32 %rem, %width
  %token_tile = add i32 %first, %token_off
  %m_mod = urem i32 %m, 512
  %rg2 = icmp eq i32 %m_mod, 0
  %rows = select i1 %rg2, i32 2, i32 1
  %row_mod = urem i32 %row_tile, %rows
  %wt0 = mul i32 %row_mod, %width
  %group_tile = sub i32 %token_tile, %first
  %within = add i32 %wt0, %group_tile
  %within_mod = urem i32 %within, %rows
  %row_div = udiv i32 %row_tile, %rows
  %row_div_base = mul i32 %row_div, %rows
  %row_tile2 = add i32 %row_div_base, %within_mod
  %within_div = udiv i32 %within, %rows
  %tok_base = sub i32 %token_tile, %group_tile
  %token_tile2 = add i32 %tok_base, %within_div
  %row0 = mul i32 %row_tile2, 256
  %col0 = mul i32 %token_tile2, 128
  %channel = add i32 %row0, %tid
  %n_rem = sub i32 %n, %col0
  %nstage = ashr i32 %k, 6
  br label %setup
setup:
  %k64 = zext i32 %k to i64
  %brow = shl i64 %k64, 1
  %num_kb = lshr i32 %k, 5
  %num_kb64 = zext i32 %num_kb to i64
  %row_bytes = mul i64 %num_kb64, 34
  %ch_live = icmp slt i32 %channel, %m
  %ch_safe = select i1 %ch_live, i32 %channel, i32 0
  %ch_safe64 = zext i32 %ch_safe to i64
  %row_off = mul i64 %ch_safe64, %row_bytes
  %wrow = getelementptr i8, ptr addrspace(1) %al, i64 %row_off
  %count_lt = icmp slt i32 %n_rem, 128
  %count = select i1 %count_lt, i32 %n_rem, i32 128
  %count_m1 = add i32 %count, -1
  %count_m1_64 = zext i32 %count_m1 to i64
  %unit0 = add i32 %tid, 0
  %tok0 = lshr i32 %unit0, 3
  %chk0 = and i32 %unit0, 7
  %tok64_0 = zext i32 %tok0 to i64
  %tok_gt_0 = icmp ugt i64 %tok64_0, %count_m1_64
  %tokc64_0 = select i1 %tok_gt_0, i64 %count_m1_64, i64 %tok64_0
  %tokc_0 = trunc i64 %tokc64_0 to i32
  %tg0 = add i32 %col0, %tokc_0
  %tg64_0 = zext i32 %tg0 to i64
  %xrow0 = mul i64 %tg64_0, %brow
  %xchk16_0 = shl i32 %chk0, 4
  %xchk64_0 = zext i32 %xchk16_0 to i64
  %xoff0 = add i64 %xrow0, %xchk64_0
  %xptr0 = getelementptr i8, ptr addrspace(1) %bl, i64 %xoff0
  %swz0 = and i32 %tok0, 7
  %slotchk0 = xor i32 %chk0, %swz0
  %tok8_0 = shl i32 %tok0, 3
  %slot0 = add i32 %tok8_0, %slotchk0
  %slot16_0 = shl i32 %slot0, 4
  %unit1 = add i32 %tid, 256
  %tok1 = lshr i32 %unit1, 3
  %chk1 = and i32 %unit1, 7
  %tok64_1 = zext i32 %tok1 to i64
  %tok_gt_1 = icmp ugt i64 %tok64_1, %count_m1_64
  %tokc64_1 = select i1 %tok_gt_1, i64 %count_m1_64, i64 %tok64_1
  %tokc_1 = trunc i64 %tokc64_1 to i32
  %tg1 = add i32 %col0, %tokc_1
  %tg64_1 = zext i32 %tg1 to i64
  %xrow1 = mul i64 %tg64_1, %brow
  %xchk16_1 = shl i32 %chk1, 4
  %xchk64_1 = zext i32 %xchk16_1 to i64
  %xoff1 = add i64 %xrow1, %xchk64_1
  %xptr1 = getelementptr i8, ptr addrspace(1) %bl, i64 %xoff1
  %swz1 = and i32 %tok1, 7
  %slotchk1 = xor i32 %chk1, %swz1
  %tok8_1 = shl i32 %tok1, 3
  %slot1 = add i32 %tok8_1, %slotchk1
  %slot16_1 = shl i32 %slot1, 4
  %unit2 = add i32 %tid, 512
  %tok2 = lshr i32 %unit2, 3
  %chk2 = and i32 %unit2, 7
  %tok64_2 = zext i32 %tok2 to i64
  %tok_gt_2 = icmp ugt i64 %tok64_2, %count_m1_64
  %tokc64_2 = select i1 %tok_gt_2, i64 %count_m1_64, i64 %tok64_2
  %tokc_2 = trunc i64 %tokc64_2 to i32
  %tg2 = add i32 %col0, %tokc_2
  %tg64_2 = zext i32 %tg2 to i64
  %xrow2 = mul i64 %tg64_2, %brow
  %xchk16_2 = shl i32 %chk2, 4
  %xchk64_2 = zext i32 %xchk16_2 to i64
  %xoff2 = add i64 %xrow2, %xchk64_2
  %xptr2 = getelementptr i8, ptr addrspace(1) %bl, i64 %xoff2
  %swz2 = and i32 %tok2, 7
  %slotchk2 = xor i32 %chk2, %swz2
  %tok8_2 = shl i32 %tok2, 3
  %slot2 = add i32 %tok8_2, %slotchk2
  %slot16_2 = shl i32 %slot2, 4
  %unit3 = add i32 %tid, 768
  %tok3 = lshr i32 %unit3, 3
  %chk3 = and i32 %unit3, 7
  %tok64_3 = zext i32 %tok3 to i64
  %tok_gt_3 = icmp ugt i64 %tok64_3, %count_m1_64
  %tokc64_3 = select i1 %tok_gt_3, i64 %count_m1_64, i64 %tok64_3
  %tokc_3 = trunc i64 %tokc64_3 to i32
  %tg3 = add i32 %col0, %tokc_3
  %tg64_3 = zext i32 %tg3 to i64
  %xrow3 = mul i64 %tg64_3, %brow
  %xchk16_3 = shl i32 %chk3, 4
  %xchk64_3 = zext i32 %xchk16_3 to i64
  %xoff3 = add i64 %xrow3, %xchk64_3
  %xptr3 = getelementptr i8, ptr addrspace(1) %bl, i64 %xoff3
  %swz3 = and i32 %tok3, 7
  %slotchk3 = xor i32 %chk3, %swz3
  %tok8_3 = shl i32 %tok3, 3
  %slot3 = add i32 %tok8_3, %slotchk3
  %slot16_3 = shl i32 %slot3, 4
  %d0 = load i16, ptr addrspace(1) %wrow, align 2
  %q0a_p = getelementptr i8, ptr addrspace(1) %wrow, i64 2
  %q0a = load <4 x i32>, ptr addrspace(1) %q0a_p, align 2
  %q0b_p = getelementptr i8, ptr addrspace(1) %wrow, i64 18
  %q0b = load <4 x i32>, ptr addrspace(1) %q0b_p, align 2
  %d1_p = getelementptr i8, ptr addrspace(1) %wrow, i64 34
  %d1 = load i16, ptr addrspace(1) %d1_p, align 2
  %q1a_p = getelementptr i8, ptr addrspace(1) %wrow, i64 36
  %q1a = load <4 x i32>, ptr addrspace(1) %q1a_p, align 2
  %q1b_p = getelementptr i8, ptr addrspace(1) %wrow, i64 52
  %q1b = load <4 x i32>, ptr addrspace(1) %q1b_p, align 2
  %xv0_0 = load <4 x i32>, ptr addrspace(1) %xptr0, align 16
  %sptr0_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %slot16_0
  store <4 x i32> %xv0_0, ptr addrspace(3) %sptr0_0, align 16
  %xv0_1 = load <4 x i32>, ptr addrspace(1) %xptr1, align 16
  %sptr0_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %slot16_1
  store <4 x i32> %xv0_1, ptr addrspace(3) %sptr0_1, align 16
  %xv0_2 = load <4 x i32>, ptr addrspace(1) %xptr2, align 16
  %sptr0_2 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %slot16_2
  store <4 x i32> %xv0_2, ptr addrspace(3) %sptr0_2, align 16
  %xv0_3 = load <4 x i32>, ptr addrspace(1) %xptr3, align 16
  %sptr0_3 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %slot16_3
  store <4 x i32> %xv0_3, ptr addrspace(3) %sptr0_3, align 16
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  br label %stage_loop
stage_loop:
  %stage = phi i32 [ 0, %setup ], [ %stage1, %stage_latch ]
  %cur_d0 = phi i16 [ %d0, %setup ], [ %nd0, %stage_latch ]
  %cur_q0a = phi <4 x i32> [ %q0a, %setup ], [ %nq0a, %stage_latch ]
  %cur_q0b = phi <4 x i32> [ %q0b, %setup ], [ %nq0b, %stage_latch ]
  %cur_d1 = phi i16 [ %d1, %setup ], [ %nd1, %stage_latch ]
  %cur_q1a = phi <4 x i32> [ %q1a, %setup ], [ %nq1a, %stage_latch ]
  %cur_q1b = phi <4 x i32> [ %q1b, %setup ], [ %nq1b, %stage_latch ]
  %acc0_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_0_k1p1, %stage_latch ]
  %acc1_0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_0_k1p1, %stage_latch ]
  %acc0_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_1_k1p1, %stage_latch ]
  %acc1_1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_1_k1p1, %stage_latch ]
  %acc0_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_2_k1p1, %stage_latch ]
  %acc1_2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_2_k1p1, %stage_latch ]
  %acc0_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_3_k1p1, %stage_latch ]
  %acc1_3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_3_k1p1, %stage_latch ]
  %acc0_4 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_4_k1p1, %stage_latch ]
  %acc1_4 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_4_k1p1, %stage_latch ]
  %acc0_5 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_5_k1p1, %stage_latch ]
  %acc1_5 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_5_k1p1, %stage_latch ]
  %acc0_6 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_6_k1p1, %stage_latch ]
  %acc1_6 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_6_k1p1, %stage_latch ]
  %acc0_7 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_7_k1p1, %stage_latch ]
  %acc1_7 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_7_k1p1, %stage_latch ]
  %stage1 = add i32 %stage, 1
  %has_next = icmp slt i32 %stage1, %nstage
  %pf_stage = select i1 %has_next, i32 %stage1, i32 %stage
  %pf_stage64 = zext i32 %pf_stage to i64
  %pf_act_off = shl i64 %pf_stage64, 7
  %pf_boff = mul i64 %pf_stage64, 68
  %pf_w = getelementptr i8, ptr addrspace(1) %wrow, i64 %pf_boff
  %cur_buf = and i32 %stage, 1
  %cur_buf_off = shl i32 %cur_buf, 14
  %next_buf = and i32 %stage1, 1
  %next_buf_off = shl i32 %next_buf, 14
  %xptr_pf0 = getelementptr i8, ptr addrspace(1) %xptr0, i64 %pf_act_off
  %xv0 = load <4 x i32>, ptr addrspace(1) %xptr_pf0, align 16
  %xptr_pf1 = getelementptr i8, ptr addrspace(1) %xptr1, i64 %pf_act_off
  %xv1 = load <4 x i32>, ptr addrspace(1) %xptr_pf1, align 16
  %xptr_pf2 = getelementptr i8, ptr addrspace(1) %xptr2, i64 %pf_act_off
  %xv2 = load <4 x i32>, ptr addrspace(1) %xptr_pf2, align 16
  %xptr_pf3 = getelementptr i8, ptr addrspace(1) %xptr3, i64 %pf_act_off
  %xv3 = load <4 x i32>, ptr addrspace(1) %xptr_pf3, align 16
  %magic2 = bitcast i32 -461314944 to <2 x half>
  %dh_k0p0 = bitcast i16 %cur_d0 to half
  %dv_k0p0 = insertelement <2 x half> poison, half %dh_k0p0, i32 0
  %sc_k0p0 = shufflevector <2 x half> %dv_k0p0, <2 x half> poison, <2 x i32> zeroinitializer
  %cx_k0p0 = xor <4 x i32> %cur_q0a, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %rw_k0p0_0 = extractelement <4 x i32> %cx_k0p0, i32 0
  %p0_k0p0_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_0, i32 1684300900, i32 17104900)
  %p1_k0p0_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_0, i32 1684300900, i32 50790918)
  %p0h_k0p0_0 = bitcast i32 %p0_k0p0_0 to <2 x half>
  %p1h_k0p0_0 = bitcast i32 %p1_k0p0_0 to <2 x half>
  %q0_k0p0_0 = fadd <2 x half> %p0h_k0p0_0, %magic2
  %q1_k0p0_0 = fadd <2 x half> %p1h_k0p0_0, %magic2
  %h0_k0p0_0 = fmul <2 x half> %q0_k0p0_0, %sc_k0p0
  %h1_k0p0_0 = fmul <2 x half> %q1_k0p0_0, %sc_k0p0
  %u0_k0p0_0 = bitcast <2 x half> %h0_k0p0_0 to i32
  %u1_k0p0_0 = bitcast <2 x half> %h1_k0p0_0 to i32
  %pu0_k0p0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p0_0 = insertelement <8 x i32> poison, i32 %u0_k0p0_0, i32 0
  %own_k0p0_1 = insertelement <8 x i32> %own_k0p0_0, i32 %u1_k0p0_0, i32 1
  %peer_k0p0_0 = insertelement <8 x i32> poison, i32 %pu0_k0p0_0, i32 0
  %peer_k0p0_1 = insertelement <8 x i32> %peer_k0p0_0, i32 %pu1_k0p0_0, i32 1
  %rw_k0p0_1 = extractelement <4 x i32> %cx_k0p0, i32 1
  %p0_k0p0_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_1, i32 1684300900, i32 17104900)
  %p1_k0p0_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_1, i32 1684300900, i32 50790918)
  %p0h_k0p0_1 = bitcast i32 %p0_k0p0_1 to <2 x half>
  %p1h_k0p0_1 = bitcast i32 %p1_k0p0_1 to <2 x half>
  %q0_k0p0_1 = fadd <2 x half> %p0h_k0p0_1, %magic2
  %q1_k0p0_1 = fadd <2 x half> %p1h_k0p0_1, %magic2
  %h0_k0p0_1 = fmul <2 x half> %q0_k0p0_1, %sc_k0p0
  %h1_k0p0_1 = fmul <2 x half> %q1_k0p0_1, %sc_k0p0
  %u0_k0p0_1 = bitcast <2 x half> %h0_k0p0_1 to i32
  %u1_k0p0_1 = bitcast <2 x half> %h1_k0p0_1 to i32
  %pu0_k0p0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p0_2 = insertelement <8 x i32> %own_k0p0_1, i32 %u0_k0p0_1, i32 2
  %own_k0p0_3 = insertelement <8 x i32> %own_k0p0_2, i32 %u1_k0p0_1, i32 3
  %peer_k0p0_2 = insertelement <8 x i32> %peer_k0p0_1, i32 %pu0_k0p0_1, i32 2
  %peer_k0p0_3 = insertelement <8 x i32> %peer_k0p0_2, i32 %pu1_k0p0_1, i32 3
  %rw_k0p0_2 = extractelement <4 x i32> %cx_k0p0, i32 2
  %p0_k0p0_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_2, i32 1684300900, i32 17104900)
  %p1_k0p0_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_2, i32 1684300900, i32 50790918)
  %p0h_k0p0_2 = bitcast i32 %p0_k0p0_2 to <2 x half>
  %p1h_k0p0_2 = bitcast i32 %p1_k0p0_2 to <2 x half>
  %q0_k0p0_2 = fadd <2 x half> %p0h_k0p0_2, %magic2
  %q1_k0p0_2 = fadd <2 x half> %p1h_k0p0_2, %magic2
  %h0_k0p0_2 = fmul <2 x half> %q0_k0p0_2, %sc_k0p0
  %h1_k0p0_2 = fmul <2 x half> %q1_k0p0_2, %sc_k0p0
  %u0_k0p0_2 = bitcast <2 x half> %h0_k0p0_2 to i32
  %u1_k0p0_2 = bitcast <2 x half> %h1_k0p0_2 to i32
  %pu0_k0p0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p0_4 = insertelement <8 x i32> %own_k0p0_3, i32 %u0_k0p0_2, i32 4
  %own_k0p0_5 = insertelement <8 x i32> %own_k0p0_4, i32 %u1_k0p0_2, i32 5
  %peer_k0p0_4 = insertelement <8 x i32> %peer_k0p0_3, i32 %pu0_k0p0_2, i32 4
  %peer_k0p0_5 = insertelement <8 x i32> %peer_k0p0_4, i32 %pu1_k0p0_2, i32 5
  %rw_k0p0_3 = extractelement <4 x i32> %cx_k0p0, i32 3
  %p0_k0p0_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_3, i32 1684300900, i32 17104900)
  %p1_k0p0_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p0_3, i32 1684300900, i32 50790918)
  %p0h_k0p0_3 = bitcast i32 %p0_k0p0_3 to <2 x half>
  %p1h_k0p0_3 = bitcast i32 %p1_k0p0_3 to <2 x half>
  %q0_k0p0_3 = fadd <2 x half> %p0h_k0p0_3, %magic2
  %q1_k0p0_3 = fadd <2 x half> %p1h_k0p0_3, %magic2
  %h0_k0p0_3 = fmul <2 x half> %q0_k0p0_3, %sc_k0p0
  %h1_k0p0_3 = fmul <2 x half> %q1_k0p0_3, %sc_k0p0
  %u0_k0p0_3 = bitcast <2 x half> %h0_k0p0_3 to i32
  %u1_k0p0_3 = bitcast <2 x half> %h1_k0p0_3 to i32
  %pu0_k0p0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p0_6 = insertelement <8 x i32> %own_k0p0_5, i32 %u0_k0p0_3, i32 6
  %own_k0p0_7 = insertelement <8 x i32> %own_k0p0_6, i32 %u1_k0p0_3, i32 7
  %peer_k0p0_6 = insertelement <8 x i32> %peer_k0p0_5, i32 %pu0_k0p0_3, i32 6
  %peer_k0p0_7 = insertelement <8 x i32> %peer_k0p0_6, i32 %pu1_k0p0_3, i32 7
  %w_own_k0p0 = bitcast <8 x i32> %own_k0p0_7 to <16 x half>
  %w_peer_k0p0 = bitcast <8 x i32> %peer_k0p0_7 to <16 x half>
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_0_0 = and i32 %sub_lane, 7
  %cx_k0p0_0_0 = xor i32 %sw_k0p0_0_0, 0
  %row8_k0p0_0_0 = shl i32 %sub_lane, 3
  %idx_k0p0_0_0 = add i32 %row8_k0p0_0_0, %cx_k0p0_0_0
  %idx16_k0p0_0_0 = shl i32 %idx_k0p0_0_0, 4
  %foff_k0p0_0_0 = add i32 %idx16_k0p0_0_0, 0
  %boff_k0p0_0_0 = add i32 %foff_k0p0_0_0, %cur_buf_off
  %bptr_k0p0_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_0_0
  %bv_k0p0_0_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_0_0, align 16
  %sw_k0p0_0_1 = and i32 %sub_lane, 7
  %cx_k0p0_0_1 = xor i32 %sw_k0p0_0_1, 1
  %row8_k0p0_0_1 = shl i32 %sub_lane, 3
  %idx_k0p0_0_1 = add i32 %row8_k0p0_0_1, %cx_k0p0_0_1
  %idx16_k0p0_0_1 = shl i32 %idx_k0p0_0_1, 4
  %foff_k0p0_0_1 = add i32 %idx16_k0p0_0_1, 0
  %boff_k0p0_0_1 = add i32 %foff_k0p0_0_1, %cur_buf_off
  %bptr_k0p0_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_0_1
  %bv_k0p0_0_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_0_1, align 16
  %av_k0p0_0 = shufflevector <4 x i32> %bv_k0p0_0_0, <4 x i32> %bv_k0p0_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_0 = bitcast <8 x i32> %av_k0p0_0 to <16 x half>
  %acc0_0_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_0, <16 x half> %w_own_k0p0, <8 x float> %acc0_0)
  %acc1_0_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_0, <16 x half> %w_peer_k0p0, <8 x float> %acc1_0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_1_0 = and i32 %sub_lane, 7
  %cx_k0p0_1_0 = xor i32 %sw_k0p0_1_0, 0
  %row8_k0p0_1_0 = shl i32 %sub_lane, 3
  %idx_k0p0_1_0 = add i32 %row8_k0p0_1_0, %cx_k0p0_1_0
  %idx16_k0p0_1_0 = shl i32 %idx_k0p0_1_0, 4
  %foff_k0p0_1_0 = add i32 %idx16_k0p0_1_0, 2048
  %boff_k0p0_1_0 = add i32 %foff_k0p0_1_0, %cur_buf_off
  %bptr_k0p0_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_1_0
  %bv_k0p0_1_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_1_0, align 16
  %sw_k0p0_1_1 = and i32 %sub_lane, 7
  %cx_k0p0_1_1 = xor i32 %sw_k0p0_1_1, 1
  %row8_k0p0_1_1 = shl i32 %sub_lane, 3
  %idx_k0p0_1_1 = add i32 %row8_k0p0_1_1, %cx_k0p0_1_1
  %idx16_k0p0_1_1 = shl i32 %idx_k0p0_1_1, 4
  %foff_k0p0_1_1 = add i32 %idx16_k0p0_1_1, 2048
  %boff_k0p0_1_1 = add i32 %foff_k0p0_1_1, %cur_buf_off
  %bptr_k0p0_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_1_1
  %bv_k0p0_1_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_1_1, align 16
  %av_k0p0_1 = shufflevector <4 x i32> %bv_k0p0_1_0, <4 x i32> %bv_k0p0_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_1 = bitcast <8 x i32> %av_k0p0_1 to <16 x half>
  %acc0_1_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_1, <16 x half> %w_own_k0p0, <8 x float> %acc0_1)
  %acc1_1_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_1, <16 x half> %w_peer_k0p0, <8 x float> %acc1_1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_2_0 = and i32 %sub_lane, 7
  %cx_k0p0_2_0 = xor i32 %sw_k0p0_2_0, 0
  %row8_k0p0_2_0 = shl i32 %sub_lane, 3
  %idx_k0p0_2_0 = add i32 %row8_k0p0_2_0, %cx_k0p0_2_0
  %idx16_k0p0_2_0 = shl i32 %idx_k0p0_2_0, 4
  %foff_k0p0_2_0 = add i32 %idx16_k0p0_2_0, 4096
  %boff_k0p0_2_0 = add i32 %foff_k0p0_2_0, %cur_buf_off
  %bptr_k0p0_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_2_0
  %bv_k0p0_2_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_2_0, align 16
  %sw_k0p0_2_1 = and i32 %sub_lane, 7
  %cx_k0p0_2_1 = xor i32 %sw_k0p0_2_1, 1
  %row8_k0p0_2_1 = shl i32 %sub_lane, 3
  %idx_k0p0_2_1 = add i32 %row8_k0p0_2_1, %cx_k0p0_2_1
  %idx16_k0p0_2_1 = shl i32 %idx_k0p0_2_1, 4
  %foff_k0p0_2_1 = add i32 %idx16_k0p0_2_1, 4096
  %boff_k0p0_2_1 = add i32 %foff_k0p0_2_1, %cur_buf_off
  %bptr_k0p0_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_2_1
  %bv_k0p0_2_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_2_1, align 16
  %av_k0p0_2 = shufflevector <4 x i32> %bv_k0p0_2_0, <4 x i32> %bv_k0p0_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_2 = bitcast <8 x i32> %av_k0p0_2 to <16 x half>
  %acc0_2_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_2, <16 x half> %w_own_k0p0, <8 x float> %acc0_2)
  %acc1_2_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_2, <16 x half> %w_peer_k0p0, <8 x float> %acc1_2)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_3_0 = and i32 %sub_lane, 7
  %cx_k0p0_3_0 = xor i32 %sw_k0p0_3_0, 0
  %row8_k0p0_3_0 = shl i32 %sub_lane, 3
  %idx_k0p0_3_0 = add i32 %row8_k0p0_3_0, %cx_k0p0_3_0
  %idx16_k0p0_3_0 = shl i32 %idx_k0p0_3_0, 4
  %foff_k0p0_3_0 = add i32 %idx16_k0p0_3_0, 6144
  %boff_k0p0_3_0 = add i32 %foff_k0p0_3_0, %cur_buf_off
  %bptr_k0p0_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_3_0
  %bv_k0p0_3_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_3_0, align 16
  %sw_k0p0_3_1 = and i32 %sub_lane, 7
  %cx_k0p0_3_1 = xor i32 %sw_k0p0_3_1, 1
  %row8_k0p0_3_1 = shl i32 %sub_lane, 3
  %idx_k0p0_3_1 = add i32 %row8_k0p0_3_1, %cx_k0p0_3_1
  %idx16_k0p0_3_1 = shl i32 %idx_k0p0_3_1, 4
  %foff_k0p0_3_1 = add i32 %idx16_k0p0_3_1, 6144
  %boff_k0p0_3_1 = add i32 %foff_k0p0_3_1, %cur_buf_off
  %bptr_k0p0_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_3_1
  %bv_k0p0_3_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_3_1, align 16
  %av_k0p0_3 = shufflevector <4 x i32> %bv_k0p0_3_0, <4 x i32> %bv_k0p0_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_3 = bitcast <8 x i32> %av_k0p0_3 to <16 x half>
  %acc0_3_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_3, <16 x half> %w_own_k0p0, <8 x float> %acc0_3)
  %acc1_3_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_3, <16 x half> %w_peer_k0p0, <8 x float> %acc1_3)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_4_0 = and i32 %sub_lane, 7
  %cx_k0p0_4_0 = xor i32 %sw_k0p0_4_0, 0
  %row8_k0p0_4_0 = shl i32 %sub_lane, 3
  %idx_k0p0_4_0 = add i32 %row8_k0p0_4_0, %cx_k0p0_4_0
  %idx16_k0p0_4_0 = shl i32 %idx_k0p0_4_0, 4
  %foff_k0p0_4_0 = add i32 %idx16_k0p0_4_0, 8192
  %boff_k0p0_4_0 = add i32 %foff_k0p0_4_0, %cur_buf_off
  %bptr_k0p0_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_4_0
  %bv_k0p0_4_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_4_0, align 16
  %sw_k0p0_4_1 = and i32 %sub_lane, 7
  %cx_k0p0_4_1 = xor i32 %sw_k0p0_4_1, 1
  %row8_k0p0_4_1 = shl i32 %sub_lane, 3
  %idx_k0p0_4_1 = add i32 %row8_k0p0_4_1, %cx_k0p0_4_1
  %idx16_k0p0_4_1 = shl i32 %idx_k0p0_4_1, 4
  %foff_k0p0_4_1 = add i32 %idx16_k0p0_4_1, 8192
  %boff_k0p0_4_1 = add i32 %foff_k0p0_4_1, %cur_buf_off
  %bptr_k0p0_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_4_1
  %bv_k0p0_4_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_4_1, align 16
  %av_k0p0_4 = shufflevector <4 x i32> %bv_k0p0_4_0, <4 x i32> %bv_k0p0_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_4 = bitcast <8 x i32> %av_k0p0_4 to <16 x half>
  %acc0_4_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_4, <16 x half> %w_own_k0p0, <8 x float> %acc0_4)
  %acc1_4_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_4, <16 x half> %w_peer_k0p0, <8 x float> %acc1_4)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_5_0 = and i32 %sub_lane, 7
  %cx_k0p0_5_0 = xor i32 %sw_k0p0_5_0, 0
  %row8_k0p0_5_0 = shl i32 %sub_lane, 3
  %idx_k0p0_5_0 = add i32 %row8_k0p0_5_0, %cx_k0p0_5_0
  %idx16_k0p0_5_0 = shl i32 %idx_k0p0_5_0, 4
  %foff_k0p0_5_0 = add i32 %idx16_k0p0_5_0, 10240
  %boff_k0p0_5_0 = add i32 %foff_k0p0_5_0, %cur_buf_off
  %bptr_k0p0_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_5_0
  %bv_k0p0_5_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_5_0, align 16
  %sw_k0p0_5_1 = and i32 %sub_lane, 7
  %cx_k0p0_5_1 = xor i32 %sw_k0p0_5_1, 1
  %row8_k0p0_5_1 = shl i32 %sub_lane, 3
  %idx_k0p0_5_1 = add i32 %row8_k0p0_5_1, %cx_k0p0_5_1
  %idx16_k0p0_5_1 = shl i32 %idx_k0p0_5_1, 4
  %foff_k0p0_5_1 = add i32 %idx16_k0p0_5_1, 10240
  %boff_k0p0_5_1 = add i32 %foff_k0p0_5_1, %cur_buf_off
  %bptr_k0p0_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_5_1
  %bv_k0p0_5_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_5_1, align 16
  %av_k0p0_5 = shufflevector <4 x i32> %bv_k0p0_5_0, <4 x i32> %bv_k0p0_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_5 = bitcast <8 x i32> %av_k0p0_5 to <16 x half>
  %acc0_5_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_5, <16 x half> %w_own_k0p0, <8 x float> %acc0_5)
  %acc1_5_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_5, <16 x half> %w_peer_k0p0, <8 x float> %acc1_5)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_6_0 = and i32 %sub_lane, 7
  %cx_k0p0_6_0 = xor i32 %sw_k0p0_6_0, 0
  %row8_k0p0_6_0 = shl i32 %sub_lane, 3
  %idx_k0p0_6_0 = add i32 %row8_k0p0_6_0, %cx_k0p0_6_0
  %idx16_k0p0_6_0 = shl i32 %idx_k0p0_6_0, 4
  %foff_k0p0_6_0 = add i32 %idx16_k0p0_6_0, 12288
  %boff_k0p0_6_0 = add i32 %foff_k0p0_6_0, %cur_buf_off
  %bptr_k0p0_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_6_0
  %bv_k0p0_6_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_6_0, align 16
  %sw_k0p0_6_1 = and i32 %sub_lane, 7
  %cx_k0p0_6_1 = xor i32 %sw_k0p0_6_1, 1
  %row8_k0p0_6_1 = shl i32 %sub_lane, 3
  %idx_k0p0_6_1 = add i32 %row8_k0p0_6_1, %cx_k0p0_6_1
  %idx16_k0p0_6_1 = shl i32 %idx_k0p0_6_1, 4
  %foff_k0p0_6_1 = add i32 %idx16_k0p0_6_1, 12288
  %boff_k0p0_6_1 = add i32 %foff_k0p0_6_1, %cur_buf_off
  %bptr_k0p0_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_6_1
  %bv_k0p0_6_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_6_1, align 16
  %av_k0p0_6 = shufflevector <4 x i32> %bv_k0p0_6_0, <4 x i32> %bv_k0p0_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_6 = bitcast <8 x i32> %av_k0p0_6 to <16 x half>
  %acc0_6_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_6, <16 x half> %w_own_k0p0, <8 x float> %acc0_6)
  %acc1_6_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_6, <16 x half> %w_peer_k0p0, <8 x float> %acc1_6)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p0_7_0 = and i32 %sub_lane, 7
  %cx_k0p0_7_0 = xor i32 %sw_k0p0_7_0, 0
  %row8_k0p0_7_0 = shl i32 %sub_lane, 3
  %idx_k0p0_7_0 = add i32 %row8_k0p0_7_0, %cx_k0p0_7_0
  %idx16_k0p0_7_0 = shl i32 %idx_k0p0_7_0, 4
  %foff_k0p0_7_0 = add i32 %idx16_k0p0_7_0, 14336
  %boff_k0p0_7_0 = add i32 %foff_k0p0_7_0, %cur_buf_off
  %bptr_k0p0_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_7_0
  %bv_k0p0_7_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_7_0, align 16
  %sw_k0p0_7_1 = and i32 %sub_lane, 7
  %cx_k0p0_7_1 = xor i32 %sw_k0p0_7_1, 1
  %row8_k0p0_7_1 = shl i32 %sub_lane, 3
  %idx_k0p0_7_1 = add i32 %row8_k0p0_7_1, %cx_k0p0_7_1
  %idx16_k0p0_7_1 = shl i32 %idx_k0p0_7_1, 4
  %foff_k0p0_7_1 = add i32 %idx16_k0p0_7_1, 14336
  %boff_k0p0_7_1 = add i32 %foff_k0p0_7_1, %cur_buf_off
  %bptr_k0p0_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p0_7_1
  %bv_k0p0_7_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p0_7_1, align 16
  %av_k0p0_7 = shufflevector <4 x i32> %bv_k0p0_7_0, <4 x i32> %bv_k0p0_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p0_7 = bitcast <8 x i32> %av_k0p0_7 to <16 x half>
  %acc0_7_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_7, <16 x half> %w_own_k0p0, <8 x float> %acc0_7)
  %acc1_7_k0p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p0_7, <16 x half> %w_peer_k0p0, <8 x float> %acc1_7)
  %dh_k0p1 = bitcast i16 %cur_d0 to half
  %dv_k0p1 = insertelement <2 x half> poison, half %dh_k0p1, i32 0
  %sc_k0p1 = shufflevector <2 x half> %dv_k0p1, <2 x half> poison, <2 x i32> zeroinitializer
  %cx_k0p1 = xor <4 x i32> %cur_q0b, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %rw_k0p1_0 = extractelement <4 x i32> %cx_k0p1, i32 0
  %p0_k0p1_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_0, i32 1684300900, i32 17104900)
  %p1_k0p1_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_0, i32 1684300900, i32 50790918)
  %p0h_k0p1_0 = bitcast i32 %p0_k0p1_0 to <2 x half>
  %p1h_k0p1_0 = bitcast i32 %p1_k0p1_0 to <2 x half>
  %q0_k0p1_0 = fadd <2 x half> %p0h_k0p1_0, %magic2
  %q1_k0p1_0 = fadd <2 x half> %p1h_k0p1_0, %magic2
  %h0_k0p1_0 = fmul <2 x half> %q0_k0p1_0, %sc_k0p1
  %h1_k0p1_0 = fmul <2 x half> %q1_k0p1_0, %sc_k0p1
  %u0_k0p1_0 = bitcast <2 x half> %h0_k0p1_0 to i32
  %u1_k0p1_0 = bitcast <2 x half> %h1_k0p1_0 to i32
  %pu0_k0p1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p1_0 = insertelement <8 x i32> poison, i32 %u0_k0p1_0, i32 0
  %own_k0p1_1 = insertelement <8 x i32> %own_k0p1_0, i32 %u1_k0p1_0, i32 1
  %peer_k0p1_0 = insertelement <8 x i32> poison, i32 %pu0_k0p1_0, i32 0
  %peer_k0p1_1 = insertelement <8 x i32> %peer_k0p1_0, i32 %pu1_k0p1_0, i32 1
  %rw_k0p1_1 = extractelement <4 x i32> %cx_k0p1, i32 1
  %p0_k0p1_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_1, i32 1684300900, i32 17104900)
  %p1_k0p1_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_1, i32 1684300900, i32 50790918)
  %p0h_k0p1_1 = bitcast i32 %p0_k0p1_1 to <2 x half>
  %p1h_k0p1_1 = bitcast i32 %p1_k0p1_1 to <2 x half>
  %q0_k0p1_1 = fadd <2 x half> %p0h_k0p1_1, %magic2
  %q1_k0p1_1 = fadd <2 x half> %p1h_k0p1_1, %magic2
  %h0_k0p1_1 = fmul <2 x half> %q0_k0p1_1, %sc_k0p1
  %h1_k0p1_1 = fmul <2 x half> %q1_k0p1_1, %sc_k0p1
  %u0_k0p1_1 = bitcast <2 x half> %h0_k0p1_1 to i32
  %u1_k0p1_1 = bitcast <2 x half> %h1_k0p1_1 to i32
  %pu0_k0p1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p1_2 = insertelement <8 x i32> %own_k0p1_1, i32 %u0_k0p1_1, i32 2
  %own_k0p1_3 = insertelement <8 x i32> %own_k0p1_2, i32 %u1_k0p1_1, i32 3
  %peer_k0p1_2 = insertelement <8 x i32> %peer_k0p1_1, i32 %pu0_k0p1_1, i32 2
  %peer_k0p1_3 = insertelement <8 x i32> %peer_k0p1_2, i32 %pu1_k0p1_1, i32 3
  %rw_k0p1_2 = extractelement <4 x i32> %cx_k0p1, i32 2
  %p0_k0p1_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_2, i32 1684300900, i32 17104900)
  %p1_k0p1_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_2, i32 1684300900, i32 50790918)
  %p0h_k0p1_2 = bitcast i32 %p0_k0p1_2 to <2 x half>
  %p1h_k0p1_2 = bitcast i32 %p1_k0p1_2 to <2 x half>
  %q0_k0p1_2 = fadd <2 x half> %p0h_k0p1_2, %magic2
  %q1_k0p1_2 = fadd <2 x half> %p1h_k0p1_2, %magic2
  %h0_k0p1_2 = fmul <2 x half> %q0_k0p1_2, %sc_k0p1
  %h1_k0p1_2 = fmul <2 x half> %q1_k0p1_2, %sc_k0p1
  %u0_k0p1_2 = bitcast <2 x half> %h0_k0p1_2 to i32
  %u1_k0p1_2 = bitcast <2 x half> %h1_k0p1_2 to i32
  %pu0_k0p1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p1_4 = insertelement <8 x i32> %own_k0p1_3, i32 %u0_k0p1_2, i32 4
  %own_k0p1_5 = insertelement <8 x i32> %own_k0p1_4, i32 %u1_k0p1_2, i32 5
  %peer_k0p1_4 = insertelement <8 x i32> %peer_k0p1_3, i32 %pu0_k0p1_2, i32 4
  %peer_k0p1_5 = insertelement <8 x i32> %peer_k0p1_4, i32 %pu1_k0p1_2, i32 5
  %rw_k0p1_3 = extractelement <4 x i32> %cx_k0p1, i32 3
  %p0_k0p1_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_3, i32 1684300900, i32 17104900)
  %p1_k0p1_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k0p1_3, i32 1684300900, i32 50790918)
  %p0h_k0p1_3 = bitcast i32 %p0_k0p1_3 to <2 x half>
  %p1h_k0p1_3 = bitcast i32 %p1_k0p1_3 to <2 x half>
  %q0_k0p1_3 = fadd <2 x half> %p0h_k0p1_3, %magic2
  %q1_k0p1_3 = fadd <2 x half> %p1h_k0p1_3, %magic2
  %h0_k0p1_3 = fmul <2 x half> %q0_k0p1_3, %sc_k0p1
  %h1_k0p1_3 = fmul <2 x half> %q1_k0p1_3, %sc_k0p1
  %u0_k0p1_3 = bitcast <2 x half> %h0_k0p1_3 to i32
  %u1_k0p1_3 = bitcast <2 x half> %h1_k0p1_3 to i32
  %pu0_k0p1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k0p1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k0p1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k0p1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k0p1_6 = insertelement <8 x i32> %own_k0p1_5, i32 %u0_k0p1_3, i32 6
  %own_k0p1_7 = insertelement <8 x i32> %own_k0p1_6, i32 %u1_k0p1_3, i32 7
  %peer_k0p1_6 = insertelement <8 x i32> %peer_k0p1_5, i32 %pu0_k0p1_3, i32 6
  %peer_k0p1_7 = insertelement <8 x i32> %peer_k0p1_6, i32 %pu1_k0p1_3, i32 7
  %w_own_k0p1 = bitcast <8 x i32> %own_k0p1_7 to <16 x half>
  %w_peer_k0p1 = bitcast <8 x i32> %peer_k0p1_7 to <16 x half>
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_0_0 = and i32 %sub_lane, 7
  %cx_k0p1_0_0 = xor i32 %sw_k0p1_0_0, 2
  %row8_k0p1_0_0 = shl i32 %sub_lane, 3
  %idx_k0p1_0_0 = add i32 %row8_k0p1_0_0, %cx_k0p1_0_0
  %idx16_k0p1_0_0 = shl i32 %idx_k0p1_0_0, 4
  %foff_k0p1_0_0 = add i32 %idx16_k0p1_0_0, 0
  %boff_k0p1_0_0 = add i32 %foff_k0p1_0_0, %cur_buf_off
  %bptr_k0p1_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_0_0
  %bv_k0p1_0_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_0_0, align 16
  %sw_k0p1_0_1 = and i32 %sub_lane, 7
  %cx_k0p1_0_1 = xor i32 %sw_k0p1_0_1, 3
  %row8_k0p1_0_1 = shl i32 %sub_lane, 3
  %idx_k0p1_0_1 = add i32 %row8_k0p1_0_1, %cx_k0p1_0_1
  %idx16_k0p1_0_1 = shl i32 %idx_k0p1_0_1, 4
  %foff_k0p1_0_1 = add i32 %idx16_k0p1_0_1, 0
  %boff_k0p1_0_1 = add i32 %foff_k0p1_0_1, %cur_buf_off
  %bptr_k0p1_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_0_1
  %bv_k0p1_0_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_0_1, align 16
  %av_k0p1_0 = shufflevector <4 x i32> %bv_k0p1_0_0, <4 x i32> %bv_k0p1_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_0 = bitcast <8 x i32> %av_k0p1_0 to <16 x half>
  %acc0_0_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_0, <16 x half> %w_own_k0p1, <8 x float> %acc0_0_k0p0)
  %acc1_0_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_0, <16 x half> %w_peer_k0p1, <8 x float> %acc1_0_k0p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_1_0 = and i32 %sub_lane, 7
  %cx_k0p1_1_0 = xor i32 %sw_k0p1_1_0, 2
  %row8_k0p1_1_0 = shl i32 %sub_lane, 3
  %idx_k0p1_1_0 = add i32 %row8_k0p1_1_0, %cx_k0p1_1_0
  %idx16_k0p1_1_0 = shl i32 %idx_k0p1_1_0, 4
  %foff_k0p1_1_0 = add i32 %idx16_k0p1_1_0, 2048
  %boff_k0p1_1_0 = add i32 %foff_k0p1_1_0, %cur_buf_off
  %bptr_k0p1_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_1_0
  %bv_k0p1_1_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_1_0, align 16
  %sw_k0p1_1_1 = and i32 %sub_lane, 7
  %cx_k0p1_1_1 = xor i32 %sw_k0p1_1_1, 3
  %row8_k0p1_1_1 = shl i32 %sub_lane, 3
  %idx_k0p1_1_1 = add i32 %row8_k0p1_1_1, %cx_k0p1_1_1
  %idx16_k0p1_1_1 = shl i32 %idx_k0p1_1_1, 4
  %foff_k0p1_1_1 = add i32 %idx16_k0p1_1_1, 2048
  %boff_k0p1_1_1 = add i32 %foff_k0p1_1_1, %cur_buf_off
  %bptr_k0p1_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_1_1
  %bv_k0p1_1_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_1_1, align 16
  %av_k0p1_1 = shufflevector <4 x i32> %bv_k0p1_1_0, <4 x i32> %bv_k0p1_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_1 = bitcast <8 x i32> %av_k0p1_1 to <16 x half>
  %acc0_1_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_1, <16 x half> %w_own_k0p1, <8 x float> %acc0_1_k0p0)
  %acc1_1_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_1, <16 x half> %w_peer_k0p1, <8 x float> %acc1_1_k0p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_2_0 = and i32 %sub_lane, 7
  %cx_k0p1_2_0 = xor i32 %sw_k0p1_2_0, 2
  %row8_k0p1_2_0 = shl i32 %sub_lane, 3
  %idx_k0p1_2_0 = add i32 %row8_k0p1_2_0, %cx_k0p1_2_0
  %idx16_k0p1_2_0 = shl i32 %idx_k0p1_2_0, 4
  %foff_k0p1_2_0 = add i32 %idx16_k0p1_2_0, 4096
  %boff_k0p1_2_0 = add i32 %foff_k0p1_2_0, %cur_buf_off
  %bptr_k0p1_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_2_0
  %bv_k0p1_2_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_2_0, align 16
  %sw_k0p1_2_1 = and i32 %sub_lane, 7
  %cx_k0p1_2_1 = xor i32 %sw_k0p1_2_1, 3
  %row8_k0p1_2_1 = shl i32 %sub_lane, 3
  %idx_k0p1_2_1 = add i32 %row8_k0p1_2_1, %cx_k0p1_2_1
  %idx16_k0p1_2_1 = shl i32 %idx_k0p1_2_1, 4
  %foff_k0p1_2_1 = add i32 %idx16_k0p1_2_1, 4096
  %boff_k0p1_2_1 = add i32 %foff_k0p1_2_1, %cur_buf_off
  %bptr_k0p1_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_2_1
  %bv_k0p1_2_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_2_1, align 16
  %av_k0p1_2 = shufflevector <4 x i32> %bv_k0p1_2_0, <4 x i32> %bv_k0p1_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_2 = bitcast <8 x i32> %av_k0p1_2 to <16 x half>
  %acc0_2_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_2, <16 x half> %w_own_k0p1, <8 x float> %acc0_2_k0p0)
  %acc1_2_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_2, <16 x half> %w_peer_k0p1, <8 x float> %acc1_2_k0p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_3_0 = and i32 %sub_lane, 7
  %cx_k0p1_3_0 = xor i32 %sw_k0p1_3_0, 2
  %row8_k0p1_3_0 = shl i32 %sub_lane, 3
  %idx_k0p1_3_0 = add i32 %row8_k0p1_3_0, %cx_k0p1_3_0
  %idx16_k0p1_3_0 = shl i32 %idx_k0p1_3_0, 4
  %foff_k0p1_3_0 = add i32 %idx16_k0p1_3_0, 6144
  %boff_k0p1_3_0 = add i32 %foff_k0p1_3_0, %cur_buf_off
  %bptr_k0p1_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_3_0
  %bv_k0p1_3_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_3_0, align 16
  %sw_k0p1_3_1 = and i32 %sub_lane, 7
  %cx_k0p1_3_1 = xor i32 %sw_k0p1_3_1, 3
  %row8_k0p1_3_1 = shl i32 %sub_lane, 3
  %idx_k0p1_3_1 = add i32 %row8_k0p1_3_1, %cx_k0p1_3_1
  %idx16_k0p1_3_1 = shl i32 %idx_k0p1_3_1, 4
  %foff_k0p1_3_1 = add i32 %idx16_k0p1_3_1, 6144
  %boff_k0p1_3_1 = add i32 %foff_k0p1_3_1, %cur_buf_off
  %bptr_k0p1_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_3_1
  %bv_k0p1_3_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_3_1, align 16
  %av_k0p1_3 = shufflevector <4 x i32> %bv_k0p1_3_0, <4 x i32> %bv_k0p1_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_3 = bitcast <8 x i32> %av_k0p1_3 to <16 x half>
  %acc0_3_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_3, <16 x half> %w_own_k0p1, <8 x float> %acc0_3_k0p0)
  %acc1_3_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_3, <16 x half> %w_peer_k0p1, <8 x float> %acc1_3_k0p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_4_0 = and i32 %sub_lane, 7
  %cx_k0p1_4_0 = xor i32 %sw_k0p1_4_0, 2
  %row8_k0p1_4_0 = shl i32 %sub_lane, 3
  %idx_k0p1_4_0 = add i32 %row8_k0p1_4_0, %cx_k0p1_4_0
  %idx16_k0p1_4_0 = shl i32 %idx_k0p1_4_0, 4
  %foff_k0p1_4_0 = add i32 %idx16_k0p1_4_0, 8192
  %boff_k0p1_4_0 = add i32 %foff_k0p1_4_0, %cur_buf_off
  %bptr_k0p1_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_4_0
  %bv_k0p1_4_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_4_0, align 16
  %sw_k0p1_4_1 = and i32 %sub_lane, 7
  %cx_k0p1_4_1 = xor i32 %sw_k0p1_4_1, 3
  %row8_k0p1_4_1 = shl i32 %sub_lane, 3
  %idx_k0p1_4_1 = add i32 %row8_k0p1_4_1, %cx_k0p1_4_1
  %idx16_k0p1_4_1 = shl i32 %idx_k0p1_4_1, 4
  %foff_k0p1_4_1 = add i32 %idx16_k0p1_4_1, 8192
  %boff_k0p1_4_1 = add i32 %foff_k0p1_4_1, %cur_buf_off
  %bptr_k0p1_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_4_1
  %bv_k0p1_4_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_4_1, align 16
  %av_k0p1_4 = shufflevector <4 x i32> %bv_k0p1_4_0, <4 x i32> %bv_k0p1_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_4 = bitcast <8 x i32> %av_k0p1_4 to <16 x half>
  %acc0_4_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_4, <16 x half> %w_own_k0p1, <8 x float> %acc0_4_k0p0)
  %acc1_4_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_4, <16 x half> %w_peer_k0p1, <8 x float> %acc1_4_k0p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_5_0 = and i32 %sub_lane, 7
  %cx_k0p1_5_0 = xor i32 %sw_k0p1_5_0, 2
  %row8_k0p1_5_0 = shl i32 %sub_lane, 3
  %idx_k0p1_5_0 = add i32 %row8_k0p1_5_0, %cx_k0p1_5_0
  %idx16_k0p1_5_0 = shl i32 %idx_k0p1_5_0, 4
  %foff_k0p1_5_0 = add i32 %idx16_k0p1_5_0, 10240
  %boff_k0p1_5_0 = add i32 %foff_k0p1_5_0, %cur_buf_off
  %bptr_k0p1_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_5_0
  %bv_k0p1_5_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_5_0, align 16
  %sw_k0p1_5_1 = and i32 %sub_lane, 7
  %cx_k0p1_5_1 = xor i32 %sw_k0p1_5_1, 3
  %row8_k0p1_5_1 = shl i32 %sub_lane, 3
  %idx_k0p1_5_1 = add i32 %row8_k0p1_5_1, %cx_k0p1_5_1
  %idx16_k0p1_5_1 = shl i32 %idx_k0p1_5_1, 4
  %foff_k0p1_5_1 = add i32 %idx16_k0p1_5_1, 10240
  %boff_k0p1_5_1 = add i32 %foff_k0p1_5_1, %cur_buf_off
  %bptr_k0p1_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_5_1
  %bv_k0p1_5_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_5_1, align 16
  %av_k0p1_5 = shufflevector <4 x i32> %bv_k0p1_5_0, <4 x i32> %bv_k0p1_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_5 = bitcast <8 x i32> %av_k0p1_5 to <16 x half>
  %acc0_5_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_5, <16 x half> %w_own_k0p1, <8 x float> %acc0_5_k0p0)
  %acc1_5_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_5, <16 x half> %w_peer_k0p1, <8 x float> %acc1_5_k0p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_6_0 = and i32 %sub_lane, 7
  %cx_k0p1_6_0 = xor i32 %sw_k0p1_6_0, 2
  %row8_k0p1_6_0 = shl i32 %sub_lane, 3
  %idx_k0p1_6_0 = add i32 %row8_k0p1_6_0, %cx_k0p1_6_0
  %idx16_k0p1_6_0 = shl i32 %idx_k0p1_6_0, 4
  %foff_k0p1_6_0 = add i32 %idx16_k0p1_6_0, 12288
  %boff_k0p1_6_0 = add i32 %foff_k0p1_6_0, %cur_buf_off
  %bptr_k0p1_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_6_0
  %bv_k0p1_6_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_6_0, align 16
  %sw_k0p1_6_1 = and i32 %sub_lane, 7
  %cx_k0p1_6_1 = xor i32 %sw_k0p1_6_1, 3
  %row8_k0p1_6_1 = shl i32 %sub_lane, 3
  %idx_k0p1_6_1 = add i32 %row8_k0p1_6_1, %cx_k0p1_6_1
  %idx16_k0p1_6_1 = shl i32 %idx_k0p1_6_1, 4
  %foff_k0p1_6_1 = add i32 %idx16_k0p1_6_1, 12288
  %boff_k0p1_6_1 = add i32 %foff_k0p1_6_1, %cur_buf_off
  %bptr_k0p1_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_6_1
  %bv_k0p1_6_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_6_1, align 16
  %av_k0p1_6 = shufflevector <4 x i32> %bv_k0p1_6_0, <4 x i32> %bv_k0p1_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_6 = bitcast <8 x i32> %av_k0p1_6 to <16 x half>
  %acc0_6_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_6, <16 x half> %w_own_k0p1, <8 x float> %acc0_6_k0p0)
  %acc1_6_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_6, <16 x half> %w_peer_k0p1, <8 x float> %acc1_6_k0p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k0p1_7_0 = and i32 %sub_lane, 7
  %cx_k0p1_7_0 = xor i32 %sw_k0p1_7_0, 2
  %row8_k0p1_7_0 = shl i32 %sub_lane, 3
  %idx_k0p1_7_0 = add i32 %row8_k0p1_7_0, %cx_k0p1_7_0
  %idx16_k0p1_7_0 = shl i32 %idx_k0p1_7_0, 4
  %foff_k0p1_7_0 = add i32 %idx16_k0p1_7_0, 14336
  %boff_k0p1_7_0 = add i32 %foff_k0p1_7_0, %cur_buf_off
  %bptr_k0p1_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_7_0
  %bv_k0p1_7_0 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_7_0, align 16
  %sw_k0p1_7_1 = and i32 %sub_lane, 7
  %cx_k0p1_7_1 = xor i32 %sw_k0p1_7_1, 3
  %row8_k0p1_7_1 = shl i32 %sub_lane, 3
  %idx_k0p1_7_1 = add i32 %row8_k0p1_7_1, %cx_k0p1_7_1
  %idx16_k0p1_7_1 = shl i32 %idx_k0p1_7_1, 4
  %foff_k0p1_7_1 = add i32 %idx16_k0p1_7_1, 14336
  %boff_k0p1_7_1 = add i32 %foff_k0p1_7_1, %cur_buf_off
  %bptr_k0p1_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k0p1_7_1
  %bv_k0p1_7_1 = load <4 x i32>, ptr addrspace(3) %bptr_k0p1_7_1, align 16
  %av_k0p1_7 = shufflevector <4 x i32> %bv_k0p1_7_0, <4 x i32> %bv_k0p1_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k0p1_7 = bitcast <8 x i32> %av_k0p1_7 to <16 x half>
  %acc0_7_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_7, <16 x half> %w_own_k0p1, <8 x float> %acc0_7_k0p0)
  %acc1_7_k0p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k0p1_7, <16 x half> %w_peer_k0p1, <8 x float> %acc1_7_k0p0)
  %nd0 = load i16, ptr addrspace(1) %pf_w, align 2
  %nq0a_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 2
  %nq0a = load <4 x i32>, ptr addrspace(1) %nq0a_p, align 2
  %nq0b_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 18
  %nq0b = load <4 x i32>, ptr addrspace(1) %nq0b_p, align 2
  %dh_k1p0 = bitcast i16 %cur_d1 to half
  %dv_k1p0 = insertelement <2 x half> poison, half %dh_k1p0, i32 0
  %sc_k1p0 = shufflevector <2 x half> %dv_k1p0, <2 x half> poison, <2 x i32> zeroinitializer
  %cx_k1p0 = xor <4 x i32> %cur_q1a, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %rw_k1p0_0 = extractelement <4 x i32> %cx_k1p0, i32 0
  %p0_k1p0_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_0, i32 1684300900, i32 17104900)
  %p1_k1p0_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_0, i32 1684300900, i32 50790918)
  %p0h_k1p0_0 = bitcast i32 %p0_k1p0_0 to <2 x half>
  %p1h_k1p0_0 = bitcast i32 %p1_k1p0_0 to <2 x half>
  %q0_k1p0_0 = fadd <2 x half> %p0h_k1p0_0, %magic2
  %q1_k1p0_0 = fadd <2 x half> %p1h_k1p0_0, %magic2
  %h0_k1p0_0 = fmul <2 x half> %q0_k1p0_0, %sc_k1p0
  %h1_k1p0_0 = fmul <2 x half> %q1_k1p0_0, %sc_k1p0
  %u0_k1p0_0 = bitcast <2 x half> %h0_k1p0_0 to i32
  %u1_k1p0_0 = bitcast <2 x half> %h1_k1p0_0 to i32
  %pu0_k1p0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p0_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p0_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p0_0 = insertelement <8 x i32> poison, i32 %u0_k1p0_0, i32 0
  %own_k1p0_1 = insertelement <8 x i32> %own_k1p0_0, i32 %u1_k1p0_0, i32 1
  %peer_k1p0_0 = insertelement <8 x i32> poison, i32 %pu0_k1p0_0, i32 0
  %peer_k1p0_1 = insertelement <8 x i32> %peer_k1p0_0, i32 %pu1_k1p0_0, i32 1
  %rw_k1p0_1 = extractelement <4 x i32> %cx_k1p0, i32 1
  %p0_k1p0_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_1, i32 1684300900, i32 17104900)
  %p1_k1p0_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_1, i32 1684300900, i32 50790918)
  %p0h_k1p0_1 = bitcast i32 %p0_k1p0_1 to <2 x half>
  %p1h_k1p0_1 = bitcast i32 %p1_k1p0_1 to <2 x half>
  %q0_k1p0_1 = fadd <2 x half> %p0h_k1p0_1, %magic2
  %q1_k1p0_1 = fadd <2 x half> %p1h_k1p0_1, %magic2
  %h0_k1p0_1 = fmul <2 x half> %q0_k1p0_1, %sc_k1p0
  %h1_k1p0_1 = fmul <2 x half> %q1_k1p0_1, %sc_k1p0
  %u0_k1p0_1 = bitcast <2 x half> %h0_k1p0_1 to i32
  %u1_k1p0_1 = bitcast <2 x half> %h1_k1p0_1 to i32
  %pu0_k1p0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p0_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p0_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p0_2 = insertelement <8 x i32> %own_k1p0_1, i32 %u0_k1p0_1, i32 2
  %own_k1p0_3 = insertelement <8 x i32> %own_k1p0_2, i32 %u1_k1p0_1, i32 3
  %peer_k1p0_2 = insertelement <8 x i32> %peer_k1p0_1, i32 %pu0_k1p0_1, i32 2
  %peer_k1p0_3 = insertelement <8 x i32> %peer_k1p0_2, i32 %pu1_k1p0_1, i32 3
  %rw_k1p0_2 = extractelement <4 x i32> %cx_k1p0, i32 2
  %p0_k1p0_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_2, i32 1684300900, i32 17104900)
  %p1_k1p0_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_2, i32 1684300900, i32 50790918)
  %p0h_k1p0_2 = bitcast i32 %p0_k1p0_2 to <2 x half>
  %p1h_k1p0_2 = bitcast i32 %p1_k1p0_2 to <2 x half>
  %q0_k1p0_2 = fadd <2 x half> %p0h_k1p0_2, %magic2
  %q1_k1p0_2 = fadd <2 x half> %p1h_k1p0_2, %magic2
  %h0_k1p0_2 = fmul <2 x half> %q0_k1p0_2, %sc_k1p0
  %h1_k1p0_2 = fmul <2 x half> %q1_k1p0_2, %sc_k1p0
  %u0_k1p0_2 = bitcast <2 x half> %h0_k1p0_2 to i32
  %u1_k1p0_2 = bitcast <2 x half> %h1_k1p0_2 to i32
  %pu0_k1p0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p0_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p0_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p0_4 = insertelement <8 x i32> %own_k1p0_3, i32 %u0_k1p0_2, i32 4
  %own_k1p0_5 = insertelement <8 x i32> %own_k1p0_4, i32 %u1_k1p0_2, i32 5
  %peer_k1p0_4 = insertelement <8 x i32> %peer_k1p0_3, i32 %pu0_k1p0_2, i32 4
  %peer_k1p0_5 = insertelement <8 x i32> %peer_k1p0_4, i32 %pu1_k1p0_2, i32 5
  %rw_k1p0_3 = extractelement <4 x i32> %cx_k1p0, i32 3
  %p0_k1p0_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_3, i32 1684300900, i32 17104900)
  %p1_k1p0_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p0_3, i32 1684300900, i32 50790918)
  %p0h_k1p0_3 = bitcast i32 %p0_k1p0_3 to <2 x half>
  %p1h_k1p0_3 = bitcast i32 %p1_k1p0_3 to <2 x half>
  %q0_k1p0_3 = fadd <2 x half> %p0h_k1p0_3, %magic2
  %q1_k1p0_3 = fadd <2 x half> %p1h_k1p0_3, %magic2
  %h0_k1p0_3 = fmul <2 x half> %q0_k1p0_3, %sc_k1p0
  %h1_k1p0_3 = fmul <2 x half> %q1_k1p0_3, %sc_k1p0
  %u0_k1p0_3 = bitcast <2 x half> %h0_k1p0_3 to i32
  %u1_k1p0_3 = bitcast <2 x half> %h1_k1p0_3 to i32
  %pu0_k1p0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p0_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p0_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p0_6 = insertelement <8 x i32> %own_k1p0_5, i32 %u0_k1p0_3, i32 6
  %own_k1p0_7 = insertelement <8 x i32> %own_k1p0_6, i32 %u1_k1p0_3, i32 7
  %peer_k1p0_6 = insertelement <8 x i32> %peer_k1p0_5, i32 %pu0_k1p0_3, i32 6
  %peer_k1p0_7 = insertelement <8 x i32> %peer_k1p0_6, i32 %pu1_k1p0_3, i32 7
  %w_own_k1p0 = bitcast <8 x i32> %own_k1p0_7 to <16 x half>
  %w_peer_k1p0 = bitcast <8 x i32> %peer_k1p0_7 to <16 x half>
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_0_0 = and i32 %sub_lane, 7
  %cx_k1p0_0_0 = xor i32 %sw_k1p0_0_0, 4
  %row8_k1p0_0_0 = shl i32 %sub_lane, 3
  %idx_k1p0_0_0 = add i32 %row8_k1p0_0_0, %cx_k1p0_0_0
  %idx16_k1p0_0_0 = shl i32 %idx_k1p0_0_0, 4
  %foff_k1p0_0_0 = add i32 %idx16_k1p0_0_0, 0
  %boff_k1p0_0_0 = add i32 %foff_k1p0_0_0, %cur_buf_off
  %bptr_k1p0_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_0_0
  %bv_k1p0_0_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_0_0, align 16
  %sw_k1p0_0_1 = and i32 %sub_lane, 7
  %cx_k1p0_0_1 = xor i32 %sw_k1p0_0_1, 5
  %row8_k1p0_0_1 = shl i32 %sub_lane, 3
  %idx_k1p0_0_1 = add i32 %row8_k1p0_0_1, %cx_k1p0_0_1
  %idx16_k1p0_0_1 = shl i32 %idx_k1p0_0_1, 4
  %foff_k1p0_0_1 = add i32 %idx16_k1p0_0_1, 0
  %boff_k1p0_0_1 = add i32 %foff_k1p0_0_1, %cur_buf_off
  %bptr_k1p0_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_0_1
  %bv_k1p0_0_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_0_1, align 16
  %av_k1p0_0 = shufflevector <4 x i32> %bv_k1p0_0_0, <4 x i32> %bv_k1p0_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_0 = bitcast <8 x i32> %av_k1p0_0 to <16 x half>
  %acc0_0_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_0, <16 x half> %w_own_k1p0, <8 x float> %acc0_0_k0p1)
  %acc1_0_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_0, <16 x half> %w_peer_k1p0, <8 x float> %acc1_0_k0p1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_1_0 = and i32 %sub_lane, 7
  %cx_k1p0_1_0 = xor i32 %sw_k1p0_1_0, 4
  %row8_k1p0_1_0 = shl i32 %sub_lane, 3
  %idx_k1p0_1_0 = add i32 %row8_k1p0_1_0, %cx_k1p0_1_0
  %idx16_k1p0_1_0 = shl i32 %idx_k1p0_1_0, 4
  %foff_k1p0_1_0 = add i32 %idx16_k1p0_1_0, 2048
  %boff_k1p0_1_0 = add i32 %foff_k1p0_1_0, %cur_buf_off
  %bptr_k1p0_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_1_0
  %bv_k1p0_1_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_1_0, align 16
  %sw_k1p0_1_1 = and i32 %sub_lane, 7
  %cx_k1p0_1_1 = xor i32 %sw_k1p0_1_1, 5
  %row8_k1p0_1_1 = shl i32 %sub_lane, 3
  %idx_k1p0_1_1 = add i32 %row8_k1p0_1_1, %cx_k1p0_1_1
  %idx16_k1p0_1_1 = shl i32 %idx_k1p0_1_1, 4
  %foff_k1p0_1_1 = add i32 %idx16_k1p0_1_1, 2048
  %boff_k1p0_1_1 = add i32 %foff_k1p0_1_1, %cur_buf_off
  %bptr_k1p0_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_1_1
  %bv_k1p0_1_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_1_1, align 16
  %av_k1p0_1 = shufflevector <4 x i32> %bv_k1p0_1_0, <4 x i32> %bv_k1p0_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_1 = bitcast <8 x i32> %av_k1p0_1 to <16 x half>
  %acc0_1_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_1, <16 x half> %w_own_k1p0, <8 x float> %acc0_1_k0p1)
  %acc1_1_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_1, <16 x half> %w_peer_k1p0, <8 x float> %acc1_1_k0p1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_2_0 = and i32 %sub_lane, 7
  %cx_k1p0_2_0 = xor i32 %sw_k1p0_2_0, 4
  %row8_k1p0_2_0 = shl i32 %sub_lane, 3
  %idx_k1p0_2_0 = add i32 %row8_k1p0_2_0, %cx_k1p0_2_0
  %idx16_k1p0_2_0 = shl i32 %idx_k1p0_2_0, 4
  %foff_k1p0_2_0 = add i32 %idx16_k1p0_2_0, 4096
  %boff_k1p0_2_0 = add i32 %foff_k1p0_2_0, %cur_buf_off
  %bptr_k1p0_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_2_0
  %bv_k1p0_2_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_2_0, align 16
  %sw_k1p0_2_1 = and i32 %sub_lane, 7
  %cx_k1p0_2_1 = xor i32 %sw_k1p0_2_1, 5
  %row8_k1p0_2_1 = shl i32 %sub_lane, 3
  %idx_k1p0_2_1 = add i32 %row8_k1p0_2_1, %cx_k1p0_2_1
  %idx16_k1p0_2_1 = shl i32 %idx_k1p0_2_1, 4
  %foff_k1p0_2_1 = add i32 %idx16_k1p0_2_1, 4096
  %boff_k1p0_2_1 = add i32 %foff_k1p0_2_1, %cur_buf_off
  %bptr_k1p0_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_2_1
  %bv_k1p0_2_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_2_1, align 16
  %av_k1p0_2 = shufflevector <4 x i32> %bv_k1p0_2_0, <4 x i32> %bv_k1p0_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_2 = bitcast <8 x i32> %av_k1p0_2 to <16 x half>
  %acc0_2_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_2, <16 x half> %w_own_k1p0, <8 x float> %acc0_2_k0p1)
  %acc1_2_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_2, <16 x half> %w_peer_k1p0, <8 x float> %acc1_2_k0p1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_3_0 = and i32 %sub_lane, 7
  %cx_k1p0_3_0 = xor i32 %sw_k1p0_3_0, 4
  %row8_k1p0_3_0 = shl i32 %sub_lane, 3
  %idx_k1p0_3_0 = add i32 %row8_k1p0_3_0, %cx_k1p0_3_0
  %idx16_k1p0_3_0 = shl i32 %idx_k1p0_3_0, 4
  %foff_k1p0_3_0 = add i32 %idx16_k1p0_3_0, 6144
  %boff_k1p0_3_0 = add i32 %foff_k1p0_3_0, %cur_buf_off
  %bptr_k1p0_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_3_0
  %bv_k1p0_3_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_3_0, align 16
  %sw_k1p0_3_1 = and i32 %sub_lane, 7
  %cx_k1p0_3_1 = xor i32 %sw_k1p0_3_1, 5
  %row8_k1p0_3_1 = shl i32 %sub_lane, 3
  %idx_k1p0_3_1 = add i32 %row8_k1p0_3_1, %cx_k1p0_3_1
  %idx16_k1p0_3_1 = shl i32 %idx_k1p0_3_1, 4
  %foff_k1p0_3_1 = add i32 %idx16_k1p0_3_1, 6144
  %boff_k1p0_3_1 = add i32 %foff_k1p0_3_1, %cur_buf_off
  %bptr_k1p0_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_3_1
  %bv_k1p0_3_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_3_1, align 16
  %av_k1p0_3 = shufflevector <4 x i32> %bv_k1p0_3_0, <4 x i32> %bv_k1p0_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_3 = bitcast <8 x i32> %av_k1p0_3 to <16 x half>
  %acc0_3_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_3, <16 x half> %w_own_k1p0, <8 x float> %acc0_3_k0p1)
  %acc1_3_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_3, <16 x half> %w_peer_k1p0, <8 x float> %acc1_3_k0p1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_4_0 = and i32 %sub_lane, 7
  %cx_k1p0_4_0 = xor i32 %sw_k1p0_4_0, 4
  %row8_k1p0_4_0 = shl i32 %sub_lane, 3
  %idx_k1p0_4_0 = add i32 %row8_k1p0_4_0, %cx_k1p0_4_0
  %idx16_k1p0_4_0 = shl i32 %idx_k1p0_4_0, 4
  %foff_k1p0_4_0 = add i32 %idx16_k1p0_4_0, 8192
  %boff_k1p0_4_0 = add i32 %foff_k1p0_4_0, %cur_buf_off
  %bptr_k1p0_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_4_0
  %bv_k1p0_4_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_4_0, align 16
  %sw_k1p0_4_1 = and i32 %sub_lane, 7
  %cx_k1p0_4_1 = xor i32 %sw_k1p0_4_1, 5
  %row8_k1p0_4_1 = shl i32 %sub_lane, 3
  %idx_k1p0_4_1 = add i32 %row8_k1p0_4_1, %cx_k1p0_4_1
  %idx16_k1p0_4_1 = shl i32 %idx_k1p0_4_1, 4
  %foff_k1p0_4_1 = add i32 %idx16_k1p0_4_1, 8192
  %boff_k1p0_4_1 = add i32 %foff_k1p0_4_1, %cur_buf_off
  %bptr_k1p0_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_4_1
  %bv_k1p0_4_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_4_1, align 16
  %av_k1p0_4 = shufflevector <4 x i32> %bv_k1p0_4_0, <4 x i32> %bv_k1p0_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_4 = bitcast <8 x i32> %av_k1p0_4 to <16 x half>
  %acc0_4_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_4, <16 x half> %w_own_k1p0, <8 x float> %acc0_4_k0p1)
  %acc1_4_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_4, <16 x half> %w_peer_k1p0, <8 x float> %acc1_4_k0p1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_5_0 = and i32 %sub_lane, 7
  %cx_k1p0_5_0 = xor i32 %sw_k1p0_5_0, 4
  %row8_k1p0_5_0 = shl i32 %sub_lane, 3
  %idx_k1p0_5_0 = add i32 %row8_k1p0_5_0, %cx_k1p0_5_0
  %idx16_k1p0_5_0 = shl i32 %idx_k1p0_5_0, 4
  %foff_k1p0_5_0 = add i32 %idx16_k1p0_5_0, 10240
  %boff_k1p0_5_0 = add i32 %foff_k1p0_5_0, %cur_buf_off
  %bptr_k1p0_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_5_0
  %bv_k1p0_5_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_5_0, align 16
  %sw_k1p0_5_1 = and i32 %sub_lane, 7
  %cx_k1p0_5_1 = xor i32 %sw_k1p0_5_1, 5
  %row8_k1p0_5_1 = shl i32 %sub_lane, 3
  %idx_k1p0_5_1 = add i32 %row8_k1p0_5_1, %cx_k1p0_5_1
  %idx16_k1p0_5_1 = shl i32 %idx_k1p0_5_1, 4
  %foff_k1p0_5_1 = add i32 %idx16_k1p0_5_1, 10240
  %boff_k1p0_5_1 = add i32 %foff_k1p0_5_1, %cur_buf_off
  %bptr_k1p0_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_5_1
  %bv_k1p0_5_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_5_1, align 16
  %av_k1p0_5 = shufflevector <4 x i32> %bv_k1p0_5_0, <4 x i32> %bv_k1p0_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_5 = bitcast <8 x i32> %av_k1p0_5 to <16 x half>
  %acc0_5_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_5, <16 x half> %w_own_k1p0, <8 x float> %acc0_5_k0p1)
  %acc1_5_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_5, <16 x half> %w_peer_k1p0, <8 x float> %acc1_5_k0p1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_6_0 = and i32 %sub_lane, 7
  %cx_k1p0_6_0 = xor i32 %sw_k1p0_6_0, 4
  %row8_k1p0_6_0 = shl i32 %sub_lane, 3
  %idx_k1p0_6_0 = add i32 %row8_k1p0_6_0, %cx_k1p0_6_0
  %idx16_k1p0_6_0 = shl i32 %idx_k1p0_6_0, 4
  %foff_k1p0_6_0 = add i32 %idx16_k1p0_6_0, 12288
  %boff_k1p0_6_0 = add i32 %foff_k1p0_6_0, %cur_buf_off
  %bptr_k1p0_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_6_0
  %bv_k1p0_6_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_6_0, align 16
  %sw_k1p0_6_1 = and i32 %sub_lane, 7
  %cx_k1p0_6_1 = xor i32 %sw_k1p0_6_1, 5
  %row8_k1p0_6_1 = shl i32 %sub_lane, 3
  %idx_k1p0_6_1 = add i32 %row8_k1p0_6_1, %cx_k1p0_6_1
  %idx16_k1p0_6_1 = shl i32 %idx_k1p0_6_1, 4
  %foff_k1p0_6_1 = add i32 %idx16_k1p0_6_1, 12288
  %boff_k1p0_6_1 = add i32 %foff_k1p0_6_1, %cur_buf_off
  %bptr_k1p0_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_6_1
  %bv_k1p0_6_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_6_1, align 16
  %av_k1p0_6 = shufflevector <4 x i32> %bv_k1p0_6_0, <4 x i32> %bv_k1p0_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_6 = bitcast <8 x i32> %av_k1p0_6 to <16 x half>
  %acc0_6_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_6, <16 x half> %w_own_k1p0, <8 x float> %acc0_6_k0p1)
  %acc1_6_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_6, <16 x half> %w_peer_k1p0, <8 x float> %acc1_6_k0p1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p0_7_0 = and i32 %sub_lane, 7
  %cx_k1p0_7_0 = xor i32 %sw_k1p0_7_0, 4
  %row8_k1p0_7_0 = shl i32 %sub_lane, 3
  %idx_k1p0_7_0 = add i32 %row8_k1p0_7_0, %cx_k1p0_7_0
  %idx16_k1p0_7_0 = shl i32 %idx_k1p0_7_0, 4
  %foff_k1p0_7_0 = add i32 %idx16_k1p0_7_0, 14336
  %boff_k1p0_7_0 = add i32 %foff_k1p0_7_0, %cur_buf_off
  %bptr_k1p0_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_7_0
  %bv_k1p0_7_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_7_0, align 16
  %sw_k1p0_7_1 = and i32 %sub_lane, 7
  %cx_k1p0_7_1 = xor i32 %sw_k1p0_7_1, 5
  %row8_k1p0_7_1 = shl i32 %sub_lane, 3
  %idx_k1p0_7_1 = add i32 %row8_k1p0_7_1, %cx_k1p0_7_1
  %idx16_k1p0_7_1 = shl i32 %idx_k1p0_7_1, 4
  %foff_k1p0_7_1 = add i32 %idx16_k1p0_7_1, 14336
  %boff_k1p0_7_1 = add i32 %foff_k1p0_7_1, %cur_buf_off
  %bptr_k1p0_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p0_7_1
  %bv_k1p0_7_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p0_7_1, align 16
  %av_k1p0_7 = shufflevector <4 x i32> %bv_k1p0_7_0, <4 x i32> %bv_k1p0_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p0_7 = bitcast <8 x i32> %av_k1p0_7 to <16 x half>
  %acc0_7_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_7, <16 x half> %w_own_k1p0, <8 x float> %acc0_7_k0p1)
  %acc1_7_k1p0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p0_7, <16 x half> %w_peer_k1p0, <8 x float> %acc1_7_k0p1)
  %dh_k1p1 = bitcast i16 %cur_d1 to half
  %dv_k1p1 = insertelement <2 x half> poison, half %dh_k1p1, i32 0
  %sc_k1p1 = shufflevector <2 x half> %dv_k1p1, <2 x half> poison, <2 x i32> zeroinitializer
  %cx_k1p1 = xor <4 x i32> %cur_q1b, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %rw_k1p1_0 = extractelement <4 x i32> %cx_k1p1, i32 0
  %p0_k1p1_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_0, i32 1684300900, i32 17104900)
  %p1_k1p1_0 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_0, i32 1684300900, i32 50790918)
  %p0h_k1p1_0 = bitcast i32 %p0_k1p1_0 to <2 x half>
  %p1h_k1p1_0 = bitcast i32 %p1_k1p1_0 to <2 x half>
  %q0_k1p1_0 = fadd <2 x half> %p0h_k1p1_0, %magic2
  %q1_k1p1_0 = fadd <2 x half> %p1h_k1p1_0, %magic2
  %h0_k1p1_0 = fmul <2 x half> %q0_k1p1_0, %sc_k1p1
  %h1_k1p1_0 = fmul <2 x half> %q1_k1p1_0, %sc_k1p1
  %u0_k1p1_0 = bitcast <2 x half> %h0_k1p1_0 to i32
  %u1_k1p1_0 = bitcast <2 x half> %h1_k1p1_0 to i32
  %pu0_k1p1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p1_0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p1_0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p1_0 = insertelement <8 x i32> poison, i32 %u0_k1p1_0, i32 0
  %own_k1p1_1 = insertelement <8 x i32> %own_k1p1_0, i32 %u1_k1p1_0, i32 1
  %peer_k1p1_0 = insertelement <8 x i32> poison, i32 %pu0_k1p1_0, i32 0
  %peer_k1p1_1 = insertelement <8 x i32> %peer_k1p1_0, i32 %pu1_k1p1_0, i32 1
  %rw_k1p1_1 = extractelement <4 x i32> %cx_k1p1, i32 1
  %p0_k1p1_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_1, i32 1684300900, i32 17104900)
  %p1_k1p1_1 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_1, i32 1684300900, i32 50790918)
  %p0h_k1p1_1 = bitcast i32 %p0_k1p1_1 to <2 x half>
  %p1h_k1p1_1 = bitcast i32 %p1_k1p1_1 to <2 x half>
  %q0_k1p1_1 = fadd <2 x half> %p0h_k1p1_1, %magic2
  %q1_k1p1_1 = fadd <2 x half> %p1h_k1p1_1, %magic2
  %h0_k1p1_1 = fmul <2 x half> %q0_k1p1_1, %sc_k1p1
  %h1_k1p1_1 = fmul <2 x half> %q1_k1p1_1, %sc_k1p1
  %u0_k1p1_1 = bitcast <2 x half> %h0_k1p1_1 to i32
  %u1_k1p1_1 = bitcast <2 x half> %h1_k1p1_1 to i32
  %pu0_k1p1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p1_1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p1_1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p1_2 = insertelement <8 x i32> %own_k1p1_1, i32 %u0_k1p1_1, i32 2
  %own_k1p1_3 = insertelement <8 x i32> %own_k1p1_2, i32 %u1_k1p1_1, i32 3
  %peer_k1p1_2 = insertelement <8 x i32> %peer_k1p1_1, i32 %pu0_k1p1_1, i32 2
  %peer_k1p1_3 = insertelement <8 x i32> %peer_k1p1_2, i32 %pu1_k1p1_1, i32 3
  %rw_k1p1_2 = extractelement <4 x i32> %cx_k1p1, i32 2
  %p0_k1p1_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_2, i32 1684300900, i32 17104900)
  %p1_k1p1_2 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_2, i32 1684300900, i32 50790918)
  %p0h_k1p1_2 = bitcast i32 %p0_k1p1_2 to <2 x half>
  %p1h_k1p1_2 = bitcast i32 %p1_k1p1_2 to <2 x half>
  %q0_k1p1_2 = fadd <2 x half> %p0h_k1p1_2, %magic2
  %q1_k1p1_2 = fadd <2 x half> %p1h_k1p1_2, %magic2
  %h0_k1p1_2 = fmul <2 x half> %q0_k1p1_2, %sc_k1p1
  %h1_k1p1_2 = fmul <2 x half> %q1_k1p1_2, %sc_k1p1
  %u0_k1p1_2 = bitcast <2 x half> %h0_k1p1_2 to i32
  %u1_k1p1_2 = bitcast <2 x half> %h1_k1p1_2 to i32
  %pu0_k1p1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p1_2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p1_2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p1_4 = insertelement <8 x i32> %own_k1p1_3, i32 %u0_k1p1_2, i32 4
  %own_k1p1_5 = insertelement <8 x i32> %own_k1p1_4, i32 %u1_k1p1_2, i32 5
  %peer_k1p1_4 = insertelement <8 x i32> %peer_k1p1_3, i32 %pu0_k1p1_2, i32 4
  %peer_k1p1_5 = insertelement <8 x i32> %peer_k1p1_4, i32 %pu1_k1p1_2, i32 5
  %rw_k1p1_3 = extractelement <4 x i32> %cx_k1p1, i32 3
  %p0_k1p1_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_3, i32 1684300900, i32 17104900)
  %p1_k1p1_3 = call i32 @llvm.amdgcn.perm(i32 %rw_k1p1_3, i32 1684300900, i32 50790918)
  %p0h_k1p1_3 = bitcast i32 %p0_k1p1_3 to <2 x half>
  %p1h_k1p1_3 = bitcast i32 %p1_k1p1_3 to <2 x half>
  %q0_k1p1_3 = fadd <2 x half> %p0h_k1p1_3, %magic2
  %q1_k1p1_3 = fadd <2 x half> %p1h_k1p1_3, %magic2
  %h0_k1p1_3 = fmul <2 x half> %q0_k1p1_3, %sc_k1p1
  %h1_k1p1_3 = fmul <2 x half> %q1_k1p1_3, %sc_k1p1
  %u0_k1p1_3 = bitcast <2 x half> %h0_k1p1_3 to i32
  %u1_k1p1_3 = bitcast <2 x half> %h1_k1p1_3 to i32
  %pu0_k1p1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u0_k1p1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %pu1_k1p1_3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %u1_k1p1_3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %own_k1p1_6 = insertelement <8 x i32> %own_k1p1_5, i32 %u0_k1p1_3, i32 6
  %own_k1p1_7 = insertelement <8 x i32> %own_k1p1_6, i32 %u1_k1p1_3, i32 7
  %peer_k1p1_6 = insertelement <8 x i32> %peer_k1p1_5, i32 %pu0_k1p1_3, i32 6
  %peer_k1p1_7 = insertelement <8 x i32> %peer_k1p1_6, i32 %pu1_k1p1_3, i32 7
  %w_own_k1p1 = bitcast <8 x i32> %own_k1p1_7 to <16 x half>
  %w_peer_k1p1 = bitcast <8 x i32> %peer_k1p1_7 to <16 x half>
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_0_0 = and i32 %sub_lane, 7
  %cx_k1p1_0_0 = xor i32 %sw_k1p1_0_0, 6
  %row8_k1p1_0_0 = shl i32 %sub_lane, 3
  %idx_k1p1_0_0 = add i32 %row8_k1p1_0_0, %cx_k1p1_0_0
  %idx16_k1p1_0_0 = shl i32 %idx_k1p1_0_0, 4
  %foff_k1p1_0_0 = add i32 %idx16_k1p1_0_0, 0
  %boff_k1p1_0_0 = add i32 %foff_k1p1_0_0, %cur_buf_off
  %bptr_k1p1_0_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_0_0
  %bv_k1p1_0_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_0_0, align 16
  %sw_k1p1_0_1 = and i32 %sub_lane, 7
  %cx_k1p1_0_1 = xor i32 %sw_k1p1_0_1, 7
  %row8_k1p1_0_1 = shl i32 %sub_lane, 3
  %idx_k1p1_0_1 = add i32 %row8_k1p1_0_1, %cx_k1p1_0_1
  %idx16_k1p1_0_1 = shl i32 %idx_k1p1_0_1, 4
  %foff_k1p1_0_1 = add i32 %idx16_k1p1_0_1, 0
  %boff_k1p1_0_1 = add i32 %foff_k1p1_0_1, %cur_buf_off
  %bptr_k1p1_0_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_0_1
  %bv_k1p1_0_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_0_1, align 16
  %av_k1p1_0 = shufflevector <4 x i32> %bv_k1p1_0_0, <4 x i32> %bv_k1p1_0_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_0 = bitcast <8 x i32> %av_k1p1_0 to <16 x half>
  %acc0_0_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_0, <16 x half> %w_own_k1p1, <8 x float> %acc0_0_k1p0)
  %acc1_0_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_0, <16 x half> %w_peer_k1p1, <8 x float> %acc1_0_k1p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_1_0 = and i32 %sub_lane, 7
  %cx_k1p1_1_0 = xor i32 %sw_k1p1_1_0, 6
  %row8_k1p1_1_0 = shl i32 %sub_lane, 3
  %idx_k1p1_1_0 = add i32 %row8_k1p1_1_0, %cx_k1p1_1_0
  %idx16_k1p1_1_0 = shl i32 %idx_k1p1_1_0, 4
  %foff_k1p1_1_0 = add i32 %idx16_k1p1_1_0, 2048
  %boff_k1p1_1_0 = add i32 %foff_k1p1_1_0, %cur_buf_off
  %bptr_k1p1_1_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_1_0
  %bv_k1p1_1_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_1_0, align 16
  %sw_k1p1_1_1 = and i32 %sub_lane, 7
  %cx_k1p1_1_1 = xor i32 %sw_k1p1_1_1, 7
  %row8_k1p1_1_1 = shl i32 %sub_lane, 3
  %idx_k1p1_1_1 = add i32 %row8_k1p1_1_1, %cx_k1p1_1_1
  %idx16_k1p1_1_1 = shl i32 %idx_k1p1_1_1, 4
  %foff_k1p1_1_1 = add i32 %idx16_k1p1_1_1, 2048
  %boff_k1p1_1_1 = add i32 %foff_k1p1_1_1, %cur_buf_off
  %bptr_k1p1_1_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_1_1
  %bv_k1p1_1_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_1_1, align 16
  %av_k1p1_1 = shufflevector <4 x i32> %bv_k1p1_1_0, <4 x i32> %bv_k1p1_1_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_1 = bitcast <8 x i32> %av_k1p1_1 to <16 x half>
  %acc0_1_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_1, <16 x half> %w_own_k1p1, <8 x float> %acc0_1_k1p0)
  %acc1_1_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_1, <16 x half> %w_peer_k1p1, <8 x float> %acc1_1_k1p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_2_0 = and i32 %sub_lane, 7
  %cx_k1p1_2_0 = xor i32 %sw_k1p1_2_0, 6
  %row8_k1p1_2_0 = shl i32 %sub_lane, 3
  %idx_k1p1_2_0 = add i32 %row8_k1p1_2_0, %cx_k1p1_2_0
  %idx16_k1p1_2_0 = shl i32 %idx_k1p1_2_0, 4
  %foff_k1p1_2_0 = add i32 %idx16_k1p1_2_0, 4096
  %boff_k1p1_2_0 = add i32 %foff_k1p1_2_0, %cur_buf_off
  %bptr_k1p1_2_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_2_0
  %bv_k1p1_2_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_2_0, align 16
  %sw_k1p1_2_1 = and i32 %sub_lane, 7
  %cx_k1p1_2_1 = xor i32 %sw_k1p1_2_1, 7
  %row8_k1p1_2_1 = shl i32 %sub_lane, 3
  %idx_k1p1_2_1 = add i32 %row8_k1p1_2_1, %cx_k1p1_2_1
  %idx16_k1p1_2_1 = shl i32 %idx_k1p1_2_1, 4
  %foff_k1p1_2_1 = add i32 %idx16_k1p1_2_1, 4096
  %boff_k1p1_2_1 = add i32 %foff_k1p1_2_1, %cur_buf_off
  %bptr_k1p1_2_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_2_1
  %bv_k1p1_2_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_2_1, align 16
  %av_k1p1_2 = shufflevector <4 x i32> %bv_k1p1_2_0, <4 x i32> %bv_k1p1_2_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_2 = bitcast <8 x i32> %av_k1p1_2 to <16 x half>
  %acc0_2_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_2, <16 x half> %w_own_k1p1, <8 x float> %acc0_2_k1p0)
  %acc1_2_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_2, <16 x half> %w_peer_k1p1, <8 x float> %acc1_2_k1p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_3_0 = and i32 %sub_lane, 7
  %cx_k1p1_3_0 = xor i32 %sw_k1p1_3_0, 6
  %row8_k1p1_3_0 = shl i32 %sub_lane, 3
  %idx_k1p1_3_0 = add i32 %row8_k1p1_3_0, %cx_k1p1_3_0
  %idx16_k1p1_3_0 = shl i32 %idx_k1p1_3_0, 4
  %foff_k1p1_3_0 = add i32 %idx16_k1p1_3_0, 6144
  %boff_k1p1_3_0 = add i32 %foff_k1p1_3_0, %cur_buf_off
  %bptr_k1p1_3_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_3_0
  %bv_k1p1_3_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_3_0, align 16
  %sw_k1p1_3_1 = and i32 %sub_lane, 7
  %cx_k1p1_3_1 = xor i32 %sw_k1p1_3_1, 7
  %row8_k1p1_3_1 = shl i32 %sub_lane, 3
  %idx_k1p1_3_1 = add i32 %row8_k1p1_3_1, %cx_k1p1_3_1
  %idx16_k1p1_3_1 = shl i32 %idx_k1p1_3_1, 4
  %foff_k1p1_3_1 = add i32 %idx16_k1p1_3_1, 6144
  %boff_k1p1_3_1 = add i32 %foff_k1p1_3_1, %cur_buf_off
  %bptr_k1p1_3_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_3_1
  %bv_k1p1_3_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_3_1, align 16
  %av_k1p1_3 = shufflevector <4 x i32> %bv_k1p1_3_0, <4 x i32> %bv_k1p1_3_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_3 = bitcast <8 x i32> %av_k1p1_3 to <16 x half>
  %acc0_3_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_3, <16 x half> %w_own_k1p1, <8 x float> %acc0_3_k1p0)
  %acc1_3_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_3, <16 x half> %w_peer_k1p1, <8 x float> %acc1_3_k1p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_4_0 = and i32 %sub_lane, 7
  %cx_k1p1_4_0 = xor i32 %sw_k1p1_4_0, 6
  %row8_k1p1_4_0 = shl i32 %sub_lane, 3
  %idx_k1p1_4_0 = add i32 %row8_k1p1_4_0, %cx_k1p1_4_0
  %idx16_k1p1_4_0 = shl i32 %idx_k1p1_4_0, 4
  %foff_k1p1_4_0 = add i32 %idx16_k1p1_4_0, 8192
  %boff_k1p1_4_0 = add i32 %foff_k1p1_4_0, %cur_buf_off
  %bptr_k1p1_4_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_4_0
  %bv_k1p1_4_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_4_0, align 16
  %sw_k1p1_4_1 = and i32 %sub_lane, 7
  %cx_k1p1_4_1 = xor i32 %sw_k1p1_4_1, 7
  %row8_k1p1_4_1 = shl i32 %sub_lane, 3
  %idx_k1p1_4_1 = add i32 %row8_k1p1_4_1, %cx_k1p1_4_1
  %idx16_k1p1_4_1 = shl i32 %idx_k1p1_4_1, 4
  %foff_k1p1_4_1 = add i32 %idx16_k1p1_4_1, 8192
  %boff_k1p1_4_1 = add i32 %foff_k1p1_4_1, %cur_buf_off
  %bptr_k1p1_4_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_4_1
  %bv_k1p1_4_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_4_1, align 16
  %av_k1p1_4 = shufflevector <4 x i32> %bv_k1p1_4_0, <4 x i32> %bv_k1p1_4_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_4 = bitcast <8 x i32> %av_k1p1_4 to <16 x half>
  %acc0_4_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_4, <16 x half> %w_own_k1p1, <8 x float> %acc0_4_k1p0)
  %acc1_4_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_4, <16 x half> %w_peer_k1p1, <8 x float> %acc1_4_k1p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_5_0 = and i32 %sub_lane, 7
  %cx_k1p1_5_0 = xor i32 %sw_k1p1_5_0, 6
  %row8_k1p1_5_0 = shl i32 %sub_lane, 3
  %idx_k1p1_5_0 = add i32 %row8_k1p1_5_0, %cx_k1p1_5_0
  %idx16_k1p1_5_0 = shl i32 %idx_k1p1_5_0, 4
  %foff_k1p1_5_0 = add i32 %idx16_k1p1_5_0, 10240
  %boff_k1p1_5_0 = add i32 %foff_k1p1_5_0, %cur_buf_off
  %bptr_k1p1_5_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_5_0
  %bv_k1p1_5_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_5_0, align 16
  %sw_k1p1_5_1 = and i32 %sub_lane, 7
  %cx_k1p1_5_1 = xor i32 %sw_k1p1_5_1, 7
  %row8_k1p1_5_1 = shl i32 %sub_lane, 3
  %idx_k1p1_5_1 = add i32 %row8_k1p1_5_1, %cx_k1p1_5_1
  %idx16_k1p1_5_1 = shl i32 %idx_k1p1_5_1, 4
  %foff_k1p1_5_1 = add i32 %idx16_k1p1_5_1, 10240
  %boff_k1p1_5_1 = add i32 %foff_k1p1_5_1, %cur_buf_off
  %bptr_k1p1_5_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_5_1
  %bv_k1p1_5_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_5_1, align 16
  %av_k1p1_5 = shufflevector <4 x i32> %bv_k1p1_5_0, <4 x i32> %bv_k1p1_5_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_5 = bitcast <8 x i32> %av_k1p1_5 to <16 x half>
  %acc0_5_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_5, <16 x half> %w_own_k1p1, <8 x float> %acc0_5_k1p0)
  %acc1_5_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_5, <16 x half> %w_peer_k1p1, <8 x float> %acc1_5_k1p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_6_0 = and i32 %sub_lane, 7
  %cx_k1p1_6_0 = xor i32 %sw_k1p1_6_0, 6
  %row8_k1p1_6_0 = shl i32 %sub_lane, 3
  %idx_k1p1_6_0 = add i32 %row8_k1p1_6_0, %cx_k1p1_6_0
  %idx16_k1p1_6_0 = shl i32 %idx_k1p1_6_0, 4
  %foff_k1p1_6_0 = add i32 %idx16_k1p1_6_0, 12288
  %boff_k1p1_6_0 = add i32 %foff_k1p1_6_0, %cur_buf_off
  %bptr_k1p1_6_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_6_0
  %bv_k1p1_6_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_6_0, align 16
  %sw_k1p1_6_1 = and i32 %sub_lane, 7
  %cx_k1p1_6_1 = xor i32 %sw_k1p1_6_1, 7
  %row8_k1p1_6_1 = shl i32 %sub_lane, 3
  %idx_k1p1_6_1 = add i32 %row8_k1p1_6_1, %cx_k1p1_6_1
  %idx16_k1p1_6_1 = shl i32 %idx_k1p1_6_1, 4
  %foff_k1p1_6_1 = add i32 %idx16_k1p1_6_1, 12288
  %boff_k1p1_6_1 = add i32 %foff_k1p1_6_1, %cur_buf_off
  %bptr_k1p1_6_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_6_1
  %bv_k1p1_6_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_6_1, align 16
  %av_k1p1_6 = shufflevector <4 x i32> %bv_k1p1_6_0, <4 x i32> %bv_k1p1_6_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_6 = bitcast <8 x i32> %av_k1p1_6 to <16 x half>
  %acc0_6_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_6, <16 x half> %w_own_k1p1, <8 x float> %acc0_6_k1p0)
  %acc1_6_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_6, <16 x half> %w_peer_k1p1, <8 x float> %acc1_6_k1p0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sw_k1p1_7_0 = and i32 %sub_lane, 7
  %cx_k1p1_7_0 = xor i32 %sw_k1p1_7_0, 6
  %row8_k1p1_7_0 = shl i32 %sub_lane, 3
  %idx_k1p1_7_0 = add i32 %row8_k1p1_7_0, %cx_k1p1_7_0
  %idx16_k1p1_7_0 = shl i32 %idx_k1p1_7_0, 4
  %foff_k1p1_7_0 = add i32 %idx16_k1p1_7_0, 14336
  %boff_k1p1_7_0 = add i32 %foff_k1p1_7_0, %cur_buf_off
  %bptr_k1p1_7_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_7_0
  %bv_k1p1_7_0 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_7_0, align 16
  %sw_k1p1_7_1 = and i32 %sub_lane, 7
  %cx_k1p1_7_1 = xor i32 %sw_k1p1_7_1, 7
  %row8_k1p1_7_1 = shl i32 %sub_lane, 3
  %idx_k1p1_7_1 = add i32 %row8_k1p1_7_1, %cx_k1p1_7_1
  %idx16_k1p1_7_1 = shl i32 %idx_k1p1_7_1, 4
  %foff_k1p1_7_1 = add i32 %idx16_k1p1_7_1, 14336
  %boff_k1p1_7_1 = add i32 %foff_k1p1_7_1, %cur_buf_off
  %bptr_k1p1_7_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %boff_k1p1_7_1
  %bv_k1p1_7_1 = load <4 x i32>, ptr addrspace(3) %bptr_k1p1_7_1, align 16
  %av_k1p1_7 = shufflevector <4 x i32> %bv_k1p1_7_0, <4 x i32> %bv_k1p1_7_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %act_k1p1_7 = bitcast <8 x i32> %av_k1p1_7 to <16 x half>
  %acc0_7_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_7, <16 x half> %w_own_k1p1, <8 x float> %acc0_7_k1p0)
  %acc1_7_k1p1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %act_k1p1_7, <16 x half> %w_peer_k1p1, <8 x float> %acc1_7_k1p0)
  %nd1_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 34
  %nd1 = load i16, ptr addrspace(1) %nd1_p, align 2
  %nq1a_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 36
  %nq1a = load <4 x i32>, ptr addrspace(1) %nq1a_p, align 2
  %nq1b_p = getelementptr i8, ptr addrspace(1) %pf_w, i64 52
  %nq1b = load <4 x i32>, ptr addrspace(1) %nq1b_p, align 2
  %dst_off_0 = add i32 %next_buf_off, %slot16_0
  %dst_ptr_0 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %dst_off_0
  store <4 x i32> %xv0, ptr addrspace(3) %dst_ptr_0, align 16
  %dst_off_1 = add i32 %next_buf_off, %slot16_1
  %dst_ptr_1 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %dst_off_1
  store <4 x i32> %xv1, ptr addrspace(3) %dst_ptr_1, align 16
  %dst_off_2 = add i32 %next_buf_off, %slot16_2
  %dst_ptr_2 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %dst_off_2
  store <4 x i32> %xv2, ptr addrspace(3) %dst_ptr_2, align 16
  %dst_off_3 = add i32 %next_buf_off, %slot16_3
  %dst_ptr_3 = getelementptr i8, ptr addrspace(3) @__vein_q8f16_reg_lds, i32 %dst_off_3
  store <4 x i32> %xv3, ptr addrspace(3) %dst_ptr_3, align 16
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  br label %stage_latch
stage_latch:
  br i1 %has_next, label %stage_loop, label %epilogue
epilogue:
  %m64 = zext i32 %m to i64
  %f0_own0 = extractelement <8 x float> %acc0_0_k1p1, i32 0
  %f0_sent0 = extractelement <8 x float> %acc1_0_k1p1, i32 0
  %f0_senti0 = bitcast float %f0_sent0 to i32
  %f0_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other0 = bitcast i32 %f0_otheri0 to float
  %f0_r0 = select i1 %half_b, float %f0_other0, float %f0_own0
  %f0_r1 = select i1 %half_b, float %f0_own0, float %f0_other0
  %f0_own1 = extractelement <8 x float> %acc0_0_k1p1, i32 1
  %f0_sent1 = extractelement <8 x float> %acc1_0_k1p1, i32 1
  %f0_senti1 = bitcast float %f0_sent1 to i32
  %f0_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other1 = bitcast i32 %f0_otheri1 to float
  %f0_r2 = select i1 %half_b, float %f0_other1, float %f0_own1
  %f0_r3 = select i1 %half_b, float %f0_own1, float %f0_other1
  %f0_own2 = extractelement <8 x float> %acc0_0_k1p1, i32 2
  %f0_sent2 = extractelement <8 x float> %acc1_0_k1p1, i32 2
  %f0_senti2 = bitcast float %f0_sent2 to i32
  %f0_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other2 = bitcast i32 %f0_otheri2 to float
  %f0_r4 = select i1 %half_b, float %f0_other2, float %f0_own2
  %f0_r5 = select i1 %half_b, float %f0_own2, float %f0_other2
  %f0_own3 = extractelement <8 x float> %acc0_0_k1p1, i32 3
  %f0_sent3 = extractelement <8 x float> %acc1_0_k1p1, i32 3
  %f0_senti3 = bitcast float %f0_sent3 to i32
  %f0_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other3 = bitcast i32 %f0_otheri3 to float
  %f0_r6 = select i1 %half_b, float %f0_other3, float %f0_own3
  %f0_r7 = select i1 %half_b, float %f0_own3, float %f0_other3
  %f0_own4 = extractelement <8 x float> %acc0_0_k1p1, i32 4
  %f0_sent4 = extractelement <8 x float> %acc1_0_k1p1, i32 4
  %f0_senti4 = bitcast float %f0_sent4 to i32
  %f0_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other4 = bitcast i32 %f0_otheri4 to float
  %f0_r8 = select i1 %half_b, float %f0_other4, float %f0_own4
  %f0_r9 = select i1 %half_b, float %f0_own4, float %f0_other4
  %f0_own5 = extractelement <8 x float> %acc0_0_k1p1, i32 5
  %f0_sent5 = extractelement <8 x float> %acc1_0_k1p1, i32 5
  %f0_senti5 = bitcast float %f0_sent5 to i32
  %f0_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other5 = bitcast i32 %f0_otheri5 to float
  %f0_r10 = select i1 %half_b, float %f0_other5, float %f0_own5
  %f0_r11 = select i1 %half_b, float %f0_own5, float %f0_other5
  %f0_own6 = extractelement <8 x float> %acc0_0_k1p1, i32 6
  %f0_sent6 = extractelement <8 x float> %acc1_0_k1p1, i32 6
  %f0_senti6 = bitcast float %f0_sent6 to i32
  %f0_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other6 = bitcast i32 %f0_otheri6 to float
  %f0_r12 = select i1 %half_b, float %f0_other6, float %f0_own6
  %f0_r13 = select i1 %half_b, float %f0_own6, float %f0_other6
  %f0_own7 = extractelement <8 x float> %acc0_0_k1p1, i32 7
  %f0_sent7 = extractelement <8 x float> %acc1_0_k1p1, i32 7
  %f0_senti7 = bitcast float %f0_sent7 to i32
  %f0_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f0_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f0_other7 = bitcast i32 %f0_otheri7 to float
  %f0_r14 = select i1 %half_b, float %f0_other7, float %f0_own7
  %f0_r15 = select i1 %half_b, float %f0_own7, float %f0_other7
  %f0_v0_0 = insertelement <8 x float> poison, float %f0_r0, i32 0
  %f0_v0_1 = insertelement <8 x float> %f0_v0_0, float %f0_r1, i32 1
  %f0_v0_2 = insertelement <8 x float> %f0_v0_1, float %f0_r2, i32 2
  %f0_v0_3 = insertelement <8 x float> %f0_v0_2, float %f0_r3, i32 3
  %f0_v0_4 = insertelement <8 x float> %f0_v0_3, float %f0_r4, i32 4
  %f0_v0_5 = insertelement <8 x float> %f0_v0_4, float %f0_r5, i32 5
  %f0_v0_6 = insertelement <8 x float> %f0_v0_5, float %f0_r6, i32 6
  %f0_v0_7 = insertelement <8 x float> %f0_v0_6, float %f0_r7, i32 7
  %f0_v1_0 = insertelement <8 x float> poison, float %f0_r8, i32 0
  %f0_v1_1 = insertelement <8 x float> %f0_v1_0, float %f0_r9, i32 1
  %f0_v1_2 = insertelement <8 x float> %f0_v1_1, float %f0_r10, i32 2
  %f0_v1_3 = insertelement <8 x float> %f0_v1_2, float %f0_r11, i32 3
  %f0_v1_4 = insertelement <8 x float> %f0_v1_3, float %f0_r12, i32 4
  %f0_v1_5 = insertelement <8 x float> %f0_v1_4, float %f0_r13, i32 5
  %f0_v1_6 = insertelement <8 x float> %f0_v1_5, float %f0_r14, i32 6
  %f0_v1_7 = insertelement <8 x float> %f0_v1_6, float %f0_r15, i32 7
  %f1_own0 = extractelement <8 x float> %acc0_1_k1p1, i32 0
  %f1_sent0 = extractelement <8 x float> %acc1_1_k1p1, i32 0
  %f1_senti0 = bitcast float %f1_sent0 to i32
  %f1_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other0 = bitcast i32 %f1_otheri0 to float
  %f1_r0 = select i1 %half_b, float %f1_other0, float %f1_own0
  %f1_r1 = select i1 %half_b, float %f1_own0, float %f1_other0
  %f1_own1 = extractelement <8 x float> %acc0_1_k1p1, i32 1
  %f1_sent1 = extractelement <8 x float> %acc1_1_k1p1, i32 1
  %f1_senti1 = bitcast float %f1_sent1 to i32
  %f1_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other1 = bitcast i32 %f1_otheri1 to float
  %f1_r2 = select i1 %half_b, float %f1_other1, float %f1_own1
  %f1_r3 = select i1 %half_b, float %f1_own1, float %f1_other1
  %f1_own2 = extractelement <8 x float> %acc0_1_k1p1, i32 2
  %f1_sent2 = extractelement <8 x float> %acc1_1_k1p1, i32 2
  %f1_senti2 = bitcast float %f1_sent2 to i32
  %f1_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other2 = bitcast i32 %f1_otheri2 to float
  %f1_r4 = select i1 %half_b, float %f1_other2, float %f1_own2
  %f1_r5 = select i1 %half_b, float %f1_own2, float %f1_other2
  %f1_own3 = extractelement <8 x float> %acc0_1_k1p1, i32 3
  %f1_sent3 = extractelement <8 x float> %acc1_1_k1p1, i32 3
  %f1_senti3 = bitcast float %f1_sent3 to i32
  %f1_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other3 = bitcast i32 %f1_otheri3 to float
  %f1_r6 = select i1 %half_b, float %f1_other3, float %f1_own3
  %f1_r7 = select i1 %half_b, float %f1_own3, float %f1_other3
  %f1_own4 = extractelement <8 x float> %acc0_1_k1p1, i32 4
  %f1_sent4 = extractelement <8 x float> %acc1_1_k1p1, i32 4
  %f1_senti4 = bitcast float %f1_sent4 to i32
  %f1_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other4 = bitcast i32 %f1_otheri4 to float
  %f1_r8 = select i1 %half_b, float %f1_other4, float %f1_own4
  %f1_r9 = select i1 %half_b, float %f1_own4, float %f1_other4
  %f1_own5 = extractelement <8 x float> %acc0_1_k1p1, i32 5
  %f1_sent5 = extractelement <8 x float> %acc1_1_k1p1, i32 5
  %f1_senti5 = bitcast float %f1_sent5 to i32
  %f1_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other5 = bitcast i32 %f1_otheri5 to float
  %f1_r10 = select i1 %half_b, float %f1_other5, float %f1_own5
  %f1_r11 = select i1 %half_b, float %f1_own5, float %f1_other5
  %f1_own6 = extractelement <8 x float> %acc0_1_k1p1, i32 6
  %f1_sent6 = extractelement <8 x float> %acc1_1_k1p1, i32 6
  %f1_senti6 = bitcast float %f1_sent6 to i32
  %f1_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other6 = bitcast i32 %f1_otheri6 to float
  %f1_r12 = select i1 %half_b, float %f1_other6, float %f1_own6
  %f1_r13 = select i1 %half_b, float %f1_own6, float %f1_other6
  %f1_own7 = extractelement <8 x float> %acc0_1_k1p1, i32 7
  %f1_sent7 = extractelement <8 x float> %acc1_1_k1p1, i32 7
  %f1_senti7 = bitcast float %f1_sent7 to i32
  %f1_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f1_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f1_other7 = bitcast i32 %f1_otheri7 to float
  %f1_r14 = select i1 %half_b, float %f1_other7, float %f1_own7
  %f1_r15 = select i1 %half_b, float %f1_own7, float %f1_other7
  %f1_v0_0 = insertelement <8 x float> poison, float %f1_r0, i32 0
  %f1_v0_1 = insertelement <8 x float> %f1_v0_0, float %f1_r1, i32 1
  %f1_v0_2 = insertelement <8 x float> %f1_v0_1, float %f1_r2, i32 2
  %f1_v0_3 = insertelement <8 x float> %f1_v0_2, float %f1_r3, i32 3
  %f1_v0_4 = insertelement <8 x float> %f1_v0_3, float %f1_r4, i32 4
  %f1_v0_5 = insertelement <8 x float> %f1_v0_4, float %f1_r5, i32 5
  %f1_v0_6 = insertelement <8 x float> %f1_v0_5, float %f1_r6, i32 6
  %f1_v0_7 = insertelement <8 x float> %f1_v0_6, float %f1_r7, i32 7
  %f1_v1_0 = insertelement <8 x float> poison, float %f1_r8, i32 0
  %f1_v1_1 = insertelement <8 x float> %f1_v1_0, float %f1_r9, i32 1
  %f1_v1_2 = insertelement <8 x float> %f1_v1_1, float %f1_r10, i32 2
  %f1_v1_3 = insertelement <8 x float> %f1_v1_2, float %f1_r11, i32 3
  %f1_v1_4 = insertelement <8 x float> %f1_v1_3, float %f1_r12, i32 4
  %f1_v1_5 = insertelement <8 x float> %f1_v1_4, float %f1_r13, i32 5
  %f1_v1_6 = insertelement <8 x float> %f1_v1_5, float %f1_r14, i32 6
  %f1_v1_7 = insertelement <8 x float> %f1_v1_6, float %f1_r15, i32 7
  %f2_own0 = extractelement <8 x float> %acc0_2_k1p1, i32 0
  %f2_sent0 = extractelement <8 x float> %acc1_2_k1p1, i32 0
  %f2_senti0 = bitcast float %f2_sent0 to i32
  %f2_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other0 = bitcast i32 %f2_otheri0 to float
  %f2_r0 = select i1 %half_b, float %f2_other0, float %f2_own0
  %f2_r1 = select i1 %half_b, float %f2_own0, float %f2_other0
  %f2_own1 = extractelement <8 x float> %acc0_2_k1p1, i32 1
  %f2_sent1 = extractelement <8 x float> %acc1_2_k1p1, i32 1
  %f2_senti1 = bitcast float %f2_sent1 to i32
  %f2_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other1 = bitcast i32 %f2_otheri1 to float
  %f2_r2 = select i1 %half_b, float %f2_other1, float %f2_own1
  %f2_r3 = select i1 %half_b, float %f2_own1, float %f2_other1
  %f2_own2 = extractelement <8 x float> %acc0_2_k1p1, i32 2
  %f2_sent2 = extractelement <8 x float> %acc1_2_k1p1, i32 2
  %f2_senti2 = bitcast float %f2_sent2 to i32
  %f2_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other2 = bitcast i32 %f2_otheri2 to float
  %f2_r4 = select i1 %half_b, float %f2_other2, float %f2_own2
  %f2_r5 = select i1 %half_b, float %f2_own2, float %f2_other2
  %f2_own3 = extractelement <8 x float> %acc0_2_k1p1, i32 3
  %f2_sent3 = extractelement <8 x float> %acc1_2_k1p1, i32 3
  %f2_senti3 = bitcast float %f2_sent3 to i32
  %f2_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other3 = bitcast i32 %f2_otheri3 to float
  %f2_r6 = select i1 %half_b, float %f2_other3, float %f2_own3
  %f2_r7 = select i1 %half_b, float %f2_own3, float %f2_other3
  %f2_own4 = extractelement <8 x float> %acc0_2_k1p1, i32 4
  %f2_sent4 = extractelement <8 x float> %acc1_2_k1p1, i32 4
  %f2_senti4 = bitcast float %f2_sent4 to i32
  %f2_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other4 = bitcast i32 %f2_otheri4 to float
  %f2_r8 = select i1 %half_b, float %f2_other4, float %f2_own4
  %f2_r9 = select i1 %half_b, float %f2_own4, float %f2_other4
  %f2_own5 = extractelement <8 x float> %acc0_2_k1p1, i32 5
  %f2_sent5 = extractelement <8 x float> %acc1_2_k1p1, i32 5
  %f2_senti5 = bitcast float %f2_sent5 to i32
  %f2_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other5 = bitcast i32 %f2_otheri5 to float
  %f2_r10 = select i1 %half_b, float %f2_other5, float %f2_own5
  %f2_r11 = select i1 %half_b, float %f2_own5, float %f2_other5
  %f2_own6 = extractelement <8 x float> %acc0_2_k1p1, i32 6
  %f2_sent6 = extractelement <8 x float> %acc1_2_k1p1, i32 6
  %f2_senti6 = bitcast float %f2_sent6 to i32
  %f2_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other6 = bitcast i32 %f2_otheri6 to float
  %f2_r12 = select i1 %half_b, float %f2_other6, float %f2_own6
  %f2_r13 = select i1 %half_b, float %f2_own6, float %f2_other6
  %f2_own7 = extractelement <8 x float> %acc0_2_k1p1, i32 7
  %f2_sent7 = extractelement <8 x float> %acc1_2_k1p1, i32 7
  %f2_senti7 = bitcast float %f2_sent7 to i32
  %f2_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f2_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f2_other7 = bitcast i32 %f2_otheri7 to float
  %f2_r14 = select i1 %half_b, float %f2_other7, float %f2_own7
  %f2_r15 = select i1 %half_b, float %f2_own7, float %f2_other7
  %f2_v0_0 = insertelement <8 x float> poison, float %f2_r0, i32 0
  %f2_v0_1 = insertelement <8 x float> %f2_v0_0, float %f2_r1, i32 1
  %f2_v0_2 = insertelement <8 x float> %f2_v0_1, float %f2_r2, i32 2
  %f2_v0_3 = insertelement <8 x float> %f2_v0_2, float %f2_r3, i32 3
  %f2_v0_4 = insertelement <8 x float> %f2_v0_3, float %f2_r4, i32 4
  %f2_v0_5 = insertelement <8 x float> %f2_v0_4, float %f2_r5, i32 5
  %f2_v0_6 = insertelement <8 x float> %f2_v0_5, float %f2_r6, i32 6
  %f2_v0_7 = insertelement <8 x float> %f2_v0_6, float %f2_r7, i32 7
  %f2_v1_0 = insertelement <8 x float> poison, float %f2_r8, i32 0
  %f2_v1_1 = insertelement <8 x float> %f2_v1_0, float %f2_r9, i32 1
  %f2_v1_2 = insertelement <8 x float> %f2_v1_1, float %f2_r10, i32 2
  %f2_v1_3 = insertelement <8 x float> %f2_v1_2, float %f2_r11, i32 3
  %f2_v1_4 = insertelement <8 x float> %f2_v1_3, float %f2_r12, i32 4
  %f2_v1_5 = insertelement <8 x float> %f2_v1_4, float %f2_r13, i32 5
  %f2_v1_6 = insertelement <8 x float> %f2_v1_5, float %f2_r14, i32 6
  %f2_v1_7 = insertelement <8 x float> %f2_v1_6, float %f2_r15, i32 7
  %f3_own0 = extractelement <8 x float> %acc0_3_k1p1, i32 0
  %f3_sent0 = extractelement <8 x float> %acc1_3_k1p1, i32 0
  %f3_senti0 = bitcast float %f3_sent0 to i32
  %f3_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other0 = bitcast i32 %f3_otheri0 to float
  %f3_r0 = select i1 %half_b, float %f3_other0, float %f3_own0
  %f3_r1 = select i1 %half_b, float %f3_own0, float %f3_other0
  %f3_own1 = extractelement <8 x float> %acc0_3_k1p1, i32 1
  %f3_sent1 = extractelement <8 x float> %acc1_3_k1p1, i32 1
  %f3_senti1 = bitcast float %f3_sent1 to i32
  %f3_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other1 = bitcast i32 %f3_otheri1 to float
  %f3_r2 = select i1 %half_b, float %f3_other1, float %f3_own1
  %f3_r3 = select i1 %half_b, float %f3_own1, float %f3_other1
  %f3_own2 = extractelement <8 x float> %acc0_3_k1p1, i32 2
  %f3_sent2 = extractelement <8 x float> %acc1_3_k1p1, i32 2
  %f3_senti2 = bitcast float %f3_sent2 to i32
  %f3_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other2 = bitcast i32 %f3_otheri2 to float
  %f3_r4 = select i1 %half_b, float %f3_other2, float %f3_own2
  %f3_r5 = select i1 %half_b, float %f3_own2, float %f3_other2
  %f3_own3 = extractelement <8 x float> %acc0_3_k1p1, i32 3
  %f3_sent3 = extractelement <8 x float> %acc1_3_k1p1, i32 3
  %f3_senti3 = bitcast float %f3_sent3 to i32
  %f3_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other3 = bitcast i32 %f3_otheri3 to float
  %f3_r6 = select i1 %half_b, float %f3_other3, float %f3_own3
  %f3_r7 = select i1 %half_b, float %f3_own3, float %f3_other3
  %f3_own4 = extractelement <8 x float> %acc0_3_k1p1, i32 4
  %f3_sent4 = extractelement <8 x float> %acc1_3_k1p1, i32 4
  %f3_senti4 = bitcast float %f3_sent4 to i32
  %f3_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other4 = bitcast i32 %f3_otheri4 to float
  %f3_r8 = select i1 %half_b, float %f3_other4, float %f3_own4
  %f3_r9 = select i1 %half_b, float %f3_own4, float %f3_other4
  %f3_own5 = extractelement <8 x float> %acc0_3_k1p1, i32 5
  %f3_sent5 = extractelement <8 x float> %acc1_3_k1p1, i32 5
  %f3_senti5 = bitcast float %f3_sent5 to i32
  %f3_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other5 = bitcast i32 %f3_otheri5 to float
  %f3_r10 = select i1 %half_b, float %f3_other5, float %f3_own5
  %f3_r11 = select i1 %half_b, float %f3_own5, float %f3_other5
  %f3_own6 = extractelement <8 x float> %acc0_3_k1p1, i32 6
  %f3_sent6 = extractelement <8 x float> %acc1_3_k1p1, i32 6
  %f3_senti6 = bitcast float %f3_sent6 to i32
  %f3_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other6 = bitcast i32 %f3_otheri6 to float
  %f3_r12 = select i1 %half_b, float %f3_other6, float %f3_own6
  %f3_r13 = select i1 %half_b, float %f3_own6, float %f3_other6
  %f3_own7 = extractelement <8 x float> %acc0_3_k1p1, i32 7
  %f3_sent7 = extractelement <8 x float> %acc1_3_k1p1, i32 7
  %f3_senti7 = bitcast float %f3_sent7 to i32
  %f3_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f3_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f3_other7 = bitcast i32 %f3_otheri7 to float
  %f3_r14 = select i1 %half_b, float %f3_other7, float %f3_own7
  %f3_r15 = select i1 %half_b, float %f3_own7, float %f3_other7
  %f3_v0_0 = insertelement <8 x float> poison, float %f3_r0, i32 0
  %f3_v0_1 = insertelement <8 x float> %f3_v0_0, float %f3_r1, i32 1
  %f3_v0_2 = insertelement <8 x float> %f3_v0_1, float %f3_r2, i32 2
  %f3_v0_3 = insertelement <8 x float> %f3_v0_2, float %f3_r3, i32 3
  %f3_v0_4 = insertelement <8 x float> %f3_v0_3, float %f3_r4, i32 4
  %f3_v0_5 = insertelement <8 x float> %f3_v0_4, float %f3_r5, i32 5
  %f3_v0_6 = insertelement <8 x float> %f3_v0_5, float %f3_r6, i32 6
  %f3_v0_7 = insertelement <8 x float> %f3_v0_6, float %f3_r7, i32 7
  %f3_v1_0 = insertelement <8 x float> poison, float %f3_r8, i32 0
  %f3_v1_1 = insertelement <8 x float> %f3_v1_0, float %f3_r9, i32 1
  %f3_v1_2 = insertelement <8 x float> %f3_v1_1, float %f3_r10, i32 2
  %f3_v1_3 = insertelement <8 x float> %f3_v1_2, float %f3_r11, i32 3
  %f3_v1_4 = insertelement <8 x float> %f3_v1_3, float %f3_r12, i32 4
  %f3_v1_5 = insertelement <8 x float> %f3_v1_4, float %f3_r13, i32 5
  %f3_v1_6 = insertelement <8 x float> %f3_v1_5, float %f3_r14, i32 6
  %f3_v1_7 = insertelement <8 x float> %f3_v1_6, float %f3_r15, i32 7
  %f4_own0 = extractelement <8 x float> %acc0_4_k1p1, i32 0
  %f4_sent0 = extractelement <8 x float> %acc1_4_k1p1, i32 0
  %f4_senti0 = bitcast float %f4_sent0 to i32
  %f4_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other0 = bitcast i32 %f4_otheri0 to float
  %f4_r0 = select i1 %half_b, float %f4_other0, float %f4_own0
  %f4_r1 = select i1 %half_b, float %f4_own0, float %f4_other0
  %f4_own1 = extractelement <8 x float> %acc0_4_k1p1, i32 1
  %f4_sent1 = extractelement <8 x float> %acc1_4_k1p1, i32 1
  %f4_senti1 = bitcast float %f4_sent1 to i32
  %f4_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other1 = bitcast i32 %f4_otheri1 to float
  %f4_r2 = select i1 %half_b, float %f4_other1, float %f4_own1
  %f4_r3 = select i1 %half_b, float %f4_own1, float %f4_other1
  %f4_own2 = extractelement <8 x float> %acc0_4_k1p1, i32 2
  %f4_sent2 = extractelement <8 x float> %acc1_4_k1p1, i32 2
  %f4_senti2 = bitcast float %f4_sent2 to i32
  %f4_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other2 = bitcast i32 %f4_otheri2 to float
  %f4_r4 = select i1 %half_b, float %f4_other2, float %f4_own2
  %f4_r5 = select i1 %half_b, float %f4_own2, float %f4_other2
  %f4_own3 = extractelement <8 x float> %acc0_4_k1p1, i32 3
  %f4_sent3 = extractelement <8 x float> %acc1_4_k1p1, i32 3
  %f4_senti3 = bitcast float %f4_sent3 to i32
  %f4_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other3 = bitcast i32 %f4_otheri3 to float
  %f4_r6 = select i1 %half_b, float %f4_other3, float %f4_own3
  %f4_r7 = select i1 %half_b, float %f4_own3, float %f4_other3
  %f4_own4 = extractelement <8 x float> %acc0_4_k1p1, i32 4
  %f4_sent4 = extractelement <8 x float> %acc1_4_k1p1, i32 4
  %f4_senti4 = bitcast float %f4_sent4 to i32
  %f4_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other4 = bitcast i32 %f4_otheri4 to float
  %f4_r8 = select i1 %half_b, float %f4_other4, float %f4_own4
  %f4_r9 = select i1 %half_b, float %f4_own4, float %f4_other4
  %f4_own5 = extractelement <8 x float> %acc0_4_k1p1, i32 5
  %f4_sent5 = extractelement <8 x float> %acc1_4_k1p1, i32 5
  %f4_senti5 = bitcast float %f4_sent5 to i32
  %f4_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other5 = bitcast i32 %f4_otheri5 to float
  %f4_r10 = select i1 %half_b, float %f4_other5, float %f4_own5
  %f4_r11 = select i1 %half_b, float %f4_own5, float %f4_other5
  %f4_own6 = extractelement <8 x float> %acc0_4_k1p1, i32 6
  %f4_sent6 = extractelement <8 x float> %acc1_4_k1p1, i32 6
  %f4_senti6 = bitcast float %f4_sent6 to i32
  %f4_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other6 = bitcast i32 %f4_otheri6 to float
  %f4_r12 = select i1 %half_b, float %f4_other6, float %f4_own6
  %f4_r13 = select i1 %half_b, float %f4_own6, float %f4_other6
  %f4_own7 = extractelement <8 x float> %acc0_4_k1p1, i32 7
  %f4_sent7 = extractelement <8 x float> %acc1_4_k1p1, i32 7
  %f4_senti7 = bitcast float %f4_sent7 to i32
  %f4_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f4_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f4_other7 = bitcast i32 %f4_otheri7 to float
  %f4_r14 = select i1 %half_b, float %f4_other7, float %f4_own7
  %f4_r15 = select i1 %half_b, float %f4_own7, float %f4_other7
  %f4_v0_0 = insertelement <8 x float> poison, float %f4_r0, i32 0
  %f4_v0_1 = insertelement <8 x float> %f4_v0_0, float %f4_r1, i32 1
  %f4_v0_2 = insertelement <8 x float> %f4_v0_1, float %f4_r2, i32 2
  %f4_v0_3 = insertelement <8 x float> %f4_v0_2, float %f4_r3, i32 3
  %f4_v0_4 = insertelement <8 x float> %f4_v0_3, float %f4_r4, i32 4
  %f4_v0_5 = insertelement <8 x float> %f4_v0_4, float %f4_r5, i32 5
  %f4_v0_6 = insertelement <8 x float> %f4_v0_5, float %f4_r6, i32 6
  %f4_v0_7 = insertelement <8 x float> %f4_v0_6, float %f4_r7, i32 7
  %f4_v1_0 = insertelement <8 x float> poison, float %f4_r8, i32 0
  %f4_v1_1 = insertelement <8 x float> %f4_v1_0, float %f4_r9, i32 1
  %f4_v1_2 = insertelement <8 x float> %f4_v1_1, float %f4_r10, i32 2
  %f4_v1_3 = insertelement <8 x float> %f4_v1_2, float %f4_r11, i32 3
  %f4_v1_4 = insertelement <8 x float> %f4_v1_3, float %f4_r12, i32 4
  %f4_v1_5 = insertelement <8 x float> %f4_v1_4, float %f4_r13, i32 5
  %f4_v1_6 = insertelement <8 x float> %f4_v1_5, float %f4_r14, i32 6
  %f4_v1_7 = insertelement <8 x float> %f4_v1_6, float %f4_r15, i32 7
  %f5_own0 = extractelement <8 x float> %acc0_5_k1p1, i32 0
  %f5_sent0 = extractelement <8 x float> %acc1_5_k1p1, i32 0
  %f5_senti0 = bitcast float %f5_sent0 to i32
  %f5_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other0 = bitcast i32 %f5_otheri0 to float
  %f5_r0 = select i1 %half_b, float %f5_other0, float %f5_own0
  %f5_r1 = select i1 %half_b, float %f5_own0, float %f5_other0
  %f5_own1 = extractelement <8 x float> %acc0_5_k1p1, i32 1
  %f5_sent1 = extractelement <8 x float> %acc1_5_k1p1, i32 1
  %f5_senti1 = bitcast float %f5_sent1 to i32
  %f5_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other1 = bitcast i32 %f5_otheri1 to float
  %f5_r2 = select i1 %half_b, float %f5_other1, float %f5_own1
  %f5_r3 = select i1 %half_b, float %f5_own1, float %f5_other1
  %f5_own2 = extractelement <8 x float> %acc0_5_k1p1, i32 2
  %f5_sent2 = extractelement <8 x float> %acc1_5_k1p1, i32 2
  %f5_senti2 = bitcast float %f5_sent2 to i32
  %f5_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other2 = bitcast i32 %f5_otheri2 to float
  %f5_r4 = select i1 %half_b, float %f5_other2, float %f5_own2
  %f5_r5 = select i1 %half_b, float %f5_own2, float %f5_other2
  %f5_own3 = extractelement <8 x float> %acc0_5_k1p1, i32 3
  %f5_sent3 = extractelement <8 x float> %acc1_5_k1p1, i32 3
  %f5_senti3 = bitcast float %f5_sent3 to i32
  %f5_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other3 = bitcast i32 %f5_otheri3 to float
  %f5_r6 = select i1 %half_b, float %f5_other3, float %f5_own3
  %f5_r7 = select i1 %half_b, float %f5_own3, float %f5_other3
  %f5_own4 = extractelement <8 x float> %acc0_5_k1p1, i32 4
  %f5_sent4 = extractelement <8 x float> %acc1_5_k1p1, i32 4
  %f5_senti4 = bitcast float %f5_sent4 to i32
  %f5_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other4 = bitcast i32 %f5_otheri4 to float
  %f5_r8 = select i1 %half_b, float %f5_other4, float %f5_own4
  %f5_r9 = select i1 %half_b, float %f5_own4, float %f5_other4
  %f5_own5 = extractelement <8 x float> %acc0_5_k1p1, i32 5
  %f5_sent5 = extractelement <8 x float> %acc1_5_k1p1, i32 5
  %f5_senti5 = bitcast float %f5_sent5 to i32
  %f5_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other5 = bitcast i32 %f5_otheri5 to float
  %f5_r10 = select i1 %half_b, float %f5_other5, float %f5_own5
  %f5_r11 = select i1 %half_b, float %f5_own5, float %f5_other5
  %f5_own6 = extractelement <8 x float> %acc0_5_k1p1, i32 6
  %f5_sent6 = extractelement <8 x float> %acc1_5_k1p1, i32 6
  %f5_senti6 = bitcast float %f5_sent6 to i32
  %f5_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other6 = bitcast i32 %f5_otheri6 to float
  %f5_r12 = select i1 %half_b, float %f5_other6, float %f5_own6
  %f5_r13 = select i1 %half_b, float %f5_own6, float %f5_other6
  %f5_own7 = extractelement <8 x float> %acc0_5_k1p1, i32 7
  %f5_sent7 = extractelement <8 x float> %acc1_5_k1p1, i32 7
  %f5_senti7 = bitcast float %f5_sent7 to i32
  %f5_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f5_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f5_other7 = bitcast i32 %f5_otheri7 to float
  %f5_r14 = select i1 %half_b, float %f5_other7, float %f5_own7
  %f5_r15 = select i1 %half_b, float %f5_own7, float %f5_other7
  %f5_v0_0 = insertelement <8 x float> poison, float %f5_r0, i32 0
  %f5_v0_1 = insertelement <8 x float> %f5_v0_0, float %f5_r1, i32 1
  %f5_v0_2 = insertelement <8 x float> %f5_v0_1, float %f5_r2, i32 2
  %f5_v0_3 = insertelement <8 x float> %f5_v0_2, float %f5_r3, i32 3
  %f5_v0_4 = insertelement <8 x float> %f5_v0_3, float %f5_r4, i32 4
  %f5_v0_5 = insertelement <8 x float> %f5_v0_4, float %f5_r5, i32 5
  %f5_v0_6 = insertelement <8 x float> %f5_v0_5, float %f5_r6, i32 6
  %f5_v0_7 = insertelement <8 x float> %f5_v0_6, float %f5_r7, i32 7
  %f5_v1_0 = insertelement <8 x float> poison, float %f5_r8, i32 0
  %f5_v1_1 = insertelement <8 x float> %f5_v1_0, float %f5_r9, i32 1
  %f5_v1_2 = insertelement <8 x float> %f5_v1_1, float %f5_r10, i32 2
  %f5_v1_3 = insertelement <8 x float> %f5_v1_2, float %f5_r11, i32 3
  %f5_v1_4 = insertelement <8 x float> %f5_v1_3, float %f5_r12, i32 4
  %f5_v1_5 = insertelement <8 x float> %f5_v1_4, float %f5_r13, i32 5
  %f5_v1_6 = insertelement <8 x float> %f5_v1_5, float %f5_r14, i32 6
  %f5_v1_7 = insertelement <8 x float> %f5_v1_6, float %f5_r15, i32 7
  %f6_own0 = extractelement <8 x float> %acc0_6_k1p1, i32 0
  %f6_sent0 = extractelement <8 x float> %acc1_6_k1p1, i32 0
  %f6_senti0 = bitcast float %f6_sent0 to i32
  %f6_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other0 = bitcast i32 %f6_otheri0 to float
  %f6_r0 = select i1 %half_b, float %f6_other0, float %f6_own0
  %f6_r1 = select i1 %half_b, float %f6_own0, float %f6_other0
  %f6_own1 = extractelement <8 x float> %acc0_6_k1p1, i32 1
  %f6_sent1 = extractelement <8 x float> %acc1_6_k1p1, i32 1
  %f6_senti1 = bitcast float %f6_sent1 to i32
  %f6_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other1 = bitcast i32 %f6_otheri1 to float
  %f6_r2 = select i1 %half_b, float %f6_other1, float %f6_own1
  %f6_r3 = select i1 %half_b, float %f6_own1, float %f6_other1
  %f6_own2 = extractelement <8 x float> %acc0_6_k1p1, i32 2
  %f6_sent2 = extractelement <8 x float> %acc1_6_k1p1, i32 2
  %f6_senti2 = bitcast float %f6_sent2 to i32
  %f6_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other2 = bitcast i32 %f6_otheri2 to float
  %f6_r4 = select i1 %half_b, float %f6_other2, float %f6_own2
  %f6_r5 = select i1 %half_b, float %f6_own2, float %f6_other2
  %f6_own3 = extractelement <8 x float> %acc0_6_k1p1, i32 3
  %f6_sent3 = extractelement <8 x float> %acc1_6_k1p1, i32 3
  %f6_senti3 = bitcast float %f6_sent3 to i32
  %f6_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other3 = bitcast i32 %f6_otheri3 to float
  %f6_r6 = select i1 %half_b, float %f6_other3, float %f6_own3
  %f6_r7 = select i1 %half_b, float %f6_own3, float %f6_other3
  %f6_own4 = extractelement <8 x float> %acc0_6_k1p1, i32 4
  %f6_sent4 = extractelement <8 x float> %acc1_6_k1p1, i32 4
  %f6_senti4 = bitcast float %f6_sent4 to i32
  %f6_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other4 = bitcast i32 %f6_otheri4 to float
  %f6_r8 = select i1 %half_b, float %f6_other4, float %f6_own4
  %f6_r9 = select i1 %half_b, float %f6_own4, float %f6_other4
  %f6_own5 = extractelement <8 x float> %acc0_6_k1p1, i32 5
  %f6_sent5 = extractelement <8 x float> %acc1_6_k1p1, i32 5
  %f6_senti5 = bitcast float %f6_sent5 to i32
  %f6_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other5 = bitcast i32 %f6_otheri5 to float
  %f6_r10 = select i1 %half_b, float %f6_other5, float %f6_own5
  %f6_r11 = select i1 %half_b, float %f6_own5, float %f6_other5
  %f6_own6 = extractelement <8 x float> %acc0_6_k1p1, i32 6
  %f6_sent6 = extractelement <8 x float> %acc1_6_k1p1, i32 6
  %f6_senti6 = bitcast float %f6_sent6 to i32
  %f6_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other6 = bitcast i32 %f6_otheri6 to float
  %f6_r12 = select i1 %half_b, float %f6_other6, float %f6_own6
  %f6_r13 = select i1 %half_b, float %f6_own6, float %f6_other6
  %f6_own7 = extractelement <8 x float> %acc0_6_k1p1, i32 7
  %f6_sent7 = extractelement <8 x float> %acc1_6_k1p1, i32 7
  %f6_senti7 = bitcast float %f6_sent7 to i32
  %f6_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f6_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f6_other7 = bitcast i32 %f6_otheri7 to float
  %f6_r14 = select i1 %half_b, float %f6_other7, float %f6_own7
  %f6_r15 = select i1 %half_b, float %f6_own7, float %f6_other7
  %f6_v0_0 = insertelement <8 x float> poison, float %f6_r0, i32 0
  %f6_v0_1 = insertelement <8 x float> %f6_v0_0, float %f6_r1, i32 1
  %f6_v0_2 = insertelement <8 x float> %f6_v0_1, float %f6_r2, i32 2
  %f6_v0_3 = insertelement <8 x float> %f6_v0_2, float %f6_r3, i32 3
  %f6_v0_4 = insertelement <8 x float> %f6_v0_3, float %f6_r4, i32 4
  %f6_v0_5 = insertelement <8 x float> %f6_v0_4, float %f6_r5, i32 5
  %f6_v0_6 = insertelement <8 x float> %f6_v0_5, float %f6_r6, i32 6
  %f6_v0_7 = insertelement <8 x float> %f6_v0_6, float %f6_r7, i32 7
  %f6_v1_0 = insertelement <8 x float> poison, float %f6_r8, i32 0
  %f6_v1_1 = insertelement <8 x float> %f6_v1_0, float %f6_r9, i32 1
  %f6_v1_2 = insertelement <8 x float> %f6_v1_1, float %f6_r10, i32 2
  %f6_v1_3 = insertelement <8 x float> %f6_v1_2, float %f6_r11, i32 3
  %f6_v1_4 = insertelement <8 x float> %f6_v1_3, float %f6_r12, i32 4
  %f6_v1_5 = insertelement <8 x float> %f6_v1_4, float %f6_r13, i32 5
  %f6_v1_6 = insertelement <8 x float> %f6_v1_5, float %f6_r14, i32 6
  %f6_v1_7 = insertelement <8 x float> %f6_v1_6, float %f6_r15, i32 7
  %f7_own0 = extractelement <8 x float> %acc0_7_k1p1, i32 0
  %f7_sent0 = extractelement <8 x float> %acc1_7_k1p1, i32 0
  %f7_senti0 = bitcast float %f7_sent0 to i32
  %f7_otheri0 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti0, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other0 = bitcast i32 %f7_otheri0 to float
  %f7_r0 = select i1 %half_b, float %f7_other0, float %f7_own0
  %f7_r1 = select i1 %half_b, float %f7_own0, float %f7_other0
  %f7_own1 = extractelement <8 x float> %acc0_7_k1p1, i32 1
  %f7_sent1 = extractelement <8 x float> %acc1_7_k1p1, i32 1
  %f7_senti1 = bitcast float %f7_sent1 to i32
  %f7_otheri1 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti1, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other1 = bitcast i32 %f7_otheri1 to float
  %f7_r2 = select i1 %half_b, float %f7_other1, float %f7_own1
  %f7_r3 = select i1 %half_b, float %f7_own1, float %f7_other1
  %f7_own2 = extractelement <8 x float> %acc0_7_k1p1, i32 2
  %f7_sent2 = extractelement <8 x float> %acc1_7_k1p1, i32 2
  %f7_senti2 = bitcast float %f7_sent2 to i32
  %f7_otheri2 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti2, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other2 = bitcast i32 %f7_otheri2 to float
  %f7_r4 = select i1 %half_b, float %f7_other2, float %f7_own2
  %f7_r5 = select i1 %half_b, float %f7_own2, float %f7_other2
  %f7_own3 = extractelement <8 x float> %acc0_7_k1p1, i32 3
  %f7_sent3 = extractelement <8 x float> %acc1_7_k1p1, i32 3
  %f7_senti3 = bitcast float %f7_sent3 to i32
  %f7_otheri3 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti3, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other3 = bitcast i32 %f7_otheri3 to float
  %f7_r6 = select i1 %half_b, float %f7_other3, float %f7_own3
  %f7_r7 = select i1 %half_b, float %f7_own3, float %f7_other3
  %f7_own4 = extractelement <8 x float> %acc0_7_k1p1, i32 4
  %f7_sent4 = extractelement <8 x float> %acc1_7_k1p1, i32 4
  %f7_senti4 = bitcast float %f7_sent4 to i32
  %f7_otheri4 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti4, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other4 = bitcast i32 %f7_otheri4 to float
  %f7_r8 = select i1 %half_b, float %f7_other4, float %f7_own4
  %f7_r9 = select i1 %half_b, float %f7_own4, float %f7_other4
  %f7_own5 = extractelement <8 x float> %acc0_7_k1p1, i32 5
  %f7_sent5 = extractelement <8 x float> %acc1_7_k1p1, i32 5
  %f7_senti5 = bitcast float %f7_sent5 to i32
  %f7_otheri5 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti5, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other5 = bitcast i32 %f7_otheri5 to float
  %f7_r10 = select i1 %half_b, float %f7_other5, float %f7_own5
  %f7_r11 = select i1 %half_b, float %f7_own5, float %f7_other5
  %f7_own6 = extractelement <8 x float> %acc0_7_k1p1, i32 6
  %f7_sent6 = extractelement <8 x float> %acc1_7_k1p1, i32 6
  %f7_senti6 = bitcast float %f7_sent6 to i32
  %f7_otheri6 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti6, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other6 = bitcast i32 %f7_otheri6 to float
  %f7_r12 = select i1 %half_b, float %f7_other6, float %f7_own6
  %f7_r13 = select i1 %half_b, float %f7_own6, float %f7_other6
  %f7_own7 = extractelement <8 x float> %acc0_7_k1p1, i32 7
  %f7_sent7 = extractelement <8 x float> %acc1_7_k1p1, i32 7
  %f7_senti7 = bitcast float %f7_sent7 to i32
  %f7_otheri7 = call i32 @llvm.amdgcn.permlanex16(i32 0, i32 %f7_senti7, i32 1985229328, i32 -19088744, i1 true, i1 false)
  %f7_other7 = bitcast i32 %f7_otheri7 to float
  %f7_r14 = select i1 %half_b, float %f7_other7, float %f7_own7
  %f7_r15 = select i1 %half_b, float %f7_own7, float %f7_other7
  %f7_v0_0 = insertelement <8 x float> poison, float %f7_r0, i32 0
  %f7_v0_1 = insertelement <8 x float> %f7_v0_0, float %f7_r1, i32 1
  %f7_v0_2 = insertelement <8 x float> %f7_v0_1, float %f7_r2, i32 2
  %f7_v0_3 = insertelement <8 x float> %f7_v0_2, float %f7_r3, i32 3
  %f7_v0_4 = insertelement <8 x float> %f7_v0_3, float %f7_r4, i32 4
  %f7_v0_5 = insertelement <8 x float> %f7_v0_4, float %f7_r5, i32 5
  %f7_v0_6 = insertelement <8 x float> %f7_v0_5, float %f7_r6, i32 6
  %f7_v0_7 = insertelement <8 x float> %f7_v0_6, float %f7_r7, i32 7
  %f7_v1_0 = insertelement <8 x float> poison, float %f7_r8, i32 0
  %f7_v1_1 = insertelement <8 x float> %f7_v1_0, float %f7_r9, i32 1
  %f7_v1_2 = insertelement <8 x float> %f7_v1_1, float %f7_r10, i32 2
  %f7_v1_3 = insertelement <8 x float> %f7_v1_2, float %f7_r11, i32 3
  %f7_v1_4 = insertelement <8 x float> %f7_v1_3, float %f7_r12, i32 4
  %f7_v1_5 = insertelement <8 x float> %f7_v1_4, float %f7_r13, i32 5
  %f7_v1_6 = insertelement <8 x float> %f7_v1_5, float %f7_r14, i32 6
  %f7_v1_7 = insertelement <8 x float> %f7_v1_6, float %f7_r15, i32 7
  %row_rem = sub i32 %m, %row0
  %whole_n = icmp sge i32 %n_rem, 128
  %whole_m = icmp sge i32 %row_rem, 256
  %whole = and i1 %whole_n, %whole_m
  br i1 %whole, label %epi_fast, label %epi_slow
epi_fast:
  %ch64 = zext i32 %channel to i64
  %ft0_0_0_tok = add i32 %col0, 0
  %ft0_0_0_tok64 = zext i32 %ft0_0_0_tok to i64
  %ft0_0_0_row = mul i64 %ft0_0_0_tok64, %m64
  %ft0_0_0_idx = add i64 %ft0_0_0_row, %ch64
  %ft0_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_0_idx
  %ft0_0_0_v = extractelement <8 x float> %f0_v0_7, i32 0
  store float %ft0_0_0_v, ptr addrspace(1) %ft0_0_0_p, align 4
  %ft0_0_1_tok = add i32 %col0, 1
  %ft0_0_1_tok64 = zext i32 %ft0_0_1_tok to i64
  %ft0_0_1_row = mul i64 %ft0_0_1_tok64, %m64
  %ft0_0_1_idx = add i64 %ft0_0_1_row, %ch64
  %ft0_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_1_idx
  %ft0_0_1_v = extractelement <8 x float> %f0_v0_7, i32 1
  store float %ft0_0_1_v, ptr addrspace(1) %ft0_0_1_p, align 4
  %ft0_0_2_tok = add i32 %col0, 2
  %ft0_0_2_tok64 = zext i32 %ft0_0_2_tok to i64
  %ft0_0_2_row = mul i64 %ft0_0_2_tok64, %m64
  %ft0_0_2_idx = add i64 %ft0_0_2_row, %ch64
  %ft0_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_2_idx
  %ft0_0_2_v = extractelement <8 x float> %f0_v0_7, i32 2
  store float %ft0_0_2_v, ptr addrspace(1) %ft0_0_2_p, align 4
  %ft0_0_3_tok = add i32 %col0, 3
  %ft0_0_3_tok64 = zext i32 %ft0_0_3_tok to i64
  %ft0_0_3_row = mul i64 %ft0_0_3_tok64, %m64
  %ft0_0_3_idx = add i64 %ft0_0_3_row, %ch64
  %ft0_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_3_idx
  %ft0_0_3_v = extractelement <8 x float> %f0_v0_7, i32 3
  store float %ft0_0_3_v, ptr addrspace(1) %ft0_0_3_p, align 4
  %ft0_0_4_tok = add i32 %col0, 4
  %ft0_0_4_tok64 = zext i32 %ft0_0_4_tok to i64
  %ft0_0_4_row = mul i64 %ft0_0_4_tok64, %m64
  %ft0_0_4_idx = add i64 %ft0_0_4_row, %ch64
  %ft0_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_4_idx
  %ft0_0_4_v = extractelement <8 x float> %f0_v0_7, i32 4
  store float %ft0_0_4_v, ptr addrspace(1) %ft0_0_4_p, align 4
  %ft0_0_5_tok = add i32 %col0, 5
  %ft0_0_5_tok64 = zext i32 %ft0_0_5_tok to i64
  %ft0_0_5_row = mul i64 %ft0_0_5_tok64, %m64
  %ft0_0_5_idx = add i64 %ft0_0_5_row, %ch64
  %ft0_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_5_idx
  %ft0_0_5_v = extractelement <8 x float> %f0_v0_7, i32 5
  store float %ft0_0_5_v, ptr addrspace(1) %ft0_0_5_p, align 4
  %ft0_0_6_tok = add i32 %col0, 6
  %ft0_0_6_tok64 = zext i32 %ft0_0_6_tok to i64
  %ft0_0_6_row = mul i64 %ft0_0_6_tok64, %m64
  %ft0_0_6_idx = add i64 %ft0_0_6_row, %ch64
  %ft0_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_6_idx
  %ft0_0_6_v = extractelement <8 x float> %f0_v0_7, i32 6
  store float %ft0_0_6_v, ptr addrspace(1) %ft0_0_6_p, align 4
  %ft0_0_7_tok = add i32 %col0, 7
  %ft0_0_7_tok64 = zext i32 %ft0_0_7_tok to i64
  %ft0_0_7_row = mul i64 %ft0_0_7_tok64, %m64
  %ft0_0_7_idx = add i64 %ft0_0_7_row, %ch64
  %ft0_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_0_7_idx
  %ft0_0_7_v = extractelement <8 x float> %f0_v0_7, i32 7
  store float %ft0_0_7_v, ptr addrspace(1) %ft0_0_7_p, align 4
  %ft0_1_0_tok = add i32 %col0, 8
  %ft0_1_0_tok64 = zext i32 %ft0_1_0_tok to i64
  %ft0_1_0_row = mul i64 %ft0_1_0_tok64, %m64
  %ft0_1_0_idx = add i64 %ft0_1_0_row, %ch64
  %ft0_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_0_idx
  %ft0_1_0_v = extractelement <8 x float> %f0_v1_7, i32 0
  store float %ft0_1_0_v, ptr addrspace(1) %ft0_1_0_p, align 4
  %ft0_1_1_tok = add i32 %col0, 9
  %ft0_1_1_tok64 = zext i32 %ft0_1_1_tok to i64
  %ft0_1_1_row = mul i64 %ft0_1_1_tok64, %m64
  %ft0_1_1_idx = add i64 %ft0_1_1_row, %ch64
  %ft0_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_1_idx
  %ft0_1_1_v = extractelement <8 x float> %f0_v1_7, i32 1
  store float %ft0_1_1_v, ptr addrspace(1) %ft0_1_1_p, align 4
  %ft0_1_2_tok = add i32 %col0, 10
  %ft0_1_2_tok64 = zext i32 %ft0_1_2_tok to i64
  %ft0_1_2_row = mul i64 %ft0_1_2_tok64, %m64
  %ft0_1_2_idx = add i64 %ft0_1_2_row, %ch64
  %ft0_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_2_idx
  %ft0_1_2_v = extractelement <8 x float> %f0_v1_7, i32 2
  store float %ft0_1_2_v, ptr addrspace(1) %ft0_1_2_p, align 4
  %ft0_1_3_tok = add i32 %col0, 11
  %ft0_1_3_tok64 = zext i32 %ft0_1_3_tok to i64
  %ft0_1_3_row = mul i64 %ft0_1_3_tok64, %m64
  %ft0_1_3_idx = add i64 %ft0_1_3_row, %ch64
  %ft0_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_3_idx
  %ft0_1_3_v = extractelement <8 x float> %f0_v1_7, i32 3
  store float %ft0_1_3_v, ptr addrspace(1) %ft0_1_3_p, align 4
  %ft0_1_4_tok = add i32 %col0, 12
  %ft0_1_4_tok64 = zext i32 %ft0_1_4_tok to i64
  %ft0_1_4_row = mul i64 %ft0_1_4_tok64, %m64
  %ft0_1_4_idx = add i64 %ft0_1_4_row, %ch64
  %ft0_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_4_idx
  %ft0_1_4_v = extractelement <8 x float> %f0_v1_7, i32 4
  store float %ft0_1_4_v, ptr addrspace(1) %ft0_1_4_p, align 4
  %ft0_1_5_tok = add i32 %col0, 13
  %ft0_1_5_tok64 = zext i32 %ft0_1_5_tok to i64
  %ft0_1_5_row = mul i64 %ft0_1_5_tok64, %m64
  %ft0_1_5_idx = add i64 %ft0_1_5_row, %ch64
  %ft0_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_5_idx
  %ft0_1_5_v = extractelement <8 x float> %f0_v1_7, i32 5
  store float %ft0_1_5_v, ptr addrspace(1) %ft0_1_5_p, align 4
  %ft0_1_6_tok = add i32 %col0, 14
  %ft0_1_6_tok64 = zext i32 %ft0_1_6_tok to i64
  %ft0_1_6_row = mul i64 %ft0_1_6_tok64, %m64
  %ft0_1_6_idx = add i64 %ft0_1_6_row, %ch64
  %ft0_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_6_idx
  %ft0_1_6_v = extractelement <8 x float> %f0_v1_7, i32 6
  store float %ft0_1_6_v, ptr addrspace(1) %ft0_1_6_p, align 4
  %ft0_1_7_tok = add i32 %col0, 15
  %ft0_1_7_tok64 = zext i32 %ft0_1_7_tok to i64
  %ft0_1_7_row = mul i64 %ft0_1_7_tok64, %m64
  %ft0_1_7_idx = add i64 %ft0_1_7_row, %ch64
  %ft0_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft0_1_7_idx
  %ft0_1_7_v = extractelement <8 x float> %f0_v1_7, i32 7
  store float %ft0_1_7_v, ptr addrspace(1) %ft0_1_7_p, align 4
  %ft1_0_0_tok = add i32 %col0, 16
  %ft1_0_0_tok64 = zext i32 %ft1_0_0_tok to i64
  %ft1_0_0_row = mul i64 %ft1_0_0_tok64, %m64
  %ft1_0_0_idx = add i64 %ft1_0_0_row, %ch64
  %ft1_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_0_idx
  %ft1_0_0_v = extractelement <8 x float> %f1_v0_7, i32 0
  store float %ft1_0_0_v, ptr addrspace(1) %ft1_0_0_p, align 4
  %ft1_0_1_tok = add i32 %col0, 17
  %ft1_0_1_tok64 = zext i32 %ft1_0_1_tok to i64
  %ft1_0_1_row = mul i64 %ft1_0_1_tok64, %m64
  %ft1_0_1_idx = add i64 %ft1_0_1_row, %ch64
  %ft1_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_1_idx
  %ft1_0_1_v = extractelement <8 x float> %f1_v0_7, i32 1
  store float %ft1_0_1_v, ptr addrspace(1) %ft1_0_1_p, align 4
  %ft1_0_2_tok = add i32 %col0, 18
  %ft1_0_2_tok64 = zext i32 %ft1_0_2_tok to i64
  %ft1_0_2_row = mul i64 %ft1_0_2_tok64, %m64
  %ft1_0_2_idx = add i64 %ft1_0_2_row, %ch64
  %ft1_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_2_idx
  %ft1_0_2_v = extractelement <8 x float> %f1_v0_7, i32 2
  store float %ft1_0_2_v, ptr addrspace(1) %ft1_0_2_p, align 4
  %ft1_0_3_tok = add i32 %col0, 19
  %ft1_0_3_tok64 = zext i32 %ft1_0_3_tok to i64
  %ft1_0_3_row = mul i64 %ft1_0_3_tok64, %m64
  %ft1_0_3_idx = add i64 %ft1_0_3_row, %ch64
  %ft1_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_3_idx
  %ft1_0_3_v = extractelement <8 x float> %f1_v0_7, i32 3
  store float %ft1_0_3_v, ptr addrspace(1) %ft1_0_3_p, align 4
  %ft1_0_4_tok = add i32 %col0, 20
  %ft1_0_4_tok64 = zext i32 %ft1_0_4_tok to i64
  %ft1_0_4_row = mul i64 %ft1_0_4_tok64, %m64
  %ft1_0_4_idx = add i64 %ft1_0_4_row, %ch64
  %ft1_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_4_idx
  %ft1_0_4_v = extractelement <8 x float> %f1_v0_7, i32 4
  store float %ft1_0_4_v, ptr addrspace(1) %ft1_0_4_p, align 4
  %ft1_0_5_tok = add i32 %col0, 21
  %ft1_0_5_tok64 = zext i32 %ft1_0_5_tok to i64
  %ft1_0_5_row = mul i64 %ft1_0_5_tok64, %m64
  %ft1_0_5_idx = add i64 %ft1_0_5_row, %ch64
  %ft1_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_5_idx
  %ft1_0_5_v = extractelement <8 x float> %f1_v0_7, i32 5
  store float %ft1_0_5_v, ptr addrspace(1) %ft1_0_5_p, align 4
  %ft1_0_6_tok = add i32 %col0, 22
  %ft1_0_6_tok64 = zext i32 %ft1_0_6_tok to i64
  %ft1_0_6_row = mul i64 %ft1_0_6_tok64, %m64
  %ft1_0_6_idx = add i64 %ft1_0_6_row, %ch64
  %ft1_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_6_idx
  %ft1_0_6_v = extractelement <8 x float> %f1_v0_7, i32 6
  store float %ft1_0_6_v, ptr addrspace(1) %ft1_0_6_p, align 4
  %ft1_0_7_tok = add i32 %col0, 23
  %ft1_0_7_tok64 = zext i32 %ft1_0_7_tok to i64
  %ft1_0_7_row = mul i64 %ft1_0_7_tok64, %m64
  %ft1_0_7_idx = add i64 %ft1_0_7_row, %ch64
  %ft1_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_0_7_idx
  %ft1_0_7_v = extractelement <8 x float> %f1_v0_7, i32 7
  store float %ft1_0_7_v, ptr addrspace(1) %ft1_0_7_p, align 4
  %ft1_1_0_tok = add i32 %col0, 24
  %ft1_1_0_tok64 = zext i32 %ft1_1_0_tok to i64
  %ft1_1_0_row = mul i64 %ft1_1_0_tok64, %m64
  %ft1_1_0_idx = add i64 %ft1_1_0_row, %ch64
  %ft1_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_0_idx
  %ft1_1_0_v = extractelement <8 x float> %f1_v1_7, i32 0
  store float %ft1_1_0_v, ptr addrspace(1) %ft1_1_0_p, align 4
  %ft1_1_1_tok = add i32 %col0, 25
  %ft1_1_1_tok64 = zext i32 %ft1_1_1_tok to i64
  %ft1_1_1_row = mul i64 %ft1_1_1_tok64, %m64
  %ft1_1_1_idx = add i64 %ft1_1_1_row, %ch64
  %ft1_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_1_idx
  %ft1_1_1_v = extractelement <8 x float> %f1_v1_7, i32 1
  store float %ft1_1_1_v, ptr addrspace(1) %ft1_1_1_p, align 4
  %ft1_1_2_tok = add i32 %col0, 26
  %ft1_1_2_tok64 = zext i32 %ft1_1_2_tok to i64
  %ft1_1_2_row = mul i64 %ft1_1_2_tok64, %m64
  %ft1_1_2_idx = add i64 %ft1_1_2_row, %ch64
  %ft1_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_2_idx
  %ft1_1_2_v = extractelement <8 x float> %f1_v1_7, i32 2
  store float %ft1_1_2_v, ptr addrspace(1) %ft1_1_2_p, align 4
  %ft1_1_3_tok = add i32 %col0, 27
  %ft1_1_3_tok64 = zext i32 %ft1_1_3_tok to i64
  %ft1_1_3_row = mul i64 %ft1_1_3_tok64, %m64
  %ft1_1_3_idx = add i64 %ft1_1_3_row, %ch64
  %ft1_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_3_idx
  %ft1_1_3_v = extractelement <8 x float> %f1_v1_7, i32 3
  store float %ft1_1_3_v, ptr addrspace(1) %ft1_1_3_p, align 4
  %ft1_1_4_tok = add i32 %col0, 28
  %ft1_1_4_tok64 = zext i32 %ft1_1_4_tok to i64
  %ft1_1_4_row = mul i64 %ft1_1_4_tok64, %m64
  %ft1_1_4_idx = add i64 %ft1_1_4_row, %ch64
  %ft1_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_4_idx
  %ft1_1_4_v = extractelement <8 x float> %f1_v1_7, i32 4
  store float %ft1_1_4_v, ptr addrspace(1) %ft1_1_4_p, align 4
  %ft1_1_5_tok = add i32 %col0, 29
  %ft1_1_5_tok64 = zext i32 %ft1_1_5_tok to i64
  %ft1_1_5_row = mul i64 %ft1_1_5_tok64, %m64
  %ft1_1_5_idx = add i64 %ft1_1_5_row, %ch64
  %ft1_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_5_idx
  %ft1_1_5_v = extractelement <8 x float> %f1_v1_7, i32 5
  store float %ft1_1_5_v, ptr addrspace(1) %ft1_1_5_p, align 4
  %ft1_1_6_tok = add i32 %col0, 30
  %ft1_1_6_tok64 = zext i32 %ft1_1_6_tok to i64
  %ft1_1_6_row = mul i64 %ft1_1_6_tok64, %m64
  %ft1_1_6_idx = add i64 %ft1_1_6_row, %ch64
  %ft1_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_6_idx
  %ft1_1_6_v = extractelement <8 x float> %f1_v1_7, i32 6
  store float %ft1_1_6_v, ptr addrspace(1) %ft1_1_6_p, align 4
  %ft1_1_7_tok = add i32 %col0, 31
  %ft1_1_7_tok64 = zext i32 %ft1_1_7_tok to i64
  %ft1_1_7_row = mul i64 %ft1_1_7_tok64, %m64
  %ft1_1_7_idx = add i64 %ft1_1_7_row, %ch64
  %ft1_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft1_1_7_idx
  %ft1_1_7_v = extractelement <8 x float> %f1_v1_7, i32 7
  store float %ft1_1_7_v, ptr addrspace(1) %ft1_1_7_p, align 4
  %ft2_0_0_tok = add i32 %col0, 32
  %ft2_0_0_tok64 = zext i32 %ft2_0_0_tok to i64
  %ft2_0_0_row = mul i64 %ft2_0_0_tok64, %m64
  %ft2_0_0_idx = add i64 %ft2_0_0_row, %ch64
  %ft2_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_0_idx
  %ft2_0_0_v = extractelement <8 x float> %f2_v0_7, i32 0
  store float %ft2_0_0_v, ptr addrspace(1) %ft2_0_0_p, align 4
  %ft2_0_1_tok = add i32 %col0, 33
  %ft2_0_1_tok64 = zext i32 %ft2_0_1_tok to i64
  %ft2_0_1_row = mul i64 %ft2_0_1_tok64, %m64
  %ft2_0_1_idx = add i64 %ft2_0_1_row, %ch64
  %ft2_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_1_idx
  %ft2_0_1_v = extractelement <8 x float> %f2_v0_7, i32 1
  store float %ft2_0_1_v, ptr addrspace(1) %ft2_0_1_p, align 4
  %ft2_0_2_tok = add i32 %col0, 34
  %ft2_0_2_tok64 = zext i32 %ft2_0_2_tok to i64
  %ft2_0_2_row = mul i64 %ft2_0_2_tok64, %m64
  %ft2_0_2_idx = add i64 %ft2_0_2_row, %ch64
  %ft2_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_2_idx
  %ft2_0_2_v = extractelement <8 x float> %f2_v0_7, i32 2
  store float %ft2_0_2_v, ptr addrspace(1) %ft2_0_2_p, align 4
  %ft2_0_3_tok = add i32 %col0, 35
  %ft2_0_3_tok64 = zext i32 %ft2_0_3_tok to i64
  %ft2_0_3_row = mul i64 %ft2_0_3_tok64, %m64
  %ft2_0_3_idx = add i64 %ft2_0_3_row, %ch64
  %ft2_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_3_idx
  %ft2_0_3_v = extractelement <8 x float> %f2_v0_7, i32 3
  store float %ft2_0_3_v, ptr addrspace(1) %ft2_0_3_p, align 4
  %ft2_0_4_tok = add i32 %col0, 36
  %ft2_0_4_tok64 = zext i32 %ft2_0_4_tok to i64
  %ft2_0_4_row = mul i64 %ft2_0_4_tok64, %m64
  %ft2_0_4_idx = add i64 %ft2_0_4_row, %ch64
  %ft2_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_4_idx
  %ft2_0_4_v = extractelement <8 x float> %f2_v0_7, i32 4
  store float %ft2_0_4_v, ptr addrspace(1) %ft2_0_4_p, align 4
  %ft2_0_5_tok = add i32 %col0, 37
  %ft2_0_5_tok64 = zext i32 %ft2_0_5_tok to i64
  %ft2_0_5_row = mul i64 %ft2_0_5_tok64, %m64
  %ft2_0_5_idx = add i64 %ft2_0_5_row, %ch64
  %ft2_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_5_idx
  %ft2_0_5_v = extractelement <8 x float> %f2_v0_7, i32 5
  store float %ft2_0_5_v, ptr addrspace(1) %ft2_0_5_p, align 4
  %ft2_0_6_tok = add i32 %col0, 38
  %ft2_0_6_tok64 = zext i32 %ft2_0_6_tok to i64
  %ft2_0_6_row = mul i64 %ft2_0_6_tok64, %m64
  %ft2_0_6_idx = add i64 %ft2_0_6_row, %ch64
  %ft2_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_6_idx
  %ft2_0_6_v = extractelement <8 x float> %f2_v0_7, i32 6
  store float %ft2_0_6_v, ptr addrspace(1) %ft2_0_6_p, align 4
  %ft2_0_7_tok = add i32 %col0, 39
  %ft2_0_7_tok64 = zext i32 %ft2_0_7_tok to i64
  %ft2_0_7_row = mul i64 %ft2_0_7_tok64, %m64
  %ft2_0_7_idx = add i64 %ft2_0_7_row, %ch64
  %ft2_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_0_7_idx
  %ft2_0_7_v = extractelement <8 x float> %f2_v0_7, i32 7
  store float %ft2_0_7_v, ptr addrspace(1) %ft2_0_7_p, align 4
  %ft2_1_0_tok = add i32 %col0, 40
  %ft2_1_0_tok64 = zext i32 %ft2_1_0_tok to i64
  %ft2_1_0_row = mul i64 %ft2_1_0_tok64, %m64
  %ft2_1_0_idx = add i64 %ft2_1_0_row, %ch64
  %ft2_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_0_idx
  %ft2_1_0_v = extractelement <8 x float> %f2_v1_7, i32 0
  store float %ft2_1_0_v, ptr addrspace(1) %ft2_1_0_p, align 4
  %ft2_1_1_tok = add i32 %col0, 41
  %ft2_1_1_tok64 = zext i32 %ft2_1_1_tok to i64
  %ft2_1_1_row = mul i64 %ft2_1_1_tok64, %m64
  %ft2_1_1_idx = add i64 %ft2_1_1_row, %ch64
  %ft2_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_1_idx
  %ft2_1_1_v = extractelement <8 x float> %f2_v1_7, i32 1
  store float %ft2_1_1_v, ptr addrspace(1) %ft2_1_1_p, align 4
  %ft2_1_2_tok = add i32 %col0, 42
  %ft2_1_2_tok64 = zext i32 %ft2_1_2_tok to i64
  %ft2_1_2_row = mul i64 %ft2_1_2_tok64, %m64
  %ft2_1_2_idx = add i64 %ft2_1_2_row, %ch64
  %ft2_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_2_idx
  %ft2_1_2_v = extractelement <8 x float> %f2_v1_7, i32 2
  store float %ft2_1_2_v, ptr addrspace(1) %ft2_1_2_p, align 4
  %ft2_1_3_tok = add i32 %col0, 43
  %ft2_1_3_tok64 = zext i32 %ft2_1_3_tok to i64
  %ft2_1_3_row = mul i64 %ft2_1_3_tok64, %m64
  %ft2_1_3_idx = add i64 %ft2_1_3_row, %ch64
  %ft2_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_3_idx
  %ft2_1_3_v = extractelement <8 x float> %f2_v1_7, i32 3
  store float %ft2_1_3_v, ptr addrspace(1) %ft2_1_3_p, align 4
  %ft2_1_4_tok = add i32 %col0, 44
  %ft2_1_4_tok64 = zext i32 %ft2_1_4_tok to i64
  %ft2_1_4_row = mul i64 %ft2_1_4_tok64, %m64
  %ft2_1_4_idx = add i64 %ft2_1_4_row, %ch64
  %ft2_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_4_idx
  %ft2_1_4_v = extractelement <8 x float> %f2_v1_7, i32 4
  store float %ft2_1_4_v, ptr addrspace(1) %ft2_1_4_p, align 4
  %ft2_1_5_tok = add i32 %col0, 45
  %ft2_1_5_tok64 = zext i32 %ft2_1_5_tok to i64
  %ft2_1_5_row = mul i64 %ft2_1_5_tok64, %m64
  %ft2_1_5_idx = add i64 %ft2_1_5_row, %ch64
  %ft2_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_5_idx
  %ft2_1_5_v = extractelement <8 x float> %f2_v1_7, i32 5
  store float %ft2_1_5_v, ptr addrspace(1) %ft2_1_5_p, align 4
  %ft2_1_6_tok = add i32 %col0, 46
  %ft2_1_6_tok64 = zext i32 %ft2_1_6_tok to i64
  %ft2_1_6_row = mul i64 %ft2_1_6_tok64, %m64
  %ft2_1_6_idx = add i64 %ft2_1_6_row, %ch64
  %ft2_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_6_idx
  %ft2_1_6_v = extractelement <8 x float> %f2_v1_7, i32 6
  store float %ft2_1_6_v, ptr addrspace(1) %ft2_1_6_p, align 4
  %ft2_1_7_tok = add i32 %col0, 47
  %ft2_1_7_tok64 = zext i32 %ft2_1_7_tok to i64
  %ft2_1_7_row = mul i64 %ft2_1_7_tok64, %m64
  %ft2_1_7_idx = add i64 %ft2_1_7_row, %ch64
  %ft2_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft2_1_7_idx
  %ft2_1_7_v = extractelement <8 x float> %f2_v1_7, i32 7
  store float %ft2_1_7_v, ptr addrspace(1) %ft2_1_7_p, align 4
  %ft3_0_0_tok = add i32 %col0, 48
  %ft3_0_0_tok64 = zext i32 %ft3_0_0_tok to i64
  %ft3_0_0_row = mul i64 %ft3_0_0_tok64, %m64
  %ft3_0_0_idx = add i64 %ft3_0_0_row, %ch64
  %ft3_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_0_idx
  %ft3_0_0_v = extractelement <8 x float> %f3_v0_7, i32 0
  store float %ft3_0_0_v, ptr addrspace(1) %ft3_0_0_p, align 4
  %ft3_0_1_tok = add i32 %col0, 49
  %ft3_0_1_tok64 = zext i32 %ft3_0_1_tok to i64
  %ft3_0_1_row = mul i64 %ft3_0_1_tok64, %m64
  %ft3_0_1_idx = add i64 %ft3_0_1_row, %ch64
  %ft3_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_1_idx
  %ft3_0_1_v = extractelement <8 x float> %f3_v0_7, i32 1
  store float %ft3_0_1_v, ptr addrspace(1) %ft3_0_1_p, align 4
  %ft3_0_2_tok = add i32 %col0, 50
  %ft3_0_2_tok64 = zext i32 %ft3_0_2_tok to i64
  %ft3_0_2_row = mul i64 %ft3_0_2_tok64, %m64
  %ft3_0_2_idx = add i64 %ft3_0_2_row, %ch64
  %ft3_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_2_idx
  %ft3_0_2_v = extractelement <8 x float> %f3_v0_7, i32 2
  store float %ft3_0_2_v, ptr addrspace(1) %ft3_0_2_p, align 4
  %ft3_0_3_tok = add i32 %col0, 51
  %ft3_0_3_tok64 = zext i32 %ft3_0_3_tok to i64
  %ft3_0_3_row = mul i64 %ft3_0_3_tok64, %m64
  %ft3_0_3_idx = add i64 %ft3_0_3_row, %ch64
  %ft3_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_3_idx
  %ft3_0_3_v = extractelement <8 x float> %f3_v0_7, i32 3
  store float %ft3_0_3_v, ptr addrspace(1) %ft3_0_3_p, align 4
  %ft3_0_4_tok = add i32 %col0, 52
  %ft3_0_4_tok64 = zext i32 %ft3_0_4_tok to i64
  %ft3_0_4_row = mul i64 %ft3_0_4_tok64, %m64
  %ft3_0_4_idx = add i64 %ft3_0_4_row, %ch64
  %ft3_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_4_idx
  %ft3_0_4_v = extractelement <8 x float> %f3_v0_7, i32 4
  store float %ft3_0_4_v, ptr addrspace(1) %ft3_0_4_p, align 4
  %ft3_0_5_tok = add i32 %col0, 53
  %ft3_0_5_tok64 = zext i32 %ft3_0_5_tok to i64
  %ft3_0_5_row = mul i64 %ft3_0_5_tok64, %m64
  %ft3_0_5_idx = add i64 %ft3_0_5_row, %ch64
  %ft3_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_5_idx
  %ft3_0_5_v = extractelement <8 x float> %f3_v0_7, i32 5
  store float %ft3_0_5_v, ptr addrspace(1) %ft3_0_5_p, align 4
  %ft3_0_6_tok = add i32 %col0, 54
  %ft3_0_6_tok64 = zext i32 %ft3_0_6_tok to i64
  %ft3_0_6_row = mul i64 %ft3_0_6_tok64, %m64
  %ft3_0_6_idx = add i64 %ft3_0_6_row, %ch64
  %ft3_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_6_idx
  %ft3_0_6_v = extractelement <8 x float> %f3_v0_7, i32 6
  store float %ft3_0_6_v, ptr addrspace(1) %ft3_0_6_p, align 4
  %ft3_0_7_tok = add i32 %col0, 55
  %ft3_0_7_tok64 = zext i32 %ft3_0_7_tok to i64
  %ft3_0_7_row = mul i64 %ft3_0_7_tok64, %m64
  %ft3_0_7_idx = add i64 %ft3_0_7_row, %ch64
  %ft3_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_0_7_idx
  %ft3_0_7_v = extractelement <8 x float> %f3_v0_7, i32 7
  store float %ft3_0_7_v, ptr addrspace(1) %ft3_0_7_p, align 4
  %ft3_1_0_tok = add i32 %col0, 56
  %ft3_1_0_tok64 = zext i32 %ft3_1_0_tok to i64
  %ft3_1_0_row = mul i64 %ft3_1_0_tok64, %m64
  %ft3_1_0_idx = add i64 %ft3_1_0_row, %ch64
  %ft3_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_0_idx
  %ft3_1_0_v = extractelement <8 x float> %f3_v1_7, i32 0
  store float %ft3_1_0_v, ptr addrspace(1) %ft3_1_0_p, align 4
  %ft3_1_1_tok = add i32 %col0, 57
  %ft3_1_1_tok64 = zext i32 %ft3_1_1_tok to i64
  %ft3_1_1_row = mul i64 %ft3_1_1_tok64, %m64
  %ft3_1_1_idx = add i64 %ft3_1_1_row, %ch64
  %ft3_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_1_idx
  %ft3_1_1_v = extractelement <8 x float> %f3_v1_7, i32 1
  store float %ft3_1_1_v, ptr addrspace(1) %ft3_1_1_p, align 4
  %ft3_1_2_tok = add i32 %col0, 58
  %ft3_1_2_tok64 = zext i32 %ft3_1_2_tok to i64
  %ft3_1_2_row = mul i64 %ft3_1_2_tok64, %m64
  %ft3_1_2_idx = add i64 %ft3_1_2_row, %ch64
  %ft3_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_2_idx
  %ft3_1_2_v = extractelement <8 x float> %f3_v1_7, i32 2
  store float %ft3_1_2_v, ptr addrspace(1) %ft3_1_2_p, align 4
  %ft3_1_3_tok = add i32 %col0, 59
  %ft3_1_3_tok64 = zext i32 %ft3_1_3_tok to i64
  %ft3_1_3_row = mul i64 %ft3_1_3_tok64, %m64
  %ft3_1_3_idx = add i64 %ft3_1_3_row, %ch64
  %ft3_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_3_idx
  %ft3_1_3_v = extractelement <8 x float> %f3_v1_7, i32 3
  store float %ft3_1_3_v, ptr addrspace(1) %ft3_1_3_p, align 4
  %ft3_1_4_tok = add i32 %col0, 60
  %ft3_1_4_tok64 = zext i32 %ft3_1_4_tok to i64
  %ft3_1_4_row = mul i64 %ft3_1_4_tok64, %m64
  %ft3_1_4_idx = add i64 %ft3_1_4_row, %ch64
  %ft3_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_4_idx
  %ft3_1_4_v = extractelement <8 x float> %f3_v1_7, i32 4
  store float %ft3_1_4_v, ptr addrspace(1) %ft3_1_4_p, align 4
  %ft3_1_5_tok = add i32 %col0, 61
  %ft3_1_5_tok64 = zext i32 %ft3_1_5_tok to i64
  %ft3_1_5_row = mul i64 %ft3_1_5_tok64, %m64
  %ft3_1_5_idx = add i64 %ft3_1_5_row, %ch64
  %ft3_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_5_idx
  %ft3_1_5_v = extractelement <8 x float> %f3_v1_7, i32 5
  store float %ft3_1_5_v, ptr addrspace(1) %ft3_1_5_p, align 4
  %ft3_1_6_tok = add i32 %col0, 62
  %ft3_1_6_tok64 = zext i32 %ft3_1_6_tok to i64
  %ft3_1_6_row = mul i64 %ft3_1_6_tok64, %m64
  %ft3_1_6_idx = add i64 %ft3_1_6_row, %ch64
  %ft3_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_6_idx
  %ft3_1_6_v = extractelement <8 x float> %f3_v1_7, i32 6
  store float %ft3_1_6_v, ptr addrspace(1) %ft3_1_6_p, align 4
  %ft3_1_7_tok = add i32 %col0, 63
  %ft3_1_7_tok64 = zext i32 %ft3_1_7_tok to i64
  %ft3_1_7_row = mul i64 %ft3_1_7_tok64, %m64
  %ft3_1_7_idx = add i64 %ft3_1_7_row, %ch64
  %ft3_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft3_1_7_idx
  %ft3_1_7_v = extractelement <8 x float> %f3_v1_7, i32 7
  store float %ft3_1_7_v, ptr addrspace(1) %ft3_1_7_p, align 4
  %ft4_0_0_tok = add i32 %col0, 64
  %ft4_0_0_tok64 = zext i32 %ft4_0_0_tok to i64
  %ft4_0_0_row = mul i64 %ft4_0_0_tok64, %m64
  %ft4_0_0_idx = add i64 %ft4_0_0_row, %ch64
  %ft4_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_0_idx
  %ft4_0_0_v = extractelement <8 x float> %f4_v0_7, i32 0
  store float %ft4_0_0_v, ptr addrspace(1) %ft4_0_0_p, align 4
  %ft4_0_1_tok = add i32 %col0, 65
  %ft4_0_1_tok64 = zext i32 %ft4_0_1_tok to i64
  %ft4_0_1_row = mul i64 %ft4_0_1_tok64, %m64
  %ft4_0_1_idx = add i64 %ft4_0_1_row, %ch64
  %ft4_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_1_idx
  %ft4_0_1_v = extractelement <8 x float> %f4_v0_7, i32 1
  store float %ft4_0_1_v, ptr addrspace(1) %ft4_0_1_p, align 4
  %ft4_0_2_tok = add i32 %col0, 66
  %ft4_0_2_tok64 = zext i32 %ft4_0_2_tok to i64
  %ft4_0_2_row = mul i64 %ft4_0_2_tok64, %m64
  %ft4_0_2_idx = add i64 %ft4_0_2_row, %ch64
  %ft4_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_2_idx
  %ft4_0_2_v = extractelement <8 x float> %f4_v0_7, i32 2
  store float %ft4_0_2_v, ptr addrspace(1) %ft4_0_2_p, align 4
  %ft4_0_3_tok = add i32 %col0, 67
  %ft4_0_3_tok64 = zext i32 %ft4_0_3_tok to i64
  %ft4_0_3_row = mul i64 %ft4_0_3_tok64, %m64
  %ft4_0_3_idx = add i64 %ft4_0_3_row, %ch64
  %ft4_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_3_idx
  %ft4_0_3_v = extractelement <8 x float> %f4_v0_7, i32 3
  store float %ft4_0_3_v, ptr addrspace(1) %ft4_0_3_p, align 4
  %ft4_0_4_tok = add i32 %col0, 68
  %ft4_0_4_tok64 = zext i32 %ft4_0_4_tok to i64
  %ft4_0_4_row = mul i64 %ft4_0_4_tok64, %m64
  %ft4_0_4_idx = add i64 %ft4_0_4_row, %ch64
  %ft4_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_4_idx
  %ft4_0_4_v = extractelement <8 x float> %f4_v0_7, i32 4
  store float %ft4_0_4_v, ptr addrspace(1) %ft4_0_4_p, align 4
  %ft4_0_5_tok = add i32 %col0, 69
  %ft4_0_5_tok64 = zext i32 %ft4_0_5_tok to i64
  %ft4_0_5_row = mul i64 %ft4_0_5_tok64, %m64
  %ft4_0_5_idx = add i64 %ft4_0_5_row, %ch64
  %ft4_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_5_idx
  %ft4_0_5_v = extractelement <8 x float> %f4_v0_7, i32 5
  store float %ft4_0_5_v, ptr addrspace(1) %ft4_0_5_p, align 4
  %ft4_0_6_tok = add i32 %col0, 70
  %ft4_0_6_tok64 = zext i32 %ft4_0_6_tok to i64
  %ft4_0_6_row = mul i64 %ft4_0_6_tok64, %m64
  %ft4_0_6_idx = add i64 %ft4_0_6_row, %ch64
  %ft4_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_6_idx
  %ft4_0_6_v = extractelement <8 x float> %f4_v0_7, i32 6
  store float %ft4_0_6_v, ptr addrspace(1) %ft4_0_6_p, align 4
  %ft4_0_7_tok = add i32 %col0, 71
  %ft4_0_7_tok64 = zext i32 %ft4_0_7_tok to i64
  %ft4_0_7_row = mul i64 %ft4_0_7_tok64, %m64
  %ft4_0_7_idx = add i64 %ft4_0_7_row, %ch64
  %ft4_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_0_7_idx
  %ft4_0_7_v = extractelement <8 x float> %f4_v0_7, i32 7
  store float %ft4_0_7_v, ptr addrspace(1) %ft4_0_7_p, align 4
  %ft4_1_0_tok = add i32 %col0, 72
  %ft4_1_0_tok64 = zext i32 %ft4_1_0_tok to i64
  %ft4_1_0_row = mul i64 %ft4_1_0_tok64, %m64
  %ft4_1_0_idx = add i64 %ft4_1_0_row, %ch64
  %ft4_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_0_idx
  %ft4_1_0_v = extractelement <8 x float> %f4_v1_7, i32 0
  store float %ft4_1_0_v, ptr addrspace(1) %ft4_1_0_p, align 4
  %ft4_1_1_tok = add i32 %col0, 73
  %ft4_1_1_tok64 = zext i32 %ft4_1_1_tok to i64
  %ft4_1_1_row = mul i64 %ft4_1_1_tok64, %m64
  %ft4_1_1_idx = add i64 %ft4_1_1_row, %ch64
  %ft4_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_1_idx
  %ft4_1_1_v = extractelement <8 x float> %f4_v1_7, i32 1
  store float %ft4_1_1_v, ptr addrspace(1) %ft4_1_1_p, align 4
  %ft4_1_2_tok = add i32 %col0, 74
  %ft4_1_2_tok64 = zext i32 %ft4_1_2_tok to i64
  %ft4_1_2_row = mul i64 %ft4_1_2_tok64, %m64
  %ft4_1_2_idx = add i64 %ft4_1_2_row, %ch64
  %ft4_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_2_idx
  %ft4_1_2_v = extractelement <8 x float> %f4_v1_7, i32 2
  store float %ft4_1_2_v, ptr addrspace(1) %ft4_1_2_p, align 4
  %ft4_1_3_tok = add i32 %col0, 75
  %ft4_1_3_tok64 = zext i32 %ft4_1_3_tok to i64
  %ft4_1_3_row = mul i64 %ft4_1_3_tok64, %m64
  %ft4_1_3_idx = add i64 %ft4_1_3_row, %ch64
  %ft4_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_3_idx
  %ft4_1_3_v = extractelement <8 x float> %f4_v1_7, i32 3
  store float %ft4_1_3_v, ptr addrspace(1) %ft4_1_3_p, align 4
  %ft4_1_4_tok = add i32 %col0, 76
  %ft4_1_4_tok64 = zext i32 %ft4_1_4_tok to i64
  %ft4_1_4_row = mul i64 %ft4_1_4_tok64, %m64
  %ft4_1_4_idx = add i64 %ft4_1_4_row, %ch64
  %ft4_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_4_idx
  %ft4_1_4_v = extractelement <8 x float> %f4_v1_7, i32 4
  store float %ft4_1_4_v, ptr addrspace(1) %ft4_1_4_p, align 4
  %ft4_1_5_tok = add i32 %col0, 77
  %ft4_1_5_tok64 = zext i32 %ft4_1_5_tok to i64
  %ft4_1_5_row = mul i64 %ft4_1_5_tok64, %m64
  %ft4_1_5_idx = add i64 %ft4_1_5_row, %ch64
  %ft4_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_5_idx
  %ft4_1_5_v = extractelement <8 x float> %f4_v1_7, i32 5
  store float %ft4_1_5_v, ptr addrspace(1) %ft4_1_5_p, align 4
  %ft4_1_6_tok = add i32 %col0, 78
  %ft4_1_6_tok64 = zext i32 %ft4_1_6_tok to i64
  %ft4_1_6_row = mul i64 %ft4_1_6_tok64, %m64
  %ft4_1_6_idx = add i64 %ft4_1_6_row, %ch64
  %ft4_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_6_idx
  %ft4_1_6_v = extractelement <8 x float> %f4_v1_7, i32 6
  store float %ft4_1_6_v, ptr addrspace(1) %ft4_1_6_p, align 4
  %ft4_1_7_tok = add i32 %col0, 79
  %ft4_1_7_tok64 = zext i32 %ft4_1_7_tok to i64
  %ft4_1_7_row = mul i64 %ft4_1_7_tok64, %m64
  %ft4_1_7_idx = add i64 %ft4_1_7_row, %ch64
  %ft4_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft4_1_7_idx
  %ft4_1_7_v = extractelement <8 x float> %f4_v1_7, i32 7
  store float %ft4_1_7_v, ptr addrspace(1) %ft4_1_7_p, align 4
  %ft5_0_0_tok = add i32 %col0, 80
  %ft5_0_0_tok64 = zext i32 %ft5_0_0_tok to i64
  %ft5_0_0_row = mul i64 %ft5_0_0_tok64, %m64
  %ft5_0_0_idx = add i64 %ft5_0_0_row, %ch64
  %ft5_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_0_idx
  %ft5_0_0_v = extractelement <8 x float> %f5_v0_7, i32 0
  store float %ft5_0_0_v, ptr addrspace(1) %ft5_0_0_p, align 4
  %ft5_0_1_tok = add i32 %col0, 81
  %ft5_0_1_tok64 = zext i32 %ft5_0_1_tok to i64
  %ft5_0_1_row = mul i64 %ft5_0_1_tok64, %m64
  %ft5_0_1_idx = add i64 %ft5_0_1_row, %ch64
  %ft5_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_1_idx
  %ft5_0_1_v = extractelement <8 x float> %f5_v0_7, i32 1
  store float %ft5_0_1_v, ptr addrspace(1) %ft5_0_1_p, align 4
  %ft5_0_2_tok = add i32 %col0, 82
  %ft5_0_2_tok64 = zext i32 %ft5_0_2_tok to i64
  %ft5_0_2_row = mul i64 %ft5_0_2_tok64, %m64
  %ft5_0_2_idx = add i64 %ft5_0_2_row, %ch64
  %ft5_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_2_idx
  %ft5_0_2_v = extractelement <8 x float> %f5_v0_7, i32 2
  store float %ft5_0_2_v, ptr addrspace(1) %ft5_0_2_p, align 4
  %ft5_0_3_tok = add i32 %col0, 83
  %ft5_0_3_tok64 = zext i32 %ft5_0_3_tok to i64
  %ft5_0_3_row = mul i64 %ft5_0_3_tok64, %m64
  %ft5_0_3_idx = add i64 %ft5_0_3_row, %ch64
  %ft5_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_3_idx
  %ft5_0_3_v = extractelement <8 x float> %f5_v0_7, i32 3
  store float %ft5_0_3_v, ptr addrspace(1) %ft5_0_3_p, align 4
  %ft5_0_4_tok = add i32 %col0, 84
  %ft5_0_4_tok64 = zext i32 %ft5_0_4_tok to i64
  %ft5_0_4_row = mul i64 %ft5_0_4_tok64, %m64
  %ft5_0_4_idx = add i64 %ft5_0_4_row, %ch64
  %ft5_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_4_idx
  %ft5_0_4_v = extractelement <8 x float> %f5_v0_7, i32 4
  store float %ft5_0_4_v, ptr addrspace(1) %ft5_0_4_p, align 4
  %ft5_0_5_tok = add i32 %col0, 85
  %ft5_0_5_tok64 = zext i32 %ft5_0_5_tok to i64
  %ft5_0_5_row = mul i64 %ft5_0_5_tok64, %m64
  %ft5_0_5_idx = add i64 %ft5_0_5_row, %ch64
  %ft5_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_5_idx
  %ft5_0_5_v = extractelement <8 x float> %f5_v0_7, i32 5
  store float %ft5_0_5_v, ptr addrspace(1) %ft5_0_5_p, align 4
  %ft5_0_6_tok = add i32 %col0, 86
  %ft5_0_6_tok64 = zext i32 %ft5_0_6_tok to i64
  %ft5_0_6_row = mul i64 %ft5_0_6_tok64, %m64
  %ft5_0_6_idx = add i64 %ft5_0_6_row, %ch64
  %ft5_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_6_idx
  %ft5_0_6_v = extractelement <8 x float> %f5_v0_7, i32 6
  store float %ft5_0_6_v, ptr addrspace(1) %ft5_0_6_p, align 4
  %ft5_0_7_tok = add i32 %col0, 87
  %ft5_0_7_tok64 = zext i32 %ft5_0_7_tok to i64
  %ft5_0_7_row = mul i64 %ft5_0_7_tok64, %m64
  %ft5_0_7_idx = add i64 %ft5_0_7_row, %ch64
  %ft5_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_0_7_idx
  %ft5_0_7_v = extractelement <8 x float> %f5_v0_7, i32 7
  store float %ft5_0_7_v, ptr addrspace(1) %ft5_0_7_p, align 4
  %ft5_1_0_tok = add i32 %col0, 88
  %ft5_1_0_tok64 = zext i32 %ft5_1_0_tok to i64
  %ft5_1_0_row = mul i64 %ft5_1_0_tok64, %m64
  %ft5_1_0_idx = add i64 %ft5_1_0_row, %ch64
  %ft5_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_0_idx
  %ft5_1_0_v = extractelement <8 x float> %f5_v1_7, i32 0
  store float %ft5_1_0_v, ptr addrspace(1) %ft5_1_0_p, align 4
  %ft5_1_1_tok = add i32 %col0, 89
  %ft5_1_1_tok64 = zext i32 %ft5_1_1_tok to i64
  %ft5_1_1_row = mul i64 %ft5_1_1_tok64, %m64
  %ft5_1_1_idx = add i64 %ft5_1_1_row, %ch64
  %ft5_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_1_idx
  %ft5_1_1_v = extractelement <8 x float> %f5_v1_7, i32 1
  store float %ft5_1_1_v, ptr addrspace(1) %ft5_1_1_p, align 4
  %ft5_1_2_tok = add i32 %col0, 90
  %ft5_1_2_tok64 = zext i32 %ft5_1_2_tok to i64
  %ft5_1_2_row = mul i64 %ft5_1_2_tok64, %m64
  %ft5_1_2_idx = add i64 %ft5_1_2_row, %ch64
  %ft5_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_2_idx
  %ft5_1_2_v = extractelement <8 x float> %f5_v1_7, i32 2
  store float %ft5_1_2_v, ptr addrspace(1) %ft5_1_2_p, align 4
  %ft5_1_3_tok = add i32 %col0, 91
  %ft5_1_3_tok64 = zext i32 %ft5_1_3_tok to i64
  %ft5_1_3_row = mul i64 %ft5_1_3_tok64, %m64
  %ft5_1_3_idx = add i64 %ft5_1_3_row, %ch64
  %ft5_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_3_idx
  %ft5_1_3_v = extractelement <8 x float> %f5_v1_7, i32 3
  store float %ft5_1_3_v, ptr addrspace(1) %ft5_1_3_p, align 4
  %ft5_1_4_tok = add i32 %col0, 92
  %ft5_1_4_tok64 = zext i32 %ft5_1_4_tok to i64
  %ft5_1_4_row = mul i64 %ft5_1_4_tok64, %m64
  %ft5_1_4_idx = add i64 %ft5_1_4_row, %ch64
  %ft5_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_4_idx
  %ft5_1_4_v = extractelement <8 x float> %f5_v1_7, i32 4
  store float %ft5_1_4_v, ptr addrspace(1) %ft5_1_4_p, align 4
  %ft5_1_5_tok = add i32 %col0, 93
  %ft5_1_5_tok64 = zext i32 %ft5_1_5_tok to i64
  %ft5_1_5_row = mul i64 %ft5_1_5_tok64, %m64
  %ft5_1_5_idx = add i64 %ft5_1_5_row, %ch64
  %ft5_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_5_idx
  %ft5_1_5_v = extractelement <8 x float> %f5_v1_7, i32 5
  store float %ft5_1_5_v, ptr addrspace(1) %ft5_1_5_p, align 4
  %ft5_1_6_tok = add i32 %col0, 94
  %ft5_1_6_tok64 = zext i32 %ft5_1_6_tok to i64
  %ft5_1_6_row = mul i64 %ft5_1_6_tok64, %m64
  %ft5_1_6_idx = add i64 %ft5_1_6_row, %ch64
  %ft5_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_6_idx
  %ft5_1_6_v = extractelement <8 x float> %f5_v1_7, i32 6
  store float %ft5_1_6_v, ptr addrspace(1) %ft5_1_6_p, align 4
  %ft5_1_7_tok = add i32 %col0, 95
  %ft5_1_7_tok64 = zext i32 %ft5_1_7_tok to i64
  %ft5_1_7_row = mul i64 %ft5_1_7_tok64, %m64
  %ft5_1_7_idx = add i64 %ft5_1_7_row, %ch64
  %ft5_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft5_1_7_idx
  %ft5_1_7_v = extractelement <8 x float> %f5_v1_7, i32 7
  store float %ft5_1_7_v, ptr addrspace(1) %ft5_1_7_p, align 4
  %ft6_0_0_tok = add i32 %col0, 96
  %ft6_0_0_tok64 = zext i32 %ft6_0_0_tok to i64
  %ft6_0_0_row = mul i64 %ft6_0_0_tok64, %m64
  %ft6_0_0_idx = add i64 %ft6_0_0_row, %ch64
  %ft6_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_0_idx
  %ft6_0_0_v = extractelement <8 x float> %f6_v0_7, i32 0
  store float %ft6_0_0_v, ptr addrspace(1) %ft6_0_0_p, align 4
  %ft6_0_1_tok = add i32 %col0, 97
  %ft6_0_1_tok64 = zext i32 %ft6_0_1_tok to i64
  %ft6_0_1_row = mul i64 %ft6_0_1_tok64, %m64
  %ft6_0_1_idx = add i64 %ft6_0_1_row, %ch64
  %ft6_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_1_idx
  %ft6_0_1_v = extractelement <8 x float> %f6_v0_7, i32 1
  store float %ft6_0_1_v, ptr addrspace(1) %ft6_0_1_p, align 4
  %ft6_0_2_tok = add i32 %col0, 98
  %ft6_0_2_tok64 = zext i32 %ft6_0_2_tok to i64
  %ft6_0_2_row = mul i64 %ft6_0_2_tok64, %m64
  %ft6_0_2_idx = add i64 %ft6_0_2_row, %ch64
  %ft6_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_2_idx
  %ft6_0_2_v = extractelement <8 x float> %f6_v0_7, i32 2
  store float %ft6_0_2_v, ptr addrspace(1) %ft6_0_2_p, align 4
  %ft6_0_3_tok = add i32 %col0, 99
  %ft6_0_3_tok64 = zext i32 %ft6_0_3_tok to i64
  %ft6_0_3_row = mul i64 %ft6_0_3_tok64, %m64
  %ft6_0_3_idx = add i64 %ft6_0_3_row, %ch64
  %ft6_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_3_idx
  %ft6_0_3_v = extractelement <8 x float> %f6_v0_7, i32 3
  store float %ft6_0_3_v, ptr addrspace(1) %ft6_0_3_p, align 4
  %ft6_0_4_tok = add i32 %col0, 100
  %ft6_0_4_tok64 = zext i32 %ft6_0_4_tok to i64
  %ft6_0_4_row = mul i64 %ft6_0_4_tok64, %m64
  %ft6_0_4_idx = add i64 %ft6_0_4_row, %ch64
  %ft6_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_4_idx
  %ft6_0_4_v = extractelement <8 x float> %f6_v0_7, i32 4
  store float %ft6_0_4_v, ptr addrspace(1) %ft6_0_4_p, align 4
  %ft6_0_5_tok = add i32 %col0, 101
  %ft6_0_5_tok64 = zext i32 %ft6_0_5_tok to i64
  %ft6_0_5_row = mul i64 %ft6_0_5_tok64, %m64
  %ft6_0_5_idx = add i64 %ft6_0_5_row, %ch64
  %ft6_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_5_idx
  %ft6_0_5_v = extractelement <8 x float> %f6_v0_7, i32 5
  store float %ft6_0_5_v, ptr addrspace(1) %ft6_0_5_p, align 4
  %ft6_0_6_tok = add i32 %col0, 102
  %ft6_0_6_tok64 = zext i32 %ft6_0_6_tok to i64
  %ft6_0_6_row = mul i64 %ft6_0_6_tok64, %m64
  %ft6_0_6_idx = add i64 %ft6_0_6_row, %ch64
  %ft6_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_6_idx
  %ft6_0_6_v = extractelement <8 x float> %f6_v0_7, i32 6
  store float %ft6_0_6_v, ptr addrspace(1) %ft6_0_6_p, align 4
  %ft6_0_7_tok = add i32 %col0, 103
  %ft6_0_7_tok64 = zext i32 %ft6_0_7_tok to i64
  %ft6_0_7_row = mul i64 %ft6_0_7_tok64, %m64
  %ft6_0_7_idx = add i64 %ft6_0_7_row, %ch64
  %ft6_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_0_7_idx
  %ft6_0_7_v = extractelement <8 x float> %f6_v0_7, i32 7
  store float %ft6_0_7_v, ptr addrspace(1) %ft6_0_7_p, align 4
  %ft6_1_0_tok = add i32 %col0, 104
  %ft6_1_0_tok64 = zext i32 %ft6_1_0_tok to i64
  %ft6_1_0_row = mul i64 %ft6_1_0_tok64, %m64
  %ft6_1_0_idx = add i64 %ft6_1_0_row, %ch64
  %ft6_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_0_idx
  %ft6_1_0_v = extractelement <8 x float> %f6_v1_7, i32 0
  store float %ft6_1_0_v, ptr addrspace(1) %ft6_1_0_p, align 4
  %ft6_1_1_tok = add i32 %col0, 105
  %ft6_1_1_tok64 = zext i32 %ft6_1_1_tok to i64
  %ft6_1_1_row = mul i64 %ft6_1_1_tok64, %m64
  %ft6_1_1_idx = add i64 %ft6_1_1_row, %ch64
  %ft6_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_1_idx
  %ft6_1_1_v = extractelement <8 x float> %f6_v1_7, i32 1
  store float %ft6_1_1_v, ptr addrspace(1) %ft6_1_1_p, align 4
  %ft6_1_2_tok = add i32 %col0, 106
  %ft6_1_2_tok64 = zext i32 %ft6_1_2_tok to i64
  %ft6_1_2_row = mul i64 %ft6_1_2_tok64, %m64
  %ft6_1_2_idx = add i64 %ft6_1_2_row, %ch64
  %ft6_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_2_idx
  %ft6_1_2_v = extractelement <8 x float> %f6_v1_7, i32 2
  store float %ft6_1_2_v, ptr addrspace(1) %ft6_1_2_p, align 4
  %ft6_1_3_tok = add i32 %col0, 107
  %ft6_1_3_tok64 = zext i32 %ft6_1_3_tok to i64
  %ft6_1_3_row = mul i64 %ft6_1_3_tok64, %m64
  %ft6_1_3_idx = add i64 %ft6_1_3_row, %ch64
  %ft6_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_3_idx
  %ft6_1_3_v = extractelement <8 x float> %f6_v1_7, i32 3
  store float %ft6_1_3_v, ptr addrspace(1) %ft6_1_3_p, align 4
  %ft6_1_4_tok = add i32 %col0, 108
  %ft6_1_4_tok64 = zext i32 %ft6_1_4_tok to i64
  %ft6_1_4_row = mul i64 %ft6_1_4_tok64, %m64
  %ft6_1_4_idx = add i64 %ft6_1_4_row, %ch64
  %ft6_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_4_idx
  %ft6_1_4_v = extractelement <8 x float> %f6_v1_7, i32 4
  store float %ft6_1_4_v, ptr addrspace(1) %ft6_1_4_p, align 4
  %ft6_1_5_tok = add i32 %col0, 109
  %ft6_1_5_tok64 = zext i32 %ft6_1_5_tok to i64
  %ft6_1_5_row = mul i64 %ft6_1_5_tok64, %m64
  %ft6_1_5_idx = add i64 %ft6_1_5_row, %ch64
  %ft6_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_5_idx
  %ft6_1_5_v = extractelement <8 x float> %f6_v1_7, i32 5
  store float %ft6_1_5_v, ptr addrspace(1) %ft6_1_5_p, align 4
  %ft6_1_6_tok = add i32 %col0, 110
  %ft6_1_6_tok64 = zext i32 %ft6_1_6_tok to i64
  %ft6_1_6_row = mul i64 %ft6_1_6_tok64, %m64
  %ft6_1_6_idx = add i64 %ft6_1_6_row, %ch64
  %ft6_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_6_idx
  %ft6_1_6_v = extractelement <8 x float> %f6_v1_7, i32 6
  store float %ft6_1_6_v, ptr addrspace(1) %ft6_1_6_p, align 4
  %ft6_1_7_tok = add i32 %col0, 111
  %ft6_1_7_tok64 = zext i32 %ft6_1_7_tok to i64
  %ft6_1_7_row = mul i64 %ft6_1_7_tok64, %m64
  %ft6_1_7_idx = add i64 %ft6_1_7_row, %ch64
  %ft6_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft6_1_7_idx
  %ft6_1_7_v = extractelement <8 x float> %f6_v1_7, i32 7
  store float %ft6_1_7_v, ptr addrspace(1) %ft6_1_7_p, align 4
  %ft7_0_0_tok = add i32 %col0, 112
  %ft7_0_0_tok64 = zext i32 %ft7_0_0_tok to i64
  %ft7_0_0_row = mul i64 %ft7_0_0_tok64, %m64
  %ft7_0_0_idx = add i64 %ft7_0_0_row, %ch64
  %ft7_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_0_idx
  %ft7_0_0_v = extractelement <8 x float> %f7_v0_7, i32 0
  store float %ft7_0_0_v, ptr addrspace(1) %ft7_0_0_p, align 4
  %ft7_0_1_tok = add i32 %col0, 113
  %ft7_0_1_tok64 = zext i32 %ft7_0_1_tok to i64
  %ft7_0_1_row = mul i64 %ft7_0_1_tok64, %m64
  %ft7_0_1_idx = add i64 %ft7_0_1_row, %ch64
  %ft7_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_1_idx
  %ft7_0_1_v = extractelement <8 x float> %f7_v0_7, i32 1
  store float %ft7_0_1_v, ptr addrspace(1) %ft7_0_1_p, align 4
  %ft7_0_2_tok = add i32 %col0, 114
  %ft7_0_2_tok64 = zext i32 %ft7_0_2_tok to i64
  %ft7_0_2_row = mul i64 %ft7_0_2_tok64, %m64
  %ft7_0_2_idx = add i64 %ft7_0_2_row, %ch64
  %ft7_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_2_idx
  %ft7_0_2_v = extractelement <8 x float> %f7_v0_7, i32 2
  store float %ft7_0_2_v, ptr addrspace(1) %ft7_0_2_p, align 4
  %ft7_0_3_tok = add i32 %col0, 115
  %ft7_0_3_tok64 = zext i32 %ft7_0_3_tok to i64
  %ft7_0_3_row = mul i64 %ft7_0_3_tok64, %m64
  %ft7_0_3_idx = add i64 %ft7_0_3_row, %ch64
  %ft7_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_3_idx
  %ft7_0_3_v = extractelement <8 x float> %f7_v0_7, i32 3
  store float %ft7_0_3_v, ptr addrspace(1) %ft7_0_3_p, align 4
  %ft7_0_4_tok = add i32 %col0, 116
  %ft7_0_4_tok64 = zext i32 %ft7_0_4_tok to i64
  %ft7_0_4_row = mul i64 %ft7_0_4_tok64, %m64
  %ft7_0_4_idx = add i64 %ft7_0_4_row, %ch64
  %ft7_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_4_idx
  %ft7_0_4_v = extractelement <8 x float> %f7_v0_7, i32 4
  store float %ft7_0_4_v, ptr addrspace(1) %ft7_0_4_p, align 4
  %ft7_0_5_tok = add i32 %col0, 117
  %ft7_0_5_tok64 = zext i32 %ft7_0_5_tok to i64
  %ft7_0_5_row = mul i64 %ft7_0_5_tok64, %m64
  %ft7_0_5_idx = add i64 %ft7_0_5_row, %ch64
  %ft7_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_5_idx
  %ft7_0_5_v = extractelement <8 x float> %f7_v0_7, i32 5
  store float %ft7_0_5_v, ptr addrspace(1) %ft7_0_5_p, align 4
  %ft7_0_6_tok = add i32 %col0, 118
  %ft7_0_6_tok64 = zext i32 %ft7_0_6_tok to i64
  %ft7_0_6_row = mul i64 %ft7_0_6_tok64, %m64
  %ft7_0_6_idx = add i64 %ft7_0_6_row, %ch64
  %ft7_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_6_idx
  %ft7_0_6_v = extractelement <8 x float> %f7_v0_7, i32 6
  store float %ft7_0_6_v, ptr addrspace(1) %ft7_0_6_p, align 4
  %ft7_0_7_tok = add i32 %col0, 119
  %ft7_0_7_tok64 = zext i32 %ft7_0_7_tok to i64
  %ft7_0_7_row = mul i64 %ft7_0_7_tok64, %m64
  %ft7_0_7_idx = add i64 %ft7_0_7_row, %ch64
  %ft7_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_0_7_idx
  %ft7_0_7_v = extractelement <8 x float> %f7_v0_7, i32 7
  store float %ft7_0_7_v, ptr addrspace(1) %ft7_0_7_p, align 4
  %ft7_1_0_tok = add i32 %col0, 120
  %ft7_1_0_tok64 = zext i32 %ft7_1_0_tok to i64
  %ft7_1_0_row = mul i64 %ft7_1_0_tok64, %m64
  %ft7_1_0_idx = add i64 %ft7_1_0_row, %ch64
  %ft7_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_0_idx
  %ft7_1_0_v = extractelement <8 x float> %f7_v1_7, i32 0
  store float %ft7_1_0_v, ptr addrspace(1) %ft7_1_0_p, align 4
  %ft7_1_1_tok = add i32 %col0, 121
  %ft7_1_1_tok64 = zext i32 %ft7_1_1_tok to i64
  %ft7_1_1_row = mul i64 %ft7_1_1_tok64, %m64
  %ft7_1_1_idx = add i64 %ft7_1_1_row, %ch64
  %ft7_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_1_idx
  %ft7_1_1_v = extractelement <8 x float> %f7_v1_7, i32 1
  store float %ft7_1_1_v, ptr addrspace(1) %ft7_1_1_p, align 4
  %ft7_1_2_tok = add i32 %col0, 122
  %ft7_1_2_tok64 = zext i32 %ft7_1_2_tok to i64
  %ft7_1_2_row = mul i64 %ft7_1_2_tok64, %m64
  %ft7_1_2_idx = add i64 %ft7_1_2_row, %ch64
  %ft7_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_2_idx
  %ft7_1_2_v = extractelement <8 x float> %f7_v1_7, i32 2
  store float %ft7_1_2_v, ptr addrspace(1) %ft7_1_2_p, align 4
  %ft7_1_3_tok = add i32 %col0, 123
  %ft7_1_3_tok64 = zext i32 %ft7_1_3_tok to i64
  %ft7_1_3_row = mul i64 %ft7_1_3_tok64, %m64
  %ft7_1_3_idx = add i64 %ft7_1_3_row, %ch64
  %ft7_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_3_idx
  %ft7_1_3_v = extractelement <8 x float> %f7_v1_7, i32 3
  store float %ft7_1_3_v, ptr addrspace(1) %ft7_1_3_p, align 4
  %ft7_1_4_tok = add i32 %col0, 124
  %ft7_1_4_tok64 = zext i32 %ft7_1_4_tok to i64
  %ft7_1_4_row = mul i64 %ft7_1_4_tok64, %m64
  %ft7_1_4_idx = add i64 %ft7_1_4_row, %ch64
  %ft7_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_4_idx
  %ft7_1_4_v = extractelement <8 x float> %f7_v1_7, i32 4
  store float %ft7_1_4_v, ptr addrspace(1) %ft7_1_4_p, align 4
  %ft7_1_5_tok = add i32 %col0, 125
  %ft7_1_5_tok64 = zext i32 %ft7_1_5_tok to i64
  %ft7_1_5_row = mul i64 %ft7_1_5_tok64, %m64
  %ft7_1_5_idx = add i64 %ft7_1_5_row, %ch64
  %ft7_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_5_idx
  %ft7_1_5_v = extractelement <8 x float> %f7_v1_7, i32 5
  store float %ft7_1_5_v, ptr addrspace(1) %ft7_1_5_p, align 4
  %ft7_1_6_tok = add i32 %col0, 126
  %ft7_1_6_tok64 = zext i32 %ft7_1_6_tok to i64
  %ft7_1_6_row = mul i64 %ft7_1_6_tok64, %m64
  %ft7_1_6_idx = add i64 %ft7_1_6_row, %ch64
  %ft7_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_6_idx
  %ft7_1_6_v = extractelement <8 x float> %f7_v1_7, i32 6
  store float %ft7_1_6_v, ptr addrspace(1) %ft7_1_6_p, align 4
  %ft7_1_7_tok = add i32 %col0, 127
  %ft7_1_7_tok64 = zext i32 %ft7_1_7_tok to i64
  %ft7_1_7_row = mul i64 %ft7_1_7_tok64, %m64
  %ft7_1_7_idx = add i64 %ft7_1_7_row, %ch64
  %ft7_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %ft7_1_7_idx
  %ft7_1_7_v = extractelement <8 x float> %f7_v1_7, i32 7
  store float %ft7_1_7_v, ptr addrspace(1) %ft7_1_7_p, align 4
  ret void
epi_slow:
  %ch_ok = icmp slt i32 %channel, %m
  %ch64_s = zext i32 %channel to i64
  br i1 %ch_ok, label %slow_ch_ok, label %epi_done
slow_ch_ok:
  %st0_0_0_tok = add i32 %col0, 0
  %st0_0_0_ok = icmp slt i32 %st0_0_0_tok, %n
  br i1 %st0_0_0_ok, label %st0_0_0_st, label %st0_0_0_sk
st0_0_0_st:
  %st0_0_0_tok64 = zext i32 %st0_0_0_tok to i64
  %st0_0_0_row = mul i64 %st0_0_0_tok64, %m64
  %st0_0_0_idx = add i64 %st0_0_0_row, %ch64_s
  %st0_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_0_idx
  %st0_0_0_v = extractelement <8 x float> %f0_v0_7, i32 0
  store float %st0_0_0_v, ptr addrspace(1) %st0_0_0_p, align 4
  br label %st0_0_0_sk
st0_0_0_sk:
  %st0_0_1_tok = add i32 %col0, 1
  %st0_0_1_ok = icmp slt i32 %st0_0_1_tok, %n
  br i1 %st0_0_1_ok, label %st0_0_1_st, label %st0_0_1_sk
st0_0_1_st:
  %st0_0_1_tok64 = zext i32 %st0_0_1_tok to i64
  %st0_0_1_row = mul i64 %st0_0_1_tok64, %m64
  %st0_0_1_idx = add i64 %st0_0_1_row, %ch64_s
  %st0_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_1_idx
  %st0_0_1_v = extractelement <8 x float> %f0_v0_7, i32 1
  store float %st0_0_1_v, ptr addrspace(1) %st0_0_1_p, align 4
  br label %st0_0_1_sk
st0_0_1_sk:
  %st0_0_2_tok = add i32 %col0, 2
  %st0_0_2_ok = icmp slt i32 %st0_0_2_tok, %n
  br i1 %st0_0_2_ok, label %st0_0_2_st, label %st0_0_2_sk
st0_0_2_st:
  %st0_0_2_tok64 = zext i32 %st0_0_2_tok to i64
  %st0_0_2_row = mul i64 %st0_0_2_tok64, %m64
  %st0_0_2_idx = add i64 %st0_0_2_row, %ch64_s
  %st0_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_2_idx
  %st0_0_2_v = extractelement <8 x float> %f0_v0_7, i32 2
  store float %st0_0_2_v, ptr addrspace(1) %st0_0_2_p, align 4
  br label %st0_0_2_sk
st0_0_2_sk:
  %st0_0_3_tok = add i32 %col0, 3
  %st0_0_3_ok = icmp slt i32 %st0_0_3_tok, %n
  br i1 %st0_0_3_ok, label %st0_0_3_st, label %st0_0_3_sk
st0_0_3_st:
  %st0_0_3_tok64 = zext i32 %st0_0_3_tok to i64
  %st0_0_3_row = mul i64 %st0_0_3_tok64, %m64
  %st0_0_3_idx = add i64 %st0_0_3_row, %ch64_s
  %st0_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_3_idx
  %st0_0_3_v = extractelement <8 x float> %f0_v0_7, i32 3
  store float %st0_0_3_v, ptr addrspace(1) %st0_0_3_p, align 4
  br label %st0_0_3_sk
st0_0_3_sk:
  %st0_0_4_tok = add i32 %col0, 4
  %st0_0_4_ok = icmp slt i32 %st0_0_4_tok, %n
  br i1 %st0_0_4_ok, label %st0_0_4_st, label %st0_0_4_sk
st0_0_4_st:
  %st0_0_4_tok64 = zext i32 %st0_0_4_tok to i64
  %st0_0_4_row = mul i64 %st0_0_4_tok64, %m64
  %st0_0_4_idx = add i64 %st0_0_4_row, %ch64_s
  %st0_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_4_idx
  %st0_0_4_v = extractelement <8 x float> %f0_v0_7, i32 4
  store float %st0_0_4_v, ptr addrspace(1) %st0_0_4_p, align 4
  br label %st0_0_4_sk
st0_0_4_sk:
  %st0_0_5_tok = add i32 %col0, 5
  %st0_0_5_ok = icmp slt i32 %st0_0_5_tok, %n
  br i1 %st0_0_5_ok, label %st0_0_5_st, label %st0_0_5_sk
st0_0_5_st:
  %st0_0_5_tok64 = zext i32 %st0_0_5_tok to i64
  %st0_0_5_row = mul i64 %st0_0_5_tok64, %m64
  %st0_0_5_idx = add i64 %st0_0_5_row, %ch64_s
  %st0_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_5_idx
  %st0_0_5_v = extractelement <8 x float> %f0_v0_7, i32 5
  store float %st0_0_5_v, ptr addrspace(1) %st0_0_5_p, align 4
  br label %st0_0_5_sk
st0_0_5_sk:
  %st0_0_6_tok = add i32 %col0, 6
  %st0_0_6_ok = icmp slt i32 %st0_0_6_tok, %n
  br i1 %st0_0_6_ok, label %st0_0_6_st, label %st0_0_6_sk
st0_0_6_st:
  %st0_0_6_tok64 = zext i32 %st0_0_6_tok to i64
  %st0_0_6_row = mul i64 %st0_0_6_tok64, %m64
  %st0_0_6_idx = add i64 %st0_0_6_row, %ch64_s
  %st0_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_6_idx
  %st0_0_6_v = extractelement <8 x float> %f0_v0_7, i32 6
  store float %st0_0_6_v, ptr addrspace(1) %st0_0_6_p, align 4
  br label %st0_0_6_sk
st0_0_6_sk:
  %st0_0_7_tok = add i32 %col0, 7
  %st0_0_7_ok = icmp slt i32 %st0_0_7_tok, %n
  br i1 %st0_0_7_ok, label %st0_0_7_st, label %st0_0_7_sk
st0_0_7_st:
  %st0_0_7_tok64 = zext i32 %st0_0_7_tok to i64
  %st0_0_7_row = mul i64 %st0_0_7_tok64, %m64
  %st0_0_7_idx = add i64 %st0_0_7_row, %ch64_s
  %st0_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_0_7_idx
  %st0_0_7_v = extractelement <8 x float> %f0_v0_7, i32 7
  store float %st0_0_7_v, ptr addrspace(1) %st0_0_7_p, align 4
  br label %st0_0_7_sk
st0_0_7_sk:
  %st0_1_0_tok = add i32 %col0, 8
  %st0_1_0_ok = icmp slt i32 %st0_1_0_tok, %n
  br i1 %st0_1_0_ok, label %st0_1_0_st, label %st0_1_0_sk
st0_1_0_st:
  %st0_1_0_tok64 = zext i32 %st0_1_0_tok to i64
  %st0_1_0_row = mul i64 %st0_1_0_tok64, %m64
  %st0_1_0_idx = add i64 %st0_1_0_row, %ch64_s
  %st0_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_0_idx
  %st0_1_0_v = extractelement <8 x float> %f0_v1_7, i32 0
  store float %st0_1_0_v, ptr addrspace(1) %st0_1_0_p, align 4
  br label %st0_1_0_sk
st0_1_0_sk:
  %st0_1_1_tok = add i32 %col0, 9
  %st0_1_1_ok = icmp slt i32 %st0_1_1_tok, %n
  br i1 %st0_1_1_ok, label %st0_1_1_st, label %st0_1_1_sk
st0_1_1_st:
  %st0_1_1_tok64 = zext i32 %st0_1_1_tok to i64
  %st0_1_1_row = mul i64 %st0_1_1_tok64, %m64
  %st0_1_1_idx = add i64 %st0_1_1_row, %ch64_s
  %st0_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_1_idx
  %st0_1_1_v = extractelement <8 x float> %f0_v1_7, i32 1
  store float %st0_1_1_v, ptr addrspace(1) %st0_1_1_p, align 4
  br label %st0_1_1_sk
st0_1_1_sk:
  %st0_1_2_tok = add i32 %col0, 10
  %st0_1_2_ok = icmp slt i32 %st0_1_2_tok, %n
  br i1 %st0_1_2_ok, label %st0_1_2_st, label %st0_1_2_sk
st0_1_2_st:
  %st0_1_2_tok64 = zext i32 %st0_1_2_tok to i64
  %st0_1_2_row = mul i64 %st0_1_2_tok64, %m64
  %st0_1_2_idx = add i64 %st0_1_2_row, %ch64_s
  %st0_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_2_idx
  %st0_1_2_v = extractelement <8 x float> %f0_v1_7, i32 2
  store float %st0_1_2_v, ptr addrspace(1) %st0_1_2_p, align 4
  br label %st0_1_2_sk
st0_1_2_sk:
  %st0_1_3_tok = add i32 %col0, 11
  %st0_1_3_ok = icmp slt i32 %st0_1_3_tok, %n
  br i1 %st0_1_3_ok, label %st0_1_3_st, label %st0_1_3_sk
st0_1_3_st:
  %st0_1_3_tok64 = zext i32 %st0_1_3_tok to i64
  %st0_1_3_row = mul i64 %st0_1_3_tok64, %m64
  %st0_1_3_idx = add i64 %st0_1_3_row, %ch64_s
  %st0_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_3_idx
  %st0_1_3_v = extractelement <8 x float> %f0_v1_7, i32 3
  store float %st0_1_3_v, ptr addrspace(1) %st0_1_3_p, align 4
  br label %st0_1_3_sk
st0_1_3_sk:
  %st0_1_4_tok = add i32 %col0, 12
  %st0_1_4_ok = icmp slt i32 %st0_1_4_tok, %n
  br i1 %st0_1_4_ok, label %st0_1_4_st, label %st0_1_4_sk
st0_1_4_st:
  %st0_1_4_tok64 = zext i32 %st0_1_4_tok to i64
  %st0_1_4_row = mul i64 %st0_1_4_tok64, %m64
  %st0_1_4_idx = add i64 %st0_1_4_row, %ch64_s
  %st0_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_4_idx
  %st0_1_4_v = extractelement <8 x float> %f0_v1_7, i32 4
  store float %st0_1_4_v, ptr addrspace(1) %st0_1_4_p, align 4
  br label %st0_1_4_sk
st0_1_4_sk:
  %st0_1_5_tok = add i32 %col0, 13
  %st0_1_5_ok = icmp slt i32 %st0_1_5_tok, %n
  br i1 %st0_1_5_ok, label %st0_1_5_st, label %st0_1_5_sk
st0_1_5_st:
  %st0_1_5_tok64 = zext i32 %st0_1_5_tok to i64
  %st0_1_5_row = mul i64 %st0_1_5_tok64, %m64
  %st0_1_5_idx = add i64 %st0_1_5_row, %ch64_s
  %st0_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_5_idx
  %st0_1_5_v = extractelement <8 x float> %f0_v1_7, i32 5
  store float %st0_1_5_v, ptr addrspace(1) %st0_1_5_p, align 4
  br label %st0_1_5_sk
st0_1_5_sk:
  %st0_1_6_tok = add i32 %col0, 14
  %st0_1_6_ok = icmp slt i32 %st0_1_6_tok, %n
  br i1 %st0_1_6_ok, label %st0_1_6_st, label %st0_1_6_sk
st0_1_6_st:
  %st0_1_6_tok64 = zext i32 %st0_1_6_tok to i64
  %st0_1_6_row = mul i64 %st0_1_6_tok64, %m64
  %st0_1_6_idx = add i64 %st0_1_6_row, %ch64_s
  %st0_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_6_idx
  %st0_1_6_v = extractelement <8 x float> %f0_v1_7, i32 6
  store float %st0_1_6_v, ptr addrspace(1) %st0_1_6_p, align 4
  br label %st0_1_6_sk
st0_1_6_sk:
  %st0_1_7_tok = add i32 %col0, 15
  %st0_1_7_ok = icmp slt i32 %st0_1_7_tok, %n
  br i1 %st0_1_7_ok, label %st0_1_7_st, label %st0_1_7_sk
st0_1_7_st:
  %st0_1_7_tok64 = zext i32 %st0_1_7_tok to i64
  %st0_1_7_row = mul i64 %st0_1_7_tok64, %m64
  %st0_1_7_idx = add i64 %st0_1_7_row, %ch64_s
  %st0_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st0_1_7_idx
  %st0_1_7_v = extractelement <8 x float> %f0_v1_7, i32 7
  store float %st0_1_7_v, ptr addrspace(1) %st0_1_7_p, align 4
  br label %st0_1_7_sk
st0_1_7_sk:
  %st1_0_0_tok = add i32 %col0, 16
  %st1_0_0_ok = icmp slt i32 %st1_0_0_tok, %n
  br i1 %st1_0_0_ok, label %st1_0_0_st, label %st1_0_0_sk
st1_0_0_st:
  %st1_0_0_tok64 = zext i32 %st1_0_0_tok to i64
  %st1_0_0_row = mul i64 %st1_0_0_tok64, %m64
  %st1_0_0_idx = add i64 %st1_0_0_row, %ch64_s
  %st1_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_0_idx
  %st1_0_0_v = extractelement <8 x float> %f1_v0_7, i32 0
  store float %st1_0_0_v, ptr addrspace(1) %st1_0_0_p, align 4
  br label %st1_0_0_sk
st1_0_0_sk:
  %st1_0_1_tok = add i32 %col0, 17
  %st1_0_1_ok = icmp slt i32 %st1_0_1_tok, %n
  br i1 %st1_0_1_ok, label %st1_0_1_st, label %st1_0_1_sk
st1_0_1_st:
  %st1_0_1_tok64 = zext i32 %st1_0_1_tok to i64
  %st1_0_1_row = mul i64 %st1_0_1_tok64, %m64
  %st1_0_1_idx = add i64 %st1_0_1_row, %ch64_s
  %st1_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_1_idx
  %st1_0_1_v = extractelement <8 x float> %f1_v0_7, i32 1
  store float %st1_0_1_v, ptr addrspace(1) %st1_0_1_p, align 4
  br label %st1_0_1_sk
st1_0_1_sk:
  %st1_0_2_tok = add i32 %col0, 18
  %st1_0_2_ok = icmp slt i32 %st1_0_2_tok, %n
  br i1 %st1_0_2_ok, label %st1_0_2_st, label %st1_0_2_sk
st1_0_2_st:
  %st1_0_2_tok64 = zext i32 %st1_0_2_tok to i64
  %st1_0_2_row = mul i64 %st1_0_2_tok64, %m64
  %st1_0_2_idx = add i64 %st1_0_2_row, %ch64_s
  %st1_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_2_idx
  %st1_0_2_v = extractelement <8 x float> %f1_v0_7, i32 2
  store float %st1_0_2_v, ptr addrspace(1) %st1_0_2_p, align 4
  br label %st1_0_2_sk
st1_0_2_sk:
  %st1_0_3_tok = add i32 %col0, 19
  %st1_0_3_ok = icmp slt i32 %st1_0_3_tok, %n
  br i1 %st1_0_3_ok, label %st1_0_3_st, label %st1_0_3_sk
st1_0_3_st:
  %st1_0_3_tok64 = zext i32 %st1_0_3_tok to i64
  %st1_0_3_row = mul i64 %st1_0_3_tok64, %m64
  %st1_0_3_idx = add i64 %st1_0_3_row, %ch64_s
  %st1_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_3_idx
  %st1_0_3_v = extractelement <8 x float> %f1_v0_7, i32 3
  store float %st1_0_3_v, ptr addrspace(1) %st1_0_3_p, align 4
  br label %st1_0_3_sk
st1_0_3_sk:
  %st1_0_4_tok = add i32 %col0, 20
  %st1_0_4_ok = icmp slt i32 %st1_0_4_tok, %n
  br i1 %st1_0_4_ok, label %st1_0_4_st, label %st1_0_4_sk
st1_0_4_st:
  %st1_0_4_tok64 = zext i32 %st1_0_4_tok to i64
  %st1_0_4_row = mul i64 %st1_0_4_tok64, %m64
  %st1_0_4_idx = add i64 %st1_0_4_row, %ch64_s
  %st1_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_4_idx
  %st1_0_4_v = extractelement <8 x float> %f1_v0_7, i32 4
  store float %st1_0_4_v, ptr addrspace(1) %st1_0_4_p, align 4
  br label %st1_0_4_sk
st1_0_4_sk:
  %st1_0_5_tok = add i32 %col0, 21
  %st1_0_5_ok = icmp slt i32 %st1_0_5_tok, %n
  br i1 %st1_0_5_ok, label %st1_0_5_st, label %st1_0_5_sk
st1_0_5_st:
  %st1_0_5_tok64 = zext i32 %st1_0_5_tok to i64
  %st1_0_5_row = mul i64 %st1_0_5_tok64, %m64
  %st1_0_5_idx = add i64 %st1_0_5_row, %ch64_s
  %st1_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_5_idx
  %st1_0_5_v = extractelement <8 x float> %f1_v0_7, i32 5
  store float %st1_0_5_v, ptr addrspace(1) %st1_0_5_p, align 4
  br label %st1_0_5_sk
st1_0_5_sk:
  %st1_0_6_tok = add i32 %col0, 22
  %st1_0_6_ok = icmp slt i32 %st1_0_6_tok, %n
  br i1 %st1_0_6_ok, label %st1_0_6_st, label %st1_0_6_sk
st1_0_6_st:
  %st1_0_6_tok64 = zext i32 %st1_0_6_tok to i64
  %st1_0_6_row = mul i64 %st1_0_6_tok64, %m64
  %st1_0_6_idx = add i64 %st1_0_6_row, %ch64_s
  %st1_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_6_idx
  %st1_0_6_v = extractelement <8 x float> %f1_v0_7, i32 6
  store float %st1_0_6_v, ptr addrspace(1) %st1_0_6_p, align 4
  br label %st1_0_6_sk
st1_0_6_sk:
  %st1_0_7_tok = add i32 %col0, 23
  %st1_0_7_ok = icmp slt i32 %st1_0_7_tok, %n
  br i1 %st1_0_7_ok, label %st1_0_7_st, label %st1_0_7_sk
st1_0_7_st:
  %st1_0_7_tok64 = zext i32 %st1_0_7_tok to i64
  %st1_0_7_row = mul i64 %st1_0_7_tok64, %m64
  %st1_0_7_idx = add i64 %st1_0_7_row, %ch64_s
  %st1_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_0_7_idx
  %st1_0_7_v = extractelement <8 x float> %f1_v0_7, i32 7
  store float %st1_0_7_v, ptr addrspace(1) %st1_0_7_p, align 4
  br label %st1_0_7_sk
st1_0_7_sk:
  %st1_1_0_tok = add i32 %col0, 24
  %st1_1_0_ok = icmp slt i32 %st1_1_0_tok, %n
  br i1 %st1_1_0_ok, label %st1_1_0_st, label %st1_1_0_sk
st1_1_0_st:
  %st1_1_0_tok64 = zext i32 %st1_1_0_tok to i64
  %st1_1_0_row = mul i64 %st1_1_0_tok64, %m64
  %st1_1_0_idx = add i64 %st1_1_0_row, %ch64_s
  %st1_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_0_idx
  %st1_1_0_v = extractelement <8 x float> %f1_v1_7, i32 0
  store float %st1_1_0_v, ptr addrspace(1) %st1_1_0_p, align 4
  br label %st1_1_0_sk
st1_1_0_sk:
  %st1_1_1_tok = add i32 %col0, 25
  %st1_1_1_ok = icmp slt i32 %st1_1_1_tok, %n
  br i1 %st1_1_1_ok, label %st1_1_1_st, label %st1_1_1_sk
st1_1_1_st:
  %st1_1_1_tok64 = zext i32 %st1_1_1_tok to i64
  %st1_1_1_row = mul i64 %st1_1_1_tok64, %m64
  %st1_1_1_idx = add i64 %st1_1_1_row, %ch64_s
  %st1_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_1_idx
  %st1_1_1_v = extractelement <8 x float> %f1_v1_7, i32 1
  store float %st1_1_1_v, ptr addrspace(1) %st1_1_1_p, align 4
  br label %st1_1_1_sk
st1_1_1_sk:
  %st1_1_2_tok = add i32 %col0, 26
  %st1_1_2_ok = icmp slt i32 %st1_1_2_tok, %n
  br i1 %st1_1_2_ok, label %st1_1_2_st, label %st1_1_2_sk
st1_1_2_st:
  %st1_1_2_tok64 = zext i32 %st1_1_2_tok to i64
  %st1_1_2_row = mul i64 %st1_1_2_tok64, %m64
  %st1_1_2_idx = add i64 %st1_1_2_row, %ch64_s
  %st1_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_2_idx
  %st1_1_2_v = extractelement <8 x float> %f1_v1_7, i32 2
  store float %st1_1_2_v, ptr addrspace(1) %st1_1_2_p, align 4
  br label %st1_1_2_sk
st1_1_2_sk:
  %st1_1_3_tok = add i32 %col0, 27
  %st1_1_3_ok = icmp slt i32 %st1_1_3_tok, %n
  br i1 %st1_1_3_ok, label %st1_1_3_st, label %st1_1_3_sk
st1_1_3_st:
  %st1_1_3_tok64 = zext i32 %st1_1_3_tok to i64
  %st1_1_3_row = mul i64 %st1_1_3_tok64, %m64
  %st1_1_3_idx = add i64 %st1_1_3_row, %ch64_s
  %st1_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_3_idx
  %st1_1_3_v = extractelement <8 x float> %f1_v1_7, i32 3
  store float %st1_1_3_v, ptr addrspace(1) %st1_1_3_p, align 4
  br label %st1_1_3_sk
st1_1_3_sk:
  %st1_1_4_tok = add i32 %col0, 28
  %st1_1_4_ok = icmp slt i32 %st1_1_4_tok, %n
  br i1 %st1_1_4_ok, label %st1_1_4_st, label %st1_1_4_sk
st1_1_4_st:
  %st1_1_4_tok64 = zext i32 %st1_1_4_tok to i64
  %st1_1_4_row = mul i64 %st1_1_4_tok64, %m64
  %st1_1_4_idx = add i64 %st1_1_4_row, %ch64_s
  %st1_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_4_idx
  %st1_1_4_v = extractelement <8 x float> %f1_v1_7, i32 4
  store float %st1_1_4_v, ptr addrspace(1) %st1_1_4_p, align 4
  br label %st1_1_4_sk
st1_1_4_sk:
  %st1_1_5_tok = add i32 %col0, 29
  %st1_1_5_ok = icmp slt i32 %st1_1_5_tok, %n
  br i1 %st1_1_5_ok, label %st1_1_5_st, label %st1_1_5_sk
st1_1_5_st:
  %st1_1_5_tok64 = zext i32 %st1_1_5_tok to i64
  %st1_1_5_row = mul i64 %st1_1_5_tok64, %m64
  %st1_1_5_idx = add i64 %st1_1_5_row, %ch64_s
  %st1_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_5_idx
  %st1_1_5_v = extractelement <8 x float> %f1_v1_7, i32 5
  store float %st1_1_5_v, ptr addrspace(1) %st1_1_5_p, align 4
  br label %st1_1_5_sk
st1_1_5_sk:
  %st1_1_6_tok = add i32 %col0, 30
  %st1_1_6_ok = icmp slt i32 %st1_1_6_tok, %n
  br i1 %st1_1_6_ok, label %st1_1_6_st, label %st1_1_6_sk
st1_1_6_st:
  %st1_1_6_tok64 = zext i32 %st1_1_6_tok to i64
  %st1_1_6_row = mul i64 %st1_1_6_tok64, %m64
  %st1_1_6_idx = add i64 %st1_1_6_row, %ch64_s
  %st1_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_6_idx
  %st1_1_6_v = extractelement <8 x float> %f1_v1_7, i32 6
  store float %st1_1_6_v, ptr addrspace(1) %st1_1_6_p, align 4
  br label %st1_1_6_sk
st1_1_6_sk:
  %st1_1_7_tok = add i32 %col0, 31
  %st1_1_7_ok = icmp slt i32 %st1_1_7_tok, %n
  br i1 %st1_1_7_ok, label %st1_1_7_st, label %st1_1_7_sk
st1_1_7_st:
  %st1_1_7_tok64 = zext i32 %st1_1_7_tok to i64
  %st1_1_7_row = mul i64 %st1_1_7_tok64, %m64
  %st1_1_7_idx = add i64 %st1_1_7_row, %ch64_s
  %st1_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st1_1_7_idx
  %st1_1_7_v = extractelement <8 x float> %f1_v1_7, i32 7
  store float %st1_1_7_v, ptr addrspace(1) %st1_1_7_p, align 4
  br label %st1_1_7_sk
st1_1_7_sk:
  %st2_0_0_tok = add i32 %col0, 32
  %st2_0_0_ok = icmp slt i32 %st2_0_0_tok, %n
  br i1 %st2_0_0_ok, label %st2_0_0_st, label %st2_0_0_sk
st2_0_0_st:
  %st2_0_0_tok64 = zext i32 %st2_0_0_tok to i64
  %st2_0_0_row = mul i64 %st2_0_0_tok64, %m64
  %st2_0_0_idx = add i64 %st2_0_0_row, %ch64_s
  %st2_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_0_idx
  %st2_0_0_v = extractelement <8 x float> %f2_v0_7, i32 0
  store float %st2_0_0_v, ptr addrspace(1) %st2_0_0_p, align 4
  br label %st2_0_0_sk
st2_0_0_sk:
  %st2_0_1_tok = add i32 %col0, 33
  %st2_0_1_ok = icmp slt i32 %st2_0_1_tok, %n
  br i1 %st2_0_1_ok, label %st2_0_1_st, label %st2_0_1_sk
st2_0_1_st:
  %st2_0_1_tok64 = zext i32 %st2_0_1_tok to i64
  %st2_0_1_row = mul i64 %st2_0_1_tok64, %m64
  %st2_0_1_idx = add i64 %st2_0_1_row, %ch64_s
  %st2_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_1_idx
  %st2_0_1_v = extractelement <8 x float> %f2_v0_7, i32 1
  store float %st2_0_1_v, ptr addrspace(1) %st2_0_1_p, align 4
  br label %st2_0_1_sk
st2_0_1_sk:
  %st2_0_2_tok = add i32 %col0, 34
  %st2_0_2_ok = icmp slt i32 %st2_0_2_tok, %n
  br i1 %st2_0_2_ok, label %st2_0_2_st, label %st2_0_2_sk
st2_0_2_st:
  %st2_0_2_tok64 = zext i32 %st2_0_2_tok to i64
  %st2_0_2_row = mul i64 %st2_0_2_tok64, %m64
  %st2_0_2_idx = add i64 %st2_0_2_row, %ch64_s
  %st2_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_2_idx
  %st2_0_2_v = extractelement <8 x float> %f2_v0_7, i32 2
  store float %st2_0_2_v, ptr addrspace(1) %st2_0_2_p, align 4
  br label %st2_0_2_sk
st2_0_2_sk:
  %st2_0_3_tok = add i32 %col0, 35
  %st2_0_3_ok = icmp slt i32 %st2_0_3_tok, %n
  br i1 %st2_0_3_ok, label %st2_0_3_st, label %st2_0_3_sk
st2_0_3_st:
  %st2_0_3_tok64 = zext i32 %st2_0_3_tok to i64
  %st2_0_3_row = mul i64 %st2_0_3_tok64, %m64
  %st2_0_3_idx = add i64 %st2_0_3_row, %ch64_s
  %st2_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_3_idx
  %st2_0_3_v = extractelement <8 x float> %f2_v0_7, i32 3
  store float %st2_0_3_v, ptr addrspace(1) %st2_0_3_p, align 4
  br label %st2_0_3_sk
st2_0_3_sk:
  %st2_0_4_tok = add i32 %col0, 36
  %st2_0_4_ok = icmp slt i32 %st2_0_4_tok, %n
  br i1 %st2_0_4_ok, label %st2_0_4_st, label %st2_0_4_sk
st2_0_4_st:
  %st2_0_4_tok64 = zext i32 %st2_0_4_tok to i64
  %st2_0_4_row = mul i64 %st2_0_4_tok64, %m64
  %st2_0_4_idx = add i64 %st2_0_4_row, %ch64_s
  %st2_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_4_idx
  %st2_0_4_v = extractelement <8 x float> %f2_v0_7, i32 4
  store float %st2_0_4_v, ptr addrspace(1) %st2_0_4_p, align 4
  br label %st2_0_4_sk
st2_0_4_sk:
  %st2_0_5_tok = add i32 %col0, 37
  %st2_0_5_ok = icmp slt i32 %st2_0_5_tok, %n
  br i1 %st2_0_5_ok, label %st2_0_5_st, label %st2_0_5_sk
st2_0_5_st:
  %st2_0_5_tok64 = zext i32 %st2_0_5_tok to i64
  %st2_0_5_row = mul i64 %st2_0_5_tok64, %m64
  %st2_0_5_idx = add i64 %st2_0_5_row, %ch64_s
  %st2_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_5_idx
  %st2_0_5_v = extractelement <8 x float> %f2_v0_7, i32 5
  store float %st2_0_5_v, ptr addrspace(1) %st2_0_5_p, align 4
  br label %st2_0_5_sk
st2_0_5_sk:
  %st2_0_6_tok = add i32 %col0, 38
  %st2_0_6_ok = icmp slt i32 %st2_0_6_tok, %n
  br i1 %st2_0_6_ok, label %st2_0_6_st, label %st2_0_6_sk
st2_0_6_st:
  %st2_0_6_tok64 = zext i32 %st2_0_6_tok to i64
  %st2_0_6_row = mul i64 %st2_0_6_tok64, %m64
  %st2_0_6_idx = add i64 %st2_0_6_row, %ch64_s
  %st2_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_6_idx
  %st2_0_6_v = extractelement <8 x float> %f2_v0_7, i32 6
  store float %st2_0_6_v, ptr addrspace(1) %st2_0_6_p, align 4
  br label %st2_0_6_sk
st2_0_6_sk:
  %st2_0_7_tok = add i32 %col0, 39
  %st2_0_7_ok = icmp slt i32 %st2_0_7_tok, %n
  br i1 %st2_0_7_ok, label %st2_0_7_st, label %st2_0_7_sk
st2_0_7_st:
  %st2_0_7_tok64 = zext i32 %st2_0_7_tok to i64
  %st2_0_7_row = mul i64 %st2_0_7_tok64, %m64
  %st2_0_7_idx = add i64 %st2_0_7_row, %ch64_s
  %st2_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_0_7_idx
  %st2_0_7_v = extractelement <8 x float> %f2_v0_7, i32 7
  store float %st2_0_7_v, ptr addrspace(1) %st2_0_7_p, align 4
  br label %st2_0_7_sk
st2_0_7_sk:
  %st2_1_0_tok = add i32 %col0, 40
  %st2_1_0_ok = icmp slt i32 %st2_1_0_tok, %n
  br i1 %st2_1_0_ok, label %st2_1_0_st, label %st2_1_0_sk
st2_1_0_st:
  %st2_1_0_tok64 = zext i32 %st2_1_0_tok to i64
  %st2_1_0_row = mul i64 %st2_1_0_tok64, %m64
  %st2_1_0_idx = add i64 %st2_1_0_row, %ch64_s
  %st2_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_0_idx
  %st2_1_0_v = extractelement <8 x float> %f2_v1_7, i32 0
  store float %st2_1_0_v, ptr addrspace(1) %st2_1_0_p, align 4
  br label %st2_1_0_sk
st2_1_0_sk:
  %st2_1_1_tok = add i32 %col0, 41
  %st2_1_1_ok = icmp slt i32 %st2_1_1_tok, %n
  br i1 %st2_1_1_ok, label %st2_1_1_st, label %st2_1_1_sk
st2_1_1_st:
  %st2_1_1_tok64 = zext i32 %st2_1_1_tok to i64
  %st2_1_1_row = mul i64 %st2_1_1_tok64, %m64
  %st2_1_1_idx = add i64 %st2_1_1_row, %ch64_s
  %st2_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_1_idx
  %st2_1_1_v = extractelement <8 x float> %f2_v1_7, i32 1
  store float %st2_1_1_v, ptr addrspace(1) %st2_1_1_p, align 4
  br label %st2_1_1_sk
st2_1_1_sk:
  %st2_1_2_tok = add i32 %col0, 42
  %st2_1_2_ok = icmp slt i32 %st2_1_2_tok, %n
  br i1 %st2_1_2_ok, label %st2_1_2_st, label %st2_1_2_sk
st2_1_2_st:
  %st2_1_2_tok64 = zext i32 %st2_1_2_tok to i64
  %st2_1_2_row = mul i64 %st2_1_2_tok64, %m64
  %st2_1_2_idx = add i64 %st2_1_2_row, %ch64_s
  %st2_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_2_idx
  %st2_1_2_v = extractelement <8 x float> %f2_v1_7, i32 2
  store float %st2_1_2_v, ptr addrspace(1) %st2_1_2_p, align 4
  br label %st2_1_2_sk
st2_1_2_sk:
  %st2_1_3_tok = add i32 %col0, 43
  %st2_1_3_ok = icmp slt i32 %st2_1_3_tok, %n
  br i1 %st2_1_3_ok, label %st2_1_3_st, label %st2_1_3_sk
st2_1_3_st:
  %st2_1_3_tok64 = zext i32 %st2_1_3_tok to i64
  %st2_1_3_row = mul i64 %st2_1_3_tok64, %m64
  %st2_1_3_idx = add i64 %st2_1_3_row, %ch64_s
  %st2_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_3_idx
  %st2_1_3_v = extractelement <8 x float> %f2_v1_7, i32 3
  store float %st2_1_3_v, ptr addrspace(1) %st2_1_3_p, align 4
  br label %st2_1_3_sk
st2_1_3_sk:
  %st2_1_4_tok = add i32 %col0, 44
  %st2_1_4_ok = icmp slt i32 %st2_1_4_tok, %n
  br i1 %st2_1_4_ok, label %st2_1_4_st, label %st2_1_4_sk
st2_1_4_st:
  %st2_1_4_tok64 = zext i32 %st2_1_4_tok to i64
  %st2_1_4_row = mul i64 %st2_1_4_tok64, %m64
  %st2_1_4_idx = add i64 %st2_1_4_row, %ch64_s
  %st2_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_4_idx
  %st2_1_4_v = extractelement <8 x float> %f2_v1_7, i32 4
  store float %st2_1_4_v, ptr addrspace(1) %st2_1_4_p, align 4
  br label %st2_1_4_sk
st2_1_4_sk:
  %st2_1_5_tok = add i32 %col0, 45
  %st2_1_5_ok = icmp slt i32 %st2_1_5_tok, %n
  br i1 %st2_1_5_ok, label %st2_1_5_st, label %st2_1_5_sk
st2_1_5_st:
  %st2_1_5_tok64 = zext i32 %st2_1_5_tok to i64
  %st2_1_5_row = mul i64 %st2_1_5_tok64, %m64
  %st2_1_5_idx = add i64 %st2_1_5_row, %ch64_s
  %st2_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_5_idx
  %st2_1_5_v = extractelement <8 x float> %f2_v1_7, i32 5
  store float %st2_1_5_v, ptr addrspace(1) %st2_1_5_p, align 4
  br label %st2_1_5_sk
st2_1_5_sk:
  %st2_1_6_tok = add i32 %col0, 46
  %st2_1_6_ok = icmp slt i32 %st2_1_6_tok, %n
  br i1 %st2_1_6_ok, label %st2_1_6_st, label %st2_1_6_sk
st2_1_6_st:
  %st2_1_6_tok64 = zext i32 %st2_1_6_tok to i64
  %st2_1_6_row = mul i64 %st2_1_6_tok64, %m64
  %st2_1_6_idx = add i64 %st2_1_6_row, %ch64_s
  %st2_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_6_idx
  %st2_1_6_v = extractelement <8 x float> %f2_v1_7, i32 6
  store float %st2_1_6_v, ptr addrspace(1) %st2_1_6_p, align 4
  br label %st2_1_6_sk
st2_1_6_sk:
  %st2_1_7_tok = add i32 %col0, 47
  %st2_1_7_ok = icmp slt i32 %st2_1_7_tok, %n
  br i1 %st2_1_7_ok, label %st2_1_7_st, label %st2_1_7_sk
st2_1_7_st:
  %st2_1_7_tok64 = zext i32 %st2_1_7_tok to i64
  %st2_1_7_row = mul i64 %st2_1_7_tok64, %m64
  %st2_1_7_idx = add i64 %st2_1_7_row, %ch64_s
  %st2_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st2_1_7_idx
  %st2_1_7_v = extractelement <8 x float> %f2_v1_7, i32 7
  store float %st2_1_7_v, ptr addrspace(1) %st2_1_7_p, align 4
  br label %st2_1_7_sk
st2_1_7_sk:
  %st3_0_0_tok = add i32 %col0, 48
  %st3_0_0_ok = icmp slt i32 %st3_0_0_tok, %n
  br i1 %st3_0_0_ok, label %st3_0_0_st, label %st3_0_0_sk
st3_0_0_st:
  %st3_0_0_tok64 = zext i32 %st3_0_0_tok to i64
  %st3_0_0_row = mul i64 %st3_0_0_tok64, %m64
  %st3_0_0_idx = add i64 %st3_0_0_row, %ch64_s
  %st3_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_0_idx
  %st3_0_0_v = extractelement <8 x float> %f3_v0_7, i32 0
  store float %st3_0_0_v, ptr addrspace(1) %st3_0_0_p, align 4
  br label %st3_0_0_sk
st3_0_0_sk:
  %st3_0_1_tok = add i32 %col0, 49
  %st3_0_1_ok = icmp slt i32 %st3_0_1_tok, %n
  br i1 %st3_0_1_ok, label %st3_0_1_st, label %st3_0_1_sk
st3_0_1_st:
  %st3_0_1_tok64 = zext i32 %st3_0_1_tok to i64
  %st3_0_1_row = mul i64 %st3_0_1_tok64, %m64
  %st3_0_1_idx = add i64 %st3_0_1_row, %ch64_s
  %st3_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_1_idx
  %st3_0_1_v = extractelement <8 x float> %f3_v0_7, i32 1
  store float %st3_0_1_v, ptr addrspace(1) %st3_0_1_p, align 4
  br label %st3_0_1_sk
st3_0_1_sk:
  %st3_0_2_tok = add i32 %col0, 50
  %st3_0_2_ok = icmp slt i32 %st3_0_2_tok, %n
  br i1 %st3_0_2_ok, label %st3_0_2_st, label %st3_0_2_sk
st3_0_2_st:
  %st3_0_2_tok64 = zext i32 %st3_0_2_tok to i64
  %st3_0_2_row = mul i64 %st3_0_2_tok64, %m64
  %st3_0_2_idx = add i64 %st3_0_2_row, %ch64_s
  %st3_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_2_idx
  %st3_0_2_v = extractelement <8 x float> %f3_v0_7, i32 2
  store float %st3_0_2_v, ptr addrspace(1) %st3_0_2_p, align 4
  br label %st3_0_2_sk
st3_0_2_sk:
  %st3_0_3_tok = add i32 %col0, 51
  %st3_0_3_ok = icmp slt i32 %st3_0_3_tok, %n
  br i1 %st3_0_3_ok, label %st3_0_3_st, label %st3_0_3_sk
st3_0_3_st:
  %st3_0_3_tok64 = zext i32 %st3_0_3_tok to i64
  %st3_0_3_row = mul i64 %st3_0_3_tok64, %m64
  %st3_0_3_idx = add i64 %st3_0_3_row, %ch64_s
  %st3_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_3_idx
  %st3_0_3_v = extractelement <8 x float> %f3_v0_7, i32 3
  store float %st3_0_3_v, ptr addrspace(1) %st3_0_3_p, align 4
  br label %st3_0_3_sk
st3_0_3_sk:
  %st3_0_4_tok = add i32 %col0, 52
  %st3_0_4_ok = icmp slt i32 %st3_0_4_tok, %n
  br i1 %st3_0_4_ok, label %st3_0_4_st, label %st3_0_4_sk
st3_0_4_st:
  %st3_0_4_tok64 = zext i32 %st3_0_4_tok to i64
  %st3_0_4_row = mul i64 %st3_0_4_tok64, %m64
  %st3_0_4_idx = add i64 %st3_0_4_row, %ch64_s
  %st3_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_4_idx
  %st3_0_4_v = extractelement <8 x float> %f3_v0_7, i32 4
  store float %st3_0_4_v, ptr addrspace(1) %st3_0_4_p, align 4
  br label %st3_0_4_sk
st3_0_4_sk:
  %st3_0_5_tok = add i32 %col0, 53
  %st3_0_5_ok = icmp slt i32 %st3_0_5_tok, %n
  br i1 %st3_0_5_ok, label %st3_0_5_st, label %st3_0_5_sk
st3_0_5_st:
  %st3_0_5_tok64 = zext i32 %st3_0_5_tok to i64
  %st3_0_5_row = mul i64 %st3_0_5_tok64, %m64
  %st3_0_5_idx = add i64 %st3_0_5_row, %ch64_s
  %st3_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_5_idx
  %st3_0_5_v = extractelement <8 x float> %f3_v0_7, i32 5
  store float %st3_0_5_v, ptr addrspace(1) %st3_0_5_p, align 4
  br label %st3_0_5_sk
st3_0_5_sk:
  %st3_0_6_tok = add i32 %col0, 54
  %st3_0_6_ok = icmp slt i32 %st3_0_6_tok, %n
  br i1 %st3_0_6_ok, label %st3_0_6_st, label %st3_0_6_sk
st3_0_6_st:
  %st3_0_6_tok64 = zext i32 %st3_0_6_tok to i64
  %st3_0_6_row = mul i64 %st3_0_6_tok64, %m64
  %st3_0_6_idx = add i64 %st3_0_6_row, %ch64_s
  %st3_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_6_idx
  %st3_0_6_v = extractelement <8 x float> %f3_v0_7, i32 6
  store float %st3_0_6_v, ptr addrspace(1) %st3_0_6_p, align 4
  br label %st3_0_6_sk
st3_0_6_sk:
  %st3_0_7_tok = add i32 %col0, 55
  %st3_0_7_ok = icmp slt i32 %st3_0_7_tok, %n
  br i1 %st3_0_7_ok, label %st3_0_7_st, label %st3_0_7_sk
st3_0_7_st:
  %st3_0_7_tok64 = zext i32 %st3_0_7_tok to i64
  %st3_0_7_row = mul i64 %st3_0_7_tok64, %m64
  %st3_0_7_idx = add i64 %st3_0_7_row, %ch64_s
  %st3_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_0_7_idx
  %st3_0_7_v = extractelement <8 x float> %f3_v0_7, i32 7
  store float %st3_0_7_v, ptr addrspace(1) %st3_0_7_p, align 4
  br label %st3_0_7_sk
st3_0_7_sk:
  %st3_1_0_tok = add i32 %col0, 56
  %st3_1_0_ok = icmp slt i32 %st3_1_0_tok, %n
  br i1 %st3_1_0_ok, label %st3_1_0_st, label %st3_1_0_sk
st3_1_0_st:
  %st3_1_0_tok64 = zext i32 %st3_1_0_tok to i64
  %st3_1_0_row = mul i64 %st3_1_0_tok64, %m64
  %st3_1_0_idx = add i64 %st3_1_0_row, %ch64_s
  %st3_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_0_idx
  %st3_1_0_v = extractelement <8 x float> %f3_v1_7, i32 0
  store float %st3_1_0_v, ptr addrspace(1) %st3_1_0_p, align 4
  br label %st3_1_0_sk
st3_1_0_sk:
  %st3_1_1_tok = add i32 %col0, 57
  %st3_1_1_ok = icmp slt i32 %st3_1_1_tok, %n
  br i1 %st3_1_1_ok, label %st3_1_1_st, label %st3_1_1_sk
st3_1_1_st:
  %st3_1_1_tok64 = zext i32 %st3_1_1_tok to i64
  %st3_1_1_row = mul i64 %st3_1_1_tok64, %m64
  %st3_1_1_idx = add i64 %st3_1_1_row, %ch64_s
  %st3_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_1_idx
  %st3_1_1_v = extractelement <8 x float> %f3_v1_7, i32 1
  store float %st3_1_1_v, ptr addrspace(1) %st3_1_1_p, align 4
  br label %st3_1_1_sk
st3_1_1_sk:
  %st3_1_2_tok = add i32 %col0, 58
  %st3_1_2_ok = icmp slt i32 %st3_1_2_tok, %n
  br i1 %st3_1_2_ok, label %st3_1_2_st, label %st3_1_2_sk
st3_1_2_st:
  %st3_1_2_tok64 = zext i32 %st3_1_2_tok to i64
  %st3_1_2_row = mul i64 %st3_1_2_tok64, %m64
  %st3_1_2_idx = add i64 %st3_1_2_row, %ch64_s
  %st3_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_2_idx
  %st3_1_2_v = extractelement <8 x float> %f3_v1_7, i32 2
  store float %st3_1_2_v, ptr addrspace(1) %st3_1_2_p, align 4
  br label %st3_1_2_sk
st3_1_2_sk:
  %st3_1_3_tok = add i32 %col0, 59
  %st3_1_3_ok = icmp slt i32 %st3_1_3_tok, %n
  br i1 %st3_1_3_ok, label %st3_1_3_st, label %st3_1_3_sk
st3_1_3_st:
  %st3_1_3_tok64 = zext i32 %st3_1_3_tok to i64
  %st3_1_3_row = mul i64 %st3_1_3_tok64, %m64
  %st3_1_3_idx = add i64 %st3_1_3_row, %ch64_s
  %st3_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_3_idx
  %st3_1_3_v = extractelement <8 x float> %f3_v1_7, i32 3
  store float %st3_1_3_v, ptr addrspace(1) %st3_1_3_p, align 4
  br label %st3_1_3_sk
st3_1_3_sk:
  %st3_1_4_tok = add i32 %col0, 60
  %st3_1_4_ok = icmp slt i32 %st3_1_4_tok, %n
  br i1 %st3_1_4_ok, label %st3_1_4_st, label %st3_1_4_sk
st3_1_4_st:
  %st3_1_4_tok64 = zext i32 %st3_1_4_tok to i64
  %st3_1_4_row = mul i64 %st3_1_4_tok64, %m64
  %st3_1_4_idx = add i64 %st3_1_4_row, %ch64_s
  %st3_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_4_idx
  %st3_1_4_v = extractelement <8 x float> %f3_v1_7, i32 4
  store float %st3_1_4_v, ptr addrspace(1) %st3_1_4_p, align 4
  br label %st3_1_4_sk
st3_1_4_sk:
  %st3_1_5_tok = add i32 %col0, 61
  %st3_1_5_ok = icmp slt i32 %st3_1_5_tok, %n
  br i1 %st3_1_5_ok, label %st3_1_5_st, label %st3_1_5_sk
st3_1_5_st:
  %st3_1_5_tok64 = zext i32 %st3_1_5_tok to i64
  %st3_1_5_row = mul i64 %st3_1_5_tok64, %m64
  %st3_1_5_idx = add i64 %st3_1_5_row, %ch64_s
  %st3_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_5_idx
  %st3_1_5_v = extractelement <8 x float> %f3_v1_7, i32 5
  store float %st3_1_5_v, ptr addrspace(1) %st3_1_5_p, align 4
  br label %st3_1_5_sk
st3_1_5_sk:
  %st3_1_6_tok = add i32 %col0, 62
  %st3_1_6_ok = icmp slt i32 %st3_1_6_tok, %n
  br i1 %st3_1_6_ok, label %st3_1_6_st, label %st3_1_6_sk
st3_1_6_st:
  %st3_1_6_tok64 = zext i32 %st3_1_6_tok to i64
  %st3_1_6_row = mul i64 %st3_1_6_tok64, %m64
  %st3_1_6_idx = add i64 %st3_1_6_row, %ch64_s
  %st3_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_6_idx
  %st3_1_6_v = extractelement <8 x float> %f3_v1_7, i32 6
  store float %st3_1_6_v, ptr addrspace(1) %st3_1_6_p, align 4
  br label %st3_1_6_sk
st3_1_6_sk:
  %st3_1_7_tok = add i32 %col0, 63
  %st3_1_7_ok = icmp slt i32 %st3_1_7_tok, %n
  br i1 %st3_1_7_ok, label %st3_1_7_st, label %st3_1_7_sk
st3_1_7_st:
  %st3_1_7_tok64 = zext i32 %st3_1_7_tok to i64
  %st3_1_7_row = mul i64 %st3_1_7_tok64, %m64
  %st3_1_7_idx = add i64 %st3_1_7_row, %ch64_s
  %st3_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st3_1_7_idx
  %st3_1_7_v = extractelement <8 x float> %f3_v1_7, i32 7
  store float %st3_1_7_v, ptr addrspace(1) %st3_1_7_p, align 4
  br label %st3_1_7_sk
st3_1_7_sk:
  %st4_0_0_tok = add i32 %col0, 64
  %st4_0_0_ok = icmp slt i32 %st4_0_0_tok, %n
  br i1 %st4_0_0_ok, label %st4_0_0_st, label %st4_0_0_sk
st4_0_0_st:
  %st4_0_0_tok64 = zext i32 %st4_0_0_tok to i64
  %st4_0_0_row = mul i64 %st4_0_0_tok64, %m64
  %st4_0_0_idx = add i64 %st4_0_0_row, %ch64_s
  %st4_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_0_idx
  %st4_0_0_v = extractelement <8 x float> %f4_v0_7, i32 0
  store float %st4_0_0_v, ptr addrspace(1) %st4_0_0_p, align 4
  br label %st4_0_0_sk
st4_0_0_sk:
  %st4_0_1_tok = add i32 %col0, 65
  %st4_0_1_ok = icmp slt i32 %st4_0_1_tok, %n
  br i1 %st4_0_1_ok, label %st4_0_1_st, label %st4_0_1_sk
st4_0_1_st:
  %st4_0_1_tok64 = zext i32 %st4_0_1_tok to i64
  %st4_0_1_row = mul i64 %st4_0_1_tok64, %m64
  %st4_0_1_idx = add i64 %st4_0_1_row, %ch64_s
  %st4_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_1_idx
  %st4_0_1_v = extractelement <8 x float> %f4_v0_7, i32 1
  store float %st4_0_1_v, ptr addrspace(1) %st4_0_1_p, align 4
  br label %st4_0_1_sk
st4_0_1_sk:
  %st4_0_2_tok = add i32 %col0, 66
  %st4_0_2_ok = icmp slt i32 %st4_0_2_tok, %n
  br i1 %st4_0_2_ok, label %st4_0_2_st, label %st4_0_2_sk
st4_0_2_st:
  %st4_0_2_tok64 = zext i32 %st4_0_2_tok to i64
  %st4_0_2_row = mul i64 %st4_0_2_tok64, %m64
  %st4_0_2_idx = add i64 %st4_0_2_row, %ch64_s
  %st4_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_2_idx
  %st4_0_2_v = extractelement <8 x float> %f4_v0_7, i32 2
  store float %st4_0_2_v, ptr addrspace(1) %st4_0_2_p, align 4
  br label %st4_0_2_sk
st4_0_2_sk:
  %st4_0_3_tok = add i32 %col0, 67
  %st4_0_3_ok = icmp slt i32 %st4_0_3_tok, %n
  br i1 %st4_0_3_ok, label %st4_0_3_st, label %st4_0_3_sk
st4_0_3_st:
  %st4_0_3_tok64 = zext i32 %st4_0_3_tok to i64
  %st4_0_3_row = mul i64 %st4_0_3_tok64, %m64
  %st4_0_3_idx = add i64 %st4_0_3_row, %ch64_s
  %st4_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_3_idx
  %st4_0_3_v = extractelement <8 x float> %f4_v0_7, i32 3
  store float %st4_0_3_v, ptr addrspace(1) %st4_0_3_p, align 4
  br label %st4_0_3_sk
st4_0_3_sk:
  %st4_0_4_tok = add i32 %col0, 68
  %st4_0_4_ok = icmp slt i32 %st4_0_4_tok, %n
  br i1 %st4_0_4_ok, label %st4_0_4_st, label %st4_0_4_sk
st4_0_4_st:
  %st4_0_4_tok64 = zext i32 %st4_0_4_tok to i64
  %st4_0_4_row = mul i64 %st4_0_4_tok64, %m64
  %st4_0_4_idx = add i64 %st4_0_4_row, %ch64_s
  %st4_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_4_idx
  %st4_0_4_v = extractelement <8 x float> %f4_v0_7, i32 4
  store float %st4_0_4_v, ptr addrspace(1) %st4_0_4_p, align 4
  br label %st4_0_4_sk
st4_0_4_sk:
  %st4_0_5_tok = add i32 %col0, 69
  %st4_0_5_ok = icmp slt i32 %st4_0_5_tok, %n
  br i1 %st4_0_5_ok, label %st4_0_5_st, label %st4_0_5_sk
st4_0_5_st:
  %st4_0_5_tok64 = zext i32 %st4_0_5_tok to i64
  %st4_0_5_row = mul i64 %st4_0_5_tok64, %m64
  %st4_0_5_idx = add i64 %st4_0_5_row, %ch64_s
  %st4_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_5_idx
  %st4_0_5_v = extractelement <8 x float> %f4_v0_7, i32 5
  store float %st4_0_5_v, ptr addrspace(1) %st4_0_5_p, align 4
  br label %st4_0_5_sk
st4_0_5_sk:
  %st4_0_6_tok = add i32 %col0, 70
  %st4_0_6_ok = icmp slt i32 %st4_0_6_tok, %n
  br i1 %st4_0_6_ok, label %st4_0_6_st, label %st4_0_6_sk
st4_0_6_st:
  %st4_0_6_tok64 = zext i32 %st4_0_6_tok to i64
  %st4_0_6_row = mul i64 %st4_0_6_tok64, %m64
  %st4_0_6_idx = add i64 %st4_0_6_row, %ch64_s
  %st4_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_6_idx
  %st4_0_6_v = extractelement <8 x float> %f4_v0_7, i32 6
  store float %st4_0_6_v, ptr addrspace(1) %st4_0_6_p, align 4
  br label %st4_0_6_sk
st4_0_6_sk:
  %st4_0_7_tok = add i32 %col0, 71
  %st4_0_7_ok = icmp slt i32 %st4_0_7_tok, %n
  br i1 %st4_0_7_ok, label %st4_0_7_st, label %st4_0_7_sk
st4_0_7_st:
  %st4_0_7_tok64 = zext i32 %st4_0_7_tok to i64
  %st4_0_7_row = mul i64 %st4_0_7_tok64, %m64
  %st4_0_7_idx = add i64 %st4_0_7_row, %ch64_s
  %st4_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_0_7_idx
  %st4_0_7_v = extractelement <8 x float> %f4_v0_7, i32 7
  store float %st4_0_7_v, ptr addrspace(1) %st4_0_7_p, align 4
  br label %st4_0_7_sk
st4_0_7_sk:
  %st4_1_0_tok = add i32 %col0, 72
  %st4_1_0_ok = icmp slt i32 %st4_1_0_tok, %n
  br i1 %st4_1_0_ok, label %st4_1_0_st, label %st4_1_0_sk
st4_1_0_st:
  %st4_1_0_tok64 = zext i32 %st4_1_0_tok to i64
  %st4_1_0_row = mul i64 %st4_1_0_tok64, %m64
  %st4_1_0_idx = add i64 %st4_1_0_row, %ch64_s
  %st4_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_0_idx
  %st4_1_0_v = extractelement <8 x float> %f4_v1_7, i32 0
  store float %st4_1_0_v, ptr addrspace(1) %st4_1_0_p, align 4
  br label %st4_1_0_sk
st4_1_0_sk:
  %st4_1_1_tok = add i32 %col0, 73
  %st4_1_1_ok = icmp slt i32 %st4_1_1_tok, %n
  br i1 %st4_1_1_ok, label %st4_1_1_st, label %st4_1_1_sk
st4_1_1_st:
  %st4_1_1_tok64 = zext i32 %st4_1_1_tok to i64
  %st4_1_1_row = mul i64 %st4_1_1_tok64, %m64
  %st4_1_1_idx = add i64 %st4_1_1_row, %ch64_s
  %st4_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_1_idx
  %st4_1_1_v = extractelement <8 x float> %f4_v1_7, i32 1
  store float %st4_1_1_v, ptr addrspace(1) %st4_1_1_p, align 4
  br label %st4_1_1_sk
st4_1_1_sk:
  %st4_1_2_tok = add i32 %col0, 74
  %st4_1_2_ok = icmp slt i32 %st4_1_2_tok, %n
  br i1 %st4_1_2_ok, label %st4_1_2_st, label %st4_1_2_sk
st4_1_2_st:
  %st4_1_2_tok64 = zext i32 %st4_1_2_tok to i64
  %st4_1_2_row = mul i64 %st4_1_2_tok64, %m64
  %st4_1_2_idx = add i64 %st4_1_2_row, %ch64_s
  %st4_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_2_idx
  %st4_1_2_v = extractelement <8 x float> %f4_v1_7, i32 2
  store float %st4_1_2_v, ptr addrspace(1) %st4_1_2_p, align 4
  br label %st4_1_2_sk
st4_1_2_sk:
  %st4_1_3_tok = add i32 %col0, 75
  %st4_1_3_ok = icmp slt i32 %st4_1_3_tok, %n
  br i1 %st4_1_3_ok, label %st4_1_3_st, label %st4_1_3_sk
st4_1_3_st:
  %st4_1_3_tok64 = zext i32 %st4_1_3_tok to i64
  %st4_1_3_row = mul i64 %st4_1_3_tok64, %m64
  %st4_1_3_idx = add i64 %st4_1_3_row, %ch64_s
  %st4_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_3_idx
  %st4_1_3_v = extractelement <8 x float> %f4_v1_7, i32 3
  store float %st4_1_3_v, ptr addrspace(1) %st4_1_3_p, align 4
  br label %st4_1_3_sk
st4_1_3_sk:
  %st4_1_4_tok = add i32 %col0, 76
  %st4_1_4_ok = icmp slt i32 %st4_1_4_tok, %n
  br i1 %st4_1_4_ok, label %st4_1_4_st, label %st4_1_4_sk
st4_1_4_st:
  %st4_1_4_tok64 = zext i32 %st4_1_4_tok to i64
  %st4_1_4_row = mul i64 %st4_1_4_tok64, %m64
  %st4_1_4_idx = add i64 %st4_1_4_row, %ch64_s
  %st4_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_4_idx
  %st4_1_4_v = extractelement <8 x float> %f4_v1_7, i32 4
  store float %st4_1_4_v, ptr addrspace(1) %st4_1_4_p, align 4
  br label %st4_1_4_sk
st4_1_4_sk:
  %st4_1_5_tok = add i32 %col0, 77
  %st4_1_5_ok = icmp slt i32 %st4_1_5_tok, %n
  br i1 %st4_1_5_ok, label %st4_1_5_st, label %st4_1_5_sk
st4_1_5_st:
  %st4_1_5_tok64 = zext i32 %st4_1_5_tok to i64
  %st4_1_5_row = mul i64 %st4_1_5_tok64, %m64
  %st4_1_5_idx = add i64 %st4_1_5_row, %ch64_s
  %st4_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_5_idx
  %st4_1_5_v = extractelement <8 x float> %f4_v1_7, i32 5
  store float %st4_1_5_v, ptr addrspace(1) %st4_1_5_p, align 4
  br label %st4_1_5_sk
st4_1_5_sk:
  %st4_1_6_tok = add i32 %col0, 78
  %st4_1_6_ok = icmp slt i32 %st4_1_6_tok, %n
  br i1 %st4_1_6_ok, label %st4_1_6_st, label %st4_1_6_sk
st4_1_6_st:
  %st4_1_6_tok64 = zext i32 %st4_1_6_tok to i64
  %st4_1_6_row = mul i64 %st4_1_6_tok64, %m64
  %st4_1_6_idx = add i64 %st4_1_6_row, %ch64_s
  %st4_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_6_idx
  %st4_1_6_v = extractelement <8 x float> %f4_v1_7, i32 6
  store float %st4_1_6_v, ptr addrspace(1) %st4_1_6_p, align 4
  br label %st4_1_6_sk
st4_1_6_sk:
  %st4_1_7_tok = add i32 %col0, 79
  %st4_1_7_ok = icmp slt i32 %st4_1_7_tok, %n
  br i1 %st4_1_7_ok, label %st4_1_7_st, label %st4_1_7_sk
st4_1_7_st:
  %st4_1_7_tok64 = zext i32 %st4_1_7_tok to i64
  %st4_1_7_row = mul i64 %st4_1_7_tok64, %m64
  %st4_1_7_idx = add i64 %st4_1_7_row, %ch64_s
  %st4_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st4_1_7_idx
  %st4_1_7_v = extractelement <8 x float> %f4_v1_7, i32 7
  store float %st4_1_7_v, ptr addrspace(1) %st4_1_7_p, align 4
  br label %st4_1_7_sk
st4_1_7_sk:
  %st5_0_0_tok = add i32 %col0, 80
  %st5_0_0_ok = icmp slt i32 %st5_0_0_tok, %n
  br i1 %st5_0_0_ok, label %st5_0_0_st, label %st5_0_0_sk
st5_0_0_st:
  %st5_0_0_tok64 = zext i32 %st5_0_0_tok to i64
  %st5_0_0_row = mul i64 %st5_0_0_tok64, %m64
  %st5_0_0_idx = add i64 %st5_0_0_row, %ch64_s
  %st5_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_0_idx
  %st5_0_0_v = extractelement <8 x float> %f5_v0_7, i32 0
  store float %st5_0_0_v, ptr addrspace(1) %st5_0_0_p, align 4
  br label %st5_0_0_sk
st5_0_0_sk:
  %st5_0_1_tok = add i32 %col0, 81
  %st5_0_1_ok = icmp slt i32 %st5_0_1_tok, %n
  br i1 %st5_0_1_ok, label %st5_0_1_st, label %st5_0_1_sk
st5_0_1_st:
  %st5_0_1_tok64 = zext i32 %st5_0_1_tok to i64
  %st5_0_1_row = mul i64 %st5_0_1_tok64, %m64
  %st5_0_1_idx = add i64 %st5_0_1_row, %ch64_s
  %st5_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_1_idx
  %st5_0_1_v = extractelement <8 x float> %f5_v0_7, i32 1
  store float %st5_0_1_v, ptr addrspace(1) %st5_0_1_p, align 4
  br label %st5_0_1_sk
st5_0_1_sk:
  %st5_0_2_tok = add i32 %col0, 82
  %st5_0_2_ok = icmp slt i32 %st5_0_2_tok, %n
  br i1 %st5_0_2_ok, label %st5_0_2_st, label %st5_0_2_sk
st5_0_2_st:
  %st5_0_2_tok64 = zext i32 %st5_0_2_tok to i64
  %st5_0_2_row = mul i64 %st5_0_2_tok64, %m64
  %st5_0_2_idx = add i64 %st5_0_2_row, %ch64_s
  %st5_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_2_idx
  %st5_0_2_v = extractelement <8 x float> %f5_v0_7, i32 2
  store float %st5_0_2_v, ptr addrspace(1) %st5_0_2_p, align 4
  br label %st5_0_2_sk
st5_0_2_sk:
  %st5_0_3_tok = add i32 %col0, 83
  %st5_0_3_ok = icmp slt i32 %st5_0_3_tok, %n
  br i1 %st5_0_3_ok, label %st5_0_3_st, label %st5_0_3_sk
st5_0_3_st:
  %st5_0_3_tok64 = zext i32 %st5_0_3_tok to i64
  %st5_0_3_row = mul i64 %st5_0_3_tok64, %m64
  %st5_0_3_idx = add i64 %st5_0_3_row, %ch64_s
  %st5_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_3_idx
  %st5_0_3_v = extractelement <8 x float> %f5_v0_7, i32 3
  store float %st5_0_3_v, ptr addrspace(1) %st5_0_3_p, align 4
  br label %st5_0_3_sk
st5_0_3_sk:
  %st5_0_4_tok = add i32 %col0, 84
  %st5_0_4_ok = icmp slt i32 %st5_0_4_tok, %n
  br i1 %st5_0_4_ok, label %st5_0_4_st, label %st5_0_4_sk
st5_0_4_st:
  %st5_0_4_tok64 = zext i32 %st5_0_4_tok to i64
  %st5_0_4_row = mul i64 %st5_0_4_tok64, %m64
  %st5_0_4_idx = add i64 %st5_0_4_row, %ch64_s
  %st5_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_4_idx
  %st5_0_4_v = extractelement <8 x float> %f5_v0_7, i32 4
  store float %st5_0_4_v, ptr addrspace(1) %st5_0_4_p, align 4
  br label %st5_0_4_sk
st5_0_4_sk:
  %st5_0_5_tok = add i32 %col0, 85
  %st5_0_5_ok = icmp slt i32 %st5_0_5_tok, %n
  br i1 %st5_0_5_ok, label %st5_0_5_st, label %st5_0_5_sk
st5_0_5_st:
  %st5_0_5_tok64 = zext i32 %st5_0_5_tok to i64
  %st5_0_5_row = mul i64 %st5_0_5_tok64, %m64
  %st5_0_5_idx = add i64 %st5_0_5_row, %ch64_s
  %st5_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_5_idx
  %st5_0_5_v = extractelement <8 x float> %f5_v0_7, i32 5
  store float %st5_0_5_v, ptr addrspace(1) %st5_0_5_p, align 4
  br label %st5_0_5_sk
st5_0_5_sk:
  %st5_0_6_tok = add i32 %col0, 86
  %st5_0_6_ok = icmp slt i32 %st5_0_6_tok, %n
  br i1 %st5_0_6_ok, label %st5_0_6_st, label %st5_0_6_sk
st5_0_6_st:
  %st5_0_6_tok64 = zext i32 %st5_0_6_tok to i64
  %st5_0_6_row = mul i64 %st5_0_6_tok64, %m64
  %st5_0_6_idx = add i64 %st5_0_6_row, %ch64_s
  %st5_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_6_idx
  %st5_0_6_v = extractelement <8 x float> %f5_v0_7, i32 6
  store float %st5_0_6_v, ptr addrspace(1) %st5_0_6_p, align 4
  br label %st5_0_6_sk
st5_0_6_sk:
  %st5_0_7_tok = add i32 %col0, 87
  %st5_0_7_ok = icmp slt i32 %st5_0_7_tok, %n
  br i1 %st5_0_7_ok, label %st5_0_7_st, label %st5_0_7_sk
st5_0_7_st:
  %st5_0_7_tok64 = zext i32 %st5_0_7_tok to i64
  %st5_0_7_row = mul i64 %st5_0_7_tok64, %m64
  %st5_0_7_idx = add i64 %st5_0_7_row, %ch64_s
  %st5_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_0_7_idx
  %st5_0_7_v = extractelement <8 x float> %f5_v0_7, i32 7
  store float %st5_0_7_v, ptr addrspace(1) %st5_0_7_p, align 4
  br label %st5_0_7_sk
st5_0_7_sk:
  %st5_1_0_tok = add i32 %col0, 88
  %st5_1_0_ok = icmp slt i32 %st5_1_0_tok, %n
  br i1 %st5_1_0_ok, label %st5_1_0_st, label %st5_1_0_sk
st5_1_0_st:
  %st5_1_0_tok64 = zext i32 %st5_1_0_tok to i64
  %st5_1_0_row = mul i64 %st5_1_0_tok64, %m64
  %st5_1_0_idx = add i64 %st5_1_0_row, %ch64_s
  %st5_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_0_idx
  %st5_1_0_v = extractelement <8 x float> %f5_v1_7, i32 0
  store float %st5_1_0_v, ptr addrspace(1) %st5_1_0_p, align 4
  br label %st5_1_0_sk
st5_1_0_sk:
  %st5_1_1_tok = add i32 %col0, 89
  %st5_1_1_ok = icmp slt i32 %st5_1_1_tok, %n
  br i1 %st5_1_1_ok, label %st5_1_1_st, label %st5_1_1_sk
st5_1_1_st:
  %st5_1_1_tok64 = zext i32 %st5_1_1_tok to i64
  %st5_1_1_row = mul i64 %st5_1_1_tok64, %m64
  %st5_1_1_idx = add i64 %st5_1_1_row, %ch64_s
  %st5_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_1_idx
  %st5_1_1_v = extractelement <8 x float> %f5_v1_7, i32 1
  store float %st5_1_1_v, ptr addrspace(1) %st5_1_1_p, align 4
  br label %st5_1_1_sk
st5_1_1_sk:
  %st5_1_2_tok = add i32 %col0, 90
  %st5_1_2_ok = icmp slt i32 %st5_1_2_tok, %n
  br i1 %st5_1_2_ok, label %st5_1_2_st, label %st5_1_2_sk
st5_1_2_st:
  %st5_1_2_tok64 = zext i32 %st5_1_2_tok to i64
  %st5_1_2_row = mul i64 %st5_1_2_tok64, %m64
  %st5_1_2_idx = add i64 %st5_1_2_row, %ch64_s
  %st5_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_2_idx
  %st5_1_2_v = extractelement <8 x float> %f5_v1_7, i32 2
  store float %st5_1_2_v, ptr addrspace(1) %st5_1_2_p, align 4
  br label %st5_1_2_sk
st5_1_2_sk:
  %st5_1_3_tok = add i32 %col0, 91
  %st5_1_3_ok = icmp slt i32 %st5_1_3_tok, %n
  br i1 %st5_1_3_ok, label %st5_1_3_st, label %st5_1_3_sk
st5_1_3_st:
  %st5_1_3_tok64 = zext i32 %st5_1_3_tok to i64
  %st5_1_3_row = mul i64 %st5_1_3_tok64, %m64
  %st5_1_3_idx = add i64 %st5_1_3_row, %ch64_s
  %st5_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_3_idx
  %st5_1_3_v = extractelement <8 x float> %f5_v1_7, i32 3
  store float %st5_1_3_v, ptr addrspace(1) %st5_1_3_p, align 4
  br label %st5_1_3_sk
st5_1_3_sk:
  %st5_1_4_tok = add i32 %col0, 92
  %st5_1_4_ok = icmp slt i32 %st5_1_4_tok, %n
  br i1 %st5_1_4_ok, label %st5_1_4_st, label %st5_1_4_sk
st5_1_4_st:
  %st5_1_4_tok64 = zext i32 %st5_1_4_tok to i64
  %st5_1_4_row = mul i64 %st5_1_4_tok64, %m64
  %st5_1_4_idx = add i64 %st5_1_4_row, %ch64_s
  %st5_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_4_idx
  %st5_1_4_v = extractelement <8 x float> %f5_v1_7, i32 4
  store float %st5_1_4_v, ptr addrspace(1) %st5_1_4_p, align 4
  br label %st5_1_4_sk
st5_1_4_sk:
  %st5_1_5_tok = add i32 %col0, 93
  %st5_1_5_ok = icmp slt i32 %st5_1_5_tok, %n
  br i1 %st5_1_5_ok, label %st5_1_5_st, label %st5_1_5_sk
st5_1_5_st:
  %st5_1_5_tok64 = zext i32 %st5_1_5_tok to i64
  %st5_1_5_row = mul i64 %st5_1_5_tok64, %m64
  %st5_1_5_idx = add i64 %st5_1_5_row, %ch64_s
  %st5_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_5_idx
  %st5_1_5_v = extractelement <8 x float> %f5_v1_7, i32 5
  store float %st5_1_5_v, ptr addrspace(1) %st5_1_5_p, align 4
  br label %st5_1_5_sk
st5_1_5_sk:
  %st5_1_6_tok = add i32 %col0, 94
  %st5_1_6_ok = icmp slt i32 %st5_1_6_tok, %n
  br i1 %st5_1_6_ok, label %st5_1_6_st, label %st5_1_6_sk
st5_1_6_st:
  %st5_1_6_tok64 = zext i32 %st5_1_6_tok to i64
  %st5_1_6_row = mul i64 %st5_1_6_tok64, %m64
  %st5_1_6_idx = add i64 %st5_1_6_row, %ch64_s
  %st5_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_6_idx
  %st5_1_6_v = extractelement <8 x float> %f5_v1_7, i32 6
  store float %st5_1_6_v, ptr addrspace(1) %st5_1_6_p, align 4
  br label %st5_1_6_sk
st5_1_6_sk:
  %st5_1_7_tok = add i32 %col0, 95
  %st5_1_7_ok = icmp slt i32 %st5_1_7_tok, %n
  br i1 %st5_1_7_ok, label %st5_1_7_st, label %st5_1_7_sk
st5_1_7_st:
  %st5_1_7_tok64 = zext i32 %st5_1_7_tok to i64
  %st5_1_7_row = mul i64 %st5_1_7_tok64, %m64
  %st5_1_7_idx = add i64 %st5_1_7_row, %ch64_s
  %st5_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st5_1_7_idx
  %st5_1_7_v = extractelement <8 x float> %f5_v1_7, i32 7
  store float %st5_1_7_v, ptr addrspace(1) %st5_1_7_p, align 4
  br label %st5_1_7_sk
st5_1_7_sk:
  %st6_0_0_tok = add i32 %col0, 96
  %st6_0_0_ok = icmp slt i32 %st6_0_0_tok, %n
  br i1 %st6_0_0_ok, label %st6_0_0_st, label %st6_0_0_sk
st6_0_0_st:
  %st6_0_0_tok64 = zext i32 %st6_0_0_tok to i64
  %st6_0_0_row = mul i64 %st6_0_0_tok64, %m64
  %st6_0_0_idx = add i64 %st6_0_0_row, %ch64_s
  %st6_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_0_idx
  %st6_0_0_v = extractelement <8 x float> %f6_v0_7, i32 0
  store float %st6_0_0_v, ptr addrspace(1) %st6_0_0_p, align 4
  br label %st6_0_0_sk
st6_0_0_sk:
  %st6_0_1_tok = add i32 %col0, 97
  %st6_0_1_ok = icmp slt i32 %st6_0_1_tok, %n
  br i1 %st6_0_1_ok, label %st6_0_1_st, label %st6_0_1_sk
st6_0_1_st:
  %st6_0_1_tok64 = zext i32 %st6_0_1_tok to i64
  %st6_0_1_row = mul i64 %st6_0_1_tok64, %m64
  %st6_0_1_idx = add i64 %st6_0_1_row, %ch64_s
  %st6_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_1_idx
  %st6_0_1_v = extractelement <8 x float> %f6_v0_7, i32 1
  store float %st6_0_1_v, ptr addrspace(1) %st6_0_1_p, align 4
  br label %st6_0_1_sk
st6_0_1_sk:
  %st6_0_2_tok = add i32 %col0, 98
  %st6_0_2_ok = icmp slt i32 %st6_0_2_tok, %n
  br i1 %st6_0_2_ok, label %st6_0_2_st, label %st6_0_2_sk
st6_0_2_st:
  %st6_0_2_tok64 = zext i32 %st6_0_2_tok to i64
  %st6_0_2_row = mul i64 %st6_0_2_tok64, %m64
  %st6_0_2_idx = add i64 %st6_0_2_row, %ch64_s
  %st6_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_2_idx
  %st6_0_2_v = extractelement <8 x float> %f6_v0_7, i32 2
  store float %st6_0_2_v, ptr addrspace(1) %st6_0_2_p, align 4
  br label %st6_0_2_sk
st6_0_2_sk:
  %st6_0_3_tok = add i32 %col0, 99
  %st6_0_3_ok = icmp slt i32 %st6_0_3_tok, %n
  br i1 %st6_0_3_ok, label %st6_0_3_st, label %st6_0_3_sk
st6_0_3_st:
  %st6_0_3_tok64 = zext i32 %st6_0_3_tok to i64
  %st6_0_3_row = mul i64 %st6_0_3_tok64, %m64
  %st6_0_3_idx = add i64 %st6_0_3_row, %ch64_s
  %st6_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_3_idx
  %st6_0_3_v = extractelement <8 x float> %f6_v0_7, i32 3
  store float %st6_0_3_v, ptr addrspace(1) %st6_0_3_p, align 4
  br label %st6_0_3_sk
st6_0_3_sk:
  %st6_0_4_tok = add i32 %col0, 100
  %st6_0_4_ok = icmp slt i32 %st6_0_4_tok, %n
  br i1 %st6_0_4_ok, label %st6_0_4_st, label %st6_0_4_sk
st6_0_4_st:
  %st6_0_4_tok64 = zext i32 %st6_0_4_tok to i64
  %st6_0_4_row = mul i64 %st6_0_4_tok64, %m64
  %st6_0_4_idx = add i64 %st6_0_4_row, %ch64_s
  %st6_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_4_idx
  %st6_0_4_v = extractelement <8 x float> %f6_v0_7, i32 4
  store float %st6_0_4_v, ptr addrspace(1) %st6_0_4_p, align 4
  br label %st6_0_4_sk
st6_0_4_sk:
  %st6_0_5_tok = add i32 %col0, 101
  %st6_0_5_ok = icmp slt i32 %st6_0_5_tok, %n
  br i1 %st6_0_5_ok, label %st6_0_5_st, label %st6_0_5_sk
st6_0_5_st:
  %st6_0_5_tok64 = zext i32 %st6_0_5_tok to i64
  %st6_0_5_row = mul i64 %st6_0_5_tok64, %m64
  %st6_0_5_idx = add i64 %st6_0_5_row, %ch64_s
  %st6_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_5_idx
  %st6_0_5_v = extractelement <8 x float> %f6_v0_7, i32 5
  store float %st6_0_5_v, ptr addrspace(1) %st6_0_5_p, align 4
  br label %st6_0_5_sk
st6_0_5_sk:
  %st6_0_6_tok = add i32 %col0, 102
  %st6_0_6_ok = icmp slt i32 %st6_0_6_tok, %n
  br i1 %st6_0_6_ok, label %st6_0_6_st, label %st6_0_6_sk
st6_0_6_st:
  %st6_0_6_tok64 = zext i32 %st6_0_6_tok to i64
  %st6_0_6_row = mul i64 %st6_0_6_tok64, %m64
  %st6_0_6_idx = add i64 %st6_0_6_row, %ch64_s
  %st6_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_6_idx
  %st6_0_6_v = extractelement <8 x float> %f6_v0_7, i32 6
  store float %st6_0_6_v, ptr addrspace(1) %st6_0_6_p, align 4
  br label %st6_0_6_sk
st6_0_6_sk:
  %st6_0_7_tok = add i32 %col0, 103
  %st6_0_7_ok = icmp slt i32 %st6_0_7_tok, %n
  br i1 %st6_0_7_ok, label %st6_0_7_st, label %st6_0_7_sk
st6_0_7_st:
  %st6_0_7_tok64 = zext i32 %st6_0_7_tok to i64
  %st6_0_7_row = mul i64 %st6_0_7_tok64, %m64
  %st6_0_7_idx = add i64 %st6_0_7_row, %ch64_s
  %st6_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_0_7_idx
  %st6_0_7_v = extractelement <8 x float> %f6_v0_7, i32 7
  store float %st6_0_7_v, ptr addrspace(1) %st6_0_7_p, align 4
  br label %st6_0_7_sk
st6_0_7_sk:
  %st6_1_0_tok = add i32 %col0, 104
  %st6_1_0_ok = icmp slt i32 %st6_1_0_tok, %n
  br i1 %st6_1_0_ok, label %st6_1_0_st, label %st6_1_0_sk
st6_1_0_st:
  %st6_1_0_tok64 = zext i32 %st6_1_0_tok to i64
  %st6_1_0_row = mul i64 %st6_1_0_tok64, %m64
  %st6_1_0_idx = add i64 %st6_1_0_row, %ch64_s
  %st6_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_0_idx
  %st6_1_0_v = extractelement <8 x float> %f6_v1_7, i32 0
  store float %st6_1_0_v, ptr addrspace(1) %st6_1_0_p, align 4
  br label %st6_1_0_sk
st6_1_0_sk:
  %st6_1_1_tok = add i32 %col0, 105
  %st6_1_1_ok = icmp slt i32 %st6_1_1_tok, %n
  br i1 %st6_1_1_ok, label %st6_1_1_st, label %st6_1_1_sk
st6_1_1_st:
  %st6_1_1_tok64 = zext i32 %st6_1_1_tok to i64
  %st6_1_1_row = mul i64 %st6_1_1_tok64, %m64
  %st6_1_1_idx = add i64 %st6_1_1_row, %ch64_s
  %st6_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_1_idx
  %st6_1_1_v = extractelement <8 x float> %f6_v1_7, i32 1
  store float %st6_1_1_v, ptr addrspace(1) %st6_1_1_p, align 4
  br label %st6_1_1_sk
st6_1_1_sk:
  %st6_1_2_tok = add i32 %col0, 106
  %st6_1_2_ok = icmp slt i32 %st6_1_2_tok, %n
  br i1 %st6_1_2_ok, label %st6_1_2_st, label %st6_1_2_sk
st6_1_2_st:
  %st6_1_2_tok64 = zext i32 %st6_1_2_tok to i64
  %st6_1_2_row = mul i64 %st6_1_2_tok64, %m64
  %st6_1_2_idx = add i64 %st6_1_2_row, %ch64_s
  %st6_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_2_idx
  %st6_1_2_v = extractelement <8 x float> %f6_v1_7, i32 2
  store float %st6_1_2_v, ptr addrspace(1) %st6_1_2_p, align 4
  br label %st6_1_2_sk
st6_1_2_sk:
  %st6_1_3_tok = add i32 %col0, 107
  %st6_1_3_ok = icmp slt i32 %st6_1_3_tok, %n
  br i1 %st6_1_3_ok, label %st6_1_3_st, label %st6_1_3_sk
st6_1_3_st:
  %st6_1_3_tok64 = zext i32 %st6_1_3_tok to i64
  %st6_1_3_row = mul i64 %st6_1_3_tok64, %m64
  %st6_1_3_idx = add i64 %st6_1_3_row, %ch64_s
  %st6_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_3_idx
  %st6_1_3_v = extractelement <8 x float> %f6_v1_7, i32 3
  store float %st6_1_3_v, ptr addrspace(1) %st6_1_3_p, align 4
  br label %st6_1_3_sk
st6_1_3_sk:
  %st6_1_4_tok = add i32 %col0, 108
  %st6_1_4_ok = icmp slt i32 %st6_1_4_tok, %n
  br i1 %st6_1_4_ok, label %st6_1_4_st, label %st6_1_4_sk
st6_1_4_st:
  %st6_1_4_tok64 = zext i32 %st6_1_4_tok to i64
  %st6_1_4_row = mul i64 %st6_1_4_tok64, %m64
  %st6_1_4_idx = add i64 %st6_1_4_row, %ch64_s
  %st6_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_4_idx
  %st6_1_4_v = extractelement <8 x float> %f6_v1_7, i32 4
  store float %st6_1_4_v, ptr addrspace(1) %st6_1_4_p, align 4
  br label %st6_1_4_sk
st6_1_4_sk:
  %st6_1_5_tok = add i32 %col0, 109
  %st6_1_5_ok = icmp slt i32 %st6_1_5_tok, %n
  br i1 %st6_1_5_ok, label %st6_1_5_st, label %st6_1_5_sk
st6_1_5_st:
  %st6_1_5_tok64 = zext i32 %st6_1_5_tok to i64
  %st6_1_5_row = mul i64 %st6_1_5_tok64, %m64
  %st6_1_5_idx = add i64 %st6_1_5_row, %ch64_s
  %st6_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_5_idx
  %st6_1_5_v = extractelement <8 x float> %f6_v1_7, i32 5
  store float %st6_1_5_v, ptr addrspace(1) %st6_1_5_p, align 4
  br label %st6_1_5_sk
st6_1_5_sk:
  %st6_1_6_tok = add i32 %col0, 110
  %st6_1_6_ok = icmp slt i32 %st6_1_6_tok, %n
  br i1 %st6_1_6_ok, label %st6_1_6_st, label %st6_1_6_sk
st6_1_6_st:
  %st6_1_6_tok64 = zext i32 %st6_1_6_tok to i64
  %st6_1_6_row = mul i64 %st6_1_6_tok64, %m64
  %st6_1_6_idx = add i64 %st6_1_6_row, %ch64_s
  %st6_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_6_idx
  %st6_1_6_v = extractelement <8 x float> %f6_v1_7, i32 6
  store float %st6_1_6_v, ptr addrspace(1) %st6_1_6_p, align 4
  br label %st6_1_6_sk
st6_1_6_sk:
  %st6_1_7_tok = add i32 %col0, 111
  %st6_1_7_ok = icmp slt i32 %st6_1_7_tok, %n
  br i1 %st6_1_7_ok, label %st6_1_7_st, label %st6_1_7_sk
st6_1_7_st:
  %st6_1_7_tok64 = zext i32 %st6_1_7_tok to i64
  %st6_1_7_row = mul i64 %st6_1_7_tok64, %m64
  %st6_1_7_idx = add i64 %st6_1_7_row, %ch64_s
  %st6_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st6_1_7_idx
  %st6_1_7_v = extractelement <8 x float> %f6_v1_7, i32 7
  store float %st6_1_7_v, ptr addrspace(1) %st6_1_7_p, align 4
  br label %st6_1_7_sk
st6_1_7_sk:
  %st7_0_0_tok = add i32 %col0, 112
  %st7_0_0_ok = icmp slt i32 %st7_0_0_tok, %n
  br i1 %st7_0_0_ok, label %st7_0_0_st, label %st7_0_0_sk
st7_0_0_st:
  %st7_0_0_tok64 = zext i32 %st7_0_0_tok to i64
  %st7_0_0_row = mul i64 %st7_0_0_tok64, %m64
  %st7_0_0_idx = add i64 %st7_0_0_row, %ch64_s
  %st7_0_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_0_idx
  %st7_0_0_v = extractelement <8 x float> %f7_v0_7, i32 0
  store float %st7_0_0_v, ptr addrspace(1) %st7_0_0_p, align 4
  br label %st7_0_0_sk
st7_0_0_sk:
  %st7_0_1_tok = add i32 %col0, 113
  %st7_0_1_ok = icmp slt i32 %st7_0_1_tok, %n
  br i1 %st7_0_1_ok, label %st7_0_1_st, label %st7_0_1_sk
st7_0_1_st:
  %st7_0_1_tok64 = zext i32 %st7_0_1_tok to i64
  %st7_0_1_row = mul i64 %st7_0_1_tok64, %m64
  %st7_0_1_idx = add i64 %st7_0_1_row, %ch64_s
  %st7_0_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_1_idx
  %st7_0_1_v = extractelement <8 x float> %f7_v0_7, i32 1
  store float %st7_0_1_v, ptr addrspace(1) %st7_0_1_p, align 4
  br label %st7_0_1_sk
st7_0_1_sk:
  %st7_0_2_tok = add i32 %col0, 114
  %st7_0_2_ok = icmp slt i32 %st7_0_2_tok, %n
  br i1 %st7_0_2_ok, label %st7_0_2_st, label %st7_0_2_sk
st7_0_2_st:
  %st7_0_2_tok64 = zext i32 %st7_0_2_tok to i64
  %st7_0_2_row = mul i64 %st7_0_2_tok64, %m64
  %st7_0_2_idx = add i64 %st7_0_2_row, %ch64_s
  %st7_0_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_2_idx
  %st7_0_2_v = extractelement <8 x float> %f7_v0_7, i32 2
  store float %st7_0_2_v, ptr addrspace(1) %st7_0_2_p, align 4
  br label %st7_0_2_sk
st7_0_2_sk:
  %st7_0_3_tok = add i32 %col0, 115
  %st7_0_3_ok = icmp slt i32 %st7_0_3_tok, %n
  br i1 %st7_0_3_ok, label %st7_0_3_st, label %st7_0_3_sk
st7_0_3_st:
  %st7_0_3_tok64 = zext i32 %st7_0_3_tok to i64
  %st7_0_3_row = mul i64 %st7_0_3_tok64, %m64
  %st7_0_3_idx = add i64 %st7_0_3_row, %ch64_s
  %st7_0_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_3_idx
  %st7_0_3_v = extractelement <8 x float> %f7_v0_7, i32 3
  store float %st7_0_3_v, ptr addrspace(1) %st7_0_3_p, align 4
  br label %st7_0_3_sk
st7_0_3_sk:
  %st7_0_4_tok = add i32 %col0, 116
  %st7_0_4_ok = icmp slt i32 %st7_0_4_tok, %n
  br i1 %st7_0_4_ok, label %st7_0_4_st, label %st7_0_4_sk
st7_0_4_st:
  %st7_0_4_tok64 = zext i32 %st7_0_4_tok to i64
  %st7_0_4_row = mul i64 %st7_0_4_tok64, %m64
  %st7_0_4_idx = add i64 %st7_0_4_row, %ch64_s
  %st7_0_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_4_idx
  %st7_0_4_v = extractelement <8 x float> %f7_v0_7, i32 4
  store float %st7_0_4_v, ptr addrspace(1) %st7_0_4_p, align 4
  br label %st7_0_4_sk
st7_0_4_sk:
  %st7_0_5_tok = add i32 %col0, 117
  %st7_0_5_ok = icmp slt i32 %st7_0_5_tok, %n
  br i1 %st7_0_5_ok, label %st7_0_5_st, label %st7_0_5_sk
st7_0_5_st:
  %st7_0_5_tok64 = zext i32 %st7_0_5_tok to i64
  %st7_0_5_row = mul i64 %st7_0_5_tok64, %m64
  %st7_0_5_idx = add i64 %st7_0_5_row, %ch64_s
  %st7_0_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_5_idx
  %st7_0_5_v = extractelement <8 x float> %f7_v0_7, i32 5
  store float %st7_0_5_v, ptr addrspace(1) %st7_0_5_p, align 4
  br label %st7_0_5_sk
st7_0_5_sk:
  %st7_0_6_tok = add i32 %col0, 118
  %st7_0_6_ok = icmp slt i32 %st7_0_6_tok, %n
  br i1 %st7_0_6_ok, label %st7_0_6_st, label %st7_0_6_sk
st7_0_6_st:
  %st7_0_6_tok64 = zext i32 %st7_0_6_tok to i64
  %st7_0_6_row = mul i64 %st7_0_6_tok64, %m64
  %st7_0_6_idx = add i64 %st7_0_6_row, %ch64_s
  %st7_0_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_6_idx
  %st7_0_6_v = extractelement <8 x float> %f7_v0_7, i32 6
  store float %st7_0_6_v, ptr addrspace(1) %st7_0_6_p, align 4
  br label %st7_0_6_sk
st7_0_6_sk:
  %st7_0_7_tok = add i32 %col0, 119
  %st7_0_7_ok = icmp slt i32 %st7_0_7_tok, %n
  br i1 %st7_0_7_ok, label %st7_0_7_st, label %st7_0_7_sk
st7_0_7_st:
  %st7_0_7_tok64 = zext i32 %st7_0_7_tok to i64
  %st7_0_7_row = mul i64 %st7_0_7_tok64, %m64
  %st7_0_7_idx = add i64 %st7_0_7_row, %ch64_s
  %st7_0_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_0_7_idx
  %st7_0_7_v = extractelement <8 x float> %f7_v0_7, i32 7
  store float %st7_0_7_v, ptr addrspace(1) %st7_0_7_p, align 4
  br label %st7_0_7_sk
st7_0_7_sk:
  %st7_1_0_tok = add i32 %col0, 120
  %st7_1_0_ok = icmp slt i32 %st7_1_0_tok, %n
  br i1 %st7_1_0_ok, label %st7_1_0_st, label %st7_1_0_sk
st7_1_0_st:
  %st7_1_0_tok64 = zext i32 %st7_1_0_tok to i64
  %st7_1_0_row = mul i64 %st7_1_0_tok64, %m64
  %st7_1_0_idx = add i64 %st7_1_0_row, %ch64_s
  %st7_1_0_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_0_idx
  %st7_1_0_v = extractelement <8 x float> %f7_v1_7, i32 0
  store float %st7_1_0_v, ptr addrspace(1) %st7_1_0_p, align 4
  br label %st7_1_0_sk
st7_1_0_sk:
  %st7_1_1_tok = add i32 %col0, 121
  %st7_1_1_ok = icmp slt i32 %st7_1_1_tok, %n
  br i1 %st7_1_1_ok, label %st7_1_1_st, label %st7_1_1_sk
st7_1_1_st:
  %st7_1_1_tok64 = zext i32 %st7_1_1_tok to i64
  %st7_1_1_row = mul i64 %st7_1_1_tok64, %m64
  %st7_1_1_idx = add i64 %st7_1_1_row, %ch64_s
  %st7_1_1_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_1_idx
  %st7_1_1_v = extractelement <8 x float> %f7_v1_7, i32 1
  store float %st7_1_1_v, ptr addrspace(1) %st7_1_1_p, align 4
  br label %st7_1_1_sk
st7_1_1_sk:
  %st7_1_2_tok = add i32 %col0, 122
  %st7_1_2_ok = icmp slt i32 %st7_1_2_tok, %n
  br i1 %st7_1_2_ok, label %st7_1_2_st, label %st7_1_2_sk
st7_1_2_st:
  %st7_1_2_tok64 = zext i32 %st7_1_2_tok to i64
  %st7_1_2_row = mul i64 %st7_1_2_tok64, %m64
  %st7_1_2_idx = add i64 %st7_1_2_row, %ch64_s
  %st7_1_2_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_2_idx
  %st7_1_2_v = extractelement <8 x float> %f7_v1_7, i32 2
  store float %st7_1_2_v, ptr addrspace(1) %st7_1_2_p, align 4
  br label %st7_1_2_sk
st7_1_2_sk:
  %st7_1_3_tok = add i32 %col0, 123
  %st7_1_3_ok = icmp slt i32 %st7_1_3_tok, %n
  br i1 %st7_1_3_ok, label %st7_1_3_st, label %st7_1_3_sk
st7_1_3_st:
  %st7_1_3_tok64 = zext i32 %st7_1_3_tok to i64
  %st7_1_3_row = mul i64 %st7_1_3_tok64, %m64
  %st7_1_3_idx = add i64 %st7_1_3_row, %ch64_s
  %st7_1_3_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_3_idx
  %st7_1_3_v = extractelement <8 x float> %f7_v1_7, i32 3
  store float %st7_1_3_v, ptr addrspace(1) %st7_1_3_p, align 4
  br label %st7_1_3_sk
st7_1_3_sk:
  %st7_1_4_tok = add i32 %col0, 124
  %st7_1_4_ok = icmp slt i32 %st7_1_4_tok, %n
  br i1 %st7_1_4_ok, label %st7_1_4_st, label %st7_1_4_sk
st7_1_4_st:
  %st7_1_4_tok64 = zext i32 %st7_1_4_tok to i64
  %st7_1_4_row = mul i64 %st7_1_4_tok64, %m64
  %st7_1_4_idx = add i64 %st7_1_4_row, %ch64_s
  %st7_1_4_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_4_idx
  %st7_1_4_v = extractelement <8 x float> %f7_v1_7, i32 4
  store float %st7_1_4_v, ptr addrspace(1) %st7_1_4_p, align 4
  br label %st7_1_4_sk
st7_1_4_sk:
  %st7_1_5_tok = add i32 %col0, 125
  %st7_1_5_ok = icmp slt i32 %st7_1_5_tok, %n
  br i1 %st7_1_5_ok, label %st7_1_5_st, label %st7_1_5_sk
st7_1_5_st:
  %st7_1_5_tok64 = zext i32 %st7_1_5_tok to i64
  %st7_1_5_row = mul i64 %st7_1_5_tok64, %m64
  %st7_1_5_idx = add i64 %st7_1_5_row, %ch64_s
  %st7_1_5_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_5_idx
  %st7_1_5_v = extractelement <8 x float> %f7_v1_7, i32 5
  store float %st7_1_5_v, ptr addrspace(1) %st7_1_5_p, align 4
  br label %st7_1_5_sk
st7_1_5_sk:
  %st7_1_6_tok = add i32 %col0, 126
  %st7_1_6_ok = icmp slt i32 %st7_1_6_tok, %n
  br i1 %st7_1_6_ok, label %st7_1_6_st, label %st7_1_6_sk
st7_1_6_st:
  %st7_1_6_tok64 = zext i32 %st7_1_6_tok to i64
  %st7_1_6_row = mul i64 %st7_1_6_tok64, %m64
  %st7_1_6_idx = add i64 %st7_1_6_row, %ch64_s
  %st7_1_6_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_6_idx
  %st7_1_6_v = extractelement <8 x float> %f7_v1_7, i32 6
  store float %st7_1_6_v, ptr addrspace(1) %st7_1_6_p, align 4
  br label %st7_1_6_sk
st7_1_6_sk:
  %st7_1_7_tok = add i32 %col0, 127
  %st7_1_7_ok = icmp slt i32 %st7_1_7_tok, %n
  br i1 %st7_1_7_ok, label %st7_1_7_st, label %st7_1_7_sk
st7_1_7_st:
  %st7_1_7_tok64 = zext i32 %st7_1_7_tok to i64
  %st7_1_7_row = mul i64 %st7_1_7_tok64, %m64
  %st7_1_7_idx = add i64 %st7_1_7_row, %ch64_s
  %st7_1_7_p = getelementptr float, ptr addrspace(1) %yl, i64 %st7_1_7_idx
  %st7_1_7_v = extractelement <8 x float> %f7_v1_7, i32 7
  store float %st7_1_7_v, ptr addrspace(1) %st7_1_7_p, align 4
  br label %st7_1_7_sk
st7_1_7_sk:
  br label %epi_done
epi_done:
  ret void
}
