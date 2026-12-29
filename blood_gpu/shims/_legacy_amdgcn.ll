source_filename = "blood"
target datalayout = "__DATALAYOUT__"
target triple = "amdgcn-amd-amdhsa"

; ---- emitted by the Blood compiler (allocas moved to addrspace 5) ----
__BODIES__
__ATTRS__
declare void @llvm.assume(i1)

; ---- Blood runtime stub: a failed bounds check traps the wave ----
declare void @llvm.trap()
define hidden void @__blood_trap_bounds(ptr %site, i64 %i, i64 %len) cold noinline noreturn nounwind {
  call void @llvm.trap()
  unreachable
}

; ---- hand-written launch shims ----
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
define amdgpu_kernel void @saxpy_kernel(ptr addrspace(1) %x, ptr addrspace(1) %y, float %a, i32 %n) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = mul i32 %bid, 256
  %i = add i32 %b, %tid
  %ok = icmp ult i32 %i, %n
  br i1 %ok, label %body, label %done
body:
  %px = getelementptr float, ptr addrspace(1) %x, i32 %i
  %py = getelementptr float, ptr addrspace(1) %y, i32 %i
  %vx = load float, ptr addrspace(1) %px
  %vy = load float, ptr addrspace(1) %py
  %r = call fastcc float @"__SNAME__"(float %a, float %vx, float %vy)
  store float %r, ptr addrspace(1) %py
  br label %done
done:
  ret void
}
define amdgpu_kernel void @dot_rows_kernel(ptr addrspace(1) %x, ptr addrspace(1) %y, ptr addrspace(1) %out, i64 %len, i32 %rows) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = mul i32 %bid, 256
  %r = add i32 %b, %tid
  %ok = icmp ult i32 %r, %rows
  br i1 %ok, label %body, label %done
body:
  %r64 = zext i32 %r to i64
  %off = mul i64 %r64, %len
  %gx = getelementptr float, ptr addrspace(1) %x, i64 %off
  %gy = getelementptr float, ptr addrspace(1) %y, i64 %off
  %fx = addrspacecast ptr addrspace(1) %gx to ptr
  %fy = addrspacecast ptr addrspace(1) %gy to ptr
  %d = call fastcc float @"__DNAME__"(ptr %fx, i64 %len, ptr %fy, i64 %len)
  %po = getelementptr float, ptr addrspace(1) %out, i32 %r
  store float %d, ptr addrspace(1) %po
  br label %done
done:
  ret void
}
