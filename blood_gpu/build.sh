#!/usr/bin/env bash
# Compile Blood functions (kern/kern.blood) into GPU kernels, GPU-free:
#   OUT/saxpy_blood.spv   Vulkan compute SPIR-V (LLVM 22 SPIR-V backend)
#   OUT/blood.hsaco       gfx1151 code object (ROCm LLVM 22 amdgcn backend)
# usage: blood_gpu/build.sh OUT_DIR   env: BLOOD_GPU_JOBS (default: nproc)
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "usage: blood_gpu/build.sh OUT_DIR" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1"); mkdir -p "$out"
# Resolve all Nix tools in one call (outputs print in argument order).
mapfile -t nix_outs < <(nix build --no-link --print-out-paths \
  "nixpkgs#llvmPackages_22.llvm^out" \
  "nixpkgs#spirv-tools^out" \
  "nixpkgs#rocmPackages.rocm-toolchain^out" \
  "nixpkgs#llvmPackages_22.llvm^dev" \
  "nixpkgs#llvmPackages_22.llvm^lib")
if [ "${#nix_outs[@]}" -ne 5 ]; then
  echo "expected 5 Nix outputs, got ${#nix_outs[@]}" >&2; exit 1
fi
LLVM22=${nix_outs[0]}/bin
SPIRV_TOOLS=${nix_outs[1]}/bin
ROCM=${BLOOD_GPU_ROCM:-${nix_outs[2]}/bin}
if [ ! -x "$ROCM/clang" ] || [ ! -x "$ROCM/clang++" ]; then
  echo "error: ROCm clang toolchain not found under $ROCM" >&2; exit 1
fi
for tool in "$LLVM22/llc" "$LLVM22/llvm-link" "$LLVM22/opt" "$SPIRV_TOOLS/spirv-val" \
  "$SPIRV_TOOLS/spirv-dis" "$SPIRV_TOOLS/spirv-as"; do
  if [ ! -x "$tool" ]; then
    echo "error: required tool not executable: $tool" >&2; exit 1
  fi
done
LLVM22_DEV=${nix_outs[3]}
LLVM22_LIB=${nix_outs[4]}
export PATH="$HOME/.blood/bin:$SPIRV_TOOLS:$PATH" BLOOD_CC=$ROCM/clang
work=$(mktemp -d -t blood-gpu.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
RETARGET="$work/retarget_llvm"
"$ROCM/clang++" -std=c++17 -O0 -I"$LLVM22_DEV/include" "$here/retarget_llvm.cpp" \
  -L"$LLVM22_LIB/lib" -lLLVM-22 -Wl,-rpath,"$LLVM22_LIB/lib" -o "$RETARGET"
cp "$here/kern/package.blood" "$here/kern/kern.blood" "$work/"
(cd "$work" && blood check >/dev/null && blood build kern.main --release --emit ir -o ir >/dev/null)
shard=$(grep -l 'kern_kern\.k_saxpy\$' "$work"/ir/*.ll 2>/dev/null | sed -n '1p' || true)
if [ -z "$shard" ]; then
  echo "error: k_saxpy IR not found in $work/ir" >&2; exit 1
fi
# Vulkan
# Keep llc -O2: llc -O3 produced byte-identical SPIR-V for coop kernels, and
# opt -O3 before llc crashes LLVM 22's SPIR-V backend on them. opt -O3 on the
# simd/escape probes changed code size and timing without a clear win.
# Cooperative Blood kernels: thread ids, workgroup memory, barriers, wave reduce (GpuDev service).
# Linked all-shards module -> reachable-callee closure (rejects host runtime) -> opt always-inline
# -> __vein_gpu_* device ops lowered to LLVM SPIR-V intrinsics.
"$LLVM22/llvm-link" "$work"/ir/*.ll -S -o "$work/all.ll"
# Kernel list and target split live in kernels.manifest. WMMA kernels are
# native gfx1151/decode only (LLVM 22 SPIR-V has no coop-matrix intrinsic).
COOP_KERNELS=(); WMMA_KERNELS=(); COOP_NAMES=()
while read -r kind name; do
  [[ -z "${kind:-}" || "$kind" == \#* ]] && continue
  outname=${name#k_}
  case "$kind" in
    coop) COOP_KERNELS+=("$name:$outname"); COOP_NAMES+=("$name") ;;
    wmma) WMMA_KERNELS+=("$name:$outname") ;;
    *) echo "unknown kernel kind '$kind' in kernels.manifest" >&2; exit 1 ;;
  esac
done < "$here/kernels.manifest"
if [ "${#COOP_KERNELS[@]}" -eq 0 ] || [ "${#WMMA_KERNELS[@]}" -eq 0 ]; then
  echo "kernels.manifest has no coop or wmma entries" >&2; exit 1
fi

# AMD gfx1151 datalayout (needed by the AMDGPU jobs below).
echo 'void f(void){}' > "$work/e.c"
"$ROCM/clang" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib -S -emit-llvm "$work/e.c" -o "$work/e.ll"
dl=$(sed -n 's/^target datalayout = "\(.*\)"/\1/p' "$work/e.ll")

# Blood simd<f32, 8> SSA shared by the simd/escape/q8 probes below.
# inline Blood's std.simd helpers (inlinehint -> alwaysinline), then SSA over <8 x float>
rms=$(grep -m1 -oE 'blood\$kern_kern\.k_rms8\$[0-9a-f]+' "$work/all.ll")
amax=$(grep -m1 -oE 'blood\$kern_kern\.k_absmax8\$[0-9a-f]+' "$work/all.ll")
esc=$(grep -m1 -oE 'blood\$kern_kern\.k_escape8\$[0-9a-f]+' "$work/all.ll")
q8=$(grep -m1 -oE 'blood\$kern_kern\.k_q8\$[0-9a-f]+' "$work/all.ll")
q8s=$(grep -m1 -oE 'blood\$kern_kern\.k_q8_scale\$[0-9a-f]+' "$work/all.ll")
"$LLVM22/llvm-extract" --recursive --func="$rms" --func="$amax" --func="$esc" --func="$q8" --func="$q8s" "$work/all.ll" -S -o "$work/simd.ll"
sed -i -E 's/^(attributes #[0-9]+ = \{ )inlinehint/\1alwaysinline/' "$work/simd.ll"
# slp-vectorizer re-vectorises std's lane-by-lane helpers (abs, to_i32,
# to_f32), which would otherwise each cost 8 cross-lane reads after lowering
"$LLVM22/opt" -passes='always-inline,function(sroa,early-cse,instcombine,slp-vectorizer,instcombine,simplifycfg,dce)' "$work/simd.ll" -S -o "$work/simd.ssa.ll"

jobs=${BLOOD_GPU_JOBS:-$(nproc 2>/dev/null || echo 4)}
if ! [[ "$jobs" =~ ^[0-9]+$ ]] || [ "$jobs" -lt 1 ]; then
  echo "invalid BLOOD_GPU_JOBS='$jobs'" >&2; exit 1
fi
job_pids=()
job_fail=0
wait_pid() {
  if ! wait "$1"; then
    job_fail=1
  fi
}
queue_job() {
  local pid
  while [ "${#job_pids[@]}" -ge "$jobs" ]; do
    pid=${job_pids[0]}
    job_pids=("${job_pids[@]:1}")
    wait_pid "$pid"
    if [ "$job_fail" -ne 0 ]; then break; fi
  done
  if [ "$job_fail" -ne 0 ]; then
    for pid in "${job_pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
    echo "error: a GPU kernel build job failed" >&2
    exit 1
  fi
  "$@" &
  job_pids+=("$!")
}
wait_jobs() {
  local pid
  for pid in "${job_pids[@]}"; do
    wait_pid "$pid"
  done
  job_pids=()
  if [ "$job_fail" -ne 0 ]; then
    echo "error: a GPU kernel build job failed" >&2
    exit 1
  fi
}

build_saxpy_vk() {
  "$RETARGET" vulkan "$shard" "$here/shims" "$out/saxpy_vk.ll"
  "$LLVM22/llc" -O2 -filetype=obj "$out/saxpy_vk.ll" -o "$out/saxpy_blood.spv"
  spirv-val --target-env vulkan1.3 "$out/saxpy_blood.spv"
}

build_coop_vk() {
  local kname=$1 outname=$2
  "$RETARGET" vulkan-kernel "$work/all.ll" "$kname" "$here/shims" "$out/${outname}_vk.ll"
  "$LLVM22/llc" -O2 -filetype=obj "$out/${outname}_vk.ll" -o "$out/${outname}.raw.spv"
  spirv-dis "$out/${outname}.raw.spv" -o "$out/${outname}.raw.spvasm"
  python3 -I "$here/exact_spv.py" "$out/${outname}.raw.spvasm" "$out/${outname}.spvasm"
  spirv-as --target-env vulkan1.3 "$out/${outname}.spvasm" -o "$out/${outname}.spv"
  spirv-val --target-env vulkan1.3 "$out/${outname}.spv"
}

build_amd_kernel() {
  local kname=$1 outname=$2
  "$RETARGET" amdgcn-kernel "$work/all.ll" "$kname" "$dl" "$here/shims" "$out/${outname}_amd.ll"
  "$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/${outname}_amd.ll" -o "$out/${outname}_amd.bc"
  "$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/${outname}_amd.bc" -o "$out/${outname}.o"
  "$ROCM/ld.lld" -shared "$out/${outname}.o" -o "$out/${outname}.hsaco"
  "$ROCM/llvm-objdump" -d --mcpu=gfx1151 "$out/${outname}.hsaco" > "$out/${outname}.gfx1151.s"
}

build_launchers() {
  # Generate typed Blood Vulkan launchers directly from kernel IR and verify repo copy stays in sync
  "$RETARGET" emit-launchers "$work/all.ll" "$out/blood_kernels_gen.blood" "${COOP_NAMES[@]}"
}

build_blood_amd() {
  "$RETARGET" amdgcn "$shard" "$dl" "$here/shims" "$out/blood_amdgcn.ll"
  "$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/blood_amdgcn.ll" -o "$out/blood_amdgcn.bc"
  "$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/blood_amdgcn.bc" -o "$out/blood.o"
  "$ROCM/ld.lld" -shared "$out/blood.o" -o "$out/blood.hsaco"
  "$ROCM/llvm-objdump" -d --mcpu=gfx1151 "$out/blood.hsaco" > "$out/blood.gfx1151.s"
}

build_simd_vk_amd() {
  { python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_rms8 rms8_lane
    python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_absmax8 absmax8_lane; } > "$out/lanes.ll"
  python3 -I "$here/simd_shim.py" vulkan "$out/lanes.ll" "$out/simd_vk.ll"
  "$LLVM22/opt" -passes='always-inline,function(instcombine,early-cse,dce)' "$out/simd_vk.ll" -S -o "$out/simd_vk.opt.ll"
  "$LLVM22/llc" -O2 -filetype=obj "$out/simd_vk.opt.ll" -o "$out/simd8.raw.spv"
  # Blood float ops are exact IEEE ops: mark them NoContraction for the driver
  spirv-dis "$out/simd8.raw.spv" -o "$out/simd8.raw.spvasm"
  python3 -I "$here/exact_spv.py" "$out/simd8.raw.spvasm" "$out/simd8.spvasm"
  spirv-as --target-env vulkan1.3 "$out/simd8.spvasm" -o "$out/simd8.spv"
  spirv-val --target-env vulkan1.3 "$out/simd8.spv"
  python3 -I "$here/simd_shim.py" amdgcn "$out/lanes.ll" "$dl" "$out/simd_amd.ll"
  "$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/simd_amd.ll" -o "$out/simd_amd.bc"
  "$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/simd_amd.bc" -o "$out/simd8.o"
  "$ROCM/ld.lld" -shared "$out/simd8.o" -o "$out/simd8.hsaco"
  "$ROCM/llvm-objdump" -d --mcpu=gfx1151 "$out/simd8.hsaco" > "$out/simd8.gfx1151.s"
}

build_escape_vk_amd() {
  # a loop with a group-uniform exit: Mandelbrot escape counts
  python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_escape8 escape8_lane > "$out/escape_lanes.ll"
  python3 -I "$here/simd_shim.py" vulkan:escape "$out/escape_lanes.ll" "$out/escape_vk.ll"
  "$LLVM22/opt" -passes='always-inline,function(instcombine,early-cse,dce)' "$out/escape_vk.ll" -S -o "$out/escape_vk.opt.ll"
  "$LLVM22/llc" -O2 -filetype=obj "$out/escape_vk.opt.ll" -o "$out/escape8.raw.spv"
  # Blood float ops are exact IEEE ops: mark them NoContraction for the driver
  spirv-dis "$out/escape8.raw.spv" -o "$out/escape8.raw.spvasm"
  python3 -I "$here/exact_spv.py" "$out/escape8.raw.spvasm" "$out/escape8.spvasm"
  spirv-as --target-env vulkan1.3 "$out/escape8.spvasm" -o "$out/escape8.spv"
  spirv-val --target-env vulkan1.3 "$out/escape8.spv"
  python3 -I "$here/simd_shim.py" amdgcn:escape "$out/escape_lanes.ll" "$dl" "$out/escape_amd.ll"
  "$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/escape_amd.ll" -o "$out/escape_amd.bc"
  "$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/escape_amd.bc" -o "$out/escape8.o"
  "$ROCM/ld.lld" -shared "$out/escape8.o" -o "$out/escape8.hsaco"
}

build_q8_vk() {
  # integer SIMD with Blood's overflow checks: ggml q8_0 quantisation
  { python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_q8 q8_lane
    python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_q8_scale q8_scale_lane; } > "$out/q8_lanes.ll"
  python3 -I "$here/simd_shim.py" vulkan:q8 "$out/q8_lanes.ll" "$out/q8_vk.ll"
  "$LLVM22/opt" -passes='always-inline,function(instcombine,early-cse,dce)' "$out/q8_vk.ll" -S -o "$out/q8_vk.opt.ll"
  "$LLVM22/llc" -O2 -filetype=obj "$out/q8_vk.opt.ll" -o "$out/q8.raw.spv"
  spirv-dis "$out/q8.raw.spv" -o "$out/q8.raw.spvasm"
  python3 -I "$here/exact_spv.py" "$out/q8.raw.spvasm" "$out/q8.spvasm"
  spirv-as --target-env vulkan1.3 "$out/q8.spvasm" -o "$out/q8.spv"
  spirv-val --target-env vulkan1.3 "$out/q8.spv"
}

queue_job build_saxpy_vk
queue_job build_launchers
for k in "${COOP_KERNELS[@]}"; do
  queue_job build_coop_vk "${k%%:*}" "${k##*:}"
done
queue_job build_blood_amd
for k in "${COOP_KERNELS[@]}" "${WMMA_KERNELS[@]}"; do
  queue_job build_amd_kernel "${k%%:*}" "${k##*:}"
done
queue_job build_simd_vk_amd
queue_job build_escape_vk_amd
queue_job build_q8_vk
wait_jobs

gen_repo="$here/../blood_kernels_gen.blood"
if [[ "${UPDATE_LAUNCHERS:-0}" == "1" || ! -f "$gen_repo" ]]; then
  cp "$out/blood_kernels_gen.blood" "$gen_repo"
elif ! diff -u "$gen_repo" "$out/blood_kernels_gen.blood"; then
  echo "error: blood_kernels_gen.blood is out of sync with kern.blood; re-run with UPDATE_LAUNCHERS=1" >&2
  exit 1
fi

HSACO=()
for k in "${COOP_KERNELS[@]}" "${WMMA_KERNELS[@]}"; do
  HSACO+=("$out/${k##*:}.hsaco")
done
HSACO+=("$out/blood.hsaco" "$out/simd8.hsaco" "$out/escape8.hsaco")
# Automated register-spill gate across every gfx1151 code object just built
blood run "$here/check_spills/main.blood" -- "$ROCM/llvm-readobj" "${HSACO[@]}"
built=("$out/saxpy_blood.spv")
for k in "${COOP_KERNELS[@]}"; do
  outname=${k##*:}
  built+=("$out/${outname}.spv" "$out/${outname}.hsaco")
done
for k in "${WMMA_KERNELS[@]}"; do built+=("$out/${k##*:}.hsaco"); done
built+=("$out/blood.hsaco" "$out/simd8.spv" "$out/simd8.hsaco" "$out/escape8.spv" "$out/escape8.hsaco" "$out/q8.spv")
echo "built ${built[*]}"
