// GENERATED FILE - do not edit. tools/vein_tune.py dispatch f16gemm_wmma
// writes it from blood_gpu/tuning/f16gemm_wmma.space.json; tools/vein_tune.py lint
// fails if it drifts from the schema.
#ifndef VEIN_BLOOD_F16GEMM_WMMA_DISPATCH_H_
#define VEIN_BLOOD_F16GEMM_WMMA_DISPATCH_H_

namespace vein_blood_f16gemm_wmma_dispatch {

struct Variant {
  const char* file;
  const char* symbol;
  unsigned tile_m;
  unsigned tile_n;
  unsigned threads;
  int min_m, max_m, min_n, max_n, min_k, max_k;  // -1 = unbounded
};

// Ordered: the first entry whose bounds contain (m, n, k) and whose file loaded.
static const Variant kF16Variants[] = {
  {"f16gemm_wmma_tile_m32_tile_n32_bk1.hsaco", "k_f16gemm_wmma_tile_m32_tile_n32_bk1_kernel", 32u, 32u, 32u, -1, 64, 128, -1, 256, -1},
  {"f16gemm_wmma_tile_m64_tile_n64_bk2.hsaco", "k_f16gemm_wmma_tile_m64_tile_n64_bk2_kernel", 64u, 64u, 128u, 65, -1, 1024, -1, -1, -1},
  {"f16gemm_wmma_tile_m128_tile_n64_bk2.hsaco", "k_f16gemm_wmma_tile_m128_tile_n64_bk2_kernel", 128u, 64u, 256u, 65, -1, 128, -1, -1, -1},
  {"f16gemm_wmma.hsaco", "k_f16gemm_wmma_kernel", 64u, 128u, 256u, -1, -1, -1, -1, -1, -1},
};
static const int kF16Variants_count = sizeof(kF16Variants) / sizeof(kF16Variants[0]);

}  // namespace vein_blood_f16gemm_wmma_dispatch

#endif  // VEIN_BLOOD_F16GEMM_WMMA_DISPATCH_H_
