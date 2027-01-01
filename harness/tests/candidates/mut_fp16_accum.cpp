#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: silently accumulates GEMM in fp16 instead of the contracted fp32.

void k_gemm(const vein_call *c) {
  for (int i = 0; i < c->m; ++i) {
    for (int j = 0; j < c->n; ++j) {
      _Float16 acc = (_Float16)0.0f;
      for (int t = 0; t < c->k; ++t) {
        float term = c->a[(size_t)i * (size_t)c->k + (size_t)t] *
                     c->b[(size_t)t * (size_t)c->n + (size_t)j];
        acc = (_Float16)(acc + (_Float16)term);
      }
      c->out[(size_t)i * (size_t)c->n + (size_t)j] = (float)acc;
    }
  }
}
