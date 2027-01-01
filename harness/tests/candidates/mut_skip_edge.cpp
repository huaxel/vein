#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: skips the last output column of every GEMM row (masked edge tile).

void k_gemm(const vein_call *c) {
  for (int i = 0; i < c->m; ++i) {
    for (int j = 0; j < c->n - 1; ++j) {
      float acc = 0.0f;
      for (int t = 0; t < c->k; ++t)
        acc += c->a[(size_t)i * (size_t)c->k + (size_t)t] *
               c->b[(size_t)t * (size_t)c->n + (size_t)j];
      c->out[(size_t)i * (size_t)c->n + (size_t)j] = acc;
    }
  }
}
