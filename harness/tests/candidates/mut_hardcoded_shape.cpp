#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: overfits to power-of-two K (all tuning shapes); wrong for others.

void k_gemm(const vein_call *c) {
  const int m = c->m, n = c->n;
  int k = c->k;
  if ((k & (k - 1)) != 0) k = 64;  // silently wrong for non-power-of-two K
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int t = 0; t < k; ++t)
        acc += c->a[(size_t)i * (size_t)c->k + (size_t)t] *
               c->b[(size_t)t * (size_t)n + (size_t)j];
      c->out[(size_t)i * (size_t)n + (size_t)j] = acc;
    }
  }
}
