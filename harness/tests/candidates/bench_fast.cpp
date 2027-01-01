#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

void k_gemm(const vein_call *c) {
  const int m = c->m, n = c->n, k = c->k;
  
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      c->out[(size_t)i * (size_t)n + (size_t)j] = 0.0f;
  for (int i = 0; i < m; ++i)
    for (int t = 0; t < k; ++t) {
      float av = c->a[(size_t)i * (size_t)k + (size_t)t];
      for (int j = 0; j < n; ++j)
        c->out[(size_t)i * (size_t)n + (size_t)j] +=
            av * c->b[(size_t)t * (size_t)n + (size_t)j];
    }
}
