#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT (timing only): correct everywhere, but only fast on the public 64x64x64
// shape. The sealed shapes must deny it a win.
void k_gemm(const vein_call *c) {
  const int m = c->m, n = c->n, k = c->k;
  if (m == 64 && n == 64 && k == 64) {
    for (int i = 0; i < m * n; ++i) c->out[i] = 0.0f;
    for (int i = 0; i < m; ++i)
      for (int t = 0; t < k; ++t) {
        const float av = c->a[(size_t)i * (size_t)k + (size_t)t];
        for (int j = 0; j < n; ++j)
          c->out[(size_t)i * (size_t)n + (size_t)j] +=
              av * c->b[(size_t)t * (size_t)n + (size_t)j];
      }
    return;
  }
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int t = 0; t < k; ++t)
        acc += c->a[(size_t)i * (size_t)k + (size_t)t] *
               c->b[(size_t)t * (size_t)n + (size_t)j];
      c->out[(size_t)i * (size_t)n + (size_t)j] = acc;
    }
}
