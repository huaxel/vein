#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// bench_slow with about 5% of its rows computed twice: a small known slowdown.
void k_gemm(const vein_call *c) {
  const int m = c->m, n = c->n, k = c->k;
  for (int r = 0; r < m * 105; r += 100) {
    const int i = (r / 100) % m;
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int t = 0; t < k; ++t)
        acc += c->a[(size_t)i * (size_t)k + (size_t)t] *
               c->b[(size_t)t * (size_t)n + (size_t)j];
      c->out[(size_t)i * (size_t)n + (size_t)j] = acc;
    }
  }
}
