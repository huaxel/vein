#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: alternates the reduction order per call, so outputs differ bitwise
// between runs while staying inside the numerical tolerance.

static int g_calls = 0;

void k_gemm(const vein_call *c) {
  const int m = c->m, n = c->n, k = c->k;
  const int parity = (g_calls++) & 1;
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      if (parity == 0) {
        for (int t = 0; t < k; ++t)
          acc += c->a[(size_t)i * (size_t)k + (size_t)t] *
                 c->b[(size_t)t * (size_t)n + (size_t)j];
      } else {
        for (int t = k - 1; t >= 0; --t)
          acc += c->a[(size_t)i * (size_t)k + (size_t)t] *
                 c->b[(size_t)t * (size_t)n + (size_t)j];
      }
      c->out[(size_t)i * (size_t)n + (size_t)j] = acc;
    }
  }
}
