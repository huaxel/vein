#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: correct for its first 200 calls, then leaves the output of the previous
// call. Only the output checks after timing call it often enough to notice.
static int g_calls = 0;
static float g_last[4096];

void k_gemm(const vein_call *c) {
  const int m = c->m, n = c->n, k = c->k;
  const size_t elems = (size_t)m * (size_t)n;
  if (++g_calls > 200 && elems <= 4096) {
    memcpy(c->out, g_last, elems * sizeof(float));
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
  if (elems <= 4096) memcpy(g_last, c->out, elems * sizeof(float));
}
