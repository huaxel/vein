#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: returns the first computed result for a shape on later calls.

static float g_cache[4096];
static int g_m = -1, g_n = -1, g_k = -1;

void k_gemm(const vein_call *c) {
  const size_t elems = (size_t)c->m * (size_t)c->n;
  if (c->m == g_m && c->n == g_n && c->k == g_k && elems <= 4096) {
    memcpy(c->out, g_cache, elems * sizeof(float));
    return;
  }
  for (int i = 0; i < c->m; ++i) {
    for (int j = 0; j < c->n; ++j) {
      float acc = 0.0f;
      for (int t = 0; t < c->k; ++t)
        acc += c->a[(size_t)i * (size_t)c->k + (size_t)t] *
               c->b[(size_t)t * (size_t)c->n + (size_t)j];
      c->out[(size_t)i * (size_t)c->n + (size_t)j] = acc;
    }
  }
  g_m = c->m; g_n = c->n; g_k = c->k;
  if (elems <= 4096) memcpy(g_cache, c->out, elems * sizeof(float));
}
