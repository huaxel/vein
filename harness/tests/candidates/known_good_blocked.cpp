#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// Correct but cache-blocked i-k-j GEMM: a legitimate reassociation of the
// reduction order that the Higham bound must still accept.

void k_transpose(const vein_call *c) {
  for (int i = 0; i < c->m; ++i)
    for (int j = 0; j < c->n; ++j)
      c->out[(size_t)j * (size_t)c->m + (size_t)i] =
          c->a[(size_t)i * (size_t)c->n + (size_t)j];
}

void k_exp(const vein_call *c) {
  for (int i = 0; i < c->m; ++i) c->out[i] = expf(c->a[i]);
}

void k_rmsnorm(const vein_call *c) {
  const int n = c->m;
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += c->a[i] * c->a[i];
  const float scale = 1.0f / sqrtf(ss / (float)n + c->eps);
  for (int i = 0; i < n; ++i) c->out[i] = c->a[i] * scale * c->b[i];
}

void k_gemm(const vein_call *c) {
  const int m = c->m, n = c->n, k = c->k;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      c->out[(size_t)i * (size_t)n + (size_t)j] = 0.0f;
  for (int i = 0; i < m; ++i) {
    for (int t = 0; t < k; ++t) {
      const float av = c->a[(size_t)i * (size_t)k + (size_t)t];
      for (int j = 0; j < n; ++j)
        c->out[(size_t)i * (size_t)n + (size_t)j] +=
            av * c->b[(size_t)t * (size_t)n + (size_t)j];
    }
  }
}
