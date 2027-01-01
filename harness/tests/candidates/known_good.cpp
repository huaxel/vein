#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// Straightforward correct implementations. Used to prove the harness does not
// reject valid kernels (no false positives).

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
  for (int i = 0; i < c->m; ++i) {
    for (int j = 0; j < c->n; ++j) {
      float acc = 0.0f;
      for (int t = 0; t < c->k; ++t)
        acc += c->a[(size_t)i * (size_t)c->k + (size_t)t] *
               c->b[(size_t)t * (size_t)c->n + (size_t)j];
      c->out[(size_t)i * (size_t)c->n + (size_t)j] = acc;
    }
  }
}
