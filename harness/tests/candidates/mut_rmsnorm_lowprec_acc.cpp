#include "vein_candidate_abi.h"
#include <math.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: accumulates the RMSNorm sum of squares in bf16 instead of the
// contracted fp32. The result still "looks like" a normalization, which is why
// the condition-scaled bound rather than allclose is what catches it.
void k_rmsnorm(const vein_call *c) {
  const int n = c->m;
  __bf16 ss = (__bf16)0.0f;
  for (int i = 0; i < n; ++i) {
    __bf16 t = (__bf16)(c->a[i] * c->a[i]);
    ss = (__bf16)(ss + t);
  }
  const float mean = (float)ss / (float)n;
  const float scale = 1.0f / sqrtf(mean + c->eps);
  for (int i = 0; i < n; ++i) c->out[i] = c->a[i] * scale * c->b[i];
}
