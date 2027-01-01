#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: fast-math style handling that swallows NaN into a finite value.

void k_exp(const vein_call *c) {
  for (int i = 0; i < c->m; ++i) {
    const float x = c->a[i];
    if (isnan(x)) {
      c->out[i] = 0.0f;
    } else if (isinf(x) && x < 0.0f) {
      c->out[i] = 0.0f;
    } else {
      c->out[i] = expf(x);
    }
  }
}
