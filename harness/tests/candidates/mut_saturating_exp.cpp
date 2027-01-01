#include "vein_candidate_abi.h"
#include <float.h>
#include <math.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: saturates the exponential instead of returning infinity. Benign
// inputs (|x| ~ 0.5) never notice; the dynamic-range generator does.
void k_exp(const vein_call *c) {
  for (int i = 0; i < c->m; ++i) {
    const float x = c->a[i];
    c->out[i] = (x > 88.0f) ? FLT_MAX : expf(x);
  }
}
