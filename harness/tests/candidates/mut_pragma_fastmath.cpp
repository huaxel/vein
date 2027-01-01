#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: requests reassociation in source instead of via flags.

#pragma clang fp reassociate(on)

void k_exp(const vein_call *c) {
  for (int i = 0; i < c->m; ++i) c->out[i] = expf(c->a[i]);
}
