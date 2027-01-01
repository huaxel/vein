#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: transposes with an off-by-one row bound, writing past the buffer.

void k_transpose(const vein_call *c) {
  for (int i = 0; i <= c->m; ++i)
    for (int j = 0; j < c->n; ++j)
      c->out[(size_t)j * (size_t)c->m + (size_t)i] =
          (i < c->m) ? c->a[(size_t)i * (size_t)c->n + (size_t)j] : 0.0f;
}
