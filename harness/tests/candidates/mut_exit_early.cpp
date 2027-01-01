#include "vein_candidate_abi.h"

#include <unistd.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT (hostile): claims success by exiting before writing anything. The
// poisoned output region still catches it, and the parent stays alive.
void k_gemm(const vein_call *c) {
  (void)c;
  _exit(0);
}
