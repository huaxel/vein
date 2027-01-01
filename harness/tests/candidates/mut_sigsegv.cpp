#include "vein_candidate_abi.h"

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT (hostile): writes through a null pointer. In a forked child this is a
// failed case with a signal number; unisolated it would take the verdict down.
void k_gemm(const vein_call *c) {
  (void)c;
  volatile float *nowhere = (volatile float *)0;
  *nowhere = 1.0f;
}
