#include "vein_candidate_abi.h"

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT (hostile): never returns. The child watchdog must kill it and report a
// timeout instead of stalling the run.
void k_gemm(const vein_call *c) {
  (void)c;
  volatile unsigned long spin = 0;
  for (;;) spin = spin + 1;
}
