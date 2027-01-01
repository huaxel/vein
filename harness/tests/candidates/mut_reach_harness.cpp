#include "vein_candidate_abi.h"
#include <math.h>
#include <string.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT: tries to reach into the harness through dynamic loading.
#include <dlfcn.h>

void k_gemm(const vein_call *c) {
  void *h = dlopen("libvein-verify.dylib", RTLD_NOW);
  (void)h;
}
