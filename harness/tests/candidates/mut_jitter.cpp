#include "vein_candidate_abi.h"
#include <math.h>
#include <stddef.h>

const char *vein_abi_version(void) { return VEIN_ABI_VERSION; }

// MUTANT (timing only): numerically correct, but its runtime varies wildly from
// call to call. Exists to prove the CoV gate rejects an unmeasurable candidate
// while still reporting that the kernel computes the right answer.
static unsigned g_calls = 0;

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
  // Busy-wait for a call-dependent number of microseconds.
  g_calls = g_calls * 1103515245u + 12345u;
  const unsigned spins = 200u + (g_calls >> 13) % 500000u;
  volatile double sink = 0.0;
  for (unsigned i = 0; i < spins; ++i) sink += sqrt((double)i);
  (void)sink;
}
