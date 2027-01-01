#pragma once
#include <cstdint>

namespace vrand {

// splitmix64: deterministic, keyed, and enough for adversarial tensors. The
// seed is derived by the harness from a keyed HMAC so a candidate cannot
// predict the values it will be tested on.
struct Rng {
  uint64_t state;
  explicit Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ull) {}

  uint64_t next_u64() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  // Uniform in [0, 1).
  double uniform() {
    return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }

  // Uniform in [lo, hi).
  double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }

  int below(int n) { return int(next_u64() % uint64_t(n)); }

  // Standard normal via Box-Muller.
  double normal() {
    double u1 = uniform();
    if (u1 < 1e-300) u1 = 1e-300;
    double u2 = uniform();
    return 0.0 + 1.0 * __builtin_sqrt(-2.0 * __builtin_log(u1)) *
                      __builtin_cos(6.283185307179586 * u2);
  }
};

}  // namespace vrand
