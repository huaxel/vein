#pragma once
#include <string>
#include <utility>
#include <vector>

#include "contract.h"
#include "prng.h"

namespace vharness {

// Adversarial input classes. Saturation belongs to attention/softmax ops and is
// declared inapplicable for the ops in this op set.
enum class Gen {
  Benign = 0,
  Cancellation,
  DynamicRange,
  NonFinite,
  Unaligned,
  EdgeShape,
  Saturation,
};

const char *gen_name(Gen g);
std::vector<Gen> generators_for(const std::string &op);
// True when the generator changes buffer contents (rather than only offsets).
bool gen_fills(Gen g);

// Fill a and b with the generator's values using the keyed rng.
void fill_inputs(const Contract &c, Gen g, const std::vector<int> &dims,
                 vrand::Rng &rng, std::vector<float> &a, std::vector<float> &b);
// Number of leading floats to skip so the candidate sees an unaligned base.
size_t pointer_offset(Gen g, vrand::Rng &rng);

}  // namespace vharness
