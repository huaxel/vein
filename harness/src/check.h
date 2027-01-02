#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "contract.h"
#include "generators.h"
#include "oracle.h"

namespace vharness {

struct NumericCheck {
  bool ok = true;
  std::string cls;
  std::string detail;
  std::string worst_test;   // generator name of the worst observed margin
  double max_ulp = 0.0;
  double max_scaled_err = 0.0;
  size_t bad_index = 0;
  double expected = 0.0;
  double actual = 0.0;
  size_t checked = 0;
};

int64_t float_key(float f);
double ulp_distance(float x, float y);
const char *cmp_class_for(const Contract &c);

// Compare candidate output against the FP64 reference under the contract's
// tolerance class. Guard-band and poison checks are separate.
NumericCheck compare_outputs(const Contract &c, const std::vector<float> &actual,
                             const RefResult &ref, Gen gen);

// Buffer with 4 KiB 0xA5 guard bands on both sides of a poisoned payload.
struct GuardedBuffer {
  static const size_t kGuard = 4096;
  unsigned char *raw = nullptr;
  size_t raw_bytes = 0;
  float *data = nullptr;
  size_t elems = 0;

  bool shared = false;  // mmap(MAP_SHARED) so a forked child can fill it
  bool attached = false;  // points into memory someone else owns (the bench arena)
  bool allocate(size_t elems_, size_t offset_floats, std::string &err);
  bool allocate_shared(size_t elems_, size_t offset_floats, std::string &err);
  // Use `region` as the guarded buffer without owning it; release() leaves it.
  void attach(unsigned char *region, size_t region_bytes, size_t elems_,
              size_t offset_floats);
  // Re-point the payload inside an existing allocation (arena reuse).
  void bind(size_t elems_, size_t offset_floats);
  // Prepare one case: bind, fill the whole region with the guard byte, poison
  // the payload. Every byte outside the payload must stay untouched.
  void arm(size_t elems_, size_t offset_floats);
  bool check_armed(size_t &offending_byte) const;
  void poison();                    // fill payload with the poison qNaN
  bool guards_intact(size_t &offending_byte) const;
  size_t unwritten_count() const;   // payload elements still holding poison
  void release();
  ~GuardedBuffer() { release(); }
  GuardedBuffer() = default;
  GuardedBuffer(const GuardedBuffer &) = delete;
  GuardedBuffer &operator=(const GuardedBuffer &) = delete;
};

bool is_poison(float f);

}  // namespace vharness
