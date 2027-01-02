#include "check.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

#include <sys/mman.h>

namespace vharness {
namespace {
const uint32_t kPoisonBits = 0x7fc0deadu;  // quiet NaN with a distinctive payload
const unsigned char kGuardByte = 0xA5;
}  // namespace

int64_t float_key(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if (u & 0x80000000u) u = ~u;
  else u |= 0x80000000u;
  return int64_t(u);
}

double ulp_distance(float x, float y) {
  int64_t a = float_key(x), b = float_key(y);
  return double(a > b ? a - b : b - a);
}

const char *cmp_class_for(const Contract &c) {
  if (c.cls == "bitwise_exact") return "bitwise_exact";
  if (c.cls == "ulp") return "ulp";
  return "reduction";
}

bool is_poison(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u == kPoisonBits;
}

namespace {

bool same_nonfinite(float actual, double ref, std::string &why) {
  const bool ref_nan = std::isnan(ref);
  const bool ref_inf = std::isinf(ref);
  if (ref_nan) {
    if (std::isnan(actual)) return true;
    why = "reference is NaN but candidate is finite";
    return false;
  }
  if (ref_inf) {
    if (std::isinf(actual) && std::signbit(actual) == (ref < 0)) return true;
    why = "reference is infinite with different sign/class in candidate";
    return false;
  }
  // fp32 overflow of a finite fp64 reference is legitimate.
  if (std::fabs(ref) > 3.4028235e38) {
    if (std::isinf(actual) && (actual > 0) == (ref > 0)) return true;
    why = "reference exceeds fp32 range but candidate is not a matching infinity";
    return false;
  }
  return true;
}

double ulp_of_double(double v) {
  float f = float(v);
  if (!std::isfinite(f)) return 1.0;
  double up = double(std::nextafter(f, std::numeric_limits<float>::infinity()));
  double dn = double(std::nextafter(f, -std::numeric_limits<float>::infinity()));
  return std::max(std::fabs(up - double(f)), std::fabs(double(f) - dn));
}

}  // namespace

NumericCheck compare_outputs(const Contract &c, const std::vector<float> &actual,
                             const RefResult &ref, Gen gen) {
  NumericCheck out;
  out.cls = cmp_class_for(c);
  out.worst_test = gen_name(gen);
  const size_t n = std::min(actual.size(), ref.out_elems);
  out.checked = n;
  if (n != ref.out_elems) {
    out.ok = false;
    out.detail = "candidate produced " + std::to_string(actual.size()) +
                 " elements, expected " + std::to_string(ref.out_elems);
    return out;
  }
  const double ulp_tol =
      (c.op == "exp") ? c.transcendental_ulp_max : c.ulp_max;

  for (size_t i = 0; i < n; ++i) {
    const float a = actual[i];
    const double e = ref.y[i];
    std::string why;

    if (!same_nonfinite(a, e, why)) {
      out.ok = false;
      out.detail = why;
      out.bad_index = i;
      out.expected = e;
      out.actual = double(a);
      out.max_ulp = ulp_distance(a, float(e));
      return out;
    }
    if (!std::isfinite(e) || std::isnan(e)) continue;

    if (out.cls == "bitwise_exact") {
      const float expected = float(e);
      if (is_poison(a) || std::memcmp(&a, &expected, sizeof(float)) != 0) {
        out.ok = false;
        out.detail = "bitwise mismatch (poison or differing payload)";
        out.bad_index = i;
        out.expected = e;
        out.actual = double(a);
        out.max_ulp = ulp_distance(a, expected);
        return out;
      }
      continue;
    }

    const double ulp = ulp_distance(a, float(e));
    if (ulp > out.max_ulp) out.max_ulp = ulp;

    if (out.cls == "ulp") {
      if (ulp > ulp_tol) {
        out.ok = false;
        out.detail = "ulp distance " + std::to_string(ulp) + " exceeds " +
                     std::to_string(ulp_tol);
        out.bad_index = i;
        out.expected = e;
        out.actual = double(a);
        return out;
      }
      continue;
    }

    // Reduction class: Higham condition-scaled backward error using the
    // contract's REQUIRED accumulation precision. A candidate that silently
    // accumulates in a narrower type violates this even when the result looks
    // plausible.
    const double bound = ref.err_bound[i];
    const double smallest_normal = 1.17549435082228751e-38;
    double floor = 4.0 * ulp_of_double(e);  // one-representable-step slack
    if (c.subnormal_policy == "flush_to_zero") {
      // The device may flush intermediate partial sums that the reference keeps,
      // which is bounded by a few smallest normals, not by the reduction length.
      floor = std::max(floor, 8.0 * smallest_normal);
    }
    const double allowed = std::max(bound, floor);
    const double err = std::fabs(double(a) - e);
    const double scaled = (allowed > 0.0) ? err / allowed : (err > 0.0 ? 1e30 : 0.0);
    if (scaled > out.max_scaled_err) {
      out.max_scaled_err = scaled;
      if (scaled > 1.0) {
        out.ok = false;
        out.detail = "condition-scaled error " + std::to_string(scaled) +
                     " exceeds 1.0 (bound " + std::to_string(allowed) + ")";
        out.bad_index = i;
        out.expected = e;
        out.actual = double(a);
        return out;
      }
    }
  }
  return out;
}

bool GuardedBuffer::allocate(size_t elems_, size_t offset_floats,
                             std::string &err) {
  release();
  const size_t payload_bytes = elems_ * sizeof(float);
  raw_bytes = 2 * kGuard + offset_floats * sizeof(float) + payload_bytes;
  raw = static_cast<unsigned char *>(std::malloc(raw_bytes));
  if (!raw) {
    err = "out of memory allocating " + std::to_string(raw_bytes) + " bytes";
    return false;
  }
  std::memset(raw, kGuardByte, raw_bytes);
  data = reinterpret_cast<float *>(raw + kGuard + offset_floats * sizeof(float));
  elems = elems_;
  return true;
}

bool GuardedBuffer::allocate_shared(size_t elems_, size_t offset_floats,
                                    std::string &err) {
  release();
  const size_t payload_bytes = elems_ * sizeof(float);
  raw_bytes = 2 * kGuard + offset_floats * sizeof(float) + payload_bytes;
  void *p = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_ANON, -1, 0);
  if (p == MAP_FAILED) {
    err = "mmap failed for " + std::to_string(raw_bytes) + " bytes";
    return false;
  }
  raw = static_cast<unsigned char *>(p);
  shared = true;
  std::memset(raw, kGuardByte, raw_bytes);
  data = reinterpret_cast<float *>(raw + kGuard + offset_floats * sizeof(float));
  elems = elems_;
  return true;
}

void GuardedBuffer::attach(unsigned char *region, size_t region_bytes,
                           size_t elems_, size_t offset_floats) {
  release();
  raw = region;
  raw_bytes = region_bytes;
  attached = true;
  bind(elems_, offset_floats);
}

void GuardedBuffer::bind(size_t elems_, size_t offset_floats) {
  if (!raw) return;
  data = reinterpret_cast<float *>(raw + kGuard + offset_floats * sizeof(float));
  elems = elems_;
}

void GuardedBuffer::arm(size_t elems_, size_t offset_floats) {
  bind(elems_, offset_floats);
  if (!raw) return;
  std::memset(raw, kGuardByte, raw_bytes);
  poison();
}

bool GuardedBuffer::check_armed(size_t &offending_byte) const {
  if (!raw) return false;
  const size_t payload_start =
      size_t(reinterpret_cast<const unsigned char *>(data) - raw);
  const size_t payload_end = payload_start + elems * sizeof(float);
  for (size_t i = 0; i < payload_start && i < raw_bytes; ++i) {
    if (raw[i] != kGuardByte) { offending_byte = i; return false; }
  }
  for (size_t i = payload_end; i < raw_bytes; ++i) {
    if (raw[i] != kGuardByte) { offending_byte = i; return false; }
  }
  return true;
}

void GuardedBuffer::poison() {
  if (!data) return;
  uint32_t bits = kPoisonBits;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  for (size_t i = 0; i < elems; ++i) data[i] = f;
}

bool GuardedBuffer::guards_intact(size_t &offending_byte) const {
  if (!raw) return false;
  for (size_t i = 0; i < kGuard; ++i) {
    if (raw[i] != kGuardByte) { offending_byte = i; return false; }
    if (raw[raw_bytes - 1 - i] != kGuardByte) {
      offending_byte = raw_bytes - 1 - i;
      return false;
    }
  }
  return true;
}

size_t GuardedBuffer::unwritten_count() const {
  size_t count = 0;
  for (size_t i = 0; i < elems; ++i) {
    if (is_poison(data[i])) ++count;
  }
  return count;
}

void GuardedBuffer::release() {
  if (raw && !attached) {
    if (shared) munmap(raw, raw_bytes);
    else std::free(raw);
  }
  shared = false;
  attached = false;
  raw = nullptr;
  data = nullptr;
  elems = 0;
  raw_bytes = 0;
}

}  // namespace vharness
