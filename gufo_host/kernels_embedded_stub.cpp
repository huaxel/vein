// Standalone loader tests link this stub; real host binaries use Blood's
// BLDGPU01 table in /proc/self/exe when the stub returns false.
#include <cstddef>

extern "C" bool vein_blood_embedded_kernel(const char*, const unsigned char**,
                                         std::size_t*) {
  return false;
}
