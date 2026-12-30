// Link with the generated kernels_embedded.cpp for real host binaries; this stub
// lets standalone loader tests compile without an embedded image table.
#include <cstddef>

extern "C" bool vein_blood_embedded_kernel(const char*, const unsigned char**,
                                         std::size_t*) {
  return false;
}
