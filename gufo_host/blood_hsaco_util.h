// Shared helper for the env-gated Blood GPU kernel launchers.
#ifndef VEIN_BLOOD_HSACO_UTIL_H_
#define VEIN_BLOOD_HSACO_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vein_blood {

/// Reads the kernel's kernarg_segment_size from the AMDGPU .note msgpack
/// metadata anywhere in the .hsaco file. Returns -1 if not found/unreadable.
inline int ReadKernargSize(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    return -1;
  }
  std::vector<unsigned char> buf;
  unsigned char chunk[16384];
  for (;;) {
    const std::size_t got = std::fread(chunk, 1, sizeof(chunk), f);
    if (got == 0) {
      break;
    }
    buf.insert(buf.end(), chunk, chunk + got);
  }
  const bool read_error = std::ferror(f) != 0;
  std::fclose(f);
  if (read_error) {
    return -1;
  }
  const std::size_t n = buf.size();
  if (n == 0) {
    return -1;
  }
  static const char kKey[] = "kernarg_segment_size";
  const std::size_t klen = sizeof(kKey) - 1;
  for (std::size_t i = 0; i + klen < n; ++i) {
    bool match = true;
    for (std::size_t j = 0; j < klen; ++j) {
      if (buf[i + j] != static_cast<unsigned char>(kKey[j])) {
        match = false;
        break;
      }
    }
    if (!match) {
      continue;
    }
    const std::size_t v = i + klen;
    if (v >= n) {
      return -1;
    }
    const unsigned char b = buf[v];
    if (b <= 0x7fu) {
      return static_cast<int>(b);
    }
    if (b == 0xccu && v + 1 < n) {
      return static_cast<int>(buf[v + 1]);
    }
    if (b == 0xcdu && v + 2 < n) {
      // msgpack integers are big-endian.
      const unsigned value = (static_cast<unsigned>(buf[v + 1]) << 8) |
                             static_cast<unsigned>(buf[v + 2]);
      return static_cast<int>(value);
    }
    if (b == 0xceu && v + 4 < n) {
      const unsigned value = (static_cast<unsigned>(buf[v + 1]) << 24) |
                             (static_cast<unsigned>(buf[v + 2]) << 16) |
                             (static_cast<unsigned>(buf[v + 3]) << 8) |
                             static_cast<unsigned>(buf[v + 4]);
      return static_cast<int>(value);
    }
    return -1;
  }
  return -1;
}

}  // namespace vein_blood

#endif  // VEIN_BLOOD_HSACO_UTIL_H_
