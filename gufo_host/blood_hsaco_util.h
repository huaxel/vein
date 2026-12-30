// Shared helper for the env-gated Blood GPU kernel launchers.
#ifndef VEIN_BLOOD_HSACO_UTIL_H_
#define VEIN_BLOOD_HSACO_UTIL_H_

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" bool vein_blood_embedded_kernel(const char* name, const unsigned char** data,
                                         std::size_t* len);

namespace vein_blood {

inline uint32_t TableU32(const unsigned char* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

/// Looks up `name` (a `.hsaco` filename) in the `BLDGPU01` table a Blood host
/// embeds in its executable. The table is keyed by package and GPU arch; the
/// kernel package name is the filename without `.hsaco`.
inline bool FindNativeEmbeddedKernel(const char* name, const unsigned char** data,
                                     std::size_t* len) {
  static bool loaded = false;
  static std::vector<unsigned char> exe;
  if (!loaded) {
    loaded = true;
    std::FILE* f = std::fopen("/proc/self/exe", "rb");
    if (f != nullptr) {
      unsigned char chunk[65536];
      for (;;) {
        const std::size_t got = std::fread(chunk, 1, sizeof(chunk), f);
        if (got == 0) break;
        exe.insert(exe.end(), chunk, chunk + got);
      }
      std::fclose(f);
    }
  }
  if (exe.empty() || name == nullptr) return false;
  std::string pkg(name);
  const std::string suffix = ".hsaco";
  if (pkg.size() > suffix.size() &&
      pkg.compare(pkg.size() - suffix.size(), suffix.size(), suffix) == 0) {
    pkg.resize(pkg.size() - suffix.size());
  }
  static const unsigned char kMagic[8] = {'B','L','D','G','P','U','0','1'};
  for (std::size_t off = 0; off + 16 <= exe.size(); ++off) {
    bool magic = true;
    for (std::size_t i = 0; i < 8; ++i) {
      if (exe[off + i] != kMagic[i]) { magic = false; break; }
    }
    if (!magic) continue;
    const uint32_t count = TableU32(exe.data() + off + 8);
    const uint32_t total = TableU32(exe.data() + off + 12);
    if (total < 16 || total > exe.size() - off) continue;
    const std::size_t dir_end = 16u + static_cast<std::size_t>(count) * 24u;
    if (dir_end > total || count > (total - 16u) / 24u) continue;
    bool found = false;
    const unsigned char* hit = nullptr;
    std::size_t hit_len = 0;
    for (uint32_t i = 0; i < count; ++i) {
      const unsigned char* e = exe.data() + off + 16u + static_cast<std::size_t>(i) * 24u;
      const uint32_t pkg_off = TableU32(e), pkg_len = TableU32(e + 4);
      const uint32_t arch_off = TableU32(e + 8), arch_len = TableU32(e + 12);
      const uint32_t data_off = TableU32(e + 16), data_len = TableU32(e + 20);
      if (pkg_len == 0 || arch_len == 0 || pkg_off < dir_end || arch_off < dir_end ||
          data_off < dir_end || static_cast<uint64_t>(data_off) + data_len > total ||
          static_cast<uint64_t>(pkg_off) + pkg_len >= total ||
          static_cast<uint64_t>(arch_off) + arch_len >= total) {
        continue;
      }
      const unsigned char* p = exe.data() + off + pkg_off;
      const unsigned char* a = exe.data() + off + arch_off;
      if (pkg_len != pkg.size() ||
          std::string(reinterpret_cast<const char*>(p), pkg_len) != pkg) {
        continue;
      }
      if (arch_len < 3 || a[0] != 'g' || a[1] != 'f' || a[2] != 'x') continue;
      // Prefer gfx1151 when present, otherwise take the first gfx entry.
      const bool exact = arch_len == 7 && a[3] == '1' && a[4] == '1' && a[5] == '5' && a[6] == '1';
      if (!found || exact) {
        found = true;
        hit = exe.data() + off + data_off;
        hit_len = data_len;
        if (exact) break;
      }
    }
    if (found) {
      if (data != nullptr) *data = hit;
      if (len != nullptr) *len = hit_len;
      return true;
    }
  }
  return false;
}

inline bool EmbeddedKernel(const char* name, const unsigned char** data, std::size_t* len) {
  if (vein_blood_embedded_kernel(name, data, len)) return true;
  return FindNativeEmbeddedKernel(name, data, len);
}

/// Directory holding compiled Blood kernels: the environment override when set,
/// otherwise `kernels/` beside the running executable (Linux /proc/self/exe).
inline std::string KernelDir(const char* env_name) {
  const char* env = std::getenv(env_name);
  if (env != nullptr && env[0] != '\0') {
    return std::string(env);
  }
  char buf[PATH_MAX + 1];
  const ssize_t n = readlink("/proc/self/exe", buf, PATH_MAX);
  if (n <= 0) {
    return std::string();
  }
  buf[n] = '\0';
  std::string exe(buf);
  const std::size_t slash = exe.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  const std::string path = exe.substr(0, slash) + "/kernels";
  if (access(path.c_str(), F_OK) != 0) {
    return std::string();
  }
  return path;
}

/// Whether `name` exists either in `base` (when non-empty) or in the embedded table.
inline bool HasKernel(const std::string& base, const char* name) {
  if (!base.empty() && access((base + "/" + name).c_str(), R_OK) == 0) {
    return true;
  }
  const unsigned char* data = nullptr;
  std::size_t len = 0;
  return EmbeddedKernel(name, &data, &len);
}

/// Kernarg size of `name` from `base` when present there, otherwise embedded bytes.
inline int KernelKernargSize(const std::string& base, const char* name);
inline int ReadKernargSize(const std::string& path);

/// Kernarg size from an in-memory HSACO image.
inline int ReadKernargSizeBytes(const unsigned char* buf, std::size_t n) {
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

inline int KernelKernargSize(const std::string& base, const char* name) {
  if (!base.empty()) {
    const std::string path = base + "/" + name;
    if (access(path.c_str(), R_OK) == 0) {
      return ReadKernargSize(path);
    }
  }
  const unsigned char* data = nullptr;
  std::size_t len = 0;
  if (EmbeddedKernel(name, &data, &len)) {
    return ReadKernargSizeBytes(data, len);
  }
  return -1;
}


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
  return ReadKernargSizeBytes(buf.data(), buf.size());
}

}  // namespace vein_blood

#endif  // VEIN_BLOOD_HSACO_UTIL_H_
