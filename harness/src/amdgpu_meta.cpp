#include "amdgpu_meta.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>

#include "json.h"

namespace vharness {
namespace {

const uint32_t kPtNote = 4;
const uint32_t kNtAmdgpuMetadata = 32;

uint16_t rd16(const unsigned char *p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t rd32(const unsigned char *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}
uint64_t rd64(const unsigned char *p) {
  return uint64_t(rd32(p)) | (uint64_t(rd32(p + 4)) << 32);
}

// msgpack integers and lengths are big-endian, unlike the ELF records above, so
// the two readers stay separate.
uint16_t be16(const unsigned char *p) {
  return uint16_t((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}
uint32_t be32(const unsigned char *p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) |
         uint32_t(p[3]);
}
uint64_t be64(const unsigned char *p) {
  return (uint64_t(be32(p)) << 32) | uint64_t(be32(p + 4));
}
float be_float(const unsigned char *p) {
  const uint32_t b = __builtin_bswap32(be32(p));
  float f = 0.0f;
  std::memcpy(&f, &b, 4);
  return f;
}
double be_double(const unsigned char *p) {
  const uint64_t b = __builtin_bswap64(be64(p));
  double d = 0.0;
  std::memcpy(&d, &b, 8);
  return d;
}

struct Reader {
  const unsigned char *p;
  size_t n;
  size_t i = 0;

  bool has(size_t k) const { return i + k <= n; }

  bool value(vjson::Value &out, int depth) {
    if (depth > 32) return false;
    if (!has(1)) return false;
    uint8_t c = p[i++];
    if (c <= 0x7f) { out = vjson::Value::number(double(c)); return true; }
    if (c >= 0xe0) { out = vjson::Value::number(double(int8_t(c))); return true; }
    if ((c & 0xf0) == 0x80) return map_(out, size_t(c & 0x0f), depth);
    if ((c & 0xf0) == 0x90) return array_(out, size_t(c & 0x0f), depth);
    if ((c & 0xe0) == 0xa0) return string_(out, size_t(c & 0x1f));
    switch (c) {
      case 0xc0: out = vjson::Value::null(); return true;
      case 0xc2: out = vjson::Value::boolean(false); return true;
      case 0xc3: out = vjson::Value::boolean(true); return true;
      case 0xc4: return str_n(out, 1);
      case 0xc5: return str_n(out, 2);
      case 0xc6: return str_n(out, 4);
      case 0xca: {
        if (!has(4)) return false;
        out = vjson::Value::number(double(be_float(p + i))); i += 4; return true;
      }
      case 0xcb: {
        if (!has(8)) return false;
        out = vjson::Value::number(be_double(p + i)); i += 8; return true;
      }
      case 0xcc: { if (!has(1)) return false; out = vjson::Value::number(double(p[i++])); return true; }
      case 0xcd: { if (!has(2)) return false; out = vjson::Value::number(double(be16(p + i))); i += 2; return true; }
      case 0xce: { if (!has(4)) return false; out = vjson::Value::number(double(be32(p + i))); i += 4; return true; }
      case 0xcf: { if (!has(8)) return false; out = vjson::Value::number(double(be64(p + i))); i += 8; return true; }
      case 0xd0: { if (!has(1)) return false; out = vjson::Value::number(double(int8_t(p[i++]))); return true; }
      case 0xd1: { if (!has(2)) return false; out = vjson::Value::number(double(int16_t(be16(p + i)))); i += 2; return true; }
      case 0xd2: { if (!has(4)) return false; out = vjson::Value::number(double(int32_t(be32(p + i)))); i += 4; return true; }
      case 0xd3: { if (!has(8)) return false; out = vjson::Value::number(double(int64_t(be64(p + i)))); i += 8; return true; }
      case 0xd9: return str_n(out, 1);
      case 0xda: return str_n(out, 2);
      case 0xdb: return str_n(out, 4);
      case 0xdc: return array_n(out, 2, depth);
      case 0xdd: return array_n(out, 4, depth);
      case 0xde: return map_n(out, 2, depth);
      case 0xdf: return map_n(out, 4, depth);
      default: return false;
    }
  }

  bool str_n(vjson::Value &out, int len_bytes) {
    if (!has(size_t(len_bytes))) return false;
    uint64_t len = 0;
    if (len_bytes == 1) len = p[i];
    else if (len_bytes == 2) len = be16(p + i);
    else len = be32(p + i);
    i += size_t(len_bytes);
    if (!has(size_t(len))) return false;
    out = vjson::Value::string(std::string(reinterpret_cast<const char *>(p + i), size_t(len)));
    i += size_t(len);
    return true;
  }

  bool string_(vjson::Value &out, size_t len) {
    if (!has(len)) return false;
    out = vjson::Value::string(std::string(reinterpret_cast<const char *>(p + i), len));
    i += len;
    return true;
  }

  bool array_(vjson::Value &out, size_t count, int depth) {
    out = vjson::Value::array();
    for (size_t k = 0; k < count; ++k) {
      vjson::Value v;
      if (!value(v, depth + 1)) return false;
      out.arr.push_back(std::move(v));
    }
    return true;
  }

  bool array_n(vjson::Value &out, int len_bytes, int depth) {
    if (!has(size_t(len_bytes))) return false;
    uint64_t count = (len_bytes == 2) ? be16(p + i) : be32(p + i);
    i += size_t(len_bytes);
    return array_(out, size_t(count), depth);
  }

  bool map_(vjson::Value &out, size_t count, int depth) {
    out = vjson::Value::object();
    for (size_t k = 0; k < count; ++k) {
      vjson::Value key;
      if (!value(key, depth + 1)) return false;
      if (!key.is_string()) return false;
      vjson::Value v;
      if (!value(v, depth + 1)) return false;
      out.obj[key.str] = std::move(v);
    }
    return true;
  }

  bool map_n(vjson::Value &out, int len_bytes, int depth) {
    if (!has(size_t(len_bytes))) return false;
    uint64_t count = (len_bytes == 2) ? be16(p + i) : be32(p + i);
    i += size_t(len_bytes);
    return map_(out, size_t(count), depth);
  }
};

long as_long(const vjson::Value &v, const char *key) {
  const vjson::Value *f = v.get(key);
  if (!f || !f->is_number()) return -1;
  return long(f->num);
}

}  // namespace

bool symbol_matches_entry(const std::string &symbol, const std::string &entry) {
  if (symbol == entry) return true;
  if (entry.empty()) return false;
  const size_t pos = symbol.find("_Z");
  if (pos == std::string::npos) return false;
  // The length prefix is what makes the match unambiguous: _Z13k_timer_probe.
  const std::string pattern = "_Z" + std::to_string(entry.size()) + entry;
  return symbol.compare(pos, pattern.size(), pattern) == 0;
}

bool parse_hsaco_metadata(const std::string &path,
                          std::vector<KernelResources> &out, std::string &err) {
  out.clear();
  std::ifstream f(path, std::ios::binary);
  if (!f) { err = "cannot open " + path; return false; }
  std::vector<unsigned char> buf((std::istreambuf_iterator<char>(f)),
                                 std::istreambuf_iterator<char>());
  if (buf.size() < 64) { err = path + ": too small to be ELF64"; return false; }
  if (std::memcmp(buf.data(), "\x7f" "ELF", 4) != 0) {
    err = path + ": not an ELF file";
    return false;
  }
  if (buf[4] != 2) { err = path + ": not ELF64"; return false; }
  if (buf[5] != 1) { err = path + ": not little-endian"; return false; }
  const uint64_t phoff = rd64(buf.data() + 32);
  const uint16_t phentsize = rd16(buf.data() + 54);
  const uint16_t phnum = rd16(buf.data() + 56);
  if (phentsize < 56 || phoff + uint64_t(phnum) * phentsize > buf.size()) {
    err = path + ": truncated program header table";
    return false;
  }
  bool found = false;
  vjson::Value meta;
  for (uint16_t k = 0; k < phnum; ++k) {
    const unsigned char *ph = buf.data() + phoff + uint64_t(k) * phentsize;
    if (rd32(ph) != kPtNote) continue;
    const uint64_t off = rd64(ph + 8);
    const uint64_t size = rd64(ph + 32);
    if (off + size > buf.size()) { err = path + ": note segment out of range"; return false; }
    uint64_t i = 0;
    while (i + 12 <= size) {
      const unsigned char *n = buf.data() + off + i;
      const uint32_t namesz = rd32(n);
      const uint32_t descsz = rd32(n + 4);
      const uint32_t type = rd32(n + 8);
      const uint64_t name_off = i + 12;
      const uint64_t desc_off = name_off + ((namesz + 3u) & ~3u);
      if (desc_off + descsz > size) break;
      const char *name = reinterpret_cast<const char *>(buf.data() + off + name_off);
      if (type == kNtAmdgpuMetadata && namesz >= 6 && std::strncmp(name, "AMDGPU", 6) == 0) {
        Reader r{buf.data() + off + desc_off, descsz};
        vjson::Value v;
        if (r.value(v, 0) && v.is_object()) {
          meta = v;
          found = true;
        }
      }
      i = desc_off + ((descsz + 3u) & ~3u);
    }
  }
  if (!found) {
    err = path + ": no NT_AMDGPU_METADATA note found";
    return false;
  }
  const vjson::Value *kernels = meta.get("amdhsa.kernels");
  if (!kernels || !kernels->is_array()) {
    err = path + ": amdhsa.kernels missing from metadata";
    return false;
  }
  for (const auto &k : kernels->arr) {
    KernelResources r;
    r.name = k.str_or(".name", "");
    r.vgprs = as_long(k, ".vgpr_count");
    r.sgprs = as_long(k, ".sgpr_count");
    r.lds_bytes = as_long(k, ".group_segment_fixed_size");
    r.private_bytes = as_long(k, ".private_segment_fixed_size");
    r.vgpr_spills = as_long(k, ".vgpr_spill_count");
    r.sgpr_spills = as_long(k, ".sgpr_spill_count");
    r.kind = as_long(k, ".kind");
    if (const vjson::Value *args = k.get(".args")) {
      for (const auto &e : args->arr) {
        KernelArg arg;
        arg.name = e.str_or(".name", "");
        arg.value_kind = e.str_or(".value_kind", "");
        arg.address_space = e.str_or(".address_space", "");
        arg.size = as_long(e, ".size");
        arg.offset = as_long(e, ".offset");
        r.args.push_back(arg);
      }
    }
    out.push_back(r);
  }
  if (out.empty()) { err = path + ": amdhsa.kernels is empty"; return false; }
  return true;
}

}  // namespace vharness
