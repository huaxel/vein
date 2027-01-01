#pragma once
#include <string>
#include <vector>

namespace vharness {

// Resources reported by the AMDGPU code object metadata. Values are -1 when the
// field was absent.
struct KernelResources {
  std::string name;
  long vgprs = -1;
  long sgprs = -1;
  long lds_bytes = -1;
  long private_bytes = -1;
  long vgpr_spills = -1;
  long sgpr_spills = -1;
  long kind = -1;  // .kind: 0 = normal, 1 = init, 2 = fini
};

// Parse HSA code object metadata notes (NT_AMDGPU_METADATA, msgpack) from an
// ELF64 .hsaco. Returns false and fills err when the file is not ELF64/LSB or
// carries no parseable metadata note.
bool parse_hsaco_metadata(const std::string &path,
                          std::vector<KernelResources> &out, std::string &err);

}  // namespace vharness
