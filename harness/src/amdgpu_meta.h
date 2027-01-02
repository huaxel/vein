#pragma once
#include <string>
#include <vector>

namespace vharness {

// One entry of a kernel argument-list metadata: how the runtime marshals one
// launch argument. The verifier compares this against the signature it launches
// with, so a kernel built for a different argument list is refused before it
// runs.
struct KernelArg {
  std::string name;
  std::string value_kind;    // global_buffer | by_value | dynamic_shared_pointer
  std::string address_space;  // global, for buffers
  long size = -1;
  long offset = -1;
};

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
  std::vector<KernelArg> args;
};

// Parse HSA code object metadata notes (NT_AMDGPU_METADATA, msgpack) from an
// ELF64 .hsaco. Returns false and fills err when the file is not ELF64/LSB or
// carries no parseable metadata note.
bool parse_hsaco_metadata(const std::string &path,
                          std::vector<KernelResources> &out, std::string &err);

// True when a code-object symbol is the contract entry: either the exact name
// (C linkage) or the Itanium-mangled _Z<len><entry> form clang emits for a plain
// __global__ definition.
bool symbol_matches_entry(const std::string &symbol, const std::string &entry);

}  // namespace vharness
