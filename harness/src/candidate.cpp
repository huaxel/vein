#include "candidate.h"

#include <dlfcn.h>

namespace vharness {

bool Candidate::load(const Contract &c, std::string &err) {
  unload();
  path = c.artifact.empty() ? c.path : c.artifact;
  dlerror();
  handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    const char *e = dlerror();
    err = "dlopen " + path + " failed: " + (e ? e : "unknown error");
    return false;
  }
  void *abi = dlsym(handle, "vein_abi_version");
  if (!abi) {
    err = path + ": missing vein_abi_version symbol";
    unload();
    return false;
  }
  typedef const char *(*abi_fn)(void);
  const char *version = reinterpret_cast<abi_fn>(abi)();
  if (!version || std::string(version) != VEIN_ABI_VERSION) {
    err = path + ": ABI version mismatch (got '" +
          (version ? std::string(version) : std::string("<null>")) +
          "', want '" VEIN_ABI_VERSION "')";
    unload();
    return false;
  }
  dlerror();
  void *sym = dlsym(handle, c.entry.c_str());
  if (!sym) {
    const char *e = dlerror();
    err = path + ": missing entry '" + c.entry + "': " + (e ? e : "unknown");
    unload();
    return false;
  }
  entry = reinterpret_cast<vein_entry_fn>(sym);
  return true;
}

void Candidate::unload() {
  if (handle) {
    dlclose(handle);
    handle = nullptr;
  }
  entry = nullptr;
}

}  // namespace vharness
