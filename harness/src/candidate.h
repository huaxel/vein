#pragma once
#include <string>

#include "../include/vein_candidate_abi.h"
#include "contract.h"

namespace vharness {

// Loads a candidate artifact (CPU plugin today; Metal/ROCm adapters add device
// handles behind the same interface) and exposes only the contract's entry.
struct Candidate {
  void *handle = nullptr;
  vein_entry_fn entry = nullptr;
  std::string path;

  bool load(const Contract &c, std::string &err);
  void unload();
  ~Candidate() { unload(); }
  Candidate() = default;
  Candidate(const Candidate &) = delete;
  Candidate &operator=(const Candidate &) = delete;
};

}  // namespace vharness
