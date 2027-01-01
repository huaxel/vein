#pragma once
#include <cstddef>
#include <string>

#include "../include/vein_candidate_abi.h"
#include "check.h"

namespace vharness {

// Candidate code runs in a supervised child process. The parent owns the oracle,
// the comparison, and the verdict, so a candidate can only produce wrong output,
// crash, hang, or lie about having run; it cannot corrupt the judge.
//
// The worker persists across cases on purpose: a per-call fork would erase
// static state and hide real bugs (a result cache keyed by shape, a reduction
// order that depends on a call counter). Persistence is what keeps those
// observable while the address space stays separate.
enum class ChildExit {
  Normal,
  ExitedNonZero,
  Signalled,
  Timeout,
  ForkFailed,
};

struct ChildRun {
  ChildExit exit = ChildExit::ForkFailed;
  int code = 0;  // exit status, or signal number when Signalled
  std::string detail;
};

const char *child_exit_name(ChildExit e);

class IsolatedWorker {
 public:
  bool start(vein_entry_fn entry, std::string &err);
  void stop();
  bool alive() const { return pid_ > 0 && sock_ >= 0; }

  // Allocate the shared arenas BEFORE the child starts: a child cannot see a
  // mapping made after fork, so every buffer it will ever touch must exist at
  // spawn time and be reused afterwards.
  bool configure(size_t max_a, size_t max_b, size_t max_out, std::string &err);
  float *a_arena() const { return arena_a_.data; }
  float *b_arena() const { return arena_b_.data; }
  GuardedBuffer *out_buffer() { return &arena_out_; }
  size_t a_capacity() const { return a_cap_; }
  size_t b_capacity() const { return b_cap_; }
  size_t out_capacity() const { return out_cap_; }

  ChildRun call(const vein_call &args, int timeout_ms);
  ~IsolatedWorker() { stop(); }

  IsolatedWorker() = default;
  IsolatedWorker(const IsolatedWorker &) = delete;
  IsolatedWorker &operator=(const IsolatedWorker &) = delete;

 private:
  bool spawn(std::string &err);
  ChildRun harvest(int status);

  vein_entry_fn entry_ = nullptr;
  pid_t pid_ = -1;
  int sock_ = -1;
  GuardedBuffer arena_a_;
  GuardedBuffer arena_b_;
  GuardedBuffer arena_out_;
  size_t a_cap_ = 0;
  size_t b_cap_ = 0;
  size_t out_cap_ = 0;
};

}  // namespace vharness
