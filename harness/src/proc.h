#pragma once
#include <string>
#include <vector>

namespace vharness {

// Run argv with a hard timeout; capture stdout+stderr. Returns the exit code,
// or -1 when the timeout fired (the child's process group is killed).
int run_capture(const std::vector<std::string> &argv, int timeout_seconds,
                std::string &output, std::string &err);

}  // namespace vharness
