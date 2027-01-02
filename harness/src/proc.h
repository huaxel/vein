#pragma once
#include <string>
#include <vector>

namespace vharness {

// Run argv with a hard timeout; capture stdout+stderr. Returns the exit code,
// or -1 when the timeout fired (the child's process group is killed).
int run_capture(const std::vector<std::string> &argv, int timeout_seconds,
                std::string &output, std::string &err);

// Same, with extra "NAME=value" entries in the child's environment. Used for the
// device compilers, which need ROCM_PATH and HIP_DEVICE_LIB_PATH.
int run_capture_env(const std::vector<std::string> &argv,
                    const std::vector<std::string> &env, int timeout_seconds,
                    std::string &output, std::string &err);

}  // namespace vharness
