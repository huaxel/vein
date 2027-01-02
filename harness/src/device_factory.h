#pragma once
#include <memory>
#include <string>

#include "device_runner.h"

namespace vharness {

// Construct the runner for a device backend, or nullptr for a host backend.
// Callers own the result.
std::unique_ptr<DeviceRunner> make_device_runner(const std::string &backend);

// Device presence, name, and denormal behaviour for a backend, without
// preparing a kernel. A backend that was not built into this binary answers
// false.
bool device_available(const std::string &backend);
std::string device_name(const std::string &backend);
bool device_subnormals_preserved(const std::string &backend);
// 1 preserved, 0 flushed, -1 not measurable. Only 0 justifies a target-mismatch
// verdict against a contract that demands denormals.
int device_subnormal_state(const std::string &backend, std::string &detail);

}  // namespace vharness
