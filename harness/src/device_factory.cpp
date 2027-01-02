#include "device_factory.h"

#include "metal_backend.h"
#include "rocm_backend.h"

namespace vharness {

std::unique_ptr<DeviceRunner> make_device_runner(const std::string &backend) {
  if (backend == "metal") {
    return std::unique_ptr<DeviceRunner>(new MetalRunner());
  }
  if (backend == "rocm") {
    return std::unique_ptr<DeviceRunner>(new RocmRunner());
  }
  return nullptr;
}

bool device_available(const std::string &backend) {
  if (backend == "metal") return metal_available();
  if (backend == "rocm") return rocm_available();
  return false;
}

std::string device_name(const std::string &backend) {
  if (backend == "metal") return metal_device_name();
  if (backend == "rocm") return rocm_device_name();
  return std::string();
}

bool device_subnormals_preserved(const std::string &backend) {
  if (backend == "metal") return metal_subnormals_preserved();
  if (backend == "rocm") return rocm_subnormals_preserved();
  return false;
}

int device_subnormal_state(const std::string &backend, std::string &detail) {
  if (backend == "rocm") return rocm_subnormal_probe(detail);
  // Metal exposes no probe of its own beyond the empirical one.
  detail.clear();
  return device_subnormals_preserved(backend) ? 1 : 0;
}

}  // namespace vharness
