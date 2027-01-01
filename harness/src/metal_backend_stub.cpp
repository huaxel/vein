// Non-Apple hosts: the Metal backend is not built, and every entry point says so
// instead of pretending a device exists.
#include "metal_backend.h"

namespace vharness {

bool metal_available() { return false; }
std::string metal_device_name() { return ""; }
bool metal_subnormals_preserved() { return false; }
const MetalKernelInfo &MetalRunner::info() const { return info_; }
MetalRunner::MetalRunner() {}
MetalRunner::~MetalRunner() {}

bool MetalRunner::prepare(const std::string &, const std::string &, int, bool,
                          std::string &err) {
  err = "Metal backend not built on this platform";
  return false;
}
bool MetalRunner::configure(int, long long, long long, long long, std::string &err) {
  err = "Metal backend not built on this platform";
  return false;
}
bool MetalRunner::upload(int, const float *, long long, const float *, long long,
                         std::string &err) {
  err = "Metal backend not built on this platform";
  return false;
}
bool MetalRunner::dispatch(int, int, int, int, float, int, int, std::string &err) {
  err = "Metal backend not built on this platform";
  return false;
}
bool MetalRunner::write_out(int, long long, const void *, long long, std::string &err) {
  err = "Metal backend not built on this platform";
  return false;
}
bool MetalRunner::read_back(int, int, long long, void *, long long, std::string &err) {
  err = "Metal backend not built on this platform";
  return false;
}
bool MetalRunner::download(int, float *, long long, std::string &err) {
  err = "Metal backend not built on this platform";
  return false;
}
double MetalRunner::last_gpu_ms() const { return 0.0; }

}  // namespace vharness
