#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace vhash {

struct Sha256 {
  uint32_t h[8];
  uint64_t len = 0;
  unsigned char buf[64];
  size_t buf_len = 0;
  Sha256();
  void update(const void *data, size_t n);
  void final(unsigned char out[32]);
};

std::string sha256_hex(const std::string &data);
std::string hmac_sha256_hex(const std::string &key, const std::string &msg);

}  // namespace vhash
