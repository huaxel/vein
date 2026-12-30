// Host-glue test for gufo_host/blood_ffn.hip.cpp: runs the same synthetic
// Q4_K gate/up + Q6_K down FFN through the mapped and panel dispatch paths and
// requires bit-identical slot outputs. Built and run by verify_pure.sh.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void* blood_ffn_ctx_new();
void blood_ffn_ctx_free(void*);
std::int32_t blood_moe_gated(void*, const void*, const void*, std::uint32_t, const void*,
                             const void*, std::uint32_t, const void*, const void*, const void*,
                             void*, std::uint64_t, std::uint64_t, hipStream_t);
std::int32_t blood_moe_down(void*, const void*, std::uint32_t, const void*, const void*,
                            std::uint32_t, const void*, const void*, void*, hipStream_t);
}

namespace {

std::uint64_t next(std::uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

std::uint32_t gen(std::uint64_t& s) { return std::uint32_t(next(s) >> 32); }

std::uint16_t f2h(float f) {
  __half h = __float2half(f);
  std::uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

std::vector<std::int32_t> make_tiles(const std::vector<std::int32_t>& bounds, std::size_t experts) {
  std::vector<std::int32_t> tiles;
  for (std::size_t e = 0; e < experts; ++e) {
    const std::size_t rows = std::size_t(bounds[e + 1] - bounds[e]);
    const std::size_t n_tiles = (rows + 127) / 128;
    for (std::size_t j = 0; j < n_tiles; ++j)
      tiles.push_back(std::int32_t(e | (std::int32_t(j) << 16)));
  }
  return tiles;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s MAPPED_DIR PANEL_DIR\n", argv[0]);
    return 2;
  }
  const char* mapped = argv[1];
  const char* panel = argv[2];
  const std::size_t experts = 2, top_k = 2, tokens = 20, hidden = 2048, inter = 512;
  const std::size_t gu_row_bytes = (hidden / 256) * 144;
  const std::size_t down_row_bytes = (inter / 256) * 210;
  const std::size_t slots = tokens * top_k;

  std::uint64_t seed = 0x13579bdf;
  std::vector<std::uint32_t> counts(experts, 0);
  std::vector<std::vector<std::int32_t>> choices(tokens);
  for (std::size_t t = 0; t < tokens; ++t) {
    auto& ch = choices[t];
    while (ch.size() < top_k) {
      const std::int32_t e = std::int32_t(gen(seed) % experts);
      if (std::find(ch.begin(), ch.end(), e) != ch.end()) continue;
      ch.push_back(e);
      ++counts[std::size_t(e)];
    }
  }
  std::vector<std::int32_t> bounds(experts + 1, 0);
  for (std::size_t e = 0; e < experts; ++e) {
    std::size_t rows = (std::size_t(counts[e]) + 15) / 16 * 16;
    if (rows == 0) rows = 16;
    bounds[e + 1] = bounds[e] + std::int32_t(rows);
  }
  const std::size_t pad = std::size_t(bounds[experts]);
  std::vector<std::int32_t> row_token(pad, -1), rows_slot(pad, -1), rows_pair_in(pad, -1);
  std::vector<std::uint32_t> fill(experts, 0), seen(tokens, 0);
  std::vector<std::uint16_t> x(tokens * hidden);
  for (auto& v : x) v = f2h(float(int(gen(seed) & 63) - 32) / 64.0f);
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::int32_t e : choices[t]) {
      const std::size_t row = std::size_t(bounds[std::size_t(e)]) + fill[std::size_t(e)]++;
      row_token[row] = std::int32_t(t);
      rows_pair_in[row] = std::int32_t(t);
    }
  }
  for (std::size_t row = 0; row < pad; ++row) {
    if (row_token[row] < 0) continue;
    const std::int32_t t = row_token[row];
    rows_slot[row] = std::int32_t(std::size_t(t) * top_k + seen[std::size_t(t)]++);
  }

  std::vector<std::uint8_t> gate(experts * inter * gu_row_bytes);
  std::vector<std::uint8_t> up(experts * inter * gu_row_bytes);
  std::vector<std::uint8_t> down(experts * hidden * down_row_bytes);
  for (auto& v : gate) v = std::uint8_t(gen(seed));
  for (auto& v : up) v = std::uint8_t(gen(seed));
  for (auto& v : down) v = std::uint8_t(gen(seed));
  auto fix = [&](std::vector<std::uint8_t>& w, std::size_t rows, std::size_t rb,
                 std::size_t bb, bool q6) {
    for (std::size_t e = 0; e < experts; ++e)
      for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t q = 0; q < rb / bb; ++q) {
          std::uint8_t* p = &w[((e * rows + r) * rb) + q * bb];
          const std::uint16_t d = f2h(0.008f);
          if (q6) {
            std::memcpy(p + 208, &d, 2);
          } else {
            const std::uint16_t dm = f2h(0.005f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
          }
        }
  };
  fix(gate, inter, gu_row_bytes, 144, false);
  fix(up, inter, gu_row_bytes, 144, false);
  fix(down, hidden, down_row_bytes, 210, true);

  const auto tiles = make_tiles(bounds, experts);
  const std::size_t n_tiles = tiles.size();
  std::uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
  std::uint16_t *dx = nullptr, *dmid = nullptr, *dout = nullptr;
  std::int32_t *dtiles = nullptr, *dbounds = nullptr, *drip = nullptr, *drs = nullptr;
  auto ok = [](hipError_t e, const char* what) {
    if (e != hipSuccess) {
      std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e));
      return false;
    }
    return true;
  };
  if (!ok(hipMalloc(&dg, gate.size()), "malloc gate") ||
      !ok(hipMalloc(&du, up.size()), "malloc up") ||
      !ok(hipMalloc(&dd, down.size()), "malloc down") ||
      !ok(hipMalloc(&dx, x.size() * 2), "malloc x") ||
      !ok(hipMalloc(&dtiles, n_tiles * 4), "malloc tiles") ||
      !ok(hipMalloc(&dbounds, bounds.size() * 4), "malloc bounds") ||
      !ok(hipMalloc(&drip, pad * 4), "malloc rows_pair") ||
      !ok(hipMalloc(&drs, pad * 4), "malloc rows_slot") ||
      !ok(hipMalloc(&dmid, std::max<std::size_t>(slots * inter * 2, pad * inter * 2)),
          "malloc mid") ||
      !ok(hipMalloc(&dout, slots * hidden * 2), "malloc out"))
    return 1;
  if (!ok(hipMemcpy(dg, gate.data(), gate.size(), hipMemcpyHostToDevice), "h2d gate") ||
      !ok(hipMemcpy(du, up.data(), up.size(), hipMemcpyHostToDevice), "h2d up") ||
      !ok(hipMemcpy(dd, down.data(), down.size(), hipMemcpyHostToDevice), "h2d down") ||
      !ok(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "h2d x") ||
      !ok(hipMemcpy(dtiles, tiles.data(), tiles.size() * 4, hipMemcpyHostToDevice), "h2d tiles") ||
      !ok(hipMemcpy(dbounds, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice),
          "h2d bounds") ||
      !ok(hipMemcpy(drip, rows_pair_in.data(), pad * 4, hipMemcpyHostToDevice), "h2d rows_pair") ||
      !ok(hipMemcpy(drs, rows_slot.data(), pad * 4, hipMemcpyHostToDevice), "h2d rows_slot"))
    return 1;

  auto run = [&](const char* dir, std::vector<std::uint16_t>& y) -> bool {
    if (std::strcmp(dir, "-") != 0) {
      setenv("VEIN_BLOOD_FFN_DIR", dir, 1);
    } else {
      unsetenv("VEIN_BLOOD_FFN_DIR");
    }
    void* ctx = blood_ffn_ctx_new();
    if (ctx == nullptr) {
      std::fprintf(stderr, "ctx_new failed for %s\n", dir);
      return false;
    }
    const std::int32_t rc_g = blood_moe_gated(
        ctx, dg, du, 12, dx, dtiles, std::uint32_t(n_tiles), dbounds, drip, drs,
        dmid, inter, hidden, nullptr);
    if (rc_g != 0) {
      std::fprintf(stderr, "gated rc=%d dir=%s\n", rc_g, dir);
      blood_ffn_ctx_free(ctx);
      return false;
    }
    const std::int32_t rc_d = blood_moe_down(
        ctx, dd, 14, dmid, dtiles, std::uint32_t(n_tiles), dbounds, drs, dout, nullptr);
    if (rc_d != 0) {
      std::fprintf(stderr, "down rc=%d dir=%s\n", rc_d, dir);
      blood_ffn_ctx_free(ctx);
      return false;
    }
    if (!ok(hipDeviceSynchronize(), "sync")) {
      blood_ffn_ctx_free(ctx);
      return false;
    }
    y.resize(slots * hidden);
    if (!ok(hipMemcpy(y.data(), dout, y.size() * 2, hipMemcpyDeviceToHost), "d2h")) {
      blood_ffn_ctx_free(ctx);
      return false;
    }
    blood_ffn_ctx_free(ctx);
    return true;
  };

  auto release = [&]() {
    (void)hipFree(dg); (void)hipFree(du); (void)hipFree(dd); (void)hipFree(dx);
    (void)hipFree(dtiles); (void)hipFree(dbounds); (void)hipFree(drip); (void)hipFree(drs);
    (void)hipFree(dmid); (void)hipFree(dout);
  };
  std::vector<std::uint16_t> ym, yp;
  if (!run(mapped, ym) || !run(panel, yp)) {
    release();
    return 1;
  }
  std::size_t bad = 0;
  std::size_t first = std::size_t(-1);
  for (std::size_t i = 0; i < ym.size(); ++i) {
    if (ym[i] != yp[i]) {
      ++bad;
      if (first == std::size_t(-1)) first = i;
    }
  }
  std::printf("ffn host mapped vs panel: slots=%zu bad=%zu %s\n", slots, bad,
              bad == 0 ? "PASS" : "FAIL");
  if (bad != 0 && first != std::size_t(-1))
    std::printf("  first bad slot=%zu feat=%zu mapped=%04x panel=%04x\n",
                first / hidden, first % hidden, ym[first], yp[first]);
  release();
  return bad == 0 ? 0 : 1;
}
