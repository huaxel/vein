// Optional Blood GPU MoE FFN prefill path (env-gated by VEIN_BLOOD_FFN_DIR).
// Loads compiled .hsaco modules from VEIN_BLOOD_FFN_DIR:
//   - q4kf16_moe_gate_up_swiglu_h.hsaco (paired Q4_K gate+up+SwiGLU -> F16 [pad, 512])
//       inline `rows_in` gather: reads full token matrix `b[rows_in[col]]`
//   - q5kf16_moe_wmma_h.hsaco           (Q5_K down -> F16 [slot, 2048] via rows_out scatter)
//   - q6kf16_moe_wmma_h.hsaco           (Q6_K down -> F16 [slot, 2048] via rows_out scatter)
//
// Zero host-device sync per layer: n_tiles * 128 is a guaranteed upper bound on
// bounds[kExperts], and the kernels only use `n` for bounds checks (never as a stride).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

#include "shim_abi.h"

namespace {

constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kInter = 512;

struct BloodFfnState {
  int init_state = 0;  // 0 = uninitialized, 1 = ready, -1 = disabled/failed
  hipModule_t mod_gate = nullptr;
  hipModule_t mod_q5_gate = nullptr;
  hipModule_t mod_q5 = nullptr;
  hipModule_t mod_q6 = nullptr;
  hipModule_t mod_gate_panel = nullptr;
  hipModule_t mod_q5_gate_panel = nullptr;
  hipModule_t mod_q5_panel = nullptr;
  hipModule_t mod_q6_panel = nullptr;
  hipFunction_t fn_gate = nullptr;
  hipFunction_t fn_q5_gate = nullptr;
  hipFunction_t fn_q5 = nullptr;
  hipFunction_t fn_q6 = nullptr;
  hipFunction_t fn_gate_panel = nullptr;
  hipFunction_t fn_q5_gate_panel = nullptr;
  hipFunction_t fn_q5_panel = nullptr;
  hipFunction_t fn_q6_panel = nullptr;
  bool have_q5_gate = false;
  bool use_panel = false;

  __half* uppad = nullptr;
  std::size_t cap_rows = 0;

  // Handoff state from blood_moe_gated to blood_moe_down within the same layer.
  bool active = false;
  const void* up_tag = nullptr;
  const void* tiles = nullptr;
  const void* bounds = nullptr;
  std::uint32_t n_tiles = 0;
  std::int32_t n_cap = 0;

  // Optional HIP event profiling (VEIN_BLOOD_FFN_PROFILE=1).
  int prof_init = 0;
  bool prof = false;
  hipEvent_t ev0 = nullptr;
  hipEvent_t ev1 = nullptr;
  double gate_ms = 0.0;
  double q5_ms = 0.0;
  double q6_ms = 0.0;
  std::uint64_t n_gate = 0;
  std::uint64_t n_q5 = 0;
  std::uint64_t n_q6 = 0;
  double gufo_gate_ms = 0.0;
  double gufo_q5_ms = 0.0;
  double gufo_q6_ms = 0.0;
  std::uint64_t n_gufo_gate = 0;
  std::uint64_t n_gufo_q5 = 0;
  std::uint64_t n_gufo_q6 = 0;
};

BloodFfnState g_blood;

void UnloadPanel() {
  for (hipModule_t* m : {&g_blood.mod_gate_panel, &g_blood.mod_q5_gate_panel,
                         &g_blood.mod_q5_panel, &g_blood.mod_q6_panel}) {
    if (*m != nullptr) {
      (void)hipModuleUnload(*m);
      *m = nullptr;
    }
  }
  g_blood.fn_gate_panel = nullptr;
  g_blood.fn_q5_gate_panel = nullptr;
  g_blood.fn_q5_panel = nullptr;
  g_blood.fn_q6_panel = nullptr;
  g_blood.use_panel = false;
}

void Cleanup() {
  if (g_blood.uppad != nullptr) {
    (void)hipFree(g_blood.uppad);
    g_blood.uppad = nullptr;
  }
  if (g_blood.ev0 != nullptr) {
    (void)hipEventDestroy(g_blood.ev0);
    g_blood.ev0 = nullptr;
  }
  if (g_blood.ev1 != nullptr) {
    (void)hipEventDestroy(g_blood.ev1);
    g_blood.ev1 = nullptr;
  }
  for (hipModule_t* m : {&g_blood.mod_gate, &g_blood.mod_q5_gate, &g_blood.mod_q5,
                         &g_blood.mod_q6}) {
    if (*m != nullptr) {
      (void)hipModuleUnload(*m);
      *m = nullptr;
    }
  }
  UnloadPanel();
  g_blood.fn_gate = nullptr;
  g_blood.fn_q5_gate = nullptr;
  g_blood.fn_q5 = nullptr;
  g_blood.fn_q6 = nullptr;
  g_blood.have_q5_gate = false;
  g_blood.cap_rows = 0;
}

void PrintProfile() {
  if (g_blood.n_gate > 0) {
    std::fprintf(stderr,
                 "[blood_ffn profile] calls=%llu gate=%.2f ms (%.3f/call) q5(%llu)=%.2f ms "
                 "(%.3f/call) q6(%llu)=%.2f ms (%.3f/call) total=%.2f ms\n",
                 static_cast<unsigned long long>(g_blood.n_gate), g_blood.gate_ms,
                 g_blood.gate_ms / g_blood.n_gate, static_cast<unsigned long long>(g_blood.n_q5),
                 g_blood.q5_ms, g_blood.n_q5 ? g_blood.q5_ms / g_blood.n_q5 : 0.0,
                 static_cast<unsigned long long>(g_blood.n_q6), g_blood.q6_ms,
                 g_blood.n_q6 ? g_blood.q6_ms / g_blood.n_q6 : 0.0,
                 g_blood.gate_ms + g_blood.q5_ms + g_blood.q6_ms);
  }
  if (g_blood.n_gufo_gate > 0) {
    std::fprintf(stderr,
                 "[gufo_ffn profile]  calls=%llu gate=%.2f ms (%.3f/call) q5(%llu)=%.2f ms "
                 "(%.3f/call) q6(%llu)=%.2f ms (%.3f/call) total=%.2f ms\n",
                 static_cast<unsigned long long>(g_blood.n_gufo_gate), g_blood.gufo_gate_ms,
                 g_blood.gufo_gate_ms / g_blood.n_gufo_gate,
                 static_cast<unsigned long long>(g_blood.n_gufo_q5), g_blood.gufo_q5_ms,
                 g_blood.n_gufo_q5 ? g_blood.gufo_q5_ms / g_blood.n_gufo_q5 : 0.0,
                 static_cast<unsigned long long>(g_blood.n_gufo_q6), g_blood.gufo_q6_ms,
                 g_blood.n_gufo_q6 ? g_blood.gufo_q6_ms / g_blood.n_gufo_q6 : 0.0,
                 g_blood.gufo_gate_ms + g_blood.gufo_q5_ms + g_blood.gufo_q6_ms);
  }
}

bool ProfOn() {
  if (g_blood.prof_init == 0) {
    g_blood.prof_init = 1;
    const char* p = std::getenv("VEIN_BLOOD_FFN_PROFILE");
    if (p && p[0] != '\0' && p[0] != '0') {
      if (hipEventCreate(&g_blood.ev0) == hipSuccess &&
          hipEventCreate(&g_blood.ev1) == hipSuccess) {
        g_blood.prof = true;
        std::atexit(PrintProfile);
      } else {
        if (g_blood.ev0 != nullptr) {
          (void)hipEventDestroy(g_blood.ev0);
          g_blood.ev0 = nullptr;
        }
        if (g_blood.ev1 != nullptr) {
          (void)hipEventDestroy(g_blood.ev1);
          g_blood.ev1 = nullptr;
        }
      }
    }
  }
  return g_blood.prof;
}

bool LoadKernel(const std::string& path, const char* sym, hipModule_t* mod, hipFunction_t* fn,
                bool quiet = false) {
  hipError_t e = hipModuleLoad(mod, path.c_str());
  if (e != hipSuccess) {
    if (!quiet) {
      std::fprintf(stderr, "blood_ffn: hipModuleLoad(%s) failed: %s\n", path.c_str(),
                   hipGetErrorString(e));
    }
    (void)hipGetLastError();
    return false;
  }
  e = hipModuleGetFunction(fn, *mod, sym);
  if (e != hipSuccess) {
    if (!quiet) {
      std::fprintf(stderr, "blood_ffn: hipModuleGetFunction(%s, %s) failed: %s\n", path.c_str(), sym,
                   hipGetErrorString(e));
    }
    (void)hipModuleUnload(*mod);
    *mod = nullptr;
    *fn = nullptr;
    (void)hipGetLastError();
    return false;
  }
  return true;
}

// Reads the kernel's kernarg_segment_size from the AMDGPU .note msgpack metadata.
// Returns -1 if not found or unreadable.
int ReadKernargSize(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    return -1;
  }
  std::vector<unsigned char> buf(65536);
  const std::size_t n = std::fread(buf.data(), 1, buf.size(), f);
  std::fclose(f);
  if (n == 0) {
    return -1;
  }
  static const char kKey[] = "kernarg_segment_size";
  const std::size_t klen = sizeof(kKey) - 1;
  for (std::size_t i = 0; i + klen < n; ++i) {
    bool match = true;
    for (std::size_t j = 0; j < klen; ++j) {
      if (buf[i + j] != static_cast<unsigned char>(kKey[j])) {
        match = false;
        break;
      }
    }
    if (!match) {
      continue;
    }
    const std::size_t v = i + klen;
    if (v >= n) {
      return -1;
    }
    const unsigned char b = buf[v];
    if (b <= 0x7fu) {
      return static_cast<int>(b);
    }
    if (b == 0xccu && v + 1 < n) {
      return static_cast<int>(buf[v + 1]);
    }
    if (b == 0xcdu && v + 2 < n) {
      return static_cast<int>(buf[v + 1]) | (static_cast<int>(buf[v + 2]) << 8);
    }
    if (b == 0xceu && v + 4 < n) {
      return static_cast<int>(buf[v + 1]) | (static_cast<int>(buf[v + 2]) << 8) |
             (static_cast<int>(buf[v + 3]) << 16) | (static_cast<int>(buf[v + 4]) << 24);
    }
    return -1;
  }
  return -1;
}

bool CheckAbi(const std::string& path, int want, const char* what) {
  const int got = ReadKernargSize(path);
  if (got != want) {
    std::fprintf(stderr,
                 "blood_ffn: %s has kernarg size %d, expected %d (incompatible Blood kernel ABI; "
                 "rebuild with blood_gpu/build.sh); disabling Blood FFN\n",
                 what, got, want);
    return false;
  }
  return true;
}

bool EnsureInit() {
  if (g_blood.init_state != 0) {
    return g_blood.init_state == 1;
  }
  const char* dir = std::getenv("VEIN_BLOOD_FFN_DIR");
  if (!dir || dir[0] == '\0') {
    g_blood.init_state = -1;
    return false;
  }
  const std::string base(dir);
  // Validate the slot-mapped kernel ABI (gate: 8 ptrs + 3 i32 = 76 B;
  // down: 7 ptrs + 3 i32 = 68 B) before loading, so stale .hsaco dirs fall
  // back to Gufo instead of launching with a mismatched kernarg buffer.
  if (!CheckAbi(base + "/q4kf16_moe_gate_up_swiglu_h.hsaco", 76, "q4kf16_moe_gate_up_swiglu_h") ||
      !CheckAbi(base + "/q5kf16_moe_wmma_h.hsaco", 68, "q5kf16_moe_wmma_h") ||
      !CheckAbi(base + "/q6kf16_moe_wmma_h.hsaco", 68, "q6kf16_moe_wmma_h")) {
    g_blood.init_state = -1;
    return false;
  }
  if (!LoadKernel(base + "/q4kf16_moe_gate_up_swiglu_h.hsaco",
                  "k_q4kf16_moe_gate_up_swiglu_h_kernel", &g_blood.mod_gate, &g_blood.fn_gate) ||
      !LoadKernel(base + "/q5kf16_moe_wmma_h.hsaco", "k_q5kf16_moe_wmma_h_kernel",
                  &g_blood.mod_q5, &g_blood.fn_q5) ||
      !LoadKernel(base + "/q6kf16_moe_wmma_h.hsaco", "k_q6kf16_moe_wmma_h_kernel",
                  &g_blood.mod_q6, &g_blood.fn_q6)) {
    Cleanup();
    g_blood.init_state = -1;
    return false;
  }
  const std::string q5_gate = base + "/q5kf16_moe_gate_up_swiglu_h.hsaco";
  const int q5_gate_abi = ReadKernargSize(q5_gate);
  if (q5_gate_abi == 76) {
    g_blood.have_q5_gate = LoadKernel(q5_gate, "k_q5kf16_moe_gate_up_swiglu_h_kernel",
                                      &g_blood.mod_q5_gate, &g_blood.fn_q5_gate, true);
    if (!g_blood.have_q5_gate) {
      std::fprintf(stderr,
                   "blood_ffn: q5kf16_moe_gate_up_swiglu_h module failed to load; Q5_K gate "
                   "layers fall back to Gufo\n");
    }
  } else if (q5_gate_abi < 0) {
    std::fprintf(stderr,
                 "blood_ffn: optional q5kf16_moe_gate_up_swiglu_h.hsaco absent; Q5_K gate layers "
                 "fall back to Gufo\n");
  } else {
    std::fprintf(stderr,
                 "blood_ffn: q5kf16_moe_gate_up_swiglu_h.hsaco has kernarg size %d, expected 76 "
                 "(incompatible Blood kernel ABI; rebuild with blood_gpu/build.sh); Q5_K gate "
                 "layers fall back to Gufo\n",
                 q5_gate_abi);
  }
  // Optional in-place expert-order panel path: gate writes panels into uppad,
  // down reads panels without a slot map and scatters F16 output to slots.
  const bool panel_ok =
      ReadKernargSize(base + "/q4kf16_moe_gate_up_panel_h.hsaco") == 76 &&
      ReadKernargSize(base + "/q5kf16_moe_gate_up_panel_h.hsaco") == 76 &&
      ReadKernargSize(base + "/q5kf16_moe_panel_h.hsaco") == 68 &&
      ReadKernargSize(base + "/q6kf16_moe_panel_h.hsaco") == 68 &&
      LoadKernel(base + "/q4kf16_moe_gate_up_panel_h.hsaco",
                 "k_q4kf16_moe_gate_up_panel_h_kernel", &g_blood.mod_gate_panel,
                 &g_blood.fn_gate_panel, true) &&
      LoadKernel(base + "/q5kf16_moe_gate_up_panel_h.hsaco",
                 "k_q5kf16_moe_gate_up_panel_h_kernel", &g_blood.mod_q5_gate_panel,
                 &g_blood.fn_q5_gate_panel, true) &&
      LoadKernel(base + "/q5kf16_moe_panel_h.hsaco", "k_q5kf16_moe_panel_h_kernel",
                 &g_blood.mod_q5_panel, &g_blood.fn_q5_panel, true) &&
      LoadKernel(base + "/q6kf16_moe_panel_h.hsaco", "k_q6kf16_moe_panel_h_kernel",
                 &g_blood.mod_q6_panel, &g_blood.fn_q6_panel, true);
  if (panel_ok) {
    g_blood.use_panel = true;
  } else {
    UnloadPanel();
  }
  g_blood.init_state = 1;
  std::atexit(Cleanup);
  return true;
}

bool EnsureCapacity(std::size_t rows) {
  if (rows <= g_blood.cap_rows) {
    return true;
  }
  if (g_blood.uppad) {
    (void)hipFree(g_blood.uppad);
    g_blood.uppad = nullptr;
  }
  g_blood.cap_rows = 0;
  if (hipMalloc(&g_blood.uppad, rows * kInter * sizeof(__half)) != hipSuccess) {
    return false;
  }
  g_blood.cap_rows = rows;
  return true;
}

struct GatePairMappedArgs {
  const void* ag;
  const void* au;
  const void* b;
  void* y;
  const void* tiles;
  const void* bounds;
  const void* rows_in;
  const void* rows_out;
  std::int32_t m;
  std::int32_t n;
  std::int32_t k;
};

struct DownScatterInArgs {
  const void* a;
  const void* b;
  void* y;
  const void* tiles;
  const void* bounds;
  const void* rows_in;
  const void* rows_out;
  std::int32_t m;
  std::int32_t n;
  std::int32_t k;
};

}  // namespace

extern "C" {

// Returns 0 if handled by Blood FFN, -1 to fall back to Gufo.
std::int32_t blood_moe_gated(const void* gate, const void* up, std::uint32_t ggml_type,
                             const void* x, const void* tiles, std::uint32_t n_tiles,
                             const void* bounds, const void* rows_token, const void* rows_slot,
                             void* out, std::uint64_t m, std::uint64_t k, hipStream_t stream) {
  g_blood.active = false;
  if (!EnsureInit()) {
    return -1;
  }
  hipFunction_t gate_fn = nullptr;
  if (g_blood.use_panel) {
    if (ggml_type == 12u) {
      gate_fn = g_blood.fn_gate_panel;
    } else if (ggml_type == 13u) {
      gate_fn = g_blood.fn_q5_gate_panel;
    } else {
      return -1;
    }
  } else if (ggml_type == 12u) {
    gate_fn = g_blood.fn_gate;
  } else if (ggml_type == 13u && g_blood.have_q5_gate) {
    gate_fn = g_blood.fn_q5_gate;
  } else {
    return -1;
  }
  if (m != kInter || k != kHidden || n_tiles == 0) {
    return -1;
  }
  const std::size_t n_cap = static_cast<std::size_t>(n_tiles) * 128u;
  if (!EnsureCapacity(n_cap)) {
    return -1;
  }

  GatePairMappedArgs args{gate,
                          up,
                          x,
                          g_blood.uppad,
                          tiles,
                          bounds,
                          rows_token,
                          rows_slot,
                          static_cast<std::int32_t>(m),
                          static_cast<std::int32_t>(n_cap),
                          static_cast<std::int32_t>(k)};
  std::size_t arg_sz = 76;  // 8 pointers + 3 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const bool prof = ProfOn();
  if (prof) {
    (void)hipEventRecord(g_blood.ev0, stream);
  }
  const unsigned gx = static_cast<unsigned>((m + 63) / 64);
  const hipError_t e =
      hipModuleLaunchKernel(gate_fn, gx, n_tiles, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_ffn: gate launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  if (prof) {
    (void)hipEventRecord(g_blood.ev1, stream);
    (void)hipEventSynchronize(g_blood.ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, g_blood.ev0, g_blood.ev1);
    g_blood.gate_ms += ms;
    g_blood.n_gate += 1;
  }

  g_blood.active = true;
  g_blood.up_tag = out;
  g_blood.tiles = tiles;
  g_blood.bounds = bounds;
  g_blood.n_tiles = n_tiles;
  g_blood.n_cap = static_cast<std::int32_t>(n_cap);
  return 0;
}

// Returns 0 if handled by Blood FFN, -1 to fall back to Gufo, -2 on hard error
// (blood_moe_gated consumed the input into uppad, so Gufo cannot read `x`).
std::int32_t blood_moe_down(const void* w, std::uint32_t ggml_type, const void* x,
                            const void* tiles, std::uint32_t n_tiles, const void* bounds,
                            const void* rows_slot, void* out, hipStream_t stream) {
  if (!g_blood.active) {
    return -1;
  }
  g_blood.active = false;
  if (x != g_blood.up_tag || tiles != g_blood.tiles || bounds != g_blood.bounds ||
      n_tiles != g_blood.n_tiles) {
    std::fprintf(stderr, "blood_ffn: moe_down handoff mismatch\n");
    return -2;
  }
  hipFunction_t fn = nullptr;
  if (g_blood.use_panel) {
    if (ggml_type == 13u) {
      fn = g_blood.fn_q5_panel;
    } else if (ggml_type == 14u) {
      fn = g_blood.fn_q6_panel;
    } else {
      std::fprintf(stderr, "blood_ffn: unsupported down ggml_type=%u\n", ggml_type);
      return -2;
    }
  } else if (ggml_type == 13u) {
    fn = g_blood.fn_q5;
  } else if (ggml_type == 14u) {
    fn = g_blood.fn_q6;
  } else {
    std::fprintf(stderr, "blood_ffn: unsupported down ggml_type=%u\n", ggml_type);
    return -2;
  }

  DownScatterInArgs args{w,
                         g_blood.uppad,
                         out,
                         tiles,
                         bounds,
                         g_blood.use_panel ? nullptr : rows_slot,
                         rows_slot,
                         static_cast<std::int32_t>(kHidden),
                         g_blood.n_cap,
                         static_cast<std::int32_t>(kInter)};
  std::size_t arg_sz = 68;  // 7 pointers + 3 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const bool prof = ProfOn();
  if (prof) {
    (void)hipEventRecord(g_blood.ev0, stream);
  }
  const unsigned gx = (kHidden + 127u) / 128u;
  const hipError_t e =
      hipModuleLaunchKernel(fn, gx, n_tiles, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_ffn: down launch failed: %s\n", hipGetErrorString(e));
    return -2;
  }
  if (prof) {
    (void)hipEventRecord(g_blood.ev1, stream);
    (void)hipEventSynchronize(g_blood.ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, g_blood.ev0, g_blood.ev1);
    if (ggml_type == 13u) {
      g_blood.q5_ms += ms;
      g_blood.n_q5 += 1;
    } else {
      g_blood.q6_ms += ms;
      g_blood.n_q6 += 1;
    }
  }
  return 0;
}

void blood_prof_gufo_begin(hipStream_t stream) {
  if (ProfOn()) {
    (void)hipEventRecord(g_blood.ev0, stream);
  }
}

void blood_prof_gufo_end(int kind, hipStream_t stream) {
  if (!ProfOn()) {
    return;
  }
  (void)hipEventRecord(g_blood.ev1, stream);
  (void)hipEventSynchronize(g_blood.ev1);
  float ms = 0.0f;
  (void)hipEventElapsedTime(&ms, g_blood.ev0, g_blood.ev1);
  if (kind == 0) {
    g_blood.gufo_gate_ms += ms;
    g_blood.n_gufo_gate += 1;
  } else if (kind == 13) {
    g_blood.gufo_q5_ms += ms;
    g_blood.n_gufo_q5 += 1;
  } else if (kind == 14) {
    g_blood.gufo_q6_ms += ms;
    g_blood.n_gufo_q6 += 1;
  }
}

}  // extern "C"
