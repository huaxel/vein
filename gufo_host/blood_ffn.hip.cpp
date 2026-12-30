// Optional Blood GPU MoE FFN prefill path.
// Loads compiled .hsaco modules from VEIN_BLOOD_FFN_DIR, kernels/ beside the executable,
// or the Blood BLDGPU01 table embedded in the host executable:
//   - q4kf16_moe_gate_up_swiglu_h.hsaco (paired Q4_K gate+up+SwiGLU -> F16 [pad, 512])
//       inline `rows_in` gather: reads full token matrix `b[rows_in[col]]`
//   - q5kf16_moe_wmma_h.hsaco           (Q5_K down -> F16 [slot, 2048] via rows_out scatter)
//   - q6kf16_moe_wmma_h.hsaco           (Q6_K down -> F16 [slot, 2048] via rows_out scatter)
//
// Zero host-device sync per layer: n_tiles * 128 is a guaranteed upper bound on
// bounds[kExperts], and the kernels only use `n` for bounds checks (never as a stride).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <string>
#include <vector>

#include "blood_hsaco_util.h"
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

std::mutex g_ctx_mu;
std::vector<BloodFfnState*> g_ctxs;

void Cleanup(BloodFfnState& s);
void PrintProfile(const BloodFfnState& s);

void PrintAllProfiles() {
  std::lock_guard<std::mutex> lock(g_ctx_mu);
  for (BloodFfnState* s : g_ctxs) {
    PrintProfile(*s);
  }
}

void CleanupAll() {
  std::lock_guard<std::mutex> lock(g_ctx_mu);
  for (BloodFfnState* s : g_ctxs) {
    Cleanup(*s);
  }
}

void RegisterAtexit() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::atexit(PrintAllProfiles);
    std::atexit(CleanupAll);
  });
}

void UnloadPanel(BloodFfnState& s) {
  for (hipModule_t* m : {&s.mod_gate_panel, &s.mod_q5_gate_panel,
                         &s.mod_q5_panel, &s.mod_q6_panel}) {
    if (*m != nullptr) {
      (void)hipModuleUnload(*m);
      *m = nullptr;
    }
  }
  s.fn_gate_panel = nullptr;
  s.fn_q5_gate_panel = nullptr;
  s.fn_q5_panel = nullptr;
  s.fn_q6_panel = nullptr;
  s.use_panel = false;
}

void Cleanup(BloodFfnState& s) {
  if (s.uppad != nullptr) {
    (void)hipFree(s.uppad);
    s.uppad = nullptr;
  }
  if (s.ev0 != nullptr) {
    (void)hipEventDestroy(s.ev0);
    s.ev0 = nullptr;
  }
  if (s.ev1 != nullptr) {
    (void)hipEventDestroy(s.ev1);
    s.ev1 = nullptr;
  }
  for (hipModule_t* m : {&s.mod_gate, &s.mod_q5_gate, &s.mod_q5,
                         &s.mod_q6}) {
    if (*m != nullptr) {
      (void)hipModuleUnload(*m);
      *m = nullptr;
    }
  }
  UnloadPanel(s);
  s.fn_gate = nullptr;
  s.fn_q5_gate = nullptr;
  s.fn_q5 = nullptr;
  s.fn_q6 = nullptr;
  s.have_q5_gate = false;
  s.cap_rows = 0;
}

void PrintProfile(const BloodFfnState& s) {
  if (s.n_gate > 0) {
    std::fprintf(stderr,
                 "[blood_ffn profile] calls=%llu gate=%.2f ms (%.3f/call) q5(%llu)=%.2f ms "
                 "(%.3f/call) q6(%llu)=%.2f ms (%.3f/call) total=%.2f ms\n",
                 static_cast<unsigned long long>(s.n_gate), s.gate_ms,
                 s.gate_ms / s.n_gate, static_cast<unsigned long long>(s.n_q5),
                 s.q5_ms, s.n_q5 ? s.q5_ms / s.n_q5 : 0.0,
                 static_cast<unsigned long long>(s.n_q6), s.q6_ms,
                 s.n_q6 ? s.q6_ms / s.n_q6 : 0.0,
                 s.gate_ms + s.q5_ms + s.q6_ms);
  }
  if (s.n_gufo_gate > 0) {
    std::fprintf(stderr,
                 "[gufo_ffn profile]  calls=%llu gate=%.2f ms (%.3f/call) q5(%llu)=%.2f ms "
                 "(%.3f/call) q6(%llu)=%.2f ms (%.3f/call) total=%.2f ms\n",
                 static_cast<unsigned long long>(s.n_gufo_gate), s.gufo_gate_ms,
                 s.gufo_gate_ms / s.n_gufo_gate,
                 static_cast<unsigned long long>(s.n_gufo_q5), s.gufo_q5_ms,
                 s.n_gufo_q5 ? s.gufo_q5_ms / s.n_gufo_q5 : 0.0,
                 static_cast<unsigned long long>(s.n_gufo_q6), s.gufo_q6_ms,
                 s.n_gufo_q6 ? s.gufo_q6_ms / s.n_gufo_q6 : 0.0,
                 s.gufo_gate_ms + s.gufo_q5_ms + s.gufo_q6_ms);
  }
}

bool ProfOn(BloodFfnState& s) {
  if (s.prof_init == 0) {
    s.prof_init = 1;
    const char* p = std::getenv("VEIN_BLOOD_FFN_PROFILE");
    if (p && p[0] != '\0' && p[0] != '0') {
      if (hipEventCreate(&s.ev0) == hipSuccess &&
          hipEventCreate(&s.ev1) == hipSuccess) {
        s.prof = true;
      } else {
        if (s.ev0 != nullptr) {
          (void)hipEventDestroy(s.ev0);
          s.ev0 = nullptr;
        }
        if (s.ev1 != nullptr) {
          (void)hipEventDestroy(s.ev1);
          s.ev1 = nullptr;
        }
      }
    }
  }
  return s.prof;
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

bool LoadKernelBytes(const char* name, const unsigned char* data, const char* sym,
                     hipModule_t* mod, hipFunction_t* fn, bool quiet = false) {
  hipError_t e = hipModuleLoadData(mod, data);
  if (e != hipSuccess) {
    if (!quiet) {
      std::fprintf(stderr, "blood_ffn: hipModuleLoadData(%s) failed: %s\n", name,
                   hipGetErrorString(e));
    }
    (void)hipGetLastError();
    return false;
  }
  e = hipModuleGetFunction(fn, *mod, sym);
  if (e != hipSuccess) {
    if (!quiet) {
      std::fprintf(stderr, "blood_ffn: hipModuleGetFunction(%s, %s) failed: %s\n", name, sym,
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

bool LoadKernelFor(const std::string& base, const char* name, const char* sym,
                   hipModule_t* mod, hipFunction_t* fn, bool quiet = false) {
  if (!base.empty()) {
    const std::string path = base + "/" + name;
    if (access(path.c_str(), R_OK) == 0) return LoadKernel(path, sym, mod, fn, quiet);
  }
  const unsigned char* data = nullptr;
  std::size_t len = 0;
  if (vein_blood::EmbeddedKernel(name, &data, &len)) {
    return LoadKernelBytes(name, data, sym, mod, fn, quiet);
  }
  if (!quiet) std::fprintf(stderr, "blood_ffn: kernel %s not found\n", name);
  return false;
}

bool CheckAbi(const std::string& base, const char* name, int want, const char* what) {
  const int got = vein_blood::KernelKernargSize(base, name);
  if (got != want) {
    std::fprintf(stderr,
                 "blood_ffn: %s has kernarg size %d, expected %d (incompatible Blood kernel ABI; "
                 "rebuild with blood_gpu/build_pure.sh); disabling Blood FFN\n",
                 what, got, want);
    return false;
  }
  return true;
}

bool EnsureInit(BloodFfnState& s) {
  if (s.init_state != 0) {
    return s.init_state == 1;
  }
  const std::string base = vein_blood::KernelDir("VEIN_BLOOD_FFN_DIR");
  if (base.empty() && !vein_blood::HasKernel(base, "q4kf16_moe_gate_up_swiglu_h.hsaco")) {
    s.init_state = -1;
    return false;
  }
  // Validate the slot-mapped kernel ABI (gate: 8 ptrs + 3 i32 = 76 B;
  // down: 7 ptrs + 3 i32 = 68 B) before loading, so stale .hsaco dirs fall
  // back to Gufo instead of launching with a mismatched kernarg buffer.
  if (!CheckAbi(base, "q4kf16_moe_gate_up_swiglu_h.hsaco", 76, "q4kf16_moe_gate_up_swiglu_h") ||
      !CheckAbi(base, "q5kf16_moe_wmma_h.hsaco", 68, "q5kf16_moe_wmma_h") ||
      !CheckAbi(base, "q6kf16_moe_wmma_h.hsaco", 68, "q6kf16_moe_wmma_h")) {
    s.init_state = -1;
    return false;
  }
  if (!LoadKernelFor(base, "q4kf16_moe_gate_up_swiglu_h.hsaco",
                     "k_q4kf16_moe_gate_up_swiglu_h_kernel", &s.mod_gate, &s.fn_gate) ||
      !LoadKernelFor(base, "q5kf16_moe_wmma_h.hsaco", "k_q5kf16_moe_wmma_h_kernel",
                     &s.mod_q5, &s.fn_q5) ||
      !LoadKernelFor(base, "q6kf16_moe_wmma_h.hsaco", "k_q6kf16_moe_wmma_h_kernel",
                     &s.mod_q6, &s.fn_q6)) {
    Cleanup(s);
    s.init_state = -1;
    return false;
  }
  const int q5_gate_abi = vein_blood::KernelKernargSize(base, "q5kf16_moe_gate_up_swiglu_h.hsaco");
  if (q5_gate_abi == 76) {
    s.have_q5_gate = LoadKernelFor(base, "q5kf16_moe_gate_up_swiglu_h.hsaco",
                                   "k_q5kf16_moe_gate_up_swiglu_h_kernel",
                                   &s.mod_q5_gate, &s.fn_q5_gate, true);
    if (!s.have_q5_gate) {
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
                 "(incompatible Blood kernel ABI; rebuild with blood_gpu/build_pure.sh); Q5_K gate "
                 "layers fall back to Gufo\n",
                 q5_gate_abi);
  }
  // Optional in-place expert-order panel path: gate writes panels into uppad,
  // down reads panels without a slot map and scatters F16 output to slots.
  const bool panel_ok =
      vein_blood::KernelKernargSize(base, "q4kf16_moe_gate_up_panel_h.hsaco") == 76 &&
      vein_blood::KernelKernargSize(base, "q5kf16_moe_gate_up_panel_h.hsaco") == 76 &&
      vein_blood::KernelKernargSize(base, "q5kf16_moe_panel_h.hsaco") == 68 &&
      vein_blood::KernelKernargSize(base, "q6kf16_moe_panel_h.hsaco") == 68 &&
      LoadKernelFor(base, "q4kf16_moe_gate_up_panel_h.hsaco",
                    "k_q4kf16_moe_gate_up_panel_h_kernel", &s.mod_gate_panel,
                    &s.fn_gate_panel, true) &&
      LoadKernelFor(base, "q5kf16_moe_gate_up_panel_h.hsaco",
                    "k_q5kf16_moe_gate_up_panel_h_kernel", &s.mod_q5_gate_panel,
                    &s.fn_q5_gate_panel, true) &&
      LoadKernelFor(base, "q5kf16_moe_panel_h.hsaco", "k_q5kf16_moe_panel_h_kernel",
                    &s.mod_q5_panel, &s.fn_q5_panel, true) &&
      LoadKernelFor(base, "q6kf16_moe_panel_h.hsaco", "k_q6kf16_moe_panel_h_kernel",
                    &s.mod_q6_panel, &s.fn_q6_panel, true);
  if (panel_ok) {
    s.use_panel = true;
  } else {
    UnloadPanel(s);
  }
  s.init_state = 1;
  return true;
}

bool EnsureCapacity(BloodFfnState& s, std::size_t rows) {
  if (rows <= s.cap_rows) {
    return true;
  }
  if (rows > static_cast<std::size_t>(-1) / (kInter * sizeof(__half))) {
    return false;
  }
  if (s.uppad) {
    (void)hipFree(s.uppad);
    s.uppad = nullptr;
  }
  s.cap_rows = 0;
  if (hipMalloc(&s.uppad, rows * kInter * sizeof(__half)) != hipSuccess) {
    return false;
  }
  s.cap_rows = rows;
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
void* blood_ffn_ctx_new() {
  auto* s = new BloodFfnState();
  RegisterAtexit();
  {
    std::lock_guard<std::mutex> lock(g_ctx_mu);
    g_ctxs.push_back(s);
  }
  return s;
}

// A Gufo-only context for callers that need the single-call gated-SwiGLU
// output rather than the two-step panel handoff.
void* blood_ffn_ctx_new_gufo() {
  auto* s = new BloodFfnState();
  s->init_state = -1;
  return s;
}

void blood_ffn_ctx_free(void* ctx) {
  if (ctx == nullptr) {
    return;
  }
  auto* s = static_cast<BloodFfnState*>(ctx);
  {
    std::lock_guard<std::mutex> lock(g_ctx_mu);
    for (std::size_t i = 0; i < g_ctxs.size(); ++i) {
      if (g_ctxs[i] == s) {
        g_ctxs.erase(g_ctxs.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
  }
  PrintProfile(*s);
  Cleanup(*s);
  delete s;
}

std::int32_t blood_moe_gated(void* ctx, const void* gate, const void* up, std::uint32_t ggml_type,
                             const void* x, const void* tiles, std::uint32_t n_tiles,
                             const void* bounds, const void* rows_token, const void* rows_slot,
                             void* out, std::uint64_t m, std::uint64_t k, hipStream_t stream) {
  auto* s = static_cast<BloodFfnState*>(ctx);
  if (s == nullptr) {
    return -1;
  }
  s->active = false;
  if (!EnsureInit(*s)) {
    return -1;
  }
  hipFunction_t gate_fn = nullptr;
  if (s->use_panel) {
    if (ggml_type == 12u) {
      gate_fn = s->fn_gate_panel;
    } else if (ggml_type == 13u) {
      gate_fn = s->fn_q5_gate_panel;
    } else {
      return -1;
    }
  } else if (ggml_type == 12u) {
    gate_fn = s->fn_gate;
  } else if (ggml_type == 13u && s->have_q5_gate) {
    gate_fn = s->fn_q5_gate;
  } else {
    return -1;
  }
  if (m != kInter || k != kHidden || n_tiles == 0) {
    return -1;
  }
  const std::size_t n_cap = static_cast<std::size_t>(n_tiles) * 128u;
  if (n_cap > 0x7fffffffu || !EnsureCapacity(*s, n_cap)) {
    return -1;
  }

  GatePairMappedArgs args{gate,
                          up,
                          x,
                          s->uppad,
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
  const bool prof = ProfOn(*s);
  if (prof) {
    (void)hipEventRecord(s->ev0, stream);
  }
  const unsigned gx = static_cast<unsigned>((m + 63) / 64);
  const hipError_t e =
      hipModuleLaunchKernel(gate_fn, gx, n_tiles, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_ffn: gate launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  if (prof) {
    (void)hipEventRecord(s->ev1, stream);
    (void)hipEventSynchronize(s->ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, s->ev0, s->ev1);
    s->gate_ms += ms;
    s->n_gate += 1;
  }

  s->active = true;
  s->up_tag = out;
  s->tiles = tiles;
  s->bounds = bounds;
  s->n_tiles = n_tiles;
  s->n_cap = static_cast<std::int32_t>(n_cap);
  return 0;
}

// Returns 0 if handled by Blood FFN, -1 to fall back to Gufo, -2 on hard error
// (blood_moe_gated consumed the input into uppad, so Gufo cannot read `x`).
std::int32_t blood_moe_down(void* ctx, const void* w, std::uint32_t ggml_type, const void* x,
                            const void* tiles, std::uint32_t n_tiles, const void* bounds,
                            const void* rows_slot, void* out, hipStream_t stream) {
  auto* s = static_cast<BloodFfnState*>(ctx);
  if (s == nullptr || !s->active) {
    return -1;
  }
  s->active = false;
  if (x != s->up_tag || tiles != s->tiles || bounds != s->bounds ||
      n_tiles != s->n_tiles) {
    std::fprintf(stderr, "blood_ffn: moe_down handoff mismatch\n");
    return -2;
  }
  hipFunction_t fn = nullptr;
  if (s->use_panel) {
    if (ggml_type == 13u) {
      fn = s->fn_q5_panel;
    } else if (ggml_type == 14u) {
      fn = s->fn_q6_panel;
    } else {
      std::fprintf(stderr, "blood_ffn: unsupported down ggml_type=%u\n", ggml_type);
      return -2;
    }
  } else if (ggml_type == 13u) {
    fn = s->fn_q5;
  } else if (ggml_type == 14u) {
    fn = s->fn_q6;
  } else {
    std::fprintf(stderr, "blood_ffn: unsupported down ggml_type=%u\n", ggml_type);
    return -2;
  }

  DownScatterInArgs args{w,
                         s->uppad,
                         out,
                         tiles,
                         bounds,
                         s->use_panel ? nullptr : rows_slot,
                         rows_slot,
                         static_cast<std::int32_t>(kHidden),
                         s->n_cap,
                         static_cast<std::int32_t>(kInter)};
  std::size_t arg_sz = 68;  // 7 pointers + 3 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const bool prof = ProfOn(*s);
  if (prof) {
    (void)hipEventRecord(s->ev0, stream);
  }
  const unsigned gx = (kHidden + 127u) / 128u;
  const hipError_t e =
      hipModuleLaunchKernel(fn, gx, n_tiles, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_ffn: down launch failed: %s\n", hipGetErrorString(e));
    return -2;
  }
  if (prof) {
    (void)hipEventRecord(s->ev1, stream);
    (void)hipEventSynchronize(s->ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, s->ev0, s->ev1);
    if (ggml_type == 13u) {
      s->q5_ms += ms;
      s->n_q5 += 1;
    } else {
      s->q6_ms += ms;
      s->n_q6 += 1;
    }
  }
  return 0;
}

void blood_prof_gufo_begin(void* ctx, hipStream_t stream) {
  auto* s = static_cast<BloodFfnState*>(ctx);
  if (s != nullptr && ProfOn(*s)) {
    (void)hipEventRecord(s->ev0, stream);
  }
}

void blood_prof_gufo_end(void* ctx, int kind, hipStream_t stream) {
  auto* s = static_cast<BloodFfnState*>(ctx);
  if (s == nullptr || !ProfOn(*s)) {
    return;
  }
  (void)hipEventRecord(s->ev1, stream);
  (void)hipEventSynchronize(s->ev1);
  float ms = 0.0f;
  (void)hipEventElapsedTime(&ms, s->ev0, s->ev1);
  if (kind == 0) {
    s->gufo_gate_ms += ms;
    s->n_gufo_gate += 1;
  } else if (kind == 13) {
    s->gufo_q5_ms += ms;
    s->n_gufo_q5 += 1;
  } else if (kind == 14) {
    s->gufo_q6_ms += ms;
    s->n_gufo_q6 += 1;
  }
}

}  // extern "C"
