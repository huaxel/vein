// Self-contained DFlash2 shim for Blood host: loads Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
// and drives Gufo's dflash2.hip kernels (zero Gufo engine dependencies).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "shim_abi.h"

namespace {

namespace d2 = gufo::models::qwen4exp::d2;
constexpr int kLayers = 5;
constexpr int kMaxDraft = 7;
constexpr int kBlock = d2::kBlock;
constexpr int kTopK = d2::kTopK;
constexpr std::size_t kWindow = 2048;
constexpr std::size_t kRingRows = kWindow + 64;
constexpr int kInjectRows = d2::kMaxGemvRows;

struct Mat {
  const void* w = nullptr;
  int type = 0;
};

struct TensorRec {
  std::uint64_t ne = 1;
  std::uint32_t type = 0;
  std::uint64_t offset = 0;
  std::size_t bytes = 0;
};

static std::size_t tensor_bytes(std::uint32_t type, std::uint64_t ne) {
  if (type == 0) return static_cast<std::size_t>(ne) * 4;
  if (type == 12) return static_cast<std::size_t>(ne / 256) * 144;
  if (type == 14) return static_cast<std::size_t>(ne / 256) * 210;
  return 0;
}

static bool read_u32(FILE* f, std::uint32_t* v) { return std::fread(v, 4, 1, f) == 1; }
static bool read_u64(FILE* f, std::uint64_t* v) { return std::fread(v, 8, 1, f) == 1; }
static bool read_str(FILE* f, std::string* s) {
  std::uint64_t len = 0;
  if (!read_u64(f, &len)) return false;
  s->resize(static_cast<std::size_t>(len));
  return len == 0 || std::fread(s->data(), 1, static_cast<std::size_t>(len), f) == len;
}

static bool skip_val(FILE* f, std::uint32_t t) {
  static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (t == 8) {
    std::uint64_t len = 0;
    return read_u64(f, &len) && std::fseek(f, static_cast<long>(len), SEEK_CUR) == 0;
  }
  if (t == 9) {
    std::uint32_t et = 0;
    std::uint64_t n = 0;
    if (!read_u32(f, &et) || !read_u64(f, &n)) return false;
    if (et < 13 && sz[et] > 0)
      return std::fseek(f, static_cast<long>(n * static_cast<std::uint64_t>(sz[et])), SEEK_CUR) == 0;
    for (std::uint64_t i = 0; i < n; ++i)
      if (!skip_val(f, et)) return false;
    return true;
  }
  if (t < 13 && sz[t] > 0) return std::fseek(f, sz[t], SEEK_CUR) == 0;
  return false;
}

__global__ void CaptureFeatKernel(const float* __restrict__ mixed,
                                  _Float16* __restrict__ feats, std::uint32_t n,
                                  std::uint32_t slot) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total = n * 2048U;
  if (idx >= total) return;
  const std::uint32_t row = idx / 2048U;
  const std::uint32_t col = idx - row * 2048U;
  feats[static_cast<std::size_t>(row) * 10240U + static_cast<std::size_t>(slot) * 2048U + col] =
      static_cast<_Float16>(mixed[idx]);
}

struct D2Handle {
  d2::Shape sh = d2::kQwen4Shape;
  const void* token_embd = nullptr;
  const void* head_out = nullptr;
  bool head_planar = false;
  int vocab = 0;
  int head_rows = 0;
  float theta = 1.0e7f;
  float eps = 1.0e-6f;
  float softcap = 0.0f;
  bool causal = true;
  int mask_id = 248077;
  std::array<int, 5> target_layers = {20, 24, 28, 32, 36};

  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *aconv_base, *fconv_base;
    Mat wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
  };
  std::array<Layer, kLayers> layer{};
  Mat fc, sel_hidden, pcb, scb;
  const float *enc_norm = nullptr, *out_norm = nullptr;

  std::vector<void*> allocs;
  void* head2 = nullptr;

  // Scratch (single-session: 1 block of 8 rows)
  float *x, *h, *q, *k, *v, *y, *g, *u, *coef, *hid, *logits, *wsa, *tk_ws, *tk_vals, *mask;
  float *succ_f, *pred_f, *panc_f, *cand_v, *cand_x;
  int *tk_ids, *cand_i;
  _Float16 *h16, *h16_d, *a16, *o16;
  void* qa;
  float *qs, *xs, *xs16, *c, *kraw, *vraw;
  _Float16* c16;

  // Pinned host I/O (borrowed by cloned sessions when owns_host == false)
  int* h_in = nullptr;
  void* h_out = nullptr;
  bool owns_host = true;

  // Single-session context ring
  std::array<_Float16*, kLayers> st_k{};
  std::array<_Float16*, kLayers> st_v{};
  _Float16* st_ctx = nullptr;
  std::size_t st_first = 0, st_valid = 0;

  // Captured propose graphs keyed by (n_draft, first, nsplits) or
  // (b, nd, session handles, nsplits).
  using GraphKey = std::tuple<int, int, int>;
  using BatchGraphKey = std::tuple<int, int, std::array<std::uintptr_t, d2::kMaxSelect>,
                                   std::array<int, d2::kMaxSelect>>;
  std::map<GraphKey, hipGraphExec_t> graphs;
  std::map<BatchGraphKey, hipGraphExec_t> batch_graphs;

  template <class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) return nullptr;
    allocs.push_back(p);
    return static_cast<T*>(p);
  }

  d2::KqOut Kq() const { return {.qa = qa, .qs = qs, .xs = xs}; }

  void Gemv(hipStream_t s, int n, const Mat* w, const int* m, int kdim, const _Float16* x16,
            float* const* y, int rows, bool ready = false, bool row_invariant = false) {
    bool quantized = ready;
    for (int type : {12, 14}) {
      const void* p[10];
      int mm[10];
      float* yy[10];
      int cnt = 0;
      for (int i = 0; i < n; ++i) {
        if (w[i].type == type) {
          p[cnt] = w[i].w;
          mm[cnt] = m[i];
          yy[cnt++] = y[i];
        }
      }
      if (cnt == 0) continue;
      d2::GemvK(s, type, cnt, p, mm, kdim, x16, yy, rows, qa, qs, xs, xs16, quantized,
                row_invariant);
      quantized = true;
    }
  }
  void Gemv(hipStream_t s, const Mat& w, int m, int kdim, const _Float16* x16, float* y, int rows,
            bool ready = false, bool row_invariant = false) {
    Gemv(s, 1, &w, &m, kdim, x16, &y, rows, ready, row_invariant);
  }

  void ClearGraphs() {
    for (auto& [k, ex] : graphs) (void)hipGraphExecDestroy(ex);
    graphs.clear();
    for (auto& [k, ex] : batch_graphs) (void)hipGraphExecDestroy(ex);
    batch_graphs.clear();
  }

  ~D2Handle() {
    ClearGraphs();
    if (owns_host) {
      if (h_in) (void)hipHostFree(h_in);
      if (h_out) (void)hipHostFree(h_out);
    }
    for (void* p : allocs) (void)hipFree(p);
  }
};

static std::size_t AttnWs(const d2::Shape& sh) {
  return static_cast<std::size_t>(sh.heads) * d2::kAttnSplits * kBlock * (d2::kHead + 2);
}

}  // namespace

extern "C" {

std::int32_t gk_d2_capture_feat(const float* mixed, std::uint16_t* feats, std::uint32_t n,
                                std::uint32_t slot) {
  if (n == 0U) return 0;
  if (n > 0xFFFFFFFFU / 2048U) return -1;
  const std::uint32_t total = n * 2048U;
  const std::uint32_t threads = 256U;
  const std::uint32_t blocks = (total + threads - 1U) / threads;
  hipLaunchKernelGGL(CaptureFeatKernel, dim3(blocks), dim3(threads), 0, gk_curr_hip_stream(), mixed,
                     reinterpret_cast<_Float16*>(feats), n, slot);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
std::int32_t gk_d2_capture_feat16(const std::uint16_t* mixed16, std::uint16_t* feats,
                                  std::uint32_t n, std::uint32_t slot) {
  return hipMemcpy2DAsync(feats + static_cast<std::size_t>(slot) * 2048U, 10240U * 2U, mixed16,
                          2048U * 2U, 2048U * 2U, n, hipMemcpyDeviceToDevice,
                          gk_curr_hip_stream()) == hipSuccess
             ? 0
             : -1;
}

std::uint64_t gk_d2_open(const char* path_ptr, std::uint64_t path_len, std::uint64_t toktab,
                         const void* head_out, int head_planar, int vocab,
                         int head_rows, int* target_layers_out) {
  const std::string path_str(path_ptr, static_cast<std::size_t>(path_len));
  const char* path = path_str.c_str();
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    std::fprintf(stderr, "d2_open: cannot open %s\n", path);
    return 0;
  }
  char magic[4];
  std::uint32_t ver = 0;
  std::uint64_t n_tensors = 0, n_kv = 0;
  if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0 ||
      !read_u32(f, &ver) || !read_u64(f, &n_tensors) || !read_u64(f, &n_kv)) {
    std::fclose(f);
    return 0;
  }
  auto* D = new D2Handle();
  D->token_embd = reinterpret_cast<const void*>(toktab);
  D->head_out = head_out;
  D->head_planar = head_planar != 0;
  D->vocab = vocab;
  D->head_rows = head_rows > 0 ? std::min(vocab, head_rows) : vocab;

  std::uint64_t align = 32;
  for (std::uint64_t i = 0; i < n_kv; ++i) {
    std::string k;
    std::uint32_t vt = 0;
    if (!read_str(f, &k) || !read_u32(f, &vt)) {
      std::fclose(f);
      delete D;
      return 0;
    }
    if (k == "general.alignment" && vt == 4) {
      std::uint32_t a = 32;
      if (!read_u32(f, &a) || a == 0) {
        std::fclose(f);
        delete D;
        return 0;
      }
      align = a;
    } else if (k == "dflash.rope.freq_base" && vt == 6) {
      if (std::fread(&D->theta, 4, 1, f) != 1) {
        std::fclose(f);
        delete D;
        return 0;
      }
    } else if (k == "dflash.attention.layer_norm_rms_epsilon" && vt == 6) {
      if (std::fread(&D->eps, 4, 1, f) != 1) {
        std::fclose(f);
        delete D;
        return 0;
      }
    } else if (k == "dflash.final_logit_softcapping" && vt == 6) {
      if (std::fread(&D->softcap, 4, 1, f) != 1) {
        std::fclose(f);
        delete D;
        return 0;
      }
    } else if (k == "dflash.attention.causal" && vt == 7) {
      std::uint8_t b = 1;
      if (std::fread(&b, 1, 1, f) != 1) {
        std::fclose(f);
        delete D;
        return 0;
      }
      D->causal = b != 0;
    } else if (k == "tokenizer.ggml.mask_token_id" && vt == 4) {
      std::uint32_t m = 248077;
      if (!read_u32(f, &m)) {
        std::fclose(f);
        delete D;
        return 0;
      }
      D->mask_id = static_cast<int>(m);
    } else if (k == "dflash.target_layers" && vt == 9) {
      std::uint32_t et = 0;
      std::uint64_t n = 0;
      if (!read_u32(f, &et) || !read_u64(f, &n)) {
        std::fclose(f);
        delete D;
        return 0;
      }
      for (std::uint64_t j = 0; j < n; ++j) {
        std::int64_t v = 0;
        if (et == 4 || et == 5) {
          std::uint32_t u = 0;
          if (!read_u32(f, &u)) {
            std::fclose(f);
            delete D;
            return 0;
          }
          v = static_cast<std::int64_t>(u);
        } else if (et == 10 || et == 11) {
          std::uint64_t u = 0;
          if (!read_u64(f, &u)) {
            std::fclose(f);
            delete D;
            return 0;
          }
          v = static_cast<std::int64_t>(u);
        }
        if (j < 5) D->target_layers[j] = static_cast<int>(v);
      }
    } else {
      if (!skip_val(f, vt)) {
        std::fclose(f);
        delete D;
        return 0;
      }
    }
  }

  constexpr std::array<int, 5> kExpectedTargetLayers = {20, 24, 28, 32, 36};
  if (D->target_layers != kExpectedTargetLayers) {
    std::fprintf(stderr, "d2_open: unsupported dflash.target_layers (expected 20,24,28,32,36)\n");
    std::fclose(f);
    delete D;
    return 0;
  }
  std::unordered_map<std::string, TensorRec> recs;
  for (std::uint64_t i = 0; i < n_tensors; ++i) {
    std::string name;
    std::uint32_t nd = 0, ty = 0;
    std::uint64_t off = 0, ne = 1;
    if (!read_str(f, &name) || !read_u32(f, &nd)) {
      std::fclose(f);
      delete D;
      return 0;
    }
    for (std::uint32_t j = 0; j < nd; ++j) {
      std::uint64_t dim = 1;
      if (!read_u64(f, &dim)) {
        std::fclose(f);
        delete D;
        return 0;
      }
      ne *= dim;
    }
    if (!read_u32(f, &ty) || !read_u64(f, &off)) {
      std::fclose(f);
      delete D;
      return 0;
    }
    recs[name] = TensorRec{ne, ty, off, tensor_bytes(ty, ne)};
  }
  const long pos_now = std::ftell(f);
  if (pos_now < 0) {
    std::fclose(f);
    delete D;
    return 0;
  }
  const std::uint64_t data_base =
      (static_cast<std::uint64_t>(pos_now) + align - 1) / align * align;

  std::vector<char> host_tmp;
  auto upload = [&](const std::string& name, int* out_type) -> const void* {
    auto it = recs.find(name);
    if (it == recs.end() || it->second.bytes == 0) {
      std::fprintf(stderr, "d2_open: missing tensor %s\n", name.c_str());
      return nullptr;
    }
    const auto& r = it->second;
    if (out_type) *out_type = static_cast<int>(r.type);
    host_tmp.resize(r.bytes);
    if (std::fseek(f, static_cast<long>(data_base + r.offset), SEEK_SET) != 0 ||
        std::fread(host_tmp.data(), 1, r.bytes, f) != r.bytes) {
      std::fprintf(stderr, "d2_open: read failed %s\n", name.c_str());
      return nullptr;
    }
    char* dev = D->Alloc<char>(r.bytes);
    if (!dev || hipMemcpy(dev, host_tmp.data(), r.bytes, hipMemcpyHostToDevice) != hipSuccess)
      return nullptr;
    return dev;
  };
  auto f32 = [&](const std::string& name) -> const float* {
    return static_cast<const float*>(upload(name, nullptr));
  };
  auto mat = [&](const std::string& name) -> Mat {
    int ty = 0;
    const void* p = upload(name, &ty);
    return Mat{p, ty};
  };

  D->fc = mat("fc.weight");
  D->enc_norm = f32("enc.output_norm.weight");
  D->out_norm = f32("output_norm.weight");
  D->sel_hidden = mat("selector_hidden.weight");
  D->pcb = mat("selector_predecessor.weight");
  D->scb = mat("selector_successor.weight");
  bool load_ok = D->fc.w && D->enc_norm && D->out_norm && D->sel_hidden.w && D->pcb.w && D->scb.w;
  for (int l = 0; l < kLayers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    auto& Y = D->layer[l];
    Y.attn_norm = f32(b + "attn_norm.weight");
    Y.ffn_norm = f32(b + "ffn_norm.weight");
    Y.q_norm = f32(b + "attn_q_norm.weight");
    Y.k_norm = f32(b + "attn_k_norm.weight");
    Y.wq = mat(b + "attn_q.weight");
    Y.wk = mat(b + "attn_k.weight");
    Y.wv = mat(b + "attn_v.weight");
    Y.wo = mat(b + "attn_output.weight");
    Y.wg = mat(b + "ffn_gate.weight");
    Y.wu = mat(b + "ffn_up.weight");
    Y.wd = mat(b + "ffn_down.weight");
    Y.aconv_base = f32(b + "attn_conv_base");
    Y.fconv_base = f32(b + "ffn_conv_base");
    Y.aconv = mat(b + "attn_conv_proj.weight");
    Y.fconv = mat(b + "ffn_conv_proj.weight");
    load_ok = load_ok && Y.attn_norm && Y.ffn_norm && Y.q_norm && Y.k_norm &&
              Y.wq.w && Y.wk.w && Y.wv.w && Y.wo.w && Y.wg.w && Y.wu.w && Y.wd.w &&
              Y.aconv_base && Y.fconv_base && Y.aconv.w && Y.fconv.w;
  }
  std::fclose(f);
  if (!load_ok) {
    std::fprintf(stderr, "d2_open: failed to load required tensors\n");
    delete D;
    return 0;
  }

  const d2::Shape& sh = D->sh;
  const int E = sh.embd;
  constexpr std::size_t Bmax = d2::kMaxSelect;
  constexpr std::size_t R = Bmax * kBlock;
  D->x = D->Alloc<float>(R * E);
  D->h = D->Alloc<float>(R * E);
  D->y = D->Alloc<float>(R * E);
  D->h16 = D->Alloc<_Float16>(R * E);
  D->h16_d = D->Alloc<_Float16>(R * E);
  D->a16 = D->Alloc<_Float16>(R * sh.ff);
  D->q = D->Alloc<float>(R * sh.q());
  D->o16 = D->Alloc<_Float16>(R * sh.q());
  D->succ_f = D->Alloc<float>(R * kTopK * d2::kRank);
  D->pred_f = D->Alloc<float>(R * kTopK * d2::kRank);
  D->panc_f = D->Alloc<float>(Bmax * d2::kRank);
  D->k = D->Alloc<float>(R * sh.kv());
  D->v = D->Alloc<float>(R * sh.kv());
  D->g = D->Alloc<float>(R * sh.ff);
  D->u = D->Alloc<float>(R * sh.ff);
  D->coef = D->Alloc<float>(R * sh.conv_coef());
  D->hid = D->Alloc<float>(R * d2::kRank);
  D->logits = D->Alloc<float>(R * static_cast<std::size_t>(D->head_rows));
  D->head2 = D->Alloc<char>(static_cast<std::size_t>(D->head_rows) * (E / 256) * 84);
  if (!D->x || !D->h || !D->y || !D->h16 || !D->h16_d || !D->a16 || !D->q || !D->o16 ||
      !D->succ_f || !D->pred_f || !D->panc_f || !D->k || !D->v || !D->g || !D->u ||
      !D->coef || !D->hid || !D->logits || !D->head2) {
    std::fprintf(stderr, "d2_open: device allocation failed before HeadToQ2K\n");
    delete D;
    return 0;
  }
  d2::HeadToQ2K(nullptr, head_out, d2::RowFormat::kQ6_K, D->head_rows, E, D->head2);
  D->cand_v = D->Alloc<float>(R * d2::kShortlist);
  D->cand_x = D->Alloc<float>(R * d2::kShortlist);
  D->cand_i = D->Alloc<int>(R * d2::kShortlist);
  D->wsa = D->Alloc<float>(Bmax * AttnWs(sh));
  D->tk_ws = D->Alloc<float>(d2::TopKWorkspace(static_cast<int>(R), D->head_rows));
  D->tk_vals = D->Alloc<float>(R * kTopK);
  D->tk_ids = D->Alloc<int>(R * kTopK);
  D->mask = D->Alloc<float>(E);

  const std::size_t qrows = kInjectRows;
  D->qa = D->Alloc<char>(qrows * sh.feat());
  D->qs = D->Alloc<float>(qrows * (sh.feat() / 32));
  D->xs = D->Alloc<float>(qrows * (sh.feat() / 32));
  D->xs16 = D->Alloc<float>(qrows * (sh.feat() / 16));
  D->c16 = D->Alloc<_Float16>(static_cast<std::size_t>(kInjectRows) * E);
  D->c = D->Alloc<float>(static_cast<std::size_t>(kInjectRows) * E);
  D->kraw = D->Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows * sh.kv());
  D->vraw = D->Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows * sh.kv());

  const std::size_t ring_kv = kRingRows * sh.kv();
  auto* st_mem = D->Alloc<_Float16>(static_cast<std::size_t>(kLayers) * 2 * ring_kv + kRingRows * E);
  if (!D->cand_v || !D->cand_x || !D->cand_i || !D->wsa || !D->tk_ws || !D->tk_vals ||
      !D->tk_ids || !D->mask || !D->qa || !D->qs || !D->xs || !D->xs16 || !D->c16 ||
      !D->c || !D->kraw || !D->vraw || !st_mem) {
    std::fprintf(stderr, "d2_open: device allocation failed\n");
    delete D;
    return 0;
  }
  for (int l = 0; l < kLayers; ++l) {
    D->st_k[l] = st_mem + (2 * l) * ring_kv;
    D->st_v[l] = st_mem + (2 * l + 1) * ring_kv;
  }
  D->st_ctx = st_mem + 2 * kLayers * ring_kv;

  constexpr unsigned kShared = hipHostMallocMapped | hipHostMallocCoherent;
  if (hipHostMalloc(reinterpret_cast<void**>(&D->h_in), 2 * Bmax * sizeof(int), kShared) != hipSuccess ||
      hipHostMalloc(&D->h_out, R * (3 * sizeof(int) + kTopK * 2 * sizeof(int)), kShared) !=
          hipSuccess) {
    delete D;
    return 0;
  }
  D->h_in[0] = D->mask_id;
  d2::EmbedRow(nullptr, sh, D->token_embd, d2::RowFormat::kQ8_0, D->h_in, D->mask);
  if (hipDeviceSynchronize() != hipSuccess) {
    delete D;
    return 0;
  }
  if (target_layers_out) {
    for (int i = 0; i < 5; ++i) target_layers_out[i] = D->target_layers[i];
  }
  return reinterpret_cast<std::uint64_t>(D);
}

std::int32_t gk_d2_inject(std::uint64_t handle, const std::uint16_t* feats_u16,
                          std::uint64_t pos0, std::uint32_t n) {
  auto* D = reinterpret_cast<D2Handle*>(handle);
  if (!D || n == 0) return 0;
  if (pos0 > 0x7fffffffu) return -1;
  hipStream_t s = gk_curr_hip_stream();
  const d2::Shape& sh = D->sh;
  const int E = sh.embd;
  const auto* feats = reinterpret_cast<const _Float16*>(feats_u16);
  if (pos0 > D->st_valid || pos0 < D->st_first || D->st_valid - pos0 > kRingRows - kWindow)
    D->st_first = pos0;
  const int skip = static_cast<int>(n) > static_cast<int>(kRingRows)
                       ? static_cast<int>(n) - static_cast<int>(kRingRows)
                       : 0;
  Mat w_kv[2 * kLayers];
  int mm[2 * kLayers];
  float* yy[2 * kLayers];
  const std::size_t kv_stride = static_cast<std::size_t>(kInjectRows) * sh.kv();
  for (int l = 0; l < kLayers; ++l) {
    w_kv[2 * l] = D->layer[l].wk;
    w_kv[2 * l + 1] = D->layer[l].wv;
    mm[2 * l] = mm[2 * l + 1] = sh.kv();
    yy[2 * l] = D->kraw + l * kv_stride;
    yy[2 * l + 1] = D->vraw + l * kv_stride;
  }
  for (int done = skip; done < static_cast<int>(n); done += kInjectRows) {
    const int m = std::min(static_cast<int>(n) - done, kInjectRows);
    const int p = static_cast<int>(pos0 + static_cast<std::size_t>(done));
    D->Gemv(s, D->fc, E, sh.feat(), feats + static_cast<std::size_t>(done) * sh.feat(), D->c, m,
            false, true);
    d2::RmsNorm(s, sh, D->c, D->enc_norm, nullptr, D->c16, m, D->eps, D->Kq());
    D->Gemv(s, 2 * kLayers, w_kv, mm, E, D->c16, yy, m, true, true);
    d2::KvStore5Args ka{};
    for (int l = 0; l < kLayers; ++l) {
      ka.k[l] = D->kraw + l * kv_stride;
      ka.v[l] = D->vraw + l * kv_stride;
      ka.knorm[l] = D->layer[l].k_norm;
      ka.kc[l] = D->st_k[l];
      ka.vc[l] = D->st_v[l];
      ka.cap[l] = static_cast<int>(kRingRows);
    }
    ka.ld = sh.kv();
    ka.pos0 = p;
    ka.n = m;
    ka.theta = D->theta;
    ka.eps = D->eps;
    d2::KvStore5(s, sh, ka);
    d2::StoreRing(s, sh, D->c16, D->st_ctx, static_cast<int>(kRingRows), p, m);
  }
  D->st_valid = pos0 + n;
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

std::int32_t gk_d2_propose(std::uint64_t handle, std::int32_t anchor, std::uint64_t pos,
                           std::uint32_t n_draft, std::int32_t* out_tokens, float* out_conf) {
  auto* D = reinterpret_cast<D2Handle*>(handle);
  if (!D) return -1;
  if (pos > 0x7fffffffu) return -1;
  const int nd = std::clamp(static_cast<int>(n_draft), 1, kMaxDraft);
  hipStream_t s = gk_curr_hip_stream();
  const d2::Shape& sh = D->sh;
  const int E = sh.embd;
  D->h_in[0] = anchor;
  D->h_in[1] = static_cast<int>(pos);
  const int* dev_anchor = D->h_in;
  const int* dev_pos = D->h_in + 1;
  const int pos_i = static_cast<int>(pos);
  const int first_i = static_cast<int>(D->st_first);
  const int lo = std::max(first_i, std::max(0, pos_i - (static_cast<int>(kWindow) - 1)));
  const int nsplits = d2::AttnSplits(std::max(0, pos_i - lo) + kBlock);

  auto run_body = [&]() {
    d2::Embed(s, sh, D->token_embd, d2::RowFormat::kQ8_0, dev_anchor, D->mask,
              D->layer[0].attn_norm, D->x, D->h, nullptr, 1, D->eps, D->Kq());
    for (int l = 0; l < kLayers; ++l) {
      const auto& Y = D->layer[l];
      D->Gemv(s, Y.aconv, sh.conv_coef(), E, D->h16, D->coef, kBlock, true, false);
      d2::DynConv(s, sh, D->h, D->coef, Y.aconv_base, 0, nullptr, nullptr, kBlock, D->Kq());
      {
        const Mat w[3] = {Y.wq, Y.wk, Y.wv};
        const int m[3] = {sh.q(), sh.kv(), sh.kv()};
        float* y[3] = {D->q, D->k, D->v};
        D->Gemv(s, 3, w, m, E, D->a16, y, kBlock, true, false);
      }
      d2::QkNormRope(s, sh, D->q, D->k, Y.q_norm, Y.k_norm, dev_pos, D->theta, D->eps, 1);
      d2::AttnBatch ab{};
      ab.count = 1;
      auto& aa = ab.a[0];
      aa.q = D->q;
      aa.k = D->k;
      aa.v = D->v;
      aa.kc = D->st_k[l];
      aa.vc = D->st_v[l];
      aa.cap = static_cast<int>(kRingRows);
      aa.pos = dev_pos;
      aa.window = static_cast<int>(kWindow) - 1;
      aa.first = first_i;
      aa.ws = D->wsa;
      aa.out16 = nullptr;
      aa.kq = D->Kq();
      aa.nsplits = nsplits;
      aa.row0 = 0;
      aa.causal = D->causal;
      d2::Attn(s, sh, ab);
      D->Gemv(s, Y.wo, E, sh.q(), D->o16, D->y, kBlock, true, false);
      d2::ConvAddNorm(s, sh, D->y, D->coef, Y.aconv_base, D->x, Y.ffn_norm, D->h, nullptr, kBlock,
                      D->eps, D->Kq());
      D->Gemv(s, Y.fconv, sh.conv_coef(), E, D->h16, D->coef, kBlock, true, false);
      d2::DynConv(s, sh, D->h, D->coef, Y.fconv_base, 0, nullptr, nullptr, kBlock, D->Kq());
      {
        const Mat w[2] = {Y.wg, Y.wu};
        const int m[2] = {sh.ff, sh.ff};
        float* y[2] = {D->g, D->u};
        D->Gemv(s, 2, w, m, E, D->a16, y, kBlock, true, false);
      }
      d2::Swiglu(s, sh, D->g, D->u, nullptr, kBlock * sh.ff, D->Kq());
      D->Gemv(s, Y.wd, E, sh.ff, D->a16, D->y, kBlock, true, false);
      const bool last = (l + 1 == kLayers);
      d2::ConvAddNorm(s, sh, D->y, D->coef, Y.fconv_base, D->x,
                      last ? D->out_norm : D->layer[l + 1].attn_norm, D->h,
                      last ? D->h16 : nullptr, kBlock, D->eps, last ? d2::KqOut{} : D->Kq());
    }
    const _Float16* hh = D->h16 + E;
    const void* w = D->head2;
    float* y = D->logits;
    const int m = D->head_rows;
    d2::GemvK(s, 10, 1, &w, &m, E, hh, &y, nd, D->qa, D->qs, D->xs, D->xs16, false, false);
    d2::TopK(s, D->logits, m, D->head_rows, nd, D->tk_ws, D->cand_v, D->cand_i, d2::kShortlist);
    d2::Rescore(s, sh, D->head_out, d2::RowFormat::kQ6_K, D->head_planar, hh, D->cand_i, nd,
                D->cand_x);
    d2::Top16OfList(s, D->cand_x, D->cand_i, nd, D->tk_vals, D->tk_ids);
    D->Gemv(s, D->sel_hidden, d2::kRank, E, hh, D->hid, nd, true, false);
    d2::DequantRows256(s, D->scb.type, D->scb.w, D->tk_ids, nd * kTopK, D->succ_f);
    d2::DequantRows256(s, D->pcb.type, D->pcb.w, D->tk_ids, nd * kTopK, D->pred_f);
    d2::DequantRows256(s, D->pcb.type, D->pcb.w, dev_anchor, 1, D->panc_f);
  };

  const D2Handle::GraphKey key{nd, first_i, nsplits};
  auto it = D->graphs.find(key);
  if (it == D->graphs.end() && s != nullptr) {
    if (D->graphs.size() >= 32) D->ClearGraphs();
    hipGraph_t graph = nullptr;
    if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) == hipSuccess) {
      run_body();
      if (hipStreamEndCapture(s, &graph) == hipSuccess && graph != nullptr) {
        hipGraphExec_t ex = nullptr;
        if (hipGraphInstantiate(&ex, graph, nullptr, nullptr, 0) == hipSuccess && ex != nullptr) {
          it = D->graphs.emplace(key, ex).first;
        }
        (void)hipGraphDestroy(graph);
      }
    }
  }
  if (it != D->graphs.end()) {
    if (hipGraphLaunch(it->second, s) != hipSuccess) return -1;
  } else {
    run_body();
  }

  int* out_tok = reinterpret_cast<int*>(D->h_out);
  float* out_c = reinterpret_cast<float*>(out_tok + nd);
  float* out_head = out_c + nd;
  int* out_ids = reinterpret_cast<int*>(out_head + nd);
  unsigned* out_mass = reinterpret_cast<unsigned*>(out_ids + nd * kTopK);
  d2::SelectBatch sb{};
  sb.count = 1;
  auto& sq = sb.seq[0];
  sq.vals = D->tk_vals;
  sq.ids = D->tk_ids;
  sq.hid = D->hid;
  sq.sf = D->succ_f;
  sq.pf = D->pred_f;
  sq.pa = D->panc_f;
  sq.tokens = out_tok;
  sq.conf = out_c;
  sq.head = out_head;
  sq.candidates = out_ids;
  sq.mass = out_mass;
  sq.n = nd;
  sq.temperature = 0.0f;
  sq.top_p = 1.0f;
  sq.min_p = 0.0f;
  d2::Select(s, D->softcap, sb);
  if (hipStreamSynchronize(s) != hipSuccess) return -1;
  for (int j = 0; j < nd; ++j) {
    out_tokens[j] = out_tok[j];
    if (out_conf) out_conf[j] = out_c[j];
  }
  return 0;
}

std::int32_t gk_d2_propose_batch(const std::uint64_t* handles, std::uint32_t b,
                                 const std::int32_t* anchors, const std::uint64_t* positions,
                                 std::uint32_t n_draft, std::int32_t* out_tokens,
                                 float* out_conf) {
  if (!handles || b == 0 || b > d2::kMaxSelect) return -1;
  auto* D = reinterpret_cast<D2Handle*>(handles[0]);
  if (!D) return -1;
  const int B = static_cast<int>(b);
  const int nd = std::clamp(static_cast<int>(n_draft), 1, kMaxDraft);
  const int rows = B * kBlock;
  const int d_rows = B * nd;
  hipStream_t s = gk_curr_hip_stream();
  const d2::Shape& sh = D->sh;
  const int E = sh.embd;

  D2Handle* S[d2::kMaxSelect];
  int first_i[d2::kMaxSelect];
  int nsplits[d2::kMaxSelect];
  std::array<std::uintptr_t, d2::kMaxSelect> sess_key{};
  std::array<int, d2::kMaxSelect> ns_key{};
  bool any_first = false;
  int* dev_anchor = D->h_in;
  int* dev_pos = D->h_in + d2::kMaxSelect;
  for (int g = 0; g < B; ++g) {
    S[g] = reinterpret_cast<D2Handle*>(handles[g]);
    if (!S[g] || positions[g] > 0x7fffffffu) return -1;
    sess_key[g] = reinterpret_cast<std::uintptr_t>(S[g]);
    dev_anchor[g] = anchors[g];
    const int pos_i = static_cast<int>(positions[g]);
    dev_pos[g] = pos_i;
    first_i[g] = static_cast<int>(S[g]->st_first);
    if (first_i[g] != 0) any_first = true;
    const int lo = std::max(first_i[g], std::max(0, pos_i - (static_cast<int>(kWindow) - 1)));
    nsplits[g] = d2::AttnSplits(std::max(0, pos_i - lo) + kBlock);
    ns_key[g] = nsplits[g];
  }

  auto run_body = [&]() {
    d2::Embed(s, sh, D->token_embd, d2::RowFormat::kQ8_0, dev_anchor, D->mask,
              D->layer[0].attn_norm, D->x, D->h, nullptr, B, D->eps, D->Kq());
    const std::size_t ws_stride = AttnWs(sh);
    for (int l = 0; l < kLayers; ++l) {
      const auto& Y = D->layer[l];
      D->Gemv(s, Y.aconv, sh.conv_coef(), E, D->h16, D->coef, rows, true, false);
      d2::DynConv(s, sh, D->h, D->coef, Y.aconv_base, 0, nullptr, nullptr, rows, D->Kq());
      {
        const Mat w[3] = {Y.wq, Y.wk, Y.wv};
        const int m[3] = {sh.q(), sh.kv(), sh.kv()};
        float* y[3] = {D->q, D->k, D->v};
        D->Gemv(s, 3, w, m, E, D->a16, y, rows, true, false);
      }
      d2::QkNormRope(s, sh, D->q, D->k, Y.q_norm, Y.k_norm, dev_pos, D->theta, D->eps, B);
      d2::AttnBatch ab{};
      ab.count = B;
      for (int g = 0; g < B; ++g) {
        auto& aa = ab.a[g];
        aa.q = D->q + static_cast<std::size_t>(g) * kBlock * sh.q();
        aa.k = D->k + static_cast<std::size_t>(g) * kBlock * sh.kv();
        aa.v = D->v + static_cast<std::size_t>(g) * kBlock * sh.kv();
        aa.kc = S[g]->st_k[l];
        aa.vc = S[g]->st_v[l];
        aa.cap = static_cast<int>(kRingRows);
        aa.pos = dev_pos + g;
        aa.window = static_cast<int>(kWindow) - 1;
        aa.first = first_i[g];
        aa.ws = D->wsa + static_cast<std::size_t>(g) * ws_stride;
        aa.out16 = nullptr;
        aa.kq = D->Kq();
        aa.nsplits = nsplits[g];
        aa.row0 = g * kBlock;
        aa.causal = D->causal;
      }
      d2::Attn(s, sh, ab);
      D->Gemv(s, Y.wo, E, sh.q(), D->o16, D->y, rows, true, false);
      d2::ConvAddNorm(s, sh, D->y, D->coef, Y.aconv_base, D->x, Y.ffn_norm, D->h, nullptr, rows,
                      D->eps, D->Kq());
      D->Gemv(s, Y.fconv, sh.conv_coef(), E, D->h16, D->coef, rows, true, false);
      d2::DynConv(s, sh, D->h, D->coef, Y.fconv_base, 0, nullptr, nullptr, rows, D->Kq());
      {
        const Mat w[2] = {Y.wg, Y.wu};
        const int m[2] = {sh.ff, sh.ff};
        float* y[2] = {D->g, D->u};
        D->Gemv(s, 2, w, m, E, D->a16, y, rows, true, false);
      }
      d2::Swiglu(s, sh, D->g, D->u, nullptr, rows * sh.ff, D->Kq());
      D->Gemv(s, Y.wd, E, sh.ff, D->a16, D->y, rows, true, false);
      const bool last = (l + 1 == kLayers);
      d2::ConvAddNorm(s, sh, D->y, D->coef, Y.fconv_base, D->x,
                      last ? D->out_norm : D->layer[l + 1].attn_norm, D->h,
                      last ? D->h16 : nullptr, rows, D->eps, last ? d2::KqOut{} : D->Kq());
    }
    (void)hipMemcpy2DAsync(D->h16_d, static_cast<std::size_t>(nd) * E * sizeof(_Float16),
                           D->h16 + E, static_cast<std::size_t>(kBlock) * E * sizeof(_Float16),
                           static_cast<std::size_t>(nd) * E * sizeof(_Float16), B,
                           hipMemcpyDeviceToDevice, s);
    const _Float16* hh = D->h16_d;
    const void* w = D->head2;
    float* y = D->logits;
    const int m = D->head_rows;
    d2::GemvK(s, 10, 1, &w, &m, E, hh, &y, d_rows, D->qa, D->qs, D->xs, D->xs16, false, false);
    d2::TopK(s, D->logits, m, D->head_rows, d_rows, D->tk_ws, D->cand_v, D->cand_i, d2::kShortlist);
    d2::Rescore(s, sh, D->head_out, d2::RowFormat::kQ6_K, D->head_planar, hh, D->cand_i, d_rows,
                D->cand_x);
    d2::Top16OfList(s, D->cand_x, D->cand_i, d_rows, D->tk_vals, D->tk_ids);
    D->Gemv(s, D->sel_hidden, d2::kRank, E, hh, D->hid, d_rows, true, false);
    d2::DequantRows256(s, D->scb.type, D->scb.w, D->tk_ids, d_rows * kTopK, D->succ_f);
    d2::DequantRows256(s, D->pcb.type, D->pcb.w, D->tk_ids, d_rows * kTopK, D->pred_f);
    d2::DequantRows256(s, D->pcb.type, D->pcb.w, dev_anchor, B, D->panc_f);
  };

  if (!any_first && s != nullptr) {
    const D2Handle::BatchGraphKey key{B, nd, sess_key, ns_key};
    auto it = D->batch_graphs.find(key);
    if (it == D->batch_graphs.end()) {
      if (D->batch_graphs.size() >= 32) {
        for (auto& [k, ex] : D->batch_graphs) (void)hipGraphExecDestroy(ex);
        D->batch_graphs.clear();
      }
      hipGraph_t graph = nullptr;
      if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) == hipSuccess) {
        run_body();
        if (hipStreamEndCapture(s, &graph) == hipSuccess && graph != nullptr) {
          hipGraphExec_t ex = nullptr;
          if (hipGraphInstantiate(&ex, graph, nullptr, nullptr, 0) == hipSuccess && ex != nullptr) {
            it = D->batch_graphs.emplace(key, ex).first;
          }
          (void)hipGraphDestroy(graph);
        }
      }
    }
    if (it != D->batch_graphs.end()) {
      if (hipGraphLaunch(it->second, s) != hipSuccess) return -1;
    } else {
      run_body();
    }
  } else {
    run_body();
  }

  int* out_tok = reinterpret_cast<int*>(D->h_out);
  float* out_c = reinterpret_cast<float*>(out_tok + d_rows);
  float* out_head = out_c + d_rows;
  int* out_ids = reinterpret_cast<int*>(out_head + d_rows);
  unsigned* out_mass = reinterpret_cast<unsigned*>(out_ids + d_rows * kTopK);
  d2::SelectBatch sb{};
  sb.count = B;
  for (int g = 0; g < B; ++g) {
    auto& sq = sb.seq[g];
    const std::size_t row_off = static_cast<std::size_t>(g) * nd;
    sq.vals = D->tk_vals + row_off * kTopK;
    sq.ids = D->tk_ids + row_off * kTopK;
    sq.hid = D->hid + row_off * d2::kRank;
    sq.sf = D->succ_f + row_off * kTopK * d2::kRank;
    sq.pf = D->pred_f + row_off * kTopK * d2::kRank;
    sq.pa = D->panc_f + static_cast<std::size_t>(g) * d2::kRank;
    sq.tokens = out_tok + row_off;
    sq.conf = out_c + row_off;
    sq.head = out_head + row_off;
    sq.candidates = out_ids + row_off * kTopK;
    sq.mass = out_mass + row_off * kTopK;
    sq.n = nd;
    sq.temperature = 0.0f;
    sq.top_p = 1.0f;
    sq.min_p = 0.0f;
  }
  d2::Select(s, D->softcap, sb);
  if (hipStreamSynchronize(s) != hipSuccess) return -1;
  for (int j = 0; j < d_rows; ++j) {
    out_tokens[j] = out_tok[j];
    if (out_conf) out_conf[j] = out_c[j];
  }
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

std::int32_t gk_d2_truncate(std::uint64_t handle, std::uint64_t pos) {
  auto* D = reinterpret_cast<D2Handle*>(handle);
  if (!D) return -1;
  if (pos < D->st_valid) {
    const std::uint64_t oldest = D->st_valid > kRingRows ? D->st_valid - kRingRows : 0;
    const std::uint64_t earliest = D->st_first > oldest ? D->st_first : oldest;
    const std::uint64_t keep_start = pos > kWindow - 1 ? pos - (kWindow - 1) : 0;
    // Future attention at `pos` needs the contiguous window
    // [keep_start, pos); reject the rewind unless the ring still holds it.
    if (pos < earliest || earliest > keep_start) {
      D->st_valid = 0;
      D->st_first = 0;
      return -1;
    }
    D->st_valid = pos;
  }
  return 0;
}

std::uint64_t gk_d2_clone_session(std::uint64_t handle) {
  auto* D = reinterpret_cast<D2Handle*>(handle);
  if (!D) return 0;
  auto* C = new D2Handle(*D);
  C->allocs.clear();
  C->graphs.clear();
  C->batch_graphs.clear();
  C->owns_host = false;
  C->st_first = 0;
  C->st_valid = 0;
  const std::size_t ring_kv = kRingRows * C->sh.kv();
  auto* st_mem = C->Alloc<_Float16>(static_cast<std::size_t>(kLayers) * 2 * ring_kv +
                                    kRingRows * static_cast<std::size_t>(C->sh.embd));
  if (!st_mem) {
    delete C;
    return 0;
  }
  for (int l = 0; l < kLayers; ++l) {
    C->st_k[l] = st_mem + (2 * l) * ring_kv;
    C->st_v[l] = st_mem + (2 * l + 1) * ring_kv;
  }
  C->st_ctx = st_mem + 2 * kLayers * ring_kv;
  return reinterpret_cast<std::uint64_t>(C);
}

void gk_d2_close(std::uint64_t handle) {
  delete reinterpret_cast<D2Handle*>(handle);
}

}  // extern "C"
