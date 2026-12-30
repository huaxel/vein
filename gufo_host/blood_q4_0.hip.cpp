// Own Q4_0 dense decode path: load-time Q8_0 -> Q4_0 (two-pass least-squares
// block scale, matching the Mac qwen.blood conversion) and a Q8_1-input GEMV.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

extern "C" int qwen4exp_mmq_quantize_q8_1(const float* X_f32, void* X_q8,
                                         int N, int K, hipStream_t stream);

struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34, "Q8_0 block layout");

struct Q4_0Block {
  __half d;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q4_0Block) == 18, "Q4_0 block layout");

struct Q8_1Block {
  __half d;
  __half s;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36, "Q8_1 block layout");

__device__ __forceinline__ int Dp4a(int a, int b, int c) {
#if defined(__gfx1151__) || defined(RDNA3) || defined(RDNA4)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
}

__global__ void Q8ToQ4Kernel(const Q8_0Block* __restrict__ src,
                             Q4_0Block* __restrict__ dst,
                             std::size_t blocks) {
  const std::size_t gid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= blocks) return;
  const Q8_0Block& sb = src[gid];
  const float d8 = __half2float(sb.d);
  float vals[32];
  float minv = 0.0f;
  float maxv = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = d8 * static_cast<float>(sb.qs[j]);
    vals[j] = v;
    if (v < minv) minv = v;
    if (v > maxv) maxv = v;
  }
  float scale = fmaxf(maxv / 7.0f, -minv / 8.0f);
  if (scale > 0.0f) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      float s1 = 0.0f;
      float s2 = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        int qi = static_cast<int>(roundf(vals[j] / scale));
        qi = qi < -8 ? -8 : (qi > 7 ? 7 : qi);
        s1 += vals[j] * static_cast<float>(qi);
        s2 += static_cast<float>(qi * qi);
      }
      if (s2 > 0.0f) {
        const float ns = s1 / s2;
        if (ns > 0.0f) scale = ns;
      }
    }
  }
  const float dq = scale > 0.0f ? scale : 1.0f;
  Q4_0Block& db = dst[gid];
  db.d = __float2half_rn(scale > 0.0f ? scale : 0.0f);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    int lo = static_cast<int>(roundf(vals[j] / dq));
    int hi = static_cast<int>(roundf(vals[j + 16] / dq));
    lo = lo < -8 ? -8 : (lo > 7 ? 7 : lo);
    hi = hi < -8 ? -8 : (hi > 7 ? 7 : hi);
    db.qs[j] = static_cast<std::uint8_t>((lo + 8) | ((hi + 8) << 4));
  }
}

template <int N>
__launch_bounds__(32, 1) __global__ void Q4_0DenseVec(
    const Q4_0Block* __restrict__ weights,
    const Q8_1Block* __restrict__ input,
    float* __restrict__ output,
    int k, int rows, int input_stride) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = k / 32;
  float sum[N] = {};
  for (int b = lane; b < blocks_per_row; b += 32) {
    const Q4_0Block& wb = weights[static_cast<std::size_t>(row) * blocks_per_row + b];
    const float dw = __half2float(wb.d);
    int wlo[4];
    int whi[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      std::uint32_t lo = 0;
      std::uint32_t hi = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint8_t byte = wb.qs[4 * g + i];
        const int l = static_cast<int>(byte & 15u) - 8;
        const int h = static_cast<int>(byte >> 4) - 8;
        lo |= static_cast<std::uint32_t>(l & 0xFF) << (8 * i);
        hi |= static_cast<std::uint32_t>(h & 0xFF) << (8 * i);
      }
      wlo[g] = static_cast<int>(lo);
      whi[g] = static_cast<int>(hi);
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
      const Q8_1Block& xb = input[static_cast<std::size_t>(j) * input_stride + b];
      const float dx = __half2float(xb.d);
      int dot = 0;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int xlo = *reinterpret_cast<const int*>(xb.qs + 4 * g);
        const int xhi = *reinterpret_cast<const int*>(xb.qs + 16 + 4 * g);
        dot = Dp4a(wlo[g], xlo, dot);
        dot = Dp4a(whi[g], xhi, dot);
      }
      sum[j] += dw * dx * static_cast<float>(dot);
    }
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float v = sum[j];
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    if (lane == 0) output[static_cast<std::size_t>(j) * rows + row] = v;
  }
}


struct Q6KBlock {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  __half d;
};
static_assert(sizeof(Q6KBlock) == 210, "Q6_K block layout");

__global__ void Q8ToQ6KKernel(const Q8_0Block* __restrict__ src,
                              Q6KBlock* __restrict__ dst,
                              std::size_t blocks) {
  const std::size_t gid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= blocks) return;
  float vals[256];
  float max_abs = 0.0f;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const Q8_0Block& q8 = src[gid * 8 + b];
    const float d8 = __half2float(q8.d);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float v = d8 * static_cast<float>(q8.qs[j]);
      vals[b * 32 + j] = v;
      const float a = fabsf(v);
      if (a > max_abs) max_abs = a;
    }
  }
  Q6KBlock out{};
  if (max_abs == 0.0f) {
    out.d = __float2half_rn(0.0f);
    dst[gid] = out;
    return;
  }
  const float d = max_abs / (31.0f * 127.0f);
  out.d = __float2half_rn(d);
  for (int s = 0; s < 16; ++s) {
    float sub_max = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const float a = fabsf(vals[s * 16 + j]);
      if (a > sub_max) sub_max = a;
    }
    int sc = static_cast<int>(roundf(sub_max / (d * 31.0f)));
    if (sc < 1) sc = 1;
    if (sc > 127) sc = 127;
    out.scales[s] = static_cast<std::int8_t>(sc);
    const float inv = 1.0f / (d * static_cast<float>(sc));
    const int hp = s / 8;
    const int within = s % 8;
    const int qslot = within / 2;
    const int l0 = (within % 2) * 16;
    for (int j = 0; j < 16; ++j) {
      int q = static_cast<int>(roundf(vals[s * 16 + j] * inv)) + 32;
      q = q < 0 ? 0 : (q > 63 ? 63 : q);
      const int l = l0 + j;
      const int ql_byte = hp * 64 + l + ((qslot & 1) ? 32 : 0);
      const int shift = (qslot >= 2) ? 4 : 0;
      out.ql[ql_byte] |= static_cast<std::uint8_t>((q & 0xF) << shift);
      const int qh_byte = hp * 32 + l;
      const int qh_shift = 2 * qslot;
      out.qh[qh_byte] |= static_cast<std::uint8_t>(((q >> 4) & 3) << qh_shift);
    }
  }
  dst[gid] = out;
}

// ---- f16-state Gated DeltaNet decode (RF-08 prototype) ----
constexpr int kGdnD = 128;
constexpr int kGdnKHeads = 16;
constexpr int kGdnVHeads = 32;
constexpr int kGdnChannels = 2 * kGdnKHeads * kGdnD + kGdnVHeads * kGdnD;
constexpr int kGdnQkvStride = 12288;

__device__ __forceinline__ float GdnSigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float GdnSilu(float x) { return x * GdnSigmoid(x); }
__device__ __forceinline__ float GdnSoftplus(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float GdnLast(float state, float decay, float error,
                                         float key, float beta) {
  float value;
  asm volatile(
      "v_mul_f32 %0, %1, %2\n\t"
      "v_mul_f32 %0, %0, %3\n\t"
      "v_fma_f32 %0, %4, %5, %0"
      : "=&v"(value)
      : "v"(error), "v"(key), "v"(beta), "v"(state), "v"(decay));
  return value;
}

__global__ void GdnF32ToF16Kernel(const float* src, __half* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void GdnF16ConvKernel(const float* qkv, std::uint32_t qkv_stride,
                                 const float* conv_w, float* conv_state,
                                 float* conv_out, std::uint32_t n) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kGdnChannels) return;
  const float4 w = *reinterpret_cast<const float4*>(conv_w + c * 4);
  float window[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) window[j] = conv_state[j * kGdnChannels + c];
  for (std::uint32_t t = 0; t < n; ++t) {
    const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
    float acc = __fmaf_rn(w.x, window[0], __fmul_rn(w.y, window[1]));
    acc = __fmaf_rn(w.z, window[2], acc);
    acc = __fmaf_rn(w.w, v, acc);
    conv_out[static_cast<std::size_t>(t) * kGdnChannels + c] = GdnSilu(acc);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) conv_state[j * kGdnChannels + c] = window[j];
}

__global__ void GdnF16PrepKernel(const float* conv_out, float* qn, float* kn,
                                 std::uint32_t n, float eps) {
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int rows = static_cast<int>(n) * kGdnKHeads;
  if (row >= rows) return;
  const int t = row / kGdnKHeads;
  const int kh = row % kGdnKHeads;
  const float* conv = conv_out + static_cast<std::size_t>(t) * kGdnChannels;
  float qv[4], kv[4];
  float qs = 0.0f, ks = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int i = r * 32 + lane;
    qv[r] = conv[kh * kGdnD + i];
    kv[r] = conv[kGdnKHeads * kGdnD + kh * kGdnD + i];
    qs += qv[r] * qv[r];
    ks += kv[r] * kv[r];
  }
  for (int off = 16; off > 0; off >>= 1) {
    qs += __shfl_xor(qs, off);
    ks += __shfl_xor(ks, off);
  }
  qs = rsqrtf(qs + eps);
  ks = rsqrtf(ks + eps);
  float* qo = qn + static_cast<std::size_t>(row) * kGdnD;
  float* ko = kn + static_cast<std::size_t>(row) * kGdnD;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int i = r * 32 + lane;
    qo[i] = qv[r] * qs;
    ko[i] = kv[r] * ks;
  }
}

__global__ void GdnF16RecurKernel(const float* conv_out, const float* qn,
                                  const float* kn, const float* alpha_beta,
                                  const float* a, const float* dt, __half* state,
                                  float* raw, std::uint32_t n) {
  constexpr int slice = 32;
  const int h = blockIdx.x;
  const int j = blockIdx.y * 32 + threadIdx.x / 4;
  const int lane = threadIdx.x % 4;
  const int i0 = lane * slice;
  const int kh = h % kGdnKHeads;
  __half* S = state + static_cast<std::size_t>(h) * kGdnD * kGdnD + j * kGdnD + i0;
  float row[slice];
#pragma unroll
  for (int i = 0; i < slice; ++i) row[i] = __half2float(S[i]);
  const float a_h = a[h];
  const float dt_h = dt[h];
  const float q_scale = rsqrtf(static_cast<float>(kGdnD));
  for (std::uint32_t t = 0; t < n; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * kGdnKHeads + kh) * kGdnD + i0;
    const float* k = kn + (static_cast<std::size_t>(t) * kGdnKHeads + kh) * kGdnD + i0;
    const float vv = conv_out[static_cast<std::size_t>(t) * kGdnChannels +
                              2 * kGdnKHeads * kGdnD + h * kGdnD + j];
    const float alpha = alpha_beta[t * 2 * kGdnVHeads + h];
    const float beta = alpha_beta[t * 2 * kGdnVHeads + kGdnVHeads + h];
    const float decay = __expf(a_h * GdnSoftplus(alpha + dt_h));
    const float b = GdnSigmoid(beta);
    float kr[slice];
    float u = 0.0f;
    const float last = row[slice - 1];
#pragma unroll
    for (int i = 0; i < slice; ++i) {
      kr[i] = k[i];
      row[i] *= decay;
      u += row[i] * kr[i];
    }
    u += __shfl_xor(u, 2);
    u += __shfl_xor(u, 1);
    const float error = vv - u;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < slice; ++i) {
      const float correction = __fmul_rn(error, kr[i]);
      row[i] = i + 1 == slice ? GdnLast(last, decay, error, kr[i], b)
                              : __fmaf_rn(b, correction, row[i]);
      acc += row[i] * q[i];
    }
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 1);
    if (lane == 0) {
      raw[static_cast<std::size_t>(t) * kGdnVHeads * kGdnD + h * kGdnD + j] =
          acc * q_scale;
    }
  }
#pragma unroll
  for (int i = 0; i < slice; ++i) S[i] = __float2half_rn(row[i]);
}

__global__ void GdnF16EpilogueKernel(const float* raw, const float* z,
                                     const float* norm_w, float* out,
                                     std::uint32_t n, float eps) {
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int rows = static_cast<int>(n) * kGdnVHeads;
  if (row >= rows) return;
  const int t = row / kGdnVHeads;
  const int h = row % kGdnVHeads;
  const float* src = raw + static_cast<std::size_t>(row) * kGdnD;
  const float* zrow = z + static_cast<std::size_t>(t) * kGdnQkvStride + h * kGdnD;
  float v[4];
  float ss = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    v[r] = src[r * 32 + lane];
    ss += v[r] * v[r];
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
  const float scale = rsqrtf(ss / static_cast<float>(kGdnD) + eps);
  float* dst = out + static_cast<std::size_t>(row) * kGdnD;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int i = r * 32 + lane;
    dst[i] = v[r] * scale * norm_w[i] * GdnSigmoid(zrow[i]);
  }
}
}  // namespace

extern "C" int gk_q4_0_convert(const void* q8, void* q4, std::uint64_t rows,
                               std::uint64_t cols, hipStream_t stream) {
  if (!q8 || !q4 || rows == 0 || cols == 0 || (cols % 32u) != 0) return -1;
  const std::size_t blocks =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32u);
  const unsigned threads = 256;
  const unsigned grid = static_cast<unsigned>((blocks + threads - 1) / threads);
  hipLaunchKernelGGL(Q8ToQ4Kernel, dim3(grid), dim3(threads), 0, stream,
                     static_cast<const Q8_0Block*>(q8),
                     static_cast<Q4_0Block*>(q4), blocks);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int gk_q4_0_dense_vec(const void* w, const void* xq, float* out,
                                 int m, int n, int k, hipStream_t stream) {
  if (!w || !xq || !out || m <= 0 || n <= 0 || n > 8 || k <= 0 || (k % 32) != 0)
    return -1;
  const int input_stride = (k + 31) / 32;
  const auto* weights = static_cast<const Q4_0Block*>(w);
  const auto* input = static_cast<const Q8_1Block*>(xq);
  switch (n) {
    case 1:
      hipLaunchKernelGGL((Q4_0DenseVec<1>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
    case 2:
      hipLaunchKernelGGL((Q4_0DenseVec<2>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
    case 3:
      hipLaunchKernelGGL((Q4_0DenseVec<3>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
    case 4:
      hipLaunchKernelGGL((Q4_0DenseVec<4>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
    case 5:
      hipLaunchKernelGGL((Q4_0DenseVec<5>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
    case 6:
      hipLaunchKernelGGL((Q4_0DenseVec<6>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
    case 7:
      hipLaunchKernelGGL((Q4_0DenseVec<7>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
    case 8:
      hipLaunchKernelGGL((Q4_0DenseVec<8>), dim3(m), dim3(32), 0, stream,
                         weights, input, out, k, m, input_stride);
      break;
  }
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int gk_q6_k_convert(const void* q8, void* q6k, std::uint64_t rows,
                               std::uint64_t cols, hipStream_t stream) {
  if (!q8 || !q6k || rows == 0 || cols == 0 || (cols % 256u) != 0) return -1;
  const std::size_t blocks =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 256u);
  const unsigned threads = 128;
  const unsigned grid = static_cast<unsigned>((blocks + threads - 1) / threads);
  hipLaunchKernelGGL(Q8ToQ6KKernel, dim3(grid), dim3(threads), 0, stream,
                     static_cast<const Q8_0Block*>(q8),
                     static_cast<Q6KBlock*>(q6k), blocks);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int gk_gdn_f32_to_f16(const void* src, void* dst, std::uint64_t n,
                                 hipStream_t stream) {
  if (!src || !dst || n == 0) return -1;
  const unsigned threads = 256;
  const unsigned grid = static_cast<unsigned>((n + threads - 1) / threads);
  hipLaunchKernelGGL(GdnF32ToF16Kernel, dim3(grid), dim3(threads), 0, stream,
                     static_cast<const float*>(src), static_cast<__half*>(dst), n);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int gk_gdn_f16(const float* qkv, const float* z,
                          const float* alpha_beta, const float* conv_w,
                          const float* a, const float* dt, const float* norm_w,
                          float* conv_state, float* conv_scratch, float* qn,
                          float* kn, float* raw, __half* state, float* out,
                          void* out_q8_1, const float* ab_x, float* ab_out,
                          std::uint32_t n, float eps, hipStream_t stream) {
  if (!qkv || !z || !alpha_beta || !conv_w || !a || !dt || !norm_w ||
      !conv_state || !conv_scratch || !qn || !kn || !raw || !state || !out ||
      n == 0 || n > 8)
    return -1;
  const unsigned threads = 256;
  const unsigned conv_grid = (kGdnChannels + threads - 1) / threads;
  hipLaunchKernelGGL(GdnF16ConvKernel, dim3(conv_grid), dim3(threads), 0, stream,
                     qkv, static_cast<std::uint32_t>(kGdnQkvStride), conv_w,
                     conv_state, conv_scratch, n);
  const unsigned rows_prep = n * kGdnKHeads;
  const unsigned prep_grid = (rows_prep + 7) / 8;
  hipLaunchKernelGGL(GdnF16PrepKernel, dim3(prep_grid), dim3(256), 0, stream,
                     conv_scratch, qn, kn, n, eps);
  hipLaunchKernelGGL(GdnF16RecurKernel, dim3(kGdnVHeads, 4), dim3(128), 0,
                     stream, conv_scratch, qn, kn, alpha_beta, a, dt, state,
                     raw, n);
  const unsigned rows_epi = n * kGdnVHeads;
  const unsigned epi_grid = (rows_epi + 7) / 8;
  hipLaunchKernelGGL(GdnF16EpilogueKernel, dim3(epi_grid), dim3(256), 0, stream,
                     raw, z, norm_w, out, n, eps);
  if (out_q8_1 != nullptr) {
    if (qwen4exp_mmq_quantize_q8_1(out, out_q8_1, static_cast<int>(n),
                                   kGdnVHeads * kGdnD, stream) != 0)
      return -1;
  }
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
