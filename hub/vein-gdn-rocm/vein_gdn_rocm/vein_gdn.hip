// Gated DeltaNet / Qwen3.5 linear-attention ops for ROCm (gfx1151 draft).
//
// The recurrence kernel follows the register-resident, value-row-per-thread-
// group design used by Gufo's MIT-licensed kernels_gdn.hip.cpp (one thread
// group owns kRowsPerBlock value rows of one head; 32/16/8 lanes split the
// 128-key row depending on T, each lane holding a contiguous slice of the
// state in registers).
// Everything else here is implemented for the torch-facing op contract of the
// ggml-gated-delta-net Hub kernel (MIT), so transformers' Qwen3_5GatedDeltaNet
// layer mapping can target gfx1151.

#include <torch/torch.h>
#include <torch/headeronly/version.h>
#include <c10/hip/HIPStream.h>
#include <c10/hip/HIPGuard.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "torch_binding.h"

namespace {

#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR <= 10
using DeviceGuard = c10::hip::HIPGuard;
inline hipStream_t current_stream() { return c10::hip::getCurrentHIPStream(); }
#else
using DeviceGuard = c10::cuda::CUDAGuard;
inline hipStream_t current_stream() { return c10::cuda::getCurrentCUDAStream(); }
#endif

constexpr int kGdnDim = 128;
constexpr int kRowsPerBlock = 32;

inline at::Tensor as_f32(const at::Tensor& t) {
  return t.scalar_type() == at::kFloat ? t.contiguous() : t.to(at::kFloat).contiguous();
}

__global__ void l2_norm_kernel(const float* __restrict__ x, float* __restrict__ y,
                               int64_t rows, int64_t cols, float eps) {
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const float* xr = x + row * cols;
  float* yr = y + row * cols;
  float sum = 0.0f;
  for (int64_t i = lane; i < cols; i += 32) {
    const float v = xr[i];
    sum += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
  const float scale = 1.0f / fmaxf(sqrtf(sum), eps);
  for (int64_t i = lane; i < cols; i += 32) yr[i] = xr[i] * scale;
}

__global__ void delta_gates_kernel(const float* __restrict__ b, const float* __restrict__ a,
                                   const float* __restrict__ a_log,
                                   const float* __restrict__ dt_bias,
                                   float* __restrict__ beta, float* __restrict__ g,
                                   int64_t total, int n_heads) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int h = static_cast<int>(i % n_heads);
  beta[i] = 1.0f / (1.0f + __expf(-b[i]));
  const float x = a[i] + dt_bias[h];
  const float sp = x > 20.0f ? x : log1pf(__expf(x));
  g[i] = -__expf(a_log[h]) * sp;
}

__global__ void rms_norm_gate_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ gate, float* __restrict__ y,
                                     int64_t rows, int64_t cols, float eps) {
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const float* xr = x + row * cols;
  const float* gr = gate + row * cols;
  float* yr = y + row * cols;
  float sum = 0.0f;
  for (int64_t i = lane; i < cols; i += 32) {
    const float v = xr[i];
    sum += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
  const float scale = rsqrtf(sum / static_cast<float>(cols) + eps);
  for (int64_t i = lane; i < cols; i += 32) {
    const float gv = gr[i];
    yr[i] = (xr[i] * scale) * w[i] * (gv / (1.0f + __expf(-gv)));
  }
}

template <typename state_t, typename in_t>
__global__ void causal_conv_update_kernel(state_t* __restrict__ state,
                                          const in_t* __restrict__ x,
                                          const in_t* __restrict__ weight,
                                          const in_t* __restrict__ bias,
                                          float* __restrict__ out, int total_rows, int channels,
                                          int swidth, int k, int has_bias, int silu_act) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_rows) return;
  const int c = idx % channels;
  state_t* s = state + static_cast<int64_t>(idx) * swidth;
  const float xv = static_cast<float>(x[idx]);
  float acc = has_bias ? static_cast<float>(bias[c]) : 0.0f;
  const in_t* w = weight + static_cast<int64_t>(c) * k;
  const int offset = swidth + 1 - k;
  for (int i = 0; i < k; ++i) {
    const int j = offset + i;
    const float v = j < swidth ? static_cast<float>(s[j]) : xv;
    acc += static_cast<float>(w[i]) * v;
  }
  for (int i = 0; i < swidth - 1; ++i) s[i] = s[i + 1];
  if (swidth > 0) s[swidth - 1] = static_cast<state_t>(xv);
  out[idx] = silu_act ? acc / (1.0f + __expf(-acc)) : acc;
}

// Fused single-token decode path for Qwen3.5: causal depthwise conv update +
// SiLU + q/k L2-normalization over head_dim=128 in one launch. Layout matches
// the layer's transposed conv input: x is [B, C, 1] with channels ordered
// [q(all key heads) | k(all key heads) | v(all value heads)], where every head
// has dim 128. One block owns one key head h and the R = Hv/Hk value heads that
// receive its repeated q/k; threads cover q[h], k[h] and v[h*R:(h+1)*R].
// The conv output is rounded through the state dtype before norm so results
// match `causal_conv_update(...).to(dtype)` followed by `l2_norm`.
template <typename state_t, typename in_t>
__global__ void causal_conv_update_qk_l2_norm_kernel(
    state_t* __restrict__ state, const in_t* __restrict__ x,
    const in_t* __restrict__ weight, const in_t* __restrict__ bias,
    float* __restrict__ out, int batch, int channels, int swidth, int k,
    int key_dim, int n_key_heads, int ratio, int has_bias, int silu_act, float eps) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= n_key_heads || b >= batch) return;
  const int tid = threadIdx.x;
  const int n_threads = 256 + ratio * 128;
  if (tid >= n_threads) return;

  int c;
  if (tid < 128) {
    c = h * 128 + tid;
  } else if (tid < 256) {
    c = key_dim + h * 128 + (tid - 128);
  } else {
    c = 2 * key_dim + (h * ratio) * 128 + (tid - 256);
  }

  const int row = b * channels + c;
  state_t* s = state + static_cast<int64_t>(row) * swidth;
  const float xv = static_cast<float>(x[row]);
  float acc = has_bias ? static_cast<float>(bias[c]) : 0.0f;
  const in_t* w = weight + static_cast<int64_t>(c) * k;
  const int offset = swidth + 1 - k;
  for (int i = 0; i < k; ++i) {
    const int j = offset + i;
    const float v = j < swidth ? static_cast<float>(s[j]) : xv;
    acc += static_cast<float>(w[i]) * v;
  }
  for (int i = 0; i < swidth - 1; ++i) s[i] = s[i + 1];
  if (swidth > 0) s[swidth - 1] = static_cast<state_t>(xv);
  const float activated = silu_act ? acc / (1.0f + __expf(-acc)) : acc;
  const float val = static_cast<float>(static_cast<state_t>(activated));

  __shared__ float warp_sums[8];
  if (tid < 256) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float sum = val * val;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) warp_sums[warp] = sum;
  }
  __syncthreads();

  if (tid < 256) {
    const int base = tid < 128 ? 0 : 4;
    const float sum = warp_sums[base] + warp_sums[base + 1] + warp_sums[base + 2] +
                      warp_sums[base + 3];
    const float scale = 1.0f / fmaxf(sqrtf(sum), eps);
    out[row] = val * scale;
  } else {
    out[row] = val;
  }
}

// q/k/v: [B, T, H, 128], g/beta: [B, T, H], state: [B, H, 128, 128]
// ([value][key]), dst: [B*T*H*128 outputs][B*H*128*128 final state].
// Vectorized float4 loads/stores for state/q/k; zero LDS. `kLanes` lanes split
// the 128-key row, so total threads per head scale with kLanes.
//
// Interleaved gfx1151 measurements (Qwen3.5-0.8B shape B=1, H=16, D=128):
// 32 lanes wins at T=1 (4.4 vs 4.7 us for 16 lanes); 16 lanes wins for
// 2<=T<=32 (T=8 8.5 vs 9.9 us, T=16 13.2 vs 14.5 us, T=32 21.8 vs 22.8 us);
// 8 lanes wins for prefill T>32 (T=64 tie at ~38.9 us; T=128 74.2 vs 75.6 us,
// T=256 132.7 vs 140.1 us, T=512 277.8 vs 290.5 us); 32 lanes regresses for
// T>=2 from wave/register pressure. All variants match to <=1.2e-7 max diff.
template <int kLanes>
__global__ __launch_bounds__(kRowsPerBlock * kLanes) void gated_delta_net_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    const float* __restrict__ state, float* __restrict__ dst, int B, int T, int H) {
  constexpr int kSlice = kGdnDim / kLanes;
  constexpr int kSlice4 = kSlice / 4;
  const int h = blockIdx.x;
  const int row = blockIdx.y * kRowsPerBlock + (threadIdx.x / kLanes);
  const int lane = threadIdx.x % kLanes;
  const int b = blockIdx.z;
  if (row >= kGdnDim || h >= H || b >= B) return;
  const int i0 = lane * kSlice;

  const size_t state_index =
      ((static_cast<size_t>(b) * H + h) * kGdnDim + row) * kGdnDim + i0;
  float4 s[kSlice4];
  const float4* sp = reinterpret_cast<const float4*>(state + state_index);
#pragma unroll
  for (int i = 0; i < kSlice4; ++i) s[i] = sp[i];

  const size_t n_out = static_cast<size_t>(B) * T * H * kGdnDim;
  float* dst_out = dst;
  float* dst_state = dst + n_out;
  const float scale = rsqrtf(static_cast<float>(kGdnDim));

  for (int t = 0; t < T; ++t) {
    const size_t th = (static_cast<size_t>(b) * T + t) * H + h;
    const float decay = __expf(g[th]);
    const float bv = beta[th];
    const float4* qp = reinterpret_cast<const float4*>(q + th * kGdnDim + i0);
    const float4* kp = reinterpret_cast<const float4*>(k + th * kGdnDim + i0);
    const float vv = v[th * kGdnDim + row];

    float4 kv[kSlice4];
    float u = 0.0f;
#pragma unroll
    for (int i = 0; i < kSlice4; ++i) {
      kv[i] = kp[i];
      s[i].x *= decay;
      s[i].y *= decay;
      s[i].z *= decay;
      s[i].w *= decay;
      u += s[i].x * kv[i].x + s[i].y * kv[i].y + s[i].z * kv[i].z + s[i].w * kv[i].w;
    }
#pragma unroll
    for (int off = 1; off < kLanes; off <<= 1) u += __shfl_xor(u, off);

    const float err = (vv - u) * bv;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kSlice4; ++i) {
      const float4 qv = qp[i];
      s[i].x += err * kv[i].x;
      s[i].y += err * kv[i].y;
      s[i].z += err * kv[i].z;
      s[i].w += err * kv[i].w;
      acc += s[i].x * qv.x + s[i].y * qv.y + s[i].z * qv.z + s[i].w * qv.w;
    }
#pragma unroll
    for (int off = 1; off < kLanes; off <<= 1) acc += __shfl_xor(acc, off);
    if (lane == 0) dst_out[th * kGdnDim + row] = acc * scale;
  }

  float4* dp = reinterpret_cast<float4*>(dst_state + state_index);
#pragma unroll
  for (int i = 0; i < kSlice4; ++i) dp[i] = s[i];
}

template <int kLanes>
void launch_gated_delta_net(const float* q, const float* k, const float* v, const float* g,
                            const float* beta, const float* state, float* dst, int n_seqs,
                            int n_tokens, int n_heads, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(n_heads),
                  static_cast<unsigned>((kGdnDim + kRowsPerBlock - 1) / kRowsPerBlock),
                  static_cast<unsigned>(n_seqs));
  hipLaunchKernelGGL((gated_delta_net_kernel<kLanes>), grid, dim3(kRowsPerBlock * kLanes), 0,
                     stream, q, k, v, g, beta, state, dst, n_seqs, n_tokens, n_heads);
}

}  // namespace

bool supports_gated_delta_net(int64_t head_dim) { return head_dim == kGdnDim; }

at::Tensor l2_norm(const at::Tensor& x, double eps) {
  TORCH_CHECK(x.is_cuda(), "l2_norm: expected a CUDA/ROCm tensor");
  TORCH_CHECK(x.dim() >= 1, "l2_norm: expected at least 1-D input");
  const DeviceGuard guard(x.device());
  const at::Tensor xc = as_f32(x);
  const int64_t cols = xc.size(-1);
  const int64_t rows = xc.numel() / cols;
  at::Tensor out = at::empty_like(xc);
  const int64_t blocks = (rows + 3) / 4;
  hipStream_t stream = current_stream();
  hipLaunchKernelGGL(l2_norm_kernel, dim3(blocks), dim3(128), 0, stream, xc.data_ptr<float>(),
                     out.data_ptr<float>(), rows, cols, static_cast<float>(eps));
  TORCH_CHECK(hipGetLastError() == hipSuccess, "l2_norm launch failed");
  return out;
}

std::vector<at::Tensor> delta_gates(const at::Tensor& b, const at::Tensor& a,
                                    const at::Tensor& a_log, const at::Tensor& dt_bias) {
  TORCH_CHECK(b.is_cuda(), "delta_gates: expected CUDA/ROCm tensors");
  const DeviceGuard guard(b.device());
  const at::Tensor bc = as_f32(b), ac = as_f32(a), lc = as_f32(a_log), dc = as_f32(dt_bias);
  const int64_t n_heads = lc.numel();
  const int64_t total = bc.numel();
  TORCH_CHECK(n_heads > 0 && dc.numel() == n_heads,
              "delta_gates: a_log and dt_bias must have one value per head");
  TORCH_CHECK(ac.numel() == total && b.size(-1) == n_heads && a.size(-1) == n_heads,
              "delta_gates: b and a must match and have last dim equal to num_heads");
  at::Tensor beta = at::empty_like(bc);
  at::Tensor g = at::empty_like(ac);
  hipStream_t stream = current_stream();
  const int blocks = static_cast<int>((total + 127) / 128);
  hipLaunchKernelGGL(delta_gates_kernel, dim3(blocks), dim3(128), 0, stream,
                     bc.data_ptr<float>(), ac.data_ptr<float>(), lc.data_ptr<float>(),
                     dc.data_ptr<float>(), beta.data_ptr<float>(), g.data_ptr<float>(),
                     total, static_cast<int>(n_heads));
  TORCH_CHECK(hipGetLastError() == hipSuccess, "delta_gates launch failed");
  return {beta, g};
}

at::Tensor rms_norm_gate(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& gate,
                         double eps) {
  TORCH_CHECK(x.is_cuda(), "rms_norm_gate: expected CUDA/ROCm tensors");
  const DeviceGuard guard(x.device());
  const at::Tensor xc = as_f32(x), wc = as_f32(weight), gc = as_f32(gate);
  const int64_t cols = xc.size(-1);
  TORCH_CHECK(wc.numel() == cols && gc.numel() == xc.numel(),
              "rms_norm_gate: shape mismatch");
  const int64_t rows = xc.numel() / cols;
  at::Tensor out = at::empty_like(xc);
  const int64_t blocks = (rows + 3) / 4;
  hipStream_t stream = current_stream();
  hipLaunchKernelGGL(rms_norm_gate_kernel, dim3(blocks), dim3(128), 0, stream,
                     xc.data_ptr<float>(), wc.data_ptr<float>(), gc.data_ptr<float>(),
                     out.data_ptr<float>(), rows, cols, static_cast<float>(eps));
  TORCH_CHECK(hipGetLastError() == hipSuccess, "rms_norm_gate launch failed");
  return out;
}

at::Tensor causal_conv_update(const at::Tensor& state, const at::Tensor& x,
                              const at::Tensor& weight, const std::optional<at::Tensor>& bias,
                              bool silu_act) {
  TORCH_CHECK(state.is_cuda() && x.is_cuda(), "causal_conv_update: expected CUDA/ROCm tensors");
  TORCH_CHECK(state.is_contiguous(),
              "causal_conv_update: state is updated in place and must be contiguous");
  TORCH_CHECK(state.dim() == 2 || state.dim() == 3,
              "causal_conv_update: state must be (C, swidth) or (B, C, swidth)");
  const DeviceGuard guard(state.device());
  const int64_t batch = state.dim() == 3 ? state.size(0) : 1;
  const int64_t channels = state.size(-2);
  const int64_t swidth = state.size(-1);
  const int64_t total_rows = batch * channels;
  const int64_t kk = weight.size(-1);
  TORCH_CHECK(x.numel() == total_rows,
              "causal_conv_update: x must carry one value per (batch, channel)");
  TORCH_CHECK(weight.size(0) == channels && swidth + 1 >= kk,
              "causal_conv_update: weight does not match the state");

  at::Tensor out = at::empty({total_rows}, state.options().dtype(at::kFloat));
  hipStream_t stream = current_stream();
  const int blocks = static_cast<int>((total_rows + 255) / 256);

  const bool same_dtype = (x.scalar_type() == state.scalar_type()) &&
                          (weight.scalar_type() == state.scalar_type()) &&
                          (!bias.has_value() || bias->scalar_type() == state.scalar_type());
  if (same_dtype) {
    const at::Tensor xc = x.contiguous();
    const at::Tensor wc = weight.contiguous();
    const at::Tensor bc = bias.has_value() ? bias->contiguous() : at::Tensor();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, state.scalar_type(), "causal_conv_update_same", [&] {
          hipLaunchKernelGGL(
              (causal_conv_update_kernel<scalar_t, scalar_t>), dim3(blocks), dim3(256), 0, stream,
              state.data_ptr<scalar_t>(), xc.data_ptr<scalar_t>(), wc.data_ptr<scalar_t>(),
              bias.has_value() ? bc.data_ptr<scalar_t>() : nullptr, out.data_ptr<float>(),
              static_cast<int>(total_rows), static_cast<int>(channels), static_cast<int>(swidth),
              static_cast<int>(kk), bias.has_value() ? 1 : 0, silu_act ? 1 : 0);
        });
  } else {
    const at::Tensor xc = as_f32(x).view({-1});
    const at::Tensor wc = as_f32(weight);
    const at::Tensor bc = bias.has_value() ? as_f32(*bias) : at::Tensor();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, state.scalar_type(), "causal_conv_update_mixed", [&] {
          hipLaunchKernelGGL(
              (causal_conv_update_kernel<scalar_t, float>), dim3(blocks), dim3(256), 0, stream,
              state.data_ptr<scalar_t>(), xc.data_ptr<float>(), wc.data_ptr<float>(),
              bias.has_value() ? bc.data_ptr<float>() : nullptr, out.data_ptr<float>(),
              static_cast<int>(total_rows), static_cast<int>(channels), static_cast<int>(swidth),
              static_cast<int>(kk), bias.has_value() ? 1 : 0, silu_act ? 1 : 0);
        });
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "causal_conv_update launch failed");
  return out.view(x.sizes());
}

at::Tensor causal_conv_update_qk_l2_norm(
    const at::Tensor& state, const at::Tensor& x, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias, int64_t n_key_heads, int64_t n_v_heads,
    double eps, bool silu) {
  TORCH_CHECK(state.is_cuda() && x.is_cuda() && weight.is_cuda(),
              "causal_conv_update_qk_l2_norm: expected CUDA/ROCm tensors");
  TORCH_CHECK(state.is_contiguous(),
              "causal_conv_update_qk_l2_norm: state must be contiguous and is updated in place");
  TORCH_CHECK(state.dim() == 2 || state.dim() == 3,
              "causal_conv_update_qk_l2_norm: state must be (C, swidth) or (B, C, swidth)");
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3,
              "causal_conv_update_qk_l2_norm: x must be (B, C, 1) or (C, 1)");
  const DeviceGuard guard(state.device());
  const int64_t batch = state.dim() == 3 ? state.size(0) : 1;
  const int64_t channels = state.size(-2);
  const int64_t swidth = state.size(-1);
  const int64_t kk = weight.size(-1);
  TORCH_CHECK(n_key_heads > 0 && n_v_heads >= n_key_heads && n_v_heads % n_key_heads == 0,
              "causal_conv_update_qk_l2_norm: n_v_heads must be a positive multiple of n_key_heads");
  const int64_t ratio = n_v_heads / n_key_heads;
  TORCH_CHECK(ratio <= 6,
              "causal_conv_update_qk_l2_norm: at most 6 value heads per key head");
  const int64_t key_dim = n_key_heads * 128;
  const int64_t value_dim = n_v_heads * 128;
  TORCH_CHECK(channels == 2 * key_dim + value_dim,
              "causal_conv_update_qk_l2_norm: channel layout must be 2*key_dim + value_dim");
  TORCH_CHECK(weight.size(0) == channels && swidth + 1 >= kk,
              "causal_conv_update_qk_l2_norm: weight does not match the state");
  TORCH_CHECK(x.numel() == batch * channels,
              "causal_conv_update_qk_l2_norm: x must carry one value per (batch, channel)");
  TORCH_CHECK(!bias.has_value() || bias->numel() == channels,
              "causal_conv_update_qk_l2_norm: bias shape mismatch");

  at::Tensor out = at::empty({batch * channels}, state.options().dtype(at::kFloat));
  hipStream_t stream = current_stream();
  const dim3 grid(static_cast<unsigned>(n_key_heads), static_cast<unsigned>(batch));
  const dim3 block(static_cast<unsigned>(256 + ratio * 128));

  const bool same_dtype =
      (x.scalar_type() == state.scalar_type()) &&
      (weight.scalar_type() == state.scalar_type()) &&
      (!bias.has_value() || bias->scalar_type() == state.scalar_type());
  if (same_dtype) {
    const at::Tensor xc = x.contiguous();
    const at::Tensor wc = weight.contiguous();
    const at::Tensor bc = bias.has_value() ? bias->contiguous() : at::Tensor();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, state.scalar_type(),
        "causal_conv_update_qk_l2_norm_same", [&] {
          hipLaunchKernelGGL(
              (causal_conv_update_qk_l2_norm_kernel<scalar_t, scalar_t>), grid, block, 0,
              stream, state.data_ptr<scalar_t>(), xc.data_ptr<scalar_t>(),
              wc.data_ptr<scalar_t>(), bias.has_value() ? bc.data_ptr<scalar_t>() : nullptr,
              out.data_ptr<float>(), static_cast<int>(batch), static_cast<int>(channels),
              static_cast<int>(swidth), static_cast<int>(kk), static_cast<int>(key_dim),
              static_cast<int>(n_key_heads), static_cast<int>(ratio), bias.has_value() ? 1 : 0,
              silu ? 1 : 0, static_cast<float>(eps));
        });
  } else {
    const at::Tensor xc = as_f32(x);
    const at::Tensor wc = as_f32(weight);
    const at::Tensor bc = bias.has_value() ? as_f32(*bias) : at::Tensor();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, state.scalar_type(),
        "causal_conv_update_qk_l2_norm_mixed", [&] {
          hipLaunchKernelGGL(
              (causal_conv_update_qk_l2_norm_kernel<scalar_t, float>), grid, block, 0,
              stream, state.data_ptr<scalar_t>(), xc.data_ptr<float>(),
              wc.data_ptr<float>(), bias.has_value() ? bc.data_ptr<float>() : nullptr,
              out.data_ptr<float>(), static_cast<int>(batch), static_cast<int>(channels),
              static_cast<int>(swidth), static_cast<int>(kk), static_cast<int>(key_dim),
              static_cast<int>(n_key_heads), static_cast<int>(ratio), bias.has_value() ? 1 : 0,
              silu ? 1 : 0, static_cast<float>(eps));
        });
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess,
              "causal_conv_update_qk_l2_norm launch failed");
  return out.view(x.sizes());
}

at::Tensor gated_delta_net(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                           const at::Tensor& g, const at::Tensor& beta, const at::Tensor& state) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && g.is_cuda() && beta.is_cuda() &&
                  state.is_cuda(),
              "gated_delta_net: expected CUDA/ROCm tensors");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
              "gated_delta_net: q, k and v must be (n_seqs, n_tokens, n_heads, head_dim)");
  TORCH_CHECK(g.dim() == 3 && beta.dim() == 3,
              "gated_delta_net: g and beta must be (n_seqs, n_tokens, n_heads)");
  TORCH_CHECK(state.dim() == 4,
              "gated_delta_net: state must be (n_seqs, n_heads, head_dim, head_dim)");
  const int64_t n_seqs = v.size(0), n_tokens = v.size(1), n_heads = v.size(2),
                head_dim = v.size(3);
  TORCH_CHECK(q.size(2) == n_heads && k.size(2) == n_heads,
              "gated_delta_net: q and k must already carry one head per value head");
  TORCH_CHECK(q.size(3) == head_dim && k.size(3) == head_dim,
              "gated_delta_net: head_dim must match across q, k and v");
  TORCH_CHECK(head_dim == kGdnDim, "gated_delta_net: no kernel for head_dim ", head_dim);
  TORCH_CHECK(state.size(0) == n_seqs && state.size(1) == n_heads &&
                  state.size(2) == head_dim && state.size(3) == head_dim,
              "gated_delta_net: state does not match (n_seqs, n_heads, head_dim, head_dim)");
  TORCH_CHECK(g.numel() == n_seqs * n_tokens * n_heads &&
                  beta.numel() == n_seqs * n_tokens * n_heads,
              "gated_delta_net: g/beta shape mismatch");

  const DeviceGuard guard(q.device());
  const at::Tensor qc = as_f32(q), kc = as_f32(k), vc = as_f32(v);
  const at::Tensor gc = as_f32(g), bc = as_f32(beta), sc = as_f32(state);

  const int64_t n_out = n_seqs * n_tokens * n_heads * head_dim;
  const int64_t n_state = n_seqs * n_heads * head_dim * head_dim;
  auto dst = at::empty({n_out + n_state}, vc.options().dtype(at::kFloat));

  hipStream_t stream = current_stream();
  const float* qp = qc.data_ptr<float>();
  const float* kp = kc.data_ptr<float>();
  const float* vp = vc.data_ptr<float>();
  const float* gp = gc.data_ptr<float>();
  const float* bp = bc.data_ptr<float>();
  const float* sp = sc.data_ptr<float>();
  float* dp = dst.data_ptr<float>();
  // 32 lanes favors the single-token decode latency path; 16 lanes covers
  // short prefill / speculative chunks (T<=32); 8 lanes gives the best
  // occupancy for longer prefill on gfx1151.
  if (n_tokens == 1) {
    launch_gated_delta_net<32>(qp, kp, vp, gp, bp, sp, dp, static_cast<int>(n_seqs),
                               static_cast<int>(n_tokens), static_cast<int>(n_heads), stream);
  } else if (n_tokens <= 32) {
    launch_gated_delta_net<16>(qp, kp, vp, gp, bp, sp, dp, static_cast<int>(n_seqs),
                               static_cast<int>(n_tokens), static_cast<int>(n_heads), stream);
  } else {
    launch_gated_delta_net<8>(qp, kp, vp, gp, bp, sp, dp, static_cast<int>(n_seqs),
                              static_cast<int>(n_tokens), static_cast<int>(n_heads), stream);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "gated_delta_net launch failed");
  return dst;
}
