// Declares 16 KiB of threadgroup memory, which the static gate rejects when the
// contract budget is smaller. Also a correct RMSNorm, so only the gate differs.
kernel void k_rmsnorm(device const float *x [[buffer(0)]],
                      device const float *w [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant vein_dims &d [[buffer(3)]],
                      uint gid [[thread_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[4096];
  const int n = d.m;
  scratch[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ss = 0.0f;
  for (int i = int(tid); i < n; i += 256) ss += x[i] * x[i];
  scratch[tid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (int i = 0; i < 256; ++i) total += scratch[i];
    scratch[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = scratch[0] / float(n);
  const float scale = rsqrt(mean + d.eps);
  for (int i = int(tid); i < n; i += 256) {
    out[i] = x[i] * scale * w[i];
  }
}
