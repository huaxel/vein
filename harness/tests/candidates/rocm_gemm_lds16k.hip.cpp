// Correct f32 GEMM that also declares 16 KiB of group memory, so the resource
// gate can be driven by the kernel group segment the code object reports
// (16,384 bytes) rather than by the device maximum shared memory (64 KiB).
__global__ void k_gemm(const float *a, const float *b, float *out,
                       vein_dims d) {
  __shared__ float scratch[4096];
  // A volatile store keeps the array in the code object; it is never read, so
  // it cannot change the result.
  volatile float *volatile_scratch = scratch;
  volatile_scratch[threadIdx.x & 4095u] = 0.0f;
  __syncthreads();
  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= d.m * d.n) return;
  const int i = idx / d.n;
  const int j = idx % d.n;
  float acc = 0.0f;
  for (int t = 0; t < d.k; ++t) {
    acc += a[i * d.k + t] * b[t * d.n + j];
  }
  out[idx] = acc;
}
