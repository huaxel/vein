// MUTANT: accumulates in half instead of the contracted fp32. _Float16 is a
// language type, so the kernel needs no extra header.
__global__ void k_gemm(const float *a, const float *b, float *out,
                       vein_dims d) {
  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= d.m * d.n) return;
  const int i = idx / d.n;
  const int j = idx % d.n;
  _Float16 acc = (_Float16)0.0f;
  for (int t = 0; t < d.k; ++t) {
    acc += (_Float16)(a[i * d.k + t] * b[t * d.n + j]);
  }
  out[idx] = (float)acc;
}
