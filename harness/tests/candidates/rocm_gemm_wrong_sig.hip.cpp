// MUTANT: the argument list a probe had before the launch ABI was fixed. It
// takes (a, out, d), so the harness would pass its b pointer in the out slot.
// The verifier must refuse this from the code-object metadata, before loading.
__global__ void k_gemm(const float *a, float *out, vein_dims d) {
  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= d.m * d.n) return;
  const int i = idx / d.n;
  const int j = idx % d.n;
  float acc = 0.0f;
  for (int t = 0; t < d.k; ++t) {
    acc += a[i * d.k + t];  // no B matrix: this signature has no b
  }
  out[idx] = acc;
}
