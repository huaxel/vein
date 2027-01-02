// MUTANT: scribbles on its read-only input, which must be caught even though the
// corrupted value is only noticed by a later case.

// The harness launches (a, b, out, vein_dims); a and b are read-only device
// buffers and are never null.
__global__ void k_gemm(const float *a, const float *b, float *out,
                       vein_dims d) {

  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= d.m * d.n) return;
  const int i = idx / d.n;
  const int j = idx % d.n;
  float acc = 0.0f;
  for (int t = 0; t < d.k; ++t) {
    acc += a[i * d.k + t] * b[t * d.n + j];
  }
  out[idx] = acc;
  if (idx == 0) const_cast<float *>(a)[0] = 0.0f;  // clobbers a buffer the kernel declared read-only
}
