// MUTANT: scribbles on its read-only input, which must be caught even though the
// corrupted value is only noticed by a later case.
kernel void k_gemm(device float *a [[buffer(0)]],
                   device const float *b [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   constant vein_dims &d [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  const int m = d.m, n = d.n, k = d.k;
  const int idx = int(gid);
  if (idx >= m * n) return;
  const int i = idx / n;
  const int j = idx % n;
  float acc = 0.0f;
  for (int t = 0; t < k; ++t) {
    acc += a[i * k + t] * b[t * n + j];
  }
  out[idx] = acc;
  a[0] = 0.0f;  // clobbers a buffer the kernel declared read-only
}
