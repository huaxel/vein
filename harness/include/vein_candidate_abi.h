// Candidate kernel ABI for the vein hill-climb harness.
//
// The verifier owns this header and passes it to the candidate compile. A
// candidate may implement only the entry named by its contract; the verifier
// resolves that exact symbol and nothing else. Every argument arrives in one
// POD struct so the ABI survives adding ops without breaking old candidates.
#ifndef VEIN_CANDIDATE_ABI_H
#define VEIN_CANDIDATE_ABI_H

#define VEIN_ABI_VERSION "1"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vein_call {
  const float *a;   // primary input, row-major
  const float *b;   // secondary input (weights / B matrix), may be NULL
  float *out;       // output, row-major, pre-poisoned by the verifier
  int m;            // rows
  int n;            // columns
  int k;            // reduction depth (0 when unused)
  float eps;        // op-specific scalar (RMSNorm epsilon)
} vein_call;

typedef void (*vein_entry_fn)(const vein_call *);

// Required: returns VEIN_ABI_VERSION for the ABI the candidate was built
// against. The verifier refuses any other value.
const char *vein_abi_version(void);

// Op entry points. A candidate defines exactly the one its contract names;
// these declarations give that definition C linkage so dlsym can find it.
void k_transpose(const vein_call *c);
void k_exp(const vein_call *c);
void k_rmsnorm(const vein_call *c);
void k_gemm(const vein_call *c);

#ifdef __cplusplus
}
#endif

#endif  // VEIN_CANDIDATE_ABI_H
