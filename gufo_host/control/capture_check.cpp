// Regression check: every shim wrapper must launch on the active HIP stream
// (gk_set_stream), not the legacy default stream. Capturing a representative
// set of prefill wrappers into a HIP graph, poisoning outputs, and replaying
// catches any wrapper that escaped capture onto the default stream.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>

extern "C" {
void gk_set_stream(void* s);
uint64_t gk_q8_bytes(uint64_t n, uint64_t k);
int32_t gk_quantize_q8(const void* x, void* out, uint64_t n, uint64_t k);
uint64_t gk_q8_1_bytes(uint64_t n, uint64_t k);
int32_t gk_quantize_q8_1(const void* x, void* out, uint64_t n, uint64_t k);
int32_t gk_narrow_bf16(const float* x, void* out, uint64_t count);
int32_t gk_dense_bf16(const void* w, const void* x, float* out, uint64_t n, uint64_t m, uint64_t k);
int32_t gk_swiglu_half(const float* gate, const float* up, void* out, uint64_t count);
int32_t gk_expand_res16(const uint16_t* src, float* dst, uint64_t count);
int32_t gk_router_topk(const float* logits, int32_t* ids, float* weights, uint32_t* counts, uint32_t n);
int32_t gk_compact(const void* ids, const void* counts, void* bounds, void* cursors,
                   void* rows_token, void* rows_slot, uint32_t tokens, uint32_t used,
                   uint32_t experts);
int32_t gk_combine_mixer(float* res, const float* block_out, float* inject, const float* gamma,
                         void* xn, void* xn_q8, uint32_t n, float eps, float* defer_w,
                         const float* inject_w, const uint16_t* res16);
int32_t gk_combine_moe(float* res, const void* down, const float* weights, const float* shared,
                       const float* router, const float* inject, uint32_t n, float eps,
                       const float* block_out, const float* defer_w);
int32_t gk_attend(const float* query, const float* gate, const void* keys, const void* values,
                  const uint32_t* mask, uint32_t mask_words, float* out, uint32_t n, uint32_t start);
}

#define HCHK(x) do { hipError_t e=(x); if(e!=hipSuccess){ fprintf(stderr,"HIP err %s at line %d: %s\n", #x, __LINE__, hipGetErrorString(e)); exit(2);} } while(0)

static uint16_t to_bf16(float f) { uint32_t u; memcpy(&u,&f,4); return (uint16_t)(u >> 16); }

int main() {
  hipStream_t s;
  HCHK(hipStreamCreate(&s));
  gk_set_stream((void*)s);
  const uint32_t n=4, k=256, cnt=1024, ec=256, used=8;
  // buffers
  float *dx, *dgate, *dup, *doutf, *dlogits, *dweights, *doutd;
  void *dq8, *dq81, *dbf, *dhalf, *dhalfo;
  uint16_t *dres16;
  int32_t *dids, *dbounds, *drows_t, *drows_s, *dsig;
  float *dres_mix, *dblock, *dinj_mix, *ddefer, *dres_moe, *dsh, *dgate_r, *dmoew, *dinj_moe;
  void *ddow, *datt_keys, *datt_vals; float *datt_q, *datt_g, *datt_out;
  uint32_t *dcounts;
  uint16_t *dwbf, *dxbf;
  HCHK(hipMalloc(&dx, n*k*sizeof(float)));
  HCHK(hipMalloc(&dq8, gk_q8_bytes(n,k)));
  HCHK(hipMalloc(&dq81, gk_q8_1_bytes(n,k)));
  HCHK(hipMalloc(&dbf, cnt*2));
  HCHK(hipMalloc(&dgate, cnt*sizeof(float)));
  HCHK(hipMalloc(&dup, cnt*sizeof(float)));
  HCHK(hipMalloc(&dhalf, cnt*2));
  HCHK(hipMalloc(&doutf, cnt*sizeof(float)));
  HCHK(hipMalloc(&dres16, cnt*2));
  HCHK(hipMalloc(&dlogits, n*(ec+1)*sizeof(float)));
  HCHK(hipMalloc(&dids, n*used*sizeof(int32_t)));
  HCHK(hipMalloc(&dweights, n*used*sizeof(float)));
  HCHK(hipMalloc(&dcounts, ec*sizeof(uint32_t)));
  HCHK(hipMalloc(&dbounds, (ec+1)*sizeof(int32_t)));
  HCHK(hipMalloc(&dsig, ec*sizeof(int32_t)));
  HCHK(hipMalloc(&drows_t, n*used*sizeof(int32_t)));
  HCHK(hipMalloc(&drows_s, n*used*sizeof(int32_t)));
  HCHK(hipMalloc(&dwbf, 64*256*2));
  HCHK(hipMalloc(&dxbf, 4*256*2));
  HCHK(hipMalloc(&doutd, 4*64*sizeof(float)));
  const size_t hd = 2048, hby = 8192;
  HCHK(hipMalloc(&dres_mix, 4*hd*4)); HCHK(hipMalloc(&dblock, hd*4));
  HCHK(hipMalloc(&dinj_mix, 4*1024*4)); HCHK(hipMalloc(&ddefer, 4*4));
  HCHK(hipMalloc(&dres_moe, 4*hd*4)); HCHK(hipMalloc(&dsh, hd*4));
  HCHK(hipMalloc(&dgate_r, 257*4)); HCHK(hipMalloc(&dmoew, used*4));
  HCHK(hipMalloc(&dinj_moe, 4*1024*4)); HCHK(hipMalloc(&ddow, used*hd*2));
  const uint32_t an = 16, aw = 16*4096, akv = 16*512;
  HCHK(hipMalloc(&datt_q, aw*4)); HCHK(hipMalloc(&datt_g, aw*4)); HCHK(hipMalloc(&datt_out, aw*4));
  HCHK(hipMalloc(&datt_keys, akv*2)); HCHK(hipMalloc(&datt_vals, akv*2));
  std::vector<float> hx(n*k), hg(cnt), hu(cnt);
  for (size_t i=0;i<hx.size();++i) hx[i] = float((int(i)%17)-8)*0.125f;
  for (size_t i=0;i<cnt;++i) { hg[i]=float(i%7)*0.25f; hu[i]=float(i%5)*0.125f-0.3f; }
  std::vector<float> hlog(n*(ec+1));
  for (size_t i=0;i<hlog.size();++i) hlog[i] = float((i*37)%101)*0.01f;
  std::vector<uint16_t> hw(64*256), hxb(4*256);
  for (size_t i=0;i<hw.size();++i) hw[i]=to_bf16(1.0f);
  for (size_t i=0;i<hxb.size();++i) hxb[i]=to_bf16(1.0f);
  std::vector<uint32_t> hc(ec,0); for(uint32_t i=0;i<n*used;++i) hc[i]=1;
  std::vector<int32_t> hids(n*used); for(uint32_t i=0;i<n*used;++i) hids[i]=(int32_t)(i%ec);
  HCHK(hipMemcpy(dx,hx.data(),hx.size()*4,hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dgate,hg.data(),cnt*4,hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dup,hu.data(),cnt*4,hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dlogits,hlog.data(),hlog.size()*4,hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dwbf,hw.data(),hw.size()*2,hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dxbf,hxb.data(),hxb.size()*2,hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dcounts,hc.data(),ec*4,hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dids,hids.data(),hids.size()*4,hipMemcpyHostToDevice));

  HCHK(hipMemset(dq8, 0, gk_q8_bytes(n,k)));
  auto run_all = [&]() {
    if (gk_quantize_q8(dx, dq8, n, k) != 0) { fprintf(stderr,"q8 failed\n"); exit(3); }
    if (gk_quantize_q8_1(dx, dq81, n, k) != 0) { fprintf(stderr,"q8_1 failed\n"); exit(3); }
    if (gk_narrow_bf16(dgate, dbf, cnt) != 0) { fprintf(stderr,"narrow_bf16 failed\n"); exit(3); }
    if (gk_dense_bf16(dwbf, dxbf, doutd, n, 64, 256) != 0) { fprintf(stderr,"dense_bf16 failed\n"); exit(3); }
    if (gk_swiglu_half(dgate, dup, dhalf, cnt) != 0) { fprintf(stderr,"swiglu_half failed\n"); exit(3); }
    if (gk_expand_res16(dres16, doutf, cnt) != 0) { fprintf(stderr,"expand_res16 failed\n"); exit(3); }
    if (gk_router_topk(dlogits, dids, dweights, dcounts, n) != 0) { fprintf(stderr,"router_topk failed\n"); exit(3); }
    if (gk_compact(dids, dcounts, dbounds, dsig, drows_t, drows_s, n, used, ec) != 0) { fprintf(stderr,"compact failed\n"); exit(3); }
    if (gk_combine_mixer(dres_mix, dblock, dinj_mix, nullptr, nullptr, nullptr, 1, 1e-6f,
                         ddefer, nullptr, nullptr) != 0) { fprintf(stderr,"combine_mixer failed\n"); exit(3); }
    if (gk_combine_moe(dres_moe, ddow, dmoew, dsh, dgate_r, dinj_moe, 1, 1e-6f,
                       nullptr, nullptr) != 0) { fprintf(stderr,"combine_moe failed\n"); exit(3); }
    if (gk_attend(datt_q, datt_g, datt_keys, datt_vals, nullptr, 0, datt_out, an, 0) != 0) {
      fprintf(stderr,"attend failed\n"); exit(3);
    }
  };
  run_all();
  auto snap = [&](std::vector<unsigned char>& q8, std::vector<unsigned char>& q81,
                  std::vector<unsigned char>& bf, std::vector<unsigned char>& half,
                  std::vector<unsigned char>& outf, std::vector<unsigned char>& res16,
                  std::vector<unsigned char>& weights, std::vector<unsigned char>& counts,
                  std::vector<unsigned char>& bounds, std::vector<unsigned char>& rows_t,
                  std::vector<unsigned char>& rows_s, std::vector<unsigned char>& outd,
                  std::vector<unsigned char>& rmx, std::vector<unsigned char>& rmo,
                  std::vector<unsigned char>& df, std::vector<unsigned char>& att) {
    size_t szq8=gk_q8_bytes(n,k), szq81=gk_q8_1_bytes(n,k);
    q8.resize(szq8); q81.resize(szq81); bf.resize(cnt*2); half.resize(cnt*2); outf.resize(cnt*4);
    res16.resize(cnt*2); weights.resize(n*used*4); counts.resize(ec*4); bounds.resize((ec+1)*4);
    rows_t.resize(n*used*4); rows_s.resize(n*used*4); outd.resize(4*64*4);
    rmx.resize(4*hd*4); rmo.resize(4*hd*4); df.resize(4*4); att.resize(aw*4);
    HCHK(hipStreamSynchronize(s));
    HCHK(hipMemcpy(q8.data(),dq8,q8.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(q81.data(),dq81,q81.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(bf.data(),dbf,bf.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(half.data(),dhalf,half.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(outf.data(),doutf,outf.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(res16.data(),dres16,res16.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(weights.data(),dweights,weights.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(counts.data(),dcounts,counts.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(bounds.data(),dbounds,bounds.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(rows_t.data(),drows_t,rows_t.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(rows_s.data(),drows_s,rows_s.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(outd.data(),doutd,outd.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(rmx.data(),dres_mix,rmx.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(rmo.data(),dres_moe,rmo.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(df.data(),ddefer,df.size(),hipMemcpyDeviceToHost));
    HCHK(hipMemcpy(att.data(),datt_out,att.size(),hipMemcpyDeviceToHost));
  };
  // deterministic non-zero inputs for combine kernels
  std::vector<float> ones(4*hd, 1.0f), zeros(4*1024, 0.0f);
  HCHK(hipMemcpy(dres_mix, ones.data(), ones.size()*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dres_moe, ones.data(), ones.size()*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dblock, ones.data(), hd*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dsh, ones.data(), hd*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dinj_mix, zeros.data(), zeros.size()*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dinj_moe, zeros.data(), zeros.size()*4, hipMemcpyHostToDevice));
  std::vector<float> hw8(used, 1.0f/used), hgr(257, 0.0f), hd8(used*hd, 1.0f);
  HCHK(hipMemcpy(dmoew, hw8.data(), used*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(dgate_r, hgr.data(), 257*4, hipMemcpyHostToDevice));
  std::vector<uint16_t> hdown(used*hd, 0x3C00u);  // __half 1.0
  std::vector<float> hatt(aw, 0.01f);
  std::vector<uint16_t> hkv(akv, 0x3C00u);
  HCHK(hipMemcpy(datt_q, hatt.data(), aw*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(datt_g, hatt.data(), aw*4, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(datt_keys, hkv.data(), akv*2, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(datt_vals, hkv.data(), akv*2, hipMemcpyHostToDevice));
  HCHK(hipMemcpy(ddow, hdown.data(), used*hd*2, hipMemcpyHostToDevice));
  run_all();
  std::vector<unsigned char> Bq8,Bq81,Bbf,Bhalf,Boutf,Bres16,Bw,Bc,Bb,Brt,Brs,Bod,Brmx,Brmo,Bdf,Batt;
  snap(Bq8,Bq81,Bbf,Bhalf,Boutf,Bres16,Bw,Bc,Bb,Brt,Brs,Bod,Brmx,Brmo,Bdf,Batt);
  HCHK(hipMemset(dres16, 0, cnt*2));

  hipGraph_t graph; hipGraphExec_t exec;
  HCHK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
  run_all();
  HCHK(hipStreamEndCapture(s, &graph));
  HCHK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  // poison outputs after capture, then replay the graph; any wrapper that
  // escaped capture onto the legacy default stream will leave sentinels.
  HCHK(hipMemsetAsync(dq8, 0, gk_q8_bytes(n,k), s));
  HCHK(hipMemsetAsync(dq81, 0xA5, gk_q8_1_bytes(n,k), s));
  HCHK(hipMemsetAsync(dbf, 0xA5, cnt*2, s));
  HCHK(hipMemsetAsync(dhalf, 0xA5, cnt*2, s));
  HCHK(hipMemsetAsync(doutf, 0xA5, cnt*4, s));
  HCHK(hipMemsetAsync(doutd, 0xA5, 4*64*4, s));
  HCHK(hipMemsetAsync(dcounts, 0xA5, ec*4, s));
  HCHK(hipMemsetAsync(dbounds, 0xA5, (ec+1)*4, s));
  HCHK(hipMemsetAsync(drows_t, 0xA5, n*used*4, s));
  HCHK(hipMemsetAsync(drows_s, 0xA5, n*used*4, s));
  HCHK(hipMemcpyAsync(dres_mix, ones.data(), ones.size()*4, hipMemcpyHostToDevice, s));
  HCHK(hipMemcpyAsync(dres_moe, ones.data(), ones.size()*4, hipMemcpyHostToDevice, s));
  HCHK(hipMemsetAsync(ddefer, 0xA5, 4*4, s));
  HCHK(hipMemsetAsync(datt_out, 0xA5, aw*4, s));
  HCHK(hipGraphLaunch(exec, s));
  HCHK(hipStreamSynchronize(s));
  std::vector<unsigned char> q8,q81,bf,half,outf,res16,weights,counts,bounds,rows_t,rows_s,outd,rmx,rmo,df,att;
  snap(q8,q81,bf,half,outf,res16,weights,counts,bounds,rows_t,rows_s,outd,rmx,rmo,df,att);
  int fails=0;
  auto cmp=[&](const char* name, std::vector<unsigned char>& a, std::vector<unsigned char>& b) {
    if (a != b) { fprintf(stderr, "MISMATCH %s (%zu vs %zu)\n", name, a.size(), b.size()); fails++; }
    else printf("ok %s (%zu bytes)\n", name, a.size());
  };
  cmp("quantize_q8",q8,Bq8);
  cmp("quantize_q8_1",q81,Bq81);
  cmp("narrow_bf16",bf,Bbf);
  cmp("dense_bf16",outd,Bod);
  cmp("swiglu_half",half,Bhalf);
  cmp("expand_res16",outf,Boutf);
  cmp("router_weights",weights,Bw);
  cmp("router_counts",counts,Bc);
  cmp("compact_bounds",bounds,Bb);
  cmp("compact_rows_token",rows_t,Brt);
  cmp("compact_rows_slot",rows_s,Brs);
  cmp("combine_mixer_res",rmx,Brmx);
  cmp("combine_moe_res",rmo,Brmo);
  cmp("combine_mixer_defer_w",df,Bdf);
  cmp("attend_out",att,Batt);
  if (fails) { fprintf(stderr, "FAIL %d mismatches\n", fails); return 1; }
  printf("PASS: captured prefill wrappers replayed identically on explicit stream\n");
  return 0;
}
