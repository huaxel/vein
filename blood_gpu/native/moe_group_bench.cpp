#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
static int fails = 0;
#define OK(x) do { hipError_t e=(x); if(e!=hipSuccess){ std::fprintf(stderr,"HIP %s:%d %s\n",#x,__LINE__,hipGetErrorString(e)); return 1;} } while(0)
static uint16_t f2h(float f){ __half h=__float2half(f); uint16_t u; std::memcpy(&u,&h,2); return u; }
static float h2f(uint16_t u){ __half h; std::memcpy(&h,&u,2); return __half2float(h); }
static uint32_t gen(uint64_t& s){ s=s*6364136223846793005ULL+1442695040888963407ULL; return uint32_t(s>>32); }
static uint64_t Next(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static uint16_t Activation(uint64_t r) {
  return static_cast<uint16_t>(((r & 1) << 15) | ((7 + ((r >> 1) % 8)) << 10) | ((r >> 4) & 1023));
}

static std::vector<uint8_t> ReadAt(const char* path, uint64_t off, size_t n) {
  std::vector<uint8_t> v(n);
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return {}; }
  f.seekg(static_cast<std::streamoff>(off));
  if (!f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n))) {
    std::fprintf(stderr, "cannot read %zu bytes at %llu from %s\n", n, (unsigned long long)off, path);
    return {};
  }
  return v;
}

static void get_scale_min_k4(const uint8_t* q, int j, int& d, int& m) {
  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
  else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static void dequant_q5k_row(const uint8_t* row, size_t k, std::vector<double>& out) {
  out.resize(k);
  size_t nb = k / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* p = row + b * 176;
    double d = double(h2f(uint16_t(p[0]) | (uint16_t(p[1]) << 8)));
    double dmin = double(h2f(uint16_t(p[2]) | (uint16_t(p[3]) << 8)));
    const uint8_t* sc = p + 4;
    const uint8_t* qh = p + 16;
    const uint8_t* qs = p + 48;
    for (int j = 0; j < 4; ++j) {
      int s0, m0, s1, m1;
      get_scale_min_k4(sc, 2 * j, s0, m0);
      get_scale_min_k4(sc, 2 * j + 1, s1, m1);
      double d0 = d * double(s0), min0 = dmin * double(m0);
      double d1 = d * double(s1), min1 = dmin * double(m1);
      for (int l = 0; l < 32; ++l) {
        int qlo = (qs[j * 32 + l] & 15) + (((qh[l] >> (2 * j)) & 1) ? 16 : 0);
        int qhi = (qs[j * 32 + l] >> 4) + (((qh[l] >> (2 * j + 1)) & 1) ? 16 : 0);
        out[b * 256 + j * 64 + l]      = d0 * double(qlo) - min0;
        out[b * 256 + j * 64 + 32 + l] = d1 * double(qhi) - min1;
      }
    }
  }
}

static void dequant_q6k_row(const uint8_t* row, size_t k, std::vector<double>& out) {
  out.resize(k);
  size_t nb = k / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* p = row + b * 210;
    double d = double(h2f(uint16_t(p[208]) | (uint16_t(p[209]) << 8)));
    for (int hb = 0; hb < 2; ++hb) {
      const uint8_t* ql = p + hb * 64;
      const uint8_t* qh = p + 128 + hb * 32;
      const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192 + hb * 8);
      size_t ybase = b * 256 + hb * 128;
      for (int l = 0; l < 32; ++l) {
        int is = l / 16;
        int q1 = ((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        out[ybase + l]      = d * double(sc[is + 0]) * q1;
        out[ybase + l + 32] = d * double(sc[is + 2]) * q2;
        out[ybase + l + 64] = d * double(sc[is + 4]) * q3;
        out[ybase + l + 96] = d * double(sc[is + 6]) * q4;
      }
    }
  }
}

static void dequant_q4k_row(const uint8_t* row, size_t k, std::vector<double>& out) {
  out.resize(k);
  size_t nb = k / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* p = row + b * 144;
    uint16_t dh, dmh;
    std::memcpy(&dh, p, 2); std::memcpy(&dmh, p + 2, 2);
    double d = double(h2f(dh)), dmin = double(h2f(dmh));
    const uint8_t* sc = p + 4;
    const uint8_t* qs = p + 16;
    for (int j = 0; j < 4; ++j) {
      int sb0 = 2 * j, sb1 = 2 * j + 1;
      auto get_sc_min = [&](int idx, uint8_t& s_out, uint8_t& m_out) {
        if (idx < 4) {
          s_out = sc[idx] & 63;
          m_out = sc[idx + 4] & 63;
        } else {
          s_out = (sc[idx + 4] & 0xF) | ((sc[idx - 4] >> 6) << 4);
          m_out = (sc[idx + 4] >> 4) | ((sc[idx] >> 6) << 4);
        }
      };
      uint8_t s0, m0, s1, m1;
      get_sc_min(sb0, s0, m0);
      get_sc_min(sb1, s1, m1);
      double d0 = d * double(s0), min0 = dmin * double(m0);
      double d1 = d * double(s1), min1 = dmin * double(m1);
      const uint8_t* q = qs + j * 32;
      for (int l = 0; l < 32; ++l) {
        out[b * 256 + j * 64 + l]      = d0 * double(q[l] & 0xF) - min0;
        out[b * 256 + j * 64 + 32 + l] = d1 * double(q[l] >> 4)  - min1;
      }
    }
  }
}

struct Module { hipModule_t mod; };
static int load_mod(const char* path, hipModule_t* mod, hipFunction_t* fn, const char* kname) {
  OK(hipModuleLoad(mod, path));
  OK(hipModuleGetFunction(fn, *mod, kname));
  return 0;
}

static std::vector<int32_t> MakeTiles(const std::vector<int32_t>& bounds, size_t E, size_t tok_tile) {
  std::vector<int32_t> tiles;
  for (size_t e = 0; e < E; ++e) {
    const size_t br = size_t(bounds[e + 1] - bounds[e]);
    const size_t nt = (br + tok_tile - 1) / tok_tile;
    for (size_t j = 0; j < nt; ++j) tiles.push_back(int32_t(e | (int32_t(j) << 16)));
  }
  return tiles;
}

static int F16Ulp(uint16_t a, uint16_t b) {
  const int ia = (a & 0x8000) ? -(a & 0x7fff) : (a & 0x7fff);
  const int ib = (b & 0x8000) ? -(b & 0x7fff) : (b & 0x7fff);
  return std::abs(ia - ib);
}

static int run_verify(const char* moddir, const char* kind, const char* suffix, size_t rowbytes,
                      int max_ulp = 0) {
  // variable padded buckets: 64, 128, 64 rows for 3 experts
  std::vector<int> rows = {64, 128, 64};
  size_t total = 256, m = 512, k = 256;
  size_t E = rows.size();
  size_t rb = (k/256)*rowbytes;
  std::vector<uint8_t> w(E*m*rb);
  uint64_t s = 0x12345678;
  for (auto& v : w) v = uint8_t(gen(s));
  // set scales to sane f16 values per block
  for (size_t e=0; e<E; ++e) for (size_t r=0; r<m; ++r) for (size_t q=0; q<k/256; ++q) {
    uint8_t* p = &w[(e*m + r)*rb + q*rowbytes];
    if (std::string(kind)=="q6") { uint16_t h=f2h(0.01f); p[rowbytes-2]=h&255; p[rowbytes-1]=h>>8; }
    else { uint16_t h=f2h(0.01f); p[0]=h&255; p[1]=h>>8; p[2]=h&255; p[3]=h>>8; }
  }
  std::vector<uint16_t> x(total*k);
  for (size_t i=0;i<x.size();++i) { float v = (int(gen(s)&63)-32)/64.0f; if (i>= (37+99+64)*k) v=0; x[i]=f2h(v); }
  std::vector<int32_t> bounds(E+1); bounds[0]=0; for(size_t e=0;e<E;++e) bounds[e+1]=bounds[e]+rows[e];
  const size_t tok_tile = (std::string(kind) == "q4") ? 64 : 128;
  const size_t gx_div = (std::string(kind) == "q4") ? 256 : 128;
  std::vector<int32_t> tiles = MakeTiles(bounds, E, tok_tile);
  size_t ntiles=tiles.size();
  std::vector<uint16_t> xd = x; // compact padded x
  // zeros beyond actual live rows to make padding deterministic: keep zeros in padding
  for (size_t e=0;e<E;++e) for(size_t r=0;r<size_t(rows[e]);++r) {
    size_t live = e==0?37:(e==1?99:64);
    if (r>=live) for(size_t j=0;j<k;++j) xd[(bounds[e]+r)*k+j]=0;
  }
  bool half = std::strcmp(suffix,"_h")==0;
  bool scatter = half && (std::string(kind)=="q5" || std::string(kind)=="q6");

  std::string path = std::string(moddir)+"/"+kind+"kf16_moe_wmma"+suffix+".hsaco";
  std::string dpath = std::string(moddir)+"/"+kind+"kf16gemm_wmma"+suffix+".hsaco";
  std::string kname = std::string("k_")+kind+"kf16_moe_wmma"+suffix+"_kernel";
  std::string dname = std::string("k_")+kind+"kf16gemm_wmma"+suffix+"_kernel";
  hipModule_t gm, dm; hipFunction_t gf, df;
  if(load_mod(path.c_str(), &gm, &gf, kname.c_str())) return 1;
  if(load_mod(dpath.c_str(), &dm, &df, dname.c_str())) return 1;
  uint8_t* dw; uint16_t* dx; void* dy; int32_t *dtiles, *dbounds, *drows_in, *drows_out;
  size_t ybytes = m*total*(half?2:4);
  std::vector<int32_t> rows_out(total); for (size_t i=0;i<total;++i) rows_out[i]=int32_t(i);
  std::vector<int32_t> rows_in(total);
  for (size_t e=0;e<E;++e) {
    size_t live = e==0?37:(e==1?99:64);
    for (size_t r=0;r<size_t(rows[e]);++r)
      rows_in[bounds[e]+r] = (r < live) ? int32_t(bounds[e]+r) : -1;
  }
  OK(hipMalloc(&dw, w.size())); OK(hipMalloc(&dx, xd.size()*2)); OK(hipMalloc(&dy, ybytes));
  OK(hipMalloc(&dtiles, tiles.size()*4)); OK(hipMalloc(&dbounds, bounds.size()*4));
  OK(hipMalloc(&drows_in, rows_in.size()*4)); OK(hipMalloc(&drows_out, rows_out.size()*4));
  OK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dx, xd.data(), xd.size()*2, hipMemcpyHostToDevice));
  OK(hipMemcpy(dtiles, tiles.data(), tiles.size()*4, hipMemcpyHostToDevice));
  OK(hipMemcpy(dbounds, bounds.data(), bounds.size()*4, hipMemcpyHostToDevice));
  OK(hipMemcpy(drows_in, rows_in.data(), rows_in.size()*4, hipMemcpyHostToDevice));
  OK(hipMemcpy(drows_out, rows_out.data(), rows_out.size()*4, hipMemcpyHostToDevice));
  unsigned gx=unsigned((m+gx_div-1)/gx_div), gy=ntiles;
  if (scatter) {
    struct GArgsH { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t* rows_in; int32_t* rows_out; int32_t m,n,k; }
      ga{dw,dx,dy,dtiles,dbounds,drows_in,drows_out,(int32_t)m,(int32_t)total,(int32_t)k};
    size_t gsz=sizeof ga; void* gcfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,&ga,HIP_LAUNCH_PARAM_BUFFER_SIZE,&gsz,HIP_LAUNCH_PARAM_END};
    OK(hipModuleLaunchKernel(gf, gx, gy, 1, 256,1,1, 0,nullptr,nullptr,gcfg));
  } else {
    struct GArgs { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t m,n,k; } ga{dw,dx,dy,dtiles,dbounds,(int32_t)m,(int32_t)total,(int32_t)k};
    size_t gsz=sizeof ga; void* gcfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,&ga,HIP_LAUNCH_PARAM_BUFFER_SIZE,&gsz,HIP_LAUNCH_PARAM_END};
    OK(hipModuleLaunchKernel(gf, gx, gy, 1, 256,1,1, 0,nullptr,nullptr,gcfg));
  }
  OK(hipDeviceSynchronize());
  std::vector<uint8_t> yg(ybytes);
  OK(hipMemcpy(yg.data(), dy, ybytes, hipMemcpyDeviceToHost));
  size_t bad=0, ulp_diffs=0;
  int max_seen=0;
  std::vector<uint8_t> yd(m*rows[0]*(half?2:4));
  for(size_t e=0;e<E;++e){
    size_t nr=rows[e];
    uint8_t* dw_e = dw + e*m*rb;
    uint16_t* dx_e = dx + bounds[e]*k;
    // dense into dy directly? use separate buffer dy2
    void* dy2=nullptr; OK(hipMalloc(&dy2, m*nr*(half?2:4)));
    struct DArgs { uint8_t* a; uint16_t* b; void* y; int32_t m,n,k; } da{dw_e,dx_e,dy2,(int32_t)m,(int32_t)nr,(int32_t)k};
    size_t dsz=sizeof da; void* dcfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,&da,HIP_LAUNCH_PARAM_BUFFER_SIZE,&dsz,HIP_LAUNCH_PARAM_END};
    unsigned dgy=unsigned((nr+tok_tile-1)/tok_tile);
    OK(hipModuleLaunchKernel(df, gx, dgy, 1, 256,1,1, 0,nullptr,nullptr,dcfg));
    OK(hipDeviceSynchronize());
    yd.assign(m*nr*(half?2:4),0);
    OK(hipMemcpy(yd.data(), dy2, yd.size(), hipMemcpyDeviceToHost));
    size_t stride_g = half?2:4;
    for(size_t r=0;r<m;++r) for(size_t c=0;c<nr;++c){
      size_t gidx = scatter ? (size_t(bounds[e]+c)*m + r)
                            : (r*total + bounds[e]+c);
      if (stride_g == 2 && max_ulp > 0) {
        uint16_t a, b;
        std::memcpy(&a, &yg[gidx*2], 2);
        std::memcpy(&b, &yd[(r*nr + c)*2], 2);
        const int d = F16Ulp(a, b);
        if (d) ++ulp_diffs;
        if (d > max_seen) max_seen = d;
        if (d > max_ulp) ++bad;
      } else if (std::memcmp(&yg[gidx*stride_g], &yd[(r*nr + c)*stride_g], stride_g)!=0) {
        ++bad;
      }
    }
    OK(hipFree(dy2));
  }
  if (max_ulp > 0)
    std::printf("%s%s verify E=%zu m=%zu total=%zu k=%zu bad=%zu max_ulp=%d ulp_diffs=%zu (limit %d) %s\n",
                kind, suffix, E, m, total, k, bad, max_seen, ulp_diffs, max_ulp, bad? "FAIL":"PASS");
  else
    std::printf("%s%s verify E=%zu m=%zu total=%zu k=%zu bad=%zu %s\n", kind, suffix, E, m, total, k, bad, bad? "FAIL":"PASS");
  if(bad) fails++;
  OK(hipFree(dw)); OK(hipFree(dx)); OK(hipFree(dy)); OK(hipFree(dtiles)); OK(hipFree(dbounds)); OK(hipFree(drows_in)); OK(hipFree(drows_out));
  OK(hipModuleUnload(gm)); OK(hipModuleUnload(dm));
  return bad?1:0;
}

static int run_bench(const char* moddir, const char* kind, const char* suffix, size_t rowbytes, size_t E, size_t rows, size_t m, size_t k, int reps) {
  size_t total=E*rows;
  size_t rb=(k/256)*rowbytes;
  std::vector<uint8_t> w(E*m*rb, 0x5a);
  std::vector<uint16_t> x(total*k);
  for(size_t i=0;i<x.size();++i) x[i]=f2h(((int(i)&63)-32)/64.0f);
  std::vector<int32_t> bounds(E+1); for(size_t e=0;e<E;++e) bounds[e+1]=bounds[e]+rows;
  const size_t tok_tile = (std::string(kind) == "q4") ? 64 : 128;
  const size_t gx_div = (std::string(kind) == "q4") ? 256 : 128;
  std::vector<int32_t> tiles = MakeTiles(bounds, E, tok_tile);
  bool half=std::strcmp(suffix,"_h")==0;
  bool scatter = half && (std::string(kind)=="q5" || std::string(kind)=="q6");
  std::string path=std::string(moddir)+"/"+kind+"kf16_moe_wmma"+suffix+".hsaco";
  std::string kname=std::string("k_")+kind+"kf16_moe_wmma"+suffix+"_kernel";
  hipModule_t gm; hipFunction_t gf;
  OK(hipModuleLoad(&gm,path.c_str())); OK(hipModuleGetFunction(&gf,gm,kname.c_str()));
  uint8_t* dw; uint16_t* dx; void* dy; int32_t *dt,*db,*dri,*dro;
  size_t ysz=m*total*(half?2:4);
  std::vector<int32_t> rows_out(total), rows_in(total);
  for (size_t i=0;i<total;++i) { rows_out[i]=int32_t(i); rows_in[i]=int32_t(i); }
  OK(hipMalloc(&dw,w.size())); OK(hipMalloc(&dx,x.size()*2)); OK(hipMalloc(&dy,ysz)); OK(hipMalloc(&dt,tiles.size()*4)); OK(hipMalloc(&db,bounds.size()*4)); OK(hipMalloc(&dri,rows_in.size()*4)); OK(hipMalloc(&dro,rows_out.size()*4));
  OK(hipMemcpy(dw,w.data(),w.size(),hipMemcpyHostToDevice)); OK(hipMemcpy(dx,x.data(),x.size()*2,hipMemcpyHostToDevice));
  OK(hipMemcpy(dt,tiles.data(),tiles.size()*4,hipMemcpyHostToDevice)); OK(hipMemcpy(db,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));
  OK(hipMemcpy(dri,rows_in.data(),rows_in.size()*4,hipMemcpyHostToDevice)); OK(hipMemcpy(dro,rows_out.data(),rows_out.size()*4,hipMemcpyHostToDevice));
  struct GArgs { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t m,n,k; } ga{dw,dx,dy,dt,db,(int32_t)m,(int32_t)total,(int32_t)k};
  struct GArgsH { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t* rows_in; int32_t* rows_out; int32_t m,n,k; } gah{dw,dx,dy,dt,db,dri,dro,(int32_t)m,(int32_t)total,(int32_t)k};
  size_t gsz=scatter?sizeof gah:sizeof ga;
  void* cfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,scatter?(void*)&gah:(void*)&ga,HIP_LAUNCH_PARAM_BUFFER_SIZE,&gsz,HIP_LAUNCH_PARAM_END};
  unsigned gx=unsigned((m+gx_div-1)/gx_div), gy=unsigned(tiles.size());
  for(int w=0;w<10;++w) OK(hipModuleLaunchKernel(gf,gx,gy,1,256,1,1,0,nullptr,nullptr,cfg));
  OK(hipDeviceSynchronize());
  hipEvent_t e0,e1; OK(hipEventCreate(&e0)); OK(hipEventCreate(&e1));
  OK(hipEventRecord(e0));
  for(int r=0;r<reps;++r) OK(hipModuleLaunchKernel(gf,gx,gy,1,256,1,1,0,nullptr,nullptr,cfg));
  OK(hipEventRecord(e1)); OK(hipDeviceSynchronize());
  float ms=0; OK(hipEventElapsedTime(&ms,e0,e1)); ms/=reps;
  double tf=2.0*double(m)*double(total)*double(k)/(ms*1e9);
  std::printf("%s%s moe E=%zu rows=%zu m=%zu total=%zu k=%zu grid=%ux%u ms=%.3f TF=%.2f\n", kind, suffix, E, rows, m, total, k, unsigned(gx), unsigned(gy), ms, tf);
  OK(hipFree(dw)); OK(hipFree(dx)); OK(hipFree(dy)); OK(hipFree(dt)); OK(hipFree(db)); OK(hipFree(dri)); OK(hipFree(dro));
  OK(hipModuleUnload(gm));
  return 0;
}

static int run_verify_gu_dense(const char* moddir, size_t m, size_t n, size_t k, bool q5 = false) {
  const size_t block_bytes = q5 ? 176 : 144;
  size_t rb = (k / 256) * block_bytes;
  std::vector<uint8_t> wg(m * rb), wu(m * rb);
  uint64_t s = 0x51a9c3e1ULL ^ (m * 131 + n * 17 + k);
  for (auto& v : wg) v = uint8_t(gen(s));
  for (auto& v : wu) v = uint8_t(gen(s));
  for (size_t r = 0; r < m; ++r) for (size_t q = 0; q < k / 256; ++q) {
    uint8_t* pg = &wg[r * rb + q * block_bytes];
    uint8_t* pu = &wu[r * rb + q * block_bytes];
    uint16_t dg = f2h(0.008f + float(gen(s) & 7) * 0.001f);
    uint16_t dmg = f2h(0.005f + float(gen(s) & 7) * 0.001f);
    uint16_t du = f2h(0.008f + float(gen(s) & 7) * 0.001f);
    uint16_t dmu = f2h(0.005f + float(gen(s) & 7) * 0.001f);
    std::memcpy(pg, &dg, 2); std::memcpy(pg + 2, &dmg, 2);
    std::memcpy(pu, &du, 2); std::memcpy(pu + 2, &dmu, 2);
  }
  std::vector<uint16_t> x(n * k);
  for (size_t i = 0; i < x.size(); ++i) x[i] = f2h((int(gen(s) & 63) - 32) / 64.0f);

  std::string path = std::string(moddir) + (q5 ? "/q5kf16_gate_up_swiglu_h.hsaco" : "/q4kf16_gate_up_swiglu_h.hsaco");
  std::string q4path = std::string(moddir) + (q5 ? "/q5kf16gemm_wmma.hsaco" : "/q4kf16gemm_wmma.hsaco");
  hipModule_t mod, q4mod; hipFunction_t fn, q4fn;
  if (load_mod(path.c_str(), &mod, &fn, q5 ? "k_q5kf16_gate_up_swiglu_h_kernel" : "k_q4kf16_gate_up_swiglu_h_kernel")) return 1;
  if (load_mod(q4path.c_str(), &q4mod, &q4fn, q5 ? "k_q5kf16gemm_wmma_kernel" : "k_q4kf16gemm_wmma_kernel")) return 1;
  uint8_t *dwg = nullptr, *dwu = nullptr; uint16_t *dx = nullptr, *dy = nullptr;
  float *dg_ref = nullptr, *du_ref = nullptr;
  OK(hipMalloc(&dwg, std::max<size_t>(wg.size(), 16)));
  OK(hipMalloc(&dwu, std::max<size_t>(wu.size(), 16)));
  OK(hipMalloc(&dx, std::max<size_t>(x.size() * 2, 16)));
  OK(hipMalloc(&dy, std::max<size_t>(n * m * 2, 16)));
  OK(hipMalloc(&dg_ref, std::max<size_t>(m * n * 4, 16)));
  OK(hipMalloc(&du_ref, std::max<size_t>(m * n * 4, 16)));
  if (!wg.empty()) OK(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice));
  if (!wu.empty()) OK(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice));
  if (!x.empty()) OK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  OK(hipMemset(dy, 0xcd, std::max<size_t>(n * m * 2, 16)));
  struct Args { uint8_t* ag; uint8_t* au; uint16_t* b; uint16_t* y; int32_t m, n, k; } args{dwg, dwu, dx, dy, (int32_t)m, (int32_t)n, (int32_t)k};
  size_t sz = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
  unsigned gx = (m + 63) / 64, gy = (n + 127) / 128;
  OK(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
  // Reference separate gate and up via k_q4kf16gemm_wmma (f32 output)
  struct Q4Args { uint8_t* a; uint16_t* b; float* y; int32_t m, n, k; }
    ga{dwg, dx, dg_ref, (int32_t)m, (int32_t)n, (int32_t)k},
    ua{dwu, dx, du_ref, (int32_t)m, (int32_t)n, (int32_t)k};
  size_t q4sz = sizeof ga;
  void* gcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &ga, HIP_LAUNCH_PARAM_BUFFER_SIZE, &q4sz, HIP_LAUNCH_PARAM_END};
  void* ucfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &ua, HIP_LAUNCH_PARAM_BUFFER_SIZE, &q4sz, HIP_LAUNCH_PARAM_END};
  unsigned q4gx = (m + 255) / 256, q4gy = (n + 63) / 64;
  OK(hipModuleLaunchKernel(q4fn, q4gx, q4gy, 1, 256, 1, 1, 0, nullptr, nullptr, gcfg));
  OK(hipModuleLaunchKernel(q4fn, q4gx, q4gy, 1, 256, 1, 1, 0, nullptr, nullptr, ucfg));
  OK(hipDeviceSynchronize());
  std::vector<uint16_t> y(n * m);
  std::vector<float> gref(m * n), uref(m * n);
  OK(hipMemcpy(y.data(), dy, n * m * 2, hipMemcpyDeviceToHost));
  OK(hipMemcpy(gref.data(), dg_ref, m * n * 4, hipMemcpyDeviceToHost));
  OK(hipMemcpy(uref.data(), du_ref, m * n * 4, hipMemcpyDeviceToHost));

  std::vector<double> ag_r, au_r;
  std::vector<double> xf(n * k);
  for (size_t i = 0; i < x.size(); ++i) xf[i] = double(h2f(x[i]));
  size_t bad = 0, bad_ulp = 0;
  double max_err = 0.0;
  int max_ulp = 0;
  for (size_t r = 0; r < m; ++r) {
    if (q5) {
      dequant_q5k_row(wg.data() + r * rb, k, ag_r);
      dequant_q5k_row(wu.data() + r * rb, k, au_r);
    } else {
      dequant_q4k_row(wg.data() + r * rb, k, ag_r);
      dequant_q4k_row(wu.data() + r * rb, k, au_r);
    }
    for (size_t c = 0; c < n; ++c) {
      double g = 0.0, u = 0.0, gl1 = 0.0, ul1 = 0.0;
      const double* xc = xf.data() + c * k;
      for (size_t l = 0; l < k; ++l) {
        double tg = ag_r[l] * xc[l], tu = au_r[l] * xc[l];
        g += tg; u += tu;
        gl1 += std::abs(tg); ul1 += std::abs(tu);
      }
      double ref = (g / (1.0 + std::exp(-g))) * u;
      uint16_t got_u = y[c * m + r];
      double got = double(h2f(got_u));
      double err = std::abs(got - ref);
      // Cancellation-aware tolerance: F16 dequant error scales with L1 dot norm
      double dg_bound = 2e-3 * gl1 + 1e-4;
      double du_bound = 2e-3 * ul1 + 1e-4;
      double tol = 2e-3 * std::abs(ref) + 1.2 * (std::abs(u) * dg_bound + std::abs(g) * du_bound) + 2e-3;
      if (err > max_err) max_err = err;
      if (!std::isfinite(got) || err > tol) ++bad;
      // Compare against separate GPU gate/up + CPU SwiGLU -> half. The paired
      // interleaved WMMA tile accumulates the two K16 halves of a K32 sub-block
      // in the opposite order for odd row parities, which can move an F16 result
      // by up to 4 ULP while keeping the same double-precision error bound.
      float gf = gref[r * n + c], uf = uref[r * n + c];
      float swf = (gf / (1.0f + std::exp(-gf))) * uf;
      uint16_t ref_u = f2h(swf);
      auto to_ord = [](uint16_t h) -> int32_t {
        if ((h & 0x7FFF) == 0) return 0;
        return (h & 0x8000) ? -int32_t(h & 0x7FFF) : int32_t(h & 0x7FFF);
      };
      int ulp = std::abs(to_ord(got_u) - to_ord(ref_u));
      if (ulp > max_ulp) max_ulp = ulp;
      if (ulp > 4) ++bad_ulp;
    }
  }
  std::printf("%s_gu_swiglu_h dense m=%zu n=%zu k=%zu bad=%zu bad_ulp=%zu max_ulp=%d max_err=%.3e %s\n",
              q5 ? "q5" : "q4", m, n, k, bad, bad_ulp, max_ulp, max_err, (bad || bad_ulp) ? "FAIL" : "PASS");
  if (bad || bad_ulp) fails++;
  OK(hipFree(dwg)); OK(hipFree(dwu)); OK(hipFree(dx)); OK(hipFree(dy));
  OK(hipFree(dg_ref)); OK(hipFree(du_ref));
  OK(hipModuleUnload(mod)); OK(hipModuleUnload(q4mod));
  return (bad || bad_ulp) ? 1 : 0;
}

static int run_verify_gu_moe(const char* moddir, bool q5_gu = false) {
  std::vector<int> rows = {64, 128, 64};
  size_t total = 256, m = 512, k = 256;
  size_t E = rows.size();
  const size_t block_bytes = q5_gu ? 176 : 144;
  size_t rb = (k / 256) * block_bytes;
  std::vector<uint8_t> wg(E * m * rb), wu(E * m * rb);
  uint64_t s = 0x2468ace0;
  for (auto& v : wg) v = uint8_t(gen(s));
  for (auto& v : wu) v = uint8_t(gen(s));
  for (size_t e = 0; e < E; ++e) for (size_t r = 0; r < m; ++r) for (size_t q = 0; q < k / 256; ++q) {
    uint8_t* pg = &wg[(e * m + r) * rb + q * block_bytes];
    uint8_t* pu = &wu[(e * m + r) * rb + q * block_bytes];
    uint16_t h = f2h(0.01f);
    std::memcpy(pg, &h, 2); std::memcpy(pg + 2, &h, 2);
    std::memcpy(pu, &h, 2); std::memcpy(pu + 2, &h, 2);
  }
  std::vector<int32_t> bounds(E + 1); bounds[0] = 0;
  for (size_t e = 0; e < E; ++e) bounds[e + 1] = bounds[e] + rows[e];
  std::vector<int32_t> tiles128 = MakeTiles(bounds, E, 128);
  std::vector<uint16_t> xd(total * k);
  for (size_t e = 0; e < E; ++e) for (size_t r = 0; r < size_t(rows[e]); ++r) {
    size_t live = e == 0 ? 37 : (e == 1 ? 99 : 64);
    for (size_t j = 0; j < k; ++j)
      xd[(bounds[e] + r) * k + j] = (r < live) ? f2h((int(gen(s) & 63) - 32) / 64.0f) : 0;
  }

  std::vector<int32_t> rows_in(total);
  for (size_t e = 0; e < E; ++e) {
    size_t live = e == 0 ? 37 : (e == 1 ? 99 : 64);
    for (size_t r = 0; r < size_t(rows[e]); ++r)
      rows_in[bounds[e] + r] = (r < live) ? int32_t(bounds[e] + r) : -1;
  }
  std::vector<int32_t> rows_out_odd(total);
  for (size_t i = 0; i < total; ++i) rows_out_odd[i] = int32_t(i);
  std::string mpath = std::string(moddir) + (q5_gu ? "/q5kf16_moe_gate_up_swiglu_h.hsaco" : "/q4kf16_moe_gate_up_swiglu_h.hsaco");
  std::string dpath = std::string(moddir) + (q5_gu ? "/q5kf16_gate_up_swiglu_h.hsaco" : "/q4kf16_gate_up_swiglu_h.hsaco");
  hipModule_t mm, dm; hipFunction_t mf, df;
  if (load_mod(mpath.c_str(), &mm, &mf, q5_gu ? "k_q5kf16_moe_gate_up_swiglu_h_kernel" : "k_q4kf16_moe_gate_up_swiglu_h_kernel")) return 1;
  if (load_mod(dpath.c_str(), &dm, &df, q5_gu ? "k_q5kf16_gate_up_swiglu_h_kernel" : "k_q4kf16_gate_up_swiglu_h_kernel")) return 1;
  uint8_t *dwg, *dwu; uint16_t *dx, *dy; int32_t *dtiles128, *dbounds, *drows_in, *drows_out_odd;
  OK(hipMalloc(&dwg, wg.size())); OK(hipMalloc(&dwu, wu.size()));
  OK(hipMalloc(&dx, xd.size() * 2)); OK(hipMalloc(&dy, total * m * 2));
  OK(hipMalloc(&dtiles128, tiles128.size() * 4)); OK(hipMalloc(&dbounds, bounds.size() * 4));
  OK(hipMalloc(&drows_in, rows_in.size() * 4));
  OK(hipMalloc(&drows_out_odd, rows_out_odd.size() * 4));
  OK(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dx, xd.data(), xd.size() * 2, hipMemcpyHostToDevice));
  OK(hipMemcpy(dtiles128, tiles128.data(), tiles128.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(dbounds, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(drows_in, rows_in.data(), rows_in.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(drows_out_odd, rows_out_odd.data(), rows_out_odd.size() * 4, hipMemcpyHostToDevice));
  struct MArgs { uint8_t* ag; uint8_t* au; uint16_t* b; uint16_t* y; int32_t* tiles; int32_t* bounds; int32_t* rows_in; int32_t* rows_out; int32_t m, n, k; }
    ma{dwg, dwu, dx, dy, dtiles128, dbounds, drows_in, drows_out_odd, (int32_t)m, (int32_t)total, (int32_t)k};
  size_t msz = sizeof ma; void* mcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &ma, HIP_LAUNCH_PARAM_BUFFER_SIZE, &msz, HIP_LAUNCH_PARAM_END};
  unsigned gx = (m + 63) / 64, gy = tiles128.size();
  OK(hipModuleLaunchKernel(mf, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, mcfg));
  OK(hipDeviceSynchronize());
  std::vector<uint16_t> yg(total * m);
  OK(hipMemcpy(yg.data(), dy, total * m * 2, hipMemcpyDeviceToHost));

  size_t bad = 0, pad_nonzero = 0;
  for (size_t e = 0; e < E; ++e) {
    size_t nr = rows[e];
    size_t live = e == 0 ? 37 : (e == 1 ? 99 : 64);
    uint16_t* dy2 = nullptr; OK(hipMalloc(&dy2, nr * m * 2));
    struct DArgs { uint8_t* ag; uint8_t* au; uint16_t* b; uint16_t* y; int32_t m, n, k; }
      da{dwg + e * m * rb, dwu + e * m * rb, dx + bounds[e] * k, dy2, (int32_t)m, (int32_t)nr, (int32_t)k};
    size_t dsz = sizeof da; void* dcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &da, HIP_LAUNCH_PARAM_BUFFER_SIZE, &dsz, HIP_LAUNCH_PARAM_END};
    OK(hipModuleLaunchKernel(df, gx, (nr + 127) / 128, 1, 256, 1, 1, 0, nullptr, nullptr, dcfg));
    OK(hipDeviceSynchronize());
    std::vector<uint16_t> yd(nr * m);
    OK(hipMemcpy(yd.data(), dy2, nr * m * 2, hipMemcpyDeviceToHost));
    for (size_t c = 0; c < nr; ++c) for (size_t r = 0; r < m; ++r) {
      uint16_t gval = yg[(bounds[e] + c) * m + r];
      if (gval != yd[c * m + r]) ++bad;
      if (c >= live && (gval & 0x7FFF) != 0) ++pad_nonzero;
    }
    OK(hipFree(dy2));
  }
  std::printf("%s_gu_swiglu_h moe verify E=%zu m=%zu total=%zu k=%zu bad=%zu pad_nz=%zu %s\n",
              q5_gu ? "q5" : "q4", E, m, total, k, bad, pad_nonzero, (bad || pad_nonzero) ? "FAIL" : "PASS");
  if (bad || pad_nonzero) fails++;

  // Chain verification: feed dy directly into q5kf16_moe_wmma_h down projection and compare
  // against CPU double-precision down reference on the same intermediate F16 activations.
  size_t m_down = 256, k_down = m; // hidden=256, inter=512
  size_t rb_q5 = (k_down / 256) * 176;
  std::vector<uint8_t> wd(E * m_down * rb_q5);
  for (auto& v : wd) v = uint8_t(gen(s));
  for (size_t e = 0; e < E; ++e) for (size_t r = 0; r < m_down; ++r) for (size_t q = 0; q < k_down / 256; ++q) {
    uint8_t* p = &wd[(e * m_down + r) * rb_q5 + q * 176];
    uint16_t h = f2h(0.01f); std::memcpy(p, &h, 2); std::memcpy(p + 2, &h, 2);
  }
  std::string q5m = std::string(moddir) + "/q5kf16_moe_wmma_h.hsaco";
  std::string q5d = std::string(moddir) + "/q5kf16gemm_wmma_h.hsaco";
  hipModule_t q5mm, q5dm; hipFunction_t q5mf, q5df;
  if (load_mod(q5m.c_str(), &q5mm, &q5mf, "k_q5kf16_moe_wmma_h_kernel")) return 1;
  if (load_mod(q5d.c_str(), &q5dm, &q5df, "k_q5kf16gemm_wmma_h_kernel")) return 1;
  uint8_t* dwd; uint16_t* dyout; int32_t* drows_id;
  std::vector<int32_t> rows_id(total); for (size_t i=0;i<total;++i) rows_id[i]=int32_t(i);
  OK(hipMalloc(&dwd, wd.size())); OK(hipMalloc(&dyout, m_down * total * 2)); OK(hipMalloc(&drows_id, total * 4));
  OK(hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(drows_id, rows_id.data(), total * 4, hipMemcpyHostToDevice));
  struct DownMArgsH { uint8_t* a; uint16_t* b; uint16_t* y; int32_t* tiles; int32_t* bounds; int32_t* rows_in; int32_t* rows_out; int32_t m, n, k; }
    dma{dwd, dy, dyout, dtiles128, dbounds, drows_in, drows_id, (int32_t)m_down, (int32_t)total, (int32_t)k_down};
  size_t dmsz = sizeof dma; void* dmcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &dma, HIP_LAUNCH_PARAM_BUFFER_SIZE, &dmsz, HIP_LAUNCH_PARAM_END};
  OK(hipModuleLaunchKernel(q5mf, (m_down + 127) / 128, tiles128.size(), 1, 256, 1, 1, 0, nullptr, nullptr, dmcfg));
  OK(hipDeviceSynchronize());
  std::vector<uint16_t> yffn(m_down * total);
  OK(hipMemcpy(yffn.data(), dyout, m_down * total * 2, hipMemcpyDeviceToHost));
  size_t ffn_bad = 0, ffn_ulp_diffs = 0;
  int ffn_max_ulp = 0;
  for (size_t e = 0; e < E; ++e) {
    size_t nr = rows[e];
    uint16_t* dy_e = nullptr; OK(hipMalloc(&dy_e, m_down * nr * 2));
    struct DownDArgs { uint8_t* a; uint16_t* b; uint16_t* y; int32_t m, n, k; }
      dda{dwd + e * m_down * rb_q5, dy + bounds[e] * k_down, dy_e, (int32_t)m_down, (int32_t)nr, (int32_t)k_down};
    size_t ddsz = sizeof dda; void* ddcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &dda, HIP_LAUNCH_PARAM_BUFFER_SIZE, &ddsz, HIP_LAUNCH_PARAM_END};
    OK(hipModuleLaunchKernel(q5df, (m_down + 127) / 128, (nr + 127) / 128, 1, 256, 1, 1, 0, nullptr, nullptr, ddcfg));
    OK(hipDeviceSynchronize());
    std::vector<uint16_t> yref(m_down * nr);
    OK(hipMemcpy(yref.data(), dy_e, m_down * nr * 2, hipMemcpyDeviceToHost));
    for (size_t c = 0; c < nr; ++c) for (size_t r = 0; r < m_down; ++r) {
      const uint16_t a = yffn[(bounds[e] + c) * m_down + r], b = yref[r * nr + c];
      const int d = F16Ulp(a, b);
      if (d) ++ffn_ulp_diffs;
      if (d > ffn_max_ulp) ffn_max_ulp = d;
      if (d > 1) ++ffn_bad;
    }
    OK(hipFree(dy_e));
  }
  std::printf("ffn chain (%s_gu_swiglu_h -> q5_h) verify E=%zu bad=%zu max_ulp=%d ulp_diffs=%zu %s\n",
              q5_gu ? "q5" : "q4", E, ffn_bad, ffn_max_ulp, ffn_ulp_diffs, ffn_bad ? "FAIL" : "PASS");
  if (ffn_bad) fails++;

  OK(hipFree(dwd)); OK(hipFree(dyout)); OK(hipFree(drows_id));
  OK(hipModuleUnload(q5mm)); OK(hipModuleUnload(q5dm));
  OK(hipFree(dwg)); OK(hipFree(dwu)); OK(hipFree(dx)); OK(hipFree(dy));
  OK(hipFree(dtiles128)); OK(hipFree(dbounds)); OK(hipFree(drows_in)); OK(hipFree(drows_out_odd));
  OK(hipModuleUnload(mm)); OK(hipModuleUnload(dm));
  return (bad || pad_nonzero || ffn_bad) ? 1 : 0;
}

static int run_bench_gu(const char* moddir, size_t E, size_t rows, size_t m, size_t k, int reps, bool q5_gu = false) {
  size_t total = E * rows;
  const size_t block_bytes = q5_gu ? 176 : 144;
  size_t rb = (k / 256) * block_bytes;
  std::vector<uint8_t> wg(E * m * rb, 0x5a), wu(E * m * rb, 0x3c);
  std::vector<uint16_t> x(total * k);
  for (size_t i = 0; i < x.size(); ++i) x[i] = f2h(((int(i) & 63) - 32) / 64.0f);
  std::vector<int32_t> bounds(E + 1); for (size_t e = 0; e < E; ++e) bounds[e + 1] = bounds[e] + rows;
  std::vector<int32_t> tiles = MakeTiles(bounds, E, 128);
  std::string path = std::string(moddir) + (q5_gu ? "/q5kf16_moe_gate_up_swiglu_h.hsaco" : "/q4kf16_moe_gate_up_swiglu_h.hsaco");
  hipModule_t mod; hipFunction_t fn;
  if (load_mod(path.c_str(), &mod, &fn, q5_gu ? "k_q5kf16_moe_gate_up_swiglu_h_kernel" : "k_q4kf16_moe_gate_up_swiglu_h_kernel")) return 1;
  uint8_t *dwg, *dwu; uint16_t *dx, *dy; int32_t *dt, *db, *dri, *dro;
  std::vector<int32_t> rows_in(total); for (size_t i=0;i<total;++i) rows_in[i]=int32_t(i);
  OK(hipMalloc(&dwg, wg.size())); OK(hipMalloc(&dwu, wu.size()));
  OK(hipMalloc(&dx, x.size() * 2)); OK(hipMalloc(&dy, total * m * 2));
  OK(hipMalloc(&dt, tiles.size() * 4)); OK(hipMalloc(&db, bounds.size() * 4)); OK(hipMalloc(&dri, rows_in.size() * 4)); OK(hipMalloc(&dro, rows_in.size() * 4));
  OK(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  OK(hipMemcpy(dt, tiles.data(), tiles.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(db, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(dri, rows_in.data(), rows_in.size() * 4, hipMemcpyHostToDevice)); OK(hipMemcpy(dro, rows_in.data(), rows_in.size() * 4, hipMemcpyHostToDevice));
  struct MArgs { uint8_t* ag; uint8_t* au; uint16_t* b; uint16_t* y; int32_t* tiles; int32_t* bounds; int32_t* rows_in; int32_t* rows_out; int32_t m, n, k; }
    ma{dwg, dwu, dx, dy, dt, db, dri, dro, (int32_t)m, (int32_t)total, (int32_t)k};
  size_t msz = sizeof ma; void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &ma, HIP_LAUNCH_PARAM_BUFFER_SIZE, &msz, HIP_LAUNCH_PARAM_END};
  unsigned gx = (m + 63) / 64, gy = tiles.size();
  for (int w = 0; w < 10; ++w) OK(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
  OK(hipDeviceSynchronize());
  hipEvent_t e0, e1; OK(hipEventCreate(&e0)); OK(hipEventCreate(&e1));
  OK(hipEventRecord(e0));
  for (int r = 0; r < reps; ++r) OK(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
  OK(hipEventRecord(e1)); OK(hipDeviceSynchronize());
  float ms = 0; OK(hipEventElapsedTime(&ms, e0, e1)); ms /= reps;
  double tf = 4.0 * double(m) * double(total) * double(k) / (ms * 1e9);
  std::printf("%s_gu_swiglu_h moe E=%zu rows=%zu m=%zu total=%zu k=%zu grid=%ux%u ms=%.3f TF=%.2f\n",
              q5_gu ? "q5" : "q4", E, rows, m, total, k, unsigned(gx), unsigned(gy), ms, tf);
  OK(hipFree(dwg)); OK(hipFree(dwu)); OK(hipFree(dx)); OK(hipFree(dy)); OK(hipFree(dt)); OK(hipFree(db)); OK(hipFree(dri)); OK(hipFree(dro));
  OK(hipModuleUnload(mod));
  return 0;
}

static int run_bench_ffn(const char* moddir, size_t E, size_t rows, size_t hidden, size_t inter, int reps) {
  size_t total = E * rows;
  size_t rb_gu = (hidden / 256) * 144;
  size_t rb_q5 = (inter / 256) * 176;
  size_t rb_q6 = (inter / 256) * 210;
  std::vector<uint8_t> wg(E * inter * rb_gu, 0x5a), wu(E * inter * rb_gu, 0x3c);
  std::vector<uint8_t> wd5(E * hidden * rb_q5, 0x5a), wd6(E * hidden * rb_q6, 0x5a);
  std::vector<uint16_t> x(total * hidden);
  for (size_t i = 0; i < x.size(); ++i) x[i] = f2h(((int(i) & 63) - 32) / 64.0f);
  std::vector<int32_t> bounds(E + 1); for (size_t e = 0; e < E; ++e) bounds[e + 1] = bounds[e] + rows;
  std::vector<int32_t> tiles128 = MakeTiles(bounds, E, 128);

  hipModule_t m_gu, m_q5, m_q6; hipFunction_t f_gu, f_q5, f_q6;
  if (load_mod((std::string(moddir) + "/q4kf16_moe_gate_up_swiglu_h.hsaco").c_str(), &m_gu, &f_gu, "k_q4kf16_moe_gate_up_swiglu_h_kernel")) return 1;
  if (load_mod((std::string(moddir) + "/q5kf16_moe_wmma_h.hsaco").c_str(), &m_q5, &f_q5, "k_q5kf16_moe_wmma_h_kernel")) return 1;
  if (load_mod((std::string(moddir) + "/q6kf16_moe_wmma.hsaco").c_str(), &m_q6, &f_q6, "k_q6kf16_moe_wmma_kernel")) return 1;

  uint8_t *dwg, *dwu, *dwd5, *dwd6; uint16_t *dx, *dmid; void *dy; int32_t *dt128, *db, *dri, *dro;
  std::vector<int32_t> rows_in(total), rows_out(total);
  for (size_t i=0;i<total;++i) { rows_in[i]=int32_t(i); rows_out[i]=int32_t(i); }
  OK(hipMalloc(&dwg, wg.size())); OK(hipMalloc(&dwu, wu.size()));
  OK(hipMalloc(&dwd5, wd5.size())); OK(hipMalloc(&dwd6, wd6.size()));
  OK(hipMalloc(&dx, x.size() * 2)); OK(hipMalloc(&dmid, total * inter * 2));
  OK(hipMalloc(&dy, hidden * total * 4));
  OK(hipMalloc(&dt128, tiles128.size() * 4)); OK(hipMalloc(&db, bounds.size() * 4));
  OK(hipMalloc(&dri, rows_in.size() * 4)); OK(hipMalloc(&dro, rows_out.size() * 4));
  OK(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dwd5, wd5.data(), wd5.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dwd6, wd6.data(), wd6.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  OK(hipMemcpy(dt128, tiles128.data(), tiles128.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(db, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(dri, rows_in.data(), rows_in.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(dro, rows_out.data(), rows_out.size() * 4, hipMemcpyHostToDevice));

  struct GUArgs { uint8_t* ag; uint8_t* au; uint16_t* b; uint16_t* y; int32_t* tiles; int32_t* bounds; int32_t* rows_in; int32_t* rows_out; int32_t m, n, k; }
    gua{dwg, dwu, dx, dmid, dt128, db, dri, dro, (int32_t)inter, (int32_t)total, (int32_t)hidden};
  struct DArgsH { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t* rows_in; int32_t* rows_out; int32_t m, n, k; }
    da5{dwd5, dmid, dy, dt128, db, dri, dro, (int32_t)hidden, (int32_t)total, (int32_t)inter};
  struct DArgs { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t m, n, k; }
    da6{dwd6, dmid, dy, dt128, db, (int32_t)hidden, (int32_t)total, (int32_t)inter};
  size_t gusz = sizeof gua, d5sz = sizeof da5, d6sz = sizeof da6;
  void* gucfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &gua, HIP_LAUNCH_PARAM_BUFFER_SIZE, &gusz, HIP_LAUNCH_PARAM_END};
  void* d5cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &da5, HIP_LAUNCH_PARAM_BUFFER_SIZE, &d5sz, HIP_LAUNCH_PARAM_END};
  void* d6cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &da6, HIP_LAUNCH_PARAM_BUFFER_SIZE, &d6sz, HIP_LAUNCH_PARAM_END};
  unsigned gx_gu = (inter + 63) / 64, gx_d = (hidden + 127) / 128;
  unsigned gy_gu = tiles128.size(), gy_d = tiles128.size();

  auto time_pair = [&](const char* label, hipFunction_t f_down, void** dcfg) -> int {
    for (int w = 0; w < 8; ++w) {
      OK(hipModuleLaunchKernel(f_gu, gx_gu, gy_gu, 1, 256, 1, 1, 0, nullptr, nullptr, gucfg));
      OK(hipModuleLaunchKernel(f_down, gx_d, gy_d, 1, 256, 1, 1, 0, nullptr, nullptr, dcfg));
    }
    OK(hipDeviceSynchronize());
    hipEvent_t e0, e1; OK(hipEventCreate(&e0)); OK(hipEventCreate(&e1));
    OK(hipEventRecord(e0));
    for (int r = 0; r < reps; ++r) {
      OK(hipModuleLaunchKernel(f_gu, gx_gu, gy_gu, 1, 256, 1, 1, 0, nullptr, nullptr, gucfg));
      OK(hipModuleLaunchKernel(f_down, gx_d, gy_d, 1, 256, 1, 1, 0, nullptr, nullptr, dcfg));
    }
    OK(hipEventRecord(e1)); OK(hipDeviceSynchronize());
    float ms = 0; OK(hipEventElapsedTime(&ms, e0, e1)); ms /= reps;
    double flops = 6.0 * double(hidden) * double(inter) * double(total);
    std::printf("moe_ffn %s E=%zu rows=%zu hidden=%zu inter=%zu ms=%.3f TF=%.2f\n",
                label, E, rows, hidden, inter, ms, flops / (ms * 1e9));
    OK(hipEventDestroy(e0)); OK(hipEventDestroy(e1));
    return 0;
  };
  if (time_pair("q4_gu_swiglu_h+q5_h", f_q5, d5cfg)) return 1;
  if (time_pair("q4_gu_swiglu_h+q6", f_q6, d6cfg)) return 1;

  OK(hipFree(dwg)); OK(hipFree(dwu)); OK(hipFree(dwd5)); OK(hipFree(dwd6));
  OK(hipFree(dx)); OK(hipFree(dmid)); OK(hipFree(dy)); OK(hipFree(dt128)); OK(hipFree(db)); OK(hipFree(dri)); OK(hipFree(dro));
  OK(hipModuleUnload(m_gu)); OK(hipModuleUnload(m_q5)); OK(hipModuleUnload(m_q6));
  return 0;
}

struct RealRouting {
  size_t tokens = 0, E = 0, U = 0, HID = 0, padded_total = 0;
  std::vector<uint16_t> x;       // tokens x HID live activations
  std::vector<uint16_t> x_padded; // padded_total x HID bucket rows (padding zero)
  std::vector<int32_t> row_token; // padded_total, -1 for padding
  std::vector<int32_t> row_expert; // padded_total, -1 for padding
  std::vector<int32_t> bounds;   // E+1 bucket row starts
  std::vector<int32_t> tiles128; // expert | (128-token tile index << 16)
  std::vector<uint32_t> counts;
};

static void BuildRealRouting(size_t tokens, bool skew, RealRouting& r) {
  const size_t E = 256, U = 8, HID = 2048;
  r.tokens = tokens; r.E = E; r.U = U; r.HID = HID;
  uint64_t seed = 0x5EED; // same activation/routing stream as gufo_host moe_bench
  r.x.resize(tokens * HID);
  for (auto& v : r.x) v = Activation(Next(seed));
  std::vector<double> cdf(E); double tot = 0;
  for (size_t e = 0; e < E; ++e) cdf[e] = (tot += skew ? 1.0 / double(e + 8) : 1.0);
  r.counts.assign(E, 0);
  std::vector<std::vector<int32_t>> choices(tokens);
  for (size_t t = 0; t < tokens; ++t) {
    auto& ch = choices[t];
    for (size_t have = 0; have < U;) {
      const double rr = double(Next(seed) >> 11) / 9007199254740992.0 * tot;
      const int32_t e = int32_t(std::min<size_t>(E - 1, std::lower_bound(cdf.begin(), cdf.end(), rr) - cdf.begin()));
      if (std::find(ch.begin(), ch.end(), e) != ch.end()) continue;
      ch.push_back(e); ++r.counts[e]; ++have;
    }
  }
  r.bounds.assign(E + 1, 0);
  for (size_t e = 0; e < E; ++e) {
    const size_t br = (size_t(r.counts[e]) + 15) / 16 * 16;
    r.bounds[e + 1] = r.bounds[e] + int32_t(br);
  }
  r.padded_total = size_t(r.bounds[E]);
  r.x_padded.assign(r.padded_total * HID, 0);
  r.row_token.assign(r.padded_total, -1);
  r.row_expert.assign(r.padded_total, -1);
  std::vector<uint32_t> fill(E, 0);
  for (size_t t = 0; t < tokens; ++t) {
    for (int32_t e : choices[t]) {
      const size_t row = size_t(r.bounds[e]) + fill[e]++;
      r.row_token[row] = int32_t(t);
      r.row_expert[row] = e;
      std::memcpy(&r.x_padded[row * HID], &r.x[t * HID], HID * 2);
    }
  }
  r.tiles128 = MakeTiles(r.bounds, E, 128);
}

static double Silu(double x) { return x / (1.0 + std::exp(-x)); }

// Loads real Q4_K gate/up and Q5_K or Q6_K down expert tensors from a GGUF shard,
// runs the fused Blood gate+up+SwiGLU MoE kernel and the Blood down kernel on the
// same bucket-routed activations, optionally checks real-weight outputs against
// double-precision ggml-exact dequant references, and times each stage.
static int RunRealLayer(const char* moddir, const char* shard, size_t tokens, int reps,
                        uint64_t g_off, uint64_t u_off, uint64_t d_off,
                        uint32_t gu_rb, uint32_t down_rb,
                        bool do_verify, bool do_bench) {
  const size_t E = 256, FF = 512, HID = 2048;
  const size_t gu_row_bytes = (HID / 256) * gu_rb;
  const size_t dn_row_bytes = (FF / 256) * down_rb;
  const size_t gu_bytes = E * FF * gu_row_bytes;
  const size_t dn_bytes = E * HID * dn_row_bytes;
  auto gate = ReadAt(shard, g_off, gu_bytes);
  auto up = ReadAt(shard, u_off, gu_bytes);
  auto down = ReadAt(shard, d_off, dn_bytes);
  if (gate.empty() || up.empty() || down.empty()) return 1;

  hipModule_t m_gu = nullptr, m_dn = nullptr;
  hipFunction_t f_gu = nullptr, f_dn = nullptr;
  const bool gu_q5 = gu_rb == 176;
  const char* gu_file = gu_q5 ? "q5kf16_moe_gate_up_swiglu_h.hsaco" : "q4kf16_moe_gate_up_swiglu_h.hsaco";
  const char* gu_name = gu_q5 ? "k_q5kf16_moe_gate_up_swiglu_h_kernel" : "k_q4kf16_moe_gate_up_swiglu_h_kernel";
  if (load_mod((std::string(moddir) + "/" + gu_file).c_str(), &m_gu, &f_gu, gu_name)) return 1;
  const bool down_half = true;
  const bool down_q5 = down_rb == 176;
  const char* dn_file = down_q5 ? "q5kf16_moe_wmma_h.hsaco" : "q6kf16_moe_wmma_h.hsaco";
  const char* dn_name = down_q5 ? "k_q5kf16_moe_wmma_h_kernel" : "k_q6kf16_moe_wmma_h_kernel";
  if (load_mod((std::string(moddir) + "/" + dn_file).c_str(), &m_dn, &f_dn, dn_name)) return 1;
  hipModule_t m_cb = nullptr; hipFunction_t f_cb = nullptr;
  if (load_mod((std::string(moddir) + "/moe_combine_slots_f32.hsaco").c_str(),
               &m_cb, &f_cb, "k_moe_combine_slots_f32_kernel")) return 1;
  hipModule_t m_dn2 = nullptr; hipFunction_t f_dn2 = nullptr;
  const char* abdir = std::getenv("VEIN_AB_DIR");
  if (abdir && *abdir) {
    if (load_mod((std::string(abdir) + "/" + dn_file).c_str(), &m_dn2, &f_dn2, dn_name)) return 1;
  }

  uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
  OK(hipMalloc(&dg, gu_bytes)); OK(hipMalloc(&du, gu_bytes)); OK(hipMalloc(&dd, dn_bytes));
  OK(hipMemcpy(dg, gate.data(), gu_bytes, hipMemcpyHostToDevice));
  OK(hipMemcpy(du, up.data(), gu_bytes, hipMemcpyHostToDevice));
  OK(hipMemcpy(dd, down.data(), dn_bytes, hipMemcpyHostToDevice));

  int fail = 0;
  for (bool skew : {false, true}) {
    RealRouting r; BuildRealRouting(tokens, skew, r);
    const size_t live = tokens * r.U;
    const size_t pad = r.padded_total;
    const size_t nt128 = r.tiles128.size();
    const size_t gu_grid_x = (FF + 63) / 64, dn_grid_x = (HID + 127) / 128;

    std::vector<int32_t> row_slot(pad, -1);
    std::vector<int32_t> tok_count(tokens, 0);
    size_t nslots = 0;
    for (size_t row = 0; row < pad; ++row) {
      if (r.row_token[row] < 0) continue;
      const int32_t t = r.row_token[row];
      row_slot[row] = int32_t(t * int32_t(r.U) + tok_count[t]++);
      ++nslots;
    }
    if (nslots != live || nslots != tokens * r.U) {
      std::fprintf(stderr, "slot count mismatch nslots=%zu live=%zu\n", nslots, live);
      return 1;
    }
    const size_t out_rows = nslots + 16; // +16 sentinel slot rows must stay untouched
    std::vector<float> wgt(tokens * r.U);
    for (size_t t = 0; t < tokens; ++t)
      for (size_t k = 0; k < r.U; ++k)
        wgt[t * r.U + k] = 0.02f + 0.01f * float((t * 7 + k * 3) % 11);
    uint16_t *dx = nullptr, *dmid = nullptr; void* dydn = nullptr;
    float *dwgt = nullptr, *dcomb = nullptr;
    const size_t mid_rows = nslots + 16;
    int32_t *dtiles128 = nullptr, *dbounds = nullptr, *drows_slot = nullptr;
    int32_t *drows_pair_in = nullptr;
    std::vector<int32_t> pair_row_map(pad);
    for (size_t row = 0; row < pad; ++row)
      pair_row_map[row] = (r.row_token[row] < 0) ? -1 : r.row_token[row];
    OK(hipMalloc(&dx, r.x.size() * 2));
    OK(hipMalloc(&dmid, mid_rows * FF * 2));
    OK(hipMalloc(&dydn, HID * out_rows * (down_half ? 2 : 4)));
    OK(hipMalloc(&dwgt, wgt.size() * 4));
    OK(hipMalloc(&dcomb, tokens * HID * 4));
    OK(hipMalloc(&dtiles128, nt128 * 4)); OK(hipMalloc(&dbounds, (E + 1) * 4));
    OK(hipMalloc(&drows_pair_in, pad * 4)); OK(hipMalloc(&drows_slot, pad * 4));
    OK(hipMemcpy(dx, r.x.data(), r.x.size() * 2, hipMemcpyHostToDevice));
    OK(hipMemcpy(dtiles128, r.tiles128.data(), nt128 * 4, hipMemcpyHostToDevice));
    OK(hipMemcpy(dbounds, r.bounds.data(), (E + 1) * 4, hipMemcpyHostToDevice));
    OK(hipMemcpy(drows_pair_in, pair_row_map.data(), pad * 4, hipMemcpyHostToDevice));
    OK(hipMemcpy(drows_slot, row_slot.data(), pad * 4, hipMemcpyHostToDevice));
    OK(hipMemcpy(dwgt, wgt.data(), wgt.size() * 4, hipMemcpyHostToDevice));
    OK(hipMemset(dmid, 0x5a, mid_rows * FF * 2));
    OK(hipMemset(dydn, 0, HID * out_rows * (down_half ? 2 : 4)));
    OK(hipMemset(dcomb, 0, tokens * HID * 4));

    struct GUArgs { void* ag; void* au; void* b; void* y; void* tiles; void* bounds; void* rows_in; void* rows_out; int32_t m, n, k; }
      gua{dg, du, dx, dmid, dtiles128, dbounds, drows_pair_in, drows_slot, int32_t(FF), int32_t(pad), int32_t(HID)};
    size_t gusz = sizeof gua;
    void* gucfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &gua, HIP_LAUNCH_PARAM_BUFFER_SIZE, &gusz, HIP_LAUNCH_PARAM_END};
    struct DArgsH { void* a; void* b; void* y; void* tiles; void* bounds; void* rows_in; void* rows_out; int32_t m, n, k; }
      dna{dd, dmid, dydn, dtiles128, dbounds, drows_slot, drows_slot, int32_t(HID), int32_t(pad), int32_t(FF)};
    size_t dsz = sizeof dna;
    void* dncfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &dna, HIP_LAUNCH_PARAM_BUFFER_SIZE, &dsz, HIP_LAUNCH_PARAM_END};
    struct CBArgs { void* down; void* weights; void* out; int32_t tokens, topk, hidden; }
      cba{dydn, dwgt, dcomb, int32_t(tokens), int32_t(r.U), int32_t(HID)};
    size_t cbsz = sizeof cba;
    void* cbcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &cba, HIP_LAUNCH_PARAM_BUFFER_SIZE, &cbsz, HIP_LAUNCH_PARAM_END};
    const unsigned cb_grid_x = (HID + 255) / 256;
    auto launch_cb = [&]() { return hipModuleLaunchKernel(f_cb, cb_grid_x, unsigned(tokens), 1, 256, 1, 1, 0, nullptr, nullptr, cbcfg); };
    auto launch_gu = [&]() { return hipModuleLaunchKernel(f_gu, gu_grid_x, nt128, 1, 256, 1, 1, 0, nullptr, nullptr, gucfg); };
    auto launch_dn = [&]() { return hipModuleLaunchKernel(f_dn, dn_grid_x, nt128, 1, 256, 1, 1, 0, nullptr, nullptr, dncfg); };
    OK(launch_gu()); OK(launch_dn()); OK(launch_cb()); OK(hipDeviceSynchronize());

    const char* tag = skew ? "skew" : "unif";
    if (do_verify) {
      std::vector<uint16_t> mid(mid_rows * FF);
      OK(hipMemcpy(mid.data(), dmid, mid_rows * FF * 2, hipMemcpyDeviceToHost));
      size_t bad_gu = 0;
      double max_err_gu = 0.0;
      uint64_t vs = 0x1234abcd ^ (skew ? 0x9e37u : 0u) ^ tokens;
      std::vector<double> wg, wu;
      for (int s = 0; s < 64; ++s) {
        const size_t row = size_t(Next(vs) % r.padded_total);
        if (r.row_token[row] < 0) { --s; continue; }
        const int32_t e = r.row_expert[row];
        const size_t feat = size_t(Next(vs) % FF);
        if (gu_q5) {
          dequant_q5k_row(&gate[(size_t(e) * FF + feat) * gu_row_bytes], HID, wg);
          dequant_q5k_row(&up[(size_t(e) * FF + feat) * gu_row_bytes], HID, wu);
        } else {
          dequant_q4k_row(&gate[(size_t(e) * FF + feat) * gu_row_bytes], HID, wg);
          dequant_q4k_row(&up[(size_t(e) * FF + feat) * gu_row_bytes], HID, wu);
        }
        const uint16_t* xrow = &r.x_padded[row * HID];
        double g = 0.0, u = 0.0, mag_g = 0.0, mag_u = 0.0;
        for (size_t l = 0; l < HID; ++l) {
          const double xv = double(h2f(xrow[l]));
          const double tg = wg[l] * xv, tu = wu[l] * xv;
          g += tg; u += tu; mag_g += std::abs(tg); mag_u += std::abs(tu);
        }
        const double want = Silu(g) * u;
        const double got = double(h2f(mid[size_t(row_slot[row]) * FF + feat]));
        const double err = std::abs(got - want);
        const double tol = 2e-3 * std::abs(want) + 2e-3 * (std::abs(u) * mag_g + std::abs(g) * mag_u) + 5e-3;
        if (err > max_err_gu) max_err_gu = err;
        if (!std::isfinite(got) || err > tol) ++bad_gu;
      }
      size_t pad_nz_gu = 0;
      for (size_t sr = nslots; sr < mid_rows && pad_nz_gu < 32; ++sr) {
        for (size_t f = 0; f < FF; ++f) if (mid[sr * FF + f] != uint16_t(0x5a5a)) { ++pad_nz_gu; break; }
      }
      size_t bad_dn = 0, pad_nz_dn = 0;
      double max_err_dn = 0.0, max_mag_dn = 0.0;
      std::vector<uint16_t> yh;
      std::vector<float> yf;
      yh.resize(HID * out_rows); OK(hipMemcpy(yh.data(), dydn, yh.size() * 2, hipMemcpyDeviceToHost));
      std::vector<double> wd;
      for (int s = 0; s < 64; ++s) {
        const size_t row = size_t(Next(vs) % r.padded_total);
        if (r.row_token[row] < 0) { --s; continue; }
        const int32_t e = r.row_expert[row];
        const size_t feat = size_t(Next(vs) % HID);
        const uint8_t* p = &down[(size_t(e) * HID + feat) * dn_row_bytes];
        if (down_q5) dequant_q5k_row(p, FF, wd); else dequant_q6k_row(p, FF, wd);
        double want = 0.0, mag = 0.0;
        for (size_t l = 0; l < FF; ++l) {
          const double t = wd[l] * double(h2f(mid[size_t(row_slot[row]) * FF + l]));
          want += t; mag += std::abs(t);
        }
        const double got = double(h2f(yh[size_t(row_slot[row]) * HID + feat]));
        const double err = std::abs(got - want);
        const double tol = 2e-3 * mag + 5e-3 * std::abs(want) + 1e-3;
        if (err > max_err_dn) max_err_dn = err;
        if (mag > max_mag_dn) max_mag_dn = mag;
        if (!std::isfinite(got) || err > tol) ++bad_dn;
      }
      for (size_t sr = nslots; sr < out_rows && pad_nz_dn < 32; ++sr) {
        for (size_t f = 0; f < HID; ++f) if (yh[sr * HID + f] != 0) { ++pad_nz_dn; break; }
      }
      std::vector<float> ycomb(tokens * HID);
      OK(hipMemcpy(ycomb.data(), dcomb, ycomb.size() * 4, hipMemcpyDeviceToHost));
      size_t bad_cb = 0;
      double max_err_cb = 0.0;
      for (size_t t = 0; t < tokens; ++t) for (size_t h = 0; h < HID; ++h) {
        double want = 0.0;
        for (size_t k = 0; k < r.U; ++k)
          want += double(wgt[t * r.U + k]) * double(h2f(yh[(t * r.U + k) * HID + h]));
        const double got = double(ycomb[t * HID + h]);
        const double err = std::abs(got - want);
        if (err > max_err_cb) max_err_cb = err;
        if (!std::isfinite(got) || err > 2e-5 * std::abs(want) + 2e-5) ++bad_cb;
      }
      std::printf("real %s tokens=%zu tiles=%zu padded=%zu (%.2fx live) %s_gu/Q%dK_dn: gu bad=%zu max_err=%.3e pad_nz=%zu; dn bad=%zu max_err=%.3e max_mag=%.3e pad_nz=%zu; combine bad=%zu max_err=%.3e %s\n",
                  tag, tokens, nt128, pad, double(pad) / double(live), gu_q5 ? "Q5_K" : "Q4_K", down_q5 ? 5 : 6,
                  bad_gu, max_err_gu, pad_nz_gu, bad_dn, max_err_dn, max_mag_dn, pad_nz_dn,
                  bad_cb, max_err_cb,
                  (bad_gu || bad_dn || pad_nz_gu || pad_nz_dn || bad_cb) ? "FAIL" : "PASS");
      if (bad_gu || bad_dn || pad_nz_gu || pad_nz_dn || bad_cb) ++fail;
    }

    if (do_bench) {
      auto time_loop = [&](const char* label, bool pair, double flops, int rounds, int batch) -> int {
        std::vector<double> samples;
        for (int w = 0; w < 4; ++w) { if (pair) { OK(launch_gu()); OK(launch_dn()); } else { OK(launch_gu()); } }
        OK(hipDeviceSynchronize());
        for (int rr = 0; rr < rounds; ++rr) {
          hipEvent_t e0, e1; OK(hipEventCreate(&e0)); OK(hipEventCreate(&e1));
          OK(hipEventRecord(e0));
          for (int b = 0; b < batch; ++b) {
            if (pair) { OK(launch_gu()); OK(launch_dn()); } else { OK(launch_gu()); }
          }
          OK(hipEventRecord(e1)); OK(hipDeviceSynchronize());
          float ms = 0; OK(hipEventElapsedTime(&ms, e0, e1));
          samples.push_back(double(ms) / batch);
          OK(hipEventDestroy(e0)); OK(hipEventDestroy(e1));
        }
        std::sort(samples.begin(), samples.end());
        const double med = samples[samples.size() / 2];
        std::printf("  %-12s real %s tokens=%zu: %7.3f ms [%.3f-%.3f] %6.2f TF (live)\n",
                    label, tag, tokens, med, samples.front(), samples.back(), flops / (med * 1e9));
        return 0;
      };
      const double fd = 2.0 * double(FF) * double(HID) * double(live);
      const int rounds = 5, batch = std::max(1, reps / 5);
      if (time_loop(gu_q5 ? "q5_gu_swiglu_h" : "q4_gu_swiglu_h", false, 2.0 * fd, rounds, batch)) return 1;
      // Time down alone with its own event loop; if VEIN_AB_DIR is set, interleave A/B.
      auto launch_dn2 = [&]() { return hipModuleLaunchKernel(f_dn2, dn_grid_x, nt128, 1, 256, 1, 1, 0, nullptr, nullptr, dncfg); };
      std::vector<double> dsamples, dsamples2;
      for (int w = 0; w < 4; ++w) { OK(launch_dn()); if (f_dn2) OK(launch_dn2()); }
      OK(hipDeviceSynchronize());
      for (int rr = 0; rr < rounds; ++rr) {
        for (int side = 0; side < (f_dn2 ? 2 : 1); ++side) {
          const int who = f_dn2 ? ((rr & 1) ^ side) : 0;
          hipEvent_t e0, e1; OK(hipEventCreate(&e0)); OK(hipEventCreate(&e1));
          OK(hipEventRecord(e0));
          for (int b = 0; b < batch; ++b) { if (who == 0) OK(launch_dn()); else OK(launch_dn2()); }
          OK(hipEventRecord(e1)); OK(hipDeviceSynchronize());
          float ms = 0; OK(hipEventElapsedTime(&ms, e0, e1));
          (who == 0 ? dsamples : dsamples2).push_back(double(ms) / batch);
          OK(hipEventDestroy(e0)); OK(hipEventDestroy(e1));
        }
      }
      std::sort(dsamples.begin(), dsamples.end());
      const double dmed = dsamples[dsamples.size() / 2];
      const char* dlabel = down_q5 ? "q5_moe_wmma_h" : "q6_moe_wmma_h";
      std::printf("  %-12s real %s tokens=%zu: %7.3f ms [%.3f-%.3f] %6.2f TF (live)\n",
                  dlabel, tag, tokens, dmed, dsamples.front(), dsamples.back(), fd / (dmed * 1e9));
      if (f_dn2) {
        std::sort(dsamples2.begin(), dsamples2.end());
        const double dmed2 = dsamples2[dsamples2.size() / 2];
        std::printf("  %-12s real %s tokens=%zu: %7.3f ms [%.3f-%.3f] %6.2f TF (live)\n",
                    std::string(std::string(dlabel) + "_B").c_str(), tag, tokens, dmed2,
                    dsamples2.front(), dsamples2.back(), fd / (dmed2 * 1e9));
      }
      {
        std::vector<double> csamples;
        for (int w = 0; w < 4; ++w) OK(launch_cb());
        OK(hipDeviceSynchronize());
        for (int rr = 0; rr < rounds; ++rr) {
          hipEvent_t e0, e1; OK(hipEventCreate(&e0)); OK(hipEventCreate(&e1));
          OK(hipEventRecord(e0));
          for (int b = 0; b < batch; ++b) OK(launch_cb());
          OK(hipEventRecord(e1)); OK(hipDeviceSynchronize());
          float ms = 0; OK(hipEventElapsedTime(&ms, e0, e1));
          csamples.push_back(double(ms) / batch);
          OK(hipEventDestroy(e0)); OK(hipEventDestroy(e1));
        }
        std::sort(csamples.begin(), csamples.end());
        const double cmed = csamples[csamples.size() / 2];
        std::printf("  %-12s real %s tokens=%zu: %7.3f ms [%.3f-%.3f]\n",
                    "combine", tag, tokens, cmed, csamples.front(), csamples.back());
      }
      if (time_loop("chain", true, 3.0 * fd, rounds, batch)) return 1;
    }

    OK(hipFree(dx)); OK(hipFree(dmid)); OK(hipFree(dydn)); OK(hipFree(dwgt)); OK(hipFree(dcomb)); OK(hipFree(dtiles128)); OK(hipFree(dbounds)); OK(hipFree(drows_pair_in)); OK(hipFree(drows_slot));
  }

  OK(hipFree(dg)); OK(hipFree(du)); OK(hipFree(dd));
  OK(hipModuleUnload(m_gu)); OK(hipModuleUnload(m_dn)); OK(hipModuleUnload(m_cb)); if (m_dn2) OK(hipModuleUnload(m_dn2));
  return fail ? 1 : 0;
}


static int RunPanelAB(const char* olddir, const char* newdir, const char* shard,
                      size_t tokens, int reps, bool skew,
                      uint64_t g_off, uint64_t u_off, uint64_t d_off,
                      uint32_t gu_rb, uint32_t down_rb) {
  const size_t E = 256, U = 8, FF = 512, HID = 2048;
  const size_t gu_row_bytes = (HID / 256) * gu_rb;
  const size_t dn_row_bytes = (FF / 256) * down_rb;
  const size_t gu_bytes = E * FF * gu_row_bytes;
  const size_t dn_bytes = E * HID * dn_row_bytes;
  auto gate = ReadAt(shard, g_off, gu_bytes);
  auto up = ReadAt(shard, u_off, gu_bytes);
  auto down = ReadAt(shard, d_off, dn_bytes);
  if (gate.empty() || up.empty() || down.empty()) return 1;

  RealRouting r;
  BuildRealRouting(tokens, skew, r);
  const size_t slots = tokens * U;
  std::vector<int32_t> rows_slot(r.padded_total, -1);
  std::vector<uint32_t> seen(tokens, 0);
  for (size_t p = 0; p < r.padded_total; ++p) {
    const int32_t t = r.row_token[p];
    if (t >= 0) rows_slot[p] = t * int32_t(U) + int32_t(seen[size_t(t)]++);
  }
  const size_t n_cap = r.tiles128.size() * 128;
  const bool gu_q5 = gu_rb == 176;
  const bool dn_q5 = down_rb == 176;

  hipModule_t m_og = nullptr, m_od = nullptr, m_pg = nullptr, m_pd = nullptr;
  hipFunction_t f_og = nullptr, f_od = nullptr, f_pg = nullptr, f_pd = nullptr;
  const char* og_file = gu_q5 ? "q5kf16_moe_gate_up_swiglu_h.hsaco" : "q4kf16_moe_gate_up_swiglu_h.hsaco";
  const char* og_name = gu_q5 ? "k_q5kf16_moe_gate_up_swiglu_h_kernel" : "k_q4kf16_moe_gate_up_swiglu_h_kernel";
  const char* pg_file = gu_q5 ? "q5kf16_moe_gate_up_panel_h.hsaco" : "q4kf16_moe_gate_up_panel_h.hsaco";
  const char* pg_name = gu_q5 ? "k_q5kf16_moe_gate_up_panel_h_kernel" : "k_q4kf16_moe_gate_up_panel_h_kernel";
  const char* od_file = dn_q5 ? "q5kf16_moe_wmma_h.hsaco" : "q6kf16_moe_wmma_h.hsaco";
  const char* od_name = dn_q5 ? "k_q5kf16_moe_wmma_h_kernel" : "k_q6kf16_moe_wmma_h_kernel";
  const char* pd_file = dn_q5 ? "q5kf16_moe_panel_h.hsaco" : "q6kf16_moe_panel_h.hsaco";
  const char* pd_name = dn_q5 ? "k_q5kf16_moe_panel_h_kernel" : "k_q6kf16_moe_panel_h_kernel";
  if (load_mod((std::string(olddir) + "/" + og_file).c_str(), &m_og, &f_og, og_name)) return 1;
  if (load_mod((std::string(olddir) + "/" + od_file).c_str(), &m_od, &f_od, od_name)) return 1;
  if (load_mod((std::string(newdir) + "/" + pg_file).c_str(), &m_pg, &f_pg, pg_name)) return 1;
  if (load_mod((std::string(newdir) + "/" + pd_file).c_str(), &m_pd, &f_pd, pd_name)) return 1;

  uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
  void *dx = nullptr, *dtiles = nullptr, *dbounds = nullptr;
  void *drt = nullptr, *drs = nullptr, *dup_old = nullptr, *dup_panel = nullptr;
  void *dout_old = nullptr, *dout_panel = nullptr;
  ok_alloc:
  OK(hipMalloc(&dg, gu_bytes)); OK(hipMalloc(&du, gu_bytes)); OK(hipMalloc(&dd, dn_bytes));
  OK(hipMalloc(&dx, r.x.size() * 2));
  OK(hipMalloc(&dtiles, r.tiles128.size() * 4));
  OK(hipMalloc(&dbounds, r.bounds.size() * 4));
  OK(hipMalloc(&drt, r.row_token.size() * 4));
  OK(hipMalloc(&drs, rows_slot.size() * 4));
  OK(hipMalloc(&dup_old, slots * FF * 2));
  OK(hipMalloc(&dup_panel, r.padded_total * FF * 2));
  OK(hipMalloc(&dout_old, slots * HID * 2));
  OK(hipMalloc(&dout_panel, slots * HID * 2));
  OK(hipMemcpy(dg, gate.data(), gu_bytes, hipMemcpyHostToDevice));
  OK(hipMemcpy(du, up.data(), gu_bytes, hipMemcpyHostToDevice));
  OK(hipMemcpy(dd, down.data(), dn_bytes, hipMemcpyHostToDevice));
  OK(hipMemcpy(dx, r.x.data(), r.x.size() * 2, hipMemcpyHostToDevice));
  OK(hipMemcpy(dtiles, r.tiles128.data(), r.tiles128.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(dbounds, r.bounds.data(), r.bounds.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(drt, r.row_token.data(), r.row_token.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemcpy(drs, rows_slot.data(), rows_slot.size() * 4, hipMemcpyHostToDevice));
  OK(hipMemset(dup_old, 0, slots * FF * 2));
  OK(hipMemset(dup_panel, 0, r.padded_total * FF * 2));
  OK(hipMemset(dout_old, 0, slots * HID * 2));
  OK(hipMemset(dout_panel, 0, slots * HID * 2));

  struct GUArgs { void* ag; void* au; void* b; void* y; void* tiles; void* bounds;
                  void* rows_in; void* rows_out; int32_t m, n, k; };
  struct DArgs { void* a; void* b; void* y; void* tiles; void* bounds;
                 void* rows_in; void* rows_out; int32_t m, n, k; };
  GUArgs og{dg, du, dx, dup_old, dtiles, dbounds, drt, drs, int32_t(FF), int32_t(n_cap), int32_t(HID)};
  GUArgs pg{dg, du, dx, dup_panel, dtiles, dbounds, drt, 0, int32_t(FF), int32_t(n_cap), int32_t(HID)};
  DArgs od{dd, dup_old, dout_old, dtiles, dbounds, drs, drs, int32_t(HID), int32_t(n_cap), int32_t(FF)};
  DArgs pd{dd, dup_panel, dout_panel, dtiles, dbounds, 0, drs, int32_t(HID), int32_t(n_cap), int32_t(FF)};
  size_t gusz = sizeof(GUArgs), dsz = sizeof(DArgs);
  void* ogcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &og, HIP_LAUNCH_PARAM_BUFFER_SIZE, &gusz, HIP_LAUNCH_PARAM_END};
  void* pgcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &pg, HIP_LAUNCH_PARAM_BUFFER_SIZE, &gusz, HIP_LAUNCH_PARAM_END};
  void* odcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &od, HIP_LAUNCH_PARAM_BUFFER_SIZE, &dsz, HIP_LAUNCH_PARAM_END};
  void* pdcfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &pd, HIP_LAUNCH_PARAM_BUFFER_SIZE, &dsz, HIP_LAUNCH_PARAM_END};
  const unsigned gx_g = (FF + 63) / 64, gy = unsigned(r.tiles128.size());
  const unsigned gx_d = (HID + 127) / 128;
  auto launch = [&](hipFunction_t f, void** cfg, unsigned gx) {
    return hipModuleLaunchKernel(f, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg);
  };
  auto run_chain = [&](hipFunction_t fg, void** gcfg, hipFunction_t fd, void** dcfg) {
    if (launch(fg, gcfg, gx_g) != hipSuccess) return false;
    if (launch(fd, dcfg, gx_d) != hipSuccess) return false;
    return true;
  };
  for (int w = 0; w < 4; ++w) {
    if (!run_chain(f_og, ogcfg, f_od, odcfg)) return 1;
    if (!run_chain(f_pg, pgcfg, f_pd, pdcfg)) return 1;
  }
  OK(hipDeviceSynchronize());

  std::vector<uint16_t> ho(slots * HID), hp(slots * HID);
  OK(hipMemcpy(ho.data(), dout_old, slots * HID * 2, hipMemcpyDeviceToHost));
  OK(hipMemcpy(hp.data(), dout_panel, slots * HID * 2, hipMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < ho.size(); ++i) if (ho[i] != hp[i]) ++bad;
  std::printf("panelab tokens=%zu gu_rb=%u down_rb=%u outputs=%zu bad=%zu\n",
              tokens, gu_rb, down_rb, ho.size(), bad);
  if (bad) return 1;

  if (reps > 0) {
    std::vector<hipEvent_t> ev(5 * size_t(reps));
    for (size_t i = 0; i < ev.size(); ++i) { hipEvent_t* ep = &ev[i]; OK(hipEventCreate(ep)); }
    for (int k = 0; k < reps; ++k) {
      hipEvent_t* evp = &ev[size_t(k) * 5];
      OK(hipEventRecord(evp[0]));
      if (launch(f_og, ogcfg, gx_g) != hipSuccess) return 1;
      OK(hipEventRecord(evp[1]));
      if (launch(f_od, odcfg, gx_d) != hipSuccess) return 1;
      OK(hipEventRecord(evp[2]));
      if (launch(f_pg, pgcfg, gx_g) != hipSuccess) return 1;
      OK(hipEventRecord(evp[3]));
      if (launch(f_pd, pdcfg, gx_d) != hipSuccess) return 1;
      OK(hipEventRecord(evp[4]));
    }
    OK(hipDeviceSynchronize());
    double og_ms = 0, od_ms = 0, pg_ms = 0, pd_ms = 0;
    for (int k = 0; k < reps; ++k) {
      hipEvent_t* evp = &ev[size_t(k) * 5];
      float t[4];
      OK(hipEventElapsedTime(&t[0], evp[0], evp[1]));
      OK(hipEventElapsedTime(&t[1], evp[1], evp[2]));
      OK(hipEventElapsedTime(&t[2], evp[2], evp[3]));
      OK(hipEventElapsedTime(&t[3], evp[3], evp[4]));
      og_ms += t[0]; od_ms += t[1]; pg_ms += t[2]; pd_ms += t[3];
    }
    og_ms /= reps; od_ms /= reps; pg_ms /= reps; pd_ms /= reps;
    std::printf("panelab tokens=%zu gu_rb=%u down_rb=%u old_gate=%.3f old_down=%.3f panel_gate=%.3f panel_down=%.3f ms\n",
                tokens, gu_rb, down_rb, og_ms, od_ms, pg_ms, pd_ms);
    for (size_t i = 0; i < ev.size(); ++i) OK(hipEventDestroy(ev[i]));
  }

  OK(hipFree(dg)); OK(hipFree(du)); OK(hipFree(dd)); OK(hipFree(dx));
  OK(hipFree(dtiles)); OK(hipFree(dbounds)); OK(hipFree(drt)); OK(hipFree(drs));
  OK(hipFree(dup_old)); OK(hipFree(dup_panel)); OK(hipFree(dout_old)); OK(hipFree(dout_panel));
  OK(hipModuleUnload(m_og)); OK(hipModuleUnload(m_od));
  OK(hipModuleUnload(m_pg)); OK(hipModuleUnload(m_pd));
  return 0;
}

int main(int argc, char** argv){
  if(argc<3){ std::fprintf(stderr,"usage: %s MODDIR verify|bench|ffnbench ...\n",argv[0]); return 2; }
  std::string cmd=argv[2];
  if(cmd=="verify"){
    if(run_verify(argv[1],"q4","",144)) return 1;
    if(run_verify(argv[1],"q5","",176)) return 1;
    if(run_verify(argv[1],"q6","",210)) return 1;
    // Q5_K/Q6_K down now match Gufo's RoutedDownF16Kernel bit for bit; the
    // dense shim still accumulates the two K16 halves in the other order and
    // differs by up to these few F16 ULPs.
    if(run_verify(argv[1],"q6","_h",210,4)) return 1;
    if(run_verify(argv[1],"q4","_h",144)) return 1;
    if(run_verify(argv[1],"q5","_h",176,1)) return 1;
    if(run_verify_gu_dense(argv[1], 1, 1, 256)) return 1;
    if(run_verify_gu_dense(argv[1], 1, 1, 0)) return 1;
    if(run_verify_gu_dense(argv[1], 17, 23, 512)) return 1;
    if(run_verify_gu_dense(argv[1], 128, 64, 256)) return 1;
    if(run_verify_gu_dense(argv[1], 135, 77, 512)) return 1;
    if(run_verify_gu_dense(argv[1], 256, 256, 1024)) return 1;
    if(run_verify_gu_dense(argv[1], 1, 1, 256, true)) return 1;
    if(run_verify_gu_dense(argv[1], 17, 23, 512, true)) return 1;
    if(run_verify_gu_dense(argv[1], 128, 64, 1024, true)) return 1;
    if(run_verify_gu_moe(argv[1])) return 1;
    if(run_verify_gu_moe(argv[1], true)) return 1;
    std::printf("fails=%d\n",fails); return fails?1:0;
  }
  if(cmd=="bench"){
    size_t E = argc>3? std::strtoull(argv[3],nullptr,10):256;
    size_t rows=argc>4? std::strtoull(argv[4],nullptr,10):128;
    size_t m=argc>5? std::strtoull(argv[5],nullptr,10):512;
    size_t k=argc>6? std::strtoull(argv[6],nullptr,10):2048;
    int reps=argc>7? std::atoi(argv[7]):50;
    if (E == 0 || rows == 0 || m == 0 || k == 0 || reps < 0) {
      std::fprintf(stderr, "bench: E, rows, m, k must be > 0 and reps >= 0\n"); return 2;
    }
    if(run_bench(argv[1],"q4","",144,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q4","_h",144,E,rows,m,k,reps)) return 1;
    if(run_bench_gu(argv[1],E,rows,m,k,reps)) return 1;
    if(run_bench_gu(argv[1],E,rows,m,k,reps,true)) return 1;
    if(run_bench(argv[1],"q5","",176,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q5","_h",176,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q6","",210,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q6","_h",210,E,rows,m,k,reps)) return 1;
    return 0;
  }
  if(cmd=="ffnbench"){
    size_t E = argc>3? std::strtoull(argv[3],nullptr,10):256;
    size_t rows=argc>4? std::strtoull(argv[4],nullptr,10):128;
    size_t hidden=argc>5? std::strtoull(argv[5],nullptr,10):2048;
    size_t inter=argc>6? std::strtoull(argv[6],nullptr,10):512;
    int reps=argc>7? std::atoi(argv[7]):80;
    if (E == 0 || rows == 0 || hidden == 0 || inter == 0 || reps < 0) {
      std::fprintf(stderr, "ffnbench: E, rows, hidden, inter must be > 0 and reps >= 0\n"); return 2;
    }
    return run_bench_ffn(argv[1], E, rows, hidden, inter, reps);
  }
  if(cmd=="realverify"){
    if(argc<4){ std::fprintf(stderr,"usage: %s MODDIR realverify SHARD [TOKENS]\n",argv[0]); return 2; }
    const size_t tokens = argc>4? std::strtoull(argv[4],nullptr,10):4096;
    // Qwen4-35B-A3B UD-Q4_K_XL shard 1: cover gate Q4_K/Q5_K x down Q5_K/Q6_K
    // layer 0 (Q4_K gu + Q5_K down), layer 16 (Q4_K gu + Q6_K down),
    // layer 24 (Q5_K gu + Q6_K down), layer 40 (Q5_K gu + Q5_K down).
    if(RunRealLayer(argv[1], argv[3], tokens, 0, 359859296ull, 510854240ull, 13513196640ull, 144, 176, true, false)) return 1;
    if(RunRealLayer(argv[1], argv[3], tokens, 0, 5191697504ull, 5342692448ull, 16465986656ull, 144, 210, true, false)) return 1;
    if(RunRealLayer(argv[1], argv[3], tokens, 0, 7607616608ull, 7792165984ull, 18227594336ull, 176, 210, true, false)) return 1;
    if(RunRealLayer(argv[1], argv[3], tokens, 0, 23625993312ull, 23813368928ull, 23440723040ull, 176, 176, true, false)) return 1;
    std::printf("realverify fails=%d\n", fails);
    return fails?1:0;
  }
  if(cmd=="panelab"){
    if(argc<7){ std::fprintf(stderr,"usage: %s OLDDIR panelab SHARD TOKENS REPS NEWDIR\n",argv[0]); return 2; }
    const char* olddir=argv[1];
    const char* newdir=argv[6];
    const char* shard=argv[3];
    const size_t tokens=std::strtoull(argv[4],nullptr,10);
    const int reps=std::atoi(argv[5]);
    for (int skew=0; skew<2; ++skew)
      for (int combo=0; combo<4; ++combo) {
        uint64_t go,uo,d_o; uint32_t grb,drb;
        if(combo==0){go=359859296ull;uo=510854240ull;d_o=13513196640ull;grb=144;drb=176;}
        else if(combo==1){go=5191697504ull;uo=5342692448ull;d_o=16465986656ull;grb=144;drb=210;}
        else if(combo==2){go=7607616608ull;uo=7792165984ull;d_o=18227594336ull;grb=176;drb=210;}
        else {go=23625993312ull;uo=23813368928ull;d_o=23440723040ull;grb=176;drb=176;}
        if(RunPanelAB(olddir,newdir,shard,tokens,reps,skew!=0,go,uo,d_o,grb,drb)) return 1;
      }
    return 0;
  }
  if(cmd=="realbench"){
    if(argc<6){ std::fprintf(stderr,"usage: %s MODDIR realbench SHARD TOKENS REPS [G_OFF U_OFF DOWN_OFF DOWN_RB]\n",argv[0]); return 2; }
    const char* shard = argv[3];
    const size_t tokens = std::strtoull(argv[4],nullptr,10);
    const int reps = std::atoi(argv[5]);
    if(argc>=10){
      const uint64_t go=std::strtoull(argv[6],nullptr,10), uo=std::strtoull(argv[7],nullptr,10), d_o=std::strtoull(argv[8],nullptr,10);
      const uint32_t rb=uint32_t(std::strtoul(argv[9],nullptr,10));
      return RunRealLayer(argv[1], shard, tokens, reps, go, uo, d_o, 144, rb, false, true);
    }
    if(RunRealLayer(argv[1], shard, tokens, reps, 359859296ull, 510854240ull, 13513196640ull, 144, 176, false, true)) return 1;
    if(RunRealLayer(argv[1], shard, tokens, reps, 5191697504ull, 5342692448ull, 16465986656ull, 144, 210, false, true)) return 1;
    if(RunRealLayer(argv[1], shard, tokens, reps, 7607616608ull, 7792165984ull, 18227594336ull, 176, 210, false, true)) return 1;
    if(RunRealLayer(argv[1], shard, tokens, reps, 23625993312ull, 23813368928ull, 23440723040ull, 176, 176, false, true)) return 1;
    return 0;
  }
  return 2;
}
