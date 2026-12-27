#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
static int fails = 0;
#define OK(x) do { hipError_t e=(x); if(e!=hipSuccess){ std::fprintf(stderr,"HIP %s:%d %s\n",#x,__LINE__,hipGetErrorString(e)); return 1;} } while(0)
static uint16_t f2h(float f){ __half h=__float2half(f); uint16_t u; std::memcpy(&u,&h,2); return u; }
static uint32_t gen(uint64_t& s){ s=s*6364136223846793005ULL+1442695040888963407ULL; return uint32_t(s>>32); }

struct Module { hipModule_t mod; };
static int load_mod(const char* path, hipModule_t* mod, hipFunction_t* fn, const char* kname) {
  OK(hipModuleLoad(mod, path));
  OK(hipModuleGetFunction(fn, *mod, kname));
  return 0;
}

static int run_verify(const char* moddir, const char* kind, const char* suffix, size_t rowbytes) {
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
  std::vector<int32_t> tiles;
  for (size_t e=0;e<E;++e) for (size_t t=0; t<size_t(rows[e]/64); ++t) tiles.push_back(int32_t(e | (t<<16)));
  size_t ntiles=tiles.size();
  std::vector<uint16_t> xd = x; // compact padded x
  // zeros beyond actual live rows to make padding deterministic: keep zeros in padding
  for (size_t e=0;e<E;++e) for(size_t r=0;r<size_t(rows[e]);++r) {
    size_t live = e==0?37:(e==1?99:64);
    if (r>=live) for(size_t j=0;j<k;++j) xd[(bounds[e]+r)*k+j]=0;
  }
  bool half = std::strcmp(suffix,"_h")==0;

  std::string path = std::string(moddir)+"/"+kind+"kf16_moe_wmma"+suffix+".hsaco";
  std::string dpath = std::string(moddir)+"/"+kind+"kf16gemm_wmma"+suffix+".hsaco";
  std::string kname = std::string("k_")+kind+"kf16_moe_wmma"+suffix+"_kernel";
  std::string dname = std::string("k_")+kind+"kf16gemm_wmma"+suffix+"_kernel";
  hipModule_t gm, dm; hipFunction_t gf, df;
  if(load_mod(path.c_str(), &gm, &gf, kname.c_str())) return 1;
  if(load_mod(dpath.c_str(), &dm, &df, dname.c_str())) return 1;
  uint8_t* dw; uint16_t* dx; void* dy; int32_t *dtiles, *dbounds;
  size_t ybytes = m*total*(half?2:4);
  OK(hipMalloc(&dw, w.size())); OK(hipMalloc(&dx, xd.size()*2)); OK(hipMalloc(&dy, ybytes));
  OK(hipMalloc(&dtiles, tiles.size()*4)); OK(hipMalloc(&dbounds, bounds.size()*4));
  OK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  OK(hipMemcpy(dx, xd.data(), xd.size()*2, hipMemcpyHostToDevice));
  OK(hipMemcpy(dtiles, tiles.data(), tiles.size()*4, hipMemcpyHostToDevice));
  OK(hipMemcpy(dbounds, bounds.data(), bounds.size()*4, hipMemcpyHostToDevice));
  struct GArgs { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t m,n,k; } ga{dw,dx,dy,dtiles,dbounds,(int32_t)m,(int32_t)total,(int32_t)k};
  size_t gsz=sizeof ga; void* gcfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,&ga,HIP_LAUNCH_PARAM_BUFFER_SIZE,&gsz,HIP_LAUNCH_PARAM_END};
  unsigned gx=(m+255)/256, gy=ntiles;
  OK(hipModuleLaunchKernel(gf, gx, gy, 1, 256,1,1, 0,nullptr,nullptr,gcfg));
  OK(hipDeviceSynchronize());
  std::vector<uint8_t> yg(ybytes);
  OK(hipMemcpy(yg.data(), dy, ybytes, hipMemcpyDeviceToHost));
  size_t bad=0;
  std::vector<uint8_t> yd(m*rows[0]*(half?2:4));
  for(size_t e=0;e<E;++e){
    size_t nr=rows[e];
    uint8_t* dw_e = dw + e*m*rb;
    uint16_t* dx_e = dx + bounds[e]*k;
    // dense into dy directly? use separate buffer dy2
    void* dy2=nullptr; OK(hipMalloc(&dy2, m*nr*(half?2:4)));
    struct DArgs { uint8_t* a; uint16_t* b; void* y; int32_t m,n,k; } da{dw_e,dx_e,dy2,(int32_t)m,(int32_t)nr,(int32_t)k};
    size_t dsz=sizeof da; void* dcfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,&da,HIP_LAUNCH_PARAM_BUFFER_SIZE,&dsz,HIP_LAUNCH_PARAM_END};
    unsigned dgy=(nr+63)/64;
    OK(hipModuleLaunchKernel(df, gx, dgy, 1, 256,1,1, 0,nullptr,nullptr,dcfg));
    OK(hipDeviceSynchronize());
    yd.assign(m*nr*(half?2:4),0);
    OK(hipMemcpy(yd.data(), dy2, yd.size(), hipMemcpyDeviceToHost));
    size_t stride_g = half?2:4;
    for(size_t r=0;r<m;++r) for(size_t c=0;c<nr;++c){
      if (std::memcmp(&yg[(r*total + bounds[e]+c)*stride_g], &yd[(r*nr + c)*stride_g], stride_g)!=0) ++bad;
    }
    OK(hipFree(dy2));
  }
  std::printf("%s%s verify E=%zu m=%zu total=%zu k=%zu bad=%zu %s\n", kind, suffix, E, m, total, k, bad, bad? "FAIL":"PASS");
  if(bad) fails++;
  OK(hipFree(dw)); OK(hipFree(dx)); OK(hipFree(dy)); OK(hipFree(dtiles)); OK(hipFree(dbounds));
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
  std::vector<int32_t> tiles; for(size_t e=0;e<E;++e) for(size_t t=0;t<rows/64;++t) tiles.push_back(int32_t(e|(t<<16)));
  bool half=std::strcmp(suffix,"_h")==0;
  std::string path=std::string(moddir)+"/"+kind+"kf16_moe_wmma"+suffix+".hsaco";
  std::string kname=std::string("k_")+kind+"kf16_moe_wmma"+suffix+"_kernel";
  hipModule_t gm; hipFunction_t gf;
  OK(hipModuleLoad(&gm,path.c_str())); OK(hipModuleGetFunction(&gf,gm,kname.c_str()));
  uint8_t* dw; uint16_t* dx; void* dy; int32_t *dt,*db;
  size_t ysz=m*total*(half?2:4);
  OK(hipMalloc(&dw,w.size())); OK(hipMalloc(&dx,x.size()*2)); OK(hipMalloc(&dy,ysz)); OK(hipMalloc(&dt,tiles.size()*4)); OK(hipMalloc(&db,bounds.size()*4));
  OK(hipMemcpy(dw,w.data(),w.size(),hipMemcpyHostToDevice)); OK(hipMemcpy(dx,x.data(),x.size()*2,hipMemcpyHostToDevice));
  OK(hipMemcpy(dt,tiles.data(),tiles.size()*4,hipMemcpyHostToDevice)); OK(hipMemcpy(db,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));
  struct GArgs { uint8_t* a; uint16_t* b; void* y; int32_t* tiles; int32_t* bounds; int32_t m,n,k; } ga{dw,dx,dy,dt,db,(int32_t)m,(int32_t)total,(int32_t)k};
  size_t gsz=sizeof ga; void* cfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,&ga,HIP_LAUNCH_PARAM_BUFFER_SIZE,&gsz,HIP_LAUNCH_PARAM_END};
  unsigned gx=(m+255)/256, gy=tiles.size();
  for(int w=0;w<10;++w) OK(hipModuleLaunchKernel(gf,gx,gy,1,256,1,1,0,nullptr,nullptr,cfg));
  OK(hipDeviceSynchronize());
  hipEvent_t e0,e1; OK(hipEventCreate(&e0)); OK(hipEventCreate(&e1));
  OK(hipEventRecord(e0));
  for(int r=0;r<reps;++r) OK(hipModuleLaunchKernel(gf,gx,gy,1,256,1,1,0,nullptr,nullptr,cfg));
  OK(hipEventRecord(e1)); OK(hipDeviceSynchronize());
  float ms=0; OK(hipEventElapsedTime(&ms,e0,e1)); ms/=reps;
  double tf=2.0*double(m)*double(total)*double(k)/(ms*1e9);
  std::printf("%s%s moe E=%zu rows=%zu m=%zu total=%zu k=%zu grid=%ux%u ms=%.3f TF=%.2f\n", kind, suffix, E, rows, m, total, k, unsigned(gx), unsigned(gy), ms, tf);
  OK(hipFree(dw)); OK(hipFree(dx)); OK(hipFree(dy)); OK(hipFree(dt)); OK(hipFree(db));
  OK(hipModuleUnload(gm));
  return 0;
}

int main(int argc, char** argv){
  if(argc<3){ std::fprintf(stderr,"usage: %s MODDIR verify|bench ...\n",argv[0]); return 2; }
  std::string cmd=argv[2];
  if(cmd=="verify"){
    if(run_verify(argv[1],"q4","",144)) return 1;
    if(run_verify(argv[1],"q5","",176)) return 1;
    if(run_verify(argv[1],"q6","",210)) return 1;
    if(run_verify(argv[1],"q4","_h",144)) return 1;
    if(run_verify(argv[1],"q5","_h",176)) return 1;
    std::printf("fails=%d\n",fails); return fails?1:0;
  }
  if(cmd=="bench"){
    size_t E = argc>3? std::strtoull(argv[3],nullptr,10):256;
    size_t rows=argc>4? std::strtoull(argv[4],nullptr,10):128;
    size_t m=argc>5? std::strtoull(argv[5],nullptr,10):512;
    size_t k=argc>6? std::strtoull(argv[6],nullptr,10):2048;
    int reps=argc>7? std::atoi(argv[7]):50;
    if(run_bench(argv[1],"q4","",144,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q4","_h",144,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q5","",176,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q5","_h",176,E,rows,m,k,reps)) return 1;
    if(run_bench(argv[1],"q6","",210,E,rows,m,k,reps)) return 1;
    return 0;
  }
  return 2;
}
