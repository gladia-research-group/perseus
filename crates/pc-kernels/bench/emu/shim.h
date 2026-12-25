#pragma once
typedef void* cudaStream_t; enum{cudaSuccess,cudaDevAttrComputeCapabilityMajor,cudaDevAttrComputeCapabilityMinor}; inline int cudaGetDevice(int*){return 1;} inline int cudaDeviceGetAttribute(int*,int,int){return 1;} inline unsigned __brev(unsigned x){unsigned r=0;for(int i=0;i<32;++i)r|=((x>>i)&1u)<<(31-i);return r;}
// host stand-in for the CUDA dialect: a block's threads are fibers that yield at every barrier, run round robin
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <functional>
#include <vector>
#include <ucontext.h>
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__ __restrict
#define __constant__ static
struct uint2{uint32_t x,y;}; struct uint4{uint32_t x,y,z,w;}; struct double2{double x,y;}; struct dim3{unsigned x=1,y=1,z=1;}; struct ulonglong2{unsigned long long x,y;};
struct int2{int x,y;}; struct int4{int x,y,z,w;}; struct uchar4{unsigned char x,y,z,w;}; struct float2{float x,y;}; struct float4{float x,y,z,w;}; struct ushort4{unsigned short x,y,z,w;};
inline uint2 make_uint2(uint32_t a,uint32_t b){return {a,b};} inline uint4 make_uint4(uint32_t a,uint32_t b,uint32_t c,uint32_t d){return {a,b,c,d};}
inline double2 make_double2(double a,double b){return {a,b};} inline ulonglong2 make_ulonglong2(unsigned long long a,unsigned long long b){return {a,b};}
inline dim3 threadIdx,blockIdx,gridDim,blockDim;
using std::min; using std::max;
inline uint32_t __umulhi(uint32_t a,uint32_t b){return (uint64_t)a*b>>32;} inline uint64_t __umul64hi(uint64_t a,uint64_t b){return (unsigned __int128)a*b>>64;}
template<class T> T __ldg(const T* p){ if((uintptr_t)p%alignof(T)||(uintptr_t)p%sizeof(T)){printf("misaligned load\n");exit(2);} return *p;}
template<class T> T __ldcs(const T* p){return __ldg(p);} inline uint32_t __funnelshift_r(uint32_t l,uint32_t h,uint32_t s){s&=31;return s?l>>s|h<<(32-s):l;}
inline int __clz(int x){return __builtin_clz((unsigned)x);} inline double __fma_rn(double a,double b,double c){return std::fma(a,b,c);} inline double __dadd_rn(double a,double b){return a+b;}
inline double __hiloint2double(int h,int l){uint64_t u=(uint64_t)(uint32_t)h<<32|(uint32_t)l;double d;memcpy(&d,&u,8);return d;} inline int __double2loint(double d){uint64_t u;memcpy(&u,&d,8);return (int)(uint32_t)u;}
template<class T> T __shfl_sync(unsigned,T v,int l,int=32); template<class T> T __shfl_xor_sync(unsigned,T v,int d,int=32); inline uint32_t __funnelshift_l(uint32_t l,uint32_t h,uint32_t s){s&=31;return s?h<<s|l>>(32-s):h;}
inline uint32_t __float_as_uint(float f){uint32_t u;memcpy(&u,&f,4);return u;} inline float __uint_as_float(uint32_t u){float f;memcpy(&f,&u,4);return f;}
inline float __fmaf_rn(float a,float b,float c){return std::fmaf(a,b,c);} inline double __dmul_rn(double a,double b){volatile double x=a*b;return x;} inline long long __double2ll_rn(double x){return llrint(x);}
inline unsigned long long atomicAdd(unsigned long long*p,unsigned long long v){unsigned long long o=*p;*p+=v;return o;} inline int atomicAdd(int*p,int v){int o=*p;*p+=v;return o;} inline uint32_t atomicAdd(uint32_t*p,uint32_t v){uint32_t o=*p;*p+=v;return o;} inline uint32_t atomicMin(uint32_t*p,uint32_t v){uint32_t o=*p;if(v<o)*p=v;return o;} inline uint32_t atomicMax(uint32_t*p,uint32_t v){uint32_t o=*p;if(v>o)*p=v;return o;}
using std::fmaxf; 
struct Fib{ucontext_t c;bool done;std::vector<char> st;}; inline Fib F[8192]; inline long syncs; inline ucontext_t M_; inline int cur; inline std::function<void()> body_;
inline void yield_(){swapcontext(&F[cur].c,&M_);} inline long arr_,gen_; inline void __syncthreads(){long g=gen_; if(++arr_==(long)blockDim.x){arr_=0;++gen_;} while(gen_==g)yield_();}
inline long wsa_[256],wsg_[256]; inline uint64_t wsv_[8192]; inline void warpbar_(){int w=threadIdx.x/32;long g=wsg_[w];if(++wsa_[w]==32){wsa_[w]=0;++wsg_[w];}while(wsg_[w]==g)yield_();}
#ifndef PC_HOST_LANES
inline void __syncwarp(){yield_();}
#else  // warp barriers that wait for their partners
inline void __syncwarp(){warpbar_();}
#endif
// every lane takes lane l's word, as the card does: a value the lanes do not share must not go through it (blocks of less than a warp: no partners, own word)
template<class T> T __shfl_sync(unsigned,T v,int l,int wd){static_assert(sizeof(T)<=8);if(blockDim.x%32)return v;int t=threadIdx.x;memcpy(&wsv_[t],&v,sizeof(T));warpbar_();T r;memcpy(&r,&wsv_[(t&~(wd-1))+(l&(wd-1))],sizeof(T));warpbar_();return r;}
// lane l takes lane l ^ d's word; every lane of the warp takes part
template<class T> T __shfl_xor_sync(unsigned,T v,int d,int){static_assert(sizeof(T)<=8);int t=threadIdx.x;memcpy(&wsv_[t],&v,sizeof(T));warpbar_();T r;memcpy(&r,&wsv_[t^d],sizeof(T));warpbar_();return r;}
inline void tramp_(){body_();F[cur].done=true;swapcontext(&F[cur].c,&M_);}
// dependent launches (deps.cpp): griddepcontrol.wait as a barrier of the block's threads, whose last one calls on_wait
inline std::function<void()> on_block,on_wait; inline long warr_,wgen_,trigs_; inline void emu_trigger(){++trigs_;}
inline void emu_wait(){ if(!on_wait)return; long g=wgen_; if(++warr_==(long)blockDim.x){warr_=0;++wgen_;on_wait();} while(wgen_==g)yield_();}
inline void run(dim3 g,int nthr,std::function<void()> f){ gridDim=g;blockDim.x=nthr;body_=f; for(unsigned z=0;z<g.z;++z)for(unsigned y=0;y<g.y;++y)for(unsigned x=0;x<g.x;++x){blockIdx.x=x;blockIdx.y=y;blockIdx.z=z;if(on_block)on_block();
 for(int t=0;t<nthr;++t){F[t].st.resize(65536);F[t].done=false;getcontext(&F[t].c);F[t].c.uc_stack.ss_sp=F[t].st.data();F[t].c.uc_stack.ss_size=65536;F[t].c.uc_link=&M_;makecontext(&F[t].c,tramp_,0);}
 for(bool any=true;any;){any=false;for(int k=0;k<nthr;++k){int t=nthr-1-k; if(!F[t].done){cur=t;threadIdx.x=t;swapcontext(&M_,&F[t].c);any=true;}}}}}
// all blocks of a cluster at once; a block barrier is a round too, so a missing cluster barrier shows when the order of blocks is reversed
inline void run_cluster(int cs,int nthr,int rev,std::function<void()> f){ gridDim={(unsigned)cs,1,1};blockDim.x=nthr;body_=f;int T=cs*nthr;
 for(int t=0;t<T;++t){F[t].st.resize(65536);F[t].done=false;getcontext(&F[t].c);F[t].c.uc_stack.ss_sp=F[t].st.data();F[t].c.uc_stack.ss_size=65536;F[t].c.uc_link=&M_;makecontext(&F[t].c,tramp_,0);}
 for(bool any=true;any;){any=false;for(int k=0;k<T;++k){int t=rev?T-1-k:k;if(!F[t].done){cur=t;blockIdx={(unsigned)(t/nthr),0,0};threadIdx.x=t%nthr;swapcontext(&M_,&F[t].c);any=true;}}}}
