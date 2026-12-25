#pragma once
// sm_100a's tcgen05 as bconv_tc05.cuh uses it, from the PTX ISA 9.5 tables: matrix descriptors (49), instruction descriptor (51), tensor
// memory of 128 lanes, 32 lanes a warp. A product runs only when its completion is waited for, on what shared memory holds by then, and
// a product, a read or a sum of columns that were not granted, not finished or of an unknown shape counts as a fault. Not modelled: time,
// fences between proxies (a missing one is not seen), the card's own reading of the descriptors.
namespace t5 {
static uint32_t TM[128][512]; static bool full[128][512]; static int cols_=0,base_=0; static long faults=0; static int most=0;
struct Mma{uint32_t d;uint64_t a,b;uint32_t i,add;}; static std::vector<Mma> q_; static std::vector<std::vector<Mma>> done_; static uint32_t phase_=0; static long polls_=0; static bool inited=false;
static const char* win[4]; // shared variables: slot k at address k * 65536
static uint32_t saddr(const void*p){for(uint32_t k=0;k<4;++k){if(!win[k])win[k]=(const char*)p;if(win[k]==p)return k<<16;}++faults;return 0;}
static void reset(){if(cols_||q_.size()||done_.size())++faults;q_.clear();done_.clear();phase_=0;polls_=0;inited=false;memset(full,0,sizeof full);}
static void bar_init(uint32_t){inited=true;}
static void smem_fence(){} static void after_sync(){} static void before_sync(){} static void ld_wait(){__syncwarp();}
static void run_(const Mma&m){int N=(m.i>>17&63)*8,Mm=(m.i>>24&31)*16; if((m.i&0x7F)!=(2u<<4)||(m.i>>7&63)||(m.i>>13&15)||(m.i>>29)||Mm!=128||(N>32?N%16:N%8)||!N)++faults;
 auto at=[&](uint64_t D,int r,int k)->uint32_t{if((D>>46&7)!=1||(D>>49)||(D>>15&1)||(D>>31&1))++faults;uint32_t x=(uint32_t)(D&0x7FFF)<<4,lead=(uint32_t)(D>>16&0x7FFF)<<4,st=(uint32_t)(D>>32&0x3FFF)<<4;x+=k/16*lead+r/8*st+r%8*16+k%16;return (unsigned char)win[x>>16][x&0xFFFF];};
 int c0=m.d&0xFFFF;if((m.d>>16)||c0<base_||c0+N>base_+cols_)++faults;
 static unsigned char A[128][32],B[256][32];for(int r=0;r<128;++r)for(int k=0;k<32;++k)A[r][k]=at(m.a,r,k);for(int n=0;n<N;++n)for(int k=0;k<32;++k)B[n][k]=at(m.b,n,k);
 for(int r=0;r<128;++r)for(int n=0;n<N;++n){int s=0;for(int k=0;k<32;++k)s+=A[r][k]*B[n][k];if(m.add&&!full[r][c0+n])++faults;TM[r][c0+n]=(m.add?TM[r][c0+n]:0)+s;full[r][c0+n]=true;if((int)TM[r][c0+n]>most)most=TM[r][c0+n];}}
static void mma(uint32_t d,uint64_t a,uint64_t b,uint32_t i,uint32_t add){int n=(i>>17&63)*8;for(int r=0;r<128;++r)for(int c=0;c<n&&!add;++c)full[r][(d&511)+c]=false;q_.push_back({d,a,b,i,add});}
static void commit(uint32_t){if(!inited)++faults;done_.push_back(q_);q_.clear();}
static void bar_wait(uint32_t,uint32_t parity){while((phase_&1)==parity){if(done_.size()&&++polls_>300){for(auto&m:done_[0])run_(m);done_.erase(done_.begin());++phase_;polls_=0;}else yield_();}}
static void ld16(uint32_t(&r)[16],uint32_t t){int l=t>>16,c=t&0xFFFF,w=threadIdx.x/32%4;if(l!=32*w||c<base_||c+16>base_+cols_){++faults;return;}l+=threadIdx.x%32;for(int i=0;i<16;++i){if(!full[l][c+i])++faults;r[i]=TM[l][c+i];}}
template<int OFF> static uint32_t gld(uint64_t p){return *(const uint32_t*)(p+OFF);} template<int OFF> static void gst(uint64_t p,uint32_t v){*(uint32_t*)(p+OFF)=v;}
static void alloc(uint32_t dst,uint32_t n){if(threadIdx.x)return;if(cols_||(n&(n-1))||n<32||n>512)++faults;cols_=n;base_=512-n;*(uint32_t*)win[dst>>16]=base_;}
static void dealloc(uint32_t t,uint32_t n){if(threadIdx.x)return;if((int)t!=base_||(int)n!=cols_)++faults;cols_=0;}
}
