#pragma once
// what the key-switch dots (ks.cuh) call: a regenerated `a` as a function of seed, digit and slot, bulk copies as memcpy
inline char* emu_smem;
#include "k/args.cuh"
#include "k/ntt.cuh"
namespace pc { namespace chacha {
static uint32_t word(uint32_t s,uint32_t slot,uint32_t d,uint32_t p){uint64_t x=(uint64_t)slot*0x9E3779B97F4A7C15ull^((uint64_t)s<<32|d)*0xD6E8FEB86659FD93ull;x^=x>>29;x*=0xBF58476D1CE4E5B9ull;x^=x>>32;return (uint32_t)(x%p);}
}}
#include "k/chacha.cuh"
namespace pc { namespace emu {
static void regen4q(const uint32_t*s,uint32_t lane,uint32_t b0,uint32_t d,uint32_t p,uint32_t,uint32_t,uint32_t jsel,uint32_t*o){uint32_t j=(jsel>>(2*(lane&3)))&3;for(int w=0;w<4;++w)o[w]=chacha::word(s[0],b0*16+4*j+w,d,p);}
static void regen_block16(const uint32_t*k,uint32_t b0,uint32_t d,uint32_t p,uint32_t,uint32_t,uint32_t*v){for(int i=0;i<16;++i)v[i]=chacha::word(k[0],b0*16+i,d,p);}
template<class W,class MM> void regen_slots4(const uint32_t*s,uint32_t,uint32_t b,uint32_t d,const PrimeConst&c,uint32_t,W*o){for(int w=0;w<4;++w)o[w]=chacha::word(s[0],b+w,d,(uint32_t)c.p);}
struct Mb{long left;int phase;}; static Mb mbs[12];
}
namespace bulk {
static void mb_init(uint32_t m){emu::mbs[m/8]={0,0};}
static void mb_expect(uint32_t m,uint32_t n){emu::mbs[m/8].left+=n;}
static void mb_wait(uint32_t m,uint32_t parity){while((uint32_t)(emu::mbs[m/8].phase&1)==parity)yield_();}
static void bulk_n(uint32_t dst,const void*src,uint32_t n,uint32_t m){if((uintptr_t)src%16||dst%16||n%16){printf("misaligned bulk copy\n");exit(2);}memcpy(emu_smem+dst,src,n);emu::Mb&b=emu::mbs[m/8];b.left-=n;if(!b.left)++b.phase;}
}}
static char run_smem[1 << 20];  // ksrun.cuh, checked in ks.cpp, only compiles here
static size_t __cvta_generic_to_shared(const void* p) { return (const char*)p - run_smem; }
#include "k/ks.cuh"
