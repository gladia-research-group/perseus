#pragma once
// lanes of a warp meet: each leaves its operand, waits for the 32nd, reads
struct Meet{uint64_t v[2][32][10];long n=0;}; static Meet meet_[16];
static uint64_t (*warp_all(const uint64_t*x,int k))[10]{int w=threadIdx.x/32,l=threadIdx.x%32;Meet&M=meet_[w];long g=M.n/32;for(int i=0;i<k;++i)M.v[g&1][l][i]=x[i];++M.n;while(M.n/32==g)yield_();return M.v[g&1];}
static unsigned long long warp_xor(unsigned,unsigned long long x,int d){int l=threadIdx.x%32;uint64_t y=x;return warp_all(&y,1)[l^d][0];}
static long mmas=0,maxc=0;
static void mma_u8(int (&c)[4],const uint32_t (&a)[4],uint32_t b0,uint32_t b1){
 int l=threadIdx.x%32,g=l/4,t=l%4;uint64_t x[6]={a[0],a[1],a[2],a[3],b0,b1};auto V=warp_all(x,6);++mmas;
 auto A=[&](int r,int k){int q=k%16;return (uint32_t)(V[4*(r%8)+q/4][(k/16)*2+(r/8)]>>(8*(q%4)))&255;};
 auto B=[&](int k,int n){int q=k%16;return (uint32_t)(V[4*n+q/4][4+k/16]>>(8*(q%4)))&255;};
 int s[4]={};for(int i=0;i<4;++i)for(int k=0;k<32;++k)s[i]+=A(g+8*(i/2),k)*B(k,2*t+i%2);
 for(int i=0;i<4;++i){c[i]+=s[i];if(c[i]>maxc)maxc=c[i];}}
static uint32_t bperm(uint32_t a,uint32_t b,uint32_t s){uint64_t x=(uint64_t)b<<32|a;uint32_t r=0;for(int i=0;i<4;++i)r|=(uint32_t)((x>>(8*((s>>(4*i))&7)))&255)<<(8*i);return r;}
