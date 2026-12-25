// bconv_tc.cuh on the host: conversions through a byte-exact mma.m16n8k32 (PTX ISA fragment layout) against exact integer
// arithmetic, the exact jobs' u against the source-order double estimate, and rows outside the jobs untouched.
#define PC_HOST_EMU
#include "shim.h"
#include "k/args.cuh"
#include "mma.h"
#include "k/bconv.cuh"
#include "k/bconv_line.cuh"
#include "k/bconv_quick.cuh"
#include "tc05.h"
#include "k/bconv_tc05.cuh"
#include <sys/mman.h>
#include "host.h"
using namespace pc;using MM=Barrett64<W>;
struct Case{int ns,nt,exact,pre,y;}; // a launch: its jobs share max_tgt and the grid's y
int main(){long bad=0,quicks=0,asked=0,loops=0,t5s=0,lines=0;const long NN=pc::N;
 std::vector<std::vector<Case>> L={{{1,4,0,0,1}},{{6,13,0,0,1}},{{8,13,0,1,2}},{{9,26,0,0,1}},{{13,26,0,1,1},{11,23,0,0,1}},{{10,51,0,0,2}},{{12,48,0,0,6}},{{16,31,0,0,1},{16,17,1,0,1}},
  {{1,26,1,0,1}},{{4,30,1,1,2}},{{7,13,1,0,1}},{{8,13,1,0,1},{8,9,0,0,1}},{{13,30,1,0,1}},{{15,48,1,0,2},{15,37,1,1,2}},{{14,22,2,0,1},{13,22,2,1,1}},{{13,23,1,1,1},{13,23,1,1,1}},{{13,24,0,1,1},{10,25,0,1,1}},{{13,3,1,1,1},{13,3,1,1,1}},{{6,5,1,1,1}},{{11,13,0,1,1}},{{13,47,0,1,2}},{{13,28,1,1,1},{13,28,1,1,1}},{{15,27,1,1,1},{15,27,1,1,1}},{{6,4,1,1,1},{6,4,1,1,1}},{{5,6,1,1,1}},{{3,6,1,1,1}},{{13,14,0,1,1},{1,26,0,1,1}},{{8,9,2,1,1},{9,7,1,1,1}},{{13,8,1,1,1},{13,8,1,1,1},{13,8,1,1,1},{12,30,1,1,1},{16,5,0,1,1}}};
 for(int bits:{25,28,30}) for(auto&jobs:L){ // primes = 1 mod 2^17: the lowest and the highest of a width
  std::vector<u64> P;std::vector<PrimeConst> pr;for(int i=0;i<16+51;++i)P.push_back(bits==25?(i<20?below(25,i):below(27,i-20)):below(bits,i));for(u64 p:P)pr.push_back(pcst(p));
  bool quick=true;for(auto&c:jobs)quick&=c.pre&&c.ns+(c.exact!=0)<=16;  // consecutive source rows where bconv_quick.cuh is to run
  std::vector<W> pool;std::vector<BconvJob> J;uint32_t so=0,d0=1;int mt=0;
  auto al=[&]{if(pool.size()&1)pool.push_back(0);};
  for(auto&c:jobs){BconvJob j{};j.src_off=so;j.dst_off=d0;j.nsrc=c.ns;j.ntgt=c.nt;j.pool_off=pool.size();j.exact=c.exact;j.prescaled=c.pre;j.split=1;J.push_back(j);so+=c.ns;d0+=c.nt+1;mt=std::max(mt,c.nt);
   u64 n=c.ns;for(int i=0;i<c.ns;++i)pool.push_back(quick?i:c.ns-1-i);for(int i=0;i<c.ns;++i)pool.push_back(i);
   for(int i=0;i<c.ns;++i){u64 h=1;for(int k=0;k<c.ns;++k)if(k!=i)h=h*(P[k]%P[i])%P[i];pool.push_back(pw(h,P[i]-2,P[i]));}
   for(int t=0;t<c.nt;++t)pool.push_back(c.nt-1-t);for(int t=0;t<c.nt;++t)pool.push_back(16+t);
   for(int i=0;i<c.ns;++i)for(int t=0;t<c.nt;++t){u64 q=P[16+t],h=1;for(int k=0;k<c.ns;++k)if(k!=i)h=h*(P[k]%q)%q;pool.push_back(h);}
   if(c.exact){al();for(int i=0;i<c.ns;++i){double r=1.0/(double)P[i];W w[2];memcpy(w,&r,8);pool.push_back(w[0]);pool.push_back(w[1]);}
    for(int t=0;t<c.nt;++t){u64 q=P[16+t],h=1;for(int k=0;k<c.ns;++k)h=h*(P[k]%q)%q;pool.push_back(h);}al();
    for(int i=0;i<c.ns;++i){u64 r=(1ull<<59)/P[i];pool.push_back((W)r);pool.push_back((W)(r>>32));}}al();}
  // each job's table (bconv_table.cuh) behind the pool, its place in split
  for(size_t z=0;z<J.size();++z){auto&c=jobs[z];if(c.ns+(c.exact!=0)>16)continue;while(pool.size()&3)pool.push_back(0);const size_t at=pool.size();pool.resize(at+bconv::table_words(c.nt),0xDEADBEEF);
   bconv::make_table(pool.data()+J[z].pool_off,c.ns,c.nt,c.exact!=0,c.pre!=0,P.data(),pool.data()+at);J[z].split=1|(uint32_t)(at/4)<<1;}
  auto mem=[&](size_t w){return (W*)aligned_alloc(64,(w*4+63)/64*64);};W*pl=mem(pool.size());memcpy(pl,pool.data(),pool.size()*4);
  W*src=mem(so*NN),*dst=mem(d0*NN);std::vector<W> want(d0*NN,0xDEADBEEF);std::fill(dst,dst+d0*NN,0xDEADBEEF);long near_=0;
  for(size_t z=0;z<J.size();++z){auto&c=jobs[z];auto&j=J[z];const W*Q=pl+j.pool_off,*pre=Q+2*c.ns,*M=Q+3*c.ns+2*c.nt;
   for(long x=0;x<NN;++x){std::vector<u64> y(c.ns);
    for(int i=0;i<c.ns;++i){u64 b=P[i];y[i]=x%7==0?b-1:x%7==1?(i?0:(b+(x%2?1:-1))/2):x%7==2?rnd()%256:rnd()%b; if(x%7==3&&rnd()%2)y[i]=b-1;
     u64 xi=c.pre?y[i]:(u128)y[i]*pw(pre[i],b-2,b)%b;src[(j.src_off+Q[i])*NN+x]=xi;}
    double v=0;for(int i=0;i<c.ns;++i)v=std::fma((double)y[i],1.0/(double)P[i],v);u64 u=c.exact==2?bconv::centre_u(c.ns,x):c.exact?(u64)floor(v+0.5):0;double fr=v+0.5-floor(v+0.5);near_+=c.exact==1&&std::min(fr,1-fr)<c.ns*0x1p-27;
    for(int t=0;t<c.nt;++t){u64 q=P[16+t],B=1;for(int k=0;k<c.ns;++k)B=B*(P[k]%q)%q;u128 s=0;for(int i=0;i<c.ns;++i)s+=(u128)y[i]*M[i*c.nt+t];s+=(u128)u*(q-B);want[(j.dst_off+c.nt-1-t)*NN+x]=(W)(s%q);}}}
  mmas=maxc=0;dim3 g{(unsigned)(NN/256),(unsigned)std::max(jobs[0].y,(mt+31)/32),(unsigned)J.size()};
  run(g,256,[&]{bconv::bconv_tc_kernel<MM,1>(src,dst,J.data(),pl,pr.data());});
  long e=0;for(size_t i=0;i<want.size();++i)e+=dst[i]!=want[i];
  // the one-wave kernel (bconv_tcl.cuh), at most 16 sources with u: two block counts along the coefficients; the sources closed until the block waits
  bool fit=true;for(auto&c:jobs)fit&=c.ns+(c.exact!=0)<=16;
  if(fit)for(unsigned gx:{(unsigned)bconv::tcl_blocks((long)g.y*g.z,16),37u}){std::fill(dst,dst+d0*NN,0xDEADBEEF);const size_t sb=(so*NN*4+4095)&~(size_t)4095;
   W*cs=(W*)mmap(0,sb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);memcpy(cs,src,so*NN*4);
   on_block=[&]{mprotect(cs,sb,PROT_NONE);};on_wait=[&]{mprotect(cs,sb,PROT_READ);};warr_=0;
   run({gx,g.y,g.z},256,[&]{bconv::bconv_tcl_kernel<MM>(cs,dst,J.data(),pl,pr.data());});on_block=on_wait=nullptr;munmap(cs,sb);
   long e1=0;for(size_t i=0;i<want.size();++i)e1+=dst[i]!=want[i];if(e1)printf("one wave, %u blocks: %ld wrong\n",gx,e1);bad+=e1;loops+=!e1;}
  // the short launches' kernel (bconv_line.cuh): whole lines, tables from the pool, both
  if(fit)for(int v=1;v<4;++v)for(unsigned gx:{256u,37u}){const unsigned gy=g.y+(gx==37);std::fill(dst,dst+d0*NN,0xDEADBEEF);const size_t sb=(so*NN*4+4095)&~(size_t)4095;
   W*cs=(W*)mmap(0,sb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);memcpy(cs,src,so*NN*4);
   on_block=[&]{mprotect(cs,sb,PROT_NONE);memset(bconv::frag,0xAB,sizeof bconv::frag);memset(bconv::sk,0xAB,sizeof bconv::sk);memset(bconv::ssrc,0xAB,sizeof bconv::ssrc);memset(bconv::sh_rc,0xAB,sizeof bconv::sh_rc);};on_wait=[&]{mprotect(cs,sb,PROT_READ);};warr_=0;
   run({gx,gy,g.z},256,[&]{if(v==1)bconv::bconv_line_kernel<MM,true,false>(cs,dst,J.data(),pl,pr.data());else if(v==2)bconv::bconv_line_kernel<MM,false,true>(cs,dst,J.data(),pl,pr.data());else bconv::bconv_line_kernel<MM,true,true>(cs,dst,J.data(),pl,pr.data());});on_block=on_wait=nullptr;munmap(cs,sb);
   long e1=0;for(size_t i=0;i<want.size();++i)e1+=dst[i]!=want[i];if(e1)printf("short launch, variant %d, %u x %u blocks: %ld wrong\n",v,gx,gy,e1);bad+=e1;lines+=!e1;}
  // the loads in one round (bconv_quick.cuh): u and the last quotient in integers and in doubles
  if(quick)for(int v=0;v<4;++v)for(unsigned gx:{256u,37u,148u,188u}){++asked;const unsigned gy=g.y+(gx==37);bconv::QuickJobs q{};q.fill=gx==148||gx==188;
   for(size_t z=0;z<J.size();++z){q.jobs[z]=J[z];q.jobs[z].src_off+=pl[J[z].pool_off];q.jobs[z].prescaled=J[z].exact?pl[4*(J[z].split>>1)+bconv::TAB_SHIFT]:0;q.per[z]=(((int)J[z].ntgt+gy-1)/gy+3)&~3;}
   std::fill(dst,dst+d0*NN,0xDEADBEEF);const size_t sb=(so*NN*4+4095)&~(size_t)4095;W*cs=(W*)mmap(0,sb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);memcpy(cs,src,so*NN*4);
   on_block=[&]{mprotect(cs,sb,PROT_NONE);memset(bconv::frag,0xAB,sizeof bconv::frag);memset(bconv::sk,0xAB,sizeof bconv::sk);memset(bconv::sh_u,0xAB,sizeof bconv::sh_u);memset(bconv::sh_fr,0xAB,sizeof bconv::sh_fr);memset(bconv::sh_rb,0xAB,sizeof bconv::sh_rb);};on_wait=[&]{mprotect(cs,sb,PROT_READ);};warr_=0;
   run({gx,gy,g.z},256,[&]{if(v==0)bconv::bconv_quick_kernel<0>(cs,dst,pl,q);else if(v==1)bconv::bconv_quick_kernel<1>(cs,dst,pl,q);else if(v==2)bconv::bconv_quick_kernel<2>(cs,dst,pl,q);else bconv::bconv_quick_kernel<3>(cs,dst,pl,q);});on_block=on_wait=nullptr;munmap(cs,sb);
   long e1=0;for(size_t i=0;i<want.size();++i)e1+=dst[i]!=want[i];if(e1)printf("one round of loads, variant %d, %u x %u blocks: %ld wrong\n",v,gx,gy,e1);bad+=e1;quicks+=!e1;}
  // the tcgen05 kernel (bconv_tc05.cuh): blocks of at most 16, 32, 64 targets, whole launches in one wave and in short ones
  if(fit)for(int most:{16,32,64})for(int sms:{148,3}){bconv::T5Grid t=bconv::t5_grid(mt,J.size(),most,sms);std::fill(dst,dst+d0*NN,0xDEADBEEF);const size_t sb=(so*NN*4+4095)&~(size_t)4095;
   W*cs=(W*)mmap(0,sb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);memcpy(cs,src,so*NN*4);
   on_block=[&]{mprotect(cs,sb,PROT_NONE);t5::reset();};on_wait=[&]{mprotect(cs,sb,PROT_READ);};warr_=0;
   run({(unsigned)t.x,(unsigned)t.y,(unsigned)J.size()},128,[&]{bconv::bconv_tc05_kernel(cs,dst,J.data(),pl,pr.data());});t5::reset();on_block=on_wait=nullptr;munmap(cs,sb);
   long e1=t5::faults;for(size_t i=0;i<want.size();++i)e1+=dst[i]!=want[i];if(e1)printf("tcgen05, most %d, grid %d x %d: %ld wrong, %ld faults\n",most,t.x,t.y,e1,t5::faults);t5::faults=0;bad+=e1;t5s+=!e1;}
  printf("primes 2^%d, jobs",bits);for(auto&c:jobs)printf(" %d->%d%s%s",c.ns,c.nt,c.exact==1?" exact":c.exact?" centred":"",c.pre?" prescaled":"");printf(", y %u: %ld wrong of %zu, %ld near a half, %ld mma, largest sum %ld\n",g.y,e,want.size(),near_,mmas/32,maxc);bad+=e;free(src);free(dst);free(pl);}
 printf("one round of loads right: %ld of %ld, computed by the estimate itself %ld lanes, short-launch runs right: %ld, one-wave runs right: %ld, tcgen05 runs right: %ld, their largest sum %d\nbad %ld\n",quicks,asked,bconv::near_n,lines,loops,t5s,t5::most,bad);return bad!=0;}
