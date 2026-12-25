// ksmid.cu's column part on the host: every form of colp.cuh and the library's column passes, all arrays between unreadable pages (an
// access outside one, or through a table NttArgs lacks, ends the run); the whole passes' words against exact integer arithmetic and
// against the library's. cols null: the inverse without its N^-1 tables, which must end in a segmentation fault.
#define PC_HOST_EMU
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "host.h"
#include "colp.cuh"
#include <sys/mman.h>
using namespace pc;using namespace pc::ntt;const long NN=65536;
template<class T> T* gal(const std::vector<T>&v){size_t b=v.size()*sizeof(T),pg=4096,r=(b+pg-1)/pg*pg;char*m=(char*)mmap(0,r+2*pg,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);mprotect(m+pg,r,PROT_READ|PROT_WRITE);T*q=(T*)(m+pg+r-b);memcpy(q,v.data(),b);return q;}
static void cols(W*y,const Tab&T,u64 p){for(uint32_t m=1,t=NN/2;m<256;m*=2,t/=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=(u64)y[j+t]*T.f[m+i]%p;y[j]=(u+v)%p;y[j+t]=(u+p-v)%p;}}
static void icols(W*y,const Tab&T,u64 p){for(uint32_t m=128,t=256;m;m/=2,t*=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=y[j+t];y[j]=(u+v)%p;y[j+t]=(u+p-v)%p*T.i[m+i]%p;}for(long k=0;k<NN;++k)y[k]=y[k]*T.ninv%p;}
int main(int argc,char**argv){const bool nul=argc>1;long bad=0;constexpr int R=3;
 std::vector<u64> P;std::vector<Tab> T;std::vector<PrimeConst> pr;std::vector<W> fw,fws,iw,iws,ni,nis,x(R*NN);std::vector<int> rp;std::vector<uint32_t> ro;
 auto app=[](std::vector<W>&a,const std::vector<W>&b){a.insert(a.end(),b.begin(),b.end());};
 for(int i=0;i<R;++i){u64 p=below(28,i);P.push_back(p);T.push_back(tab(p,16));pr.push_back(pcst(p));app(fw,T[i].f);app(fws,T[i].fs);app(iw,T[i].i);app(iws,T[i].is);ni.push_back(T[i].ninv);nis.push_back((T[i].ninv<<32)/p);rp.push_back(i);ro.push_back(i);for(long k=0;k<NN;++k)x[i*NN+k]=k%7?rnd()%p:p-1;}
 W*b=gal(x);NttArgs f=cp_args(b,gal(ro),gal(rp),gal(fw),gal(fws),gal(iw),gal(iws),nul?nullptr:gal(ni),nul?nullptr:gal(nis),gal(pr),R);
 std::vector<W> want[2]={x,x},lib[2];for(int r=0;r<R;++r)cols(&want[0][r*NN],T[r],P[r]),icols(&want[1][r*NN],T[r],P[r]);
 auto go=[&](const char*n,int inv,int cb,bool whole,void(*k)(NttArgs)){memcpy(b,x.data(),x.size()*4);run(dim3{256u/cb,R,1},16*cb,[&]{k(f);});long e=0,d=0;
  if(whole){if(lib[inv].empty())lib[inv].assign(b,b+x.size());for(size_t i=0;i<x.size();++i)e+=b[i]%P[i/NN]!=want[inv][i],d+=b[i]!=lib[inv][i];}
  printf("%s, %s, %d columns: %ld wrong\n",inv?"inverse":"forward",n,cb,e+d);fflush(stdout);bad+=e+d;};
 go("library",0,16,true,ntt_fwd_cols_d<2>);go("library",1,16,true,ntt_inv_cols_d<2>);
#define ONE(F,CB) go(#F,0,CB,(F)==CP_ALL,colp<false,F,CB>);go(#F,1,CB,(F)==CP_ALL,colp<true,F,CB>)
 ONE(CP_ALL,16);ONE(CP_ALL,8);ONE(CP_ALL,4);ONE(CP_ALL,32);
 ONE(0,16);ONE(CP_LD,16);ONE(CP_ST,16);ONE(CP_LD|CP_ST,16);ONE(CP_LD|CP_ST|CP_TR,16);ONE(CP_LD|CP_ST|CP_TR|CP_TW,16);ONE(CP_TR,16);ONE(CP_AR,16);ONE(CP_AR|CP_TR|CP_TW,16);
 printf("bad %ld: %s\n",bad,bad?"words wrong":"0 wrong");return bad!=0;}
