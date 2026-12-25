// ks_mid.cuh on the host: digits left between their two forward passes, the dot, sigma, P c0, the accumulation and the special
// rows' first inverse pass, against exact integer arithmetic; one digit and three, with and without the inverse, in place on c1.
#define PC_HOST_EMU
#include "shim.h"
#include "mma.h"
enum { cudaDevAttrMultiProcessorCount = 100, cudaDevAttrMaxSharedMemoryPerBlockOptin };
#include "keys.h"
#include "k/ks_mid.cuh"
#include "host.h"
using namespace pc;using MM=Barrett64<W>;const long NN=65536;
static void cols(W*y,const Tab&T,u64 p){for(uint32_t m=1,t=NN/2;m<256;m*=2,t/=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=(u64)y[j+t]*T.f[m+i]%p;y[j]=(u+v)%p;y[j+t]=(u+p-v)%p;}}
static void rows(W*y,const Tab&T,u64 p){for(uint32_t m=256,t=128;m<NN;m*=2,t/=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=(u64)y[j+t]*T.f[m+i]%p;y[j]=(u+v)%p;y[j+t]=(u+p-v)%p;}}
static void irows(W*y,const Tab&T,u64 p){for(uint32_t m=NN/2,t=1;m>=256;m/=2,t*=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=y[j+t];y[j]=(u+v)%p;y[j+t]=(u+p-v)%p*T.i[m+i]%p;}}
// ks_cols.cuh's row order: rows four by four
static long at4(long i){return (i>>10<<10)+(i&255)*4+((i>>8)&3);}
static void totile(W*y){std::vector<W> v(y,y+NN);for(long i=0;i<NN;++i)y[at4(i)]=v[i];}
static void untile(W*y){std::vector<W> v(y,y+NN);for(long i=0;i<NN;++i)y[i]=v[at4(i)];}
int main(){long bad=0;constexpr int NQ=4,NP=2,R=NQ+NP;
 for(int bits:{28,30}){std::vector<u64> P;std::vector<Tab> T;std::vector<PrimeConst> pr;std::vector<W> F(R*NN),Fs(R*NN),I(R*NN),Is(R*NN),pm(R),pms(R);
  for(int i=0;i<R;++i){u64 p=below(bits,i);P.push_back(p);T.push_back(tab(p,16));pr.push_back(pcst(p));auto&t=T[i];memcpy(&F[i*NN],t.f.data(),NN*4);memcpy(&Fs[i*NN],t.fs.data(),NN*4);memcpy(&I[i*NN],t.i.data(),NN*4);memcpy(&Is[i*NN],t.is.data(),NN*4);pm[i]=rnd()%p;pms[i]=((u64)pm[i]<<32)/p;}
  for(int nd:{1,2,3})for(int inv:{0,1})for(int acc:{0,4})for(uint32_t k:{1u,5u,131071u})for(int tops:{0,NQ-1})for(int tile:{0,1})for(int bk:{0,1,2,3,4}){if(tops&&(k!=1||!inv))continue;if(bk>1?tile||(bk==4&&nd>2):nd==2)continue; // bk 2, 3, 4: ks_mid_t.cuh, PC_TUNE_KS_MID_T 1, 2, 3
   // k = 1: a product, in place (c1 = out1), no c0
   const int m=k==1?0:k==5?1:2,sh=nd==1?0:1,Kr=R-sh;const int lz=bits==28?2:1; // sh: keys whose special rows follow a lower top
   auto fill=[&](std::vector<W>&v,int n){v.resize(n*(size_t)R*NN);for(size_t i=0;i<v.size();++i){u64 p=P[i/NN%R];v[i]=i%7==0?p-1:rnd()%p;}};
   std::vector<W> c0,c1,mu,o0,o1,kb(nd*(size_t)Kr*NN),ka=kb;fill(c0,2);fill(c1,1);fill(mu,nd);fill(o0,1);fill(o1,1);
   std::vector<uint32_t> rw;for(int r=0;r<R;++r)if(!(sh&&r==NQ-1))rw.push_back(r);
   for(int d=0;d<nd;++d)for(int r=0;r<R;++r){int x=r<NQ?r:r-sh;for(long i=0;i<NN;++i)kb[(d*Kr+x)*NN+i]=rnd()%P[r],ka[(d*Kr+x)*NN+i]=i%5?rnd()%P[r]:P[r]-1;}
   std::vector<int> dof(R,-1);for(int r=0;r<NQ;++r)dof[r]=nd==1?0:r%nd;if(k==1)o1=c1;
   emu_smem=run_smem;W kt[2]={(W)(P[tops?tops-1:0]-1),(W)(tops?P[tops]+5:0)};std::vector<W> w0=o0,w1=o1,z0=o0,z1=o1;
   for(int r:rw){u64 p=P[r];std::vector<u64> s0(NN),s1(NN);for(int d=0;d<nd;++d){W*x=&mu[(d*(size_t)R+r)*NN];std::vector<W> v;if(d==dof[r])v.assign(&c1[r*NN],&c1[r*NN]+NN);else{cols(x,T[r],p);v.assign(x,x+NN);rows(v.data(),T[r],p);for(long i=0;i<NN;++i)x[i]+=(rnd()%(lz==2?12:4))*p;}
     int y=r<NQ?r:r-sh;for(long i=0;i<NN;++i)s0[i]=(s0[i]+(u64)v[i]*kb[(d*Kr+y)*NN+i])%p,s1[i]=(s1[i]+(u64)v[i]*ka[(d*Kr+y)*NN+i])%p;}
    for(long i=0;i<NN;++i){if(m==1&&r<NQ)s0[i]=(s0[i]+(u64)c0[r*NN+i]*pm[r])%p;if(m==2)s0[i]=(s0[i]+c0[r*NN+i])%p;if(tops&&r<NQ&&r>=tops-1)s0[i]=(s0[i]+(u64)c0[r*NN+i]*pm[r]+kt[r-tops+1])%p,s1[i]=(s1[i]+(u64)c0[(R+(size_t)r)*NN+i]*pm[r])%p;long o=k==1?i:automorph_slot(k,i);w0[r*NN+o]=(s0[i]+(acc?z0[r*NN+o]:0))%p;w1[r*NN+o]=(s1[i]+(acc?z1[r*NN+o]:0))%p;}
    if(inv&&(r>=NQ||(tops&&r>=tops-1)))irows(&w0[r*NN],T[r],p),irows(&w1[r*NN],T[r],p);}
   auto al=[&](std::vector<W>&v){W*q=(W*)aligned_alloc(64,v.size()*4);memcpy(q,v.data(),v.size()*4);return q;};
   if(tile)for(size_t i=0;i<mu.size();i+=NN)totile(&mu[i]);
   std::vector<W> oo=o0;oo.insert(oo.end(),o1.begin(),o1.end());W*p0=al(oo),*p1=p0+o0.size(),*pc0=al(c0),*pc1=k==1?p1:al(c1),*pmu=al(mu),*pkb=al(kb),*pka=al(ka);const void*tb[1]={pkb},*ta[1]={pka};
   KsArgs a{};a.c1=pc1;a.c0=pc0;a.modup=pmu;a.out0=p0;a.out1=p1;a.kb=tb;a.ka=ta;a.autok=&k;a.rows=rw.data();a.digit_of=dof.data();a.pmod=pm.data();a.pmods=pms.data();a.pr=pr.data();a.mu_digit_stride=R*NN;a.key_digit_stride=Kr*NN;a.K=a.R=1;a.ndig=nd;a.c0_mode=m|acc;a.nq=NQ;a.nrows=rw.size();
   NttArgs f{};f.fw=F.data();f.fws=Fs.data();f.iw=I.data();f.iws=Is.data();f.pr=pr.data();f.lazy=lz;dim3 g{64,(unsigned)rw.size(),1};
   auto go=[&](auto l,auto tl){constexpr int L=decltype(l)::value;constexpr bool TL=decltype(tl)::value;if(bk)ksmid::ks_mid_bulk<MM,L,6,TL>(f,a,sh,inv,tops,tops?kt:nullptr);else nd==1?ksmid::ks_mid<MM,L,true,8,TL>(f,a,sh,inv,tops,tops?kt:nullptr):ksmid::ks_mid<MM,L,false,8,TL>(f,a,sh,inv,tops,tops?kt:nullptr);};
   auto gt=[&](auto l,auto n){constexpr int L=decltype(l)::value,ND=decltype(n)::value;if(bk==2)ksmid::ks_mid_t<MM,L,ND,1>(f,a,sh,inv,tops,tops?kt:nullptr);else if(bk==3)ksmid::ks_mid_t<MM,L,ND,2>(f,a,sh,inv,tops,tops?kt:nullptr);else if constexpr(ND<3)ksmid::ks_mid_t<MM,L,ND,1,true>(f,a,sh,inv,tops,tops?kt:nullptr);};
   auto gn=[&](auto l){nd==1?gt(l,std::integral_constant<int,1>{}):nd==2?gt(l,std::integral_constant<int,2>{}):gt(l,std::integral_constant<int,3>{});};
   if(bk>1)g.x=32;auto gl=[&](auto l){if(bk>1)return gn(l);tile?go(l,std::true_type{}):go(l,std::false_type{});};
   run(g,128,[&]{lz==2?gl(std::integral_constant<int,2>{}):gl(std::integral_constant<int,1>{});});
   if(tile&&inv)for(int r:rw)if(r>=NQ||(tops&&r>=tops-1))untile(p0+r*NN),untile(p1+r*NN);
   long e=0;for(int r=0;r<R;++r)for(long i=0;i<NN;++i){u64 q=inv&&(r>=NQ||(tops&&r>=tops-1))?P[r]:~0ull;e+=p0[r*NN+i]%q!=w0[r*NN+i];e+=p1[r*NN+i]%q!=w1[r*NN+i];if(q!=~0ull)e+=p0[r*NN+i]>=2*q||p1[r*NN+i]>=2*q;}
   printf("2^%d, %d digits, inverse %d, onto %d, k %u, tops from %d, tile %d, kernel %d: %ld wrong\n",bits,nd,inv,acc,k,tops-1,tile,bk,e);fflush(stdout);bad+=e;free(p0);free(pc0);if(k!=1)free(pc1);free(pmu);free(pkb);free(pka);}
  // the forward row pass with NttArgs.epi 5: y = f (d w + (x - v) s) + k, in place on d
  // ks_mid.cuh's row passes to and from that order: inverse out of place, forward with no epilogue, 1, 2 and 3
  {const int lz=bits==28?2:1;std::vector<uint32_t> ro(R);std::vector<int> rp(R);std::vector<W> b(R*NN),src(R*NN),x(R*NN),d(R*NN);for(int r=0;r<R;++r)ro[r]=r,rp[r]=r;
   auto al=[&](std::vector<W>&v){W*q=(W*)aligned_alloc(64,v.size()*4);memcpy(q,v.data(),v.size()*4);return q;};
   NttArgs f{};f.roff=ro.data();f.rprime=rp.data();f.fw=F.data();f.fws=Fs.data();f.iw=I.data();f.iws=Is.data();f.pr=pr.data();f.nrows=R;f.lazy=lz;f.snum=f.xnum=1;f.es=pm.data();f.ess=pms.data();
   for(int oop:{0,1}){for(int r=0;r<R;++r)for(long i=0;i<NN;++i)src[r*NN+i]=i%7?rnd()%P[r]:P[r]-1;W*ps=al(src),*pb=al(src);f.base=pb;f.src=ps;f.soff=oop?ro.data():nullptr;if(oop)memset(pb,0xEE,R*NN*4);
    run(dim3{64,R,1},128,[&]{ksmid::inv_rows_tile<8>(f);});long e=0;for(int r=0;r<R;++r){irows(&src[r*NN],T[r],P[r]);untile(pb+r*NN);for(long i=0;i<NN;++i)e+=pb[r*NN+i]>=2*P[r]||pb[r*NN+i]%P[r]!=src[r*NN+i];}
    printf("2^%d, inverse rows out in tiles, out of place %d: %ld wrong\n",bits,oop,e);bad+=e;free(ps);free(pb);}
   f.soff=nullptr;for(int ep:{0,1,2,3,5}){for(int r=0;r<R;++r)for(long i=0;i<NN;++i)b[r*NN+i]=rnd()%P[r],x[r*NN+i]=i%5?rnd()%P[r]:0,d[r*NN+i]=rnd()%P[r];std::vector<W> want=b,y=b;
    for(int r=0;r<R;++r){u64 p=P[r];cols(&want[r*NN],T[r],p);for(long i=0;i<NN;++i)y[r*NN+i]=want[r*NN+i]+(rnd()%(lz==2?12:4))*p;totile(&y[r*NN]);rows(&want[r*NN],T[r],p);
     for(long i=0;i<NN;++i){u64 v=want[r*NN+i],X=x[r*NN+i],D=d[r*NN+i];want[r*NN+i]=ep==0?v:ep==3?(X*pm[r]+v)%p:((X+p-v)%p*pm[r]+(ep==1?0:D))%p;}}
    W*pb=al(y),*px=al(x),*pd=al(d);f.base=pb;f.epi=ep;f.eout=ep?pd:nullptr;f.ex=px;
    run(dim3{64,R,1},128,[&]{ep==5?(lz==2?ksmid::fwd_rows_tile<2,true,8>(f):ksmid::fwd_rows_tile<1,true,8>(f)):(lz==2?ksmid::fwd_rows_tile<2,false,8>(f):ksmid::fwd_rows_tile<1,false,8>(f));});
    long e=0;for(size_t i=0;i<want.size();++i)e+=(ep?pd:pb)[i]!=want[i];printf("2^%d, forward rows from tiles, epilogue %d: %ld wrong\n",bits,ep,e);fflush(stdout);bad+=e;free(pb);free(px);free(pd);}}
  for(int kn:{0,1,2})for(int dbl:{0,1})for(int wt:{0,1})for(int hk:{0,1}){const int lz=bits==28?2:1;std::vector<W> b(R*NN),x(R*NN),d(R*NN),w(R),ws(R),k(R),want(R*NN);std::vector<uint32_t> ro(R);std::vector<int> rp(R);
   for(int r=0;r<R;++r){u64 p=P[r];ro[r]=r,rp[r]=r;w[r]=rnd()%p,ws[r]=((u64)w[r]<<32)/p,k[r]=r==1?p-1:rnd()%p;W*y=&b[r*NN];for(long i=0;i<NN;++i)y[i]=rnd()%p,x[r*NN+i]=i%5?rnd()%p:0,d[r*NN+i]=i%3?rnd()%p:p-1;
    cols(y,T[r],p);std::vector<W> v(y,y+NN);rows(v.data(),T[r],p);for(long i=0;i<NN;++i){u64 z=((u64)d[r*NN+i]*(wt?w[r]:1)+(x[r*NN+i]+p-v[i])%p*(u64)pm[r]%p)%p;z=z*(1+dbl)%p;want[r*NN+i]=(z+(hk&&r+1<NP+1?k[r]:0))%p;y[i]+=(rnd()%(lz==2?12:4))*p;}}
   auto al=[&](std::vector<W>&v){W*q=(W*)aligned_alloc(64,v.size()*4);memcpy(q,v.data(),v.size()*4);return q;};W*pb=al(b),*px=al(x),*pd=al(d);
   NttArgs f{};f.base=pb;f.roff=ro.data();f.rprime=rp.data();f.fw=F.data();f.fws=Fs.data();f.pr=pr.data();f.nrows=R;f.lazy=lz;f.epi=5;f.eout=pd;f.ex=px;f.es=pm.data();f.ess=pms.data();f.xnum=1+dbl;f.xstride=NP+1;f.erow0=1;if(wt)f.eouts[0]=w.data(),f.eouts[1]=ws.data();if(hk)f.eouts[2]=k.data();
   run(dim3{kn?32u:64u,R,1},128,[&]{if(kn==1)lz==2?ntt::fwd_rows_lin_t<2,1>(f):ntt::fwd_rows_lin_t<1,1>(f);else if(kn)lz==2?ntt::fwd_rows_lin_t<2,2>(f):ntt::fwd_rows_lin_t<1,2>(f);else lz==2?ntt::ntt_fwd_rows_d<2,10,0,false,true>(f):ntt::ntt_fwd_rows_d<1,10,0,false,true>(f);});
   long e=0;for(size_t i=0;i<want.size();++i)e+=pd[i]!=want[i];printf("2^%d, last pass with epilogue 5, doubled %d, weighted %d, constant %d, kernel %d: %ld wrong\n",bits,dbl,wt,hk,kn,e);fflush(stdout);bad+=e;free(pb);free(px);free(pd);}
 }
 printf("bad %ld\n",bad);return bad!=0;}
