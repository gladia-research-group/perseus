// ntt_slab.cuh on the host: forward columns of the targets (then a reference row pass) against exact integer arithmetic,
// conversions (plain, exact, centred, jobs of unequal shapes, split targets) and rescales, C = 2, 4, 8, twiddles staged or not.
#define PC_HOST_EMU
#include "shim.h"
#include "mma.h"
enum { cudaDevAttrMultiProcessorCount = 100, cudaDevAttrMaxSharedMemoryPerBlockOptin };
#include "keys.h"
#include "k/ntt_slab.cuh"
#include "k/conv_cols.cuh"
#include "k/ks_cols.cuh"
#include <sys/mman.h>
#include "host.h"
using namespace pc;using MM=Barrett64<W>;const long NN=65536;
// the passes of the reference transform apart: rows (stages m >= 256) of the inverse, rows of the forward
static void inv_rows(W*y,const Tab&T,u64 p){for(uint32_t m=NN/2,t=1;m>=256;m/=2,t*=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=y[j+t];y[j]=(u+v)%p;y[j+t]=(u+p-v)%p*T.i[m+i]%p;}}
static void fwd_rows(W*y,const Tab&T,u64 p){for(uint32_t m=256,t=128;m<NN;m*=2,t/=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j]%p,v=(u64)y[j+t]%p*T.f[m+i]%p;y[j]=(u+v)%p;y[j+t]=(u+p-v)%p;}}
struct J_{int ns,nt;};struct Case{std::vector<J_> j;int exact,pre,per;};
template<int L,int K,int C,bool ST>static void go(ConvNttArgs a,int per){run({(unsigned)(256/C),(unsigned)(a.njobs*per),1},512,[&]{slab::slab_k<MM,L,K,C,ST>(a,per);});}
template<int L,int K>static void go(int C,bool st,const ConvNttArgs&a,int per){
 if(C==2)st?go<L,K,2,true>(a,per):go<L,K,2,false>(a,per);else if(C==4)st?go<L,K,4,true>(a,per):go<L,K,4,false>(a,per);else st?go<L,K,8,true>(a,per):go<L,K,8,false>(a,per);}
int main(){long bad=0;constexpr int NP=32;
 for(int bits:{28,30}){ // lazy 2, lazy 1: the highest primes of the width
  std::vector<u64> P;std::vector<Tab> T;std::vector<PrimeConst> pr;std::vector<W> F(NP*NN),Fs(NP*NN),I(NP*NN),Is(NP*NN),ni(NP),nis(NP);
  for(int i=0;i<NP;++i){u64 p=below(bits,i);P.push_back(p);T.push_back(tab(p,16));pr.push_back(pcst(p));auto&t=T[i];memcpy(&F[i*NN],t.f.data(),NN*4);memcpy(&Fs[i*NN],t.fs.data(),NN*4);memcpy(&I[i*NN],t.i.data(),NN*4);memcpy(&Is[i*NN],t.is.data(),NN*4);ni[i]=t.ninv;nis[i]=(t.ninv<<32)/p;}
  auto cq=[&](u64 x,u64 b,u64 q){return x>b/2?(x%q+q-b%q)%q:x%q;}; // centred lift
  auto base=[&](ConvNttArgs&a){for(NttArgs*n:{&a.inv,&a.fwd}){n->fw=F.data();n->fws=Fs.data();n->iw=I.data();n->iws=Is.data();n->ninv=ni.data();n->ninvs=nis.data();n->pr=pr.data();n->lazy=bits==28?2:1;}};
  std::vector<Case> cs={{{{1,3}},0,0,1},{{{4,6}},1,1,1},{{{3,5},{3,5}},1,0,2},{{{7,9}},1,1,1},{{{8,13}},0,1,2},{{{13,10},{10,13}},1,1,1},{{{13,13}},2,1,1},{{{15,7},{4,17}},1,0,1}};
  for(auto&c:cs)for(int C:{2,4,8})for(int st=0;st<2;++st){ if((C+st+&c-&cs[0])%2&&&c-&cs[0]>2)continue;
   std::vector<W> pool,es,ess;std::vector<BconvJob> J;std::vector<uint32_t> ro,to;std::vector<int> rp,tp;int S=0,D=0,mn=0,mt=0;bool same=true;
   auto al=[&]{if(pool.size()&1)pool.push_back(0);};
   for(auto&j:c.j){BconvJob b{};b.nsrc=j.ns;b.ntgt=j.nt;b.pool_off=pool.size();b.exact=c.exact;b.prescaled=c.pre;b.split=1;J.push_back(b);mn=std::max(mn,j.ns);mt=std::max(mt,j.nt);same&=j.ns==c.j[0].ns&&j.nt==c.j[0].nt;
    std::vector<W> pf;for(int i=0;i<j.ns;++i){u64 h=1;for(int k=0;k<j.ns;++k)if(k!=i)h=h*(P[k]%P[i])%P[i];pf.push_back(pw(h,P[i]-2,P[i]));}
    for(int i=0;i<j.ns;++i)pool.push_back(i);for(int i=0;i<j.ns;++i)pool.push_back(i);for(W v:pf)pool.push_back(v);
    for(int z=0;z<2;++z)for(int t=0;t<j.nt;++t)pool.push_back(z?15+t:t);
    for(int i=0;i<j.ns;++i)for(int t=0;t<j.nt;++t){u64 q=P[15+t],h=1;for(int k=0;k<j.ns;++k)if(k!=i)h=h*(P[k]%q)%q;pool.push_back(h);}
    if(c.exact){al();for(int i=0;i<j.ns;++i){double r=1.0/(double)P[i];W w[2];memcpy(w,&r,8);pool.push_back(w[0]);pool.push_back(w[1]);}
     for(int t=0;t<j.nt;++t){u64 q=P[15+t],h=1;for(int k=0;k<j.ns;++k)h=h*(P[k]%q)%q;pool.push_back(h);}al();for(int i=0;i<j.ns;++i){u64 r=(1ull<<59)/P[i];pool.push_back((W)r);pool.push_back((W)(r>>32));}}al();
    for(int i=0;i<j.ns;++i){u64 s=c.pre?(u64)T[i].ninv*pf[i]%P[i]:T[i].ninv;es.push_back(s);ess.push_back((s<<32)/P[i]);ro.push_back(S+j.ns-1-i);rp.push_back(i);}S+=j.ns;
    for(int t=0;t<j.nt;++t){to.push_back(D+j.nt-1-t);tp.push_back(15+t);}D+=j.nt+1;}
   std::vector<W> x(S*NN),y(D*NN,0xDEADBEEF),want(D*NN,0xDEADBEEF);
   for(size_t z=0,s0=0,d0=0;z<J.size();s0+=c.j[z].ns,d0+=c.j[z].nt,++z){const int ns=c.j[z].ns,nt=c.j[z].nt;std::vector<std::vector<W>> co(ns,std::vector<W>(NN));const W*pf=&pool[J[z].pool_off+2*ns];
    for(int i=0;i<ns;++i){W*r=&x[ro[s0+i]*NN];for(long k=0;k<NN;++k)r[k]=k%5==0?P[i]-1:rnd()%P[i];inv_rows(r,T[i],P[i]);std::vector<W> f(r,r+NN);
     // the rest of the inverse, its scalar and the conversion's factor, exactly
     for(uint32_t m=128,t=256;m;m/=2,t*=2)for(uint32_t e=0;e<m;++e)for(uint32_t j=2*e*t;j<2*e*t+t;++j){u64 u=f[j],v=f[j+t];f[j]=(u+v)%P[i];f[j+t]=(u+P[i]-v)%P[i]*T[i].i[m+e]%P[i];}
     for(long k=0;k<NN;++k)co[i][k]=(u64)f[k]*T[i].ninv%P[i]*pf[i]%P[i];
     for(long k=0;k<NN;++k)r[k]+=(rnd()&1)*(W)P[i];} // the row pass leaves words below 2 p
    for(int t=0;t<nt;++t){u64 q=P[15+t],B=1;std::vector<u64> m(ns);for(int k=0;k<ns;++k)B=B*(P[k]%q)%q;for(int i=0;i<ns;++i){u64 h=1;for(int k=0;k<ns;++k)if(k!=i)h=h*(P[k]%q)%q;m[i]=h;}W*o=&want[to[d0+t]*NN];
     for(long k=0;k<NN;++k){double v=0;for(int i=0;i<ns;++i)v=std::fma((double)co[i][k],1.0/(double)P[i],v);u64 u=c.exact==2?bconv::centre_u(ns,k):c.exact?(u64)floor(v+0.5):0;u128 s=(u128)u*(q-B);for(int i=0;i<ns;++i)s+=(u128)co[i][k]*m[i];o[k]=(W)(s%q);}
     ntt_ref(o,T[15+t],q);}}
   ConvNttArgs a{};base(a);a.kind=0;a.njobs=J.size();a.ns=same?mn:0;a.nt=same?mt:0;a.rs.ndrop=mn;a.rs.nrows=mt;a.jobs=J.data();std::vector<W> pl(pool.size()+2);W*pp=(W*)(((uintptr_t)pl.data()+7)&~(uintptr_t)7);memcpy(pp,pool.data(),pool.size()*4);a.pool=pp;
   a.inv.base=x.data();a.inv.roff=ro.data();a.inv.rprime=rp.data();a.inv.nrows=ro.size();if(c.pre)a.inv.es=es.data(),a.inv.ess=ess.data();a.fwd.base=y.data();a.fwd.roff=to.data();a.fwd.rprime=tp.data();a.fwd.nrows=to.size();
   if(C==2||(&c-&cs[0]>2&&C==4)){ // conv_cols.cuh: the coefficients (closed until a block waits), conversion and forward columns
    const size_t sb=((size_t)S*NN*4+4095)&~(size_t)4095;W*cf=(W*)mmap(0,sb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    for(size_t z=0,s0=0;z<J.size();s0+=c.j[z].ns,++z)for(int i=0;i<c.j[z].ns;++i){W*r=cf+(size_t)ro[s0+i]*NN;for(long k=0;k<NN;++k)r[k]=x[ro[s0+i]*NN+k]%P[i];
     for(uint32_t m=128,t=256;m;m/=2,t*=2)for(uint32_t e=0;e<m;++e)for(uint32_t j=2*e*t;j<2*e*t+t;++j){u64 u=r[j],v=r[j+t];r[j]=(u+v)%P[i];r[j+t]=(u+P[i]-v)%P[i]*T[i].i[m+e]%P[i];}
     const W*pf=pp+J[z].pool_off+2*c.j[z].ns;for(long k=0;k<NN;++k){r[k]=(u64)r[k]*T[i].ninv%P[i];if(c.pre)r[k]=(u64)r[k]*pf[i]%P[i];}}
    std::vector<BconvJob> Jc=J;{uint32_t s=0,d=0;for(size_t z=0;z<Jc.size();++z){Jc[z].src_off=s,Jc[z].dst_off=d;s+=c.j[z].ns;d+=c.j[z].nt+1;}}
    std::vector<W> pc_(pool.size()+2);W*pq=(W*)(((uintptr_t)pc_.data()+7)&~(uintptr_t)7);memcpy(pq,pp,pool.size()*4);for(size_t z=0;z<Jc.size();++z){W*q=pq+Jc[z].pool_off;for(int i=0;i<c.j[z].ns;++i)q[i]=c.j[z].ns-1-i;for(int t=0;t<c.j[z].nt;++t)q[3*c.j[z].ns+t]=c.j[z].nt-1-t;}
    std::vector<W> o(D*NN,0xDEADBEEF);on_block=[&]{mprotect(cf,sb,PROT_NONE);};on_wait=[&]{mprotect(cf,sb,PROT_READ);};warr_=0;dim3 g{16,(unsigned)(mt+3)/4,(unsigned)Jc.size()};
    auto k=[&]{bits==28?ccols::conv_cols<MM,2>(cf,o.data(),Jc.data(),pq,pr.data(),F.data(),Fs.data()):ccols::conv_cols<MM,1>(cf,o.data(),Jc.data(),pq,pr.data(),F.data(),Fs.data());};
    run(g,512,k);on_block=on_wait=nullptr;munmap(cf,sb);for(size_t r=0;r<to.size();++r)fwd_rows(&o[to[r]*NN],T[tp[r]],P[tp[r]]);
    long e=0;for(size_t i=0;i<o.size();++i)e+=o[i]!=want[i];printf("2^%d conversion + forward columns, %zu jobs, largest %d->%d, exact %d pre %d: %ld wrong of %zu\n",bits,J.size(),mn,mt,c.exact,c.pre,e,o.size());fflush(stdout);bad+=e;}
   if(C==2||(&c-&cs[0]>2&&C==4))for(int tile=0;tile<2;++tile)for(int th:{256,512}){if((tile+th/256+(&c-&cs[0]))%2)continue; // ks_cols.cuh: rows in plain order and four by four
    std::vector<W> xs(S*NN),o(D*NN,0xDEADBEEF);auto at=[&](long i){return tile?(i>>10<<10)+(i&255)*4+((i>>8)&3):i;};
    for(size_t r=0;r<(size_t)S;++r)for(long i=0;i<NN;++i)xs[r*NN+at(i)]=x[r*NN+i];ConvNttArgs b=a;W*pi=(W*)aligned_alloc(64,xs.size()*4),*po=(W*)aligned_alloc(64,o.size()*4);memcpy(pi,xs.data(),xs.size()*4);memcpy(po,o.data(),o.size()*4);b.inv.base=pi;b.fwd.base=po;
    auto k=[&](auto l){constexpr int L=decltype(l)::value;KsArgs K{};if(th==256)tile?kscol::ks_cols<MM,L,256,true>(b,K,0):kscol::ks_cols<MM,L,256,false>(b,K,0);else tile?kscol::ks_cols<MM,L,512,true>(b,K,0):kscol::ks_cols<MM,L,512,false>(b,K,0);};
    run({128,(unsigned)J.size(),1},th,[&]{bits==28?k(std::integral_constant<int,2>{}):k(std::integral_constant<int,1>{});});
    for(size_t r=0;r<(size_t)D;++r)for(long i=0;i<NN;++i)o[r*NN+i]=po[r*NN+at(i)];free(pi);free(po);
    for(size_t r=0;r<to.size();++r)fwd_rows(&o[to[r]*NN],T[tp[r]],P[tp[r]]);
    long e=0;for(size_t i=0;i<o.size();++i)e+=o[i]!=want[i];printf("2^%d ks_cols, %zu jobs, largest %d->%d, exact %d pre %d, %d threads, tile %d: %ld wrong of %zu\n",bits,J.size(),mn,mt,c.exact,c.pre,th,tile,e,o.size());fflush(stdout);bad+=e;}
   if(getenv("KSCOL_ONLY"))continue;
   syncs=0;bits==28?go<2,0>(C,st,a,c.per):go<1,0>(C,st,a,c.per);
   for(size_t r=0;r<to.size();++r)fwd_rows(&y[to[r]*NN],T[tp[r]],P[tp[r]]);
   long e=0;for(size_t i=0;i<y.size();++i)e+=y[i]!=want[i];printf("2^%d, jobs",bits);for(auto&j:c.j)printf(" %d->%d",j.ns,j.nt);printf(" exact %d pre %d per %d C %d st %d: %ld wrong of %zu\n",c.exact,c.pre,c.per,C,st,e,y.size());fflush(stdout);bad+=e;}
  // rescales: drop 1 or 2 tops of 2 polynomials; the correction of a kept row, as rescale_prep and cols_rs give it
  for(int nd:{1,2})for(int cf:{0,1})for(int C:{2,4,8}){const int keep=5,top=keep+nd-1,R=keep+nd;const u64 pa=P[top],pb=P[top-1];std::vector<W> A(NP),As(NP),B(NP),Bs(NP),qa(NP),qb(NP);
   for(int r=0;r<keep;++r){u64 p=P[r];A[r]=rnd()%p;B[r]=rnd()%p;As[r]=((u64)A[r]<<32)/p;Bs[r]=((u64)B[r]<<32)/p;qa[r]=pa%p;qb[r]=pb%p;}
   RescaleArgs q{};q.top=top;q.ndrop=nd;q.ca=cf?rnd()%pa:1;q.cb=cf?rnd()%pb:1;q.qinv_ab=rnd()%pb;q.C_ab=rnd()%pb;q.A=A.data();q.As=As.data();q.B=B.data();q.Bs=Bs.data();q.qam=qa.data();q.qbm=qb.data();q.nrows=keep;
   std::vector<uint32_t> ro,to;std::vector<int> rp,tp;for(int z=0;z<2;++z){for(int d=0;d<nd;++d){int r=cf?top-d:keep+d;ro.push_back(z*R+r);rp.push_back(r);}for(int r=0;r<keep;++r){to.push_back(z*R+r);tp.push_back(r);}}
   std::vector<W> x(2*R*NN),y(2*R*NN,0xDEADBEEF),want=y;std::vector<std::vector<W>> co(2*nd);
   for(int e=0;e<2*nd;++e){int r=rp[e];W*v=&x[ro[e]*NN];for(long k=0;k<NN;++k)v[k]=rnd()%P[r];co[e].assign(v,v+NN);intt_ref(co[e].data(),T[r],P[r]);inv_rows(v,T[r],P[r]);}
   for(int z=0;z<2;++z){W*ca=0,*cb=0;for(int d=0;d<nd;++d)(rp[z*nd+d]==top?ca:cb)=co[z*nd+d].data();
    for(int r=0;r<keep;++r){W*o=&want[(z*R+r)*NN];u64 p=P[r];for(long k=0;k<NN;++k){u64 ya=(u64)ca[k]*q.ca%pa,s=cq(ya,pa,p)*A[r]%p;if(nd==2){u64 yb=((u64)cb[k]*q.cb%pb*q.qinv_ab+cq(ya,pa,pb)*q.C_ab)%pb;s=(s+cq(yb,pb,p)*B[r])%p;}o[k]=s;}ntt_ref(o,T[r],p);}}
   ConvNttArgs a{};base(a);a.kind=1;a.njobs=2;a.ns=nd;a.nt=keep;a.rs=q;a.inv.base=x.data();a.inv.roff=ro.data();a.inv.rprime=rp.data();a.inv.nrows=ro.size();a.fwd.base=y.data();a.fwd.roff=to.data();a.fwd.rprime=tp.data();a.fwd.nrows=to.size();
   bits==28?go<2,1>(C,C!=4,a,1):go<1,1>(C,C!=4,a,1);for(size_t r=0;r<to.size();++r)fwd_rows(&y[to[r]*NN],T[tp[r]],P[tp[r]]);
   long e=0;for(size_t i=0;i<y.size();++i)e+=y[i]!=want[i];printf("2^%d, rescale drop %d scaled %d C %d: %ld wrong of %zu\n",bits,nd,cf,C,e,y.size());fflush(stdout);bad+=e;}
 }
 // shapes: every plan within the block memory, one block per SM where the launch fits a wave
 for(int most:{232448,101376})for(int sms:{148,188})for(int jobs=1;jobs<=16;++jobs)for(int ns=1;ns<=15;++ns)for(int nt:{1,3,13,26,38,51}){auto p=slab::plan({sms,most},0,ns,nt,jobs,0,0);if(p.c&&p.bytes>(size_t)most){++bad;printf("plan too big\n");}}
 for(int ns:{3,9,13})for(int nt:{9,13,26,38})for(int jobs:{1,2}){auto p=slab::plan({148,232448},0,ns,nt,jobs,0,0);printf("148 SMs: %d x %d->%d: C %d, %d blocks, staged %d, %zu bytes\n",jobs,ns,nt,p.c,p.c?jobs*256/p.c:0,p.st,p.bytes);}
 printf("bad %ld\n",bad);return bad!=0;}
