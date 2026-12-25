// Where the kernels that may be launched dependent wait (arith.cuh DepScope, PC_TUNE_DEP, KS_RIDE). Every array another launch
// can touch lies in one mapping, closed to the block until all its threads stand at griddepcontrol.wait: an access before it
// ends the run with the kernel's name. Then: every thread waited once and let the next grid go, the words equal a plain loop's
// (transforms: the same kernel's with the data open), and a dot that rides waits in its last block only.
#define PC_HOST_EMU
#include "shim.h"
enum { cudaDevAttrMultiProcessorCount = 100, cudaDevAttrMaxSharedMemoryPerBlockOptin };
#include "mma.h"
#include "keys.h"
#include "k/ks_mid.cuh"
#include "k/em.cuh"
#include "k/elem.cuh"
#include "k/rescale.cuh"
#include "k/ntt_fp.cuh"
#include "k/ntt_pair.cuh"
#include "host.h"
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
using namespace pc; using MM=Barrett64<W>;
static W* D; static const size_t DW=(size_t)96*65536; static size_t used; static const char* now="";
static W* al(size_t rows){W*r=D+used;used+=rows*N;if(used>DW){printf("arena\n");exit(2);}return r;}
static void segv(int,siginfo_t*i,void*){char b[200];char*a=(char*)i->si_addr;bool in=a>=(char*)D&&a<(char*)(D+DW);int n=snprintf(b,200,"%s: %s\n",now,in?"an access before the wait":"stray access");write(1,b,n);_exit(1);}
static long bad; static void rep(const char*what,long e){printf("%-34s %-22s %ld wrong\n",now,what,e);bad+=e;fflush(stdout);}
enum Mode{OPEN,CLOSED,RIDE};
static void go(const char*nm,Mode m,dim3 g,int thr,std::function<void()> f,bool trig=true){
  now=nm; static bool waited; long blocks=0,miss=0,early=0; auto prot=[](int p){mprotect(D,DW*4,p);};
  on_block=nullptr;on_wait=nullptr;warr_=0;trigs_=0;
  auto done=[&]{ if(!blocks)return; bool last=blocks==(long)g.x*g.y*g.z; if(m==CLOSED)miss+=!waited; if(m==RIDE)(last?miss:early)+=last?!waited:waited; };
  if(m!=OPEN){on_block=[&]{done();++blocks;waited=false;if(m==CLOSED)prot(PROT_NONE);};on_wait=[&]{waited=true;prot(PROT_READ|PROT_WRITE);};}
  run(g,thr,f); done(); on_block=nullptr;on_wait=nullptr; prot(PROT_READ|PROT_WRITE);
  if(m!=OPEN){rep(m==RIDE?"ride: last block waits":"every block waits",miss);if(m==RIDE)rep("ride: the others do not",early);rep("next grid let go",trig?trigs_!=(long)g.x*g.y*g.z*thr:0);}
}
static const int NQ=3,NP=1,NR=4; static std::vector<u64> P; static std::vector<PrimeConst> pr;
static void fill(W*x,size_t rows){for(size_t r=0;r<rows;++r)for(size_t i=0;i<N;++i){u64 v=rnd();x[r*N+i]=v%7?(v>>8)%P[r%NR]:P[r%NR]-1;}}
static uint32_t sh(u64 a,int t){return (uint32_t)((a<<32)/P[t]);}

static void dots(){
  const int nd=2,R=2; uint32_t rows[NR]={0,1,2,3}; int32_t dig[NR]={0,0,1,-1}; uint32_t autok[R]={5,25}; W pm[NR],pms[NR]; for(int t=0;t<NR;++t)pm[t]=P[3]%P[t],pms[t]=sh(pm[t],t);
  used=0; W*c0=al(NR),*c1=al(NR),*mu=al(nd*NR),*kb[R],*ka[R],*o0=al(R*2*NR),*save=(W*)malloc(R*2*NR*N*4); fill(c0,NR);fill(c1,NR);fill(mu,nd*NR);for(int r=0;r<R;++r){kb[r]=al(nd*NR);ka[r]=al(nd*NR);fill(kb[r],nd*NR);fill(ka[r],nd*NR);}
  uint32_t sd[R][8]={{11},{77}}; const uint32_t*seed[R]={sd[0],sd[1]};
  W*const pconv=al(NR),*pdst=al(2*NR),*conv=al(2*NR); (void)pconv; fill(conv,2*NR);
  fill(o0,R*2*NR); memcpy(save,o0,R*2*NR*N*4);
  std::vector<W> want(R*2*NR*N);
  auto args=[&](int r1,int mode){KsArgs A{};A.c1=c1;A.modup=mu;A.c0=c0;A.out0=o0;A.out1=o0+NR*N;A.kb=(const void*const*)kb;A.ka=(const void*const*)ka;A.autok=autok;A.rows=rows;A.digit_of=dig;A.pmod=pm;A.pmods=pms;A.pr=pr.data();A.ct_stride=2*NR*N;A.mu_ct_stride=nd*NR*N;A.mu_digit_stride=NR*N;A.out_ct_stride=2*NR*N;A.out_rot_stride=2*NR*N;A.key_digit_stride=NR*N;A.K=1;A.R=r1;A.ndig=nd;A.c0_mode=mode;A.nq=NQ;A.nrows=NR;return A;};
  auto ref=[&](int r1,int mode,bool regen,bool id){ for(size_t i=0;i<want.size();++i)want[i]=save[i]; bool sum=mode&KS_SUM;
    for(int r=0;r<r1;++r)for(int t=0;t<NR;++t)for(int i=0;i<N;++i){u64 s0=0,s1=0;for(int d=0;d<nd;++d){u64 x=dig[t]==d?c1[t*N+i]:mu[(d*NR+t)*N+i];s0=(s0+x*kb[r][(d*NR+t)*N+i])%P[t];u64 a=regen?chacha::word(sd[r][0],i,d,P[t]):ka[r][(d*NR+t)*N+i];s1=(s1+x*a)%P[t];}
      if((mode&3)==1&&t<NQ)s0=(s0+(u64)c0[t*N+i]*pm[t])%P[t]; size_t o=(size_t)t*N+(id?i:automorph_slot(autok[r],i)),b=sum?0:(size_t)r*2*NR*N; for(int q=0;q<2;++q){W&w=want[b+q*NR*N+o];bool add=(mode&KS_ACC)||(sum&&r);w=((add?w:0)+(q?s1:s0))%P[t];}}};
  auto check=[&]{long e=0;for(size_t i=0;i<want.size();++i)e+=o0[i]!=want[i];rep("words",e);memcpy(o0,save,want.size()*4);};
  KeyTab T{};T.kb=(const void*const*)kb;T.seed=seed;T.row_words=N;T.q_top=-1;T.srows=NR;T.nregen=nd;
  auto both=[&](const char*nm,bool regen,bool sum,dim3 g,int thr,std::function<void(KsArgs)> f){ for(int ride=0;ride<2;++ride){int mode=1|(sum?KS_SUM:0)|(ride?KS_RIDE:KS_ACC);KsArgs A=args(R,mode);ref(R,mode,regen,false);go(nm,ride?RIDE:CLOSED,g,thr,[=]{f(A);});check();} };
  const dim3 g1{N/ks::BX,NR,1},g4{N/(4*ks::BX),NR,1},gs{N/(256*ks::SEG_W),NR,1};
  both("ks_dot",false,false,g1,ks::BX,[](KsArgs A){ks::ks_dot<W,MM,1>(A,0);});
  both("ks_dot_w<2>",false,false,g4,ks::BX,[](KsArgs A){ks::ks_dot_w<MM,2>(A,0);});
  both("ks_dot_w_occ",false,false,g4,ks::BX,[](KsArgs A){ks::ks_dot_w_occ<MM,1>(A,0);});
  both("ks_dot_wk",false,false,g4,ks::BX,[](KsArgs A){ks::ks_dot_wk<MM,2>(A,0);});
  auto key=[&](KsArgs A){KsKeyArgs G{};G.ks=A;G.key=T;return G;};
  both("ks_dot_key",true,false,g4,ks::BX,[&](KsArgs A){ks::ks_dot_key<W,MM,1,false>(key(A));});
  both("ks_dot_seg",true,false,gs,32*ks::SEG_W,[&](KsArgs A){ks::ks_dot_seg<MM,false,false>(key(A));});
  both("ks_dot_seg sum",true,true,gs,32*ks::SEG_W,[&](KsArgs A){ks::ks_dot_seg<MM,false,true>(key(A));});
  both("ks_dot_key_sum",true,true,g4,ks::BX,[&](KsArgs A){ks::ks_dot_key_sum<MM,2,false>(key(A));});
  both("ks_dot_key_sum_c",true,true,g4,ks::BX,[&](KsArgs A){ks::ks_dot_key_sum_c<MM,2,false>(key(A));});
  auto bulk=[&](KsArgs A,bool regen){ksbulk::Args G{};G.ks=A;G.kb=(const void*const*)kb;G.seed=seed;G.b_digit=NR*N;G.b_row_words=N;G.q_top=-1;G.nregen=regen?nd:0;G.depth=1;return G;};
  both("ks_dot_b stored",false,false,{N/ksbulk::SLOTS,NR,1},ksbulk::BX,[&](KsArgs A){ksbulk::ks_dot_b<MM,0,false,false,false>(bulk(A,false));});
  both("ks_dot_b keys",true,false,{N/ksbulk::SLOTS,NR,1},ksbulk::BX,[&](KsArgs A){ksbulk::ks_dot_b<MM,0,false,true,false>(bulk(A,true));});
  both("ks_dot_b sum",true,true,{N/ksbulk::SLOTS,NR,1},ksbulk::BX,[&](KsArgs A){ksbulk::ks_dot_b<MM,1,false,true,false>(bulk(A,true));});
  // the relinearization dots, raw and through the epilogue
  for(int epi=0;epi<2;++epi){ KsRegenArgs G{};G.ks=args(1,0);G.ks.autok=nullptr;G.seed=sd[0];G.key=T;G.use_epi=epi;G.epi.dst=pdst;G.epi.conv=conv;G.epi.binv=pm;G.epi.binvs=pms;G.epi.part_stride=NR*N;
    fill(pdst,2*NR); std::vector<W> d0(pdst,pdst+2*NR*N); G.ks.nrows=epi?NQ:NR; ref(1,0,true,true);
    auto ck=[&]{ if(!epi){check();return;} long e=0; for(int q=0;q<2;++q)for(int t=0;t<NQ;++t)for(int i=0;i<N;++i){size_t o=(q*NR+t)*N+i;u64 v=((u64)want[o]+P[t]-conv[o])%P[t]*pm[t]%P[t];e+=pdst[o]!=(d0[o]+v)%P[t];} rep("words",e); memcpy(pdst,d0.data(),d0.size()*4); memcpy(o0,save,want.size()*4); };
    const dim3 q4{N/(4*ks::BX),(unsigned)G.ks.nrows,1},qs{N/(256*ks::SEG_W),(unsigned)G.ks.nrows,1};
    go(epi?"ks_dot_regen epilogue":"ks_dot_regen",CLOSED,q4,ks::BX,[&]{epi?ks::ks_dot_regen<W,MM,1,true,1>(G):ks::ks_dot_regen<W,MM,1,false,1>(G);});ck();
    go(epi?"ks_dot_rseg epilogue":"ks_dot_rseg",CLOSED,qs,32*ks::SEG_W,[&]{epi?ks::ks_dot_rseg<MM,true,false>(G):ks::ks_dot_rseg<MM,false,false>(G);});ck();
    ksbulk::Args B=bulk(G.ks,true);B.epi=G.epi;B.seed=nullptr;B.seed1=sd[0];
    go(epi?"ks_dot_b epilogue":"ks_dot_b regen",CLOSED,{N/ksbulk::SLOTS,(unsigned)G.ks.nrows,1},ksbulk::BX,[&]{epi?ksbulk::ks_dot_b<MM,0,true,true,false>(B):ksbulk::ks_dot_b<MM,0,false,true,false>(B);});ck(); }
  free(save);
}

static void elements(){
  used=0; const u64 cs=2*NR*N,ps=NR*N; auto ct=[&]{PolyRef r{al(2*NR),cs,ps};fill((W*)r.base,2*NR);return r;}; PolyRef a=ct(),b=ct(),c=ct(),o=ct(),o2=ct(); W*tb=al(NR);fill(tb,NR); W s[NR],ss[NR],w3[3*NR],ws3[3*NR]; for(int t=0;t<NR;++t)s[t]=(12345+t)%P[t],ss[t]=sh(s[t],t); for(int j=0;j<3*NR;++j)w3[j]=(777+j)%P[j%NR],ws3[j]=sh(w3[j],j%NR);
  auto g=[](int r,int z){return dim3{N/(4*em::BX),(unsigned)r,(unsigned)z};};
  auto cmp=[&](PolyRef x,int rows,int parts,std::function<u64(int,int,int,size_t)> f){long e=0;for(int q=0;q<parts;++q)for(int t=0;t<rows;++t)for(int i=0;i<N;++i){size_t at=(size_t)(q*NR+t)*N+i;e+=((W*)x.base)[at]!=f(q,t,i,at)%P[t];}rep("words",e);};
  #define AT(r) ((u64)((W*)(r).base)[at])
  EwArgs E{};E.out=o;E.a=a;E.b=b;E.rs={NQ,NP,NQ,0};E.sc=s;E.scs=ss;E.pr=pr.data();E.K=1;E.nparts=2;
  go("ew_add",CLOSED,g(NR,2),em::BX,[&]{elem::ew_add<W>(E);});cmp(o,NR,2,[&](int,int,int,size_t at){return AT(a)+AT(b);});
  go("ew_scale",CLOSED,g(NR,2),em::BX,[&]{elem::ew_scale<W>(E);});cmp(o,NR,2,[&](int,int t,int,size_t at){return AT(a)*s[t];});
  EwArgs Z=E;Z.zero_p=1;go("ew_scale zero_p",CLOSED,g(NR,2),em::BX,[&]{elem::ew_scale<W>(Z);});cmp(o,NR,2,[&](int,int t,int,size_t at){return t<NQ?AT(a)*s[t]:0;});
  go("ew_sub_mul",CLOSED,g(NR,2),em::BX,[&]{elem::ew_sub_mul<W>(E);});cmp(o,NR,2,[&](int,int t,int,size_t at){return (AT(a)+P[t]-AT(b))%P[t]*s[t];});
  go("ew_copy",CLOSED,g(NR,2),em::BX,[&]{elem::ew_copy<W>(E);});cmp(o,NR,2,[&](int,int,int,size_t at){return AT(a);});
  { std::vector<uint32_t> n(2*NQ*4); for(size_t i=1;i<n.size();i+=4)n[i]=~0u; W*x=(W*)o.base; memcpy(x,a.base,cs*4); x[5]^=1;x[N+7]^=1;x[N+900]^=1;x[ps+2*N+N-1]^=1; EwArgs C=E;C.a=a;C.b=o;C.out.base=n.data();C.rs.np=0;C.sub=2;
    go("ew_diff",OPEN,g(NQ,2),em::BX,[&]{elem::ew_diff<W>(C);}); const uint32_t w[2*NQ][3]={{1,5,6},{2,7,901},{0,~0u,0},{0,~0u,0},{0,~0u,0},{1,N-1,N}}; long e=0;for(int i=0;i<2*NQ;++i)for(int j=0;j<3;++j)e+=n[4*i+j]!=w[i][j];rep("counts",e); }
  EwManyArgs*M=new EwManyArgs{};M->n=1;M->nrows=NQ;M->pr=pr.data();M->out[0]=o.base;M->a[0]=a.base;M->b[0]=b.base;M->c[0]=c.base;
  go("ew_many",CLOSED,g(NQ,1),em::BX,[&]{elem::ew_many<W>(*M);});cmp(o,NQ,1,[&](int,int,int,size_t at){return AT(a)+AT(b)+AT(c);});
  TensorArgs T{};T.out=o;T.d2=o2;T.a0=T.a1=a;T.b0=T.b1=b;T.pr=pr.data();T.npairs=1;T.n=NQ;T.K=1;
  go("tensor",CLOSED,g(NQ,1),em::BX,[&]{em::tensor<W,MM>(T);});cmp(o,NQ,2,[&](int q,int t,int i,size_t at){size_t l=(size_t)t*N+i,h=l+ps;W*x=(W*)a.base,*y=(W*)b.base;return q?((u64)x[l]*y[h]%P[t]+(u64)x[h]*y[l]):(u64)x[l]*y[l];});
  cmp({(W*)o2.base+ps,cs,ps},NQ,1,[&](int,int t,int i,size_t){size_t h=(size_t)t*N+i+ps;return (u64)((W*)a.base)[h]*((W*)b.base)[h];});
  WsumArgs S{};S.out=o;S.src[0]=a;S.src[1]=b;S.src[2]=c;S.w=w3;S.ws=ws3;S.pr=pr.data();S.nsrc=3;S.rowstride=NR;S.n=NQ;S.K=1;
  auto sum=[&](int,int t,int,size_t at){return AT(a)*w3[t]%P[t]+AT(b)*w3[NR+t]%P[t]+AT(c)*w3[2*NR+t]%P[t];};
  go("wsum",CLOSED,g(NQ,1),em::BX,[&]{em::wsum<W,false>(S,nullptr);});cmp(o,NQ,2,sum);
  WsumMultiArgs U{};U.out[0]=o;U.out[1]=o2;for(int j=0;j<3;++j)U.src[j]=S.src[j];for(int j=0;j<2;++j)U.w[j]=w3,U.ws[j]=ws3,U.n[j]=NQ-j;U.pr=pr.data();U.nout=2;U.nsrc=3;U.rowstride=NR;U.K=1;U.nmax=NQ;
  go("wsum_multi",CLOSED,g(NQ,1),em::BX,[&]{em::wsum_multi<W>(U);});cmp(o,NQ,2,sum);cmp(o2,NQ-1,2,sum);
  MdEpiArgs D1{};D1.dst=o;D1.x=a;D1.t=b;D1.binv=s;D1.binvs=ss;D1.pr=pr.data();D1.n=NQ;D1.K=1; std::vector<W> old((W*)o.base,(W*)o.base+cs);
  go("md_epilogue",CLOSED,g(NQ,2),em::BX,[&]{em::md_epilogue<W>(D1);});cmp(o,NQ,2,[&](int,int t,int,size_t at){return old[at]+(AT(a)+P[t]-AT(b))%P[t]*s[t]%P[t];});
  MdEpiToArgs D2{};D2.m=D1;D2.a=c;go("md_epilogue_to",CLOSED,g(NQ,2),em::BX,[&]{em::md_epilogue_to<W>(D2);});cmp(o,NQ,2,[&](int,int t,int,size_t at){return AT(c)+(AT(a)+P[t]-AT(b))%P[t]*s[t]%P[t];});
  old.assign((W*)o.base,(W*)o.base+cs); AddConstArgs C{};C.x=o;C.k=s;C.pr=pr.data();C.n=NQ;C.K=1;go("add_const",CLOSED,g(NQ,1),em::BX,[&]{em::add_const<W>(C);});cmp(o,NQ,1,[&](int,int t,int,size_t at){return (u64)old[at]+s[t];});
  MulTableArgs L{};L.out=o;L.in=a;L.t=tb;L.pr=pr.data();L.n=NQ;L.K=1;auto prod=[&](int t,int i,size_t at){return AT(a)*tb[(size_t)t*N+i]%P[t];};
  go("mul_table",CLOSED,g(NQ,2),em::BX,[&]{em::mul_table<W,MM>(L);});cmp(o,NQ,2,[&](int,int t,int i,size_t at){return prod(t,i,at);});
  MulAddArgs K{};K.m=L;K.y=b;go("mul_add",CLOSED,g(NQ,2),em::BX,[&]{em::mul_add<W,MM>(K);});cmp(o,NQ,2,[&](int,int t,int i,size_t at){return AT(b)+prod(t,i,at);});
}

static void transforms(){
  used=0; W*x=al(NR),*src=al(NR),*ex=al(NR),*eo=al(NR); fill(x,NR);fill(src,NR);fill(ex,NR);fill(eo,NR); std::vector<W> x0(x,x+NR*N),e0(eo,eo+NR*N),a(NR*N),e(NR*N); std::vector<W> f,fs,iv,is; W ni[NR],nis[NR],s[NR],ss[NR];
  for(int t=0;t<NR;++t){Tab T=tab(P[t],16);f.insert(f.end(),T.f.begin(),T.f.end());fs.insert(fs.end(),T.fs.begin(),T.fs.end());iv.insert(iv.end(),T.i.begin(),T.i.end());is.insert(is.end(),T.is.begin(),T.is.end());ni[t]=T.ninv;nis[t]=sh(ni[t],t);s[t]=99+t;ss[t]=sh(s[t],t);}
  uint32_t roff[NR]={0,1,2,3}; decltype(NttArgs::rprime) rp=nullptr; static std::remove_const_t<std::remove_pointer_t<decltype(NttArgs::rprime)>> id[NR]={0,1,2,3}; rp=id;
  NttArgs T{};T.base=x;T.roff=roff;T.rprime=rp;T.fw=f.data();T.fws=fs.data();T.iw=iv.data();T.iws=is.data();T.pr=pr.data();T.nrows=NR;T.snum=T.xnum=1;T.lazy=2;
  // the transform kernels: the words are the same kernel's with the data open; inverse passes also read out of place
  auto t1=[&](const char*nm,int bx,int thr,bool fwd,std::function<void(NttArgs)> k){ for(int form=0;form<2;++form)for(int flag=0;flag<(fwd?2:1);++flag){ NttArgs A=T; if(fwd&&form){A.epi=2;A.eout=eo;A.ex=ex;A.es=s;A.ess=ss;} if(!fwd&&form){A.src=src;A.soff=roff;} A.chunk=flag?ntt::NTT_TRIG:0; dim3 g{(unsigned)bx,NR,1};
     auto reset=[&]{memcpy(x,x0.data(),NR*N*4);memcpy(eo,e0.data(),NR*N*4);}; reset(); go(nm,OPEN,g,thr,[&]{k(A);}); memcpy(a.data(),x,NR*N*4);memcpy(e.data(),eo,NR*N*4); reset(); go(nm,CLOSED,g,thr,[&]{k(A);},!fwd||flag); if(fwd&&!flag)rep("no trigger without the flag",trigs_!=0); rep("words",memcmp(a.data(),x,NR*N*4)!=0||memcmp(e.data(),eo,NR*N*4)!=0);} };
  const int rd=ntt::ROWS_D,rq=ntt::ROWS_Q;
  // PC_TUNE_COLS32: 32-column blocks give the 16-column passes' words, wait and trigger; the rescale's too (ndrop 2, the sources in rows 3 and 2)
  T.ninv=ni;T.ninvs=nis;
  auto c32=[&](const char*nm,bool dep,std::function<void(NttArgs)> k16,std::function<void(NttArgs)> k32,NttArgs A){ for(int form=0;form<(dep?2:1);++form){ if(form){A.src=src;A.soff=roff;}
     memcpy(x,x0.data(),NR*N*4);go(nm,OPEN,dim3{16,(unsigned)A.nrows,1},256,[&]{k16(A);});memcpy(a.data(),x,NR*N*4); memcpy(x,x0.data(),NR*N*4);go(nm,CLOSED,dim3{8,(unsigned)A.nrows,1},512,[&]{k32(A);});rep("words",memcmp(a.data(),x,NR*N*4)!=0);rep("something written",memcmp(x0.data(),x,NR*N*4)==0); } };
  c32("ntt_fwd_cols_d<2, 32>",true,[](NttArgs A){ntt::ntt_fwd_cols_d<2>(A);},[](NttArgs A){ntt::ntt_fwd_cols_d<2,32>(A);},T);
  c32("ntt_fwd_cols_d<1, 32>",true,[](NttArgs A){ntt::ntt_fwd_cols_d<1>(A);},[](NttArgs A){ntt::ntt_fwd_cols_d<1,32>(A);},T);
  c32("ntt_inv_cols_d<1, 32>",false,[](NttArgs A){ntt::ntt_inv_cols_d<1>(A);},[](NttArgs A){ntt::ntt_inv_cols_d<1,32>(A);},T);
  {NttArgs A=T;A.nrows=2; RescaleArgs R{};R.top=3;R.ndrop=2;R.pr=pr.data();R.A=R.B=s;R.As=R.Bs=ss;R.qam=R.qbm=ni; c32("cols_rs_d<2, 32>",false,[=](NttArgs A){rescale::cols_rs_d<MM,2>(A,R);},[=](NttArgs A){rescale::cols_rs_d<MM,2,32>(A,R);},A);}
  // the paired row passes (NTT_HALVES: rows t and t + NR / 2 of one prime); PC_TUNE_DEP launches them dependent whatever their DEP / TRIG says
  static std::remove_const_t<std::remove_pointer_t<decltype(NttArgs::rprime)>> half[NR]={0,1,0,1};
  auto pair=[&](const char*nm,bool fwd,bool trig,std::function<void(NttArgs)> k){ for(int form=0;form<(fwd?1:2);++form){ NttArgs A=T;A.rprime=half;A.lazy=2|NTT_HALVES; if(form){A.src=src;A.soff=roff;} dim3 g{(unsigned)(256/rd),NR/2,1};
     memcpy(x,x0.data(),NR*N*4);go(nm,OPEN,g,32*rd,[&]{k(A);});memcpy(a.data(),x,NR*N*4); memcpy(x,x0.data(),NR*N*4);go(nm,CLOSED,g,32*rd,[&]{k(A);},trig);rep("words",memcmp(a.data(),x,NR*N*4)!=0); } };
  pair("ntt_fwd_rows_p",true,false,[](NttArgs A){ntt::ntt_fwd_rows_p<2,false>(A);}); pair("ntt_fwd_rows_p trig",true,true,[](NttArgs A){ntt::ntt_fwd_rows_p<2,true>(A);});
  pair("ntt_inv_rows_p dep",false,true,[](NttArgs A){ntt::ntt_inv_rows_p<2,true>(A);}); pair("ntt_inv_rows_p",false,true,[](NttArgs A){ntt::ntt_inv_rows_p<2,false>(A);});
  t1("ntt_fwd_rows",32,256,true,[](NttArgs A){ntt::ntt_fwd_rows<W,2>(A);}); t1("ntt_fwd_rows_d",256/rd,32*rd,true,[](NttArgs A){ntt::ntt_fwd_rows_d<2, 10, ntt::ROWS_EXT>(A);});
  t1("ntt_fwd_rows_q",256/rq,16*rq,true,[](NttArgs A){ntt::ntt_fwd_rows_q<2,4>(A);}); t1("ntt_fwd_rows_fp",256/rq,16*rq,true,[](NttArgs A){ntt::ntt_fwd_rows_fp<2,ntt::ROWS_Q>(A);});
  t1("ntt_inv_rows",32,256,false,[](NttArgs A){ntt::ntt_inv_rows<W,1>(A);}); t1("ntt_inv_rows_d",256/rd,32*rd,false,[](NttArgs A){ntt::ntt_inv_rows_d<1, 10, true>(A);});
  t1("ntt_inv_rows_q",256/rq,16*rq,false,[](NttArgs A){ntt::ntt_inv_rows_q<1,4>(A);}); t1("ntt_inv_rows_fp",256/rq,16*rq,false,[](NttArgs A){ntt::ntt_inv_rows_fp<2,ntt::ROWS_Q>(A);});
}
// the one-launch conversion and rescale (ntt_slab.cuh) and the middle of a key switch (ks_mid.cuh)
static void merged(){
  used=0; W*x=al(2*NR),*y=al(2*NR),*mu=al(NR),*c0=al(NR),*c1=al(NR),*kb=al(NR),*ka=al(NR),*out=al(2*NR); const size_t all=used; fill(D,all/N);
  std::vector<W> start(D,D+all),open(all); std::vector<W> f,fs,iv,is; W ni[NR],nis[NR],c[NR],cs[NR],qa[NR]; uint32_t roff[8]={0,1,2,3,4,5,6,7}; int id[8]={0,1,2,3,0,1,2,3};
  for(int t=0;t<NR;++t){Tab T=tab(P[t],16);f.insert(f.end(),T.f.begin(),T.f.end());fs.insert(fs.end(),T.fs.begin(),T.fs.end());iv.insert(iv.end(),T.i.begin(),T.i.end());is.insert(is.end(),T.is.begin(),T.is.end());ni[t]=T.ninv;nis[t]=sh(ni[t],t);c[t]=99+t;cs[t]=sh(c[t],t);qa[t]=P[3]%P[t];}
  auto twice=[&](const char*nm,dim3 g,int thr,std::function<void()> k){ memcpy(D,start.data(),all*4);go(nm,OPEN,g,thr,k);memcpy(open.data(),D,all*4); memcpy(D,start.data(),all*4);go(nm,CLOSED,g,thr,k);rep("words",memcmp(open.data(),D,all*4)!=0);rep("something written",memcmp(start.data(),D,all*4)==0); };
  ConvNttArgs A{}; for(NttArgs*n:{&A.inv,&A.fwd}){n->fw=f.data();n->fws=fs.data();n->iw=iv.data();n->iws=is.data();n->ninv=ni;n->ninvs=nis;n->pr=pr.data();n->lazy=2|NTT_HALVES;} A.inv.base=x;A.fwd.base=y;
  // a rescale by the last row of two polynomials
  int kept[6]={0,1,2,0,1,2},top[2]={3,3}; uint32_t ko[6]={0,1,2,4,5,6},to[2]={3,7}; ConvNttArgs R=A; R.kind=1;R.njobs=2;R.ns=1;R.nt=3;R.rs.top=3;R.rs.ndrop=1;R.rs.ca=R.rs.cb=1;R.rs.A=c;R.rs.As=cs;R.rs.B=c;R.rs.Bs=cs;R.rs.qam=R.rs.qbm=qa;R.rs.nrows=3;R.inv.roff=to;R.inv.rprime=top;R.inv.nrows=2;R.fwd.roff=ko;R.fwd.rprime=kept;R.fwd.nrows=6;
  twice("slab_k rescale",{128,2,1},512,[&]{slab::slab_k<MM,2,1,2,true>(R,1);}); twice("slab_k rescale, 8 columns",{32,2,1},512,[&]{slab::slab_k<MM,2,1,8,false>(R,1);});
  // two sources to two targets, nearest quotient
  alignas(8) W pool[64]={}; W*p=pool; for(int z=0;z<2;++z)for(int i=0;i<2;++i)*p++=i; for(int i=0;i<2;++i)*p++=1; for(int z=0;z<2;++z)for(int t=2;t<4;++t)*p++=t; for(int i=0;i<2;++i)for(int t=2;t<4;++t)*p++=P[1-i]%P[t]; while((uintptr_t)p&7)++p;
  for(int i=0;i<2;++i){double r=1.0/(double)P[i];memcpy(p,&r,8);p+=2;} for(int t=2;t<4;++t)*p++=(P[0]%P[t])*(P[1]%P[t])%P[t]; while((uintptr_t)p&7)++p; for(int i=0;i<2;++i){u64 r=(1ull<<59)/P[i];memcpy(p,&r,8);p+=2;}
  BconvJob J{};J.nsrc=J.ntgt=2;J.exact=1;J.split=1; ConvNttArgs V=A; V.njobs=1;V.ns=V.nt=2;V.jobs=&J;V.pool=pool;V.inv.roff=V.fwd.roff=roff;V.inv.rprime=id;V.fwd.rprime=id+2;V.inv.nrows=V.fwd.nrows=2;
  twice("slab_k conversion",{64,1,1},512,[&]{slab::slab_k<MM,2,0,4,true>(V,1);});
  // ks_cols.cuh and the row passes of its order
  twice("ks_cols",{128,1,1},512,[&]{kscol::ks_cols<MM,2,512,true>(V,KsArgs{},0);}); twice("ks_cols, two blocks a SM",{128,1,1},256,[&]{kscol::ks_cols<MM,2,256,false>(V,KsArgs{},0);});
  {NttArgs I=V.inv,O=V.fwd;I.snum=O.xnum=1;O.chunk=ntt::NTT_TRIG;O.eout=out;O.ex=c0;O.es=c;O.ess=cs;I.soff=roff;I.src=c1;const dim3 g{(unsigned)(256/ntt::ROWS_D),2,1};const int th=32*ntt::ROWS_D;
   twice("inv_rows_tile",g,th,[&]{ksmid::inv_rows_tile<8>(I);}); twice("fwd_rows_tile",g,th,[&]{ksmid::fwd_rows_tile<2,false,8>(O);}); O.epi=2;twice("fwd_rows_tile, epilogue 2",g,th,[&]{ksmid::fwd_rows_tile<2,false,8>(O);}); O.epi=5;twice("fwd_rows_tile, epilogue 5",g,th,[&]{ksmid::fwd_rows_tile<2,true,8>(O);});{dim3 h=g;h.x=256/ntt::ROWS_Q;twice("fwd_rows_lin_t",h,16*ntt::ROWS_Q,[&]{ntt::fwd_rows_lin_t<2,1>(O);});}}
  // the middle: one digit and two, onto the output and not, with the special row's inverse and without
  uint32_t rows[NR]={0,1,2,3},k=5; int32_t dig[NR]={0,0,0,-1}; W pm[NR],pms[NR]; for(int t=0;t<NR;++t)pm[t]=P[3]%P[t],pms[t]=sh(pm[t],t); const void*tb[1]={kb},*ta[1]={ka};
  KsArgs K{};K.c1=c1;K.c0=c0;K.modup=mu;K.out0=out;K.out1=out+NR*N;K.kb=tb;K.ka=ta;K.autok=&k;K.rows=rows;K.digit_of=dig;K.pmod=pm;K.pmods=pms;K.pr=pr.data();K.K=K.R=K.ndig=1;K.nq=NQ;K.nrows=NR;
  for(int onto:{0,(int)KS_ACC})for(int inv:{0,1}){KsArgs Q=K;Q.c0_mode=1|onto;twice(onto?"ks_mid onto":"ks_mid",{(unsigned)(256/ntt::ROWS_D),NR,1},32*ntt::ROWS_D,[&]{ksmid::ks_mid<MM,2,true>(A.fwd,Q,0,inv,0,nullptr);});Q.ndig=2;twice(onto?"ks_mid several onto":"ks_mid several",{(unsigned)(256/ntt::ROWS_D),NR,1},32*ntt::ROWS_D,[&]{ksmid::ks_mid<MM,2,false>(A.fwd,Q,0,inv,0,nullptr);});}
  {KsArgs Q=K;const uint32_t one=1;Q.autok=&one;twice("ks_mid with the dropped rows",{(unsigned)(256/ntt::ROWS_D),NR,1},32*ntt::ROWS_D,[&]{ksmid::ks_mid<MM,2,true>(A.fwd,Q,0,1,NQ,pm);});}
  // ks_mid_t.cuh: the same launch by 4-byte accesses, and the last pass with epilogue 5
  {const dim3 gt{(unsigned)(256/ntt::ROWS_Q),NR,1};const int tq=16*ntt::ROWS_Q;
   for(int onto:{0,(int)KS_ACC})for(int inv:{0,1}){KsArgs Q=K;Q.c0_mode=1|onto;twice(onto?"ks_mid_t onto":"ks_mid_t",gt,tq,[&]{ksmid::ks_mid_t<MM,2,1,1>(A.fwd,Q,0,inv,0,nullptr);});twice("ks_mid_t, factors",gt,tq,[&]{ksmid::ks_mid_t<MM,2,1,2>(A.fwd,Q,0,inv,0,nullptr);});Q.ndig=2;twice(onto?"ks_mid_t two digits onto":"ks_mid_t two digits",gt,tq,[&]{ksmid::ks_mid_t<MM,2,2,1>(A.fwd,Q,0,inv,0,nullptr);});twice("ks_mid_t two digits, both halves",gt,tq,[&]{ksmid::ks_mid_t<MM,2,2,1,true>(A.fwd,Q,0,inv,0,nullptr);});}
   KsArgs Q=K;const uint32_t one=1;Q.autok=&one;twice("ks_mid_t with the dropped rows",gt,tq,[&]{ksmid::ks_mid_t<MM,2,1,1>(A.fwd,Q,0,1,NQ,pm);});}
  {KsArgs Q=K;Q.ndig=2;Q.c0_mode=1;emu_smem=run_smem;
   // its keys are setup constants, asked for before the wait: a copy of them outside the mapping
   W*const kc=(W*)aligned_alloc(64,2*(size_t)NR*N*4);memcpy(kc,kb,NR*N*4);memcpy(kc+NR*N,ka,NR*N*4);const void*tc[1]={kc},*uc[1]={kc+NR*N};KsArgs B=Q;B.kb=tc;B.ka=uc;B.key_digit_stride=0;twice("ks_mid_bulk",{(unsigned)(256/ntt::ROWS_D),NR,1},32*ntt::ROWS_D,[&]{ksmid::ks_mid_bulk<MM,2,6,true>(A.fwd,B,0,1,0,nullptr);});twice("ks_mid four by four",{(unsigned)(256/ntt::ROWS_D),NR,1},32*ntt::ROWS_D,[&]{ksmid::ks_mid<MM,2,false,6,true>(A.fwd,Q,0,3,0,nullptr);});}
}
int main(){ D=(W*)mmap(nullptr,DW*4,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
  static char st[65536]; stack_t alt{};alt.ss_sp=st;alt.ss_size=sizeof st;sigaltstack(&alt,nullptr); struct sigaction sa{};sa.sa_sigaction=segv;sa.sa_flags=SA_SIGINFO|SA_ONSTACK;sigaction(SIGSEGV,&sa,nullptr);
  for(int i=0;i<NR;++i){P.push_back(below(28,i));pr.push_back(pcst(P[i]));} dots(); elements(); transforms(); merged(); printf("bad %ld\n",bad); return bad!=0; }
