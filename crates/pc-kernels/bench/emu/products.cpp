// mmfast.cuh, pcmmfast.cuh, ccmmfast.cuh on the host: transforms against textbook ones, the other ops against the kernels of
// pcmm.cuh / ccmm.cuh (31-bit primes and extreme words included).
#include "shim.h"
#include "k/args.cuh"
#include "k/ccmmfast.cuh"
#include "host.h"
using namespace pc; using mmf::u32;
static long bad=0; static W* al(size_t w){return (W*)aligned_alloc(256,(w*4+255)/256*256);}
static void rep(const char*nm,long e){printf("%-40s %ld wrong\n",nm,e);bad+=e;fflush(stdout);}
struct Pr{std::vector<u64> p;}; 
static void fill(W*x,size_t n,u64 p){for(size_t i=0;i<n;++i){u64 r=rnd();x[i]=(r&15)==0?p-1:(r&15)==1?0:(r&15)==2?p/2:(r&15)==3?p/2+1:(r>>8)%p;}}
static long cmp(const W*a,const W*b,size_t n){long e=0;for(size_t i=0;i<n;++i)e+=a[i]!=b[i];return e;}
template<class A> static void setp(A&a,const std::vector<u64>&P){for(size_t i=0;i<P.size();++i)a.p[i]=P[i],a.mu[i]=(u64)(((u128)1<<64)/P[i]);}
#define RUN(gx,gy,gz,th,...) run({(unsigned)(gx),(unsigned)(gy),(unsigned)(gz)},th,[&]{__VA_ARGS__;})
static void ntts(int lg,const std::vector<u64>&P,int i0,int count,const char*nm){ int n=1<<lg,np=P.size(); std::vector<W> f,fs,iv,is; std::vector<Tab> T; mmf::NttF F{}; u32 p5[5]; u64 mu5[5]; u32 ni[5];
  for(int i=0;i<np;++i){Tab t=tab(P[i],lg);t.is[0]=((u64)((u64)t.i[1]*t.ninv%P[i])<<32)/P[i];f.insert(f.end(),t.f.begin(),t.f.end());fs.insert(fs.end(),t.fs.begin(),t.fs.end());iv.insert(iv.end(),t.i.begin(),t.i.end());is.insert(is.end(),t.is.begin(),t.is.end());T.push_back(t);p5[i]=P[i];mu5[i]=(u64)(((u128)1<<64)/P[i]);ni[i]=t.ninv;}
  W*tf=al(f.size()),*ts=al(f.size()),*ti=al(f.size()),*tis=al(f.size());memcpy(tf,f.data(),4*f.size());memcpy(ts,fs.data(),4*f.size());memcpy(ti,iv.data(),4*f.size());memcpy(tis,is.data(),4*f.size());
  size_t w=(size_t)n*count;W*x=al(w),*y=al(w),*z=al(w);for(int k=0;k<count;++k)fill(x+(size_t)k*n,n,P[(k/i0)%np]);
  for(int inv=0;inv<2;++inv){memcpy(y,x,4*w);memcpy(z,x,4*w);for(int k=0;k<count;++k)inv?intt_ref(y+(size_t)k*n,T[(k/i0)%np],P[(k/i0)%np]):ntt_ref(y+(size_t)k*n,T[(k/i0)%np],P[(k/i0)%np]);
   F.x=z;F.tw=inv?ti:tf;F.tws=inv?tis:ts;F.n=n;F.i0=i0;F.np=np;if(!mmf::consts(F.k,p5,mu5,inv?ni:nullptr,np)){printf("consts\n");exit(2);}
   if(n==64){if(inv)RUN((count+255)/256,1,1,256,mmf::small_k<true>(F,count));else RUN((count+255)/256,1,1,256,mmf::small_k<false>(F,count));}
   else if(n==8192){if(inv)RUN(count,1,1,256,(mmf::piece_k<13,true>(F)));else RUN(count,1,1,256,(mmf::piece_k<13,false>(F)));}
   else if(n==4096){if(inv)RUN(count,1,1,256,(mmf::piece_k<12,true>(F)));else RUN(count,1,1,256,(mmf::piece_k<12,false>(F)));}
   else{ if(inv){RUN(count*16,1,1,256,(mmf::piece_k<12,true>(F)));RUN(16,count,1,256,(mmf::top_k<4,true>(F)));}else{RUN(16,count,1,256,(mmf::top_k<4,false>(F)));RUN(count*16,1,1,256,(mmf::piece_k<12,false>(F)));}}
   char b[80];sprintf(b,"%s n %d %s",nm,n,inv?"inverse":"forward");rep(b,cmp(y,z,w)); }
}
int main(){ u64 q0=below(28,0),q1=below(28,3),q2=below(27,1),q3=below(27,2),PP=below(31,0); std::vector<u64> P3{q0,q1,PP},P5{q0,q1,q2,q3,PP},Pb{below(31,1),below(31,2),PP};
 printf("primes %lu %lu %lu %lu %lu\n",q0,q1,q2,q3,PP);
 ntts(16,P3,1,6,"pcmm");ntts(12,P3,2,12,"pcmm");ntts(12,Pb,2,12,"pcmm 31-bit");ntts(16,P5,1,5,"ccmm");ntts(13,P5,2,20,"ccmm");ntts(6,{q0,q1,q2,q3},256,2048,"ccmm");ntts(6,{q1},300,300,"ccmm one prime");
 // PCMM ops against pcmm.cuh's kernels
 for(int ns:{3,4}){ PcmmArgs A{};A.op=PCMM_IN_RESCALE;A.n=N;A.i4=ns;setp(A,{q0,q1,q2,q3});W*y=al(8*N),*a=al(4*N),*b=al(4*N);for(int i=0;i<8;++i)fill(y+i*N,N,A.p[i%4]);for(int i=0;i<3;++i)A.c[i]=pw(q3,A.p[i]-2,A.p[i]);for(int i=0;i<2;++i)A.c[3+i]=pw(q2,A.p[i]-2,A.p[i]);
  A.y=y;A.x=a;RUN(256,2,1,256,pcmm::in_rescale_k<W>(A)); pcmmf::Rescale R{};for(int i=0;i<4;++i)R.p[i]=A.p[i],R.m[i]=(1ull<<32)/A.p[i];for(int i=0;i<5;++i)R.c[i]=A.c[i],R.cs[i]=mmf::companion(A.c[i],A.p[i<3?i:i-3]);for(int i=0;i<3;++i)R.d3[i]=q3%A.p[i];for(int i=0;i<2;++i)R.d2[i]=q2%A.p[i];
  A.x=b;RUN(64,2,1,256,pcmmf::in_rescale_k<W>(A,R,ns));rep("in_rescale",cmp(a,b,4*N)); }
 for(auto&P:{P3,Pb}){ const int n=4096,outs=4,nl=8,polys=outs*nl; PcmmArgs A{};setp(A,P);A.n=n; W*x=al(2*polys*n),*a=al(6*polys*n),*b=al(6*polys*n);for(int j=0;j<2;++j)fill(x+j*polys*n,polys*n,P[j]);
  A.op=PCMM_KS_DIGITS;A.count=polys;A.c[0]=pw(P[1]%P[0],P[0]-2,P[0]);A.c[1]=pw(P[0]%P[1],P[1]-2,P[1]);A.y=x;A.x=a;RUN(16,polys,1,256,pcmm::ks_digits_k(A));u32 c[3]={A.c[0],A.c[1],0};mmf::Consts K;mmf::consts(K,A.p,A.mu,c,3);A.x=b;RUN(4,polys,1,256,pcmmf::ks_digits_k(A,K));rep("pcmm ks_digits",cmp(a,b,6*polys*n));
  W*key=al(12*nl*n);for(int i=0;i<12*nl;++i)fill(key+i*n,n,P[(i/2)%3]);for(int i=0;i<6*polys;++i)for(int k=0;k<n;k+=3)a[i*n+k]=P[(i/polys)%3]-1;for(int k=0;k<n;k+=6)for(int i=0;i<12*nl;++i)key[i*n+k]=P[(i/2)%3]-1;
  W*c1=al(6*outs*n),*c2=al(6*outs*n);A.i0=outs;A.i1=nl;A.y=a;A.z=key;A.x=c1;RUN(16,outs,3,256,pcmm::ks_mac_k(A));A.x=c2;RUN(4,outs,3,256,pcmmf::ks_mac_k(A));rep("pcmm ks_mac",cmp(c1,c2,6*outs*n));
  for(int i=0;i<6;++i)fill(c1+i*outs*n,outs*n,P[i%3]);A.c[0]=pw(P[2]%P[0],P[0]-2,P[0]);A.c[1]=pw(P[2]%P[1],P[1]-2,P[1]);c[0]=A.c[0];c[1]=A.c[1];mmf::consts(K,A.p,A.mu,c,3);A.y=c1;A.x=a;RUN(16,outs,2,256,pcmm::mod_down_k(A));A.x=b;RUN(4,outs,2,256,pcmmf::mod_down_k(A,K));rep("pcmm mod_down",cmp(a,b,4*outs*n)); }
 for(int lr:{5,3}){ int lnp=12-lr; PcmmArgs A{};setp(A,P3);A.i2=1<<lr;A.i3=1<<lnp;A.count=16<<lr;A.i0=A.count+7;A.i1=5; W*ka=al(3*N),*a=al((size_t)2*A.i0*4096),*b=al((size_t)2*A.i0*4096);for(int i=0;i<3;++i)fill(ka+i*N,N,P3[i]);memset(a,1,(size_t)8*A.i0*4096);memset(b,1,(size_t)8*A.i0*4096);A.y=ka;A.x=a;RUN(16,A.count,2,256,pcmm::mlwe_a_k(A));A.x=b;RUN(16,1<<lr,2,256,pcmmf::mlwe_a_k(A,lr,lnp));rep("mlwe_a",cmp(a,b,(size_t)2*A.i0*4096));
  W*c1=al((size_t)2*A.count*4096),*c2=al((size_t)2*A.count*4096);A.y=a;A.x=c1;RUN(16,A.count,2,256,pcmm::pack_c_k(A));A.x=c2;RUN(A.count,2,1,256,pcmmf::pack_c_k(A,lr,lnp));rep("pack_c",cmp(c1,c2,(size_t)2*A.count*4096)); }
 for(int cols:{16,128,4096}){ PcmmArgs A{};setp(A,Pb);A.i0=192;A.i1=cols;size_t c=(size_t)2*192*cols;W*x=al(c),*a=al(c),*b=al(c);for(int i=0;i<2;++i)fill(x+i*c/2,c/2,Pb[i]);A.y=x;A.x=a;
   for(unsigned y=0;y<8;++y); blockDim.y=8; auto old=[&]{int t=threadIdx.x;threadIdx.y=t/32;threadIdx.x=t%32;pcmm::digits_k(A);threadIdx.x=t;}; (void)old;
   // the old kernel as its formula
   for(size_t pi=0;pi<2;++pi)for(size_t r=0;r<192;++r)for(size_t cc=0;cc<cols;++cc){int64_t v=pcmm::centered(x[(pi*192+r)*cols+cc],A.p[pi]);for(int t=0;t<4;++t){int64_t q=((v%256)+256)%256;if(q>127)q-=256;((int8_t*)a)[t*c+(pi*cols+cc)*192+r]=q;v=(v-q)/256;}}
   A.x=b;RUN((cols+63)/64,3,2,256,pcmmf::digits_k(A));rep("pcmm digits",cmp(a,b,c)); }
 for(auto&P:{P3,Pb})for(int E=4;E<=7;++E){ PcmmArgs A{};setp(A,P);A.i0=6;A.i1=2;A.i2=9;A.i3=1024;A.i4=E;size_t c=6*2048;W*g=al(E*c),*a=al(2*9*1024),*b=al(2*9*1024);for(size_t i=0;i<E*c;++i)g[i]=rnd()%5==0?0x80000000u:rnd()%5==0?0x7fffffffu:(u32)rnd();memset(a,0,8*9*1024);memset(b,0,8*9*1024);A.y=g;A.x=a;RUN((c+255)/256,1,1,256,pcmm::recombine_k(A));A.x=b;
   if(E==4)RUN((c+1023)/1024,1,1,256,pcmmf::recombine_k<4>(A));if(E==5)RUN((c+1023)/1024,1,1,256,pcmmf::recombine_k<5>(A));if(E==6)RUN((c+1023)/1024,1,1,256,pcmmf::recombine_k<6>(A));if(E==7)RUN((c+1023)/1024,1,1,256,pcmmf::recombine_k<7>(A));rep("pcmm recombine",cmp(a,b,2*9*1024)); }
 // the seven digits of x mod q0 q1: every byte sum gives both residues back; W x on them = W x mod q_i
 for(auto&P:{P3,std::vector<u64>{below(28,1),q0},std::vector<u64>{below(27,0),q0}})for(int cols:{16,128}){ const int rows=192; PcmmArgs A{};setp(A,P);A.i0=rows;A.i1=cols;size_t c=(size_t)rows*cols;W*x=al(2*c);int8_t*d=(int8_t*)al(2*c);for(int i=0;i<2;++i)fill(x+i*c,c,P[i]);
   u64 Q=P[0]*P[1];for(int k=0;k<(int)c;k+=5){u64 half=0x7f7f7f7f7f7f7full,v=k%3==0?half:k%3==1?half+1:Q-1;if(v<Q)x[k]=v%P[0],x[c+k]=v%P[1];}
   pcmmf::Joint J{(u32)P[0],(u32)P[1],0,(u32)pw(P[0]%P[1],P[1]-2,P[1]),0,Q};J.up=(P[0]+P[1]-1)/P[1]*P[1];J.invs=mmf::companion(J.inv,P[1]);A.y=x;A.x=d;memset(d,99,8*c);RUN((cols+63)/64,3,1,256,pcmmf::digits7_k(A,J));
   long e=0;for(int r=0;r<rows;++r)for(int cc=0;cc<cols;++cc){__int128 v=0;for(int t=6;t>=0;--t)v=v*256+d[t*c+(size_t)cc*rows+r];for(int i=0;i<2;++i)e+=(u64)(((v%(__int128)P[i])+P[i])%P[i])!=x[i*c+(size_t)r*cols+cc];}for(size_t k=7*c;k<8*c;++k)e+=d[k]!=99;rep("pcmm digits7",e); }
 for(auto&P:{P3,Pb})for(int E=7;E<=10;++E){ PcmmArgs A{};setp(A,P);const int rc=6,cols=512;A.i0=rc;A.i1=2;A.i2=9;A.i3=cols;A.i4=E;size_t c=(size_t)rc*cols;W*g=al(E*c),*a=al(2*9*cols),*b=al(2*9*cols);for(size_t i=0;i<E*c;++i)g[i]=rnd()%5==0?0x80000000u:rnd()%5==0?0x7fffffffu:(u32)rnd();for(int k=0;k<E*cols;++k)g[k]=0x80000000u,g[E*cols+k]=0x7fffffffu;memset(a,1,8*9*cols);memset(b,1,8*9*cols);
   for(int pi=0;pi<2;++pi)for(int r=0;r<rc;++r)for(int k=0;k<cols;++k){__int128 v=0;for(int t=E-1;t>=0;--t)v=v*256+(int32_t)g[((size_t)r*E+t)*cols+k];a[((size_t)pi*9+2+r)*cols+k]=(u32)(((v%(__int128)P[pi])+P[pi])%P[pi]);}
   A.y=g;A.x=b;const int G=(c+1023)/1024;if(E==7)RUN(G,1,1,256,pcmmf::recombine7_k<7>(A));if(E==8)RUN(G,1,1,256,pcmmf::recombine7_k<8>(A));if(E==9)RUN(G,1,1,256,pcmmf::recombine7_k<9>(A));if(E==10)RUN(G,1,1,256,pcmmf::recombine7_k<10>(A));rep("pcmm recombine7",cmp(a,b,2*9*cols)); }
 // the pack-back key switch: KS_FWD + KS_INV against digits, transforms, dot, inverse transforms
 for(auto&P:{P3,Pb,std::vector<u64>{below(28,0),below(28,1),PP}})for(int g:{1,4,5}){ const int n=4096,outs=2,nl=9,polys=outs*nl;PcmmArgs A{};setp(A,P);A.n=n;std::vector<W> f,fs,iv,is;std::vector<Tab> T;u32 ni[3];
  for(int i=0;i<3;++i){Tab t=tab(P[i],12);t.is[0]=((u64)((u64)t.i[1]*t.ninv%P[i])<<32)/P[i];f.insert(f.end(),t.f.begin(),t.f.end());fs.insert(fs.end(),t.fs.begin(),t.fs.end());iv.insert(iv.end(),t.i.begin(),t.i.end());is.insert(is.end(),t.is.begin(),t.is.end());T.push_back(t);ni[i]=t.ninv;}
  W*tw=al(6*n),*ti=al(3*n),*tis=al(3*n);memcpy(tw,f.data(),12*n);memcpy(tw+3*n,fs.data(),12*n);memcpy(ti,iv.data(),12*n);memcpy(tis,is.data(),12*n);
  W*x=al(2*polys*n),*key=al(12*nl*n),*D=al(6*polys*n),*a=al(6*outs*n),*b=al(6*outs*n),*pt=al(6*polys*n);for(int j=0;j<2;++j){fill(x+j*polys*n,polys*n,P[j]);for(int k=0;k<n;++k)x[j*polys*n+k]=P[j]-1;}for(int i=0;i<12*nl;++i){fill(key+i*n,n,P[(i/2)%3]);for(int k=0;k<n;k+=6)key[i*n+k]=P[(i/2)%3]-1;}
  A.c[0]=pw(P[1]%P[0],P[0]-2,P[0]);A.c[1]=pw(P[0]%P[1],P[1]-2,P[1]);A.count=polys;A.y=x;A.x=D;RUN(16,polys,1,256,pcmm::ks_digits_k(A));for(int i=0;i<6*polys;++i)ntt_ref(D+(size_t)i*n,T[(i/polys)%3],P[(i/polys)%3]);
  A.i0=outs;A.i1=nl;A.y=D;A.z=key;A.x=a;RUN(16,outs,3,256,pcmm::ks_mac_k(A));for(int i=0;i<6*outs;++i)intt_ref(a+(size_t)i*n,T[(i/outs)%3],P[(i/outs)%3]);
  u32 c[3]={A.c[0],A.c[1],0};mmf::Consts K;mmf::consts(K,A.p,A.mu,c,3);const int np=(nl+g-1)/g;A.i2=g;A.y=x;A.x=pt;A.tw=tw;RUN(np*3*outs,1,1,256,pcmmf::ks_fwd_k(A,K));
  mmf::NttF F{b,ti,tis,n,outs,3,{}};mmf::consts(F.k,A.p,A.mu,ni,3);RUN(6*outs,1,1,256,pcmmf::ks_inv_k(F,pt,np,6*outs));rep("pcmm ks_fwd + ks_inv",cmp(a,b,6*outs*n)); }
 // CCMM ops against ccmm.cuh's kernels
 { const int n=8192,polys=6; CcmmArgs A{};setp(A,P5);A.n=n;A.count=polys;W*x=al(4*polys*n),*a=al(20*polys*n),*b=al(20*polys*n);for(int j=0;j<4;++j)fill(x+j*polys*n,polys*n,P5[j]);u32 c[5]={};for(int j=0;j<4;++j){u64 h=1;for(int i=0;i<4;++i)if(i!=j)h=h*(P5[i]%P5[j])%P5[j];A.c[j]=c[j]=pw(h,P5[j]-2,P5[j]);}mmf::Consts K;mmf::consts(K,A.p,A.mu,c,5);
  A.y=x;A.x=a;A.s[0]=polys*n;A.s[1]=n;RUN(32,polys,1,256,ccmm::ks_digits_k<u32>(A));A.x=b;RUN(8,polys,1,256,ccmmf::ks_digits_k<u32>(A,K));rep("ccmm ks_digits",cmp(a,b,20*polys*n));
  W*key=al(polys*40*n);for(int i=0;i<polys*40;++i)fill(key+i*n,n,P5[(i/2)%5]);W*c1=al(10*polys*n),*c2=al(10*polys*n);for(int i=0;i<20*polys;++i)for(int k=0;k<n;k+=3)a[i*n+k]=P5[(i/polys)%5]-1;for(int i=0;i<40*polys;++i)for(int k=0;k<n;k+=6)key[i*n+k]=P5[(i/2)%5]-1;
  A.y=a;A.z=key;A.s[0]=40*n;A.x=c1;RUN(32,polys,5,256,ccmm::ks_mac_k(A));A.x=c2;RUN(8,polys,5,256,ccmmf::ks_mac_k(A));rep("ccmm ks_mac",cmp(c1,c2,10*polys*n));
  for(int i=0;i<4;++i)A.c[i]=c[i]=pw(PP%P5[i],P5[i]-2,P5[i]);mmf::consts(K,A.p,A.mu,c,5);for(int i=0;i<10;++i)fill(c1+i*polys*n,polys*n,P5[i%5]);A.y=c1;A.x=a;RUN(32,polys,2,256,ccmm::mod_down_k(A));A.x=b;RUN(8,polys,2,256,ccmmf::mod_down_k(A,K));rep("ccmm mod_down",cmp(a,b,8*polys*n)); }
 { CcmmArgs A{};setp(A,P5);W*x=al(ccmm::COLS);for(int i=0;i<8;++i)fill(x+i*ccmm::COLS/8,ccmm::COLS/8,P5[i%4]);size_t per=2*128*128*64;for(int pr:{0,3}){A.i0=pr;W*a=al(per),*b=al(per);A.y=x;A.x=a;RUN(per/256,1,1,256,ccmm::digits_k(A));A.x=b;RUN(8,256,1,256,ccmmf::digits_k(A));rep("ccmm digits",cmp(a,b,per));}
  size_t gp=(size_t)64*256*256;W*g=al(7*gp),*a=al(4*gp),*b=al(4*gp);for(size_t i=0;i<7*gp;++i)g[i]=(u32)rnd();memset(a,0,16*gp);memset(b,0,16*gp);for(int h=0;h<2;++h){A.i0=1+h;A.i1=h?128:0;A.i2=h?128:0;int nr=h?128:256;A.y=g;A.x=a;RUN(gp*nr/256/256,1,1,256,ccmm::recombine_k(A));A.x=b;RUN(16,nr,1,256,ccmmf::recombine_k(A));}rep("ccmm recombine",cmp(a,b,4*gp)); }
 printf("bad %ld\n",bad);return bad!=0; }
