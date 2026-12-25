// coeffbulk.cuh on the host: grouped weight sums against exact integer arithmetic (clamped, infinite, NaN and half-way
// coefficients, overflow count included).
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "k/coeffbulk.cuh"
#include "host.h"
using namespace pc;
static u64 residue_ref(float f,double S,u64 p,u64&ov){double x=(double)f*S;long long m;if(fabs(x)<9.2e18)m=llrint(x);else{m=x<0?-(1ll<<62):(1ll<<62);++ov;}long long r=m%(long long)p;return r<0?r+p:r;}
int main(){ long bad=0; const int L=3;
 for(int lz=2;lz>=1;--lz) for(int big=0;big<2;++big){ std::vector<u64> P; for(int i=0;i<L;++i)P.push_back(below(lz==2?28:30,i));
  std::vector<Tab> T; std::vector<PrimeConst> pr; std::vector<W> fw,fws; for(u64 p:P){T.push_back(tab(p,16));pr.push_back(pcst(p));fw.insert(fw.end(),T.back().f.begin(),T.back().f.end());fws.insert(fws.end(),T.back().fs.begin(),T.back().fs.end());}
  const int n=big?18:5,m=2; double S=std::ldexp(1.2345,lz==2?55:58); std::vector<std::vector<float>> F(n*m,std::vector<float>(N));
  for(auto&v:F)for(auto&x:v){double u=(double)(int64_t)rnd()/9.3e18;x=u*7e-4*std::pow(2.0,-(double)(rnd()%30));if(rnd()%5==0)x=0; if(big&&rnd()%997==0){int k=rnd()%6;x=k==0?NAN:k==1?INFINITY:k==2?-1e5f:k==3?3e-2f:k==4?-0.7f:-INFINITY;} if(rnd()%9==0)x=std::ldexp((float)(rnd()%4096)+0.5f,0)/S;}
  auto al=[&](size_t w){return (W*)aligned_alloc(64,(w*4+63)/64*64);}; size_t ps=(L+2)*N; std::vector<W*> ct; for(int r=0;r<n;++r){W*c=al(2*ps);for(int a=0;a<2;++a)for(int l=0;l<L;++l)for(int i=0;i<N;++i)c[a*ps+l*N+i]=rnd()%4?rnd()%P[l]:P[l]-1;ct.push_back(c);}
  std::vector<W> want; u64 ov0=0; std::vector<W*> O0; for(int k=0;k<m;++k){W*o=al(2*ps);for(size_t i=0;i<2*ps;++i)o[i]=rnd()%P[(i%ps)/N%L];O0.push_back(o);}
  std::vector<std::vector<u64>> E; for(int k=0;k<m;++k){E.emplace_back(2*L*N,0);for(int r=0;r<n;++r)for(int l=0;l<L;++l){std::vector<W> y(N);for(int i=0;i<N;++i)y[i]=residue_ref(F[k*n+r][i],S,P[l],ov0);ntt_ref(y.data(),T[l],P[l]);for(int a=0;a<2;++a)for(int i=0;i<N;++i){u64&e=E[k][(a*L+l)*N+i];e=(e+(u64)y[i]*ct[r][a*ps+l*N+i])%P[l];}}}
  for(int in=0;in<2;++in)for(int per:{1,2,3})for(int hold=0;hold<2;++hold)for(int acc=0;acc<2;++acc){ if(per<3&&(hold||acc))continue;
   CoeffManyArgs A{}; unsigned long long ov=0; W*scr=al((size_t)n*m*L*N); A.scratch=scr;A.fw=fw.data();A.fws=fws.data();A.pr=pr.data();A.overflow=&ov;A.part_stride=ps;A.scale=S;A.n=n;A.m=m;A.L=L;A.accumulate=acc;A.lazy=lz;
   std::vector<W*> O; for(int k=0;k<m;++k){W*o=al(2*ps);memcpy(o,O0[k],8*ps);O.push_back(o);A.outs[k]=o;} for(int i=0;i<n*m;++i)A.rows[i]=F[i].data(); for(int r=0;r<n;++r)A.ct[r]=ct[r];
   u64 b; memcpy(&b,&S,8); auto sb=coeffrows::scale_bits(b); dim3 g{16,(unsigned)(n*m),(unsigned)((L+per-1)/per)};
   auto C=[&](auto f){run(g,256,[&]{f(A,sb,(float)S,per);});}; if(lz==2)in?C(coeffbulk::cols_bulk<2,true>):C(coeffbulk::cols_bulk<2,false>);else in?C(coeffbulk::cols_bulk<1,true>):C(coeffbulk::cols_bulk<1,false>);
   auto R=[&](auto f){run({(unsigned)(32*m),(unsigned)L,1},128,[&]{f(A);});}; using MM=Barrett64<W>; if(lz==2)hold?R(coeffbulk::rows_bulk<MM,2,3>):R(coeffbulk::rows_bulk<MM,2,4>);else hold?R(coeffbulk::rows_bulk<MM,1,3>):R(coeffbulk::rows_bulk<MM,1,4>);
   long e=0; for(int k=0;k<m;++k)for(int a=0;a<2;++a)for(int l=0;l<L;++l)for(int i=0;i<N;++i){size_t at=a*ps+l*N+i;u64 w=(E[k][(a*L+l)*N+i]+(acc?O0[k][at]:0))%P[l];e+=O[k][at]!=w;}
   for(int k=0;k<m;++k)for(int a=0;a<2;++a)e+=memcmp(O[k]+a*ps+L*N,O0[k]+a*ps+L*N,8*N)!=0;
   printf("lazy %d terms %d int %d per %d hold %d acc %d: %ld wrong, overflow %llu (%lu)\n",lz,n,in,per,hold,acc,e,ov,ov0); bad+=e+(ov!=ov0); free(scr);for(auto o:O)free(o);} }
 printf("bad %ld\n",bad); return bad!=0; }
