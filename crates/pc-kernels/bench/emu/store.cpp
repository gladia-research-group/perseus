// coeffmany.cuh's stored rows and coeffbulk.cuh's PIPE passes on the host. (1) rows with a[N - i] = -a[i] stored as halves,
// others whole, their sums with and without LAZY against exact integer arithmetic; (2) a chain of PIPE launches over two
// scratches in the earliest order the waits allow: launch i + 1's column pass, all but its last block's end, before launch
// i's row pass; the same chain on one scratch must fail.
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "k/coeffmany.cuh"
#include "host.h"
using namespace pc; using MM=Barrett64<W>;
static u64 res(float f,double S,u64 p){long long m=llrint((double)f*S),r=m%(long long)p;return r<0?r+p:r;}
int main(){ long bad=0; const int L=3,n=11,m=2; auto al=[&](size_t w){return (W*)aligned_alloc(64,(w*4+63)/64*64);};
 for(int lz=2;lz>=1;--lz){ std::vector<u64> P; for(int i=0;i<L;++i)P.push_back(below(lz==2?28:30,i));
  std::vector<Tab> T; std::vector<PrimeConst> pr; std::vector<W> fw,fws; for(u64 p:P){T.push_back(tab(p,16));pr.push_back(pcst(p));fw.insert(fw.end(),T.back().f.begin(),T.back().f.end());fws.insert(fws.end(),T.back().fs.begin(),T.back().fs.end());}
  const double S=std::ldexp(1.2345,44); std::vector<std::vector<float>> F(n*m,std::vector<float>(N)); std::vector<int> half(n*m);
  for(int r=0;r<n*m;++r){auto&v=F[r];half[r]=r%4!=3;for(auto&x:v){x=(float)((double)(int64_t)rnd()/9.3e18*7e-4);if(rnd()%9==0)x=((float)(rnd()%4096)+0.5f)/S;} if(half[r]){v[N/2]=0;for(int i=1;i<N/2;++i)v[N-i]=-v[i];}}
  size_t ps=(L+1)*N; std::vector<W*> ct; for(int r=0;r<n;++r){W*c=al(2*ps);for(int a=0;a<2;++a)for(int l=0;l<L;++l)for(int i=0;i<N;++i)c[a*ps+l*N+i]=rnd()%4?rnd()%P[l]:P[l]-1;ct.push_back(c);}
  std::vector<std::vector<W>> Y; for(int r=0;r<n*m;++r)for(int l=0;l<L;++l){std::vector<W> y(N);for(int i=0;i<N;++i)y[i]=res(F[r][i],S,P[l]);ntt_ref(y.data(),T[l],P[l]); if(half[r])for(int i=0;i<N;++i)bad+=y[i]!=y[N-1-i]; Y.push_back(y);}
  printf("lazy %d: mirrored rows' words at N - 1 - i: %ld wrong\n",lz,bad);
  std::vector<std::vector<W>> O0(m,std::vector<W>(2*ps)); for(auto&o:O0)for(size_t i=0;i<2*ps;++i)o[i]=rnd()%P[(i%ps)/N%L];
  auto want=[&](int k,int a,int l,int i,bool acc){u64 e=acc?O0[k][a*ps+l*N+i]:0;for(int r=0;r<n;++r)e=(e+(u64)Y[(k*n+r)*L+l][i]*ct[r][a*ps+l*N+i])%P[l];return e;};
  CoeffManyArgs B{}; unsigned long long ov=0; W*scr=al((size_t)2*n*m*L*N); B.scratch=scr;B.fw=fw.data();B.fws=fws.data();B.pr=pr.data();B.overflow=&ov;B.part_stride=ps;B.scale=S;B.L=L;B.lazy=lz;
  auto check=[&](const char*what,std::vector<W*>&O,bool acc){long e=0;for(int k=0;k<m;++k)for(int a=0;a<2;++a)for(int l=0;l<L;++l)for(int i=0;i<N;++i)e+=O[k][a*ps+l*N+i]!=want(k,a,l,i,acc);printf("lazy %d %s: %ld wrong\n",lz,what,e);return e;};
  u64 b;memcpy(&b,&S,8);auto sb=coeffrows::scale_bits(b);
  // (1)
  { CoeffManyArgs A=B; A.op=PC_COEFF_EXPAND;A.n=n*m;A.m=1; std::vector<W*> kept; for(int r=0;r<n*m;++r){size_t w=(size_t)L*N/(half[r]?2:1);W*k=al(w+64);for(int i=0;i<64;++i)k[w+i]=0xabcdef01u;kept.push_back(k);A.rows[r]=F[r].data();A.outs[r]=(void*)((uintptr_t)k|(half[r]?PC_COEFF_HALF:0));}
    dim3 g{16,(unsigned)(n*m),1}; auto C=[&](auto f){run(g,256,[&]{f(A,sb,(float)S,L);});}; if(lz==2)C(coeffbulk::cols_bulk<2,false>);else C(coeffbulk::cols_bulk<1,false>);
    auto R=[&](auto f){run({64,(unsigned)(n*m*L),1},128,[&]{f(A);});}; if(lz==2)R(coeffmany::rows_many<MM,2,true>);else R(coeffmany::rows_many<MM,1,true>);
    long e=0; for(int r=0;r<n*m;++r){size_t h=half[r]?N/2:N;for(int l=0;l<L;++l)for(size_t i=0;i<h;++i)e+=kept[r][l*h+i]!=Y[r*L+l][i];for(int i=0;i<64;++i)e+=kept[r][L*h+i]!=0xabcdef01u;} printf("lazy %d stored rows, halves and whole: %ld wrong\n",lz,e); bad+=e;
    for(int lazy=0;lazy<2;++lazy)for(int acc=0;acc<2;++acc){ if(lazy&&lz<2)continue; CoeffManyArgs D=B;D.op=PC_COEFF_DOT;D.n=n;D.m=m;D.accumulate=acc;std::vector<W*> O;for(int k=0;k<m;++k){W*o=al(2*ps);memcpy(o,O0[k].data(),8*ps);O.push_back(o);D.outs[k]=o;}
     for(int r=0;r<n*m;++r)D.rows[r]=A.outs[r]; for(int r=0;r<n;++r)D.ct[r]=ct[r]; auto K=[&](auto f){run({(unsigned)(N/2048*m),(unsigned)L,1},256,[&]{f(D);});}; if(lazy)K(coeffmany::dot_many<MM,true>);else K(coeffmany::dot_many<MM,false>);
     bad+=check(lazy?"sums of stored rows, one reduction":"sums of stored rows",O,acc); for(auto o:O)free(o);} for(auto k:kept)free(k); }
  // (2) terms in chunks of 4, 4, 3
  for(int one=0;one<2;++one){ std::vector<W*> O;for(int k=0;k<m;++k)O.push_back(al(2*ps)); std::vector<CoeffManyArgs> Q; for(int t0=0,i=0;t0<n;t0+=4,++i){CoeffManyArgs A=B;A.op=PC_COEFF_PIPE;A.n=min(4,n-t0);A.m=m;A.accumulate=t0>0;A.scratch=scr+(one?0:(size_t)(i%2)*n*m*L*N);for(int k=0;k<m;++k){A.outs[k]=O[k];for(int r=0;r<A.n;++r)A.rows[k*A.n+r]=F[k*n+t0+r].data();}for(int r=0;r<A.n;++r)A.ct[r]=ct[t0+r];Q.push_back(A);}
   long waits=0,early=0; auto rows=[&](CoeffManyArgs&A){ auto R=[&](auto f){run({(unsigned)(32*m),(unsigned)L,1},128,[&]{f(A);});}; long t=trigs_; on_wait=[&]{early+=trigs_!=t;t=trigs_+128;}; if(lz==2)R(coeffbulk::rows_bulk<MM,2,3,true>);else R(coeffbulk::rows_bulk<MM,1,3,true>); on_wait=nullptr; };
   auto cols=[&](CoeffManyArgs&A){ on_wait=[&]{waits+=1+(blockIdx.x+1!=gridDim.x||blockIdx.y+1!=gridDim.y||blockIdx.z+1!=gridDim.z)*1000;}; auto C=[&](auto f){run({16,(unsigned)(A.n*m),1},256,[&]{f(A,sb,(float)S,L);});}; if(lz==2)C(coeffbulk::cols_bulk<2,false,true>);else C(coeffbulk::cols_bulk<1,false,true>); on_wait=nullptr; };
   cols(Q[0]); for(size_t i=0;i<Q.size();++i){ if(i+1<Q.size())cols(Q[i+1]); rows(Q[i]); }
   if(one){long e=check("PIPE on one scratch (must fail)",O,false);bad+=e==0;} else {bad+=check("PIPE chain, earliest order",O,false); printf("lazy %d waits of the column passes %ld of 3 (last blocks only), triggers before a row pass's wait %ld\n",lz,waits,early); bad+=waits!=3||early; } for(auto o:O)free(o); }
  bad+=ov!=0; free(scr); for(auto c:ct)free(c); }
 printf("bad %ld\n",bad); return bad!=0; }
