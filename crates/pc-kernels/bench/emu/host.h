typedef uint32_t W; typedef unsigned __int128 u128; typedef uint64_t u64;
static u64 pw(u64 b,u64 e,u64 p){u64 r=1;for(b%=p;e;e>>=1,b=(u128)b*b%p)if(e&1)r=(u128)r*b%p;return r;}
static bool prime(u64 n){for(u64 d:{2,3,5,7,11,13,17,19,23,29,31,37}){if(n%d==0)return n==d;}u64 d=n-1;int s=0;while(!(d&1))d>>=1,++s;for(u64 a:{2,3,5,7,11,13}){u64 x=pw(a,d,n);if(x==1||x==n-1)continue;bool c=true;for(int i=1;i<s&&c;++i){x=(u128)x*x%n;if(x==n-1)c=false;}if(c)return false;}return true;}
static uint32_t br(uint32_t x,int lg){uint32_t r=0;for(int i=0;i<lg;++i)r|=((x>>i)&1)<<(lg-1-i);return r;}
static u64 seed=88172645463325252ull; static u64 rnd(){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return seed;}
static u64 below(int top,int skip){u64 p=((u64)1<<top)-131071;for(;;p-=131072)if(prime(p)&&!skip--)return p;}
struct Tab{std::vector<W> f,fs,i,is;u64 ninv;};
static Tab tab(u64 p,int lg){uint32_t n=1u<<lg;Tab t;t.f.resize(n);t.fs=t.i=t.is=t.f;u64 g=2,psi;do{psi=pw(g++,(p-1)/(2*n),p);}while(pw(psi,n,p)!=p-1);u64 inv=pw(psi,p-2,p),a=1,b=1;
 for(uint32_t k=0;k<n;++k){uint32_t r=br(k,lg);t.f[r]=a;t.fs[r]=(a<<32)/p;t.i[r]=b;t.is[r]=(b<<32)/p;a=a*psi%p;b=b*inv%p;}t.ninv=pw(n,p-2,p);return t;}
static void ntt_ref(W*y,const Tab&T,u64 p){uint32_t n=T.f.size();for(uint32_t m=1,t=n/2;m<n;m*=2,t/=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=(u64)y[j+t]*T.f[m+i]%p;y[j]=(u+v)%p;y[j+t]=(u+p-v)%p;}}
static void intt_ref(W*y,const Tab&T,u64 p){uint32_t n=T.f.size();for(uint32_t m=n/2,t=1;m;m/=2,t*=2)for(uint32_t i=0;i<m;++i)for(uint32_t j=2*i*t;j<2*i*t+t;++j){u64 u=y[j],v=y[j+t];y[j]=(u+v)%p;y[j+t]=(u+p-v)%p*T.i[m+i]%p;}for(uint32_t k=0;k<n;++k)y[k]=y[k]*T.ninv%p;}
static PrimeConst pcst(u64 p){PrimeConst c{};c.p=p;c.mu_lo=(u64)(((u128)1<<64)/p);c.bits=64-__builtin_clzll(p);c.word_bits=32;c.mu_hi=0;c.split=0;return c;}
