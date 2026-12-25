// ring: bench/ring.cuh (kbench "ring": the forward row pass with its output step as persistent blocks with a ring of bulk-copied
// chunks in shared memory) on the CPU. Bulk copies land only when a thread waits for them, their stage poisoned from the moment
// they are asked for (as ks.cpp), so a stage read after its next chunk was asked for, or before its chunk came, shows. Every word
// of (v - x) s against the exact row pass (stages 9-16) and the exact step: designs 0 and 2, 4 and 8 rows a chunk, 2 and 3 chunks
// ahead, v through the ring and from global memory, grids of 1, 3, 5 and 7 blocks (uneven runs), three limbs on two primes, for the smallest, a middle and the largest primes
// p = 1 mod 2^17 below 2^28; the data-only and arithmetic-only modes run once each (no words to compare).
#define PC_HOST_LANES
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "k/ntt_fp.cuh"
#include "host.h"
#include <map>
#include <string>
static char run_smem[1 << 18];
struct Cp { uint32_t d; const void* s; uint32_t n; };
struct Mb { long done = 0; uint32_t want = 0; bool arr = false; std::vector<Cp> q; };
static std::map<uint32_t, Mb> mbs;
static size_t __cvta_generic_to_shared(const void* p) { return (const char*)p - run_smem; }
static uint32_t cap = 0;  // the shared memory the launch would ask for
static void die(const char* s) { printf("%s\n", s); exit(2); }
namespace pc { namespace bulk {
static void mb_init(uint32_t m) { mbs[m] = Mb{}; }
static void mb_expect(uint32_t m, uint32_t n) { auto& b = mbs[m]; if (b.arr) die("two arrivals"); b.want = n; b.arr = true; }
static void bulk_n(uint32_t d, const void* s, uint32_t n, uint32_t m) { if ((d | n | (uintptr_t)s) & 15 || d + n > cap) die("copy out of bounds"); memset(run_smem + d, 0xDB, n); mbs[m].q.push_back({d, s, n}); }
static void mb_wait(uint32_t m, uint32_t P) {
    auto& b = mbs[m];
    for (long t = 0; (b.done & 1) == (long)P;) {
        uint32_t n = 0;
        for (auto& c : b.q) n += c.n;
        if (b.arr && n == b.want) { for (auto& c : b.q) memcpy(run_smem + c.d, c.s, c.n); b.q.clear(), b.arr = false, ++b.done; break; }
        if (++t > 100000) die("hang");
        yield_();
    }
}
}}
#include "bfly.cuh"
#include "ring.cuh"
using namespace pc;
using namespace pc::bfly;
static void stages_ref(W* y, const Tab& T, u64 p, uint32_t m0, uint32_t m1) {
    for (uint32_t m = m0, t = N / (2 * m0); m < m1; m *= 2, t /= 2)
        for (uint32_t i = 0; i < m; ++i)
            for (uint32_t j = 2 * i * t; j < 2 * i * t + t; ++j) {
                const u64 u = y[j], v = (u64)y[j + t] * T.f[m + i] % p;
                y[j] = (W)((u + v) % p), y[j + t] = (W)((u + p - v) % p);
            }
}
int main() {
    std::vector<u64> primes;
    for (u64 k = 1; (k << 17) + 1 < (1ull << 28); ++k)
        if (prime((k << 17) + 1)) primes.push_back((k << 17) + 1);
    long checks = 0, words = 0, bad = 0;
    const size_t np = primes.size();
    for (size_t pi : {(size_t)0, np / 2, np - 1}) {
        const u64 pa = primes[pi], pb = primes[pi ? pi - 1 : 1];
        const Tab Ta = tab(pa, 16), Tb = tab(pb, 16);
        std::vector<PrimeConst> pc = {pcst(pa), pcst(pb)};
        std::vector<W> fw(2 * N), fws(2 * N);
        for (size_t i = 0; i < N; ++i) fw[i] = Ta.f[i], fws[i] = Ta.fs[i], fw[N + i] = Tb.f[i], fws[N + i] = Tb.fs[i];
        const int m = 3;
        std::vector<int32_t> rp = {0, 0, 1};  // limbs 0, 1 on pa, 2 on pb
        std::vector<W> es = {(W)(rnd() % pa), (W)(rnd() % pb)}, ess(2);
        for (int i = 0; i < 2; ++i) ess[i] = (W)(((u64)es[i] << 32) / (i ? pb : pa));
        std::vector<W> x0((size_t)m * N), ev((size_t)m * N), want((size_t)m * N);
        for (int l = 0; l < m; ++l) {
            const u64 p = rp[l] ? pb : pa;
            for (size_t i = 0; i < N; ++i) x0[l * N + i] = (W)(rnd() % p), ev[l * N + i] = (W)(rnd() % p);
            std::vector<W> rw(x0.begin() + l * N, x0.begin() + (l + 1) * N);
            stages_ref(rw.data(), rp[l] ? Tb : Ta, p, 256, 65536);
            for (size_t i = 0; i < N; ++i) want[l * N + i] = (W)((ev[l * N + i] + p - rw[i]) % p * es[rp[l]] % p);
        }
        for (int d : {0, 2})
            for (int rb : {4, 8})
                for (int dp : {2, 3})
                    for (unsigned g : {1u, 3u, 5u, 7u})
                        for (int mo : {0, 1, 2})
                            for (int xg : {0, 1}) {
                            if (mo && g != 5) continue;
                            std::vector<W> y = x0, out((size_t)m * N, 0);
                            const R256 B{y.data(), out.data(), ev.data(), rp.data(), pc.data(), fw.data(), fws.data(), es.data(), ess.data(), nullptr, 0};
                            auto go = [&](auto k, u32 sm) { cap = sm, mbs.clear(); run({g, 1, 1}, 16 * rb, [&] { k(B, (u32)m); }); };
#define G1(D, RB, DP, X) if (d == D && rb == RB && dp == DP && xg == X) { if (mo == 0) go(ring256<D, 0, RB, DP, X>, ring_smem<RB, DP, X>()); else if (mo == 1) go(ring256<D, 1, RB, DP, X>, ring_smem<RB, DP, X>()); else go(ring256<D, 2, RB, DP, X>, ring_smem<RB, DP, X>()); }
#define G(D, RB, DP) G1(D, RB, DP, false) G1(D, RB, DP, true)
                            G(0, 4, 2) G(0, 4, 3) G(0, 8, 2) G(0, 8, 3) G(2, 4, 2) G(2, 4, 3) G(2, 8, 2) G(2, 8, 3)
#undef G
#undef G1
                            if (mo) continue;
                            long wrong = 0;
                            for (size_t i = 0; i < out.size(); ++i) wrong += out[i] != want[i];
                            ++checks, words += (long)out.size(), bad += wrong != 0;
                            if (wrong) printf("FAIL ring256 D%d, %d rows a chunk, %d ahead, v %s, %u blocks, p %llu: %ld wrong\n", d, rb, dp, xg ? "global" : "ring", g, (unsigned long long)pa, wrong);
                            if (y != x0) printf("FAIL ring256 D%d wrote its input\n", d), ++bad;
                            }
    }
    printf("ring: %ld checks, %ld words, %ld wrong\n", checks, words, bad);
    return bad != 0;
}
