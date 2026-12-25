// bfly: the butterfly designs of bench/bfly.cuh (kbench "bfly") on the CPU.
//  1. each design's butterfly alone, for every prime p = 1 mod 2^17 below 2^28: words 0, 1, p - 1, p, 8p, 16p - 1 and random
//     ones below 16p, twiddles 0, 1, p - 1 and random: both outputs exact mod p, the product within the design's bound
//     (converted word: |t| <= p/2 + 2^-20 p + 1; pair: as fp_mul, within 5/4 p; Montgomery: in [0, 2p)).
//  2. pass16<D> (stages 9-12 of the forward row pass, canonical words out), D = 0..9, two limbs of one prime, against the same
//     stages in exact integers, on random words, p - 1, 0 and both alternating; every 4th prime and the 4 largest and smallest
//     (all of them with `all`).
//  3. row256<D, 0> (stages 9-16 and the output step (v - x) s), D = 0, 2, 5, 8, 9, against exact stages and the exact step, on
//     the same words, every 16th prime and the 2 largest and smallest (every 4th with `all`).
#define PC_HOST_LANES
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "k/ntt_fp.cuh"
#include "host.h"
#include "bfly.cuh"
#include <string>
using namespace pc;
using namespace pc::bfly;
typedef long long i64;
static long checks = 0, bad = 0, shown = 0;
static void fail(const char* what, u64 p, i64 a, i64 b) {
    ++bad;
    if (shown++ < 30) printf("FAIL %s: p %llu, %lld, %lld\n", what, (unsigned long long)p, a, b);
}
#define EXPECT(c, what, p, a, b) \
    do { \
        ++checks; \
        if (!(c)) fail(what, p, (i64)(a), (i64)(b)); \
    } while (0)
static void stages_ref(W* y, const Tab& T, u64 p, uint32_t m0, uint32_t m1) {
    for (uint32_t m = m0, t = N / (2 * m0); m < m1; m *= 2, t /= 2)
        for (uint32_t i = 0; i < m; ++i)
            for (uint32_t j = 2 * i * t; j < 2 * i * t + t; ++j) {
                const u64 u = y[j], v = (u64)y[j + t] * T.f[m + i] % p;
                y[j] = (W)((u + v) % p), y[j + t] = (W)((u + p - v) % p);
            }
}
static i64 mod(i64 a, u64 p) { return ((a % (i64)p) + (i64)p) % (i64)p; }
static void one_butterflies(u64 p) {
    const PrimeConst pc = pcst(p);
    const ntt::FpPrime P(pc);
    uint32_t inv = 1;
    for (int k = 0; k < 5; ++k) inv *= 2 - (uint32_t)p * inv;
    const uint32_t pm = 0u - inv;
    std::vector<u64> ws = {0, 1, p - 1, p / 2, p / 2 + 1}, vs = {0, 1, p - 1, p, 8 * p, 16 * p - 1, p / 4, p / 4 + 1};
    for (int i = 0; i < 24; ++i) ws.push_back(rnd() % p), vs.push_back(rnd() % (16 * p));
    for (u64 w : ws) {
        const ntt::FpTw t = ntt::fp_tw((uint32_t)w, P);
        const TwI ti{t.q, (uint32_t)w, 0};
        const uint32_t wm = (uint32_t)(((u128)w << 32) % p);
        for (u64 v : vs)
            for (u64 u : {(u64)0, 8 * p, 8 * p + p / 2, rnd() % (16 * p)}) {
                const i64 want = (i64)(v % p * w % p);
                {  // converted word
                    uint32_t a = (uint32_t)u, b = (uint32_t)v;
                    bf_cv(a, b, ti.q, ti.w, P.np);
                    const i64 tt = (int32_t)(a - (uint32_t)u);
                    EXPECT(mod(tt - want, p) == 0, "converted: a = u + v w mod p", p, v, w);
                    EXPECT(mod((i64)(int32_t)((uint32_t)u - b) - want, p) == 0, "converted: b = u - v w mod p", p, v, w);
                    EXPECT(2 * std::abs(tt) <= (i64)p + (i64)(p >> 19) + 2, "converted: |t| <= p/2 + 2^-20 p + 1", p, tt, v);
                }
                {  // 9: in place (the words of 2), and 8: pair kept, outputs trading pairs
                    uint32_t a = (uint32_t)u, b = (uint32_t)v;
                    bf_ip(a, b, t.q, t.c, (uint32_t)(0u - (uint32_t)w), (uint32_t)p);
                    uint32_t a2 = (uint32_t)u, b2 = (uint32_t)v;
                    bf_fp(a2, b2, t, P);
                    EXPECT(a == a2 && b == b2, "in place: the words of today's float butterfly", p, v, w);
                    PW pa = pw_make((uint32_t)u), pb = pw_make((uint32_t)v);
                    bf_pk(pa, pb, t.q, t.c, (uint32_t)w, P.np);
                    EXPECT(pw_lo(pa) == a2 && pw_lo(pb) == b2 && (pa.x >> 32) == 0x43300000u && (pb.x >> 32) == 0x43300000u, "pair kept, traded: the same words", p, v, w);
                }
                {  // pair kept
                    PW a = pw_make((uint32_t)u), b = pw_make((uint32_t)v);
                    bf_pw(a, b, t.q, t.c, (uint32_t)w, P.np);
                    const i64 tt = (int32_t)(pw_lo(a) - (uint32_t)u);
                    EXPECT((a.x >> 32) == 0x43300000u && (b.x >> 32) == 0x43300000u, "pair: high words kept", p, v, w);
                    EXPECT(mod(tt - want, p) == 0, "pair: a = u + v w mod p", p, v, w);
                    EXPECT(mod((i64)(int32_t)((uint32_t)u - pw_lo(b)) - want, p) == 0, "pair: b = u - v w mod p", p, v, w);
                    EXPECT(64 * std::abs(tt) < 80 * (i64)p, "pair: |t| < 5/4 p", p, tt, v);
                }
                if (v < 16 * p) {  // Montgomery: v below 16 p
                    uint32_t a = (uint32_t)u, b = (uint32_t)v;
                    bf_mont(a, b, wm, pm, (uint32_t)p, (uint32_t)(2 * p));
                    const i64 r = (i64)(uint32_t)(a - (uint32_t)u);
                    EXPECT(r >= 0 && r < 2 * (i64)p && mod(r - want, p) == 0, "Montgomery: r = v w mod p in [0, 2p)", p, r, v);
                    EXPECT(mod((i64)(uint32_t)(b - (uint32_t)u) - 2 * (i64)p + r, p) == 0, "Montgomery: b = u - r + 2p", p, v, w);
                }
            }
    }
}
template <int D>
static void pass(const P16& A, int limbs) {
    run({32, (unsigned)(D == 7 ? limbs / 2 : limbs), 1}, 128, [&] { pass16<D>(A); });
}
int main(int argc, char** argv) {
    const bool all = argc > 1 && !strcmp(argv[1], "all");
    std::vector<u64> primes;
    for (u64 k = 1; (k << 17) + 1 < (1ull << 28); ++k)
        if (prime((k << 17) + 1)) primes.push_back((k << 17) + 1);
    printf("primes p = 1 mod 2^17 below 2^28: %zu\n", primes.size());
    for (u64 p : primes) one_butterflies(p);
    printf("butterflies alone: %ld checks, %ld wrong\n", checks, bad);
    long words = 0;
    for (size_t pi = 0; pi < primes.size(); ++pi) {
        if (!all && pi % 4 && pi >= 4 && pi + 4 < primes.size()) continue;
        const u64 p = primes[pi];
        const Tab T = tab(p, 16);
        std::vector<PrimeConst> pc = {pcst(p)};
        std::vector<TwQ> twq(N);
        std::vector<TwI> twi(N);
        std::vector<W> fwm(N), pmv(1);
        std::vector<double> twd(N);
        run({64, 1, 1}, 256, [&] { bfly_tables(pc.data(), T.f.data(), twq.data(), twi.data(), fwm.data(), pmv.data(), 1, twd.data()); });
        std::vector<int32_t> rp = {0, 0};
        for (int pat = 0; pat < 4; ++pat) {
            std::vector<W> x0(2 * N);
            for (size_t i = 0; i < x0.size(); ++i)
                x0[i] = pat == 0 ? (W)(rnd() % p) : pat == 1 ? (W)(p - 1) : pat == 2 ? 0u : (W)((i & 1) ? p - 1 : 0);
            std::vector<W> want = x0;
            for (int l = 0; l < 2; ++l) stages_ref(want.data() + (size_t)l * N, T, p, 256, 4096);
            for (int d = 0; d < NDES; ++d) {
                std::vector<W> y = x0;
                const P16 A{y.data(), rp.data(), pc.data(), T.f.data(), T.fs.data(), fwm.data(), pmv.data(), twq.data(), twi.data()};
                switch (d) {
                case 0: pass<0>(A, 2); break;
                case 1: pass<1>(A, 2); break;
                case 2: pass<2>(A, 2); break;
                case 3: pass<3>(A, 2); break;
                case 4: pass<4>(A, 2); break;
                case 5: pass<5>(A, 2); break;
                case 6: pass<6>(A, 2); break;
                case 7: pass<7>(A, 2); break;
                case 8: pass<8>(A, 2); break;
                default: pass<9>(A, 2); break;
                }
                long wrong = 0;
                for (size_t i = 0; i < y.size(); ++i) wrong += y[i] != want[i];
                words += (long)y.size();
                EXPECT(wrong == 0, ("pass16 D" + std::to_string(d) + " = stages 9-12 mod p, canonical").c_str(), p, wrong, pat);
            }
            if (!(pi % (all ? 4 : 16) == 0 || pi < 2 || pi + 2 >= primes.size())) continue;
            // the whole row pass and the output step
            std::vector<W> rw = x0;
            for (int l = 0; l < 2; ++l) stages_ref(rw.data() + (size_t)l * N, T, p, 256, 65536);
            std::vector<W> ev(2 * N), es = {(W)(rnd() % p)}, ess(1), want2(2 * N);
            ess[0] = (W)(((u64)es[0] << 32) / p);
            for (size_t i = 0; i < ev.size(); ++i) ev[i] = (W)(rnd() % p), want2[i] = (W)((ev[i] + p - rw[i]) % p * es[0] % p);
            for (int d : {0, 2, 5, 8, 9}) {
                std::vector<W> y = x0, out(2 * N, 0);
                const R256 B{y.data(), out.data(), ev.data(), rp.data(), pc.data(), T.f.data(), T.fs.data(), es.data(), ess.data(), twd.data(), 0};
                auto go = [&](auto k) { run({32, 2, 1}, 128, [&] { k(B); }); };
                switch (d) {
                case 0: go(row256<0, 0>); break;
                case 2: go(row256<2, 0>); break;
                case 5: go(row256<5, 0>); break;
                case 8: go(row256<8, 0>); break;
                default: go(row256<9, 0>); break;
                }
                long wrong = 0;
                for (size_t i = 0; i < out.size(); ++i) wrong += out[i] != want2[i];
                words += (long)out.size();
                EXPECT(wrong == 0, ("row256 D" + std::to_string(d) + " = stages 9-16, (v - x) s mod p, canonical").c_str(), p, wrong, pat);
            }
        }
    }
    printf("bfly: %ld checks, %ld pass words, %ld wrong\n", checks, words, bad);
    return bad != 0;
}
