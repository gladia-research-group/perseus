// nttfp: the forward passes with quotients in doubles (ntt_fp.cuh: ntt_fwd_cols_fp, ntt_fwd_rows_fp; PC_TUNE_NTT_FP = 2, 3, 4)
// against exact integers, for every prime they can run on: p = 1 mod 2^17 (N = 2^16) and p < 2^28 (lazy 2), a superset of every
// chain's. prep.py hands each butterfly of ct_stage_fp to fp_hook (u, v in; a, b out).
//  1. constants, exactly (128-bit integers): k = rint(2^52 / p) of fp_red (|k p - 2^52| <= p / 2) and |p fine - 1| of fp_tw.
//     From them, for EVERY twiddle w < p and word v < 2^32: |q - v w / p| <= 3/4 + 2^-22 + 2^32 |p fine - 1| (< 49/64); for
//     every word x < 2^32: |x - Q p| <= p / 2 + x |k p - 2^52| / 2^52 (fp_red). Every table twiddle again with its own c.
//  2. fp_mul, int_mul on extreme and random words; fp_red<8>, fp_red<0> + fp_canon on 0, 1, p - 1, p, .., 2^32 - 1, random
//     words, and every word within 256 of a half multiple of p (the only words whose quotient can round the other way).
//  3. the kernels on the CPU: rows_fp alone on any words (0, 1, p - 1, p, 12p - 1, 16p - 1, 2^32 - 1, random); cols_d, cols8_d,
//     cols_fp on canonical words and p, each into rows_fp, and into rows_q<2,4> / rows_d<2> (the integer passes). At every
//     float-pass butterfly: q >= 0 (float), the product within its bound, both outputs exact and within the range
//     fp_fwd_fits assumes (inside [0, 16p)). Outputs: the transform of the inputs mod p word for word (ntt_ref) and the
//     integer passes' words. cols_fp into an integer row pass (PC_TUNE_NTT_FP_AT with 1 and without 2) is reported, not
//     asserted: its words reach 942p/64 where the integer row pass takes words below 12p.
// nttfp quick [batches]: F = 2 only, fewer patterns, the first so many batches of 8 primes.
#define PC_HOST_LANES
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
template <class TW, class PR>
void fp_hook(bool fp, uint32_t u, uint32_t v, const TW& t, uint2 w2, const PR& P, uint32_t a, uint32_t b);
#define PC_FP_HOOK(fp, u, v, t, w2, P, a, b) fp_hook(fp, u, v, t, w2, P, a, b)
#include "k/ntt_fp.cuh"
#include "host.h"
#include <vector>
#include <map>
#include <string>
using namespace pc;
using namespace pc::ntt;
typedef long long i64;
typedef __int128 i128;
static i128 iabs(i128 x) { return x < 0 ? -x : x; }

static long checks = 0, bad = 0, shown = 0;
static std::map<std::string, long> kinds;
static void fail(const char* what, u64 p, i64 a, i64 b) {
    ++bad, ++kinds[what];
    if (shown++ < 30) printf("FAIL %s: p %llu, %lld, %lld\n", what, (unsigned long long)p, a, b);
}
#define EXPECT(c, what, p, a, b) \
    do { \
        ++checks; \
        if (!(c)) fail(what, p, (i64)(a), (i64)(b)); \
    } while (0)

// ---- every butterfly of a float pass
static int hk_n[1024];          // butterflies of thread threadIdx.x in its block (8 a stage, 64 a pass)
static int hk_lo[9], hk_hi[9];  // words before stage s as fp_fwd_fits takes them (p / 64)
static int hk_rows;             // rows: stage 0's u from fp_red<8>, its v any word
static long hk_calls;
static double ex_lo[2][9], ex_hi[2][9];        // measured words before stage s (s = 8: out), in p, columns / rows
static double ex_tfp, ex_tint_lo, ex_tint_hi;  // measured |t| / p (float); t / p and t / p - v / 2^32 (integer)
template <class TW, class PR>
void fp_hook(bool fp, uint32_t u, uint32_t v, const TW& t, uint2 w2, const PR& P, uint32_t a, uint32_t b) {
    ++hk_calls;
    const int c = hk_n[threadIdx.x]++, s = c / 8;
    const i64 p = P.p;
    if (c >= 64) {
        EXPECT(false, "more than 64 butterflies in a thread", p, c, 0);
        return;
    }
    auto in = [&](i64 x, int lo, int hi) { return 64 * x >= lo * p && 64 * x <= hi * p; };
    auto seen = [&](int at, i64 x) {
        ex_lo[hk_rows][at] = std::min(ex_lo[hk_rows][at], (double)x / p), ex_hi[hk_rows][at] = std::max(ex_hi[hk_rows][at], (double)x / p);
    };
    if (s == 0 && hk_rows) EXPECT(in(u, 512 - 33, 512 + 33), "rows: fp_red<8> word within 33p/64 of 8p", p, u, 0);
    else {
        EXPECT(in(u, hk_lo[s], hk_hi[s]), "u in the assumed range", p, u, s);
        EXPECT(in(v, hk_lo[s], hk_hi[s]), "v in the assumed range", p, v, s);
        seen(s, v);
    }
    seen(s, u);
    const uint32_t w = fp ? t.w : w2.x;
    EXPECT(w < (uint32_t)p, "twiddle below p", p, w, 0);
    i64 q;
    if (fp) {
        const uint32_t lw = (uint32_t)__double2loint(__fma_rn(fp_word(v), t.q, t.c));
        EXPECT(lw != 0xffffffffu, "float quotient not -1", p, lw, v);  // 0 <= q < 2^32 - 16 otherwise: the low word is q
        q = lw;
    } else {
        EXPECT((u64)w2.y == ((u64)w << 32) / (u64)p, "companion floor(2^32 w / p)", p, w, w2.y);
        q = (i64)(((u64)v * w2.y + ((u64)FP_KAPPA << 26)) >> 32);
    }
    const i64 T = (i64)v * w - q * p;
    if (fp) {
        EXPECT(64 * (T < 0 ? -T : T) < FP_RHO * p, "float product |t| < 49p/64", p, T, v);
        ex_tfp = std::max(ex_tfp, fabs((double)T / p));
    } else {
        EXPECT(64 * T > -FP_KAPPA * p, "integer product t > -54p/64", p, T, v);
        EXPECT((i128)T * ((i128)64 << 32) <= (((i128)10 << 32) + 64 * (i128)v) * p, "integer product t <= (10/64 + v/2^32) p", p, T, v);
        ex_tint_lo = std::min(ex_tint_lo, (double)T / p), ex_tint_hi = std::max(ex_tint_hi, (double)T / p - v / 4294967296.0);
    }
    const i64 A = (i64)u + T, B = (i64)u - T;
    EXPECT((uint32_t)A == a && (uint32_t)B == b, "output words = u +- t", p, A, B);
    EXPECT(in(A, hk_lo[s + 1], hk_hi[s + 1]) && in(B, hk_lo[s + 1], hk_hi[s + 1]), "outputs in the assumed range (so below 16p)", p, A, B);
    if (s == 7) seen(8, A), seen(8, B);
}
// the ranges fp_fwd_fits takes, stage by stage
static void model(int f, int ulo, int uhi, int vlo, int vhi) {
    EXPECT(fp_fwd_fits(f, ulo, uhi, vlo, vhi), "fp_fwd_fits", 0, f, uhi);
    hk_lo[0] = ulo, hk_hi[0] = uhi;
    for (int s = 0; s < 8; ++s) {
        const int r = s % 4 < f ? (vlo < FP_LOW ? FP_WIDE : FP_RHO) : std::max(FP_KAPPA, 64 - FP_KAPPA + (vhi + 15) / 16);
        ulo -= r, uhi += r;
        hk_lo[s + 1] = ulo, hk_hi[s + 1] = uhi, vlo = ulo, vhi = uhi;
    }
    EXPECT(hk_lo[8] >= 0 && hk_hi[8] <= 1024, "model inside [0, 16p]", 0, hk_lo[8], hk_hi[8]);
}

// ---- 1, 2: constants and single operations
static double worst_q = 0, worst_qw = 0, worst_red = 0, worst_k = 0;  // 64 |q - vw/p| bound (any w, table w), 64 |x - Q p| / p, 2|kp - 2^52| / p
static long red_words = 0, op_pairs = 0;
static void constants(u64 p, const FpPrime& P, const Tab& T, i128& D) {
    const double kd = -P.c0;
    const u64 k = (u64)kd;
    EXPECT((double)k == kd && P.inv == ldexp((double)k, -52), "inv = k 2^-52, c0 = -k", p, k, 0);
    D = (i128)k * p - ((i128)1 << 52);
    EXPECT(2 * iabs(D) <= (i128)p, "k = rint(2^52 / p)", p, (i64)D, 0);
    worst_k = std::max(worst_k, 2.0 * (double)iabs(D) / p);
    int e;
    const double f = frexp(P.fine, &e);
    const int sh = 53 - e;  // fine = M / 2^sh
    const i128 M = (i128)ldexp(f, 53);
    const long double ferr = fabsl((long double)(M * (i128)p - ((i128)1 << sh))) / ldexpl(1.0L, sh);  // |p fine - 1|
    const long double bq = 0.75L + ldexpl(1.0L, -22) + ldexpl(ferr, 32);
    EXPECT(64 * bq < FP_RHO, "every w < p, v < 2^32: |q - vw/p| < 49/64", p, (i64)(64e6 * bq), 0);
    worst_q = std::max(worst_q, (double)(64 * bq));
    const long double br = 0.5L + fabsl((long double)D) / p / 1048576.0L;  // every x < 2^32
    EXPECT(64 * br <= 33 && br < 1, "fp_red: |x - Q p| within 33p/64", p, (i64)(64e6 * br), 0);
    worst_red = std::max(worst_red, (double)(64 * br));
    // every table twiddle, exactly: t.q 2^81 and t.c 2^29 are integers (t.q >= 1/p > 2^-28, t.c >= 2^52 / p > 2^24)
    for (int i = 1; i < N; ++i) {
        const uint32_t w = T.f[i];
        if (!w) continue;
        const FpTw t = fp_tw(w, P);
        const i128 Q81 = (i128)ldexp(t.q, 81), C29 = (i128)ldexp(t.c, 29);
        EXPECT(ldexp((double)Q81, -81) == t.q && ldexp((double)C29, -29) == t.c, "t.q 2^81, t.c 2^29 integers", p, w, 0);
        const i128 dq = Q81 * (i128)p - ((i128)w << 81), dc = C29 - ((i128)1 << 81) + Q81;  // (t.q - w/p) p 2^81; (c - 2^52 + 2^52 t.q) 2^29
        EXPECT(iabs(dc) <= ((i128)1 << 27), "|c - (2^52 - 2^52 w/p)| <= 1/4", p, w, (i64)dc);
        const long double b = 0.5L + 4294967295.0L * fabsl((long double)dq) / p / ldexpl(1.0L, 81) + fabsl((long double)dc) / ldexpl(1.0L, 29);
        EXPECT(64 * b < FP_RHO, "table twiddle: |q - vw/p| < 49/64 for every v", p, w, 0);
        worst_qw = std::max(worst_qw, (double)(64 * b));
    }
}
static void ops(u64 p, const FpPrime& P, const Tab& T) {
    std::vector<u64> ws = {0, 1, 2, p - 1, p - 2, (p - 1) / 2, (p + 1) / 2, T.f[1], T.f[2], T.f[N / 2], T.f[N - 1]};
    for (int i = 0; i < 6; ++i) ws.push_back(rnd() % p);
    std::vector<u64> vs = {0, 1, 2, p - 1, p, p + 1, 2 * p - 1, 2 * p, 4 * p - 1, 8 * p, 12 * p - 1, 16 * p - 1, 16 * p, (1ull << 31) - 1, 1ull << 31, (1ull << 32) - p, (1ull << 32) - 1};
    for (int i = 0; i < 48; ++i) vs.push_back(rnd() & 0xffffffffull);
    for (u64 w : ws) {
        const FpTw t = fp_tw((uint32_t)w, P);
        const uint2 tw = make_uint2((uint32_t)w, (uint32_t)((w << 32) / p));
        std::vector<u64> v2 = vs;
        if (w)
            for (int i = 0; i < 16; ++i) {  // v w / p near a half integer
                const u64 j = rnd() % (((1ull << 32) - 1) * w / p + 1), v = ((2 * j + 1) * p) / (2 * w);
                for (u64 d : {v - 1, v, v + 1})
                    if (d < (1ull << 32)) v2.push_back(d);
            }
        for (u64 v : v2) {
            ++op_pairs;
            const uint32_t add = (uint32_t)(rnd() % (16 * p));
            const uint32_t lw = (uint32_t)__double2loint(__fma_rn(fp_word((uint32_t)v), t.q, t.c));
            const i64 T1 = (i64)(v * w) - (i64)lw * (i64)p;
            EXPECT(lw != 0xffffffffu && 64 * (T1 < 0 ? -T1 : T1) < FP_RHO * (i64)p, "fp_mul: q not -1, |t| < 49p/64", p, v, w);
            EXPECT(fp_mul((uint32_t)v, t, add, P) == (uint32_t)(add + T1), "fp_mul word", p, v, w);
            const i64 q2 = (i64)(((u64)v * tw.y + ((u64)FP_KAPPA << 26)) >> 32), T2 = (i64)(v * w) - q2 * (i64)p;
            EXPECT(64 * T2 > -FP_KAPPA * (i64)p && (i128)T2 * ((i128)64 << 32) <= (((i128)10 << 32) + 64 * (i128)v) * p, "int_mul bound", p, v, w);
            EXPECT(int_mul((uint32_t)v, tw, add, P) == (uint32_t)(add + T2), "int_mul word", p, v, w);
        }
    }
}
static void reds(u64 p, const FpPrime& P, i128 D) {
    const double c8 = fp_red_c<8>(P), c0 = fp_red_c<0>(P);
    const i64 pi = (i64)p;
    auto one = [&](u64 x) {
        ++red_words;
        const uint32_t r8 = fp_red<8>((uint32_t)x, P, c8);
        const i64 d8 = (i64)r8 - 8 * pi, d0 = (int32_t)fp_red<0>((uint32_t)x, P, c0);
        for (i64 d : {d8, d0}) {
            EXPECT(((i64)x - d) % pi == 0, "fp_red: x mod p", p, x, d);
            EXPECT(((i128)(d < 0 ? -d : d) << 52) <= ((i128)p << 51) + (i128)x * iabs(D), "fp_red: |x - Q p| <= p/2 + x |kp - 2^52| / 2^52", p, x, d);
        }
        EXPECT(fp_canon((uint32_t)d0, (uint32_t)p) == x % p, "fp_red<0> + fp_canon = x mod p", p, x, d0);
    };
    for (u64 x : std::vector<u64>{0, 1, 2, p - 1, p, p + 1, 2 * p, 8 * p, 12 * p - 1, 16 * p - 1, 16 * p, 1ull << 31, (1ull << 32) - p, (1ull << 32) - 1}) one(x);
    for (int i = 0; i < 4096; ++i) one(rnd() & 0xffffffffull);
    for (u64 h = (p - 1) / 2; h < (1ull << 32); h += p)  // x near (n + 1/2) p
        for (u64 x = h > 256 ? h - 256 : 0; x <= h + 257 && x < (1ull << 32); ++x) one(x);
}

// ---- 3: the kernels, one prime a row
static void stages_ref(W* y, const Tab& T, u64 p, uint32_t m0, uint32_t m1) {
    for (uint32_t m = m0, t = N / (2 * m0); m < m1; m *= 2, t /= 2)
        for (uint32_t i = 0; i < m; ++i)
            for (uint32_t j = 2 * i * t; j < 2 * i * t + t; ++j) {
                const u64 u = y[j], v = (u64)y[j + t] * T.f[m + i] % p;
                y[j] = (W)((u + v) % p), y[j + t] = (W)((u + p - v) % p);
            }
}
struct Batch {
    int m;
    std::vector<u64> P;
    std::vector<Tab> T;
    std::vector<W> fw, fws;
    std::vector<PrimeConst> pr;
    std::vector<uint32_t> roff;
    std::vector<int32_t> rp;
    NttArgs args(W* y) const {
        NttArgs A{};
        A.base = y, A.roff = roff.data(), A.rprime = rp.data(), A.fw = fw.data(), A.fws = fws.data(), A.pr = pr.data();
        A.nrows = m, A.chunk = 0, A.snum = 1, A.xnum = 1, A.lazy = 2;
        return A;
    }
};
static long kwrong = 0, k12 = 0, kwords = 0, info_d = 0, info_q = 0, info_words = 0;
static double kmax = 0;  // cols_fp out, in p
template <class K>
static void launch(const NttArgs& A, unsigned bx, unsigned m, int thr, K k) {
    run({bx, m, 1}, thr, [&] { k(A); });
}
template <int F>
static void cols_fp(const Batch& B, const NttArgs& A) {
    model(F, 448, 512, 448, 512), hk_rows = 0;
    const long c = hk_calls;
    launch(A, 16, B.m, 256, ntt_fwd_cols_fp<F, 16>);
    EXPECT(hk_calls - c == (long)B.m * 4 * N, "cols_fp: every butterfly seen", 0, hk_calls - c, F);
}
template <int F>
static void rows_fp(const Batch& B, W* y) {
    model(F, 512 - 33, 512 + 33, 0, 1024), hk_rows = 1;
    const long c = hk_calls;
    launch(B.args(y), 256 / ROWS_Q, B.m, 16 * ROWS_Q, ntt_fwd_rows_fp<F, ROWS_Q>);
    EXPECT(hk_calls - c == (long)B.m * 4 * N, "rows_fp: every butterfly seen", 0, hk_calls - c, F);
}
static void cols_d(const Batch& B, const NttArgs& A) { launch(A, 16, B.m, 256, ntt_fwd_cols_d<2, 16>); }
static void cols8_d(const Batch& B, const NttArgs& A) { launch(A, 32, B.m, 256, ntt_fwd_cols8_d<2>); }
static void rows_q(const Batch& B, W* y) { launch(B.args(y), 256 / ROWS_Q, B.m, 16 * ROWS_Q, ntt_fwd_rows_q<2, 4>); }
static void rows_d(const Batch& B, W* y) { launch(B.args(y), 256 / ROWS_D, B.m, 32 * ROWS_D, ntt_fwd_rows_d<2>); }
static long diff(const std::vector<W>& a, const std::vector<W>& b) {
    long e = 0;
    for (size_t i = 0; i < a.size(); ++i) e += a[i] != b[i];
    return e;
}
template <int F>
static void kernels(Batch& B, bool all) {
    const int m = B.m;
    const size_t n = (size_t)m * N;
    // rows_fp alone: any words in
    for (int pat = 0; pat < 3; ++pat) {
        std::vector<W> x(n), want(n);
        for (int r = 0; r < m; ++r) {
            const u64 p = B.P[r];
            const u64 E[] = {0, 1, p - 1, p, p + 1, 2 * p - 1, 8 * p, 12 * p - 1, 16 * p - 1, 16 * p, 1ull << 31, (1ull << 32) - p, (1ull << 32) - 1};
            for (int j = 0; j < N; ++j) {
                const u64 v = pat == 0 ? rnd() & 0xffffffffull : pat == 1 ? E[rnd() % 13] : 0xffffffffull;
                x[r * N + j] = (W)v, want[r * N + j] = (W)(v % p);
            }
            stages_ref(&want[r * N], B.T[r], p, 256, N);
        }
        std::vector<W> y = x;
        rows_fp<F>(B, y.data());
        const long e = diff(y, want);
        kwrong += e;
        EXPECT(e == 0, "rows_fp on any words = the row stages mod p", B.P[0], e, pat);
        if (!all && pat == 1) break;
    }
    // canonical words (and p) through the three column passes into the row passes; pattern 4: two sources summed (soff)
    for (int pat = 0; pat < 5; ++pat) {
        std::vector<W> x(n), want(n), colw(n), src(2 * n);
        for (int r = 0; r < m; ++r) {
            const u64 p = B.P[r];
            for (int j = 0; j < N; ++j) {
                u64 v = pat == 0 || pat == 4 ? rnd() % p : pat == 1 ? (rnd() & 3) == 3 ? p : (rnd() & 1 ? 0 : (rnd() & 1) ? 1 : p - 1) : pat == 2 ? p : p - 1;
                if (pat == 4) {
                    const u64 s0 = rnd() % p;
                    src[r * N + j] = (W)s0, src[n + r * N + j] = (W)((v + p - s0) % p);
                }
                x[r * N + j] = (W)v, want[r * N + j] = (W)(v % p);
            }
        }
        colw = want;
        for (int r = 0; r < m; ++r) stages_ref(&colw[r * N], B.T[r], B.P[r], 1, 256), stages_ref(&want[r * N], B.T[r], B.P[r], 1, N);
        auto first = [&](std::vector<W>& y) {
            NttArgs A = B.args(y.data());
            if (pat == 4) A.src = src.data(), A.soff = B.roff.data(), A.snum = 2, A.sstride = n;
            return A;
        };
        std::vector<W> yi = x, ya, y8 = x, yc = x, y;
        cols_d(B, first(yi));
        ya = yi;
        rows_q(B, yi.data());
        EXPECT(diff(yi, want) == 0, "integer transform (cols_d -> rows_q<2,4>) = ntt_ref", B.P[0], diff(yi, want), pat);
        rows_fp<F>(B, ya.data());
        long e = diff(ya, want);
        EXPECT(e == 0, "cols_d -> rows_fp (AT = 10) = ntt_ref", B.P[0], e, pat);
        kwrong += e;
        cols8_d(B, first(y8));
        rows_fp<F>(B, y8.data());
        e = diff(y8, want);
        EXPECT(e == 0, "cols8_d -> rows_fp = ntt_ref", B.P[0], e, pat);
        kwrong += e;
        cols_fp<F>(B, first(yc));
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < N; ++j) {
                const W o = yc[r * N + j];
                EXPECT(o % B.P[r] == colw[r * N + j], "cols_fp = the column stages mod p", B.P[r], o, j);
                kmax = std::max(kmax, (double)o / B.P[r]), k12 += o >= 12 * B.P[r], ++kwords;
            }
        y = yc;
        rows_fp<F>(B, y.data());
        e = diff(y, want);
        EXPECT(e == 0, "cols_fp -> rows_fp (AT = 31) = ntt_ref", B.P[0], e, pat);
        kwrong += e;
        if (all || pat == 0) {  // not asserted: outside the input range of the integer row passes
            y = yc, rows_d(B, y.data()), info_d += diff(y, want);
            y = yc, rows_q(B, y.data()), info_q += diff(y, want);
            info_words += n;
        }
        if (!all && pat == 0) pat = 3;  // then the summed sources
    }
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && !strcmp(argv[1], "quick");
    const size_t most = argc > 2 ? 8 * (size_t)atoi(argv[2]) : ~(size_t)0;
    std::vector<u64> primes;
    for (u64 k = 1; (k << 17) + 1 < (1ull << 28); ++k)
        if (prime((k << 17) + 1)) primes.push_back((k << 17) + 1);
    printf("primes p = 1 mod 2^17 below 2^28: %zu, %llu .. %llu\n", primes.size(), (unsigned long long)primes[0], (unsigned long long)primes.back());
    for (int i = 0; i < 2; ++i)
        for (int s = 0; s < 9; ++s) ex_lo[i][s] = 1e9, ex_hi[i][s] = -1e9;
    ex_tint_lo = 1e9, ex_tint_hi = -1e9;
    on_block = [] { memset(hk_n, 0, sizeof hk_n); };
    long ki = 0;
    for (size_t b = 0; b < primes.size() && b < most; b += 8) {
        Batch B;
        B.m = (int)std::min<size_t>(8, primes.size() - b);
        for (int r = 0; r < B.m; ++r) {
            const u64 p = primes[b + r];
            B.P.push_back(p), B.T.push_back(tab(p, 16)), B.pr.push_back(pcst(p)), B.roff.push_back(r), B.rp.push_back(r);
            B.fw.insert(B.fw.end(), B.T[r].f.begin(), B.T[r].f.end()), B.fws.insert(B.fws.end(), B.T[r].fs.begin(), B.T[r].fs.end());
            blockDim.x = 1, threadIdx.x = 0;  // kp(): one lane
            const FpPrime P(B.pr[r]);
            i128 D;
            constants(p, P, B.T[r], D);
            ops(p, P, B.T[r]);
            reds(p, P, D);
        }
        const bool last = b + 8 >= primes.size();
        if (last)  // not asserted: the integer row passes on words in [12p, 942p/64], which cols_fp may give
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<W> x((size_t)B.m * N), want(x.size());
                for (int r = 0; r < B.m; ++r) {
                    const u64 p = B.P[r];
                    for (int j = 0; j < N; ++j) x[r * N + j] = (W)(12 * p + rnd() % (942 * p / 64 - 12 * p)), want[r * N + j] = (W)(x[r * N + j] % p);
                    stages_ref(&want[r * N], B.T[r], p, 256, N);
                }
                pass ? rows_q(B, x.data()) : rows_d(B, x.data());
                printf("not asserted: %s on words in [12p, 14.72p], primes %llu .. %llu: %ld of %zu wrong\n", pass ? "rows_q<2,4>" : "rows_d<2>", (unsigned long long)B.P[0], (unsigned long long)B.P.back(), diff(x, want), x.size());
            }
        kernels<2>(B, !quick || b == 0 || last);
        if (!quick && (b / 8 % 4 == 0 || last)) kernels<3>(B, false), kernels<4>(B, false), ++ki;
        fflush(stdout);
    }
    printf("constants: 64 |q - vw/p| bound, every w < p: %.6f (< %d), table twiddles exactly: %.6f; fp_red 64 |x - Qp| / p <= %.6f (<= 33); 2|kp - 2^52|/p <= %.4f\n", worst_q, FP_RHO, worst_qw, worst_red, worst_k);
    printf("single products checked %ld; fp_red words checked %ld\n", op_pairs, red_words);
    printf("butterflies seen in float passes: %ld; measured |t|/p float %.4f, t/p integer %.4f .. %.4f + v/2^32\n", hk_calls, ex_tfp, ex_tint_lo, ex_tint_hi);
    for (int i = 0; i < 2; ++i) {
        printf("%s words / p before stages 0..7, out (measured | assumed by fp_fwd_fits at F = 2):\n ", i ? "rows_fp" : "cols_fp");
        model(2, i ? 479 : 448, i ? 545 : 512, i ? 0 : 448, i ? 1024 : 512);
        for (int s = 0; s < 9; ++s) printf(" [%.2f, %.2f | %.2f, %.2f]", ex_lo[i][s], ex_hi[i][s], hk_lo[s] / 64.0, hk_hi[s] / 64.0);
        printf("\n");
    }
    int um = 512;
    while (fp_fwd_fits(2, 448, um + 1, 448, um + 1)) ++um;
    printf("cols_fp<2>: inputs below %.3f p fit the model (canonical inputs: p)\n", (um - 448) / 64.0);
    printf("cols_fp out: max %.3f p, words >= 12p: %ld of %ld; F = 3, 4 on %ld batches\n", kmax, k12, kwords, ki);
    printf("not asserted: cols_fp -> rows_d<2> wrong words %ld, cols_fp -> rows_q<2,4> %ld, of %ld\n", info_d, info_q, info_words);
    printf("kernel words wrong %ld; checks %ld, failures %ld\n", kwrong, checks, bad);
    for (auto& k : kinds) printf("  %ld x %s\n", k.second, k.first.c_str());
    printf("bad %ld\n", bad);
    return bad != 0;
}
