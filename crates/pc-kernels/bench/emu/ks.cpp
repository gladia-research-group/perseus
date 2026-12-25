// ksrun.cuh, ntt_pair.cuh and ntt_bulk.cuh on the host: one-rotation key dots against exact integer arithmetic (bulk copies land only when a
// thread waits for them, poison before), row passes of two halves against ntt_fwd_rows_d / ntt_inv_rows_d and the exact transform.
#define PC_HOST_LANES
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "k/ntt_pair.cuh"
#include "host.h"
#include <map>
static char run_smem[1 << 20];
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
        if (++t > 1000) die("hang");
        yield_();
    }
}
}}
#include "k/chacha.cuh"
namespace pc { namespace ks { inline size_t key_row(int t, int nq, int sh) { return (size_t)(t < nq ? t : t - sh) * N; } } }
#include "k/ksrun.cuh"
#include "k/ntt_bulk.cuh"
using namespace pc;
static long bad = 0;
template <class T> static T* mem(size_t n) { return (T*)aligned_alloc(256, (n * sizeof(T) + 255) / 256 * 256); }

static void dots() {
    const int nq = 5, np = 3, NP = nq + np;
    std::vector<u64> P;
    std::vector<PrimeConst> pr;
    for (int i = 0; i < NP; ++i) P.push_back(below(28, i)), pr.push_back(pcst(P[i]));
    const size_t poly = (size_t)NP * N;
    auto polys = [&](size_t n) { W* v = mem<W>(n * poly); for (size_t i = 0; i < n * poly; ++i) { u64 p = P[i / N % NP], r = rnd(); v[i] = r % 16 == 0 ? p - 1 : r % 16 == 1 ? 0 : (r >> 8) % p; } return v; };
    std::vector<W> pm(NP), pms(NP);
    for (int t = 0; t < NP; ++t) pm[t] = rnd() % P[t], pms[t] = ((u64)pm[t] << 32) / P[t];
    W *x = polys(2), *mu = polys(6), *kb = polys(6), *ka = polys(6), *old = polys(2), *o = mem<W>(2 * poly);
    struct C { int nd, mode, sh, runs; uint32_t k; };
    int i = 0;
    for (const C& c : {C{1, 1, 0, 1, 5}, C{1, 1, 0, 2, 25}, C{1, 0, 0, 4, 2 * N - 1}, C{2, 2, 0, 2, 1}, C{3, 1, 0, 4, 125}, C{4, 1, 0, 8, 3125}, C{6, 1 | KS_ACC, 0, 16, 5}, C{1, 2 | KS_ACC, 0, 32, 2 * N - 5}, C{2, 1, 2, 2, 78125 % (2 * N)}}) {
        int32_t dof[NP]; for (int t = 0; t < NP; ++t) dof[t] = t < nq ? t * c.nd / nq : -1;
        std::vector<uint32_t> rows = c.sh ? std::vector<uint32_t>{0, 2, (uint32_t)nq, (uint32_t)NP - 1} : std::vector<uint32_t>{1, (uint32_t)nq - 1, (uint32_t)NP - 1};
        const void *pb = kb, *pa = ka;
        ksrun::Args G{}; KsArgs& A = G.ks;
        A.c0 = x, A.c1 = x + poly, A.modup = mu, A.out0 = o, A.out1 = o + poly, A.kb = &pb, A.ka = &pa, A.autok = &c.k, A.rows = rows.data(), A.digit_of = dof, A.pmod = pm.data(), A.pmods = pms.data(), A.pr = pr.data();
        A.mu_digit_stride = A.key_digit_stride = poly, A.K = A.R = 1, A.ndig = c.nd, A.c0_mode = c.mode, A.nq = nq, A.nrows = rows.size(), G.sh = c.sh, G.runs = c.runs;
        memcpy(o, old, 8 * poly);
        cap = ksrun::HEAD + min(c.runs, ksrun::FLY) * ksrun::slot_bytes(c.nd);
        run({(unsigned)(ksrun::RUNS_ROW / c.runs), (unsigned)rows.size(), 1}, 128, [&] { ksrun::ks_dot_run<Barrett64<W>>(G); });
        std::vector<W> want(old, old + 2 * poly);
        for (uint32_t t : rows) for (uint32_t s = 0; s < N; ++s) {
            const u64 p = P[t]; u128 s0 = 0, s1 = 0; const size_t at = (size_t)t * N + s, kt = (size_t)((int)t < nq ? t : t - c.sh) * N + s;
            for (int d = 0; d < c.nd; ++d) { const u64 v = d == dof[t] ? x[poly + at] : mu[d * poly + at]; s0 += (u128)v * kb[d * poly + kt], s1 += (u128)v * ka[d * poly + kt]; }
            if ((c.mode & 3) == 1 && (int)t < nq) s0 += (u128)x[at] * pm[t];
            if ((c.mode & 3) == 2) s0 += x[at];
            const size_t to = (size_t)t * N + (c.k == 1 ? s : automorph_slot(c.k, s));
            if (c.mode & KS_ACC) s0 += old[to], s1 += old[poly + to];
            want[to] = s0 % p, want[poly + to] = s1 % p;
        }
        long e = 0; for (size_t j = 0; j < 2 * poly; ++j) e += want[j] != o[j];
        printf("dot %d: %d digits, k %u, mode %d, key shift %d, %d runs a block: %ld wrong\n", i++, c.nd, c.k, c.mode, c.sh, c.runs, e), bad += e;
    }
    for (int rows : {6, 9, 13, 23, 38, 51}) for (int nd : {1, 2, 4}) for (int sms : {148, 188}) {  // the plan holds its launch
        const int split = sms == 148 ? 228 : 100; const ksrun::Plan p = ksrun::plan(rows, nd, sms, split, split * 1024); const int blocks = rows * (128 / p.runs);
        if (!p.runs || p.smem < ksrun::HEAD + min(p.runs, 2) * ksrun::slot_bytes(nd)) ++bad;
        printf("plan %d SMs, %d rows, %d digits: %d runs, %d blocks (%.1f a SM), %d KB each, %d fit\n", sms, rows, nd, p.runs, blocks, (double)blocks / sms, p.smem / 1024, split * 1024 / (p.smem + 1024));
    }
}

static void pairs() {
    const int L = 2, H = 2 * L;
    std::vector<u64> P; std::vector<PrimeConst> pr; std::vector<Tab> T;
    W *fw = mem<W>(L * N), *fws = mem<W>(L * N), *iw = mem<W>(L * N), *iws = mem<W>(L * N), *src = mem<W>(2 * H * N), *y = mem<W>(H * N), *z = mem<W>(H * N), *eo = mem<W>(H * N), *e1 = mem<W>(H * N);
    for (int i = 0; i < L; ++i) { P.push_back(below(28, i)), pr.push_back(pcst(P[i])), T.push_back(tab(P[i], 16)); memcpy(fw + i * N, T[i].f.data(), 4 * N), memcpy(fws + i * N, T[i].fs.data(), 4 * N), memcpy(iw + i * N, T[i].i.data(), 4 * N), memcpy(iws + i * N, T[i].is.data(), 4 * N); }
    std::vector<W> ni, nis, s, ss; for (int i = 0; i < L; ++i) ni.push_back(T[i].ninv), nis.push_back((T[i].ninv << 32) / P[i]), s.push_back(rnd() % P[i]), ss.push_back(((u64)s[i] << 32) / P[i]);
    for (size_t i = 0; i < (size_t)2 * H * N; ++i) { u64 p = P[i / N % L], r = rnd(); src[i] = r % 8 == 0 ? p - 1 : r % 8 == 1 ? 0 : (r >> 8) % p; }
    const uint32_t ro[4] = {2, 1, 0, 3}, so[4] = {0, 1, 2, 3}; const int32_t rp[4] = {0, 1, 0, 1};
    NttArgs A{}; A.roff = ro, A.rprime = rp, A.fw = fw, A.fws = fws, A.iw = iw, A.iws = iws, A.ninv = ni.data(), A.ninvs = nis.data(), A.pr = pr.data(), A.nrows = H, A.snum = 1, A.xnum = 1, A.lazy = 2 | NTT_HALVES;
    const dim3 g{256 / ntt::ROWS_D, L, 1};
    auto cols = [&](NttArgs B, auto f) { run({16, (unsigned)H, 1}, 256, [&] { f(B); }); };
    for (int snum : {1, 2}) {
        std::vector<W> want(H * N); for (int i = 0; i < H; ++i) { std::vector<W> v(N); for (int j = 0; j < N; ++j) v[j] = (src[i * N + j] + (snum == 2 ? (u64)src[(H + i) * N + j] : 0)) % P[rp[i]]; ntt_ref(v.data(), T[rp[i]], P[rp[i]]); memcpy(&want[ro[i] * N], v.data(), 4 * N); }
        NttArgs B = A; B.base = y, B.src = src, B.soff = so, B.snum = snum, B.sstride = H * N;
        cols(B, ntt::ntt_fwd_cols_d<2>);
        std::vector<W> y16(y, y + H * N);  // the 32-column pass (PC_TUNE_COLS32) against the 16-column one, whose transform is checked below
        run({8, (unsigned)H, 1}, 512, [&] { ntt::ntt_fwd_cols_d<2, 32>(B); });
        long c32 = 0; for (int j = 0; j < H * N; ++j) c32 += y[j] != y16[j];
        printf("forward, 32 columns: %ld wrong\n", c32), bad += c32;
        memcpy(z, y, 4 * H * N);
        run(g, 128, [&] { ntt::ntt_fwd_rows_p<2, true>(B); });
        long e = 0; for (int j = 0; j < H * N; ++j) e += y[j] != want[j];
        printf("forward, %d sources: %ld wrong\n", snum, e), bad += e;
        for (int epi : {1, 2, 3}) {  // the epilogues, one with a sum of two rows
            NttArgs E = B; E.base = z, E.eout = eo, E.ex = src, E.es = s.data(), E.ess = ss.data(), E.epi = epi, E.xnum = epi == 1 ? 2 : 1, E.xstride = H * N;
            for (int j = 0; j < H * N; ++j) eo[j] = e1[j] = rnd() % P[0] % P[1];
            run(g, 128, [&] { ntt::ntt_fwd_rows_p<2, false>(E); });
            long w = 0; for (int i = 0; i < H; ++i) for (int j = 0; j < N; ++j) {
                const u64 p = P[rp[i]]; const size_t at = ro[i] * N + j; const u64 X = (src[at] + (epi == 1 ? (u64)src[H * N + at] : 0)), v = want[at];
                u64 r = 0;
                if (epi == 3) r = ((u128)(X % (1ull << 32)) * s[rp[i]] + v) % p; else r = (u128)((X % p + p - v) % p) * s[rp[i]] % p;
                if (epi == 2) r = (r + e1[at]) % p;
                w += eo[at] != r;
            }
            printf("forward, epilogue %d: %ld wrong\n", epi, w), bad += w;
        }
        NttArgs I = A; I.base = z, I.src = src, I.soff = so, I.snum = snum, I.sstride = H * N;
        run(g, 128, [&] { ntt::ntt_inv_rows_p<1, true>(I); });
        NttArgs J = I; J.base = y;
        run({256 / ntt::ROWS_D, (unsigned)H, 1}, 128, [&] { ntt::ntt_inv_rows_d<1>(J); });
        long w = 0; for (int j = 0; j < H * N; ++j) w += z[j] != y[j];
        cols(I, ntt::ntt_inv_cols_d<1>);
        for (int i = 0; i < H; ++i) { std::vector<W> v(N); for (int j = 0; j < N; ++j) v[j] = (src[i * N + j] + (snum == 2 ? (u64)src[(H + i) * N + j] : 0)) % P[rp[i]]; intt_ref(v.data(), T[rp[i]], P[rp[i]]); for (int j = 0; j < N; ++j) w += v[j] != z[ro[i] * N + j]; }
        printf("inverse, %d sources: %ld wrong\n", snum, w), bad += w;
    }
}
// the row passes with bulk copies: against exact integer arithmetic and, with the epilogues, against ntt_fwd_rows_d / ntt_inv_rows_d
template <int TW, bool LINES>
static void bulks(int L1) {
    const int L = 2, H = 3;
    std::vector<u64> P; std::vector<PrimeConst> pr; std::vector<Tab> T;
    W *fw = mem<W>(L * N), *fws = mem<W>(L * N), *iw = mem<W>(L * N), *iws = mem<W>(L * N), *src = mem<W>(2 * H * N), *y = mem<W>(H * N), *z = mem<W>(H * N), *eo = mem<W>(2 * H * N), *e1 = mem<W>(2 * H * N), *ed = mem<W>(H * N);
    for (int i = 0; i < L; ++i) { P.push_back(below(28, 3 + i)), pr.push_back(pcst(P[i])), T.push_back(tab(P[i], 16)); memcpy(fw + i * N, T[i].f.data(), 4 * N), memcpy(fws + i * N, T[i].fs.data(), 4 * N), memcpy(iw + i * N, T[i].i.data(), 4 * N), memcpy(iws + i * N, T[i].is.data(), 4 * N); }
    const uint32_t ro[3] = {2, 0, 1}, so[3] = {0, 1, 2}; const int32_t rp[3] = {1, 0, 1};
    std::vector<W> ni, nis, s, ss; for (int i = 0; i < L; ++i) ni.push_back(T[i].ninv), nis.push_back((T[i].ninv << 32) / P[i]), s.push_back(rnd() % P[i]), ss.push_back(((u64)s[i] << 32) / P[i]);
    for (int i = 0; i < 2 * H; ++i) for (int j = 0; j < N; ++j) { u64 p = P[rp[i % H]], r = rnd(); src[i * N + j] = r % 8 == 0 ? p - 1 : r % 8 == 1 ? 0 : (r >> 8) % p; }
    NttArgs A{}; A.roff = ro, A.rprime = rp, A.fw = fw, A.fws = fws, A.iw = iw, A.iws = iws, A.ninv = ni.data(), A.ninvs = nis.data(), A.pr = pr.data(), A.nrows = H, A.snum = 1, A.xnum = 1, A.lazy = L1;
    cap = ntt::RB_SMEM<TW>;
    const dim3 g{256 / ntt::ROWS_Q, H, 1}, gd{256 / ntt::ROWS_D, H, 1};
    auto cols = [&](NttArgs B, auto f) { run({16, (unsigned)H, 1}, 256, [&] { f(B); }); };
    auto fwd = [&](NttArgs B) { mbs.clear(); run(g, 128, [&] { L1 == 2 ? ntt::ntt_fwd_rows_b<2, TW, LINES>(B) : ntt::ntt_fwd_rows_b<1, TW, LINES>(B); }); };
    for (int snum : {1, 2}) {
        NttArgs B = A; B.base = y, B.src = src, B.soff = so, B.snum = snum, B.sstride = H * N;
        if (L1 == 2) cols(B, ntt::ntt_fwd_cols_d<2>); else cols(B, ntt::ntt_fwd_cols_d<1>);
        memcpy(z, y, 4 * H * N);
        fwd(B);
        long e = 0; for (int i = 0; i < H; ++i) { std::vector<W> v(N); for (int j = 0; j < N; ++j) v[j] = (src[i * N + j] + (snum == 2 ? (u64)src[(H + i) * N + j] : 0)) % P[rp[i]]; ntt_ref(v.data(), T[rp[i]], P[rp[i]]); for (int j = 0; j < N; ++j) e += y[ro[i] * N + j] != v[j]; }
        printf("bulk %d %d, lazy %d, forward, %d sources: %ld wrong\n", TW, LINES, L1, snum, e), bad += e;
        for (int epi : {1, 2, 3, 4, 5}) {  // 4: 2 with ed; 5: 3 with an output per row
            NttArgs E = B; E.base = z, E.eout = eo, E.ex = src, E.es = s.data(), E.ess = ss.data(), E.epi = epi == 4 ? 2 : epi == 5 ? 3 : epi, E.xnum = epi == 1 ? 2 : 1, E.xstride = H * N;
            if (epi == 4) { for (int i = 0; i < H; ++i) for (int j = 0; j < N; ++j) ed[ro[i] * N + j] = rnd() % P[rp[i]]; E.ed = ed; }
            if (epi == 5) E.erows = 1, E.eouts[0] = eo + N, E.eouts[1] = eo + 2 * N, E.eouts[2] = eo;
            for (int j = 0; j < 2 * H * N; ++j) eo[j] = e1[j] = rnd() % P[0] % P[1];
            fwd(E);
            NttArgs D = E; if (epi == 5) D.eouts[0] = e1 + N, D.eouts[1] = e1 + 2 * N, D.eouts[2] = e1; else D.eout = e1;
            run(gd, 128, [&] { L1 == 2 ? ntt::ntt_fwd_rows_d<2, 10, ntt::ROWS_EXT>(D) : ntt::ntt_fwd_rows_d<1, 10, ntt::ROWS_EXT>(D); });
            long w = 0; for (int j = 0; j < 2 * H * N; ++j) w += eo[j] != e1[j];
            printf("bulk %d %d, lazy %d, epilogue %d: %ld wrong\n", TW, LINES, L1, epi, w), bad += w;
        }
        for (bool inplace : {false, true}) {
            if (inplace && (snum == 2)) continue;
            NttArgs I = A; I.base = z; if (!inplace) I.src = src, I.soff = so, I.snum = snum, I.sstride = H * N; else for (int i = 0; i < H; ++i) memcpy(z + ro[i] * N, src + i * N, 4 * N);
            NttArgs J = I; J.base = y; if (inplace) memcpy(y, z, 4 * H * N);
            mbs.clear(); run(g, 128, [&] { ntt::ntt_inv_rows_b<1, TW, LINES>(I); });
            run(gd, 128, [&] { ntt::ntt_inv_rows_d<1>(J); });
            long w = 0, d = 0;  // between the passes words are lazy: the residue counts, the representative may differ
            for (int i = 0; i < H; ++i) for (int j = 0; j < N; ++j) { const size_t at = ro[i] * N + j; const u64 p = P[rp[i]]; w += z[at] % p != y[at] % p || z[at] >= 2 * p, d += z[at] != y[at]; }
            cols(I, ntt::ntt_inv_cols_d<1>);
            for (int i = 0; i < H; ++i) { std::vector<W> v(N); for (int j = 0; j < N; ++j) v[j] = (src[i * N + j] + (snum == 2 ? (u64)src[(H + i) * N + j] : 0)) % P[rp[i]]; intt_ref(v.data(), T[rp[i]], P[rp[i]]); for (int j = 0; j < N; ++j) w += v[j] != z[ro[i] * N + j]; }
            printf("bulk %d %d, inverse, %d sources, in place %d (%ld lazy words of the other representative): %ld wrong\n", TW, LINES, snum, inplace, d, w), bad += w;
        }
    }
}
int main() { dots(), pairs(); for (int l : {1, 2}) bulks<4, false>(l), bulks<4, true>(l), bulks<3, true>(l); printf("bad %ld\n", bad); return bad != 0; }
