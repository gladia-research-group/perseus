// The forward row pass with a second transpose and one twiddle table (ntt_rows_t.cuh, PC_TUNE_ROWS_TAB t, u): after the
// column pass, against exact arithmetic, for TF 0 (both tables), 1 (companions computed), 2 (quotients in doubles); lazy 2
// (primes < 2^28) and, for TF 0 and 1, lazy 1 (primes < 2^30, the largest twiddles for the computed companions); no output
// step and epi 1, 2 (with and without ed), 3, x summed over two rows; MODE 0 and ROWS_EXT with grouped outputs. The inverse
// (ntt_inv_rows_t, TF 0 and 1) in place, from src and summing two source rows, then the column pass: the same words as the diet
// inverse row pass and the same column pass. The column passes on 8- and 4-column blocks against 16 (PC_TUNE_COLS_W).
#define PC_HOST_LANES
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "k/ntt_fp.cuh"
#include "k/ntt_rows_t.cuh"
#include "host.h"
using namespace pc;
int main() {
    const long NN = 65536;
    constexpr int R = 6, NP = 4;
    long bad = 0, checked = 0;
    for (int L : {2, 1}) {
        std::vector<Tab> T;
        std::vector<u64> P;
        std::vector<PrimeConst> pr;
        std::vector<W> F(NP * NN), Fs(NP * NN), I(NP * NN), Is(NP * NN), s(NP), ss(NP), ni(NP), nis(NP);
        for (int i = 0; i < NP; ++i) {
            P.push_back(below(L == 2 ? 28 : 30, i)), T.push_back(tab(P[i], 16)), pr.push_back(pcst(P[i]));
            memcpy(&F[i * NN], T[i].f.data(), NN * 4), memcpy(&Fs[i * NN], T[i].fs.data(), NN * 4);
            memcpy(&I[i * NN], T[i].i.data(), NN * 4), memcpy(&Is[i * NN], T[i].is.data(), NN * 4);
            ni[i] = (W)T[i].ninv, nis[i] = (W)(((u64)ni[i] << 32) / P[i]);
            s[i] = (W)(rnd() % P[i]), ss[i] = (W)(((u64)s[i] << 32) / P[i]);
        }
        std::vector<uint32_t> roff(R);
        std::vector<int32_t> id(R);
        for (int r = 0; r < R; ++r) roff[r] = r, id[r] = r % NP;
        std::vector<W> x(R * NN), ex(2 * R * NN), ed(R * NN), o0(R * NN), want(R * NN);
        for (long k = 0; k < R * NN; ++k) {
            const u64 p = P[id[k / NN]];
            x[k] = rnd() % p, ex[k] = rnd() % p, ex[k + R * NN] = rnd() % p, ed[k] = rnd() % p, o0[k] = rnd() % p;
        }
        want = x;
        for (int r = 0; r < R; ++r) ntt_ref(&want[r * NN], T[id[r]], P[id[r]]);
        NttArgs a0{};
        a0.roff = roff.data(), a0.rprime = id.data(), a0.fw = F.data(), a0.fws = Fs.data(), a0.iw = I.data(), a0.iws = Is.data(), a0.ninv = ni.data(), a0.ninvs = nis.data(), a0.pr = pr.data();
        a0.nrows = R, a0.lazy = L, a0.snum = 1, a0.xnum = 1;
        // epi forms: 0 none, 1, 2 with ed, 2 without (d = the output's words), 3, 1 with x summed over two rows
        for (int form = 0; form < 6; ++form)
            for (int ext = 0; ext < 2; ++ext)
                for (int tf = 0; tf < 3; ++tf) {
                    if (tf == 2 && L != 2) continue;
                    std::vector<W> y = x, o = o0, o2 = o0;
                    NttArgs a = a0;
                    a.base = y.data();
                    const int epi = form == 0 ? 0 : form == 1 || form == 5 ? 1 : form <= 3 ? 2 : 3;
                    if (epi) a.epi = epi, a.eout = o.data(), a.ex = ex.data(), a.es = s.data(), a.ess = ss.data();
                    if (form == 2) a.ed = ed.data();
                    if (form == 5) a.xnum = 2, a.xstride = (uint64_t)R * NN;
                    if (ext && epi) a.eout = nullptr, a.erows = 4, a.erow0 = 0, a.eouts[0] = o.data(), a.eouts[1] = o2.data();  // rows 4, 5 in o2
                    run({16, (unsigned)R}, 256, [&] { L == 2 ? ntt::ntt_fwd_cols_d<2>(a) : ntt::ntt_fwd_cols_d<1>(a); });
                    run({256 / ntt::ROWS_Q, (unsigned)R}, 16 * ntt::ROWS_Q, [&] {
                        if (L == 1) {
                            if (ext) tf == 0 ? ntt::ntt_fwd_rows_t<1, 0, ntt::ROWS_EXT>(a) : ntt::ntt_fwd_rows_t<1, 1, ntt::ROWS_EXT>(a);
                            else tf == 0 ? ntt::ntt_fwd_rows_t<1, 0>(a) : ntt::ntt_fwd_rows_t<1, 1>(a);
                        } else if (ext) {
                            tf == 0 ? ntt::ntt_fwd_rows_t<2, 0, ntt::ROWS_EXT>(a) : tf == 1 ? ntt::ntt_fwd_rows_t<2, 1, ntt::ROWS_EXT>(a) : ntt::ntt_fwd_rows_t<2, 2, ntt::ROWS_EXT>(a);
                        } else {
                            tf == 0 ? ntt::ntt_fwd_rows_t<2, 0>(a) : tf == 1 ? ntt::ntt_fwd_rows_t<2, 1>(a) : ntt::ntt_fwd_rows_t<2, 2>(a);
                        }
                    });
                    std::vector<W> got = epi ? o : y;
                    if (ext && epi)
                        for (long k = 4 * NN; k < R * NN; ++k) got[k] = o2[k];
                    long e = 0;
                    for (long k = 0; k < R * NN; ++k) {
                        const u64 p = P[id[k / NN]], v = want[k], sc = s[id[k / NN]];
                        u64 xs = ex[k];
                        if (form == 5) xs = (xs + ex[k + R * NN]) % p;
                        W r = (W)v;
                        if (epi == 1) r = (W)((xs + p - v) % p * sc % p);
                        if (epi == 2) r = (W)(((form == 2 ? ed[k] : o0[k]) + (xs + p - v) % p * sc) % p);
                        if (epi == 3) r = (W)((xs * sc + v) % p);
                        e += got[k] != r;
                    }
                    printf("forward, lazy %d, TF %d, %-8s, output form %d (epi %d)  %ld wrong words of %ld\n", L, tf, ext ? "ROWS_EXT" : "MODE 0", form, epi, e, R * NN);
                    bad += e, checked += R * NN;
                }
        // inverse: in place, from src, two src rows; the diet row pass then the column pass against ntt_inv_rows_t then the same
        std::vector<W> src(2 * R * NN);
        for (long k = 0; k < 2 * R * NN; ++k) src[k] = rnd() % P[id[(k % (R * NN)) / NN]];
        for (int form = 0; form < 3; ++form) {
            std::vector<W> got[3];
            for (int tf = -1; tf < 2; ++tf) {
                std::vector<W> y = x;
                NttArgs a = a0;
                a.base = y.data();
                if (form) a.src = src.data(), a.soff = roff.data();
                if (form == 2) a.snum = 2, a.sstride = (uint64_t)R * NN;
                if (tf < 0) run({64, (unsigned)R}, 128, [&] { L == 2 ? ntt::ntt_inv_rows_d<2>(a) : ntt::ntt_inv_rows_d<1>(a); });
                else
                    run({256 / ntt::ROWS_Q, (unsigned)R}, 16 * ntt::ROWS_Q, [&] {
                        if (L == 2) tf ? ntt::ntt_inv_rows_t<2, 1>(a) : ntt::ntt_inv_rows_t<2, 0>(a);
                        else tf ? ntt::ntt_inv_rows_t<1, 1>(a) : ntt::ntt_inv_rows_t<1, 0>(a);
                    });
                NttArgs c = a0;
                c.base = y.data();
                run({16, (unsigned)R}, 256, [&] { L == 2 ? ntt::ntt_inv_cols_d<2>(c) : ntt::ntt_inv_cols_d<1>(c); });
                got[tf + 1] = y;
            }
            for (int tf = 0; tf < 2; ++tf) {
                long e = 0;
                for (long k = 0; k < R * NN; ++k) e += got[tf + 1][k] != got[0][k];
                printf("inverse, lazy %d, TF %d, %-12s then the column pass  %ld wrong words of %ld\n", L, tf, form == 0 ? "in place" : form == 1 ? "from src" : "two src rows", e, R * NN);
                bad += e, checked += R * NN;
            }
            long moved = 0;
            for (long k = 0; k < R * NN; ++k) moved += got[0][k] != x[k];
            if (!moved) printf("inverse wrote nothing\n"), ++bad;
        }
    }
    // the column passes on 8- and 4-column blocks (PC_TUNE_COLS_W 8, 4) against 16: forward from words, inverse from words
    {
        const int L = 2;
        std::vector<Tab> T;
        std::vector<u64> P;
        std::vector<PrimeConst> pr;
        std::vector<W> F(NP * NN), Fs(NP * NN), I(NP * NN), Is(NP * NN), ni(NP), nis(NP);
        for (int i = 0; i < NP; ++i) {
            P.push_back(below(28, i)), T.push_back(tab(P[i], 16)), pr.push_back(pcst(P[i]));
            memcpy(&F[i * NN], T[i].f.data(), NN * 4), memcpy(&Fs[i * NN], T[i].fs.data(), NN * 4);
            memcpy(&I[i * NN], T[i].i.data(), NN * 4), memcpy(&Is[i * NN], T[i].is.data(), NN * 4);
            ni[i] = (W)T[i].ninv, nis[i] = (W)(((u64)ni[i] << 32) / P[i]);
        }
        std::vector<uint32_t> roff(R);
        std::vector<int32_t> id(R);
        for (int r = 0; r < R; ++r) roff[r] = r, id[r] = r % NP;
        std::vector<W> x(R * NN);
        for (long k = 0; k < R * NN; ++k) x[k] = rnd() % P[id[k / NN]];
        NttArgs a0{};
        a0.roff = roff.data(), a0.rprime = id.data(), a0.fw = F.data(), a0.fws = Fs.data(), a0.iw = I.data(), a0.iws = Is.data(), a0.ninv = ni.data(), a0.ninvs = nis.data(), a0.pr = pr.data();
        a0.nrows = R, a0.lazy = L, a0.snum = 1, a0.xnum = 1;
        for (int inv = 0; inv < 2; ++inv) {
            std::vector<W> got[3];
            for (int c = 0; c < 3; ++c) {
                std::vector<W> y = x;
                NttArgs a = a0;
                a.base = y.data();
                const int cb = c == 0 ? 16 : c == 1 ? 8 : 4;
                run({256u / cb, (unsigned)R}, 16 * cb, [&] {
                    if (inv) cb == 16 ? ntt::ntt_inv_cols_d<2, 16>(a) : cb == 8 ? ntt::ntt_inv_cols_d<2, 8>(a) : ntt::ntt_inv_cols_d<2, 4>(a);
                    else cb == 16 ? ntt::ntt_fwd_cols_d<2, 16>(a) : cb == 8 ? ntt::ntt_fwd_cols_d<2, 8>(a) : ntt::ntt_fwd_cols_d<2, 4>(a);
                });
                got[c] = y;
            }
            for (int c = 1; c < 3; ++c) {
                long e = 0;
                for (long k = 0; k < R * NN; ++k) e += got[c][k] != got[0][k];
                printf("%s column pass, %d-column blocks against 16  %ld wrong words of %ld\n", inv ? "inverse" : "forward", c == 1 ? 8 : 4, e, R * NN);
                bad += e, checked += R * NN;
            }
        }
        {  // the float inverse column pass (F 2) on 8- and 4-column blocks against 16
            std::vector<W> got[3];
            for (int c = 0; c < 3; ++c) {
                std::vector<W> y = x;
                NttArgs a = a0;
                a.base = y.data();
                const int cb = c == 0 ? 16 : c == 1 ? 8 : 4;
                run({256u / cb, (unsigned)R}, 16 * cb, [&] { cb == 16 ? ntt::ntt_inv_cols_fp<2, 16>(a) : cb == 8 ? ntt::ntt_inv_cols_fp<2, 8>(a) : ntt::ntt_inv_cols_fp<2, 4>(a); });
                got[c] = y;
            }
            for (int c = 1; c < 3; ++c) {
                long e = 0;
                for (long k = 0; k < R * NN; ++k) e += got[c][k] != got[0][k];
                printf("float inverse column pass, %d-column blocks against 16  %ld wrong words of %ld\n", c == 1 ? 8 : 4, e, R * NN);
                bad += e, checked += R * NN;
            }
            long moved = 0;
            for (long k = 0; k < R * NN; ++k) moved += got[0][k] != x[k];
            if (!moved) printf("float inverse column pass wrote nothing\n"), ++bad;
        }
    }
    printf("rowst: %ld words checked, %ld wrong\n", checked, bad);
    return bad != 0;
}
