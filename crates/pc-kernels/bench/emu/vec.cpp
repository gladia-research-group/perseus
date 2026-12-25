// The diet row passes with 256-bit accesses (PC_TUNE_ROWS_TAB v, w: ntt_fwd_rows_d / ntt_inv_rows_d with VEC 1, 2; x: the copies
// with two rows a warp, ntt_fwd_rows_d2 / ntt_inv_rows_d2, half the blocks): forward
// transforms (the column pass, then the row pass) against exact arithmetic, plain and with the output step (epi 1: (x - v) s,
// epi 3: x s + v) against exact arithmetic, both modes (ROWS_EXT); the inverse row pass in place, out of place and summing two
// source rows, word for word against the pass without VEC.
#define PC_HOST_LANES
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "host.h"
using namespace pc;
int main() {
    const long NN = 65536;
    constexpr int R = 6, NP = 4;
    long bad = 0, checked = 0;
    std::vector<Tab> T;
    std::vector<u64> P;
    std::vector<PrimeConst> pr;
    std::vector<W> F(NP * NN), Fs(NP * NN), I(NP * NN), Is(NP * NN), s(NP), ss(NP);
    for (int i = 0; i < NP; ++i) {
        P.push_back(below(28, i)), T.push_back(tab(P[i], 16)), pr.push_back(pcst(P[i]));
        memcpy(&F[i * NN], T[i].f.data(), NN * 4), memcpy(&Fs[i * NN], T[i].fs.data(), NN * 4);
        memcpy(&I[i * NN], T[i].i.data(), NN * 4), memcpy(&Is[i * NN], T[i].is.data(), NN * 4);
        s[i] = (W)(rnd() % P[i]), ss[i] = (W)(((u64)s[i] << 32) / P[i]);
    }
    std::vector<uint32_t> roff(R);
    std::vector<int32_t> id(R);
    for (int r = 0; r < R; ++r) roff[r] = r, id[r] = r % NP;
    std::vector<W> x(R * NN), ex(R * NN), want(R * NN);
    for (long k = 0; k < R * NN; ++k) x[k] = rnd() % P[id[k / NN]], ex[k] = rnd() % P[id[k / NN]];
    want = x;
    for (int r = 0; r < R; ++r) ntt_ref(&want[r * NN], T[id[r]], P[id[r]]);
    auto count = [&](const char* nm, const std::vector<W>& got, const std::function<W(long)>& ref) {
        long e = 0;
        for (long k = 0; k < R * NN; ++k) e += got[k] != ref(k);
        printf("%-58s %ld wrong words of %ld\n", nm, e, R * NN);
        bad += e, checked += R * NN;
    };
    NttArgs a0{};
    a0.roff = roff.data(), a0.rprime = id.data(), a0.fw = F.data(), a0.fws = Fs.data(), a0.iw = I.data(), a0.iws = Is.data(), a0.pr = pr.data();
    a0.nrows = R, a0.lazy = 2, a0.snum = 1, a0.xnum = 1;
    // forward: VEC 0 (today's), 1, 2; no output step, epi 1, epi 3; MODE 0 and ROWS_EXT
    for (int epi : {0, 1, 3})
        for (int ext = 0; ext < 2; ++ext)
            for (int vec = 0; vec < 4; ++vec) {
                std::vector<W> y = x, o(R * NN, 0);
                NttArgs a = a0;
                a.base = y.data();
                if (epi) a.epi = epi, a.eout = o.data(), a.ex = ex.data(), a.es = s.data(), a.ess = ss.data();
                run({16, (unsigned)R}, 256, [&] { ntt::ntt_fwd_cols_d<2>(a); });
                run({vec == 3 ? 32u : 64u, (unsigned)R}, 128, [&] {
                    if (vec == 3) ext ? ntt::ntt_fwd_rows_d2<2, 10, ntt::ROWS_EXT>(a) : ntt::ntt_fwd_rows_d2<2>(a);
                    else if (ext) vec == 0 ? ntt::ntt_fwd_rows_d<2, 10, ntt::ROWS_EXT>(a) : vec == 1 ? ntt::ntt_fwd_rows_d<2, 10, ntt::ROWS_EXT, false, false, 1>(a) : ntt::ntt_fwd_rows_d<2, 10, ntt::ROWS_EXT, false, false, 2>(a);
                    else vec == 0 ? ntt::ntt_fwd_rows_d<2>(a) : vec == 1 ? ntt::ntt_fwd_rows_d<2, 10, 0, false, false, 1>(a) : ntt::ntt_fwd_rows_d<2, 10, 0, false, false, 2>(a);
                });
                char nm[128];
                snprintf(nm, sizeof nm, "forward, %s, %s, output step %d", vec == 3 ? "two rows a warp" : vec == 2 ? "VEC 2" : vec ? "VEC 1" : "VEC 0", ext ? "ROWS_EXT" : "MODE 0", epi);
                count(nm, epi ? o : y, [&](long k) -> W {
                    const u64 p = P[id[k / NN]], v = want[k], xs = ex[k], sc = s[id[k / NN]];
                    if (epi == 1) return (W)((xs + p - v) % p * sc % p);
                    if (epi == 3) return (W)((xs * sc + v) % p);
                    return (W)v;
                });
            }
    // inverse row pass: VEC 1 against VEC 0, in place, out of place (src), two source rows summed
    std::vector<W> src(2 * R * NN);
    for (long k = 0; k < 2 * R * NN; ++k) src[k] = rnd() % P[id[(k % (R * NN)) / NN]];
    for (int form = 0; form < 3; ++form) {
        std::vector<W> got[3];
        for (int vec = 0; vec < 3; ++vec) {
            std::vector<W> y = x;
            NttArgs a = a0;
            a.base = y.data();
            if (form) a.src = src.data(), a.soff = roff.data();
            if (form == 2) a.snum = 2, a.sstride = (uint64_t)R * NN;
            run({vec == 2 ? 32u : 64u, (unsigned)R}, 128, [&] { vec == 2 ? ntt::ntt_inv_rows_d2<1>(a) : vec ? ntt::ntt_inv_rows_d<1, 10, false, 1>(a) : ntt::ntt_inv_rows_d<1>(a); });
            got[vec] = y;
        }
        char nm[128];
        for (int v = 1; v < 3; ++v) {
            snprintf(nm, sizeof nm, "inverse row pass, %s against VEC 0, %s", v == 2 ? "two rows a warp" : "VEC 1", form == 0 ? "in place" : form == 1 ? "from src" : "two src rows");
            count(nm, got[v], [&](long k) { return got[0][k]; });
        }
        bool moved = false;
        for (long k = 0; k < R * NN && !moved; ++k) moved = got[0][k] != x[k];
        if (!moved) printf("inverse row pass wrote nothing\n"), ++bad;
    }
    printf("vec: %ld words checked, %ld wrong\n", checked, bad);
    return bad != 0;
}
