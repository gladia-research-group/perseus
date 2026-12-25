// The forward transforms of kbench's "chain" cases with more rows than prime ids (shapes.h), with kbench's own row map and, behind
// it, the table the card has there (prime ids 0 .. 127): the integer passes and those in doubles, blocks in both orders, every
// word against exact arithmetic. With the map of 128 entries (g++ -DKB_ROW_IDS=128) rows run twice in place: wrong words.
#define PC_HOST_LANES
#include "shim.h"
#include "k/args.cuh"
#include "k/ntt.cuh"
#include "k/ntt_fp.cuh"
#include "host.h"
#include "../shapes.h"  // through run.sh's -I
using namespace pc;
int main() {
    const long NN = 65536;
    constexpr int IDS = 128;
    long bad = 0;
    std::vector<Tab> T;
    std::vector<u64> P;
    std::vector<PrimeConst> pr;
    std::vector<W> F(IDS * NN), Fs(IDS * NN);
    for (int i = 0; i < 61; ++i) {
        P.push_back(below(28, i)), T.push_back(tab(P[i], 16)), pr.push_back(pcst(P[i]));
        memcpy(&F[i * NN], T[i].f.data(), NN * 4), memcpy(&Fs[i * NN], T[i].fs.data(), NN * 4);
    }
    std::vector<uint32_t> map;
    for (int i = 0; i < KB_ROW_IDS; ++i) map.push_back(i);
    for (int i = 0; i < IDS; ++i) map.push_back(i);
    for (const ConvShape& c : CONV_SHAPES) {
        const int n = c.jobs * c.nt;
        if (!c.chain() || n <= IDS) continue;
        std::vector<int> id;
        for (int i = 0; i < n; ++i) id.push_back(c.ns + i % c.nt);
        std::vector<W> x(n * NN), want;
        for (long k = 0; k < n * NN; ++k) x[k] = rnd() % P[id[k / NN]];
        want = x;
        for (int r = 0; r < n; ++r) ntt_ref(&want[r * NN], T[id[r]], P[id[r]]);
        for (int fp = 0; fp < 2; ++fp)
            for (int rev = 0; rev < 2; ++rev) {
                std::vector<W> y = x;
                NttArgs a{};
                a.base = y.data(), a.roff = map.data(), a.rprime = id.data(), a.fw = F.data(), a.fws = Fs.data(), a.pr = pr.data(), a.nrows = n, a.lazy = 2, a.snum = 1;
                on_block = [&] { if (rev) blockIdx.y = n - 1 - blockIdx.y; };
                run({16, (unsigned)n}, 256, [&] { fp ? ntt::ntt_fwd_cols_fp<2, 16>(a) : ntt::ntt_fwd_cols_d<2>(a); });
                if (fp) run({32, (unsigned)n}, 128, [&] { ntt::ntt_fwd_rows_fp<2, 8>(a); });
                else run({64, (unsigned)n}, 128, [&] { ntt::ntt_fwd_rows_d<2>(a); });
                on_block = nullptr;
                long e = 0, rows = 0, first = -1;
                unsigned long long h = 0;
                for (int r = 0; r < n; ++r) {
                    const long w = e;
                    for (long k = r * NN; k < (r + 1) * NN; ++k) e += y[k] != want[k], h = (h ^ y[k]) * 0x100000001B3ull;
                    if (e > w && first < 0) first = r;
                    rows += e > w;
                }
                printf("%d x %d -> %d, %s, rows %s: %ld wrong words in %ld of %d rows, first %ld, hash %016llx\n", c.jobs, c.ns, c.nt, fp ? "doubles" : "integers", rev ? "last first" : "in order", e, rows, n, first, h);
                fflush(stdout), bad += e;
            }
    }
    printf("bad %ld\n", bad);
    return bad != 0;
}
