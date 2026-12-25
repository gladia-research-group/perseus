// A conversion job's constants as the one-wave kernels keep them in shared memory (bconv_line.cuh, PC_TUNE_BCONV_TAB), made
// once on the host: a block copies them instead of working them out behind four dependent loads and two divisions.
// uint4 entries: [16] of each source: row, pre, floor(pre 2^32 / b) (0: prescaled), b; [8] floor(2^59 / b_i), 64-bit, of the
// exact jobs; [nt4] of each target: p, floor(2^48 / p), row, -p; [nt4 / 4][64] the constants' bytes (bconv_tc.cuh `frag`);
// nt4 = the targets rounded up to a multiple of 4. For bconv_quick.cuh behind them: [32] the bytes of floor(2^(8a + s + 8) / b_i)
// as the product for an exact job's u reads them, s in the last of the 8 entries before (exact jobs have at most 15 sources),
// s + 8 the largest up to 35 that keeps them below 2^32; [nt4] 2^16 / p in doubles (tab_fr). Rows are the pool's own: the job's offsets are added when read.
// The table's place, in uint4 from the pool's start, is BconvJob::split >> 1 (bit 0 stays the flag; 0: no table).
#pragma once
#include <cstdint>
#include <cstring>

namespace pc {
namespace bconv {
constexpr int TAB_RC = 16, TAB_SK = 24;  // uint4 entries before each part
constexpr int tab_u(int nt4) { return TAB_SK + 17 * nt4; }  // the parts of bconv_quick.cuh
constexpr int tab_fr(int nt4) { return tab_u(nt4) + 32; }
constexpr int TAB_SHIFT = 4 * TAB_RC + 30;  // the word that holds s
constexpr long table_words(int nt) { return 4l * (tab_fr((nt + 3) & ~3) + ((nt + 3) & ~3)); }
// P: the job's pool words (args.cuh BconvArgs) of u32 words, primes by id; a job as BconvArgs::pad & 1 asks
inline void make_table(const uint32_t* P, int ns, int nt, bool exact, bool prescaled, const uint64_t* primes, uint32_t* out) {
    for (long i = 0; i < table_words(nt); ++i) out[i] = 0;
    const uint32_t *trow = P + 3 * ns, *tprime = trow + nt, *M = tprime + nt;
    uint64_t b[16];
    for (int i = 0; i < ns; ++i) {
        b[i] = primes[P[ns + i]];
        const uint64_t f = P[2 * ns + i];
        uint32_t* const q = out + 4 * i;
        q[0] = P[i], q[1] = (uint32_t)f, q[2] = prescaled ? 0u : (uint32_t)((f << 32) / b[i]), q[3] = (uint32_t)b[i];
        if (exact) {
            const uint64_t c = (1ull << 59) / b[i];
            out[4 * TAB_RC + 2 * i] = (uint32_t)c, out[4 * TAB_RC + 2 * i + 1] = (uint32_t)(c >> 32);
        }
    }
    const int nt4 = (nt + 3) & ~3;
    if (exact) {
        uint64_t least = b[0];
        for (int i = 1; i < ns; ++i) least = b[i] < least ? b[i] : least;
        int K = 8;
        while (K < 35 && least >> (K - 7)) ++K;  // 2^(K - 8) <= least
        out[TAB_SHIFT] = (uint32_t)(K - 8);
        uint32_t* const uf = out + 4 * tab_u(nt4);
        for (int i = 0; i < ns; ++i)
            for (int a = 0; a < 4; ++a) {
                const uint64_t w = (1ull << (8 * a + K)) / b[i];
                for (int e = 0; e < 8; ++e)  // b's rows 4 to 7 repeat 0 to 3: every pair of lanes gets the sum
                    uf[(4 * e + (i & 3)) * 4 + (i >> 3) * 2 + ((i >> 2) & 1)] |= (uint32_t)((w >> (8 * (e & 3))) & 255) << (8 * a);
            }
    }
    for (int k = 0; k < nt; ++k) {
        const uint64_t p = primes[tprime[k]], m = p >> 4 ? (uint64_t)(((unsigned __int128)1 << 68) / p) : 0;  // u32 primes: m < 2^53 from 2^15 on
        const double f[2] = {(double)m / 4503599627370496.0, 6755399441055744.0 - (double)m};
        memcpy(out + 4 * (tab_fr(nt4) + k), f, 16);
    }
    uint32_t* const sk = out + 4 * TAB_SK;
    uint32_t* const fr = sk + 4 * ((nt + 3) & ~3);
    for (int k = 0; k < nt; ++k) {
        const uint64_t p = primes[tprime[k]];
        sk[4 * k] = (uint32_t)p, sk[4 * k + 1] = (uint32_t)((1ull << 48) / p), sk[4 * k + 2] = trow[k], sk[4 * k + 3] = 0u - (uint32_t)p;
        uint64_t B = 1 % p;
        for (int i = 0; i < ns; ++i) B = B * (b[i] % p) % p;
        for (int i = 0; i < ns + (exact ? 1 : 0); ++i) {
            uint64_t w = i < ns ? M[i * nt + k] : p - B;
            for (int a = 0; a < 4; ++a, w = (w << 8) % p)
                for (int e = 0; e < 4; ++e)
                    fr[((k >> 2) * 32 + 4 * (2 * (k & 3) + (e & 1)) + (i & 3)) * 8 + (i >> 3) * 4 + (e >> 1) * 2 + ((i >> 2) & 1)] |=
                        (uint32_t)((w >> (8 * e)) & 255) << (8 * a);
        }
    }
}
}  // namespace bconv
}  // namespace pc
