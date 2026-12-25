// ksmid: the middle launch of a key switch (ks_mid.cuh, ks_mid_t.cuh) by itself: words of every form against ks_mid's, times, and
// ks_mid_t taken apart: its data movement alone, one ingredient at a time (AB: MT_*), up to every access of the full kernel.
// Then the column passes taken apart (colp.cuh).
//   ksmid [seconds a measurement, default 0.02]     under a minute; exit 1 on a wrong word
// Shapes: a rotation (sigma_5, P c0 on the Q rows) and a relinearization fused with a rescale (c1 in place) at the levels of a token
// with 23, 15, 13 (one digit's most) and 7 Q rows and 13 special rows; every row on a prime of its own, as in the library. The keys go round eight sets,
// more than the L2 of either card, as a token's do; digits, c0 and outputs stay where the launches before and after leave them.
// Build: SRC=ksmid.cu bench/build.sh
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include "../kernels/args.cuh"
#include "../kernels/arith.cuh"
#include "../kernels/tune.cuh"
#include "../kernels/ntt.cuh"
#include "../kernels/ks.cuh"
#include "../kernels/ks_mid.cuh"
#include "colp.cuh"
using namespace pc;
using namespace ksmid;
using MM = Barrett64<W>;
typedef unsigned __int128 u128;
#define CK(x)                                                                 \
    do {                                                                      \
        cudaError_t e_ = (x);                                                 \
        if (e_ != cudaSuccess) {                                              \
            printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(2);                                                          \
        }                                                                     \
    } while (0)
static uint64_t powm(uint64_t b, uint64_t e, uint64_t p) {
    uint64_t r = 1;
    for (b %= p; e; e >>= 1, b = b * b % p)
        if (e & 1) r = r * b % p;
    return r;
}
static bool prime(uint64_t p) {
    for (uint64_t a : {2, 3, 5, 7, 11, 13}) {
        if (p % a == 0) return p == a;
        uint64_t d = p - 1;
        int s = 0;
        while (!(d & 1)) d >>= 1, ++s;
        uint64_t x = powm(a, d, p);
        if (x == 1 || x == p - 1) continue;
        bool ok = false;
        for (int i = 1; i < s && !ok; ++i) ok = (x = x * x % p) == p - 1;
        if (!ok) return false;
    }
    return true;
}
static W shp(uint64_t w, uint64_t p) { return (W)((w << 32) / p); }
template <class T>
static T* dev(size_t n) {
    void* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return (T*)p;
}
template <class T>
static T* up(const std::vector<T>& v) {
    T* d = dev<T>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
__global__ void fill_k(W* o, const PrimeConst* pr, int nmod, uint32_t seed) {
    const size_t i = (size_t)blockIdx.y * N + blockIdx.x * 256 + threadIdx.x;
    uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull + seed * 0xD1342543DE82EF95ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    o[i] = (W)((z ^ (z >> 31)) % pr[blockIdx.y % nmod].p);
}
static cudaStream_t st;
static double sec = 0.02;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void sync() { CK(cudaStreamSynchronize(st)); }
// Times are the card's own: the launches queue behind a kernel that waits for a flag, so that a host which issues slower than the card
// runs does not count (a launch costs the host about 3 us: back to back, no kernel shorter than that shows its own time), between two
// events. The waiting kernel gives up after some 10^9 cycles
__global__ void gate_k(const volatile int* flag) {
    const long long t = clock64();
    while (!*flag && clock64() - t < 1000000000ll) {}
}
static volatile int* flag;  // pinned
static cudaEvent_t ev[2];
static double queued(const std::function<void()>& f, int n) {
    *flag = 0;
    gate_k<<<1, 1, 0, st>>>(flag);
    CK(cudaEventRecord(ev[0], st));
    for (int i = 0; i < n; ++i) f();
    CK(cudaEventRecord(ev[1], st));
    *flag = 1;
    sync();
    float ms;
    CK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
    return 1e3 * ms / n;
}
static double usec(const std::function<void()>& f) {
    const double one = queued(f, 8);
    const int n = std::max(16, std::min(128, (int)(sec / 3 * 1e6 / one)));  // the stream's queue holds 1024
    return std::min(queued(f, n), std::min(queued(f, n), queued(f, n)));
}
static double host_paced(const std::function<void()>& f, int n) {
    sync();
    const double t = now();
    for (int i = 0; i < n; ++i) f();
    sync();
    return (now() - t) / n * 1e6;
}
typedef void (*K)(NttArgs, KsArgs, int, int, int, const W*);
struct Arm {
    std::string n;
    K k[2];  // one digit, two
    int rows;
    int kind;  // 0 a whole kernel, 1 a whole kernel of bulk copies, 2 data only, 3 not ks_mid's words
};
int main(int argc, char** argv) {
    if (argc > 1) sec = atof(argv[1]);
    const double t00 = now();
    cudaDeviceProp dp;
    CK(cudaGetDeviceProperties(&dp, 0));
    CK(cudaStreamCreate(&st));
    CK(cudaMallocHost((void**)&flag, 64));
    CK(cudaEventCreate(&ev[0]));
    CK(cudaEventCreate(&ev[1]));
    printf("%s: sm_%d, %d SMs\n", dp.name, card_arch(), dp.multiProcessorCount);
    constexpr int NQM = 23, NP = 13, ROWS = NQM + NP, SETS = 8;
    std::vector<uint64_t> P;
    for (uint64_t p = (1ull << 28) - (1ull << 28) % (2 * N) + 1; (int)P.size() < ROWS; p -= 2 * N)
        if (p < (1ull << 28) && prime(p)) P.push_back(p);
    std::vector<PrimeConst> pc(ROWS);
    std::vector<W> fw((size_t)ROWS * N), fws(fw.size()), iw(fw.size()), iws(fw.size()), pm(ROWS), pms(ROWS), ktv(2);
    for (int r = 0; r < ROWS; ++r) {
        const uint64_t p = P[r];
        PrimeConst& c = pc[r];
        memset(&c, 0, sizeof c);
        c.p = p, c.mu_lo = (uint64_t)(((u128)1 << 64) / p), c.word_bits = 32;
        while (p >> c.bits) ++c.bits;
        c.neal_mu = (uint64_t)(((u128)1 << (2 * c.bits + 1)) / p);
        const uint64_t R = (1ull << 32) % p;
        c.split = R | ((R << 32) / p) << 32;
        uint64_t psi = 0;
        for (uint64_t g = 2; !psi; ++g) {
            const uint64_t x = powm(g, (p - 1) / (2 * N), p);
            if (powm(x, N, p) == p - 1) psi = x;
        }
        const uint64_t ipsi = powm(psi, p - 2, p);
        uint64_t a = 1, b = 1;
        for (int k = 0; k < N; ++k, a = a * psi % p, b = b * ipsi % p) {
            uint32_t e = 0;
            for (int i = 0; i < 16; ++i) e |= ((k >> i) & 1) << (15 - i);
            const size_t i = (size_t)r * N + e;
            fw[i] = (W)a, fws[i] = shp(a, p), iw[i] = (W)b, iws[i] = shp(b, p);
        }
        pm[r] = (W)(123456789 % p), pms[r] = shp(pm[r], p);
    }
    PrimeConst* const pr = up(pc);
    const W *dfw = up(fw), *dfws = up(fws), *diw = up(iw), *diws = up(iws), *dpm = up(pm), *dpms = up(pms), *dkt = up(std::vector<W>{12345, 678910});
    auto fill = [&](size_t rows, uint32_t seed) {
        W* const o = dev<W>(rows * N);
        fill_k<<<dim3(N / 256, (unsigned)rows), 256, 0, st>>>(o, pr, ROWS, seed);
        CK(cudaGetLastError());
        return o;
    };
    W *c1 = fill(ROWS, 1), *c0 = fill(2 * ROWS, 2), *mu = fill(2 * ROWS, 3), *keys = fill((size_t)SETS * 4 * ROWS, 4), *out = dev<W>((size_t)2 * ROWS * N);
    std::vector<uint64_t> kv[2];  // tables of one pointer
    for (int s = 0; s < SETS; ++s)
        for (int h = 0; h < 2; ++h) kv[h].push_back((uint64_t)(keys + (size_t)(4 * s + 2 * h) * ROWS * N));
    const uint64_t *dkb = up(kv[0]), *dka = up(kv[1]);
    const uint32_t* dk = up(std::vector<uint32_t>{5, 1});

    std::vector<Arm> arms;
#define T2(TW, B, AB) {ks_mid_t<MM, 2, 1, TW, B, AB>, ks_mid_t<MM, 2, 2, TW, B, AB>}
#define TT(NAME, TW, B, AB, KIND) arms.push_back({NAME, T2(TW, B, AB), ROWS_Q, KIND})
    arms.push_back({"mid6 (ks_mid, 80 registers)", {ks_mid<MM, 2, true, 6>, ks_mid<MM, 2, false, 6>}, ROWS_D, 0});
    arms.push_back({"mid (ks_mid, 64 registers)", {ks_mid<MM, 2, true, 8>, ks_mid<MM, 2, false, 8>}, ROWS_D, 0});
    arms.push_back({"midb (bulk copies)", {ks_mid_bulk<MM, 2, 6, false>, ks_mid_bulk<MM, 2, 6, false>}, ROWS_D, 1});
    TT("t1: 4-byte accesses, one table", 1, false, 0, 0);
    TT("t2: 4-byte accesses, U V factors", 2, false, 0, 0);
    TT("t3: as t1, both key halves at once", 1, true, 0, 0);
    TT("t, both tables (ws read)", 0, false, 0, 0);
    TT("t1 with keys, c0, c1, Q rows out in 16-byte accesses", 1, false, MT_WIDE, 0);
    TT("t, both tables and 16-byte accesses", 0, false, MT_WIDE, 0);
    TT("t2 with 16-byte accesses", 2, false, MT_WIDE, 0);
    constexpr int D = MT_DATA;
    TT("data 1: digits, c0 in, two parts out, all transposes", 1, false, D | MT_NOTW1 | MT_NOTW2 | MT_NOKEY, 2);
    TT("data 2: + the keys, one half after the other", 1, false, D | MT_NOTW1 | MT_NOTW2, 2);
    TT("data 2b: + the keys, both halves at once", 1, true, D | MT_NOTW1 | MT_NOTW2, 2);
    TT("data 2w: as 2, 16-byte accesses", 1, false, D | MT_NOTW1 | MT_NOTW2 | MT_WIDE, 2);
    TT("data 3: 2 + twiddles of stages 9-12", 1, false, D | MT_NOTW2, 2);
    TT("data 4: + twiddles of stages 13-16, w = all of t1's data", 1, false, D, 2);
    TT("data 5: + ws", 0, false, D | MT_WS, 2);
    TT("data 5w: as 5, 16-byte accesses", 0, false, D | MT_WS | MT_WIDE, 2);
    TT("data 4u: 3 + U V factors = all of t2's data", 2, false, D, 2);
    for (Arm& a : arms) {
        cudaFuncAttributes f[2];
        int nb[2];
        for (int i = 0; i < 2; ++i) {
            CK(cudaFuncGetAttributes(&f[i], (const void*)a.k[i]));
            if (a.kind == 1) CK(cudaFuncSetAttribute((const void*)a.k[i], cudaFuncAttributeMaxDynamicSharedMemorySize, (int)slab::card().most - 8192));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb[i], (const void*)a.k[i], 128, a.kind == 1 ? BulkMem::bytes(i + 1, 1) : 0));
        }
        printf("ksmid kernel %-58s one digit %3d regs %6zu B shared %2d blocks | two %3d regs %6zu B %2d blocks of %d rows an SM, %zu B local\n", a.n.c_str(), f[0].numRegs, f[0].sharedSizeBytes,
               nb[0], f[1].numRegs, f[1].sharedSizeBytes, nb[1], a.rows, f[1].localSizeBytes);
    }
    int bad = 0;
    std::vector<W> ref, got((size_t)2 * ROWS * N);
    for (int fused : {0, 1})
        for (int nq : {23, 15, 13, 7}) {
            const int nd = nq > 13 ? 2 : 1, nr = nq + NP, tops = fused ? nq - 1 : 0;
            std::vector<uint32_t> rows;
            std::vector<int32_t> dof(ROWS, -1);
            for (int r = 0; r < nq; ++r) rows.push_back(r), dof[r] = r / 13;
            for (int r = 0; r < NP; ++r) rows.push_back(NQM + r);
            const uint32_t* drows = up(rows);
            const int32_t* ddof = up(dof);
            KsArgs a{};
            a.c1 = c1, a.c0 = c0, a.modup = mu, a.out0 = out, a.out1 = out + (size_t)ROWS * N, a.autok = dk + fused, a.rows = drows, a.digit_of = ddof, a.pmod = dpm, a.pmods = dpms, a.pr = pr;
            a.mu_digit_stride = a.key_digit_stride = (size_t)ROWS * N, a.K = a.R = 1, a.ndig = nd, a.c0_mode = fused ? 0 : 1, a.nq = NQM, a.nrows = nr;
            // rows nq..22 are absent: ks_mid takes A.nq for "is it a Q row" and as the key's first special row, both hold
            NttArgs f{};
            f.fw = dfw, f.fws = dfws, f.iw = diw, f.iws = diws, f.pr = pr, f.lazy = 2;
            const double rd = nd + (fused ? 0.0 : 1.0 * nq / nr) + 2 * nd, mb = (rd + 2) * nr * N * 4;
            double base = 0;
            for (size_t i = 0; i < arms.size(); ++i) {
                const Arm& A = arms[i];
                if ((A.kind == 1 && card_arch() < 90) || (A.kind == 2 && nq == 13)) continue;
                int s = 0;
                auto go = [&] {
                    a.kb = (const void* const*)(dkb + s), a.ka = (const void* const*)(dka + s), s = (s + 1) % SETS;
                    const dim3 g(256 / A.rows, nr);
                    if (A.kind == 1) launch_split(A.k[nd - 1], g, 128, BulkMem::bytes(nd, fused ? 2 : 1), st, f, a, 0, 1, tops, dkt);
                    else launch_pdl_t(A.k[nd - 1], g, 128, st, f, a, 0, 1, tops, dkt);
                };
                long wrong = 0;
                CK(cudaMemsetAsync(out, 0, got.size() * 4, st));
                go();
                CK(cudaGetLastError());
                if (A.kind < 2) {
                    CK(cudaMemcpyAsync(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost, st));
                    sync();
                    for (size_t j = 0; j < got.size(); ++j) got[j] %= (W)P[j / N % ROWS];  // the special rows leave lazy
                    if (!i) ref = got;
                    for (size_t j = 0; j < got.size(); ++j) wrong += got[j] != ref[j];
                    bad += wrong != 0;
                }
                const double t = usec(go);
                if (!i) base = t;
                printf("ksmid %-6s %2d Q rows %-58s %7.2f us  x%.3f  %5.2f TB/s of words%s\n", fused ? "fused" : "rotate", nq, A.n.c_str(), t, base / t, mb / t / 1e6,
                       A.kind == 2 ? "" : wrong ? "  WRONG WORDS" : "  same words");
            }
            fflush(stdout);
        }
    // ---- the column passes around it, by part: the launches of a key switch in which the B200 loses to the RTX (colp.cuh)
    {
        using namespace ntt;
        std::vector<int32_t> rp(ROWS);
        std::vector<uint32_t> ro(ROWS);
        std::vector<W> ni(ROWS), nis(ROWS);
        for (int i = 0; i < ROWS; ++i) rp[i] = i, ro[i] = i, ni[i] = (W)powm(N, P[i] - 2, P[i]), nis[i] = shp(ni[i], P[i]);
        NttArgs f = cp_args(out, up(ro), up(rp), dfw, dfws, diw, diws, up(ni), up(nis), pr, ROWS);
        struct CK_ {
            const char* n;
            void (*k[2])(NttArgs);  // forward, inverse
            int cw;
            int kind;  // 0 the whole pass, 1 parts, 2 needs a card with full-rate doubles
        };
#define CP(F, CB) {colp<false, F, CB>, colp<true, F, CB>}
        const std::vector<CK_> cs = {{"the library's pass", {ntt_fwd_cols_d<2>, ntt_inv_cols_d<2>}, 16, 0},
                                     {"all parts", CP(CP_ALL, 16), 16, 0},
                                     {"launch: no word, no transpose, no arithmetic", CP(0, 16), 16, 1},
                                     {"reads", CP(CP_LD, 16), 16, 1},
                                     {"stores", CP(CP_ST, 16), 16, 1},
                                     {"reads, stores", CP(CP_LD | CP_ST, 16), 16, 1},
                                     {"reads, stores, transpose", CP(CP_LD | CP_ST | CP_TR, 16), 16, 1},
                                     {"reads, stores, transpose, twiddles = all data", CP(CP_LD | CP_ST | CP_TR | CP_TW, 16), 16, 1},
                                     {"transpose", CP(CP_TR, 16), 16, 1},
                                     {"arithmetic", CP(CP_AR, 16), 16, 1},
                                     {"arithmetic, transpose, twiddles; no word read or stored", CP(CP_AR | CP_TR | CP_TW, 16), 16, 1},
                                     {"all parts but the stores", CP(CP_ALL & ~CP_ST, 16), 16, 1},
                                     {"all parts but the reads", CP(CP_ALL & ~CP_LD, 16), 16, 1},
                                     {"all parts, 4 columns a block", CP(CP_ALL, 4), 4, 0},
                                     {"all parts, 8 columns a block", CP(CP_ALL, 8), 8, 0},
                                     {"all parts, 32 columns a block", CP(CP_ALL, 32), 32, 0},
                                     {"the library's inverse pass in doubles", {nullptr, ntt_inv_cols_fp<2, 16>}, 16, 2}};
        for (int inv : {0, 1})
            for (const CK_& c : cs) {
                if (!c.k[inv]) continue;
                cudaFuncAttributes a;
                int nb = 0;
                CK(cudaFuncGetAttributes(&a, (const void*)c.k[inv]));
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.k[inv], 16 * c.cw, 0));
                printf("ksmid column kernel %s %-56s %3d regs %6zu B shared %2d blocks of %d columns an SM\n", inv ? "inverse" : "forward", c.n, a.numRegs, a.sharedSizeBytes, nb, c.cw);
            }
        f.nrows = 1;
        const auto one = [&] { launch_pdl_t(colp<false, 0, 16>, dim3(1, 1), 256, st, f); };
        const double hp = host_paced(one, 400), qd = usec(one);
        printf("ksmid launch of one block that does nothing, one after the other: %.2f us at the host's pace, %.2f us queued on the card\n", hp, qd);
        std::vector<W> want;
        got.resize((size_t)ROWS * N);
        for (int m : {7, 13, 15, 23})
            for (int inv : {0, 1})
                for (const CK_& c : cs) {
                    if (!c.k[inv] || (c.kind == 2 && !fp64_full())) continue;
                    f.nrows = m;
                    auto go = [&] { launch_pdl_t(c.k[inv], dim3(256 / c.cw, m), 16 * c.cw, st, f); };
                    long wrong = 0;
                    CK(cudaMemcpyAsync(out, c1, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st));
                    go();
                    CK(cudaGetLastError());
                    if (c.kind != 1) {
                        CK(cudaMemcpyAsync(got.data(), out, (size_t)m * N * 4, cudaMemcpyDeviceToHost, st));
                        sync();
                        for (size_t j = 0; j < (size_t)m * N; ++j) got[j] %= (W)P[j / N];
                        if (&c == &cs[0]) want = got;
                        for (size_t j = 0; j < (size_t)m * N; ++j) wrong += got[j] != want[j];
                        bad += wrong != 0;
                    }
                    const double t = usec(go);
                    printf("ksmid columns %s %2d rows %-56s %6.2f us  %6.1f ns a limb%s\n", inv ? "inverse" : "forward", m, c.n, t, t * 1e3 / m, c.kind == 1 ? "" : wrong ? "  WRONG WORDS" : "  same words");
                    fflush(stdout);
                }
        sync();
    }
    printf("ksmid: %d with wrong words, %.0f s\n", bad, now() - t00);
    return bad != 0;
}
