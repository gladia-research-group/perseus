// kbench: every launch choice of tune.cuh on the current card, on synthetic data (no keys, no model): per kernel shape the
// time per call of each choice and whether its output words equal the default's. Ends with the PC_TUNE_* settings that won.
//   kbench [seconds per measurement, default 0.02] [substrings of the cases to run, | between] [settings to run beside each
//   case's first, exact names, | between]
// KBENCH_REPEAT=n: also n checked calls a setting without a host wait between them, every word compared on the card with the first
// setting's: calls with a wrong word, how many words and how many of them another residue, the first one's row and column.
// KBENCH_ROW_IDS=128: the row map as it was until 23 December (shapes.h), to see its wrong words again.
// Build: bench/build.sh. The launches go through the library's own launchers with tune() rewritten between runs, so a
// setting reported here is the one the variables select in the library.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#ifndef PC_FP_ANYWHERE
#define PC_FP_ANYWHERE  // build.sh sets it for every file
#endif
#include "../kernels/args.cuh"
#include "../kernels/arith.cuh"
#include "../kernels/tune.cuh"
#include "../kernels/ntt.cuh"
#include "../kernels/bconv.cuh"
#include "../kernels/ks.cuh"
#include "../kernels/cts.cuh"
#include "../kernels/coeffrows.cuh"
#include "../kernels/coeffmany.cuh"
#include "../kernels/ntt_conv.cuh"
#include "../kernels/ks_mid.cuh"
#include "../kernels/fpred.cuh"
#include "../kernels/pcmmfast.cuh"
#include "../kernels/ccmmfast.cuh"
#include "shapes.h"
static_assert(row_ids_fit());
#include "bfly.cuh"
#include "mem.cuh"
#include "ring.cuh"
#include "abl.cuh"
#include "ow.cuh"

using namespace pc;
using W = uint32_t;
using MM = Barrett64<W>;
typedef unsigned __int128 u128;
#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                  \
            exit(2);                                                                           \
        }                                                                                      \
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
static uint32_t brev16(uint32_t k) {
    uint32_t r = 0;
    for (int i = 0; i < 16; ++i) r |= ((k >> i) & 1) << (15 - i);
    return r;
}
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

constexpr int ROWS = 128;  // prime ids
static std::vector<uint64_t> P;
static PrimeConst* pr;

// row y of a random polynomial set: words below the prime of row y mod nmod
__global__ void fill_k(W* o, const PrimeConst* pr, int nmod, uint32_t seed) {
    const size_t i = (size_t)blockIdx.y * N + blockIdx.x * 256 + threadIdx.x;
    uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull + seed * 0xD1342543DE82EF95ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    o[i] = (W)((z ^ (z >> 31)) % pr[blockIdx.y % nmod].p);
}
static void fill(W* o, size_t rows, int nmod, uint32_t seed, cudaStream_t s) {
    for (size_t r = 0; r < rows;) {  // whole prime cycles per launch
        const size_t m = std::min(rows - r, (size_t)(60000 / nmod * nmod));
        fill_k<<<dim3(N / 256, (unsigned)m), 256, 0, s>>>(o + r * N, pr, nmod, seed + (uint32_t)(r / nmod));
        r += m;
    }
    CK(cudaGetLastError());
}
// rows of 28-bit values, `rw` words per row (a guard word at the end)
__global__ void pack_k(uint32_t* o, const W* in, int bits, int rw) {
    const int w = blockIdx.x * 256 + threadIdx.x;
    if (w >= rw) return;
    uint32_t v = 0;
    for (int k = max(0, w * 32 / bits - 1); k < N && (long)k * bits < (long)(w + 1) * 32; ++k) {
        const long at = (long)k * bits - (long)w * 32;
        const uint64_t x = in[(size_t)blockIdx.y * N + k];
        if (at >= 0) v |= (uint32_t)(x << at);
        else if (at > -bits) v |= (uint32_t)(x >> -at);
    }
    o[(size_t)blockIdx.y * rw + w] = v;
}
// an order-sensitive digest of n words: two 64-bit sums of mixed words
__global__ void digest_k(const W* a, size_t n, unsigned long long* out) {
    unsigned long long s0 = 0, s1 = 0;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
        uint64_t z = ((uint64_t)i << 32 | a[i]) * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 29)) * 0xBF58476D1CE4E5B9ull;
        s0 += z ^ (z >> 32);
        s1 += (z ^ (z >> 31)) * 0x94D049BB133111EBull;
    }
    atomicAdd(out, s0);
    atomicAdd(out + 1, s1);
}
// what the card gives: bytes read with 16-byte loads, 32 x 32 -> 64 multiply-adds on registers
__global__ void __launch_bounds__(128) peak_read(const uint4* a, size_t n, W* sink) {
    uint32_t v = 0;
    const size_t step = (size_t)gridDim.x * 128;
    for (size_t i = (size_t)blockIdx.x * 128 + threadIdx.x; i + 3 * step < n; i += 4 * step) {
        const uint4 p = __ldg(a + i), q = __ldg(a + i + step), r = __ldg(a + i + 2 * step), t = __ldg(a + i + 3 * step);
        v ^= p.x ^ p.y ^ p.z ^ p.w ^ q.x ^ q.y ^ q.z ^ q.w ^ r.x ^ r.y ^ r.z ^ r.w ^ t.x ^ t.y ^ t.z ^ t.w;
    }
    if (v == 0x12345678u) sink[0] = v;
}
__global__ void __launch_bounds__(256) peak_mad(W seed, W* sink) {
    uint64_t s[8];
    uint32_t x = seed + threadIdx.x + blockIdx.x * 977u;
#pragma unroll
    for (int k = 0; k < 8; ++k) s[k] = x + k;
    for (int i = 0; i < 512; ++i)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int k = 0; k < 8; ++k) s[k] = (uint64_t)(uint32_t)s[k] * (uint32_t)(s[k] >> 32 | 1u) + s[k];
    uint64_t v = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) v ^= s[k];
    if (v == 0x123456789ull) sink[0] = (W)v;
}

__global__ void __launch_bounds__(256) peak_fma64(double seed, W* sink) {
    double s[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) s[k] = seed * (threadIdx.x + 1) + k;
    for (int i = 0; i < 512; ++i)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int k = 0; k < 8; ++k) s[k] = __fma_rn(s[k], seed, 1.25);
    double v = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) v += s[k];
    if (v == 0.123) sink[0] = 1;
}

// `rounds` times: 16 words a thread into (WHAT = 1) or out of (2) the next block's shared memory, or nothing (0), and the cluster barrier
template <int WHAT>
__global__ void __launch_bounds__(512) peak_cluster(int rounds, W* sink) {
    W* const m = (W*)ntt::cluster_sm;
    const uint32_t t = threadIdx.x, to = ntt::cluster_addr(m + t, (blockIdx.x + 1) % 8);
    for (int u = 0; u < 16; ++u) m[t + 512 * u] = t + u;
    W v = 0;
    ntt::cluster_sync();
    for (int r = 0; r < rounds; ++r) {
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            if (WHAT == 1) ntt::cluster_store(to + 2048 * u, t + r);
            if (WHAT == 2) {
#if __CUDA_ARCH__ >= 900
                W w;
                asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(w) : "r"(to + 2048 * u) : "memory");
                v += w;
#endif
            }
        }
        ntt::cluster_sync();
    }
    if (v == 1 && m[t] == 0x12345678u) sink[0] = v;
}

// one kind of instruction on eight register chains: 0 = low product + add, 1 = high product + add, 2 = low products next to
// 64-bit float multiply-adds, one each, on chains that do not meet
template <int OP>
__global__ void __launch_bounds__(256) peak_op(W seed, double d, W* sink) {
    W s[8];
    double f[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) s[k] = seed + threadIdx.x * (2 * k + 1), f[k] = d * (threadIdx.x + 1) + k;
    const W m = seed | 1u;
    for (int i = 0; i < 512; ++i)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (OP == 1) s[k] = (W)(((uint64_t)s[k] * m + 0x80000000ull) >> 32);
                else s[k] = s[k] * m + seed;
                if (OP == 2) f[k] = __fma_rn(f[k], d, 1.25);
            }
    W v = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) v ^= s[k] ^ (OP == 2 ? (W)__double2loint(f[k]) : 0u);
    if (v == 0x12345678u) sink[0] = v;
}
// forward butterflies in registers, eight at once, their twiddles at hand: 0 = the lazy one of the passes (ct_lz), 1 = the
// centred one, quotient in integers, 2 = quotient in doubles (ntt_fp.cuh)
template <int OP>
__global__ void __launch_bounds__(256) peak_butterfly(const PrimeConst* pr, uint2 t, W* sink) {
    W a[8], b[8];
    const ntt::FpPrime P(pr[0]);
    const ntt::FpTw f = ntt::fp_tw(t.x, P);
    const W p2 = ntt::kp<W>(P.p, 2), p8 = ntt::kp<W>(P.p, 8);
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = threadIdx.x * (2 * k + 1), b[k] = threadIdx.x + k;
    for (int i = 0; i < 512; ++i)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                W &x = a[k], &y = b[(k + u) & 7];
                if (OP == 0) ntt::ct_lz<W, 2>(x, y, t.x, t.y, P.p, p2, p8, u + 1);
                else {
                    const W o = x;
                    x = OP == 1 ? ntt::int_mul(y, t, o, P) : ntt::fp_mul(y, f, o, P);
                    y = 2 * o - x;
                }
            }
    W v = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) v ^= a[k] + 3 * b[k];
    if (v == 0x12345678u) sink[0] = v;
}

// ---- "trace", "lat": the kernel before a transform in the token (a conversion, a key product) as a copy of its input rows,
// a plain launch that lets the next grid be placed at once, as bconv_tc_kernel does (trig 0, KBENCH_PROD_PLAIN=1: only at its
// end); and the floors of a small pass: a dependent launch that does nothing, one that only moves its words
__global__ void __launch_bounds__(256) tr_prod(uint4* o, const uint4* a, unsigned n4, int trig) {
    if (trig) pdl_trigger();
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (i < n4) o[i] = a[i];
}
__global__ void __launch_bounds__(256) lat_empty(W* sink) {
    pdl_trigger();
    pdl_wait();
    if (threadIdx.x == 999) sink[0] = 1;
}
// the column pass's reads and writes (16-column blocks, 16 words a thread 256 words apart), nothing else
__global__ void __launch_bounds__(256) lat_cols(W* base) {
    pdl_trigger();
    W* const a = base + (size_t)blockIdx.y * N + blockIdx.x * 16 + (threadIdx.x & 15) + (threadIdx.x >> 4) * 256;
    W x[16];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = a[4096 * j];
#pragma unroll
    for (int j = 0; j < 16; ++j) a[4096 * j] = x[j] + 1;
}
// the diet row pass's (a warp a 256-word row, 8 words a lane in two 16-byte loads)
__global__ void __launch_bounds__(128) lat_rows(W* base) {
    pdl_trigger();
    uint4* const a = (uint4*)(base + (size_t)blockIdx.y * N + (blockIdx.x * 4 + (threadIdx.x >> 5)) * 256 + 8 * (threadIdx.x & 31));
    pdl_wait();
    uint4 u = a[0], v = a[1];
    u.x += 1, v.x += 1;
    a[0] = u, a[1] = v;
}

// the same bytes as 2 KB runs in a scattered order (as a stage's keys), by bulk copies to shared memory, two sets of 10 in flight
__global__ void __launch_bounds__(128) peak_bulk(const uint4* a, uint32_t runs, W* sink) {  // runs: a power of two
    __shared__ __align__(16) char sm[64 + 2 * 10 * cts::CHUNK_BYTES];
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm), per = 10 * gridDim.x;
    if (threadIdx.x < 2) cts::mb_init(sb + 8 * threadIdx.x);
    __syncthreads();
    int k = 0;
    auto ask = [&](int i) {
        const uint32_t e = i & 1;
        cts::mb_expect(sb + 8 * e, 10 * cts::CHUNK_BYTES);
        for (uint32_t r = 0; r < 10; ++r)
            cts::bulk_get(sb + 64 + (e * 10 + r) * cts::CHUNK_BYTES, (const char*)a + (size_t)(((uint32_t)i * per + blockIdx.x * 10 + r) * 40503u & (runs - 1)) * cts::CHUNK_BYTES, sb + 8 * e);
    };
    const int n = runs / per;
    if (threadIdx.x == 0) ask(0), ask(1);
    for (; k < n; ++k) {
        cts::mb_wait(sb + 8 * (k & 1), (k >> 1) & 1);
        __syncthreads();
        if (threadIdx.x == 0 && k + 2 < n) ask(k + 2);
    }
    if (((const W*)(sm + 64))[threadIdx.x] == 0xFFFFFFFFu) sink[0] = 1;
}

static cudaStream_t st;
static double sec = 0.02;
static unsigned long long* dg;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void sync() { CK(cudaStreamSynchronize(st)); }

struct Region {
    const W* p;
    size_t n;
    const int32_t* prime = nullptr;  // the rows' prime ids, for KBENCH_REPEAT's residues
};
struct Diff {
    unsigned long long words, residues, first;
};
__global__ void diff_k(const W* a, const W* ref, size_t n, const int32_t* prime, const PrimeConst* pr, Diff* d) {
    unsigned long long w = 0, r = 0, f = ~0ull;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256)
        if (a[i] != ref[i]) {
            ++w;
            if (f == ~0ull) f = i;
            if (prime) r += a[i] % pr[prime[i / N]].p != ref[i] % pr[prime[i / N]].p;
        }
    if (w) atomicAdd(&d->words, w), atomicAdd(&d->residues, r), atomicMin(&d->first, f);
}
// microseconds per call: best of 3 batches of back-to-back launches (what a queue of the token's launches sees)
static double usec(const std::function<int()>& f) {
    sync();
    double t = now();
    for (int i = 0; i < 4; ++i)
        if (f()) printf("  launch refused\n"), exit(2);
    sync();
    const int n = std::max(4, std::min(512, (int)(sec / 3 / ((now() - t) / 4))));
    double best = 1e30;
    for (int b = 0; b < 3; ++b) {
        t = now();
        for (int i = 0; i < n; ++i) f();
        sync();
        best = std::min(best, (now() - t) / n);
    }
    return best * 1e6;
}
struct Pick {
    std::string set;
    Tune t;
};
static int bad = 0, checks = 0;
static double peak_gb = 0;
static const char* only_sets = nullptr;
static std::vector<std::pair<std::string, double>>* tr_sink = nullptr;  // "trace": each pick's time of the last case
static FILE* tsv = nullptr;  // KBENCH_TSV=file: one line per measurement appended (family, case, setting, us, times the case's first, words)
// does one of the |-separated entries of `list` satisfy f (no list: yes)
static bool any_of_list(const char* list, const std::function<bool(const std::string&)>& f) {
    if (!list || !*list) return true;
    const std::string l = list;
    for (size_t i = 0; i <= l.size();) {
        const size_t j = std::min(l.find('|', i), l.size());
        if (j > i && f(l.substr(i, j - i))) return true;
        i = j + 1;
    }
    return false;
}
static bool family(const char* only, const std::string& fam) {
    return any_of_list(only, [&](const std::string& e) { return e.compare(0, fam.size(), fam) == 0; });
}
struct Sum {
    double base = 0, own = 0;
};
static std::vector<std::pair<std::string, std::vector<std::pair<std::string, Sum>>>> table;  // family -> setting -> sums

// reset(): inputs that the call overwrites; out: the regions it writes; gb: bytes read and written per call
static void run_case(const char* fam, const std::string& name, double gb, const std::vector<Pick>& picks, const std::function<void()>& reset,
                     const std::function<int()>& call, const std::vector<Region>& out, const char* only) {
    if (!any_of_list(only, [&](const std::string& e) { return (std::string(fam) + " " + name).find(e) != std::string::npos; })) return;
    std::vector<std::pair<std::string, Sum>>* tf = nullptr;
    for (auto& f : table)
        if (f.first == fam) tf = &f.second;
    if (!tf) {
        table.push_back({fam, {}});
        tf = &table.back().second;
    }
    unsigned long long ref[2] = {0, 0};
    double base = 0;
    static const int repeat = getenv("KBENCH_REPEAT") ? max(atoi(getenv("KBENCH_REPEAT")), 0) : 0;
    std::vector<W*> keep;
    Diff* dd = repeat ? dev<Diff>((size_t)repeat * out.size()) : nullptr;
    for (size_t i = 0; i < picks.size(); ++i) {
        if (i && !any_of_list(only_sets, [&](const std::string& e) { return e == picks[i].set; })) continue;
        if (!fp64_full() && (picks[i].t.ntt_fp >= 2 || picks[i].t.bconv_fp >= 2 || picks[i].t.fp_red)) continue;
        tune() = picks[i].t;
        for (const Region& r : out) CK(cudaMemsetAsync((void*)r.p, 0, r.n * 4, st));
        reset();
        if (call()) {
            printf("%-6s %-26s %-28s refused\n", fam, name.c_str(), picks[i].set.c_str());
            ++bad;
            continue;
        }
        CK(cudaMemsetAsync(dg, 0, 16, st));
        for (const Region& r : out) digest_k<<<1024, 256, 0, st>>>(r.p, r.n, dg);
        unsigned long long h[2];
        CK(cudaMemcpyAsync(h, dg, 16, cudaMemcpyDeviceToHost, st));
        sync();
        CK(cudaGetLastError());
        long off = 0;
        if (repeat) {
            if (i == 0)
                for (const Region& r : out) {
                    keep.push_back(dev<W>(r.n));
                    CK(cudaMemcpyAsync(keep.back(), r.p, r.n * 4, cudaMemcpyDeviceToDevice, st));
                }
            std::vector<Diff> hd((size_t)repeat * out.size(), Diff{0, 0, ~0ull});
            CK(cudaMemcpy(dd, hd.data(), hd.size() * sizeof(Diff), cudaMemcpyHostToDevice));
            for (int k = 0; k < repeat; ++k) {
                for (const Region& r : out) CK(cudaMemsetAsync((void*)r.p, 0, r.n * 4, st));
                reset();
                if (call()) printf("  launch refused\n"), exit(2);
                for (size_t o = 0; o < out.size(); ++o) diff_k<<<1024, 256, 0, st>>>(out[o].p, keep[o], out[o].n, out[o].prime, pr, dd + k * out.size() + o);
            }
            sync();
            CK(cudaGetLastError());
            CK(cudaMemcpy(hd.data(), dd, hd.size() * sizeof(Diff), cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < hd.size(); ++k)
                if (hd[k].words && !off++)
                    printf("  WRONG in call %zu, region %zu: %llu words, %llu of them another residue%s, first at row %llu column %llu\n", k / out.size(), k % out.size(), hd[k].words,
                           hd[k].residues, out[k % out.size()].prime ? "" : " (not known here)", hd[k].first / N, hd[k].first % N);
            printf("  %ld of %d repeated calls wrong: %s %s\n", off, repeat, name.c_str(), picks[i].set.c_str());
        }
        const double t = usec(call);
        if (i == 0) base = t, ref[0] = h[0], ref[1] = h[1];
        const bool ok = h[0] == ref[0] && h[1] == ref[1] && !off;
        ++checks;
        bad += !ok;
        printf("%-6s %-26s %-28s %8.1f us  x%.3f  %5.0f GB/s (%2.0f %% of the read peak)  %s\n", fam, name.c_str(), picks[i].set.c_str(), t, base / t,
               gb * 1e6 / t, 100 * gb * 1e6 / t / peak_gb, ok ? "same words" : "DIFFERENT WORDS");
        if (tsv) fprintf(tsv, "%s\t%s\t%s\t%.2f\t%.4f\t%s\n", fam, name.c_str(), picks[i].set.c_str(), t, base / t, ok ? "same" : "DIFFER"), fflush(tsv);
        if (tr_sink) tr_sink->push_back({picks[i].set, ok ? t : 1e30});
        Sum* q = nullptr;
        for (auto& e : *tf)
            if (e.first == picks[i].set) q = &e.second;
        if (!q) tf->push_back({picks[i].set, {}}), q = &tf->back().second;
        q->base += 1, q->own += t / base;
        if (!ok) q->own += 1e9;
    }
    for (W* k : keep) cudaFree(k);
    if (dd) cudaFree(dd);
    fflush(stdout);
}

// ---- "mem" launchers: [operation][form][rows a block 1, 2, 4, 8]; columns [operation][form]; persistent [operation]
typedef void (*MemL)(const W*, const W*, W*, W*, int, cudaStream_t);
template <int OP, int F, int R>
static void mem_row_l(const W* a, const W* x, W* o, W* s, int m, cudaStream_t q) {
    mem::mrow<OP, F, R><<<dim3(256 / R, m), 32 * R, 0, q>>>(a, x, o, s);
}
template <int OP, int F>
static void mem_col_l(const W* a, const W* x, W* o, W* s, int m, cudaStream_t q) {
    mem::mcol<OP, F><<<dim3(256 / mem::ColF<F>::CB, m), 256, 0, q>>>(a, x, o, s);
}
static int mem_sms = 148;
template <int OP>
static constexpr int mem_per_smem() { return (mem::LDX<OP> ? 2 : 1) * mem::PS * 8192 + 8 * mem::PS; }
template <int OP>
static void mem_per_l(const W* a, const W* x, W* o, W* s, int m, cudaStream_t q) {
    const unsigned nch = (unsigned)m * 32;
    mem::mpers<OP><<<std::min(nch, 2u * mem_sms), 256, mem_per_smem<OP>(), q>>>(a, x, o, s, nch);
}
template <int OP, int F>
static std::array<MemL, 4> mem_rows_r() { return {mem_row_l<OP, F, 1>, mem_row_l<OP, F, 2>, mem_row_l<OP, F, 4>, mem_row_l<OP, F, 8>}; }
template <int OP>
static std::array<std::array<MemL, 4>, mem::NROWF> mem_rows_f() {
    return {mem_rows_r<OP, 0>(), mem_rows_r<OP, 1>(), mem_rows_r<OP, 2>(), mem_rows_r<OP, 3>(), mem_rows_r<OP, 4>(),
            mem_rows_r<OP, 5>(), mem_rows_r<OP, 6>(), mem_rows_r<OP, 7>(), mem_rows_r<OP, 8>(), mem_rows_r<OP, 9>()};
}
template <int OP>
static std::array<MemL, mem::NCOLF> mem_cols_f() { return {mem_col_l<OP, 0>, mem_col_l<OP, 1>, mem_col_l<OP, 2>, mem_col_l<OP, 3>}; }
template <int OP>
static void mem_chk(const W* a, const W* x, const W* o, unsigned n, unsigned long long* bad, cudaStream_t q) {
    mem::mchk<OP><<<1024, 256, 0, q>>>(a, x, o, n, bad);
}

int main(int argc, char** argv) {
    if (argc > 1) sec = atof(argv[1]);
    const char* only = argc > 2 ? argv[2] : nullptr;
    only_sets = argc > 3 ? argv[3] : nullptr;
    if (const char* f = getenv("KBENCH_TSV")) tsv = fopen(f, "a");
    const double t00 = now();
    cudaDeviceProp dp;
    CK(cudaGetDeviceProperties(&dp, 0));
    CK(cudaStreamCreate(&st));
    dg = dev<unsigned long long>(2);
    const Tune def = tune_of(card_arch());
    int khz = 0;
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    printf("%s: sm_%d, %d SMs, %.0f MHz\n", dp.name, card_arch(), dp.multiProcessorCount, khz / 1e3);

    // ---- primes below 2^28 (lazy 2, as the n32 chains), their constants and transform tables
    for (uint64_t p = (1ull << 28) - (1ull << 28) % (2 * N) + 1; (int)P.size() < ROWS; p -= 2 * N)
        if (p < (1ull << 28) && prime(p)) P.push_back(p);
    std::vector<PrimeConst> pc(ROWS);
    std::vector<W> fw((size_t)ROWS * N), fws(fw.size()), iw(fw.size()), iws(fw.size()), ninv(ROWS), ninvs(ROWS), pm(ROWS), pms(ROWS);
    for (int r = 0; r < ROWS; ++r) {
        const uint64_t p = P[r];
        PrimeConst& c = pc[r];
        memset(&c, 0, sizeof c);
        c.p = p;
        c.mu_lo = (uint64_t)(((u128)1 << 64) / p);
        while (p >> c.bits) ++c.bits;
        c.word_bits = 32;
        c.neal_mu = (uint64_t)(((u128)1 << (2 * c.bits + 1)) / p);
        const uint64_t R = (1ull << 32) % p;
        c.split = R | ((R << 32) / p) << 32;
        uint64_t psi = 0;
        for (uint64_t g = 2; !psi; ++g) {
            const uint64_t x = powm(g, (p - 1) / (2 * N), p);
            if (powm(x, N, p) == p - 1) psi = x;
        }
        const uint64_t ipsi = powm(psi, p - 2, p);
        std::vector<uint64_t> a(N), b(N);
        a[0] = b[0] = 1;
        for (int k = 1; k < N; ++k) a[k] = a[k - 1] * psi % p, b[k] = b[k - 1] * ipsi % p;
        for (int k = 0; k < N; ++k) {
            const uint32_t e = brev16(k);
            const size_t i = (size_t)r * N + k;
            fw[i] = (W)a[e], fws[i] = shp(a[e], p), iw[i] = (W)b[e], iws[i] = shp(b[e], p);
        }
        const uint64_t ni = powm(N, p - 2, p);
        ninv[r] = (W)ni, ninvs[r] = shp(ni, p), pm[r] = (W)(123456789 % p), pms[r] = shp(pm[r], p);
    }
    pr = up(pc);
    const W *dfw = up(fw), *dfws = up(fws), *diw = up(iw), *diws = up(iws), *dni = up(ninv), *dnis = up(ninvs), *dpm = up(pm), *dpms = up(pms);
    std::vector<uint32_t> idu(KB_ROW_IDS);
    std::vector<int32_t> idi(ROWS);
    const int wrap = getenv("KBENCH_ROW_IDS") ? max(atoi(getenv("KBENCH_ROW_IDS")), 1) : KB_ROW_IDS;
    for (int r = 0; r < KB_ROW_IDS; ++r) idu[r] = r % wrap;
    for (int r = 0; r < ROWS; ++r) idi[r] = r;
    const uint32_t* did = up(idu);
    const int32_t* dii = up(idi);

    // ---- calibration
    constexpr int NQ = 48, NP = 13, KR = NQ + NP + 3;  // key rows (prime ids 0..63), 4 digits, 15 keys
    constexpr int DG = 4, BABY = 16;
    const size_t kwords = (size_t)DG * KR * N;
    W* keyb = dev<W>(kwords * (BABY - 1));
    W* keya = dev<W>(kwords * (BABY - 1));
    fill(keyb, (size_t)DG * KR * (BABY - 1), KR, 11, st);
    fill(keya, (size_t)DG * KR * (BABY - 1), KR, 12, st);
    W* sink = dev<W>(4);
    {
        // first: the rate the FP64 paths stand on
        const unsigned gm = dp.multiProcessorCount * 32;
        const double tf = usec([&] {
            peak_fma64<<<gm, 256, 0, st>>>(0.5, sink);
            return 0;
        });
        printf("64-bit float multiply-adds %.2f T/s; FP64 paths %s\n", gm * 256.0 * 512 * 32 / tf / 1e6, fp64_full() ? "on" : "off: this card is not sm_100, their cases are skipped");
        const size_t n = kwords * (BABY - 1) / 4;
        const unsigned g = dp.multiProcessorCount * 16;
        const double t = usec([&] {
            peak_read<<<g, 128, 0, st>>>((const uint4*)keyb, n, sink);
            return 0;
        });
        peak_gb = n * 16 / t / 1e3;
        if (card_arch() >= 90) {
            uint32_t runs = 1;
            while ((size_t)runs * 2 * cts::CHUNK_BYTES <= n * 16) runs *= 2;
            const unsigned gb = dp.multiProcessorCount * (card_arch() == 120 ? 2 : 5);
            const double tb = usec([&] {
                peak_bulk<<<gb, 128, 0, st>>>((const uint4*)keyb, runs, sink);
                return 0;
            });
            printf("bulk read of scattered 2 KB runs %.0f GB/s\n", (double)(runs / (10 * gb)) * 10 * gb * cts::CHUNK_BYTES / tb / 1e3);
        }
        const double tm = usec([&] {
            peak_mad<<<gm, 256, 0, st>>>(7u, sink);
            return 0;
        });
        printf("read peak %.0f GB/s; 32 x 32 + 64 multiply-adds %.2f T/s\n", peak_gb, gm * 256.0 * 512 * 32 / tm / 1e6);
        auto rate = [&](auto f) { return gm * 256.0 * 512 * 32 / usec([&] { f(); return 0; }) / 1e6; };
        const double lo = rate([&] { peak_op<0><<<gm, 256, 0, st>>>(7u, 0.5, sink); }), hi = rate([&] { peak_op<1><<<gm, 256, 0, st>>>(7u, 0.5, sink); }),
                     mx = rate([&] { peak_op<2><<<gm, 256, 0, st>>>(7u, 0.5, sink); });
        printf("low products %.2f T/s, high products %.2f T/s; low products and 64-bit float multiply-adds together %.2f T/s of each\n", lo, hi, mx);
        const uint2 tw = make_uint2(fw[5], fws[5]);
        const double b0 = rate([&] { peak_butterfly<0><<<gm, 256, 0, st>>>(pr, tw, sink); }), b1 = rate([&] { peak_butterfly<1><<<gm, 256, 0, st>>>(pr, tw, sink); }),
                     b2 = rate([&] { peak_butterfly<2><<<gm, 256, 0, st>>>(pr, tw, sink); });
        int khz = 0;
        cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);
        const double ck = dp.multiProcessorCount * 128.0 * khz / 1e9;  // lanes issued per second at the listed clock, T/s
        printf("butterflies in registers, T/s (issue cycles each): lazy %.2f (%.1f), centred integer %.2f (%.1f), centred float quotient %.2f (%.1f)\n", b0, ck / b0, b1, ck / b1, b2, ck / b2);
    }

    auto with = [&](const char* n, std::function<void(Tune&)> f) {
        Pick p{n, def};
        f(p.t);
        return p;
    };
    const Pick d0 = with("default", [](Tune&) {});

    // ---- what a cluster's barrier and its stores into other blocks cost (ntt_cluster.cuh: 512 threads, 8 blocks a cluster)
    {
        constexpr int R = 64;
        cudaLaunchAttribute at[2];
        for (int n : {1, max(ntt::cluster_room(ntt::ntt_fwd_cluster<2, 3, 8>, 8), 1)}) {
            const cudaLaunchConfig_t cfg = ntt::cluster_config(8, n, st, at);
            CK(cudaFuncSetAttribute(peak_cluster<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cfg.dynamicSmemBytes));
            CK(cudaFuncSetAttribute(peak_cluster<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cfg.dynamicSmemBytes));
            CK(cudaFuncSetAttribute(peak_cluster<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cfg.dynamicSmemBytes));
            const double e = usec([&] { cudaLaunchKernelEx(&cfg, peak_cluster<0>, 0, sink); return 0; });
            const double a = usec([&] { cudaLaunchKernelEx(&cfg, peak_cluster<0>, R, sink); return 0; }), b = usec([&] { cudaLaunchKernelEx(&cfg, peak_cluster<1>, R, sink); return 0; }),
                         c = usec([&] { cudaLaunchKernelEx(&cfg, peak_cluster<2>, R, sink); return 0; });
            CK(cudaGetLastError());
            printf("%d clusters of 8 blocks: launch %.1f us, cluster barrier %.2f us, 32 KB a block stored into others + barrier %.2f us, read from others + barrier %.2f us\n", n, e, (a - e) / R, (b - e) / R, (c - e) / R);
        }
    }

    // ---- transforms
    {
        W* x = dev<W>((size_t)ROWS * N);
        W* x0 = dev<W>((size_t)ROWS * N);
        fill(x0, ROWS, ROWS, 1, st);
        const std::vector<Pick> v = {d0,
                                     with("PC_TUNE_COLS_W=8", [](Tune& t) { t.cols_w = 8; }),
                                     with("PC_TUNE_COLS8_MAX=20", [](Tune& t) { t.cols8_max = 20; }),
                                     with("PC_TUNE_COLS8_MAX=60", [](Tune& t) { t.cols8_max = 60; }),
                                     with("PC_TUNE_COLS8_INV=32", [](Tune& t) { t.cols8_inv = 32; }),
                                     with("PC_TUNE_ROWS_OCC=12", [](Tune& t) { t.rows_occ = 12; }),
                                     with("PC_TUNE_ROWS_OCC=14", [](Tune& t) { t.rows_occ = 14; }),
                                     with("PC_TUNE_ROWS16=2", [](Tune& t) { t.rows16 = 2; }),
                                     with("PC_TUNE_ROWS16=3", [](Tune& t) { t.rows16 = 3; }),
                                     with("PC_TUNE_ROWS16=4", [](Tune& t) { t.rows16 = 4; }),
                                     with("PC_TUNE_ROWS_BULK=1", [](Tune& t) { t.rows_bulk = 1; }),
                                     with("PC_TUNE_ROWS_BULK=2", [](Tune& t) { t.rows_bulk = 2; }),
                                     with("PC_TUNE_ROWS_BULK=3", [](Tune& t) { t.rows_bulk = 3; }),
                                     with("PC_TUNE_CARVE_DEP=58", [](Tune& t) { t.carve_dep = 58; }),
                                     with("ROWS16=3 CARVE_DEP=58", [](Tune& t) { t.rows16 = 3, t.carve_dep = 58; }),
                                     with("PC_TUNE_NTT_FP=2", [](Tune& t) { t.ntt_fp = 2; }),
                                     with("PC_TUNE_NTT_FP=3", [](Tune& t) { t.ntt_fp = 3; }),
                                     with("PC_TUNE_NTT_FP=4", [](Tune& t) { t.ntt_fp = 4; }),
                                     with("NTT_FP=2 rows only", [](Tune& t) { t.ntt_fp = 2, t.ntt_fp_at = 6; }),
                                     with("NTT_FP=3 rows only", [](Tune& t) { t.ntt_fp = 3, t.ntt_fp_at = 6; }),
                                     with("NTT_FP=2 CARVE_DEP=58", [](Tune& t) { t.ntt_fp = 2, t.carve_dep = 58; }),
                                     with("NTT_FP=3 CARVE_DEP=58", [](Tune& t) { t.ntt_fp = 3, t.carve_dep = 58; }),
                                     with("PC_TUNE_SPREAD=1", [](Tune& t) { t.spread = 1; }),
                                     with("PC_TUNE_SPREAD=2", [](Tune& t) { t.spread = 2; }),
                                     with("SPREAD=1 SPREAD_KB=132", [](Tune& t) { t.spread = 1, t.spread_kb = 132; }),
                                     with("SPREAD=1 NTT_FP=2", [](Tune& t) { t.spread = 1, t.ntt_fp = 2; }),
                                     with("SPREAD=1 COLS8_INV=32", [](Tune& t) { t.spread = 1, t.cols8_inv = 32; }),
                                     with("PC_TUNE_PDL=0", [](Tune& t) { t.pdl = 0; }),
                                     with("PDL=0 CARVE_DEP=58", [](Tune& t) { t.pdl = 0, t.carve_dep = 58; }),
                                     with("PDL=0 NTT_FP=2", [](Tune& t) { t.pdl = 0, t.ntt_fp = 2; }),
                                     with("PDL=0 NTT_FP=2 CARVE_DEP=58", [](Tune& t) { t.pdl = 0, t.ntt_fp = 2, t.carve_dep = 58; })};
        for (int inv = 0; inv < 2; ++inv)
            for (int m : inv ? std::vector<int>{4, 18, 23, 26, 30, 40, 104} : std::vector<int>{13, 18, 49, 128}) {
                NttArgs a{};
                a.base = x, a.roff = did, a.rprime = dii, a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
                a.nrows = m, a.lazy = 2;
                run_case(inv ? "inv" : "fwd", std::to_string(m) + " rows", 4.0 * m * N * 4 / 1e9, v,
                         [&] { CK(cudaMemcpyAsync(x, x0, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st)); },
                         [&] { return inv ? ntt::inv<W>(&a, st) : ntt::fwd<W>(&a, st); }, {{x, (size_t)m * N}}, only);
            }
        // the token's shapes: 128 and 64 rows of 32 primes, 72 of 36 ("fwd32", "inv32"): the twiddles stay in L2, unlike above
        const std::vector<Pick> vt = {d0,
                                      with("PC_TUNE_ROWS16=4", [](Tune& t) { t.rows16 = 4; }),
                                      with("PC_TUNE_ROWS_BULK=1", [](Tune& t) { t.rows_bulk = 1; }),
                                      with("PC_TUNE_ROWS_BULK=2", [](Tune& t) { t.rows_bulk = 2; }),
                                      with("PC_TUNE_ROWS_BULK=3", [](Tune& t) { t.rows_bulk = 3; }),
                                      with("PC_TUNE_SPREAD=2", [](Tune& t) { t.spread = 2; }),
                                      with("SPREAD=2 ROWS_BULK=2", [](Tune& t) { t.spread = 2, t.rows_bulk = 2; })};
        for (int inv = 0; inv < 2; ++inv)
            for (auto [m, k] : {std::pair<int, int>{36, 36}, {64, 32}, {72, 36}, {128, 32}}) {
                std::vector<int32_t> id(m);
                for (int i = 0; i < m; ++i) id[i] = i % k;
                const int32_t* dk = up(id);
                fill(x0, m, k, 1, st);
                NttArgs a{};
                a.base = x, a.roff = did, a.rprime = dk, a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
                a.nrows = m, a.lazy = 2;
                run_case(inv ? "inv32" : "fwd32", std::to_string(m) + " rows, " + std::to_string(k) + " primes", 4.0 * m * N * 4 / 1e9, vt,
                         [&] { CK(cudaMemcpyAsync(x, x0, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st)); },
                         [&] { return inv ? ntt::inv<W>(&a, st) : ntt::fwd<W>(&a, st); }, {{x, (size_t)m * N}}, only);
                CK(cudaStreamSynchronize(st));
                cudaFree((void*)dk);
            }
        cudaFree(x), cudaFree(x0);
    }

    // ---- the token's transforms ("trace"): the sizes the B200 token runs (4 to 128 rows), forward without and with an output
    // step (SubMul), inverse, each behind a plain kernel that writes its input (tr_prod; a conversion or a key product in the
    // token). A pick's time is its call less that kernel alone. Weights: the launches of the last token of a B200 trace (Llama,
    // 4 blocks; 123.7 of its 321.7 ms are transform passes), each size's spread linearly over the two nearest sizes here, the
    // forward passes with an output step guessed from their duration (ntt2/trace/wt.py). Then the best row pass of each
    // direction and size as PC_TUNE_ROWS_TAB, with the other switches that gained, timed again beside the token's own setting.
    const int ptrig = !(getenv("KBENCH_PROD_PLAIN") && atoi(getenv("KBENCH_PROD_PLAIN")));
    // ---- data only ("mem", mem.cuh): read only, write only, read + write, read 2 + write 1 (x with the words, or after them) by
    // request form, rows a block (threads 32 a row), row and column passes, at 8, 32, 128 limbs (L2: at most 96 MB in all)
    // and 1024 limbs (768 MB: DRAM). TB/s = bytes read and written / time; ns a limb = time / limbs. Every output checked.
    // The third argument, if any, keeps the cases whose name holds one of its |-separated parts (e.g. "rows V8|limbs 128").
    if (family(only, "mem")) {
        mem_sms = dp.multiProcessorCount;
        constexpr int ML = 1024;
        const size_t mw = (size_t)ML * N;
        W *ma = dev<W>(mw), *mx = dev<W>(mw), *mo = dev<W>(mw), *ms = dev<W>((size_t)ML * 256), *mr = dev<W>(2);
        unsigned long long* mbad = dev<unsigned long long>(1);
        mem::mfill<<<4096, 256, 0, st>>>(ma, mw, 0x1234u);
        mem::mfill<<<4096, 256, 0, st>>>(mx, mw, 0xABCDu);
        CK(cudaFuncSetAttribute(mem::mpers<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, mem_per_smem<0>()));
        CK(cudaFuncSetAttribute(mem::mpers<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mem_per_smem<1>()));
        CK(cudaFuncSetAttribute(mem::mpers<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, mem_per_smem<2>()));
        CK(cudaFuncSetAttribute(mem::mpers<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, mem_per_smem<3>()));
        CK(cudaFuncSetAttribute(mem::mpers<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, mem_per_smem<4>()));
        sync();
        printf("mem: L2 %d MB, limbs of 256 KB; read peak above (1 GB, DRAM) %.0f GB/s\n", dp.l2CacheSize >> 20, peak_gb);
        static const char* opn[mem::NOPS] = {"read", "write", "read+write", "read2+write", "read2+write late"};
        static const double opb[mem::NOPS] = {1, 1, 2, 3, 3};  // 256 KB units a limb
        static const char* rfn[mem::NROWF] = {"rows S4", "rows H16", "rows C16", "rows V8", "rows BK", "rows BKS",
                                              "rows S4>H16", "rows S4>V8", "rows H16>S4", "rows V8>S4"};
        static const char* cfn[mem::NCOLF] = {"cols C16S", "cols C32S", "cols C16V", "cols C32V"};
        const std::array<std::array<std::array<MemL, 4>, mem::NROWF>, mem::NOPS> RL = {mem_rows_f<0>(), mem_rows_f<1>(), mem_rows_f<2>(), mem_rows_f<3>(), mem_rows_f<4>()};
        const std::array<std::array<MemL, mem::NCOLF>, mem::NOPS> CL = {mem_cols_f<0>(), mem_cols_f<1>(), mem_cols_f<2>(), mem_cols_f<3>(), mem_cols_f<4>()};
        const std::array<MemL, mem::NOPS> PL = {mem_per_l<0>, mem_per_l<1>, mem_per_l<2>, mem_per_l<3>, mem_per_l<4>};
        const std::array<void (*)(const W*, const W*, const W*, unsigned, unsigned long long*, cudaStream_t), mem::NOPS> CH = {
            mem_chk<0>, mem_chk<1>, mem_chk<2>, mem_chk<3>, mem_chk<4>};
        static const int SZM[4] = {8, 32, 128, 1024};
        for (int si = 0; si < 4; ++si) {
            const int m = SZM[si];
            const unsigned n = (unsigned)m * N;
            W ref = 0;
            CK(cudaMemsetAsync(mr, 0, 8, st));
            mem::mref_rd<<<2048, 256, 0, st>>>(ma, n, mr);
            CK(cudaMemcpyAsync(&ref, mr, 4, cudaMemcpyDeviceToHost, st));
            sync();
            auto one = [&](int op, const std::string& form, MemL f) {
                const std::string name = std::string(opn[op]) + " " + form + " " + std::to_string(m) + " limbs";
                if (!any_of_list(only_sets, [&](const std::string& e) { return name.find(e) != std::string::npos; })) return;
                CK(cudaMemsetAsync(mo, 0, (size_t)n * 4, st));
                CK(cudaMemsetAsync(ms, 0, (size_t)m * 256 * 4, st));
                CK(cudaMemsetAsync(mbad, 0, 8, st));
                CK(cudaMemsetAsync(mr + 1, 0, 4, st));
                f(ma, mx, mo, ms, m, st);
                CK(cudaGetLastError());
                unsigned long long b = 0;
                if (op == mem::RD) {
                    mem::mxor<<<256, 256, 0, st>>>(ms, (unsigned)m * 256, mr + 1);
                    W got = 0;
                    CK(cudaMemcpyAsync(&got, mr + 1, 4, cudaMemcpyDeviceToHost, st));
                    sync();
                    b = got != ref;
                } else {
                    CH[op](ma, mx, mo, n, mbad, st);
                    CK(cudaMemcpyAsync(&b, mbad, 8, cudaMemcpyDeviceToHost, st));
                    sync();
                }
                const double t = usec([&] {
                    f(ma, mx, mo, ms, m, st);
                    return 0;
                });
                ++checks;
                bad += b != 0;
                const double by = opb[op] * m * 262144.0;
                printf("mem  %-17s %-22s %5d limbs %9.2f us %8.1f ns a limb %6.2f TB/s  %s\n", opn[op], form.c_str(), m, t, t * 1e3 / m, by / t / 1e6,
                       b ? ("WRONG " + std::to_string(b)).c_str() : "exact");
                if (tsv) fprintf(tsv, "mem\t%s %s\t%d\t%.3f\t%.3f\t%s\n", opn[op], form.c_str(), m, t, by / t / 1e6, b ? "WRONG" : "exact"), fflush(tsv);
            };
            static const int RS[4] = {1, 2, 4, 8};
            for (int op = 0; op < mem::NOPS; ++op) {
                for (int f = 0; f < mem::NROWF; ++f)
                    for (int ri = 0; ri < 4; ++ri) {
                        if ((f == mem::BK || f == mem::BKS) && op == mem::R2L) continue;  // the same as R2
                        if (f == mem::BK && op == mem::WR) continue;                      // the same as C16
                        if (f == mem::BKS && (op == mem::RD || ri == 0 || ri == 2)) continue;
                        if (f >= mem::M_SH && op == mem::WR) continue;                    // the same as its second form
                        one(op, std::string(rfn[f]) + " x" + std::to_string(RS[ri]) + " (" + std::to_string(32 * RS[ri]) + " t)", RL[op][f][ri]);
                    }
                if (op != mem::R2L) one(op, "rows BP persistent", PL[op]);
                for (int f = 0; f < mem::NCOLF; ++f) one(op, cfn[f], CL[op][f]);
            }
        }
        sync();
        for (void* q : {(void*)ma, (void*)mx, (void*)mo, (void*)ms, (void*)mr, (void*)mbad}) cudaFree(q);
    }

    if (family(only, "trace")) {
        constexpr int NS = 9, KP = 64;
        static const int SZ[NS] = {4, 8, 16, 24, 32, 48, 64, 86, 128};
        static const double WF[NS] = {309.2, 351.5, 314.0, 203.9, 264.4, 589.0, 430.0, 434.8, 540.1};
        static const double WE[NS] = {2.0, 10.2, 56.0, 50.2, 124.8, 196.3, 100.0, 145.2, 122.2};
        static const double WI[NS] = {1013.8, 512.1, 388.8, 810.1, 584.9, 234.2, 69.9, 126.2, 125.0};
        W *x = dev<W>((size_t)128 * N), *x0 = dev<W>((size_t)128 * N), *z = dev<W>((size_t)128 * N);
        fill(x0, 128, KP, 21, st);
        std::vector<int32_t> rp(128);
        for (int i = 0; i < 128; ++i) rp[i] = i % KP;
        const int32_t* drp = up(rp);
        struct TP {
            Pick p;
            std::string env;
            int grp;  // row pass: 0 diet (the token's), 1-3 bulk, 4-6 16 x 16, 7-9 diet with 256-bit accesses (v, w, x), 10-12 second transpose (t, u, s); 13 on: one group of other switches each
            std::function<void(Tune&)> f;
        };
        auto tok = [&](const char* n, const char* env, int grp, std::function<void(Tune&)> f) {
            TP q{Pick{n, def}, env, grp, f};
            q.p.t.spread = 1;  // the token's settings (prim.sh B): PC_TUNE_SPREAD=1 PC_TUNE_NTT_FP=2 PC_TUNE_NTT_FP_AT=8
            if (fp64_full()) q.p.t.ntt_fp = 2, q.p.t.ntt_fp_at = 8;
            f(q.p.t);
            return q;
        };
        const std::vector<TP> one = {
            tok("TOKEN", "", 0, [](Tune&) {}),
            tok("B1", "", 1, [](Tune& t) { t.rows_bulk = 1; }),
            tok("B2", "", 2, [](Tune& t) { t.rows_bulk = 2; }),
            tok("B3", "", 3, [](Tune& t) { t.rows_bulk = 3; }),
            tok("Q2", "", 4, [](Tune& t) { t.rows16 = 2; }),
            tok("Q3", "", 5, [](Tune& t) { t.rows16 = 3; }),
            tok("Q4", "", 6, [](Tune& t) { t.rows16 = 4; }),
            tok("V", "PC_TUNE_ROWS_TAB=f9999=v,i9999=v", 7, [](Tune& t) { parse_rows_tab(t, "f9999=v,i9999=v"); }),
            tok("W", "PC_TUNE_ROWS_TAB=f9999=w,i9999=w", 8, [](Tune& t) { parse_rows_tab(t, "f9999=w,i9999=w"); }),
            tok("X", "PC_TUNE_ROWS_TAB=f9999=x,i9999=x", 9, [](Tune& t) { parse_rows_tab(t, "f9999=x,i9999=x"); }),
            tok("T", "PC_TUNE_ROWS_TAB=f9999=t,i9999=t", 10, [](Tune& t) { parse_rows_tab(t, "f9999=t,i9999=t"); }),
            tok("U", "PC_TUNE_ROWS_TAB=f9999=u,i9999=u", 11, [](Tune& t) { parse_rows_tab(t, "f9999=u,i9999=u"); }),
            tok("S", "PC_TUNE_ROWS_TAB=f9999=s,i9999=s", 12, [](Tune& t) { parse_rows_tab(t, "f9999=s,i9999=s"); }),
            tok("SPREAD2", "PC_TUNE_SPREAD=2", 13, [](Tune& t) { t.spread = 2; }),
            tok("DEP2", "PC_TUNE_DEP=2", 14, [](Tune& t) { t.dep = 2; }),
            tok("MORE1", "PC_TUNE_PDL_MORE=1", 15, [](Tune& t) { t.pdl_more = 1; }),
            tok("MORE2", "PC_TUNE_PDL_MORE=2", 15, [](Tune& t) { t.pdl_more = 2; }),
            tok("MORE3", "PC_TUNE_PDL_MORE=3", 15, [](Tune& t) { t.pdl_more = 3; }),
            tok("C8_20", "PC_TUNE_COLS8_MAX=20", 16, [](Tune& t) { t.cols8_max = 20; }),
            tok("C8I_32", "PC_TUNE_COLS8_INV=32", 17, [](Tune& t) { t.cols8_inv = 32; }),
            tok("OCC14", "PC_TUNE_ROWS_OCC=14", 18, [](Tune& t) { t.rows_occ = 14; }),
            tok("PF32", "PC_TUNE_ROWS_PF=32", 19, [](Tune& t) { t.rows_pf = 32; }),
            tok("PF999", "PC_TUNE_ROWS_PF=999", 19, [](Tune& t) { t.rows_pf = 999; }),
            tok("DEP2PF", "PC_TUNE_DEP=2 PC_TUNE_ROWS_PF=999", 14, [](Tune& t) { t.dep = 2, t.rows_pf = 999; }),
            tok("FFP64", "PC_TUNE_NTT_FP_AT=10 PC_TUNE_NTT_FP_FMAX=64", 20, [](Tune& t) { t.ntt_fp_at = 10, t.ntt_fp_fmax = 64; }),
            tok("C32", "PC_TUNE_COLS32=40", 21, [](Tune& t) { t.cols32 = 40; }),
            tok("CARVE58", "PC_TUNE_CARVE_DEP=58", 22, [](Tune& t) { t.carve_dep = 58; }),
            tok("COLS4", "PC_TUNE_COLS_W=4", 23, [](Tune& t) { t.cols_w = 4; }),
            tok("COLS8", "PC_TUNE_COLS_W=8", 23, [](Tune& t) { t.cols_w = 8; })};
        typedef std::vector<std::array<std::array<double, NS>, 3>> Times;  // [pick][forward, forward + output, inverse][size]
        auto measure = [&](const std::vector<TP>& ps, Times& T) {
            std::vector<Pick> pk;
            for (const TP& q : ps) pk.push_back(q.p);
            T.assign(ps.size(), {});
            for (int kind = 0; kind < 3; ++kind)
                for (int j = 0; j < NS; ++j) {
                    const int m = SZ[j];
                    const unsigned n4 = (unsigned)m * N / 4;
                    auto prod = [&] { tr_prod<<<(n4 + 255) / 256, 256, 0, st>>>((uint4*)x, (const uint4*)x0, n4, ptrig); };
                    const double tp = usec([&] {
                        prod();
                        return 0;
                    });
                    NttArgs a{};
                    a.base = x, a.roff = did, a.rprime = drp, a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
                    a.nrows = m, a.lazy = 2;
                    if (kind == 1) a.epi = 1, a.eout = z, a.ex = x0, a.xnum = 1, a.es = dpm, a.ess = dpms;
                    std::vector<std::pair<std::string, double>> got;
                    tr_sink = &got;
                    run_case("trace", std::string(kind == 2 ? "inv " : kind ? "fwd+out " : "fwd ") + std::to_string(m) + " rows", (kind == 1 ? 6.0 : 4.0) * m * N * 4 / 1e9, pk, [] {},
                             [&] {
                                 prod();
                                 return kind == 2 ? ntt::inv<W>(&a, st) : ntt::fwd<W>(&a, st);
                             },
                             {{kind == 1 ? z : x, (size_t)m * N}}, only);
                    tr_sink = nullptr;
                    for (size_t i = 0; i < ps.size(); ++i) {
                        T[i][kind][j] = 1e30;
                        for (auto& g : got)
                            if (g.first == ps[i].p.set) T[i][kind][j] = g.second - tp;
                    }
                }
        };
        auto total = [&](const std::array<std::array<double, NS>, 3>& t, double* part) {
            double s[3] = {0, 0, 0};
            for (int j = 0; j < NS; ++j) s[0] += WF[j] * t[0][j], s[1] += WE[j] * t[1][j], s[2] += WI[j] * t[2][j];
            for (int k = 0; k < 3; ++k)
                if (part) part[k] = s[k] / 1e3;
            return (s[0] + s[1] + s[2]) / 1e3;
        };
        auto report = [&](const std::vector<TP>& ps, const Times& T) {
            const double t0 = total(T[0], nullptr);
            for (size_t i = 0; i < ps.size(); ++i) {
                double part[3];
                const double t = total(T[i], part);
                printf("trace %-8s ms on the token: forward %7.2f, with output %6.2f, inverse %7.2f, all %7.2f  x%.3f  %s\n", ps[i].p.set.c_str(), part[0], part[1], part[2], t, t0 / t,
                       ps[i].env.c_str());
            }
            fflush(stdout);
        };
        Times T1;
        measure(one, T1);
        printf("trace: the token's transform passes took 123.7 ms in the trace (own time); TOKEN here is the same work in isolation\n");
        report(one, T1);
        // the best row pass of each direction and size
        // (kinds: f the forward passes without an output step, i the inverse, o the forward with one)
        static const char* code[13] = {"d", "b1", "b2", "b3", "q2", "q3", "q4", "v", "w", "x", "t", "u", "s"};
        std::string tab;
        for (int kind : {0, 2, 1}) {
            const int col = kind == 0 ? 0 : kind == 2 ? 1 : 2;
            const double* Wk = kind == 0 ? WF : kind == 2 ? WE : WI;
            int best[NS];
            for (int j = 0; j < NS; ++j) {
                double bt = 1e300;
                best[j] = 0;
                for (size_t i = 0; i < one.size(); ++i) {
                    if (one[i].grp > 12) continue;
                    const double c = Wk[j] * T1[i][col][j];
                    if (c < bt) bt = c, best[j] = one[i].grp;
                }
            }
            for (int j = 0; j < NS; ++j)
                if (j == NS - 1 || best[j + 1] != best[j]) {
                    const int mx = j == NS - 1 ? 9999 : (SZ[j] + SZ[j + 1]) / 2;
                    tab += std::string(tab.empty() ? "" : ",") + (kind == 0 ? "f" : kind == 2 ? "o" : "i") + std::to_string(mx) + "=" + code[best[j]];
                }
        }
        // the other switches that gained, the best of each group
        const double base = total(T1[0], nullptr);
        std::vector<int> gl;
        for (int g = 13; g < 33; ++g) {
            int bi = -1;
            double bt = base * 0.997;
            for (size_t i = 0; i < one.size(); ++i)
                if (one[i].grp == g && total(T1[i], nullptr) < bt) bt = total(T1[i], nullptr), bi = (int)i;
            if (bi >= 0) gl.push_back(bi);
        }
        std::vector<TP> two = {one[0]};
        two.push_back(tok("MIX", "", 0, [&](Tune& t) { parse_rows_tab(t, tab.c_str()); }));
        two.back().env = "PC_TUNE_ROWS_TAB=" + tab;
        if (!gl.empty()) {
            std::string env = "PC_TUNE_ROWS_TAB=" + tab;
            std::vector<std::function<void(Tune&)>> fs;
            for (int i : gl) env += " " + one[i].env, fs.push_back(one[i].f);
            two.push_back(tok("MIX+G", "", 0, [&, fs](Tune& t) {
                parse_rows_tab(t, tab.c_str());
                for (auto& f : fs) f(t);
            }));
            two.back().env = env;
            // and the switches alone, without the table
            std::string e2;
            for (int i : gl) e2 += std::string(e2.empty() ? "" : " ") + one[i].env;
            two.push_back(tok("G", "", 0, [fs](Tune& t) {
                for (auto& f : fs) f(t);
            }));
            two.back().env = e2;
        }
        Times T2;
        measure(two, T2);
        printf("trace, again beside the token's setting:\n");
        report(two, T2);
        size_t bi = 0;
        for (size_t i = 1; i < two.size(); ++i)
            if (total(T2[i], nullptr) < total(T2[bi], nullptr)) bi = i;
        printf("TRACE-MIX-ENV %s\n", two[1].env.c_str());
        printf("TRACE-BEST-ENV %s\n", bi ? two[bi].env.c_str() : "A=1");
        fflush(stdout);
        sync();
        cudaFree(x), cudaFree(x0), cudaFree(z), cudaFree((void*)drp);
    }

    // ---- what bounds a small transform ("lat"): after the same plain copy as "trace", one or two dependent launches that do
    // nothing (start-up), that only read and write the pass's words (start-up and memory), each pass alone, both; the token's
    // setting, then with the row passes' twiddle prefetch (PC_TUNE_ROWS_PF) and the inverse first pass dependent (PC_TUNE_DEP=2)
    if (family(only, "lat")) {
        W *x = dev<W>((size_t)32 * N), *x0 = dev<W>((size_t)32 * N);
        fill(x0, 32, 32, 5, st);
        Tune tk = def;
        tk.spread = 1;
        if (fp64_full()) tk.ntt_fp = 2, tk.ntt_fp_at = 8;
        printf("lat  rows | copy before | added: empty 1, 2 plain 1 | words only: cols, cols+rows | fwd: cols, rows, both, both PF | inv: rows, cols, both, both DEP2, both DEP2 PF  (us)\n");
        for (int m : {1, 2, 4, 8, 16, 32}) {
            const unsigned n4 = (unsigned)m * N / 4;
            auto prod = [&] { tr_prod<<<(n4 + 255) / 256, 256, 0, st>>>((uint4*)x, (const uint4*)x0, n4, ptrig); };
            const double tp = usec([&] {
                prod();
                return 0;
            });
            auto add = [&](const std::function<void()>& f) {
                return usec([&] {
                           prod();
                           f();
                           return 0;
                       }) -
                       tp;
            };
            NttArgs a{};
            a.base = x, a.roff = did, a.rprime = dii, a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
            a.nrows = m, a.lazy = 2;
            tune() = tk;
            const double e1 = add([&] { ntt::launch_pdl_t(lat_empty, dim3(16, m), 256, st, sink); }),
                         e2 = add([&] { ntt::launch_pdl_t(lat_empty, dim3(16, m), 256, st, sink), ntt::launch_pdl_t(lat_empty, dim3(64, m), 128, st, sink); }),
                         ep = add([&] { lat_empty<<<dim3(16, m), 256, 0, st>>>(sink); }),
                         c1 = add([&] { ntt::launch_pdl_t(lat_cols, dim3(16, m), 256, st, x); }),
                         c2 = add([&] { ntt::launch_pdl_t(lat_cols, dim3(16, m), 256, st, x), ntt::launch_pdl_t(lat_rows, dim3(64, m), 128, st, x); });
            auto fcols = [&] {
                if (m <= 9) ntt::launch_pdl(ntt::ntt_fwd_cols8_d<2>, dim3(32, m), st, a);
                else ntt::launch_pdl(ntt::ntt_fwd_cols_d<2>, dim3(16, m), st, a);
            };
            const double fc = add(fcols), fr = add([&] { ntt::launch_pdl_t(ntt::ntt_fwd_rows_d<2>, dim3(64, m), 128, st, a); }),
                         fb = add([&] { ntt::fwd<W>(&a, st); });
            tune().rows_pf = 999;
            const double fbp = add([&] { ntt::fwd<W>(&a, st); });
            tune() = tk;
            auto icols = [&] {
                if (m <= 9 || !fp64_full()) ntt::launch_pdl(ntt::ntt_inv_cols8_d<1>, dim3(32, m), st, a);
                else ntt::launch_pdl(ntt::ntt_inv_cols_fp<2, 16>, dim3(16, m), st, a);
            };
            const double ir = add([&] { ntt::ntt_inv_rows_d<1><<<dim3(64, m), 128, 0, st>>>(a); }), ic = add(icols), ib = add([&] { ntt::inv<W>(&a, st); });
            tune().dep = 2;
            const double ibd = add([&] { ntt::inv<W>(&a, st); });
            tune().rows_pf = 999;
            const double ibp = add([&] { ntt::inv<W>(&a, st); });
            tune() = def;
            printf("lat %4d | %6.2f | %5.2f %5.2f %5.2f | %5.2f %5.2f | %5.2f %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f %5.2f %5.2f\n", m, tp, e1, e2, ep, c1, c2, fc, fr, fb, fbp, ir, ic, ib, ibd, ibp);
        }
        fflush(stdout);
        sync();
        cudaFree(x), cudaFree(x0);
    }

    // ---- butterfly designs ("bfly", bfly.cuh). (1) In registers: every design, then today's float one (2), the converted
    // word (5) and the in-place one (9) with 4 to 16 chains a thread and 2 to 16 warps a scheduler (latency), and the
    // butterfly's instructions one cause at a time (peakm). (2) One pass of four stages with its loads, twiddles and stores
    // (32 limbs: the words stay in L2; 128). (3) Whole forward row passes with the output step (NttArgs.epi 1) at 16-128 rows:
    // the library's, and the probe's (row256) per design in four modes (all; arithmetic and twiddles; data only; arithmetic
    // alone), so that arithmetic and data waiting show apart; and with every row on one prime (twiddles shared). Words: each
    // design's canonical words against design 0 (one pass) and against the library's diet pass (row passes).
    if (family(only, "bfly")) {
        using namespace bfly;
        int khz = 0;
        cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);
        const double ck = dp.multiProcessorCount * 128.0 * khz / 1e9;  // lanes issued a second at the listed clock, T/s
        TwQ* twq = dev<TwQ>((size_t)ROWS * N);
        TwI* twi = dev<TwI>((size_t)ROWS * N);
        double* twd = dev<double>((size_t)ROWS * N);
        uint32_t *fwm = dev<uint32_t>((size_t)ROWS * N), *pmv = dev<uint32_t>(ROWS);
        bfly_tables<<<2048, 256, 0, st>>>(pr, dfw, twq, twi, fwm, pmv, ROWS, twd);
        sync();
        static const char* nm[NDES] = {"lazy Shoup", "centred Shoup", "float quotient (today)", "float, pair kept", "float, table (w/p, c)",
                                       "float, converted word", "Montgomery", "float table, 2 rows", "float, pairs traded", "float, in place"};
        {
            const uint64_t p0 = P[0];
            const uint2 tw = make_uint2(fw[5], fws[5]);
            const double q = (double)fw[5] / (double)p0;
            const TwQ tq{q, 4503599627370496.0 - 4503599627370496.0 * q};
            uint32_t inv = 1;
            for (int k = 0; k < 5; ++k) inv *= 2 - (uint32_t)p0 * inv;
            const uint32_t wm = (uint32_t)((((u128)fw[5]) << 32) % p0), pmh = 0u - inv;
            auto rate = [&](unsigned g, auto f) {
                return g * 256.0 * 512 * 32 / usec([&] {
                           f(g);
                           return 0;
                       }) /
                       1e6;
            };
            const unsigned gm = dp.multiProcessorCount * 32;
            auto show = [&](const char* what, double r) { printf("bfly registers  %-44s %6.2f T/s  %5.2f issue cycles each\n", what, r, ck / r); };
#define PB(D, C) [&](unsigned g) { peakb<D, C><<<g, 256, 0, st>>>(pr, tw, tq, wm, pmh, sink, 0); }
            char lb[96];
            for (int d : {0, 1, 2, 3, 5, 6, 8, 9}) {
                double r = 0;
                switch (d) {
                case 0: r = rate(gm, PB(0, 8)); break;
                case 1: r = rate(gm, PB(1, 8)); break;
                case 2: r = rate(gm, PB(2, 8)); break;
                case 3: r = rate(gm, PB(3, 8)); break;
                case 5: r = rate(gm, PB(5, 8)); break;
                case 6: r = rate(gm, PB(6, 8)); break;
                case 8: r = rate(gm, PB(8, 8)); break;
                default: r = rate(gm, PB(9, 8)); break;
                }
                snprintf(lb, sizeof lb, "D%d %s", d, nm[d]);
                show(lb, r);
            }
            show("D2 float quotient, 4 chains", rate(gm, PB(2, 4)));
            show("D2 float quotient, 16 chains", rate(gm, PB(2, 16)));
            show("D5 converted word, 16 chains", rate(gm, PB(5, 16)));
            show("D9 in place, 16 chains", rate(gm, PB(9, 16)));
            for (int b : {1, 2, 4, 8}) {  // blocks of 8 warps an SM: 2 b warps a scheduler (if they fit)
                const unsigned g = dp.multiProcessorCount * b;
                snprintf(lb, sizeof lb, "D0 lazy, %2d warps a scheduler", 2 * b);
                show(lb, rate(g, PB(0, 8)));
                snprintf(lb, sizeof lb, "D2 float quotient, %2d warps a scheduler", 2 * b);
                show(lb, rate(g, PB(2, 8)));
                snprintf(lb, sizeof lb, "D9 in place, %2d warps a scheduler", 2 * b);
                show(lb, rate(g, PB(9, 8)));
            }
#undef PB
            static const char* mn[6] = {"product + 2-pair float (kbench's together)", "product + 3-pair float", "product + 3-pair float, no reuse",
                                        "the butterfly's mix, independent", "mix + float input built from a word", "mix + quotient -> product"};
            for (int mm = 0; mm < 6; ++mm) {
                auto f = [&](unsigned g) {
                    switch (mm) {
                    case 0: peakm<0><<<g, 256, 0, st>>>(7u, 0.5, 0.75, sink); break;
                    case 1: peakm<1><<<g, 256, 0, st>>>(7u, 0.5, 0.75, sink); break;
                    case 2: peakm<2><<<g, 256, 0, st>>>(7u, 0.5, 0.75, sink); break;
                    case 3: peakm<3><<<g, 256, 0, st>>>(7u, 0.5, 0.75, sink); break;
                    case 4: peakm<4><<<g, 256, 0, st>>>(7u, 0.5, 0.75, sink); break;
                    default: peakm<5><<<g, 256, 0, st>>>(7u, 0.5, 0.75, sink); break;
                    }
                };
                snprintf(lb, sizeof lb, "mix %d %s", mm, mn[mm]);
                show(lb, rate(gm, f));
            }
        }
        W *x = dev<W>((size_t)128 * N), *x0 = dev<W>((size_t)128 * N), *z = dev<W>((size_t)128 * N);
        {
            std::vector<W> h((size_t)128 * N);
            uint64_t s = 0x9E3779B97F4A7C15ull;
            for (auto& v : h) s ^= s << 13, s ^= s >> 7, s ^= s << 17, v = (W)(s & ((1u << 27) - 1));  // below p for primes 0-123 (rows here use 0-63)
            CK(cudaMemcpy(x0, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        }
        std::vector<W> hs(ROWS), hss(ROWS);
        for (int i = 0; i < ROWS; ++i) hs[i] = (W)((12345u * i + 7) % P[i]), hss[i] = (W)(((uint64_t)hs[i] << 32) / P[i]);
        W *des = up(hs), *dess = up(hss);
        auto digest = [&](const W* p, size_t n) {
            CK(cudaMemsetAsync(dg, 0, 16, st));
            digest_k<<<1024, 256, 0, st>>>(p, n, dg);
            unsigned long long h[2];
            CK(cudaMemcpyAsync(h, dg, 16, cudaMemcpyDeviceToHost, st));
            sync();
            return std::make_pair(h[0], h[1]);
        };
        {
            std::vector<int32_t> rp(128);
            for (int i = 0; i < 128; ++i) rp[i] = i / 2;
            const int32_t* drp = up(rp);
            P16 A{x, drp, pr, dfw, dfws, fwm, pmv, twq, twi, 0};
            for (int limbs : {32, 128}) {
                std::pair<unsigned long long, unsigned long long> ref{};
                for (int d = 0; d < NDES; ++d) {
                    auto go = [&] {
                        const dim3 g(32, d == 7 ? limbs / 2 : limbs);
                        switch (d) {
                        case 0: pass16<0><<<g, 128, 0, st>>>(A); break;
                        case 1: pass16<1><<<g, 128, 0, st>>>(A); break;
                        case 2: pass16<2><<<g, 128, 0, st>>>(A); break;
                        case 3: pass16<3><<<g, 128, 0, st>>>(A); break;
                        case 4: pass16<4><<<g, 128, 0, st>>>(A); break;
                        case 5: pass16<5><<<g, 128, 0, st>>>(A); break;
                        case 6: pass16<6><<<g, 128, 0, st>>>(A); break;
                        case 7: pass16<7><<<g, 128, 0, st>>>(A); break;
                        case 8: pass16<8><<<g, 128, 0, st>>>(A); break;
                        default: pass16<9><<<g, 128, 0, st>>>(A); break;
                        }
                    };
                    CK(cudaMemcpyAsync(x, x0, (size_t)limbs * N * 4, cudaMemcpyDeviceToDevice, st));
                    go();
                    const auto h = digest(x, (size_t)limbs * N);
                    if (!d) ref = h;
                    const bool ok = h == ref;
                    ++checks, bad += !ok;
                    const double t = usec([&] {
                        go();
                        return 0;
                    });
                    const double rt = limbs * 131072.0 / t / 1e6;
                    printf("bfly one pass   D%d %-24s %3d limbs %7.2f us %6.1f ns a limb %6.2f T/s %5.2f issue cycles each  %s\n", d, nm[d], limbs, t, t * 1e3 / limbs, rt, ck / rt,
                           ok ? "same words" : "DIFFERENT WORDS");
                }
            }
            cudaFree((void*)drp);
        }
        {
            static const char* md[4] = {"all", "arithmetic + twiddles", "data only", "arithmetic alone"};
            for (int one : {0, 1})
                for (int m : {16, 32, 64, 128}) {
                    if (one && m != 128) continue;
                    std::vector<int32_t> rp(m);
                    for (int i = 0; i < m; ++i) rp[i] = one ? 0 : i / 2;
                    const int32_t* drp = up(rp);
                    NttArgs a{};
                    a.base = x, a.roff = did, a.rprime = drp, a.fw = dfw, a.fws = dfws, a.pr = pr, a.nrows = m, a.lazy = 2;
                    a.epi = 1, a.eout = z, a.ex = x0, a.xnum = 1, a.es = des, a.ess = dess;
                    const R256 B{x, z, x0, drp, pr, dfw, dfws, des, dess, twd, 0};
                    const dim3 gq(256 / ntt::ROWS_Q, m), gr(32, m);
                    const int tq = 16 * ntt::ROWS_Q;
                    struct RK {
                        std::string n;
                        std::function<void()> f;
                        int check;  // 1: words against the first; 2: float (full-rate FP64 cards only)
                    };
                    std::vector<RK> ks = {{"library diet (rows_d)", [&] { ntt::launch_pdl_t(ntt::ntt_fwd_rows_d<2>, dim3(64, m), 128, st, a); }, 1},
                                          {"library 16 x 16 (rows_q<2,4>)", [&] { ntt::launch_pdl_t(ntt::ntt_fwd_rows_q<2, 4>, gq, tq, st, a); }, 1},
                                          {"library float F=2 (rows_fp)", [&] { ntt::launch_pdl_t(ntt::ntt_fwd_rows_fp<2, ntt::ROWS_Q>, gq, tq, st, a); }, 3}};
#define RW(D, M) [&] { row256<D, M><<<gr, 128, 0, st>>>(B); }
                    const std::function<void()> rk[4][4] = {{RW(0, 0), RW(0, 1), RW(0, 2), RW(0, 3)},
                                                            {RW(2, 0), RW(2, 1), RW(2, 2), RW(2, 3)},
                                                            {RW(5, 0), RW(5, 1), RW(5, 2), RW(5, 3)},
                                                            {RW(9, 0), RW(9, 1), RW(9, 2), RW(9, 3)}};
#undef RW
                    static const int dd[4] = {0, 2, 5, 9};
                    for (int di = 0; di < 4; ++di)
                        for (int mo = 0; mo < 4; ++mo)
                            if (!one || mo == 0) ks.push_back({std::string("probe D") + std::to_string(dd[di]) + " " + nm[dd[di]] + ", " + md[mo], rk[di][mo], (mo == 0) | (dd[di] ? 2 : 0)});
                    std::pair<unsigned long long, unsigned long long> ref{};
                    for (size_t i = 0; i < ks.size(); ++i) {
                        if ((ks[i].check & 2) && !fp64_full()) continue;
                        CK(cudaMemcpyAsync(x, x0, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemsetAsync(z, 0, (size_t)m * N * 4, st));
                        ks[i].f();
                        const auto h = digest(z, (size_t)m * N);
                        if (!i) ref = h;
                        const bool ok = h == ref;
                        if (ks[i].check & 1) ++checks, bad += !ok;
                        const double t = usec([&] {
                            ks[i].f();
                            return 0;
                        });
                        const double rt = m * 262144.0 / t / 1e6;
                        printf("bfly row pass+out %3d rows%s %-50s %7.2f us %6.1f ns a limb %5.2f T/s %5.2f issue cycles each  %s\n", m, one ? ", 1 prime " : "          ", ks[i].n.c_str(), t,
                               t * 1e3 / m, rt, ck / rt, !(ks[i].check & 1) ? "" : ok ? "same words" : "DIFFERENT WORDS");
                    }
                    sync();
                    cudaFree((void*)drp);
                }
        }
        fflush(stdout);
        sync();
        cudaFree(x), cudaFree(x0), cudaFree(z), cudaFree(twq), cudaFree(twi), cudaFree(twd), cudaFree(fwm), cudaFree(pmv), cudaFree(des), cudaFree(dess);
    }

    // ---- what row256's "data only" has that mem's kernels do not ("abl", abl.cuh), timing only: from mem's best kernel to
    // row256's data-only pass one ingredient at a time, then from that pass (D2's: twiddles w alone) one ingredient off or changed
    // at a time; then row256 "all" against the same with every twiddle one run-time word (words wrong: what any twiddle scheme
    // could win), arithmetic + twiddles and arithmetic alone. 32, 64, 128 rows; two limbs a prime and all on one. Under a minute.
    if (family(only, "abl")) {
        using namespace bfly;
        W *x = dev<W>((size_t)128 * N), *x0 = dev<W>((size_t)128 * N), *z = dev<W>((size_t)128 * N), *sk = dev<W>((size_t)128 * 256);
        {
            std::vector<W> h((size_t)128 * N);
            uint64_t s = 0x9E3779B97F4A7C15ull;
            for (auto& v : h) s ^= s << 13, s ^= s >> 7, s ^= s << 17, v = (W)(s & ((1u << 27) - 1));
            CK(cudaMemcpy(x0, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        }
        std::vector<W> hs(ROWS), hss(ROWS);
        for (int i = 0; i < ROWS; ++i) hs[i] = (W)((12345u * i + 7) % P[i]), hss[i] = (W)(((uint64_t)hs[i] << 32) / P[i]);
        W *des = up(hs), *dess = up(hss);
        constexpr int F5 = AB_XV | AB_T1 | AB_T2 | AB_TR;  // row256 D2 "data only"
        CK(cudaFuncSetAttribute(abl<F5, 16, 8, 1, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 0));
        CK(cudaFuncSetAttribute(abl<F5, 16, 8, 1, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        for (int one : {0, 1})
            for (int m : {32, 64, 128}) {
                std::vector<int32_t> rp(m);
                for (int i = 0; i < m; ++i) rp[i] = one ? 0 : i / 2;
                const int32_t* drp = up(rp);
                const R256 B{x, z, x0, drp, pr, dfw, dfws, des, dess, nullptr, 0};
                struct AK {
                    std::string n;
                    const void* fn;
                    std::function<void()> f;
                    int thr, fp;
                };
                std::vector<AK> ks;
#define AB(NAME, F, TPR, RB, MINB, TAG) ks.push_back({NAME, (const void*)abl<F, TPR, RB, MINB, TAG>, [&] { abl<F, TPR, RB, MINB, TAG><<<dim3(256 / RB, m), TPR * RB, 0, st>>>(B); }, TPR * RB, 0})
#define RW(NAME, D, M) ks.push_back({NAME, (const void*)row256<D, M>, [&] { row256<D, M><<<dim3(32, m), 128, 0, st>>>(B); }, 128, D ? 1 : 0})
                ks.push_back({"mem read2+write V8, a warp a row, 8 rows a block", (const void*)mem::mrow<mem::R2, mem::V8, 8>,
                              [&] { mem::mrow<mem::R2, mem::V8, 8><<<dim3(32, m), 256, 0, st>>>(x, x0, z, sk); }, 256, 0});
                ks.push_back({"mem read2+write S4, a warp a row, 8 rows a block", (const void*)mem::mrow<mem::R2, mem::S4, 8>,
                              [&] { mem::mrow<mem::R2, mem::S4, 8><<<dim3(32, m), 256, 0, st>>>(x, x0, z, sk); }, 256, 0});
                AB("up 1: words and v, 4-byte, 32 threads a row (8 words)", AB_XV, 32, 8, 1, 0);
                AB("up 2: ... 16 threads a row (16 words), row256's layout", AB_XV, 16, 8, 1, 0);
                AB("up 3: + twiddles of stages 9-12 (w)", AB_XV | AB_T1, 16, 8, 1, 0);
                AB("up 4: + twiddles of stages 13-16 (w, strided)", AB_XV | AB_T1 | AB_T2, 16, 8, 1, 0);
                AB("up 5: + transpose, v and out half sectors = row256 D2 data only", F5, 16, 8, 1, 0);
                AB("up 6: + Shoup companions (ws table) = row256 D0 data only", F5 | AB_WS, 16, 8, 1, 0);
                RW("ref: row256 D2 data only", 2, 2);
                RW("ref: row256 D0 data only", 0, 2);
                AB("off: up 5 less twiddles of stages 9-12", F5 & ~AB_T1, 16, 8, 1, 0);
                AB("off: up 5 less twiddles of stages 13-16", F5 & ~AB_T2, 16, 8, 1, 0);
                AB("off: up 5 less all twiddles", F5 & ~(AB_T1 | AB_T2), 16, 8, 1, 0);
                AB("off: up 5 with stages 13-16's twiddles unstrided", (F5 & ~AB_T2) | AB_T2U, 16, 8, 1, 0);
                AB("off: up 5 less the transpose (v, out 4-byte whole sectors)", F5 & ~AB_TR, 16, 8, 1, 0);
                AB("off: up 5 with v and out 256-bit (whole sectors)", F5 | AB_V8, 16, 8, 1, 0);
                AB("off: up 5 with a second transpose, v and out 4-byte", F5 | AB_TRB, 16, 8, 1, 0);
                AB("off: up 5 less all twiddles, v and out 256-bit", (F5 & ~(AB_T1 | AB_T2)) | AB_V8, 16, 8, 1, 0);
                AB("off: up 5, 256-bit, unstrided twiddles", (F5 & ~AB_T2) | AB_T2U | AB_V8, 16, 8, 1, 0);
                AB("off: up 5 less v", F5 & ~AB_XV, 16, 8, 1, 0);
                AB("off: up 5 less __syncwarp (words wrong)", F5 | AB_NOSYNC, 16, 8, 1, 0);
                AB("off: up 5, 2 rows a block (32 threads)", F5, 16, 2, 1, 0);
                AB("off: up 5, 16 rows a block (256 threads)", F5, 16, 16, 1, 0);
                AB("off: up 5, at least 16 blocks an SM (registers)", F5, 16, 8, 16, 0);
                AB("off: up 5, at least 4 blocks an SM", F5, 16, 8, 4, 0);
                AB("off: up 5, shared / L1 split: most L1", F5, 16, 8, 1, 1);
                AB("off: up 5, shared / L1 split: most shared", F5, 16, 8, 1, 2);
                RW("all: row256 D0 lazy Shoup", 0, 0);
                RW("all: row256 D0, every twiddle one word (words wrong)", 0, 4);
                RW("all: row256 D0, arithmetic + twiddles", 0, 1);
                RW("all: row256 D0, arithmetic alone", 0, 3);
                RW("all: row256 D2 float quotient", 2, 0);
                RW("all: row256 D2, every twiddle one word (words wrong)", 2, 4);
                RW("all: row256 D2, arithmetic + twiddles", 2, 1);
                RW("all: row256 D2, arithmetic alone", 2, 3);
#undef AB
#undef RW
                for (auto& k : ks) {
                    if (k.fp && !fp64_full()) continue;
                    cudaFuncAttributes fa{};
                    CK(cudaFuncGetAttributes(&fa, k.fn));
                    int bs = 0;
                    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bs, k.fn, k.thr, 0));
                    k.f();
                    CK(cudaGetLastError());
                    const double t = usec([&] {
                        k.f();
                        return 0;
                    });
                    printf("abl %3d rows %-9s %-66s %7.2f us %6.1f ns a limb  %3d regs %2d blocks %4d threads an SM\n", m, one ? "1 prime" : "2 a prime", k.n.c_str(), t,
                           t * 1e3 / m, fa.numRegs, bs, bs * k.thr);
                }
                sync();
                cudaFree((void*)drp);
            }
        fflush(stdout);
        sync();
        cudaFree(x), cudaFree(x0), cudaFree(z), cudaFree(sk), cudaFree(des), cudaFree(dess);
    }

    // ---- the forward row pass with a second transpose and one twiddle table ("tt", ntt_rows_t.cuh: PC_TUNE_ROWS_TAB t, u) against
    // the token's (diet) pass and the 16 x 16 pass it comes from (q4: both tables, 16-byte stores), alone, plain and with the output
    // step (epi 1, one x row), two limbs a prime: TF 0 both tables, 1 the companions computed past stage 12, 2 quotients in doubles
    // (full-rate FP64 cards); then the inverse row pass the same way (TF 0, 1). Words: the diet pass's (the inverse's mod p). A few
    // seconds.
    if (family(only, "tt")) {
        W *x = dev<W>((size_t)128 * N), *x0 = dev<W>((size_t)128 * N), *z = dev<W>((size_t)128 * N);
        fill(x0, 128, 64, 23, st);
        std::vector<int32_t> rp(128);
        for (int i = 0; i < 128; ++i) rp[i] = i / 2;
        const int32_t* drp = up(rp);
        typedef void (*K)(NttArgs);
        struct KK {
            const char* n;
            K k[2];  // MODE 0 (no output step / output step: the same kernel)
            int threads, rows;
            bool fp;
        };
        const std::vector<KK> ks = {
            {"diet (token)", {ntt::ntt_fwd_rows_d<2>, ntt::ntt_fwd_rows_d<2>}, 32 * ntt::ROWS_D, ntt::ROWS_D, false},
            {"q4 (16 x 16, both tables)", {ntt::ntt_fwd_rows_q<2, 4>, ntt::ntt_fwd_rows_q<2, 4>}, 16 * ntt::ROWS_Q, ntt::ROWS_Q, false},
            {"t TF 0 (both tables)", {ntt::ntt_fwd_rows_t<2, 0>, ntt::ntt_fwd_rows_t<2, 0>}, 16 * ntt::ROWS_Q, ntt::ROWS_Q, false},
            {"t TF 1 (ws computed)", {ntt::ntt_fwd_rows_t<2, 1>, ntt::ntt_fwd_rows_t<2, 1>}, 16 * ntt::ROWS_Q, ntt::ROWS_Q, false},
            {"t TF 2 (doubles)", {ntt::ntt_fwd_rows_t<2, 2>, ntt::ntt_fwd_rows_t<2, 2>}, 16 * ntt::ROWS_Q, ntt::ROWS_Q, true},
        };
        for (const KK& k : ks) {
            cudaFuncAttributes fa{};
            CK(cudaFuncGetAttributes(&fa, k.k[0]));
            int nb = 0;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.k[0], k.threads, 0));
            printf("tt kernel %-28s %3d regs %2d blocks of %3d threads an SM, %5zu B local\n", k.n, fa.numRegs, nb, k.threads, (size_t)fa.localSizeBytes);
        }
        std::vector<W> ref, got;
        for (int epi : {0, 1})
            for (int m : {8, 16, 32, 64, 128}) {
                NttArgs a{};
                a.base = x, a.roff = did, a.rprime = drp, a.fw = dfw, a.fws = dfws, a.pr = pr, a.nrows = m, a.lazy = 2, a.xnum = 1;
                if (epi) a.epi = 1, a.eout = z, a.ex = x0, a.es = dpm, a.ess = dpms;
                for (size_t i = 0; i < ks.size(); ++i) {
                    const KK& k = ks[i];
                    if (k.fp && !fp64_full()) continue;
                    auto go = [&] {
                        k.k[epi]<<<dim3(256 / k.rows, m), k.threads, 0, st>>>(a);
                        return 0;
                    };
                    CK(cudaMemcpyAsync(x, x0, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemsetAsync(z, 0, (size_t)m * N * 4, st));
                    go();
                    CK(cudaGetLastError());
                    got.resize((size_t)m * N);
                    CK(cudaMemcpyAsync(got.data(), epi ? z : x, got.size() * 4, cudaMemcpyDeviceToHost, st));
                    sync();
                    long wrong = 0;
                    if (i == 0) ref = got;
                    else
                        for (size_t j = 0; j < got.size(); ++j) wrong += got[j] != ref[j];
                    bad += wrong != 0, ++checks;
                    const double us = usec(go);
                    printf("tt %3d rows %-8s %-28s %7.2f us %6.1f ns a limb  %ld wrong words\n", m, epi ? "fwd+out" : "fwd", k.n, us, us * 1e3 / m, wrong);
                }
                fflush(stdout);
            }
        // the inverse row pass alone, in place: words mod p against the diet pass's (lazy words may differ by p)
        const std::vector<KK> ki = {
            {"inv diet (token)", {ntt::ntt_inv_rows_d<2>, ntt::ntt_inv_rows_d<2>}, 32 * ntt::ROWS_D, ntt::ROWS_D, false},
            {"inv q4 (16 x 16, both tables)", {ntt::ntt_inv_rows_q<2, 4>, ntt::ntt_inv_rows_q<2, 4>}, 16 * ntt::ROWS_Q, ntt::ROWS_Q, false},
            {"inv t TF 0 (both tables)", {ntt::ntt_inv_rows_t<2, 0>, ntt::ntt_inv_rows_t<2, 0>}, 16 * ntt::ROWS_Q, ntt::ROWS_Q, false},
            {"inv t TF 1 (ws computed)", {ntt::ntt_inv_rows_t<2, 1>, ntt::ntt_inv_rows_t<2, 1>}, 16 * ntt::ROWS_Q, ntt::ROWS_Q, false},
        };
        for (const KK& k : ki) {
            cudaFuncAttributes fa{};
            CK(cudaFuncGetAttributes(&fa, k.k[0]));
            int nb = 0;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.k[0], k.threads, 0));
            printf("tt kernel %-28s %3d regs %2d blocks of %3d threads an SM, %5zu B local\n", k.n, fa.numRegs, nb, k.threads, (size_t)fa.localSizeBytes);
        }
        for (int m : {8, 16, 32, 64, 128}) {
            NttArgs a{};
            a.base = x, a.roff = did, a.rprime = drp, a.iw = diw, a.iws = diws, a.pr = pr, a.nrows = m, a.lazy = 2, a.snum = 1;
            for (size_t i = 0; i < ki.size(); ++i) {
                const KK& k = ki[i];
                auto go = [&] {
                    k.k[0]<<<dim3(256 / k.rows, m), k.threads, 0, st>>>(a);
                    return 0;
                };
                CK(cudaMemcpyAsync(x, x0, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st));
                go();
                CK(cudaGetLastError());
                got.resize((size_t)m * N);
                CK(cudaMemcpyAsync(got.data(), x, got.size() * 4, cudaMemcpyDeviceToHost, st));
                sync();
                for (size_t j = 0; j < got.size(); ++j) got[j] = (W)(got[j] % P[rp[j / N]]);
                long wrong = 0;
                if (i == 0) ref = got;
                else
                    for (size_t j = 0; j < got.size(); ++j) wrong += got[j] != ref[j];
                bad += wrong != 0, ++checks;
                const double us = usec(go);
                printf("tt %3d rows %-8s %-28s %7.2f us %6.1f ns a limb  %ld wrong words\n", m, "inv", k.n, us, us * 1e3 / m, wrong);
            }
            fflush(stdout);
        }
        sync();
        cudaFree(x), cudaFree(x0), cudaFree(z), cudaFree((void*)drp);
    }

    // ---- one-wave ablation ("ow", ow.cuh) at 8-48 rows: each of the four passes cut after each step, in its own order, after the
    // same plain copy as "lat" (added time; each pass launched as the token launches it), the increments, the variants (row
    // list and primes by value: ARG; no twiddle loads: TW0; rows a block 1, 2, 8 for the row passes; 8-column blocks for the
    // column passes), and the floor: the launch (step 0) + the busiest SM's butterflies at the rate measured where nothing
    // waits ("rate"). Words of the last step against the library's pass. Seconds.
    if (family(only, "ow")) {
        using namespace ow;
        W *x = dev<W>((size_t)48 * N), *x0 = dev<W>((size_t)48 * N), *xr = dev<W>((size_t)48 * N);
        fill(x0, 48, 48, 5, st);
        int sms = 0;
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        // the rate: 2^K... rounds of three stages on registers
        double rate_sm = 0;
        {
            const int blocks = sms * 10 * 4;
            const double us = usec([&] {
                ow::rate<64><<<blocks, 128, 0, st>>>(xr, 998244353u);
                return 0;
            });
            rate_sm = (double)blocks * 128 * 64 * 3 * 4 / (us * 1e-6) / sms;
            printf("ow rate: %.3f T butterflies/s (%.2f G a multiprocessor, %d of them), forward lazy Shoup on registers\n", rate_sm * sms / 1e12, rate_sm / 1e9, sms);
        }
        OwRows A{};
        std::vector<W> h0((size_t)48 * N), h1((size_t)48 * N);
        for (int m : {8, 16, 24, 32, 48}) {
            for (int i = 0; i < 64; ++i) A.roff[i] = i, A.pid[i] = i, A.p[i] = (uint32_t)P[i];
            const unsigned n4 = (unsigned)m * N / 4;
            auto prod = [&] { tr_prod<<<(n4 + 255) / 256, 256, 0, st>>>((uint4*)x, (const uint4*)x0, n4, ptrig); };
            const double tp = usec([&] {
                prod();
                return 0;
            });
            auto add = [&](const std::function<void()>& f) {
                return usec([&] {
                           prod();
                           f();
                           return 0;
                       }) -
                       tp;
            };
            NttArgs a{};
            a.base = x, a.roff = did, a.rprime = dii, a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
            a.nrows = m, a.lazy = 2, a.snum = 1;
            // words: the library's pass after the copy against the last step's
            auto words = [&](const std::function<void()>& lib, const std::function<void()>& mine) {
                prod(), lib();
                CK(cudaMemcpyAsync(h0.data(), x, (size_t)m * N * 4, cudaMemcpyDeviceToHost, st));
                prod(), mine();
                CK(cudaMemcpyAsync(h1.data(), x, (size_t)m * N * 4, cudaMemcpyDeviceToHost, st));
                sync();
                long e = 0;
                for (size_t j = 0; j < (size_t)m * N; ++j) e += h0[j] != h1[j];
                bad += e != 0, ++checks;
                return e;
            };
            typedef void (*K)(NttArgs, OwRows);
            struct Pass {
                const char* n;
                std::vector<std::pair<const char*, K>> steps, vars;
                dim3 g;
                int threads;
                bool pdl;
                int busiest;
                double bf;  // butterflies of the busiest multiprocessor
                std::function<void()> lib;
            };
            const int bc = (16 * m + sms - 1) / sms, br = (64 * m + sms - 1) / sms;
            std::vector<Pass> ps = {
                {"fwd cols",
                 {{"launch + wait", fcols<0>}, {"+ row list, prime", fcols<1>}, {"+ twiddles staged", fcols<2>}, {"+ words", fcols<3>}, {"+ stages 1-4", fcols<4>}, {"+ transpose", fcols<5>},
                  {"+ stages 5-8", fcols<6>}, {"+ stores (the pass)", fcols<7>}},
                 {{"ARG: rows, primes by value", fcols<7, true>}, {"TW0: no twiddle loads", fcols<7, false, true>}},
                 dim3(16, m), 256, true, bc, (double)bc * 16 * 1024, [&] { ntt::launch_pdl(ntt::ntt_fwd_cols_d<2>, dim3(16, m), st, a); }},
                {"fwd rows",
                 {{"launch + wait", frows<0>}, {"+ row list, prime", frows<1>}, {"+ words", frows<2>}, {"+ stage 9", frows<3>}, {"+ stages 10-11", frows<4>}, {"+ transpose", frows<5>},
                  {"+ stages 12-13", frows<6>}, {"+ stages 14-16", frows<7>}, {"+ stores (the pass)", frows<8>}},
                 {{"ARG: rows, primes by value", frows<8, true>}, {"TW0: no twiddle loads", frows<8, false, true>}},
                 dim3(64, m), 128, true, br, (double)br * 4 * 1024, [&] { ntt::launch_pdl_t(ntt::ntt_fwd_rows_d<2>, dim3(64, m), 128, st, a); }},
                {"inv rows",
                 {{"launch", irows<0>}, {"+ row list, prime", irows<1>}, {"+ words", irows<2>}, {"+ stages 16-14", irows<3>}, {"+ stages 13-12", irows<4>}, {"+ transpose", irows<5>},
                  {"+ stages 11-9", irows<6>}, {"+ stores (the pass)", irows<7>}},
                 {{"ARG: rows, primes by value", irows<7, true>}, {"TW0: no twiddle loads", irows<7, false, true>}},
                 dim3(64, m), 128, false, br, (double)br * 4 * 1024, [&] { ntt::ntt_inv_rows_d<2><<<dim3(64, m), 128, 0, st>>>(a); }},
                {"inv cols",
                 {{"launch + wait", icols<0>}, {"+ row list, prime", icols<1>}, {"+ twiddles staged, N^-1", icols<2>}, {"+ words", icols<3>}, {"+ stages 8-5", icols<4>}, {"+ transpose", icols<5>},
                  {"+ stages 4-1", icols<6>}, {"+ stores (the pass)", icols<7>}},
                 {{"ARG: rows, primes by value", icols<7, true>}, {"TW0: no twiddle loads", icols<7, false, true>}},
                 dim3(16, m), 256, true, bc, (double)bc * 16 * 1024, [&] { ntt::launch_pdl(ntt::ntt_inv_cols_d<2>, dim3(16, m), st, a); }},
            };
            for (Pass& Q : ps) {
                auto go = [&](K k, dim3 g, int th) {
                    if (Q.pdl) ntt::launch_pdl_t(k, g, th, st, a, A);
                    else k<<<g, th, 0, st>>>(a, A);
                };
                const long e = words(Q.lib, [&] { go(Q.steps.back().second, Q.g, Q.threads); });
                double prev = 0, t0 = 0;
                for (size_t i = 0; i < Q.steps.size(); ++i) {
                    const double t = add([&] { go(Q.steps[i].second, Q.g, Q.threads); });
                    if (!i) t0 = t;
                    printf("ow %-8s %2d rows  step %zu %-28s %6.2f us  %+6.2f\n", Q.n, m, i, Q.steps[i].first, t, i ? t - prev : t);
                    prev = t;
                }
                const double tl = add(Q.lib);
                printf("ow %-8s %2d rows  the library's pass              %6.2f us  (last step's words: %ld wrong)\n", Q.n, m, tl, e);
                for (auto& v : Q.vars) {  // ARG: words against the library's (TW0 computes with other twiddles: no words)
                    const bool arg = v.first[0] == 'A';
                    const long ev = arg ? words(Q.lib, [&] { go(v.second, Q.g, Q.threads); }) : 0;
                    const double tv = add([&] { go(v.second, Q.g, Q.threads); });
                    if (arg) printf("ow %-8s %2d rows  %-35s %6.2f us  (%ld wrong)\n", Q.n, m, v.first, tv, ev);
                    else printf("ow %-8s %2d rows  %-35s %6.2f us\n", Q.n, m, v.first, tv);
                }
                const double fl = Q.bf / rate_sm * 1e6;
                printf("ow %-8s %2d rows  floor: launch %.2f + busiest SM %d blocks, %.0f butterflies at the rate %.2f = %.2f us; the pass %.2f, %.2f over\n", Q.n, m, t0, Q.busiest,
                       Q.bf, fl, t0 + fl, prev, prev - t0 - fl);
            }
            // spread: rows a block for the row passes, 8-column blocks for the column passes
            for (int rb : {1, 2, 8}) {
                auto f = rb == 1 ? frows<8, false, false, 1> : rb == 2 ? frows<8, false, false, 2> : frows<8, false, false, 8>;
                auto iv = rb == 1 ? irows<7, false, false, 1> : rb == 2 ? irows<7, false, false, 2> : irows<7, false, false, 8>;
                const long ef = words([&] { ntt::launch_pdl_t(ntt::ntt_fwd_rows_d<2>, dim3(64, m), 128, st, a); }, [&] { ntt::launch_pdl_t(f, dim3(256 / rb, m), 32 * rb, st, a, A); });
                const long ei = words([&] { ntt::ntt_inv_rows_d<2><<<dim3(64, m), 128, 0, st>>>(a); }, [&] { iv<<<dim3(256 / rb, m), 32 * rb, 0, st>>>(a, A); });
                printf("ow spread %2d rows  %d rows a block: fwd rows %6.2f us, inv rows %6.2f us  (%ld, %ld wrong)\n", m, rb, add([&] { ntt::launch_pdl_t(f, dim3(256 / rb, m), 32 * rb, st, a, A); }),
                       add([&] { iv<<<dim3(256 / rb, m), 32 * rb, 0, st>>>(a, A); }), ef, ei);
            }
            {  // the column passes on 8- and 4-column blocks (the library's template; 4: 16-byte runs, 64 blocks a limb), and cols8
                auto fc = [&](int cb) {
                    if (cb == 8) ntt::launch_pdl_t(ntt::ntt_fwd_cols_d<2, 8>, dim3(32, m), 128, st, a);
                    else ntt::launch_pdl_t(ntt::ntt_fwd_cols_d<2, 4>, dim3(64, m), 64, st, a);
                };
                auto ic = [&](int cb) {
                    if (cb == 8) ntt::launch_pdl_t(ntt::ntt_inv_cols_d<2, 8>, dim3(32, m), 128, st, a);
                    else ntt::launch_pdl_t(ntt::ntt_inv_cols_d<2, 4>, dim3(64, m), 64, st, a);
                };
                for (int cb : {8, 4}) {
                    const long ef = words([&] { ntt::launch_pdl(ntt::ntt_fwd_cols_d<2>, dim3(16, m), st, a); }, [&] { fc(cb); });
                    const long ei = words([&] { ntt::launch_pdl(ntt::ntt_inv_cols_d<2>, dim3(16, m), st, a); }, [&] { ic(cb); });
                    printf("ow spread %2d rows  %d-column blocks: fwd cols %6.2f us, inv cols %6.2f us  (%ld, %ld wrong)\n", m, cb, add([&] { fc(cb); }), add([&] { ic(cb); }), ef, ei);
                }
                printf("ow spread %2d rows  cols8 (3 + 3 + 2 stages, 8 columns): fwd %6.2f us, inv %6.2f us\n", m, add([&] { ntt::launch_pdl(ntt::ntt_fwd_cols8_d<2>, dim3(32, m), st, a); }),
                       add([&] { ntt::launch_pdl(ntt::ntt_inv_cols8_d<2>, dim3(32, m), st, a); }));
                if (fp64_full()) {  // the B200 token's inverse column pass (quotients in doubles, F = 2) on 16-, 8-, 4-column blocks
                    auto fp = [&](int cb) {
                        if (cb == 16) ntt::launch_pdl(ntt::ntt_inv_cols_fp<2, 16>, dim3(16, m), st, a);
                        else if (cb == 8) ntt::launch_pdl_t(ntt::ntt_inv_cols_fp<2, 8>, dim3(32, m), 128, st, a);
                        else ntt::launch_pdl_t(ntt::ntt_inv_cols_fp<2, 4>, dim3(64, m), 64, st, a);
                    };
                    const long e8 = words([&] { fp(16); }, [&] { fp(8); }), e4 = words([&] { fp(16); }, [&] { fp(4); });
                    printf("ow spread %2d rows  float inverse cols (F 2): 16 columns %6.2f us, 8 %6.2f, 4 %6.2f  (%ld, %ld wrong)\n", m, add([&] { fp(16); }), add([&] { fp(8); }), add([&] { fp(4); }), e8, e4);
                }
            }
            fflush(stdout);
        }
        sync();
        cudaFree(x), cudaFree(x0), cudaFree(xr);
    }

    // ---- the forward row pass with its output step as persistent blocks with a ring in shared memory ("ring", ring.cuh), at the
    // token's sizes above one wave (32-128 rows; two limbs a prime): the library's diet pass, row256 (bfly.cuh: one block per 8
    // rows) and the ring by design (0 lazy Shoup; 2 today's float, full-rate FP64 cards only), rows a chunk (4, 8), chunks on
    // their way (2, 3), v through the ring or read from global memory as a chunk starts (half the shared memory), as many blocks
    // a multiprocessor as shared memory and registers allow, each in three modes (all; data only; arithmetic and twiddles only,
    // once: v plays no part). Words of "all": the same as the library's. Under a minute.
    if (family(only, "ring")) {
        using namespace bfly;
        W *x = dev<W>((size_t)128 * N), *x0 = dev<W>((size_t)128 * N), *z = dev<W>((size_t)128 * N);
        {
            std::vector<W> h((size_t)128 * N);
            uint64_t s = 0x9E3779B97F4A7C15ull;
            for (auto& v : h) s ^= s << 13, s ^= s >> 7, s ^= s << 17, v = (W)(s & ((1u << 27) - 1));  // below p for primes 0-123
            CK(cudaMemcpy(x0, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        }
        std::vector<W> hs(ROWS), hss(ROWS);
        for (int i = 0; i < ROWS; ++i) hs[i] = (W)((12345u * i + 7) % P[i]), hss[i] = (W)(((uint64_t)hs[i] << 32) / P[i]);
        W *des = up(hs), *dess = up(hss);
        auto digest = [&](const W* p, size_t n) {
            CK(cudaMemsetAsync(dg, 0, 16, st));
            digest_k<<<1024, 256, 0, st>>>(p, n, dg);
            unsigned long long h[2];
            CK(cudaMemcpyAsync(h, dg, 16, cudaMemcpyDeviceToHost, st));
            sync();
            return std::make_pair(h[0], h[1]);
        };
        struct RA {
            std::string n;
            void (*k)(R256, u32);
            u32 smem;
            int tpb, design;
        };
        std::vector<RA> arms;
        static const char* mdn[3] = {"all", "arithmetic + twiddles", "data only"};
#define RA1(D, M, RB, DP, X) arms.push_back({"ring D" #D " " + std::string(D ? "float quotient" : "lazy Shoup") + ", " #RB " rows a chunk, " #DP " ahead, v " + (X ? "global" : "ring") + ", " + mdn[M], ring256<D, M, RB, DP, X>, ring_smem<RB, DP, X>(), 16 * RB, D})
#define RA3(D, RB, DP) RA1(D, 0, RB, DP, false); RA1(D, 2, RB, DP, false); RA1(D, 1, RB, DP, false); RA1(D, 0, RB, DP, true); RA1(D, 2, RB, DP, true)
        RA3(0, 4, 2); RA3(0, 4, 3); RA3(0, 8, 2); RA3(0, 8, 3); RA3(2, 4, 2); RA3(2, 4, 3); RA3(2, 8, 2); RA3(2, 8, 3);
#undef RA3
#undef RA1
        std::vector<int> bpsm(arms.size());
        for (size_t i = 0; i < arms.size(); ++i) {
            CK(cudaFuncSetAttribute(arms[i].k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)arms[i].smem));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm[i], arms[i].k, arms[i].tpb, arms[i].smem));
        }
        printf("ring: %d multiprocessors, %zu KB shared memory a multiprocessor\n", dp.multiProcessorCount, dp.sharedMemPerMultiprocessor >> 10);
        for (int m : {32, 48, 64, 86, 128}) {
            std::vector<int32_t> rp(m);
            for (int i = 0; i < m; ++i) rp[i] = i / 2;
            const int32_t* drp = up(rp);
            NttArgs a{};
            a.base = x, a.roff = did, a.rprime = drp, a.fw = dfw, a.fws = dfws, a.pr = pr, a.nrows = m, a.lazy = 2;
            a.epi = 1, a.eout = z, a.ex = x0, a.xnum = 1, a.es = des, a.ess = dess;
            const R256 B{x, z, x0, drp, pr, dfw, dfws, des, dess, nullptr, 0};
            struct RK {
                std::string n;
                std::function<void()> f;
                int check;  // 1: words against the first; 2: float (full-rate FP64 cards only)
            };
            const dim3 gr(32, m);
            std::vector<RK> ks = {{"library diet (rows_d)", [&] { ntt::launch_pdl_t(ntt::ntt_fwd_rows_d<2>, dim3(64, m), 128, st, a); }, 1},
                                  {"row256 D0 lazy Shoup, all", [&] { row256<0, 0><<<gr, 128, 0, st>>>(B); }, 1},
                                  {"row256 D0 lazy Shoup, data only", [&] { row256<0, 2><<<gr, 128, 0, st>>>(B); }, 0},
                                  {"row256 D0 lazy Shoup, arithmetic + twiddles", [&] { row256<0, 1><<<gr, 128, 0, st>>>(B); }, 0},
                                  {"row256 D2 float quotient, all", [&] { row256<2, 0><<<gr, 128, 0, st>>>(B); }, 3},
                                  {"row256 D2 float quotient, data only", [&] { row256<2, 2><<<gr, 128, 0, st>>>(B); }, 2},
                                  {"row256 D2 float quotient, arithmetic + twiddles", [&] { row256<2, 1><<<gr, 128, 0, st>>>(B); }, 2}};
            for (size_t i = 0; i < arms.size(); ++i) {
                if (bpsm[i] < 1) {
                    printf("ring %3d rows  %-62s does not fit\n", m, arms[i].n.c_str());
                    continue;
                }
                const u32 nch = (u32)m * (256 / (arms[i].tpb / 16));
                const unsigned g = std::min<unsigned>(nch, (unsigned)(bpsm[i] * dp.multiProcessorCount));
                const RA ra = arms[i];
                const bool all = ra.n.find(", all") != std::string::npos;
                ks.push_back({ra.n + " (" + std::to_string(bpsm[i]) + " a MP)", [&, ra, g] { ra.k<<<g, ra.tpb, ra.smem, st>>>(B, (u32)m); },
                              (all ? 1 : 0) | (ra.design ? 2 : 0)});
            }
            std::pair<unsigned long long, unsigned long long> ref{};
            for (size_t i = 0; i < ks.size(); ++i) {
                if ((ks[i].check & 2) && !fp64_full()) continue;
                CK(cudaMemcpyAsync(x, x0, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemsetAsync(z, 0, (size_t)m * N * 4, st));
                ks[i].f();
                CK(cudaGetLastError());
                const auto h = digest(z, (size_t)m * N);
                if (!i) ref = h;
                const bool ok = h == ref;
                if (ks[i].check & 1) ++checks, bad += !ok;
                const double t = usec([&] {
                    ks[i].f();
                    return 0;
                });
                printf("ring %3d rows  %-72s %7.2f us %6.1f ns a limb  %s\n", m, ks[i].n.c_str(), t, t * 1e3 / m,
                       !(ks[i].check & 1) ? "" : ok ? "same words" : "DIFFERENT WORDS");
            }
            sync();
            cudaFree((void*)drp);
        }
        fflush(stdout);
        sync();
        cudaFree(x), cudaFree(x0), cudaFree(z), cudaFree(des), cudaFree(dess);
    }

    // ---- large transforms as the library launches them, pairs of at most 128 rows ("large fwd", "large inv"): 32-column blocks, longer launches
    {
        constexpr int BIG = 323;
        W *x = dev<W>((size_t)BIG * N), *x0 = dev<W>((size_t)BIG * N);
        fill(x0, BIG, ROWS, 3, st);
        std::vector<uint32_t> bu(BIG);
        std::vector<int32_t> bi(BIG);
        for (int r = 0; r < BIG; ++r) bu[r] = r, bi[r] = r % ROWS;
        const uint32_t* dbu = up(bu);
        const int32_t* dbi = up(bi);
        const std::vector<Pick> vl = {d0,
                                      with("PC_TUNE_COLS32=1", [](Tune& t) { t.cols32 = 1; }),
                                      with("PC_TUNE_NTT_CHUNK=192", [](Tune& t) { t.ntt_chunk = 192; }),
                                      with("PC_TUNE_NTT_CHUNK=256", [](Tune& t) { t.ntt_chunk = 256; }),
                                      with("PC_TUNE_NTT_CHUNK=512", [](Tune& t) { t.ntt_chunk = 512; }),
                                      with("PC_TUNE_NTT_CHUNK=64", [](Tune& t) { t.ntt_chunk = 64; }),
                                      with("COLS32=1 NTT_CHUNK=512", [](Tune& t) { t.cols32 = 1, t.ntt_chunk = 512; }),
                                      with("ROWS16=4 NTT_CHUNK=512", [](Tune& t) { t.rows16 = 4, t.ntt_chunk = 512; })};
        for (int inv = 0; inv < 2; ++inv)
            for (int m : {26, 38, 49, 56, 74, 93, 105, 128, 199, 208, 256, 323}) {
                NttArgs a{};
                a.base = x, a.roff = dbu, a.rprime = dbi, a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
                a.nrows = m, a.lazy = 2, a.chunk = 128;
                run_case("large", std::string(inv ? "inv " : "fwd ") + std::to_string(m) + " rows", 4.0 * m * N * 4 / 1e9, vl,
                         [&] { CK(cudaMemcpyAsync(x, x0, (size_t)m * N * 4, cudaMemcpyDeviceToDevice, st)); },
                         [&] { return inv ? ntt::inv<W>(&a, st) : ntt::fwd<W>(&a, st); }, {{x, (size_t)m * N}}, only);
            }
        cudaFree(x), cudaFree(x0);
    }

    const std::vector<Pick> vs = {d0,
                                  with("PC_TUNE_CARVE_DEP=58", [](Tune& t) { t.carve_dep = 58; }),
                                  with("COLS8_MAX=64", [](Tune& t) { t.cols8_max = 64; }),
                                  with("ROWS16=3 CARVE_DEP=58", [](Tune& t) { t.rows16 = 3, t.carve_dep = 58; }),
                                  with("PC_TUNE_NTT1=64", [](Tune& t) { t.ntt1 = 64; }),
                                  with("NTT1=64 NTT1_CS=8", [](Tune& t) { t.ntt1 = 64, t.ntt1_cs = 8; }),
                                  with("NTT1=64 NTT1_TW=3", [](Tune& t) { t.ntt1 = 64, t.ntt1_tw = 3; }),
                                  with("NTT1=64 NTT1_TW=4", [](Tune& t) { t.ntt1 = 64, t.ntt1_tw = 4; }),
                                  with("PC_TUNE_NTT_FP=2", [](Tune& t) { t.ntt_fp = 2; }),
                                  with("PC_TUNE_NTT_FP=3", [](Tune& t) { t.ntt_fp = 3; }),
                                  with("NTT1=64 CARVE_DEP=58", [](Tune& t) { t.ntt1 = 64, t.carve_dep = 58; }),
                                  with("NTT1=64 FP=2 CARVE_DEP=58", [](Tune& t) { t.ntt1 = 64, t.bconv_fp = 2, t.carve_dep = 58; }),
                                  with("PC_TUNE_SPREAD=1", [](Tune& t) { t.spread = 1; }),
                                  with("PC_TUNE_SPREAD=2", [](Tune& t) { t.spread = 2; }),
                                  with("SPREAD=1 SPREAD_KB=132", [](Tune& t) { t.spread = 1, t.spread_kb = 132; }),
                                  with("SPREAD=1 NTT_FP=2", [](Tune& t) { t.spread = 1, t.ntt_fp = 2; }),
                                  with("SPREAD=1 COLS8_INV=32", [](Tune& t) { t.spread = 1, t.cols8_inv = 32; }),
                                  with("PC_TUNE_PDL=0", [](Tune& t) { t.pdl = 0; }),
                                  with("PC_TUNE_PDL=64", [](Tune& t) { t.pdl = 64; }),
                                  with("PDL=0 CARVE_DEP=58", [](Tune& t) { t.pdl = 0, t.carve_dep = 58; }),
                                  with("PDL=0 NTT_FP=2", [](Tune& t) { t.pdl = 0, t.ntt_fp = 2; }),
                                  with("PDL=0 NTT_FP=2 CARVE_DEP=58", [](Tune& t) { t.pdl = 0, t.ntt_fp = 2, t.carve_dep = 58; })};
    // both polynomials of a ciphertext: two halves of `m` rows with the same primes ("pair inv", "pair fwd", fwd with the ModDown epilogue)
    const std::vector<Pick> vp = {d0,
                                  with("PC_TUNE_NTT_PAIR=1", [](Tune& t) { t.ntt_pair = 1; }),
                                  with("PC_TUNE_PDL_MORE=1", [](Tune& t) { t.pdl_more = 1; }),
                                  with("PC_TUNE_PDL_MORE=3", [](Tune& t) { t.pdl_more = 3; }),
                                  with("SPREAD=1 FP=2 AT=8", [](Tune& t) { t.spread = 1, t.ntt_fp = 2, t.ntt_fp_at = 8; }),
                                  with("SPREAD=1 FP=2 AT=8 PAIR=1", [](Tune& t) { t.spread = 1, t.ntt_fp = 2, t.ntt_fp_at = 8, t.ntt_pair = 1; }),
                                  with("SPREAD=1 FP=2 AT=8 PAIR=1 MORE=3", [](Tune& t) { t.spread = 1, t.ntt_fp = 2, t.ntt_fp_at = 8, t.ntt_pair = 1, t.pdl_more = 3; })};
    if (family(only, "pair")) {
        const size_t P2 = (size_t)2 * KR * N;
        W *x = dev<W>(P2), *y = dev<W>(P2), *z = dev<W>(P2);
        fill(x, 2 * KR, KR, 1, st);
        for (int inv = 0; inv < 2; ++inv)
            for (int m : {2, 4, 6, 9, 13, 23, 35, 51}) {
                if (m > KR) continue;
                std::vector<uint32_t> ro;
                std::vector<int32_t> rp;
                for (int h = 0; h < 2; ++h)
                    for (int i = 0; i < m; ++i) ro.push_back(h * KR + i), rp.push_back(i);
                NttArgs a{};
                a.base = y, a.roff = a.soff = up(ro), a.rprime = up(rp), a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
                a.src = x, a.nrows = 2 * m, a.lazy = 2 | NTT_HALVES, a.snum = 1;
                if (!inv) a.epi = 1, a.eout = z, a.ex = x, a.xnum = 1, a.es = dpm, a.ess = dpms;
                run_case("pair", std::string(inv ? "inv" : "fwd") + " 2 x " + std::to_string(m) + " rows", (inv ? 4.0 : 5.0) * 2 * m * N * 4 / 1e9, vp, [] {},
                         [&] { return inv ? ntt::inv<W>(&a, st) : ntt::fwd<W>(&a, st); }, {{inv ? y : z, P2}}, only);
            }
        sync();
        cudaFree(x), cudaFree(y), cudaFree(z);
    }

    // ---- small transforms, 4 to 64 rows ("small inv", "small fwd"; "+ sums": two rows summed in, the ModDown epilogue out)
    {
        printf("transform clusters held at once: %d of 16 blocks, %d of 8\n", ntt::cluster_room(ntt::ntt_fwd_cluster<2, 3, 16>, 16), ntt::cluster_room(ntt::ntt_fwd_cluster<2, 3, 8>, 8));
        W* x = dev<W>((size_t)2 * ROWS * N);
        W* y = dev<W>((size_t)ROWS * N);
        fill(x, 2 * ROWS, ROWS, 1, st);
        for (int inv = 0; inv < 2; ++inv)
            for (int m : {4, 8, 13, 18, 26, 35, 64})
                for (int sums = 0; sums < (m == 13 ? 2 : 1); ++sums) {
                    NttArgs a{};
                    a.base = y, a.roff = did, a.rprime = dii, a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr;
                    a.src = x, a.soff = did, a.nrows = m, a.lazy = 2, a.snum = 1;
                    if (sums) a.snum = 2, a.sstride = (uint64_t)ROWS * N;
                    W* z = nullptr;
                    if (sums && !inv) z = dev<W>((size_t)m * N), a.epi = 1, a.eout = z, a.ex = x, a.xnum = 1, a.es = dpm, a.ess = dpms;
                    run_case("small", std::string(inv ? "inv " : "fwd ") + std::to_string(m) + " rows" + (sums ? " + sums" : ""), 4.0 * m * N * 4 / 1e9, vs, [] {},
                             [&] { return inv ? ntt::inv<W>(&a, st) : ntt::fwd<W>(&a, st); }, {{z ? z : y, (size_t)m * N}}, only);
                    sync();
                    if (z) cudaFree(z);
                }
        cudaFree(x), cudaFree(y);
    }

    // ---- one-launch paths (ntt_conv.cuh): the picks of the whole small key switch and of a rescale
    std::vector<Pick> vsw = vs, vrs = {d0, with("PC_TUNE_NTT1=64", [](Tune& t) { t.ntt1 = 64; })};
    for (int n1 : {0, 64})
        for (int g : {0, 1, 2, 3, 4, 6}) {
            const std::string e = std::string(n1 ? " NTT1=64" : "") + (g ? " G=" + std::to_string(g) : "");
            vrs.push_back(with(("RS1=99" + e).c_str(), [=](Tune& t) { t.rs1 = 99, t.cntt_g = g, t.ntt1 = n1; }));
            for (int m : {0, 4, 9}) vsw.push_back(with(("CNTT=99 NS=" + std::to_string(m) + e).c_str(), [=](Tune& t) { t.cntt = 99, t.cntt_ns = m, t.cntt_g = g, t.ntt1 = n1; }));
        }
    // the column passes and the conversion in one launch (ntt_slab.cuh), a whole key switch in five (ks_mid.cuh); the other
    // launches at the B200's best settings
    std::vector<Pick> vslab = {with("SPREAD=1 TC=2", [](Tune& t) { t.spread = 1, t.bconv_tc = 2; })};
    for (int c : {0, 2, 4, 8}) {
        const std::string e = c ? " C=" + std::to_string(c) : "";
        vslab.push_back(with(("SLAB" + e).c_str(), [=](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.slab = t.slab_rs = 999, t.slab_c = c; }));
        vslab.push_back(with(("STEPS" + e).c_str(), [=](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.slab = t.slab_rs = 999, t.slab_c = c, t.ks_steps = 1; }));
    }
    vsw.insert(vsw.end(), vslab.begin(), vslab.end());
    for (const Pick& k : vslab)
        if (k.set.rfind("STEPS", 0)) vrs.push_back(k);
    // whole key switches with the best settings before this branch (B200, 22 December), then its three additions one by one
    auto best = [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.dot = 11, t.fp_red = 1, t.ntt_fp = 2, t.ntt_fp_at = 8; };
    vsw.push_back(with("BEST", [=](Tune& t) { best(t); }));
    vsw.push_back(with("BEST DOT_RUN=1", [=](Tune& t) { best(t), t.dot_run = 1; }));
    vsw.push_back(with("BEST DOT_RUN=2", [=](Tune& t) { best(t), t.dot_run = 2; }));
    vsw.push_back(with("BEST PDL_MORE=1", [=](Tune& t) { best(t), t.pdl_more = 1; }));
    vsw.push_back(with("BEST PDL_MORE=3", [=](Tune& t) { best(t), t.pdl_more = 3; }));
    vsw.push_back(with("BEST NTT_PAIR=1", [=](Tune& t) { best(t), t.ntt_pair = 1; }));
    vsw.push_back(with("PC_TUNE_COLS32=1", [](Tune& t) { t.cols32 = 1; }));
    vsw.push_back(with("BEST DOT_RUN=2 PDL_MORE=3", [=](Tune& t) { best(t), t.dot_run = 2, t.pdl_more = 3; }));
    vsw.push_back(with("BEST ALL", [=](Tune& t) { best(t), t.dot_run = 2, t.pdl_more = 3, t.ntt_pair = 1; }));
    {   // a rescale by two primes, both parts of a ciphertext: the constants are any residues, the words must agree
        W* x = dev<W>((size_t)2 * KR * N);
        W* tmp = dev<W>((size_t)2 * KR * N);
        W* out = dev<W>((size_t)2 * KR * N);
        W* co = dev<W>((size_t)2 * KR * N);
        fill(x, 2 * KR, KR, 9, st);
        for (int keep : {5, 9, 12, 17, 25, 35}) {
            const int top = keep + 1;
            std::vector<uint32_t> rt, rf;
            std::vector<int32_t> pt, pf;
            for (int part = 0; part < 2; ++part) {
                for (int i : {top - 1, top}) rt.push_back(part * KR + i), pt.push_back(i);
                for (int i = 0; i < keep; ++i) rf.push_back(part * KR + i), pf.push_back(i);
            }
            NttArgs ia{}, fa{};
            ia.fw = fa.fw = dfw, ia.fws = fa.fws = dfws, ia.iw = fa.iw = diw, ia.iws = fa.iws = diws, ia.ninv = fa.ninv = dni, ia.ninvs = fa.ninvs = dnis;
            ia.pr = fa.pr = pr, ia.lazy = fa.lazy = 2, ia.snum = fa.snum = 1;
            ia.base = co, ia.src = x, ia.roff = ia.soff = up(rt), ia.rprime = up(pt), ia.nrows = 4;
            fa.base = tmp, fa.roff = up(rf), fa.rprime = up(pf), fa.nrows = 2 * keep, fa.epi = 3, fa.eout = out, fa.ex = x, fa.xnum = 1, fa.es = dpm, fa.ess = dpms;
            ConvNttArgs o{};
            RescaleArgs& R = o.rs;
            const uint64_t pw = (uint64_t)KR * N;
            R.x = {co, 2 * pw, pw}, R.tmp = {tmp, 2 * pw, pw};
            R.A = R.B = dpm, R.As = R.Bs = dpms, R.qam = dni, R.qbm = dni, R.pr = pr, R.qinv_ab = 12345, R.C_ab = 54321, R.ca = R.cb = 1;
            R.top = top, R.nrows = keep, R.K = 1, R.ndrop = 2;
            o.inv = ia, o.fwd = fa, o.kind = 1, o.ns = 2, o.nt = keep, o.njobs = 2;
            const RescaleNttArgs two{R, fa};
            run_case("rescale", "2 x " + std::to_string(keep) + " rows", 2.0 * (2 * 5 + 5.0 * keep) * N * 4 / 1e9, vrs, [] {},
                     [&] {
                         const int rc = convntt::launch<W, MM>(&o, st);
                         return rc != -2 ? rc : ntt::inv<W>(&ia, st) || rescale::fwd_l<W, MM>(&two, st);
                     },
                     {{out, (size_t)keep * N}, {out + pw, (size_t)keep * N}}, only);
            sync();
        }
        cudaFree(x), cudaFree(tmp), cudaFree(out), cudaFree(co);
    }

    // ---- base conversions: jobs x sources x targets
    {
        const std::vector<Pick> v = {d0,
                                     with("PC_TUNE_BCONV_FP=1", [](Tune& t) { t.bconv_fp = 1; }),
                                     with("PC_TUNE_BCONV_FP=2", [](Tune& t) { t.bconv_fp = 2; }),
                                     with("PC_TUNE_BCONV_TC=1", [](Tune& t) { t.bconv_tc = 1; }),
                                     with("PC_TUNE_BCONV_TC=2", [](Tune& t) { t.bconv_tc = 2; }),
                                     with("PC_TUNE_BCONV_TC=4", [](Tune& t) { t.bconv_tc = 4; }),
                                     with("BCONV_TC=2 LOOP=1", [](Tune& t) { t.bconv_tc = 2, t.bconv_loop = 1; }),
                                     with("BCONV_TC=4 LOOP=1", [](Tune& t) { t.bconv_tc = 4, t.bconv_loop = 1; }),
                                     with("PC_TUNE_BCONV_WAVE=14", [](Tune& t) { t.bconv_wave = 14; }),
                                     with("PC_TUNE_BCONV_WAVE=28", [](Tune& t) { t.bconv_wave = 28; }),
                                     with("PC_TUNE_BCONV_WAVE=42", [](Tune& t) { t.bconv_wave = 42; }),
                                     with("PC_TUNE_BCONV_WAVE=56", [](Tune& t) { t.bconv_wave = 56; }),
                                     with("PC_TUNE_BCONV_BIG=7", [](Tune& t) { t.bconv_big = 7; }),
                                     with("PC_TUNE_BCONV_BIG=99", [](Tune& t) { t.bconv_big = 99; }),
                                     with("BCONV_WAVE=28 BCONV_BIG=99", [](Tune& t) { t.bconv_wave = 28, t.bconv_big = 99; }),
                                     with("BCONV_TC05=32", [](Tune& t) { t.bconv_tc = 2, t.bconv_tc05 = 32; }),
                                     with("BCONV_TC05=64", [](Tune& t) { t.bconv_tc = 2, t.bconv_tc05 = 64; })};
        // "fuse": 1 to 14 polynomials a launch, mma.sync in waves, in one wave, and sm_100a's tcgen05 (the others on other cards)
        const std::vector<Pick> vf = {with("BCONV_TC=2", [](Tune& t) { t.spread = 1, t.bconv_tc = 2; }),
                                      with("BCONV_TC=2 LOOP=1", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.bconv_loop = 1; }),
                                      with("BCONV_TC05=16", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.bconv_tc05 = 16; }),
                                      with("BCONV_TC05=32", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.bconv_tc05 = 32; }),
                                      with("BCONV_TC05=64", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.bconv_tc05 = 64; })};
        using S = ConvShape;
        std::vector<S> shapes(std::begin(CONV_SHAPES), std::end(CONV_SHAPES));
        if (family(only, "fuse"))
            for (const S& c : {S{1, 13, 17, 13}, S{1, 13, 30, 13}, S{1, 13, 49, 13}, S{1, 12, 50, 0}})
                for (int k : {1, 2, 4, 8, 14}) shapes.push_back({k, c.ns, c.nt, c.kind, true});
        for (const S& c : shapes) {
            // sources: prime ids [0, ns); targets: [ns, ns + nt)
            std::vector<W> pool;
            auto align = [&] {
                if (pool.size() & 1) pool.push_back(0);
            };
            for (int i = 0; i < c.ns; ++i) pool.push_back(i);
            for (int i = 0; i < c.ns; ++i) pool.push_back(i);
            for (int i = 0; i < c.ns; ++i) {
                uint64_t h = 1;
                for (int k = 0; k < c.ns; ++k)
                    if (k != i) h = h * (P[k] % P[i]) % P[i];
                pool.push_back((W)powm(h, P[i] - 2, P[i]));
            }
            for (int t = 0; t < c.nt; ++t) pool.push_back(t);
            for (int t = 0; t < c.nt; ++t) pool.push_back(c.ns + t);
            for (int i = 0; i < c.ns; ++i)
                for (int t = 0; t < c.nt; ++t) {
                    const uint64_t q = P[c.ns + t];
                    uint64_t h = 1;
                    for (int k = 0; k < c.ns; ++k)
                        if (k != i) h = h * (P[k] % q) % q;
                    pool.push_back((W)h);
                }
            if (c.kind) {
                align();
                for (int i = 0; i < c.ns; ++i) {
                    const double r = 1.0 / (double)P[i];
                    W w[2];
                    memcpy(w, &r, 8);
                    pool.push_back(w[0]), pool.push_back(w[1]);
                }
                for (int t = 0; t < c.nt; ++t) {
                    const uint64_t q = P[c.ns + t];
                    uint64_t h = 1;
                    for (int k = 0; k < c.ns; ++k) h = h * (P[k] % q) % q;
                    pool.push_back((W)h);
                }
                align();
                for (int i = 0; i < c.ns; ++i) {
                    const uint64_t r = (1ull << 59) / P[i];
                    pool.push_back((W)r), pool.push_back((W)(r >> 32));
                }
            }
            align();
            std::vector<BconvJob> jobs;
            for (int j = 0; j < c.jobs; ++j) jobs.push_back({(uint32_t)(j * c.ns), (uint32_t)(j * c.nt), (uint32_t)c.ns, (uint32_t)c.nt, 0, c.kind ? 1u : 0u, 0, 1});
            W* src = dev<W>((size_t)c.jobs * c.ns * N);
            const size_t on = (size_t)c.jobs * c.nt * N;
            W* dst = dev<W>(on);
            fill(src, (size_t)c.jobs * c.ns, c.ns, 2, st);
            BconvArgs a{};
            a.src = src, a.dst = dst, a.jobs = up(jobs), a.pool = up(pool), a.pr = pr, a.njobs = c.jobs, a.max_tgt = c.nt, a.kind = c.kind, a.pad = 1;
            char nm[64];
            snprintf(nm, sizeof nm, "%d x %d -> %d%s", c.jobs, c.ns, c.nt, c.kind ? " exact" : "");
            run_case(c.fuse ? "fuse" : "bconv", nm, (double)c.jobs * (c.ns + c.nt) * N * 4 / 1e9, c.fuse ? vf : v, [] {}, [&] { return bconv::launch<W, MM>(&a, st); }, {{dst, on}}, only);
            // the same conversion between its transforms, as a key switch issues it: inverse, conversion, forward
            if (c.chain()) {
                const size_t sn = (size_t)c.jobs * c.ns * N;
                W* src0 = dev<W>(sn);
                fill(src0, (size_t)c.jobs * c.ns, c.ns, 2, st);
                std::vector<int32_t> ps, pt;
                for (int j = 0; j < c.jobs; ++j) {
                    for (int i = 0; i < c.ns; ++i) ps.push_back(i);
                    for (int i = 0; i < c.nt; ++i) pt.push_back(c.ns + i);
                }
                NttArgs ia{}, fa{};
                ia.fw = fa.fw = dfw, ia.fws = fa.fws = dfws, ia.iw = fa.iw = diw, ia.iws = fa.iws = diws, ia.ninv = fa.ninv = dni, ia.ninvs = fa.ninvs = dnis;
                ia.pr = fa.pr = pr, ia.lazy = fa.lazy = 2, ia.roff = fa.roff = did;
                ia.base = src, ia.rprime = up(ps), ia.nrows = (int)ps.size();
                fa.base = dst, fa.rprime = up(pt), fa.nrows = (int)pt.size();
                std::vector<Pick> vc = {d0,
                                              with("PC_TUNE_CARVEOUT=58", [](Tune& t) { t.carveout = 58; }),
                                              with("PC_TUNE_CARVEOUT=71", [](Tune& t) { t.carveout = 71; }),
                                              with("PC_TUNE_CARVEOUT=86", [](Tune& t) { t.carveout = 86; }),
                                              with("PC_TUNE_CARVEOUT=100", [](Tune& t) { t.carveout = 100; }),
                                              with("PC_TUNE_CARVE_DEP=58", [](Tune& t) { t.carve_dep = 58; }),
                                              with("PC_TUNE_COLS8_INV=32", [](Tune& t) { t.cols8_inv = 32; }),
                                              with("COLS8_INV=32 CARVE_DEP=58", [](Tune& t) { t.cols8_inv = 32, t.carve_dep = 58; }),
                                              with("FP=1 CARVE_DEP=58", [](Tune& t) { t.bconv_fp = 1, t.carve_dep = 58; }),
                                              with("ROWS16=3 FP=2 CARVE_DEP=58", [](Tune& t) { t.rows16 = 3, t.bconv_fp = 2, t.carve_dep = 58; }),
                                              with("SPREAD=1 BCONV_TC=2", [](Tune& t) { t.spread = 1, t.bconv_tc = 2; }),
                                              with("SPREAD=1 BCONV_TC=2 NTT_FP=2", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.ntt_fp = 2; }),
                                              with("SPREAD=2 BCONV_TC=2 NTT_FP=2", [](Tune& t) { t.spread = 2, t.bconv_tc = 2, t.ntt_fp = 2; }),
                                              with("PC_TUNE_BCONV_TC=2", [](Tune& t) { t.bconv_tc = 2; }),
                                              with("BEST", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.ntt_fp = 2, t.ntt_fp_at = 8; }),
                                              with("BEST LOOP=1", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.ntt_fp = 2, t.ntt_fp_at = 8, t.bconv_loop = 1; }),
                                              with("BEST TC05=32", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.ntt_fp = 2, t.ntt_fp_at = 8, t.bconv_tc05 = 32; }),
                                              with("BEST TC05=64", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.ntt_fp = 2, t.ntt_fp_at = 8, t.bconv_tc05 = 64; }),
                                              with("BEST CCOLS", [](Tune& t) { t.spread = 1, t.bconv_tc = 2, t.ntt_fp = 2, t.ntt_fp_at = 8, t.ccols = 9999; }),
                                              with("PDL=0 BCONV_TC=2", [](Tune& t) { t.pdl = 0, t.bconv_tc = 2; }),
                                              with("BCONV_TC=2 CARVE_DEP=58", [](Tune& t) { t.bconv_tc = 2, t.carve_dep = 58; }),
                                              with("PC_TUNE_SPREAD=1", [](Tune& t) { t.spread = 1; }),
                                              with("PC_TUNE_SPREAD=2", [](Tune& t) { t.spread = 2; }),
                                              with("SPREAD=1 SPREAD_KB=132", [](Tune& t) { t.spread = 1, t.spread_kb = 132; }),
                                              with("SPREAD=1 NTT_FP=2", [](Tune& t) { t.spread = 1, t.ntt_fp = 2; }),
                                              with("SPREAD=1 COLS8_INV=32", [](Tune& t) { t.spread = 1, t.cols8_inv = 32; }),
                                              with("PC_TUNE_PDL=0", [](Tune& t) { t.pdl = 0; }),
                                              with("PDL=0 CARVEOUT=71", [](Tune& t) { t.pdl = 0, t.carveout = 71; }),
                                              with("PC_TUNE_PDL=64", [](Tune& t) { t.pdl = 64; }),
                                              with("PDL=0 CARVEOUT=58", [](Tune& t) { t.pdl = 0, t.carveout = 58; }),
                                              with("PDL=0 CARVE_DEP=58", [](Tune& t) { t.pdl = 0, t.carve_dep = 58; }),
                                              with("PDL=64 CARVE_DEP=58", [](Tune& t) { t.pdl = 64, t.carve_dep = 58; }),
                                              with("PDL=0 NTT_FP=2 FP=2", [](Tune& t) { t.pdl = 0, t.ntt_fp = 2, t.bconv_fp = 2; }),
                                              with("PDL=0 NTT_FP=2 FP=2 CARVE_DEP=58", [](Tune& t) { t.pdl = 0, t.ntt_fp = 2, t.bconv_fp = 2, t.carve_dep = 58; })};
                for (const Pick& k : vslab)
                    if (k.set.rfind("SLAB", 0) == 0) vc.push_back(k);
                ConvNttArgs co{};
                co.inv = ia, co.fwd = fa, co.jobs = a.jobs, co.pool = a.pool, co.ns = c.ns, co.nt = c.nt, co.njobs = c.jobs;
                run_case("chain", nm, (double)c.jobs * (4 * c.ns + c.ns + c.nt + 4 * c.nt) * N * 4 / 1e9, vc,
                         [&] { CK(cudaMemcpyAsync(src, src0, sn * 4, cudaMemcpyDeviceToDevice, st)); },
                         [&] {
                             const int rc = tune().slab || tune().ccols ? convntt::launch<W, MM>(&co, st) : -2;
                             return rc != -2 ? rc : ntt::inv<W>(&ia, st) || bconv::launch<W, MM>(&a, st) || ntt::fwd<W>(&fa, st);
                         },
                         {{dst, on, fa.rprime}}, only);  // (the sources' rows are scratch)
                sync();
                cudaFree(src0), cudaFree((void*)ia.rprime), cudaFree((void*)fa.rprime);
            }
            sync();
            cudaFree(src), cudaFree(dst), cudaFree((void*)a.jobs), cudaFree((void*)a.pool);
        }
    }

    // ---- key-switch dots and the CtS / StC stage with stored keys (rows = prime ids 0..KR-1, the last NP + 3 special)
    {
        constexpr int nq = NQ;
        std::vector<int32_t> dof(KR, -1);
        for (int r = 0; r < nq; ++r) dof[r] = r / (nq / DG);
        const int32_t* ddof = up(dof);
        const size_t poly = (size_t)KR * N;
        W* x = dev<W>(4 * 2 * poly);
        W* mu = dev<W>((size_t)4 * DG * poly);
        W* out = dev<W>(8 * 2 * poly);
        fill(x, 4 * 2 * KR, KR, 3, st);
        fill(mu, (size_t)4 * DG * KR, KR, 4, st);
        std::vector<const void*> kb, ka;
        std::vector<uint32_t> kinv;
        uint32_t g = 5;
        for (int i = 0; i + 1 < BABY; ++i, g = g * 5 % (2 * N)) kb.push_back(keyb + i * kwords), ka.push_back(keya + i * kwords), kinv.push_back(g);
        const void* const* dkb = up(kb);
        const void* const* dka = up(ka);
        const uint32_t* dkinv = up(kinv);
        const std::vector<Pick> v1 = {d0,
                                      with("PC_DENSE_DIGITS=0", [](Tune& t) { t.dense = 0; }),
                                      with("PC_DENSE_DIGITS=2", [](Tune& t) { t.dense = 2; }),
                                      with("PC_DENSE_DIGITS=3", [](Tune& t) { t.dense = 3; }),
                                      with("PC_TUNE_DENSE_OCC=1", [](Tune& t) { t.dense_occ = 1; }), with("PC_TUNE_FP_RED=1", [](Tune& t) { t.fp_red = 1; })};
        const std::vector<Pick> vk = {d0, with("PC_TUNE_DENSE_K=4", [](Tune& t) { t.dense_k = 4; }), with("DENSE_K=4 FP_RED=1", [](Tune& t) { t.dense_k = 4, t.fp_red = 1; })};
        std::vector<Pick> vd = v1, vdk = vk;
        for (std::vector<Pick>* l : {&vd, &vdk}) {
            l->push_back(with("PC_TUNE_DOT=11", [](Tune& t) { t.dot = 11; }));
            l->push_back(with("DOT=11 FP_RED=1", [](Tune& t) { t.dot = 11, t.fp_red = 1; }));
        }
        for (int m : {1, 2}) {
            vd.push_back(with(("PC_TUNE_DOT_RUN=" + std::to_string(m)).c_str(), [m](Tune& t) { t.dot_run = m; }));
            vd.push_back(with(("FP_RED=1 DOT_RUN=" + std::to_string(m)).c_str(), [m](Tune& t) { t.dot_run = m, t.fp_red = 1; }));
        }
        struct S {
            int K, first, rows, dig = DG;
        };
        for (const S& c : {S{1, nq, 13}, S{1, 0, 23}, S{1, 0, 38}, S{2, 0, 36}, S{4, 0, 36}, S{1, 0, 6, 1}, S{1, 0, 13, 1}, S{1, 0, 23, 1}, S{1, 0, 13, 2}, S{1, 0, 23, 2}, S{1, 0, 38, 2}}) {
            KsArgs a{};
            a.c1 = x + poly, a.c0 = x, a.modup = mu, a.out0 = out, a.out1 = out + poly, a.kb = dkb, a.ka = dka, a.autok = dkinv, a.rows = did + c.first;
            a.digit_of = ddof, a.pmod = dpm, a.pmods = dpms, a.pr = pr, a.ct_stride = 2 * poly, a.mu_ct_stride = DG * poly, a.mu_digit_stride = poly;
            a.out_ct_stride = 2 * poly, a.key_digit_stride = poly, a.K = c.K, a.R = 1, a.ndig = c.dig, a.c0_mode = 1, a.nq = nq, a.nrows = c.rows;
            run_case(c.K > 1 ? "dotK" : "dot", "K=" + std::to_string(c.K) + ", " + std::to_string(c.rows) + " rows" + (c.dig == DG ? "" : ", " + std::to_string(c.dig) + " digits"),
                     (double)c.rows * N * 4 * (2 * c.dig + c.K * (c.dig + 3)) / 1e9, c.K > 1 ? vdk : vd, [] {},
                     [&] { return fpred::dot<W, MM>(&a, st); }, {{out, 4 * 2 * poly}}, only);
        }
        // a whole small key switch as the library issues it, one digit of ns live primes at nq0 live primes and 4 special
        // ones: inverse ns, conversion, forward, dot, inverse 2 x 4, conversion, forward 2 x nq0 with the ModDown epilogue
        struct Sw {
            int ns, nq0, np;
        };
        for (const Sw& c : {Sw{3, 3, 4}, Sw{5, 5, 6}, Sw{6, 6, 7}, Sw{6, 6, 13}, Sw{7, 7, 8}, Sw{9, 9, 9}, Sw{9, 9, 13}, Sw{11, 11, 13}, Sw{4, 13, 4}, Sw{9, 22, 4}}) {
            const int ns = c.ns, nq0 = c.nq0, np = c.np;
            auto range = [](std::vector<int>& v, int lo, int n) {
                for (int i = 0; i < n; ++i) v.push_back(lo + i);
            };
            auto table = [&](const std::vector<int>& s0, const std::vector<int>& t0) {  // rows are prime ids
                std::vector<W> t;
                for (int q = 0; q < 2; ++q)
                    for (int i : s0) t.push_back(i);
                for (int i : s0) {
                    uint64_t h = 1;
                    for (int k : s0)
                        if (k != i) h = h * (P[k] % P[i]) % P[i];
                    t.push_back((W)powm(h, P[i] - 2, P[i]));
                }
                for (int q = 0; q < 2; ++q)
                    for (int i : t0) t.push_back(i);
                for (int i : s0)
                    for (int j : t0) {
                        uint64_t h = 1;
                        for (int k : s0)
                            if (k != i) h = h * (P[k] % P[j]) % P[j];
                        t.push_back((W)h);
                    }
                auto align = [&] {
                    if (t.size() & 1) t.push_back(0);
                };
                align();  // exact jobs, as the level keys' conversions
                for (int i : s0) {
                    const double d = 1.0 / (double)P[i];
                    W w[2];
                    memcpy(w, &d, 8), t.push_back(w[0]), t.push_back(w[1]);
                }
                for (int j : t0) {
                    uint64_t h = 1;
                    for (int k : s0) h = h * (P[k] % P[j]) % P[j];
                    t.push_back((W)h);
                }
                align();
                for (int i : s0) {
                    const uint64_t c = (1ull << 59) / P[i];
                    t.push_back((W)c), t.push_back((W)(c >> 32));
                }
                align();
                return t;
            };
            constexpr uint32_t ex = 1;
            std::vector<int> live, up_t, sp, q0, dr;
            range(live, 0, ns), range(up_t, ns, nq0 - ns), range(up_t, nq, np), range(sp, nq, np), range(q0, 0, nq0), range(dr, 0, nq0), range(dr, nq, np);
            W* co = dev<W>(poly);
            W* m0 = dev<W>(poly);
            W* cv = dev<W>(2 * poly);
            W* res = dev<W>(2 * poly);
            std::vector<int32_t> d1(KR, -1);
            for (int i : live) d1[i] = 0;
            auto rows = [&](NttArgs& a, const std::vector<int>& id, int parts) {
                std::vector<uint32_t> ro;
                std::vector<int32_t> rp;
                for (int k = 0; k < parts; ++k)
                    for (int i : id) ro.push_back(k * KR + i), rp.push_back(i);
                a.fw = dfw, a.fws = dfws, a.iw = diw, a.iws = diws, a.ninv = dni, a.ninvs = dnis, a.pr = pr, a.lazy = 2, a.snum = 1;
                a.roff = up(ro), a.rprime = up(rp), a.nrows = (int)ro.size();
                if (parts == 2) a.lazy |= NTT_HALVES;
            };
            // the inverse's last pass carries the conversion's factors, as the library's does
            auto scales = [&](const std::vector<int>& s0, int parts) {
                std::vector<W> v, h2;
                for (int k = 0; k < parts; ++k)
                    for (int i : s0) {
                        uint64_t h = N % P[i];
                        for (int j : s0)
                            if (j != i) h = h * (P[j] % P[i]) % P[i];
                        v.push_back((W)powm(h, P[i] - 2, P[i]));
                    }
                for (size_t e = 0; e < v.size(); ++e) h2.push_back((W)(((uint64_t)v[e] << 32) / P[s0[e % s0.size()]]));
                return std::pair<const W*, const W*>{up(v), up(h2)};
            };
            NttArgs i1{}, f1{}, i2{}, f2{};
            rows(i1, live, 1), rows(f1, up_t, 1), rows(i2, sp, 2), rows(f2, q0, 2);
            i1.base = co, i1.src = x + poly, i1.soff = i1.roff, f1.base = m0, i2.base = out;
            const auto e1 = scales(live, 1), e2 = scales(sp, 2);
            i1.es = e1.first, i1.ess = e1.second, i2.es = e2.first, i2.ess = e2.second;
            f2.base = cv, f2.epi = 1, f2.eout = res, f2.ex = out, f2.xnum = 1, f2.es = dpm, f2.ess = dpms;
            BconvArgs b1{}, b2{};
            const std::vector<BconvJob> j1 = {{0, 0, (uint32_t)ns, (uint32_t)up_t.size(), 0, ex, 1, 1}};
            const std::vector<BconvJob> j2 = {{0, 0, (uint32_t)np, (uint32_t)nq0, 0, ex, 1, 1}, {(uint32_t)KR, (uint32_t)KR, (uint32_t)np, (uint32_t)nq0, 0, ex, 1, 1}};
            b1.src = co, b1.dst = m0, b1.jobs = up(j1), b1.pool = up(table(live, up_t)), b1.pr = pr, b1.njobs = 1, b1.max_tgt = (int)up_t.size(), b1.kind = ns <= 4 ? ns : 0;
            b2.src = out, b2.dst = cv, b2.jobs = up(j2), b2.pool = up(table(sp, q0)), b2.pr = pr, b2.njobs = 2, b2.max_tgt = nq0, b2.kind = np <= 4 ? np : 0;
            KsArgs a{};
            std::vector<uint32_t> dru(dr.begin(), dr.end());
            a.c1 = x + poly, a.c0 = x, a.modup = m0, a.out0 = out, a.out1 = out + poly, a.kb = dkb, a.ka = dka, a.autok = dkinv, a.rows = up(dru);
            a.digit_of = up(d1), a.pmod = dpm, a.pmods = dpms, a.pr = pr, a.ct_stride = 2 * poly, a.mu_ct_stride = poly, a.mu_digit_stride = poly;
            a.out_ct_stride = 2 * poly, a.key_digit_stride = poly, a.K = 1, a.R = 1, a.ndig = 1, a.c0_mode = 1, a.nq = nq, a.nrows = (int)dru.size();
            const double gb = 4.0 * N * (5.0 * ns + 5.0 * up_t.size() + 6.0 * dr.size() + 5.0 * 2 * np + 6.0 * 2 * nq0) / 1e9;
            auto conv = [&](const NttArgs& i, const BconvArgs& b, const NttArgs& f, int n, int nt) {
                ConvNttArgs o{};
                o.inv = i, o.fwd = f, o.jobs = b.jobs, o.pool = b.pool, o.ns = n, o.nt = nt, o.njobs = b.njobs;
                const int rc = convntt::launch<W, MM>(&o, st);
                return rc != -2 ? rc : ntt::inv<W>(&i, st) || bconv::launch<W, MM>(&b, st) || ntt::fwd<W>(&f, st);
            };
            KsStepsArgs up{}, down{};
            auto fill_c = [&](ConvNttArgs& o, const NttArgs& i, const BconvArgs& b, const NttArgs& f, int n, int nt) {
                o.inv = i, o.fwd = f, o.jobs = b.jobs, o.pool = b.pool, o.ns = n, o.nt = nt, o.njobs = b.njobs;
            };
            fill_c(up.c, i1, b1, f1, ns, (int)up_t.size()), fill_c(down.c, i2, b2, f2, np, nq0);
            up.ks.ks = a, up.ks.key.q_top = -1, up.ks.key.nregen = KEY_STORED, up.md = i2;
            auto step = [&](KsStepsArgs& v, int which) { return v.steps = which, ksmid::launch<W, MM>(&v, st); };
            run_case("switch", std::to_string(ns) + " of " + std::to_string(nq0) + " primes, " + std::to_string(np) + " special", gb, vsw, [] {},
                     [&] {
                         if (tune().ks_steps)
                             return step(up, KS_STEP_FIRST | KS_STEP_SLAB) || step(up, KS_STEP_MIDDLE | KS_STEP_MD) || step(down, KS_STEP_SLAB | KS_STEP_LAST);
                         return conv(i1, b1, f1, ns, (int)up_t.size()) || fpred::dot<W, MM>(&a, st) || conv(i2, b2, f2, np, nq0);
                     },
                     {{res, 2 * poly}}, only);
            sync();
            cudaFree(co), cudaFree(m0), cudaFree(cv), cudaFree(res);
        }
        // the stage; plaintexts of 4096 distinct words per row
        constexpr int PTW = 4096;
        W* pt = dev<W>((size_t)BABY * poly);
        fill(pt, (size_t)BABY * KR, KR, 5, st);  // rows of N words cut to PTW below: any word below the row's prime
        std::vector<const void*> pts;
        for (int i = 0; i < BABY; ++i) pts.push_back(pt + i * poly);
        const void* const* dpts = up(pts);
        constexpr int BITS = 28, RW = N / 32 * BITS + 4;
        std::vector<const void*> pb, pa;
        uint32_t* pk = dev<uint32_t>((size_t)2 * (BABY - 1) * DG * KR * RW);
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i + 1 < BABY; ++i) {
                uint32_t* o = pk + (size_t)(h * (BABY - 1) + i) * DG * KR * RW;
                pack_k<<<dim3(RW / 256 + 1, DG * KR), 256, 0, st>>>(o, (h ? keya : keyb) + i * kwords, BITS, RW);
                (h ? pa : pb).push_back(o);
            }
        const void* const* dpb = up(pb);
        const void* const* dpa = up(pa);
        CK(cudaGetLastError());
        // dots over seeded keys (packed b, `a` regenerated; ks_dot_regen, ks_dot_key / _seg, and with R rotations summed)
        if (family(only, "rdot")) {
            std::vector<uint32_t> sd(8 * BABY);
            for (size_t i = 0; i < sd.size(); ++i) sd[i] = (uint32_t)(i * 2654435761u + 12345u);
            const uint32_t* dsd = up(sd);
            std::vector<const void*> sp;
            for (int i = 0; i + 1 < BABY; ++i) sp.push_back(dsd + 8 * i);
            const void* const* dsp = up(sp);
            std::vector<Pick> vq = {d0};
            for (int m : {11, 12, 13}) vq.push_back(with(("PC_TUNE_DOT=" + std::to_string(m)).c_str(), [m](Tune& t) { t.dot = m; }));
            vq.push_back(with("DOT=12 DOT_KB=96", [](Tune& t) { t.dot = 12, t.dot_kb = 96; }));
            vq.push_back(with("DOT=11 FP_RED=1", [](Tune& t) { t.dot = 11, t.fp_red = 1; }));
            struct Rd { const char* n; int K, R, rows; bool sum, regen; };
            for (const Rd& c : {Rd{"regenerated", 1, 1, 14, false, true}, Rd{"regenerated", 1, 1, 38, false, true}, Rd{"regenerated", 2, 1, 14, false, true}, Rd{"regenerated", 2, 1, 38, false, true},
                                Rd{"regenerated", 4, 1, 38, false, true}, Rd{"key table", 1, 1, 14, false, false}, Rd{"key table", 1, 4, 38, false, false}, Rd{"summed", 1, 14, 38, true, false},
                                Rd{"summed", 2, 14, 38, true, false}, Rd{"summed", 4, 14, 38, true, false}}) {
                KsKeyArgs k{};
                KsArgs& a = k.ks;
                a.c1 = x + poly, a.c0 = x, a.modup = mu, a.out0 = out, a.out1 = out + poly, a.ka = dka, a.autok = dkinv, a.rows = did, a.digit_of = ddof, a.pmod = dpm, a.pmods = dpms;
                a.pr = pr, a.ct_stride = 2 * poly, a.mu_ct_stride = DG * poly, a.mu_digit_stride = poly, a.out_ct_stride = 2 * poly, a.out_rot_stride = 2 * poly, a.key_digit_stride = poly;
                a.K = c.K, a.R = c.R, a.ndig = DG, a.c0_mode = 1 | (c.sum ? KS_SUM : 0), a.nq = nq, a.nrows = c.rows;
                k.key.kb = dpb, k.key.seed = (const uint32_t* const*)dsp, k.key.row_words = RW, k.key.bits = BITS, k.key.q_top = -1, k.key.srows = KR, k.key.nregen = DG;
                KsRegenArgs g{};
                g.ks = a, g.seed = dsd, g.key = k.key;
                run_case("rdot", std::string(c.n) + ", K=" + std::to_string(c.K) + ", R=" + std::to_string(c.R) + ", " + std::to_string(c.rows) + " rows",
                         (double)c.rows * N * 4 * (c.R * (DG * BITS / 32.0 + c.K * (DG + 1)) + 2.0 * c.K * (c.sum ? 1 : c.R)) / 1e9, vq, [] {},
                         [&] { return c.regen ? fpred::regen<W, MM>(&g, st) : fpred::key<W, MM>(&k, st); }, {{out, 8 * 2 * poly}}, only);
            }
        }
        std::vector<Pick> v = v1;
        v.push_back(with("PC_TUNE_STAGE_G1=1", [](Tune& t) { t.stage_g1 = 1; }));
        for (int m : {1, 2, 11, 12, 13, 14}) v.push_back(with(("PC_TUNE_STAGE=" + std::to_string(m)).c_str(), [m](Tune& t) { t.stage = m; }));
        for (int m : {11, 12}) v.push_back(with(("STAGE=" + std::to_string(m) + " FP_RED=1").c_str(), [m](Tune& t) { t.stage = m, t.fp_red = 1; }));
        v.push_back(with("28-bit keys (bench only)", [](Tune& t) { t.key_pack = 1; }));
        for (int form = 0; form < 4; ++form) {  // sparse-input stage 0 on 64 rows; one and two giant steps on 60; two on 18 (StC)
            const int rows = form == 3 ? 18 : form ? 60 : KR, G = form >= 2 ? 2 : 1, B = form >= 2 ? 8 : BABY;
            CtsArgs a{};
            a.x = x, a.modup = mu, a.res = out, a.kb = dkb, a.ka = dka, a.kinv = dkinv, a.pts = dpts, a.rows = did, a.digit_of = ddof, a.pmod = dpm, a.pmods = dpms, a.pr = pr;
            a.ct_stride = 2 * poly, a.part_stride = poly, a.mu_ct_stride = DG * poly, a.mu_digit_stride = poly, a.key_digit_stride = poly;
            a.K = 1, a.B = B, a.G = G, a.npts = BABY, a.ndig = DG, a.nq = nq, a.nlive = nq, a.ptw = N, a.pt_prow = nq, a.enc = PTW - 1, a.nrows = rows, a.kmax = 1;
            a.x0 = form == 0 ? x + 2 * poly : nullptr;
            const double gb = (double)rows * N * 4 * ((B - 1) * (2 * DG + DG + 1) + 2 + 2 * G) / 1e9;
            run_case("stage", std::string(form == 0 ? "sparse input, " : "") + std::to_string(B) + "x" + std::to_string(G) + ", " + std::to_string(rows) + " rows", gb, v, [] {},
                     [&] {
                         if (!tune().key_pack) return fpred::stage<W, MM>(&a, st);
                         CtsRegenArgs r{};
                         r.cts = a, r.cts.kb = dpb, r.cts.ka = dpa, r.cts.ngrp = 1;
                         r.key.bits = BITS, r.key.row_words = RW, r.key.srows = KR, r.key.q_top = -1;
                         if (a.x0) cts::launch_w<MM, true>(r, st);
                         else cts::launch_w<MM, false>(r, st);
                         return (int)cudaGetLastError();
                     },
                     {{out, 4 * 2 * poly}}, only);
        }
        // the same stages at K = 2 and 4 (batched refreshes): the library's default is two ciphertexts per thread group
        std::vector<Pick> vsk = {d0};
        for (int m : {11, 12, 21, 22, 23, 41, 42, 44}) vsk.push_back(with(("PC_TUNE_STAGE_K=" + std::to_string(m)).c_str(), [m](Tune& t) { t.stage_k = m; }));
        for (int m : {11, 22, 42}) vsk.push_back(with(("STAGE_K=" + std::to_string(m) + " FP_RED=1").c_str(), [m](Tune& t) { t.stage_k = m, t.fp_red = 1; }));
        for (int K : {2, 3, 4})
            for (int form = 0; form < 4; ++form) {
                if (K == 3 && form != 2) continue;
                const int rows = form == 3 ? 18 : form ? 60 : KR, G = form >= 2 ? 2 : 1, B = form >= 2 ? 8 : BABY;
                CtsArgs a{};
                a.x = x, a.modup = mu, a.res = out, a.kb = dkb, a.ka = dka, a.kinv = dkinv, a.pts = dpts, a.rows = did, a.digit_of = ddof, a.pmod = dpm, a.pmods = dpms, a.pr = pr;
                a.ct_stride = 2 * poly, a.part_stride = poly, a.mu_ct_stride = DG * poly, a.mu_digit_stride = poly, a.key_digit_stride = poly;
                a.K = K, a.B = B, a.G = G, a.npts = BABY, a.ndig = DG, a.nq = nq, a.nlive = nq, a.ptw = N, a.pt_prow = nq, a.enc = PTW - 1, a.nrows = rows;
                a.x0 = form == 0 ? x : nullptr, a.kmax = form == 0 ? 1 : 2;
                const double gb = (double)rows * N * 4 * ((B - 1) * (2 * DG + K * (DG + 1)) + K * (2 + 2 * G)) / 1e9;
                run_case("stgK", "K=" + std::to_string(K) + (form == 0 ? ", sparse input, " : ", ") + std::to_string(B) + "x" + std::to_string(G) + ", " + std::to_string(rows) + " rows", gb, vsk, [] {},
                         [&] { return fpred::stage<W, MM>(&a, st); }, {{out, (size_t)K * G * 2 * poly}}, only);
            }
        // stages over regenerated keys (packed b, 6 digits) at K = 1, 2, 4: StC (4 giant steps, every digit regenerated; 18 and 10
        // rows), CtS (2 regenerated, 4 read), a sparse-input stage. "split": one launch per ciphertext (PC_LT_SPLIT=1)
        if (family(only, "rqK")) {
            constexpr int D6 = 6;
            W* mu6 = dev<W>((size_t)4 * D6 * poly);
            W* o6 = dev<W>((size_t)4 * 4 * 2 * poly);
            fill(mu6, (size_t)4 * D6 * KR, KR, 21, st);
            std::vector<uint32_t> sd(8 * BABY);
            for (size_t i = 0; i < sd.size(); ++i) sd[i] = (uint32_t)(i * 2654435761u + 12345u);
            const uint32_t* dsd = up(sd);
            std::vector<const void*> sp, p32;
            for (int i = 0; i + 1 < BABY; ++i) sp.push_back(dsd + 8 * i);
            for (int i = 0; i < 32; ++i) p32.push_back(pt + (size_t)(i % BABY) * poly);
            const void* const* dsp = up(sp);
            const void* const* dp32 = up(p32);
            std::vector<int> d6(KR, 0);
            for (int i = 0; i < nq; ++i) d6[i] = i / 8;
            const int* dd6 = up(d6);
            std::vector<Pick> vr = {d0};
            vr.push_back(with("split (PC_LT_SPLIT=1)", [](Tune& t) { t.key_pack = 2; }));
            for (int m : {2, 4})
                for (int c : {0, 1}) vr.push_back(with(("RQ_G=1 RQ_K=" + std::to_string(m) + (c ? " PC_TUNE_RQ_OCC=1" : "")).c_str(), [m, c](Tune& t) { t.rq_k = m, t.rq_occ = c, t.rq_g = 1; }));
            vr.push_back(with("RQ_K=4 RQ_OCC=1", [](Tune& t) { t.rq_k = 4, t.rq_occ = 1; }));
            vr.push_back(with("RQ_G=1 RQ_K=4 FP_RED=1", [](Tune& t) { t.rq_k = 4, t.rq_g = 1, t.fp_red = 1; }));
            struct Sh { const char* n; int rows, B, G, npts, nreg; bool x0; };
            for (const Sh& h : {Sh{"StC", 18, 8, 4, 32, 99, false}, Sh{"StC", 10, 8, 4, 32, 99, false}, Sh{"CtS", 60, 8, 2, 16, 2, false}, Sh{"CtS all regenerated", 60, 8, 2, 16, 99, false}, Sh{"sparse input", 64, 15, 1, 15, 2, true}})
                for (int K : {1, 2, 4}) {
                    CtsRegenArgs r{};
                    CtsArgs& a = r.cts;
                    a.x = x, a.modup = mu6, a.res = o6, a.ka = dka, a.kinv = dkinv, a.pts = dp32, a.rows = did, a.digit_of = dd6, a.pmod = dpm, a.pmods = dpms, a.pr = pr;
                    a.ct_stride = 2 * poly, a.part_stride = poly, a.mu_ct_stride = D6 * poly, a.mu_digit_stride = poly, a.key_digit_stride = poly;
                    a.B = h.B, a.npts = h.npts, a.ndig = D6, a.nq = nq, a.nlive = nq, a.ptw = N, a.pt_prow = nq, a.enc = PTW - 1, a.nrows = h.rows;
                    a.x0 = h.x0 ? x : nullptr;
                    r.key.kb = dpb, r.key.seed = (const uint32_t* const*)dsp, r.key.row_words = RW, r.key.bits = BITS, r.key.q_top = -1, r.key.srows = KR, r.key.nregen = h.nreg;
                    const double gb = (double)h.rows * N * 4 * ((h.B - 1) * (D6 * BITS / 32.0 + max(0, D6 - h.nreg) + K * (D6 + 1)) + K * (2 + 2 * h.G)) / 1e9;
                    const size_t ct = 2 * poly;
                    run_case("rqK", std::string(h.n) + " " + std::to_string(h.B) + "x" + std::to_string(h.G) + ", " + std::to_string(h.rows) + " rows, K=" + std::to_string(K), gb,
                             K == 1 ? std::vector<Pick>{d0} : vr, [] {},
                             [&] {
                                 // giant pair l at 8 l cts, ciphertext c at 2 c inside it (LtStage's layout at k_max = 4)
                                 auto go = [&](int c, int k, int j, int g) {
                                     CtsRegenArgs q = r;
                                     q.cts.x = x + c * ct, q.cts.modup = mu6 + (size_t)c * D6 * poly, q.cts.x0 = h.x0 ? x + c * ct : nullptr;
                                     q.cts.res = o6 + (size_t)(8 * (j / 2) + c * min(2, h.G)) * ct, q.cts.pts = dp32 + j * h.B, q.cts.npts = h.npts - j * h.B;
                                     q.cts.K = k, q.cts.G = g, q.cts.kmax = k > 1 ? 2 : 1, q.cts.pair_cts = g > 2 ? 8 : 0;
                                     return fpred::stage_regen<W, MM>(&q, st);
                                 };
                                 int rc = 0;
                                 if (K == 1 || (tune().rq_k && tune().rq_g <= h.G)) return go(0, K, 0, h.G);
                                 if (tune().key_pack == 2) {
                                     for (int c = 0; c < K; ++c) rc |= go(c, 1, 0, h.G);
                                     return rc;
                                 }
                                 for (int j = 0; j < h.G; j += 2) rc |= go(0, K, j, min(2, h.G - j));
                                 return rc;
                             },
                             {{o6, (size_t)4 * 4 * 2 * poly}}, only);
                }
            sync();
            cudaFree(mu6), cudaFree(o6);
        }
        sync();
        for (void* p : {(void*)x, (void*)mu, (void*)out, (void*)pt, (void*)pk, (void*)keya, (void*)keyb}) cudaFree(p);
    }

    // ---- streamed weights: n terms on L rows
    {
        const int n = PC_COEFF_MAXT, LM = 9;
        std::vector<float> f((size_t)n * N);
        uint32_t z = 1;
        for (float& v : f) z = z * 1664525u + 1013904223u, v = ((int32_t)z) * 1e-9f;
        const float* df = up(f);
        W* ct = dev<W>((size_t)n * 2 * LM * N);
        fill(ct, (size_t)n * 2 * LM, LM, 6, st);
        W* scr = dev<W>((size_t)n * LM * N);
        W* out = dev<W>((size_t)2 * LM * N);
        unsigned long long* ovf = dev<unsigned long long>(1);
        const std::vector<Pick> v = {d0, with("PC_TUNE_COEFF_LZ=1", [](Tune& t) { t.coeff_lz = 1; }), with("PC_TUNE_COEFF_LZ=2", [](Tune& t) { t.coeff_lz = 2; }), with("COEFF_LZ=2 PDL=0", [](Tune& t) { t.coeff_lz = 2, t.pdl = 0; }),
                                     with("PC_TUNE_NTT_FP=2", [](Tune& t) { t.ntt_fp = 2; }), with("PC_TUNE_NTT_FP=3", [](Tune& t) { t.ntt_fp = 3; }),
                                     with("NTT_FP=2 NTT_FP_OCC=1", [](Tune& t) { t.ntt_fp = 2, t.ntt_fp_occ = 1; })};
        for (int L : {6, 8, 9})
            for (int acc = 0; acc < (L == 6 ? 2 : 1); ++acc) {
                CoeffArgs a{};
                a.scratch = scr, a.out = out, a.fw = dfw, a.fws = dfws, a.pr = pr, a.overflow = ovf, a.part_stride = (uint64_t)LM * N, a.scale = 1.3e13, a.n = n, a.L = L;
                a.accumulate = acc, a.lazy = 2;
                for (int i = 0; i < n; ++i) a.rows[i] = df + (size_t)i * N, a.ct[i] = ct + (size_t)i * 2 * LM * N;
                run_case("weight", "32 terms, " + std::to_string(L) + " rows" + (acc ? ", add" : ""), (double)n * N * 4 * L * (1 + 2 + 2) / 1e9, v, [] {},
                         [&] { return coeffrows::launch<W, MM>(&a, st); }, {{out, (size_t)2 * LM * N}}, only);
            }
    }

    // ---- 8 weight sums over the same 32 term ciphertexts: one launch pair per sum, against launches of several (terms x sums)
    {
        const int n = PC_COEFF_MAXT, S = 8, LM = 9;
        std::vector<float> f((size_t)n * S * N);
        uint32_t z = 7;
        for (float& v : f) z = z * 1664525u + 1013904223u, v = ((int32_t)z) * 1e-9f;
        for (int r = 0; r < n * S; ++r) {  // rows of real slot values, which may be stored as halves
            float* v = &f[(size_t)r * N];
            v[N / 2] = 0;
            for (int i = 1; i < N / 2; ++i) v[N - i] = -v[i];
        }
        const float* df = up(f);
        W* ct = dev<W>((size_t)n * 2 * LM * N);
        fill(ct, (size_t)n * 2 * LM, LM, 6, st);
        W* scr = dev<W>((size_t)2 * PC_COEFF_MAXR * LM * N);  // two for op PIPE
        int turn = 0;
        W* out = dev<W>((size_t)S * 2 * LM * N);
        W* kept = dev<W>((size_t)n * S * LM * N);
        W* halves = dev<W>((size_t)n * S * LM * N / 2);
        unsigned long long* ovf = dev<unsigned long long>(1);
        struct Way { int terms, sums, integer, stored, bulk = 0, rows = 0, pipe = 0, dot = 0; };  // stored: 1 = whole rows, 2 = halves
        std::vector<Way> ways = {{0, 0, 0, 0}};
        for (int i = 0; i < 3; ++i)  // integer: 1 = PC_TUNE_COEFF_INT, 2 = PC_TUNE_NTT_FP=2
            for (Way w : {Way{32, 1, i, 0}, Way{16, 1, i, 0}, Way{32, 2, i, 0}, Way{16, 2, i, 0}, Way{16, 4, i, 0}, Way{8, 4, i, 0}, Way{8, 8, i, 0}}) ways.push_back(w);
        for (Way w : {Way{32, 1, 0, 1}, Way{32, 2, 0, 1}, Way{16, 4, 0, 1}, Way{8, 8, 0, 1}}) ways.push_back(w);
        for (Way w : {Way{16, 4, 0, 0}, Way{16, 4, 1, 0}, Way{8, 4, 1, 0}, Way{8, 8, 0, 0}, Way{8, 8, 1, 0}, Way{16, 2, 1, 0}, Way{32, 2, 0, 0}})
            for (int rows : {1, 2}) w.bulk = 99, w.rows = rows, ways.push_back(w);
        for (Way w : {Way{16, 4, 0, 0, 0, 2}, Way{8, 4, 1, 0, 0, 2}, Way{16, 4, 0, 0, 99, 0}, Way{8, 4, 1, 0, 99, 0}, Way{16, 4, 0, 0, 3, 2}, Way{8, 4, 1, 0, 3, 2}}) ways.push_back(w);
        for (Way w : {Way{16, 4, 0, 0}, Way{8, 8, 0, 0}, Way{8, 4, 1, 0}, Way{16, 4, 1, 0}, Way{32, 2, 0, 0}, Way{16, 2, 0, 0}})
            for (int rows : {1, 2}) w.bulk = 99, w.rows = rows, w.pipe = 1, ways.push_back(w);
        for (int half : {1, 2})
            for (int dot : {0, 1})
                for (Way w : {Way{16, 4, 0, half}, Way{8, 8, 0, half}, Way{32, 2, 0, half}})
                    if (half == 2 || dot) w.dot = dot, ways.push_back(w);
        std::vector<Pick> v;
        for (size_t i = 0; i < ways.size(); ++i) {
            const Way w = ways[i];
            char nm[64];
            if (!w.terms) snprintf(nm, sizeof nm, "one by one, COEFF_LZ=1");
            else snprintf(nm, sizeof nm, "%s%dx%d%s", w.stored == 2 ? "halves " : w.stored ? "stored " : "", w.terms, w.sums, w.integer == 2 ? " NTT_FP=2" : w.integer ? " INT" : "");
            if (w.bulk || w.rows) snprintf(nm + strlen(nm), sizeof nm - strlen(nm), " BULK=%d ROWS=%d", w.bulk, w.rows);
            if (w.pipe || w.dot) snprintf(nm + strlen(nm), sizeof nm - strlen(nm), w.pipe ? " PIPE" : " DOT=1");
            Pick p{nm, def};
            p.t.coeff_dot = w.dot;
            p.t.coeff_lz = 1, p.t.coeff_int = w.integer == 1, p.t.ntt_fp = w.integer == 2 ? 2 : 0, p.t.coeff_bulk = w.bulk, p.t.coeff_bulk_rows = w.rows, p.t.key_pack = (int)i;  // key_pack: the way (unused by these kernels)
            v.push_back(p);
        }
        for (int L : {5, 6, 8, 9}) {
            CoeffManyArgs b{};
            b.scratch = scr, b.fw = dfw, b.fws = dfws, b.pr = pr, b.overflow = ovf, b.part_stride = (uint64_t)LM * N, b.scale = 1.3e13, b.L = L, b.lazy = 2;
            for (int k = 0; k < S; ++k) {  // the stored rows
                b.op = PC_COEFF_EXPAND, b.n = n, b.m = 1;
                for (int i = 0; i < n; ++i) b.rows[i] = df + (size_t)(k * n + i) * N, b.outs[i] = kept + (size_t)(k * n + i) * L * N;
                if (coeffmany::launch<W, MM>(&b, st)) printf("store refused\n"), ++bad;
                for (int i = 0; i < n; ++i) b.outs[i] = (void*)((uintptr_t)(halves + (size_t)(k * n + i) * L * (N / 2)) | PC_COEFF_HALF);
                if (coeffmany::launch<W, MM>(&b, st)) printf("store refused\n"), ++bad;
            }
            run_case("sums", "8 sums, " + std::to_string(L) + " rows", (double)S * n * N * 4 * L * 5 / 1e9, v, [] {},
                     [&] {
                         const Way w = ways[tune().key_pack];
                         int rc = 0;
                         if (!w.terms) {
                             for (int k = 0; k < S; ++k) {
                                 CoeffArgs a{};
                                 a.scratch = scr, a.out = out + (size_t)k * 2 * LM * N, a.fw = dfw, a.fws = dfws, a.pr = pr, a.overflow = ovf;
                                 a.part_stride = b.part_stride, a.scale = b.scale, a.n = n, a.L = L, a.lazy = 2;
                                 for (int i = 0; i < n; ++i) a.rows[i] = df + (size_t)(k * n + i) * N, a.ct[i] = ct + (size_t)i * 2 * LM * N;
                                 rc |= coeffrows::launch<W, MM>(&a, st);
                             }
                             return rc;
                         }
                         for (int t0 = 0; t0 < n; t0 += w.terms)
                             for (int k0 = 0; k0 < S; k0 += w.sums) {
                                 CoeffManyArgs a = b;
                                 if (w.pipe) a.scratch = scr + (size_t)(turn ^= 1) * PC_COEFF_MAXR * LM * N;
                                 a.op = w.stored ? PC_COEFF_DOT : w.pipe ? PC_COEFF_PIPE : PC_COEFF_SUM, a.n = w.terms, a.m = w.sums, a.accumulate = t0 > 0;
                                 for (int i = 0; i < w.terms; ++i) a.ct[i] = ct + (size_t)(t0 + i) * 2 * LM * N;
                                 for (int k = 0; k < w.sums; ++k) {
                                     a.outs[k] = out + (size_t)(k0 + k) * 2 * LM * N;
                                     for (int i = 0; i < w.terms; ++i) {
                                         const size_t row = (size_t)(k0 + k) * n + t0 + i;
                                         a.rows[k * w.terms + i] = w.stored == 2 ? (const void*)((uintptr_t)(halves + row * L * (N / 2)) | PC_COEFF_HALF) : w.stored ? (const void*)(kept + row * L * N) : (const void*)(df + row * N);
                                     }
                                 }
                                 rc |= coeffmany::launch<W, MM>(&a, st);
                             }
                         return rc;
                     },
                     {{out, (size_t)S * 2 * LM * N}}, only);
        }
    }

    // ---- the matrix products' own kernels (all but the digit GEMMs) at the Llama prefill's shapes
    {
        const std::vector<Pick> vp = {with("pcmm.cuh", [](Tune&) {}), with("PC_TUNE_PCMM=1", [](Tune& t) { t.pcmm = 1; })}, vc = {with("ccmm.cuh", [](Tune&) {}), with("PC_TUNE_CCMM=1", [](Tune& t) { t.ccmm = 1; })};
        constexpr int NPR = 5;
        // [prime][n] tables and companions: the first n words of a prime's 2^16 table are its table at degree n
        auto table_at = [&](const std::vector<W>& w, int n, bool inv) {
            std::vector<W> t, c;
            for (int i = 0; i < NPR; ++i) {
                const uint64_t p = P[i], ni = powm(n, p - 2, p);
                for (int k = 0; k < n; ++k) {
                    const uint64_t x = w[(size_t)i * N + k];
                    t.push_back((W)x), c.push_back(shp(k == 0 && inv ? w[(size_t)i * N + 1] * ni % p : x, p));
                }
            }
            t.insert(t.end(), c.begin(), c.end());
            return (const W*)up(t);
        };
        const W* tw3;  // KS_FWD: [3][4096] twiddles, their companions right behind
        {
            std::vector<W> t, c;
            for (int i = 0; i < 3; ++i)
                for (int k = 0; k < 4096; ++k) t.push_back(fw[(size_t)i * N + k]), c.push_back(shp(fw[(size_t)i * N + k], P[i]));
            t.insert(t.end(), c.begin(), c.end());
            tw3 = up(t);
        }
        struct Tw { int n; const W *f, *i; };
        std::vector<Tw> tw;
        for (int n : {64, 4096, 8192, N}) tw.push_back({n, table_at(fw, n, false), table_at(iw, n, true)});
        const size_t big = (size_t)20 * 16 * N;  // the largest buffer: 20 x 16 rows
        W* x = dev<W>(big);
        W* y = dev<W>(big);
        W* z = dev<W>((size_t)2 * 128 * 40 * 8192);
        auto residues = [&](W* b, size_t rows) {  // below every prime used here (P falls)
            for (size_t r = 0; r < rows; r += 1024) fill_k<<<dim3(N / 256, (unsigned)std::min(rows - r, (size_t)1024)), 256, 0, st>>>(b + r * N, pr + NPR - 1, 1, 21 + (uint32_t)r);
        };
        auto setp = [&](auto& a, int np) {
            for (int i = 0; i < np; ++i) a.p[i] = (uint32_t)P[i], a.mu[i] = (uint64_t)(((u128)1 << 64) / P[i]);
            for (int i = 0; i < 4; ++i) a.c[i] = (uint32_t)(powm(P[(i + 1) % np], P[i] - 2, P[i]));
        };
        auto go = [&](const char* fam, const std::string& nm, size_t in, size_t outw, const std::vector<Pick>& v, auto a, auto f, W* o, bool in_place) {
            run_case(fam, nm, (double)(in + outw) * 4 / 1e9, v, [&, in_place] { if (in_place) residues(o, (outw + N - 1) / N); }, [&] { return f(&a, st); }, {{o, outw}}, only);
        };
        for (int e = 0; e < 2; ++e) {
            const int np = e ? 5 : 3, digits = e ? 4 : 2;
            const char* fam = e ? "ccmm" : "pcmm";
            for (int big_ring = 1; big_ring >= 0; --big_ring) {
                const int n = big_ring ? N : e ? 8192 : 4096, polys = e ? (big_ring ? 16 : 128) : (big_ring ? 1 : 512), outs = e ? polys : big_ring ? 1 : 16;
                const std::string at = " n " + std::to_string(n);
                const size_t D = (size_t)digits * np * polys * n, ACC = (size_t)2 * np * outs * n, X = (size_t)digits * polys * n, R = (size_t)2 * digits * outs * n;
                const Tw* t = nullptr;
                for (auto& q : tw)
                    if (q.n == n) t = &q;
                residues(z, (size_t)2 * 128 * 40 * 8192 / N);
                auto one = [&](auto a, auto f, const std::vector<Pick>& v, auto NTT_, auto INTT_, auto DIG_, auto MAC_, auto DOWN_) {
                    setp(a, np);
                    a.n = n;
                    const auto base = a;
                    // (inputs below every prime: rows of the smallest)
                    residues(y, (X + N - 1) / N);
                    a.op = DIG_, a.count = polys, a.x = x, a.y = y;
                    if constexpr (sizeof(a) == sizeof(CcmmArgs)) a.s[0] = (int64_t)polys * n, a.s[1] = n;
                    go(fam, "digits" + at, X, D, v, a, f, x, false);
                    a = base, a.op = NTT_, a.count = digits * np * polys, a.i0 = polys, a.i1 = np, a.x = x, a.tw = t->f, a.z = t->f + (size_t)NPR * n;
                    if (!e) a.i1 = 0;
                    go(fam, "ntt" + at, D, D, v, a, f, x, true);
                    a = base, a.op = MAC_, a.count = polys, a.i0 = outs, a.i1 = polys / outs, a.y = y, a.z = z, a.x = x;
                    residues(y, (D + N - 1) / N);
                    go(fam, "mac" + at, 3 * D, ACC, v, a, f, x, false);
                    a = base, a.op = INTT_, a.count = 2 * np * outs, a.i0 = outs, a.i1 = e ? np : 0, a.x = x, a.tw = t->i, a.z = t->i + (size_t)NPR * n;
                    for (int i = 0; i < np; ++i) a.c[i] = (uint32_t)powm(n, P[i] - 2, P[i]);
                    go(fam, "intt" + at, ACC, ACC, v, a, f, x, true);
                    a = base, a.op = DOWN_, a.count = outs, a.i0 = outs, a.y = y, a.x = x;
                    go(fam, "down" + at, ACC, R, v, a, f, x, false);
                };
                if (!e && !big_ring) {
                    // the whole pack-back key switch up to its inverse transforms: launch by launch, then g pieces a block
                    std::vector<Pick> v = {with("pcmm.cuh", [](Tune&) {}), with("PC_TUNE_PCMM=1", [](Tune& t) { t.pcmm = 1; })};
                    for (int g : {2, 4, 8, 16}) v.push_back(with(("PC_TUNE_PCMM_KS=" + std::to_string(g)).c_str(), [g](Tune& t) { t.pcmm = 1, t.pcmm_ks = g; }));
                    residues(y, (X + N - 1) / N);
                    PcmmArgs a{};
                    setp(a, 3), a.n = n;
                    W* acc = dev<W>(ACC);
                    run_case("pcmm", "key switch n 4096", (double)(X + 3 * D + ACC) * 4 / 1e9, v, [] {}, [&] {
                        const int g = tune().pcmm_ks;
                        PcmmArgs b = a, c = a;
                        c.op = PCMM_INTT, c.count = 6 * outs, c.i0 = outs, c.x = acc, c.tw = t->i, c.z = t->i + (size_t)NPR * n;
                        for (int i = 0; i < 3; ++i) c.c[i] = (uint32_t)powm(n, P[i] - 2, P[i]);
                        if (g) {
                            b.op = PCMM_KS_FWD, b.i0 = outs, b.i1 = 32, b.i2 = g, b.y = y, b.z = z, b.x = x, b.tw = tw3;
                            c.op = PCMM_KS_INV, c.i1 = (32 + g - 1) / g, c.y = x;
                            return pcmmf::launch_any<W>(&b, st) | pcmmf::launch_any<W>(&c, st);
                        }
                        b.op = PCMM_KS_DIGITS, b.count = polys, b.y = y, b.x = x;
                        int rc = pcmmf::launch_any<W>(&b, st);
                        b = a, b.op = PCMM_NTT, b.count = 6 * polys, b.i0 = polys, b.x = x, b.tw = t->f, b.z = t->f + (size_t)NPR * n;
                        rc |= pcmmf::launch_any<W>(&b, st);
                        b = a, b.op = PCMM_KS_MAC, b.i0 = outs, b.i1 = 32, b.y = x, b.z = z, b.x = acc;
                        return rc | pcmmf::launch_any<W>(&b, st) | pcmmf::launch_any<W>(&c, st);
                    }, {{acc, ACC}}, only);
                }
                if (e) one(CcmmArgs{}, ccmmf::launch_any<W>, vc, CCMM_NTT, CCMM_INTT, CCMM_KS_DIGITS, CCMM_KS_MAC, CCMM_MOD_DOWN);
                else one(PcmmArgs{}, pcmmf::launch_any<W>, vp, PCMM_NTT, PCMM_INTT, PCMM_KS_DIGITS, PCMM_KS_MAC, PCMM_MOD_DOWN);
            }
        }
        residues(y, big / N);
        PcmmArgs a{};
        setp(a, 4), a.n = N, a.i4 = 4, a.c[4] = 12345, a.y = y, a.x = x, a.op = PCMM_IN_RESCALE;
        go("pcmm", "in_rescale", 8 * N, 4 * N, vp, a, pcmmf::launch_any<W>, x, false);
        a = PcmmArgs{}, setp(a, 3), a.y = y, a.x = x, a.i2 = 32, a.i3 = 128, a.count = 512, a.i0 = 512;
        a.op = PCMM_MLWE_A, go("pcmm", "mlwe_a", 4 * 1024 * 1024, 4 * 1024 * 1024, vp, a, pcmmf::launch_any<W>, x, false);
        a.op = PCMM_PACK_C, go("pcmm", "pack_c", 4 * 1024 * 1024, 4 * 1024 * 1024, vp, a, pcmmf::launch_any<W>, x, false);
        a.op = PCMM_DIGITS, a.i0 = 2048, a.i1 = 4096, go("pcmm", "planes 2048 rows", 2 * 2048 * 4096, 2 * 2048 * 4096, vp, a, pcmmf::launch_any<W>, x, false);
        a.op = PCMM_RECOMBINE, a.i0 = 384, a.i1 = 0, a.i2 = 384, a.i3 = 4096, a.i4 = 6;  // (384 of a chunk's rows, 3 weight planes)
        go("pcmm", "recombine 384 rows", 6 * 384 * 8192, 384 * 8192, vp, a, pcmmf::launch_any<W>, x, false);
        const std::vector<Pick> vj = {with("PC_TUNE_PCMM_JOINT=1", [](Tune&) {})};
        a.op = PCMM_DIGITS7, a.i0 = 2048, a.i1 = 4096, a.c[0] = (uint32_t)powm(P[0] % P[1], P[1] - 2, P[1]);
        go("pcmm", "joint planes 2048 rows", 2 * 2048 * 4096, 7 * 2048 * 1024, vj, a, pcmmf::launch_any<W>, x, false);
        a.op = PCMM_RECOMBINE7, a.i0 = 384, a.i1 = 0, a.i2 = 384, a.i3 = 4096, a.i4 = 9;
        go("pcmm", "joint recombine 384 rows", 9 * 384 * 4096, 384 * 8192, vj, a, pcmmf::launch_any<W>, x, false);
        CcmmArgs c{};
        setp(c, 5), c.n = 64, c.count = 2 * 8 * 128 * 128 / 2, c.i0 = 128 * 128, c.i1 = 4, c.x = x, c.tw = tw[0].f, c.z = tw[0].f + (size_t)NPR * 64, c.op = CCMM_NTT;
        go("ccmm", "ntt n 64", c.count * 64ull, c.count * 64ull, vc, c, ccmmf::launch_any<W>, x, true);
        for (int i = 0; i < 4; ++i) c.c[i] = (uint32_t)powm(64, P[i] - 2, P[i]);
        c.op = CCMM_INTT, c.tw = tw[0].i, c.z = tw[0].i + (size_t)NPR * 64;
        go("ccmm", "intt n 64", c.count * 64ull, c.count * 64ull, vc, c, ccmmf::launch_any<W>, x, true);
        c = CcmmArgs{}, setp(c, 5), c.y = y, c.x = x, c.op = CCMM_DIGITS;
        go("ccmm", "planes", 2 * 128 * 128 * 64, 2 * 128 * 128 * 64, vc, c, ccmmf::launch_any<W>, x, false);
        W* g = dev<W>((size_t)7 * 64 * 256 * 256);
        fill(g, 7 * 64, 1, 23, st);
        c.op = CCMM_RECOMBINE, c.y = g;
        go("ccmm", "recombine", 7 * 64 * 65536, 64 * 65536, vc, c, ccmmf::launch_any<W>, x, false);
        sync();
        for (void* q : {(void*)x, (void*)y, (void*)z, (void*)g}) cudaFree(q);
    }

    printf("\nmean time against the default, per family (1 = the default; below 1 is faster)\n");
    std::string win;
    for (auto& f : table) {
        const std::pair<std::string, Sum>* best = nullptr;
        printf("%-6s", f.first.c_str());
        for (auto& e : f.second) {
            printf("  %s %.3f", e.first.c_str(), e.second.own / e.second.base);
            if (!best || e.second.own / e.second.base < best->second.own / best->second.base) best = &e;
        }
        printf("\n");
        if (best && best->second.own / best->second.base < 0.98) win += "  " + f.first + ": " + best->first + "\n";
    }
    printf("wins of 2 %% or more:\n%s", win.empty() ? "  none\n" : win.c_str());
    printf("%d outputs checked, %d wrong; %.1f s\n", checks, bad, now() - t00);
    return bad != 0;
}
