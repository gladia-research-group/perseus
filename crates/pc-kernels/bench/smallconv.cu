// smallconv: the conversions of one and two rows (jobs x target parts) a decode issues, by their kernels: words against the
// default kernel's, all of them and at every call of the check, then times, the kernels in turn, each round starting with
// another one. Kernels: LOOP (bconv_tcl.cuh), TC (bconv_tc.cuh), TAB (constants from a table), QUICK (bconv_quick.cuh: the same
// table, every load asked for at once), QUICK+U, +R, +UR (its double paths, sm_100 only),
// QUICK+F (one block a job and SM). Three
// kernels move the same words in blocks of the same grid and compute nothing: DATA (two 8-byte accesses a lane on half
// lines, as TAB and QUICK), DATA16 (whole 128-byte lines), BULK (asynchronous copies of 1 KB, both ways). ARITH is QUICK's
// arithmetic, tables and launch with its source words made up in registers and no store. A conversion near DATA is bound by
// moving words, near ARITH by arithmetic, near DATA + ARITH - (empty dependent launch) by doing one after the other.
//   smallconv [rounds, default 15] [launches a timing, default 100]
// "alone": conversions back to back. "chain": inverse transform, conversion, forward transform, as a key switch issues
// them; "exposed" = chain less the same chain without its conversion. The last lines weigh every shape by its launches in
// the trace of four Llama blocks and the output stage (23 December), so they compare with that trace's milliseconds; the
// launches of 3 rows and more, their shapes rebuilt from the row counts of the transforms around them, are summed apart.
// Build: bench/build.sh with SRC=smallconv.cu.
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
#include "../kernels/bconv.cuh"
#include "../kernels/bconv_table.cuh"
#include "../kernels/bconv_quick.cuh"
#include "../kernels/bulk.cuh"
using namespace pc;
using W = uint32_t;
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
    for (uint64_t d = 3; d * d <= p; d += 2)
        if (p % d == 0) return false;
    return p & 1;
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
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}
__global__ void empty_k() {}
__global__ void __launch_bounds__(256) wait_k(int) {  // an empty dependent launch: what a chain of them costs a kernel
    pdl_trigger();
    pdl_wait();
}
// the words of a conversion read and written, 256 coefficients a block, 32 a warp, gridDim.x blocks apart as bconv_tcl.cuh
struct FloorJobs {
    BconvJob j[16];
};
template <bool LINE>
__global__ void __launch_bounds__(256, 4) data_k(const W* __restrict__ src, W* __restrict__ dst, const FloorJobs a) {
    pdl_trigger();
    const int z = blockIdx.z, ns = a.j[z].nsrc, nt = a.j[z].ntgt, per = ((nt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3, t0 = blockIdx.y * per;
    const uint32_t so = a.j[z].src_off, to = a.j[z].dst_off;
    pdl_wait();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int w = blockIdx.x * 8 + (threadIdx.x >> 5); w < N / 32; w += gridDim.x * 8) {
        const W* const in = src + (size_t)(so + t) * N + w * 32 + (LINE ? 4 : 2) * g;
        uint2 v[8] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if constexpr (LINE) {
                if (4 * j + t < ns) {
                    const uint4 z = *(const uint4*)(in + (size_t)(4 * j) * N);
                    v[2 * j] = make_uint2(z.x, z.y), v[2 * j + 1] = make_uint2(z.z, z.w);
                }
            } else if (4 * j + t < ns)
                v[2 * j] = *(const uint2*)(in + (size_t)(4 * j) * N), v[2 * j + 1] = *(const uint2*)(in + (size_t)(4 * j) * N + 16);
        const uint2 x = make_uint2(v[0].x ^ v[2].x ^ v[4].x ^ v[6].x, v[0].y ^ v[2].y ^ v[4].y ^ v[6].y), y = make_uint2(v[1].x ^ v[3].x ^ v[5].x ^ v[7].x, v[1].y ^ v[3].y ^ v[5].y ^ v[7].y);
        for (int k = t0 + t; k < min(nt, t0 + per); k += 4) {
            W* const out = dst + (size_t)(to + k) * N + w * 32 + (LINE ? 4 : 2) * g;
            if constexpr (LINE) *(uint4*)out = make_uint4(x.x, x.y, y.x, y.y);
            else *(uint2*)out = x, *(uint2*)(out + 16) = y;
        }
    }
}
extern __shared__ __align__(128) W bulk_sm[];  // 16 KB of source words, the barrier behind them
__global__ void __launch_bounds__(256, 4) bulk_k(const W* __restrict__ src, W* __restrict__ dst, const FloorJobs a) {
    pdl_trigger();
#if __CUDA_ARCH__ >= 900
    const int z = blockIdx.z, ns = a.j[z].nsrc, nt = a.j[z].ntgt, per = ((nt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3, t0 = blockIdx.y * per, tid = threadIdx.x;
    const uint32_t so = a.j[z].src_off, to = a.j[z].dst_off, mb = (uint32_t)__cvta_generic_to_shared(bulk_sm + 4096);
    if (tid == 0) bulk::mb_init(mb);
    __syncthreads();
    pdl_wait();
    uint32_t phase = 0;
    for (int b = blockIdx.x; b < N / 256; b += gridDim.x, phase ^= 1) {
        if (tid == 0) bulk::mb_expect(mb, ns * 1024);
        __syncthreads();
        if (tid < ns) bulk::bulk_n((uint32_t)__cvta_generic_to_shared(bulk_sm + tid * 256), src + (size_t)(so + tid) * N + b * 256, 1024, mb);
        bulk::mb_wait(mb, phase);
        if (tid < per && t0 + tid < nt) {
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 1024;" ::"l"(dst + (size_t)(to + t0 + tid) * N + b * 256), "r"((uint32_t)__cvta_generic_to_shared(bulk_sm + tid % ns * 256)) : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        }
        __syncthreads();
    }
#endif
}
// cycles of a load that hits the L2 cache and not L1: one lane follows a chain of lines
__global__ void chase_k(const uint32_t* p, int hops, long long* out) {
    uint32_t i = 0;
    for (int k = 0; k < hops; ++k) i = p[i];  // once around: into L2
    const long long t = clock64();
    for (int k = 0; k < hops; ++k) i = p[i];
    out[0] = clock64() - t, out[1] = i;
}
__global__ void wipe_k(W* a, unsigned long long n) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * 256) a[i] = 0xEEEEEEEE;
}
__global__ void differ_k(const W* a, const W* b, unsigned long long n, unsigned long long* wrong) {
    unsigned w = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * 256) w += a[i] != b[i];
    if (w) atomicAdd(wrong, (unsigned long long)w);
}
template <class... P, class... A>
void dependent_mem(void (*k)(P...), dim3 g, size_t sm, cudaStream_t s, A... a) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c = {};
    c.gridDim = g, c.blockDim = dim3(256), c.stream = s, c.dynamicSmemBytes = sm, c.attrs = at, c.numAttrs = 1;
    cudaLaunchKernelEx(&c, k, a...);
}
template <class... P, class... A>
void dependent(void (*k)(P...), dim3 g, cudaStream_t s, A... a) {
    dependent_mem(k, g, 0, s, a...);
}

struct Job {
    int ns, nt;
};
struct Shape {
    std::vector<Job> jobs;
    int exact, launches;  // launches: of this and the shapes near it, in the trace
};
struct Arm {
    std::string name;
    Tune t;
    int probe = 0;  // 1 DATA, 2 DATA16, 3 BULK, 4 ARITH: no words to compare
};

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 15, reps = argc > 2 ? atoi(argv[2]) : 100;
    cudaDeviceProp dp;
    CK(cudaGetDeviceProperties(&dp, 0));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    printf("%s: sm_%d, %d SMs\n", dp.name, card_arch(), dp.multiProcessorCount);
    constexpr int ROWS = 64;
    std::vector<uint64_t> P;
    for (uint64_t p = (1ull << 28) - (1ull << 28) % (2 * N) + 1; (int)P.size() < ROWS; p -= 2 * N)
        if (p < (1ull << 28) && prime(p)) P.push_back(p);
    std::vector<PrimeConst> pc(ROWS);
    std::vector<W> fw((size_t)ROWS * N), fws(fw.size()), iw(fw.size()), iws(fw.size()), ninv(ROWS), ninvs(ROWS);
    auto shp = [](uint64_t w, uint64_t p) { return (W)((w << 32) / p); };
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
        for (uint64_t g = 2; !psi; ++g)
            if (const uint64_t x = powm(g, (p - 1) / (2 * N), p); powm(x, N, p) == p - 1) psi = x;
        const uint64_t ipsi = powm(psi, p - 2, p);
        uint64_t a = 1, b = 1;
        for (int k = 0; k < N; ++k, a = a * psi % p, b = b * ipsi % p) {
            uint32_t e = 0;
            for (int i = 0; i < 16; ++i) e |= ((k >> i) & 1) << (15 - i);
            const size_t i = (size_t)r * N + e;
            fw[i] = (W)a, fws[i] = shp(a, p), iw[i] = (W)b, iws[i] = shp(b, p);
        }
        ninv[r] = (W)powm(N, p - 2, p), ninvs[r] = shp(ninv[r], p);
    }
    const PrimeConst* pr = up(pc);
    const W *dfw = up(fw), *dfws = up(fws), *diw = up(iw), *diws = up(iws), *dni = up(ninv), *dnis = up(ninvs);

    // the trace's shapes: ModUps of 13 + r live primes to 13 special ones (two digits), of one digit, ModDowns from 13 or 15
    const std::vector<Shape> shapes = {
        {{{13, 24}, {10, 27}}, 0, 113}, {{{13, 21}, {8, 26}}, 0, 107}, {{{13, 17}, {4, 26}}, 0, 88}, {{{13, 14}, {1, 26}}, 0, 74},
        {{{13, 28}, {13, 28}}, 1, 107}, {{{13, 23}, {13, 23}}, 1, 166}, {{{13, 15}, {13, 15}}, 1, 75}, {{{13, 11}, {13, 11}}, 1, 146}, {{{13, 6}, {13, 6}}, 1, 125},
        {{{15, 15}, {15, 15}}, 1, 80}, {{{15, 27}, {15, 27}}, 1, 57}, {{{6, 4}, {6, 4}}, 1, 57},
        {{{11, 13}}, 0, 103}, {{{9, 13}}, 0, 88}, {{{6, 13}}, 0, 54}, {{{6, 5}}, 1, 152}, {{{5, 6}}, 1, 152}, {{{3, 6}}, 1, 82}, {{{13, 21}}, 1, 16},
        {{{13, 47}}, 0, 81},
        // three rows and more: ModUps of 29 and 45 live primes, two ModDowns of 41, sixteen short ones
        {{{13, 29}, {13, 29}, {3, 39}}, 0, 237}, {{{13, 45}, {13, 45}, {13, 45}, {6, 52}}, 0, 230}, {{{13, 41}, {13, 41}}, 1, 221}, {{{13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}, {13, 11}}, 1, 120}};
    Tune base = tune_of(card_arch());
    base.rows_occ = 14, base.spread = 1, base.bconv_tc = 2;
    if (card_arch() == 100) base.rows_occ = 10, base.ntt_fp = 2, base.ntt_fp_at = 8;
    auto with = [&](const char* n, std::function<void(Tune&)> f) {
        Arm a{n, base};
        a.t.bconv_loop = 1;
        f(a.t);
        return a;
    };
    std::vector<Arm> arms = {with("LOOP", [](Tune&) {}),
                             with("TC", [](Tune& t) { t.bconv_loop = 0; }),
                             with("TAB", [](Tune& t) { t.bconv_tab = 99; }),
                             with("QUICK", [](Tune& t) { t.bconv_quick = 99; })};
    arms.push_back(with("QUICK+F", [](Tune& t) { t.bconv_quick = 99, t.bconv_quick_fill = 1; }));
    if (fp64_full())
        for (int f = 1; f < 4; ++f) arms.push_back(with(f == 1 ? "QUICK+U" : f == 2 ? "QUICK+R" : "QUICK+UR", [f](Tune& t) { t.bconv_quick = 99, t.bconv_quick_fp = f; }));
    for (int f = 1; f < 5; ++f) arms.push_back(with(f == 1 ? "DATA" : f == 2 ? "DATA16" : f == 3 ? "BULK" : "ARITH", [](Tune&) {})), arms.back().probe = f;
    const int A = (int)arms.size();
    {
        std::vector<double> v;
        for (int r = 0; r < 15; ++r) {
            CK(cudaStreamSynchronize(st));
            const double t = now();
            for (int i = 0; i < 200; ++i) empty_k<<<1, 1, 0, st>>>();
            CK(cudaStreamSynchronize(st));
            v.push_back((now() - t) / 200);
        }
        const double plain = med(v);
        v.clear();
        for (int r = 0; r < 15; ++r) {
            CK(cudaStreamSynchronize(st));
            const double t = now();
            for (int i = 0; i < 200; ++i) dependent(wait_k, dim3(256), st, 0);
            CK(cudaStreamSynchronize(st));
            v.push_back((now() - t) / 200);
        }
        const int lines = 16384;  // 128-byte lines, 2 MB of them: beyond L1, within L2
        std::vector<uint32_t> ch((size_t)lines * 32);
        for (int k = 0; k < lines; ++k) ch[(size_t)(k * 37 % lines) * 32] = (uint32_t)((k + 1) * 37 % lines) * 32;
        uint32_t* const dch = up(ch);
        long long* const dt = dev<long long>(2);
        long long hc[2];
        chase_k<<<1, 1, 0, st>>>(dch, lines, dt);
        CK(cudaMemcpyAsync(hc, dt, 16, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        printf("dependent launches of 256 empty blocks %.2f us each; a load from L2 %.0f cycles, one after the other\n", med(v), (double)hc[0] / lines);
        printf("empty launch %.2f us\n%d rounds of %d launches, medians, us a launch\n", plain, rounds, reps);
    }
    long wrong = 0, compared = 0;
    std::vector<double> sum_alone[2], sum_chain[2], sum_exp[2];
    for (int q = 0; q < 2; ++q) sum_alone[q].assign(A, 0), sum_chain[q].assign(A, 0), sum_exp[q].assign(A, 0);
    unsigned long long* const dbad = dev<unsigned long long>(1);
    long calls = 0;
    uint64_t seed = 1;
    auto rnd = [&] {
        uint64_t z = (seed += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull, z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    for (const Shape& c : shapes) {
        std::vector<W> pool;
        std::vector<BconvJob> jobs;
        std::vector<int32_t> ps, pt;
        uint32_t so = 0, to = 0;
        int mt = 0;
        std::string name = std::to_string(c.jobs.size()) + " job" + (c.jobs.size() > 1 ? "s" : "");
        for (const Job& j : c.jobs) {
            const uint32_t at = (uint32_t)pool.size();
            for (int i = 0; i < j.ns; ++i) pool.push_back(i), ps.push_back(i);
            for (int i = 0; i < j.ns; ++i) pool.push_back(i);
            for (int i = 0; i < j.ns; ++i) {
                uint64_t h = 1;
                for (int k = 0; k < j.ns; ++k)
                    if (k != i) h = h * (P[k] % P[i]) % P[i];
                pool.push_back((W)powm(h, P[i] - 2, P[i]));
            }
            for (int t = 0; t < j.nt; ++t) pool.push_back(t), pt.push_back(j.ns + t);
            for (int t = 0; t < j.nt; ++t) pool.push_back(j.ns + t);
            for (int i = 0; i < j.ns; ++i)
                for (int t = 0; t < j.nt; ++t) {
                    const uint64_t q = P[j.ns + t];
                    uint64_t h = 1;
                    for (int k = 0; k < j.ns; ++k)
                        if (k != i) h = h * (P[k] % q) % q;
                    pool.push_back((W)h);
                }
            if (c.exact) {
                if (pool.size() & 1) pool.push_back(0);
                for (int i = 0; i < j.ns; ++i) {
                    const double r = 1.0 / (double)P[i];
                    W w[2];
                    memcpy(w, &r, 8);
                    pool.push_back(w[0]), pool.push_back(w[1]);
                }
                for (int t = 0; t < j.nt; ++t) {
                    const uint64_t q = P[j.ns + t];
                    uint64_t h = 1;
                    for (int k = 0; k < j.ns; ++k) h = h * (P[k] % q) % q;
                    pool.push_back((W)h);
                }
                if (pool.size() & 1) pool.push_back(0);
                for (int i = 0; i < j.ns; ++i) {
                    const uint64_t r = (1ull << 59) / P[i];
                    pool.push_back((W)r), pool.push_back((W)(r >> 32));
                }
            }
            if (pool.size() & 1) pool.push_back(0);
            jobs.push_back({so, to, (uint32_t)j.ns, (uint32_t)j.nt, at, (uint32_t)c.exact, 1, 1});
            so += j.ns, to += j.nt, mt = std::max(mt, j.nt);
            name += " " + std::to_string(j.ns) + ">" + std::to_string(j.nt);
        }
        name += c.exact ? " exact" : "";
        for (BconvJob& j : jobs) {
            while (pool.size() & 3) pool.push_back(0);
            const size_t at = pool.size();
            pool.resize(at + bconv::table_words(j.ntgt));
            bconv::make_table(pool.data() + j.pool_off, j.nsrc, j.ntgt, j.exact != 0, true, P.data(), pool.data() + at);
            j.split = 1 | (uint32_t)(at / 4) << 1;
        }
        std::vector<BconvJob> hjobs = jobs;  // as BconvPlan makes them (pc-gpu, `host_jobs`): sources from row 0 on
        FloorJobs fj{};
        for (size_t j = 0; j < jobs.size(); ++j) fj.j[j] = jobs[j], hjobs[j].prescaled = c.exact ? pool[4 * (size_t)(jobs[j].split >> 1) + bconv::TAB_SHIFT] : 0;
        const size_t sn = (size_t)so * N, dn = (size_t)to * N;
        std::vector<W> hs(sn), want(dn), got(dn);
        for (size_t i = 0; i < sn; ++i) {  // residues, a sixteenth of them at the ends of the range
            const uint64_t p = P[ps[i / N]], z = rnd();
            hs[i] = (W)((z & 15) == 0 ? ((z >> 4) & 1 ? p - 1 : 0) : (z >> 8) % p);
        }
        W *x = up(hs), *src = dev<W>(sn), *dst = dev<W>(dn);
        std::vector<uint32_t> ro(std::max(so, to));
        for (size_t i = 0; i < ro.size(); ++i) ro[i] = (uint32_t)i;
        BconvArgs a{};
        a.src = src, a.dst = dst, a.jobs = up(jobs), a.pool = up(pool), a.pr = pr, a.njobs = (int)jobs.size(), a.max_tgt = mt, a.pad = 3, a.hjobs = hjobs.data();
        W* const good = dev<W>(dn);  // the default kernel's words
        NttArgs ia{}, fa{};
        ia.fw = fa.fw = dfw, ia.fws = fa.fws = dfws, ia.iw = fa.iw = diw, ia.iws = fa.iws = diws, ia.ninv = fa.ninv = dni, ia.ninvs = fa.ninvs = dnis;
        ia.pr = fa.pr = pr, ia.lazy = fa.lazy = 2, ia.roff = fa.roff = up(ro), ia.snum = fa.snum = 1;
        ia.base = src, ia.src = x, ia.soff = ia.roff, ia.rprime = up(ps), ia.nrows = (int)ps.size();
        fa.base = dst, fa.rprime = up(pt), fa.nrows = (int)pt.size();
        auto ok = [](int rc) {
            if (rc) printf("launch refused (%d)\n", rc), exit(2);
        };
        int probe = 0;
        const int parts = (mt + bconv::TG - 1) / bconv::TG;
        const dim3 fg(bconv::tcl_blocks((long)parts * a.njobs, 4l * dp.multiProcessorCount), parts, a.njobs);
        bconv::QuickJobs qj{};
        for (size_t j = 0; j < jobs.size(); ++j) qj.jobs[j] = hjobs[j], qj.per[j] = (((int)jobs[j].ntgt + parts - 1) / parts + 3) & ~3;
        auto one = [&] {
            if (probe == 1) dependent(data_k<false>, fg, st, (const W*)src, dst, fj);
            else if (probe == 2) dependent(data_k<true>, fg, st, (const W*)src, dst, fj);
            else if (probe == 3) dependent_mem(bulk_k, fg, 16384 + 16, st, (const W*)src, dst, fj);
            else if (probe == 4) dependent(bconv::bconv_quick_kernel<4>, fg, st, (const W*)src, dst, (const W*)a.pool, qj);
            else ok(bconv::launch<W, MM>(&a, st));
        };
        auto chain = [&](bool conv) {
            ok(ntt::inv<W>(&ia, st));
            if (conv) one();
            ok(ntt::fwd<W>(&fa, st));
        };
        // words: the conversion alone on residues, then the whole chain, against the default kernels
        for (int whole = 0; whole < 2; ++whole)
            for (int k = -1; k < A; ++k) {
                tune() = k < 0 ? tune_of(card_arch()) : arms[k].t;
                if (k >= 0 && arms[k].probe) continue;
                CK(cudaMemsetAsync(dst, 0xEE, dn * 4, st));
                CK(cudaMemcpyAsync(src, x, sn * 4, cudaMemcpyDeviceToDevice, st));
                for (int again = 0; again < (whole ? 20 : 1); ++again) whole ? chain(true) : ok(bconv::launch<W, MM>(&a, st));  // again: behind itself, as in a stream
                if (k < 0) CK(cudaMemcpyAsync(good, dst, dn * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemsetAsync(dbad, 0, 8, st));
                for (int again = 0; k >= 0 && again < 20; ++again) {  // each call alone against the default's words, on the card
                    if (again) {
                        wipe_k<<<4096, 256, 0, st>>>(dst, dn);  // a kernel: the dependent launch after it waits for its end
                        whole ? chain(true) : ok(bconv::launch<W, MM>(&a, st));
                    }
                    differ_k<<<4096, 256, 0, st>>>(dst, good, dn, dbad), ++calls;
                }
                unsigned long long hb = 0;
                CK(cudaMemcpyAsync(&hb, dbad, 8, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync((k < 0 ? want : got).data(), dst, dn * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaGetLastError());
                if (k < 0) {
                    if (whole) continue;
                    for (size_t j = 0, o = 0; j < jobs.size(); o += jobs[j++].ntgt)  // the default itself against integers, 64 coefficients
                        for (int q = 0; q < 64; ++q) {
                            const size_t e = q * 1021 % N;
                            double v = 0;
                            for (uint32_t i = 0; i < jobs[j].nsrc; ++i) v = __builtin_fma((double)hs[(jobs[j].src_off + i) * (size_t)N + e], 1.0 / (double)P[i], v);
                            const uint64_t u = c.exact ? (uint64_t)__builtin_floor(v + 0.5) : 0;
                            for (uint32_t t = 0; t < jobs[j].ntgt; ++t) {
                                const uint64_t p = P[jobs[j].nsrc + t];
                                const W* M = pool.data() + jobs[j].pool_off + 3 * jobs[j].nsrc + 2 * jobs[j].ntgt;
                                uint64_t s = 0, B = 1;
                                for (uint32_t i = 0; i < jobs[j].nsrc; ++i) s = (s + (uint64_t)hs[(jobs[j].src_off + i) * (size_t)N + e] * M[i * jobs[j].ntgt + t]) % p, B = B * (P[i] % p) % p;
                                s = (s + u * (p - B)) % p;
                                wrong += want[(o + t) * N + e] != (W)s;
                            }
                        }
                    continue;
                }
                long w = 0;
                for (size_t i = 0; i < dn; ++i) w += want[i] != got[i];
                compared += 20 * dn, wrong += w ? w : (long)hb;
                if (hb && !w) printf("WRONG %s %s %s: %llu words over 20 calls\n", name.c_str(), whole ? "chain" : "alone", arms[k].name.c_str(), hb);
                if (w) printf("WRONG %s %s %s: %ld of %zu words\n", name.c_str(), whole ? "chain" : "alone", arms[k].name.c_str(), w, dn);
            }
        // times
        std::vector<std::vector<double>> al(A), ch(A);
        CK(cudaMemsetAsync(dbad, 0, 8, st));
        std::vector<double> bare;
        auto timed = [&](const std::function<void()>& f) {
            for (int i = 0; i < 4; ++i) f();
            CK(cudaStreamSynchronize(st));
            const double t = now();
            for (int i = 0; i < reps; ++i) f();
            CK(cudaStreamSynchronize(st));
            return (now() - t) / reps;
        };
        auto last = [&](bool conv) {  // the words a timed series leaves
            if (conv && !probe) differ_k<<<4096, 256, 0, st>>>(dst, good, dn, dbad), ++calls;
        };
        for (int r = 0; r < rounds; ++r) {
            tune() = arms[0].t;
            bare.push_back(timed([&] { chain(false); }));
            for (int q = 0; q < A; ++q) {
                const int k = (r & 1) ? (A - 1 - q + r) % A : (q + r) % A;
                tune() = arms[k].t;
                probe = arms[k].probe;
                ch[k].push_back(timed([&] { chain(true); }));
                last(true);
                CK(cudaMemcpyAsync(src, x, sn * 4, cudaMemcpyDeviceToDevice, st));  // residues again
                al[k].push_back(timed(one));
                probe = 0;
            }
        }
        {
            unsigned long long hb = 0;
            CK(cudaMemcpyAsync(&hb, dbad, 8, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (hb) printf("WRONG %s: %llu words after timed chains\n", name.c_str(), hb), wrong += (long)hb;
        }
        CK(cudaGetLastError());
        if (name.size() > 40) name = name.substr(0, 37) + "...";
        const int big = (long)parts * a.njobs > 2;
        printf("%-28s x%-4d without %6.2f |", name.c_str(), c.launches, med(bare));
        for (int k = 0; k < A; ++k) {
            // paired with the same round's first arm
            std::vector<double> d;
            for (int r = 0; r < rounds; ++r) d.push_back(ch[k][r] - ch[0][r]);
            const double x1 = al[k].empty() ? 0 : med(al[k]), x2 = med(ch[k]), x3 = med(d);
            sum_alone[big][k] += c.launches * x1 / 1e3, sum_chain[big][k] += c.launches * x3 / 1e3, sum_exp[big][k] += c.launches * (x2 - med(bare)) / 1e3;
            printf(" %s alone %.2f exposed %.2f (%+.2f)", arms[k].name.c_str(), x1, x2 - med(bare), x3);
        }
        printf("\n");
        fflush(stdout);
        for (const void* p : {(const void*)good, (const void*)x, (const void*)src, (const void*)dst, (const void*)a.jobs, a.pool, (const void*)ia.roff, (const void*)ia.rprime, (const void*)fa.rprime}) CK(cudaFree((void*)p));
    }
    printf("WORDS: %ld compared over %ld calls, %ld wrong\n", compared, calls, wrong);
    for (int q = 0; q < 2; ++q)
        for (int k = 0; k < A; ++k)
            printf("SUM %s %-9s alone %6.2f ms, exposed %6.2f ms, chain against %s %+6.2f ms (four blocks and the output stage)\n", q ? "3 rows and more (guessed shapes)" : "1 and 2 rows", arms[k].name.c_str(), sum_alone[q][k], sum_exp[q][k], arms[0].name.c_str(), sum_chain[q][k]);
    printf("%s\n", wrong ? "SMALLCONV-BAD" : "SMALLCONV-OK");
    return wrong != 0;
}
