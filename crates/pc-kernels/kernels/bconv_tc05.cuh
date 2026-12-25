// The conversion on sm_100's 5th-generation tensor cores (PC_TUNE_BCONV_TC05; u32 words): after Celeritas (arXiv 2612.06132
// section 6), whose INT8 tcgen05 kernel is its fastest on the B200. Sums, digits and reductions are bconv_tc.cuh's: four int32
// sums a word, the source words' bytes as they are. Here one thread starts the product of 128 coefficients x up to 64 targets
// (M x N x K = 128 x 4 targets x 32 bytes, one step per 8 sources); it runs beside the threads and leaves the sums in tensor
// memory, where row = coefficient, columns 4 k .. 4 k + 3 = the sums of target k, so a thread reads its own coefficient and a
// warp's store is one whole 128-byte line of one row (mma.sync's fragments give 64 bytes of four rows). A thread serves two
// coefficients 128 apart: one address, one set of constants for both.
// A block keeps one job's constants and goes through the coefficients, gridDim.x chunks apart, any number of jobs a launch: one
// wave, the block count bounded by tensor memory (512 columns an SM). The next chunk's sources are loaded while the product runs.
// The instructions need the target sm_100a (INT8: sm_100a / sm_110a only, PTX ISA 9.5 tcgen05.mma), which no other card runs:
// inst/tc05.cu is a file of its own, built for sm_100a beside the other targets' empty kernel; everything else stays sm_100.
// Jobs as in bconv_tcl.cuh (BconvArgs::pad & 1).
#pragma once
#include "bconv.cuh"

namespace pc {
namespace bconv {
constexpr int T5X = 128;  // threads per block; a chunk is two products of 128 coefficients
constexpr int T5G = 64;   // most targets per block

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1000)
#define PC_TC05 1
namespace t5 {
__device__ __forceinline__ uint32_t saddr(const void* p) {
    uint32_t a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
__device__ __forceinline__ void alloc(uint32_t dst, uint32_t cols) { asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst), "r"(cols) : "memory"); }
__device__ __forceinline__ void dealloc(uint32_t t, uint32_t cols) { asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t), "r"(cols) : "memory"); }
__device__ __forceinline__ void mma(uint32_t d, uint64_t a, uint64_t b, uint32_t i, uint32_t add) {
    asm volatile("{ .reg .pred e; setp.ne.b32 e, %4, 0; tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, e; }" ::"r"(d), "l"(a), "l"(b), "r"(i), "r"(add) : "memory");
}
__device__ __forceinline__ void bar_init(uint32_t b) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b) : "memory"); }
__device__ __forceinline__ void commit(uint32_t b) { asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
    uint32_t ok;
    do asm volatile("{ .reg .pred e; mbarrier.try_wait.parity.shared::cta.b64 e, [%1], %2; selp.b32 %0, 1, 0, e; }" : "=r"(ok) : "r"(b), "r"(parity) : "memory");
    while (!ok);
}
// the generic writes before it are seen by the products started after it
__device__ __forceinline__ void smem_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void ld_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
// global words through an address kept in shared memory: the compiler knows no space for it and would use generic accesses
template <int OFF>
__device__ __forceinline__ uint32_t gld(uint64_t p) {
    uint32_t v;
    asm("ld.global.nc.u32 %0, [%1 + %2];" : "=r"(v) : "l"(p), "n"(OFF));
    return v;
}
template <int OFF>
__device__ __forceinline__ void gst(uint64_t p, uint32_t v) { asm volatile("st.global.u32 [%0 + %1], %2;" ::"l"(p), "n"(OFF), "r"(v) : "memory"); }
// 16 columns from t on, a lane per thread of the warp
__device__ __forceinline__ void ld16(uint32_t (&r)[16], uint32_t t) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]),
                   "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(t)
                 : "memory");
}
}  // namespace t5
#elif defined(PC_HOST_EMU)
#define PC_TC05 1
#else
#define PC_TC05 0
#endif

// the columns a block of `per` targets takes (a power of 2 from 32 on)
__host__ __device__ __forceinline__ int t5_cols(int per) { return per <= 8 ? 32 : per <= 16 ? 64 : per <= 32 ? 128 : 256; }
// a matrix in shared memory, 8 rows x 16 bytes tiles, rows one after the other (PTX ISA 9.5 table 49): no swizzle, the next 8
// rows 128 bytes on, the next 16 bytes of K `lead` bytes on
__host__ __device__ __forceinline__ uint64_t t5_desc(uint32_t addr, uint32_t lead) {
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (uint64_t)(lead >> 4) << 16 | (uint64_t)(128 >> 4) << 32 | 1ull << 46;
}
// u8 x u8 -> s32, no saturation, both K-major, dense (table 51); n = columns of the product
__host__ __device__ __forceinline__ uint32_t t5_idesc(int n) { return 2u << 4 | (uint32_t)(n >> 3) << 17 | (uint32_t)(T5X >> 4) << 24; }

#if PC_TC05
__shared__ __align__(16) uint4 t5_a[2][4][T5X];             // [half of the chunk][4 sources, 16 bytes of K][coefficient]
__shared__ __align__(16) uint32_t t5_b[4][4 * T5G][4];      // [4 sources][4 k + b][source]: byte a = byte b of m 2^(8a) mod p
struct alignas(16) T5Row {
    uint32_t p, f;   // a target: -p, floor(2^48 / p); a source: b, pre
    uint64_t at;     // address of the row
};
__shared__ __align__(16) T5Row t5_t[T5G], t5_s[16];
__shared__ uint32_t t5_fs[16];  // floor(pre 2^32 / b)
__shared__ __align__(8) uint64_t t5_bar;
__shared__ uint32_t t5_tm;

// NS > 0: the job has exactly NS sources
template <int EXM, int NS>
__device__ __forceinline__ void bconv_body_t5(const BconvJob& J, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                              const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    using W = uint32_t;
    const int per = (((int)J.ntgt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3;
    const int t0 = blockIdx.y * per;
    if (t0 >= (int)J.ntgt) return;
    const int nt = min(per, (int)J.ntgt - t0), n4 = (nt + 3) & ~3;
    const int ns = NS > 0 ? NS : (int)J.nsrc, nk = ns + EXM;  // sources of the product: the job's and u
    const W* P = pool + J.pool_off;
    const W* trow = P + 3 * ns;
    const W* tprime = trow + J.ntgt;
    const W* M = tprime + J.ntgt;
    const W* rbw = M + ns * J.ntgt;
    while ((uintptr_t)rbw & 7) ++rbw;
    const double* rb = (const double*)rbw;
    const W* bmod = (const W*)(rb + ns);
    const int tid = threadIdx.x, cols = t5_cols(per);
    {
        const int k = tid % T5G;
        if (k < n4) {
            const uint32_t p = k < nt ? (uint32_t)pr[tprime[t0 + k]].p : 0x10000001u, mu = (uint32_t)((1ull << 48) / p), m8 = mu >> 8;  // floor(2^40 / p)
            if (tid < T5G && k < nt) t5_t[k] = {0u - p, mu, (uint64_t)(dst + (size_t)(J.dst_off + trow[t0 + k]) * N)};
#pragma unroll 1
            for (int i = tid / T5G; i < 16; i += T5X / T5G) {
                uint32_t w[4] = {k >= nt ? 0u : i < ns ? M[i * J.ntgt + t0 + k] : EXM && i == ns ? p - bmod[t0 + k] : 0u, 0u, 0u, 0u};
#pragma unroll
                for (int a = 1; a < 4; ++a) {
                    const uint32_t r = (w[a - 1] << 8) - __umulhi(w[a - 1], m8) * p;  // 2^8 w mod p, in [0, 2p)
                    w[a] = min(r, r - p);
                }
#pragma unroll
                for (int b = 0; b < 4; ++b)
                    t5_b[i >> 2][4 * k + b][i & 3] = (w[0] >> (8 * b) & 255) | (w[1] >> (8 * b) & 255) << 8 | (w[2] >> (8 * b) & 255) << 16 | (w[3] >> (8 * b) & 255) << 24;
            }
        }
    }
    if (tid < ns) {
        const uint32_t f = P[2 * ns + tid], b = (uint32_t)pr[P[ns + tid]].p;
        t5_s[tid] = {b, f, (uint64_t)(src + (size_t)(J.src_off + P[tid]) * N)};
        t5_fs[tid] = (uint32_t)(((uint64_t)f << 32) / b);
        if (EXM) {
            const W* rcw = bmod + J.ntgt;
            while ((uintptr_t)rcw & 7) ++rcw;
            sh_rc[tid] = ((const unsigned long long*)rcw)[tid];
        }
    }
    const uint32_t bar = t5::saddr(&t5_bar);
    if (tid == 0) t5::bar_init(bar);
    if (tid < 32) t5::alloc(t5::saddr(&t5_tm), 2 * cols);
    t5::smem_fence();
    __syncthreads();
    pdl_wait();
    const uint32_t tm = t5_tm, lane = tm + ((uint32_t)(tid >> 5) << 21);  // a warp reads the 32 rows of its own
    const uint32_t aa = t5::saddr(t5_a), ab = t5::saddr(t5_b), id = t5_idesc(4 * n4);
    const bool two = nk > 8;
    uint32_t y[2][16];  // coefficients tid and tid + T5X of the chunk
#pragma unroll
    for (int i = 0; i < 32; ++i) y[i >> 4][i & 15] = 0;
    auto load = [&](int c) {
#pragma unroll
        for (int i = 0; i < (NS > 0 ? NS : 16); ++i)
            if (NS > 0 || i < ns) {
                const uint64_t q = t5_s[i].at + (uint64_t)(uint32_t)(4 * (2 * T5X * c + tid));
                y[0][i] = t5::gld<0>(q), y[1][i] = t5::gld<4 * T5X>(q);
            }
    };
    int c = blockIdx.x;
    load(c);
    for (uint32_t phase = 0;; phase ^= 1) {
        const int idx = 2 * T5X * c + tid;
        if (!J.prescaled) {
#pragma unroll
            for (int i = 0; i < (NS > 0 ? NS : 16); ++i)
                if (NS > 0 || i < ns) {
                    const uint2 q = *(const uint2*)&t5_s[i];
                    const uint32_t fs = t5_fs[i];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t r = y[h][i] * q.y - __umulhi(y[h][i], fs) * q.x;  // Shoup's product, below 2 b for any 32-bit x
                        y[h][i] = min(r, r - q.x);
                    }
                }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (EXM != 0) {
                const uint32_t u = J.exact == 2 ? (uint32_t)centre_u(ns, idx + h * T5X) : (uint32_t)int_round<W, 16>(y[h], ns, rb);
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (i == ns) y[h][i] = u;
            }
#pragma unroll
            for (int g = 0; g < 4; ++g)
                if (g < 2 || two) t5_a[h][g][tid] = make_uint4(y[h][4 * g], y[h][4 * g + 1], y[h][4 * g + 2], y[h][4 * g + 3]);
        }
        t5::smem_fence();
        __syncthreads();
        if (tid == 0) {
            t5::after_sync();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t a = aa + h * (uint32_t)sizeof t5_a[0], la = sizeof t5_a[0][0], lb = sizeof t5_b[0];
                t5::mma(tm + h * cols, t5_desc(a, la), t5_desc(ab, lb), id, 0);
                if (two) t5::mma(tm + h * cols, t5_desc(a + 2 * la, la), t5_desc(ab + 2 * lb, lb), id, 1);
            }
            t5::commit(bar);
        }
        c += gridDim.x;
        const bool more = c < N / (2 * T5X);
        if (more) load(c);
        t5::bar_wait(bar, phase);
        t5::after_sync();
        for (int k = 0; k < n4; k += 4) {
            uint32_t d[2][16];
            t5::ld16(d[0], lane + 4 * k);
            t5::ld16(d[1], lane + 4 * k + cols);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (k + e < nt) {
                    const uint4 q = *(const uint4*)&t5_t[k + e];  // -p, floor(2^48 / p), address
                    const uint64_t o = ((uint64_t)q.w << 32 | q.z) + (uint64_t)(uint32_t)(4 * idx);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t lo = d[h][4 * e] + (d[h][4 * e + 1] << 8), hi = d[h][4 * e + 2] + (d[h][4 * e + 3] << 8);
                        const uint32_t v = lo + (hi << 16) + __umulhi(hi + (lo >> 16), q.y) * q.x;  // in [0, 1.27 p)
                        const uint32_t w = min(v, v + q.x);
                        if (h) t5::gst<4 * T5X>(o, w);
                        else t5::gst<0>(o, w);
                    }
                }
        }
        t5::ld_wait();
        t5::before_sync();
        if (!more) break;
    }
    __syncthreads();
    if (tid < 32) t5::dealloc(tm, 2 * cols);
}
#endif

__global__ void __launch_bounds__(T5X, 4) bconv_tc05_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                            const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
#if PC_TC05
    pdl_trigger();
    const BconvJob J = jobs[blockIdx.z];
    if (J.exact) {
        if (J.nsrc == 13) bconv_body_t5<1, 13>(J, src, dst, pool, pr);
        else bconv_body_t5<1, 0>(J, src, dst, pool, pr);
    } else {
        if (J.nsrc == 13) bconv_body_t5<0, 13>(J, src, dst, pool, pr);
        else bconv_body_t5<0, 0>(J, src, dst, pool, pr);
    }
#endif
}
// the grid of a launch: x chunks of coefficients started side by side, y parts of a job's targets (at most `most` each); fill =
// blocks an SM holds: tensor memory, and at most 4 (their registers)
struct T5Grid {
    int x, y, fill;
};
__host__ __device__ __forceinline__ T5Grid t5_grid(int max_tgt, int njobs, int most, int sms) {
    T5Grid g;
    g.y = (max_tgt + most - 1) / most;
    const int per = ((max_tgt + g.y - 1) / g.y + 3) & ~3;
    g.fill = max(1, min(4, 512 / (2 * t5_cols(per))));
    const long all = N / (2 * T5X), rows = (long)g.y * njobs, room = (long)g.fill * sms;
    const long turns = min(all, max(1l, (all * rows + room - 1) / room));
    g.x = (int)((all + turns - 1) / turns);
    return g;
}
}  // namespace bconv
}  // namespace pc
