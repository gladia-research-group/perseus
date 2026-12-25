// kbench "mem": how fast the transforms' words can move on this card, data only (no butterfly), every output checked exactly.
// Limbs of 256 rows of 256 words (1 KB a row), as the transforms keep them. Operations: RD read only (a sum of every word with its
// index, one word a row stored), WR write only (a function of the index), CP read + write (a + 1), R2 read 2 + write 1 (a + x,
// the output step's shape) with x asked for together with a, R2L the same with x asked for only after a has come back and been
// through shared memory (as today's output step: x is read after the butterflies).
// Request forms of a row pass (a warp a row, 8 words a lane, R rows a block):
//   S4  4-byte loads/stores, lane l words l + 32 j: each instruction one whole 128-byte line (the diet pass's loads)
//   H16 16-byte, lane l words 8 l .. 8 l + 7 as two halves: each instruction half of each of 32 sectors (the diet pass's stores,
//       its output step's x and the inverse pass's loads)
//   C16 16-byte, lane l words 4 l + 128 k + i: each instruction 512 contiguous bytes, whole sectors
//   V8  32-byte (one 256-bit access), lane l words 8 l .. 8 l + 7: each instruction a whole sector a lane, 1 KB
//   BK  the block's R rows by one bulk copy to shared memory (cp.async.bulk, an mbarrier), out as C16
//   BKS as BK, out through shared memory by one bulk store (cp.async.bulk.global.shared::cta)
//   BP  persistent blocks (2 a multiprocessor, 256 threads): 8-row chunks through a ring of 4 bulk-copied stages, out as C16
//   S4>H16, S4>V8, H16>S4, V8>S4: in by the first form, through shared memory (a row pass's transpose), x and out by the second:
//       S4>H16 is today's forward diet pass, S4>V8 its v; H16>S4 today's inverse diet pass, V8>S4 its v
// Column-pass forms (a block CB columns of all 256 rows, 256 threads, 1 KB between a column's words):
//   C16S 4-byte, 16 columns (the column pass's: 64-byte runs);  C32S 4-byte, 32 columns (128-byte runs)
//   C16V 16-byte, 16 columns (4 lanes a run);                   C32V 16-byte, 32 columns (8 lanes a run)
#pragma once
#include <cstdint>
#include "../kernels/bulk.cuh"

namespace pc {
namespace mem {
using u32 = uint32_t;
constexpr u32 MW = 65536;  // words a limb
enum { RD = 0, WR = 1, CP = 2, R2 = 3, R2L = 4, NOPS = 5 };
enum { S4 = 0, H16 = 1, C16 = 2, V8 = 3, BK = 4, BKS = 5, M_SH = 6, M_SV = 7, M_HS = 8, M_VS = 9, NROWF = 10 };
// mixed forms, a row pass's shape: words in by FA, through shared memory (the transpose, padded as the diet pass's), x and out by FB
template <int F>
constexpr int FA = F == M_SH || F == M_SV ? S4 : F == M_HS ? H16 : F == M_VS ? V8 : F;
template <int F>
constexpr int FB = F == M_SH ? H16 : F == M_SV ? V8 : F == M_HS || F == M_VS ? S4 : F;
enum { C16S = 0, C32S = 1, C16V = 2, C32V = 3, NCOLF = 4 };
constexpr u32 HK = 0x9E3779B9u;
__host__ __device__ __forceinline__ u32 wv(u32 i) { return i * 2654435761u + 12345u; }
template <int OP>
__device__ __forceinline__ u32 fo(u32 a, u32 x, u32 i) {
    if constexpr (OP == WR) return wv(i);
    else if constexpr (OP == CP) return a + 1;
    else return a + x;
}
template <int OP>
constexpr bool LDA = OP != WR;
template <int OP>
constexpr bool LDX = OP == R2 || OP == R2L;

__device__ __forceinline__ void st8(u32* p, const u32* x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(p), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5]), "r"(x[6]),
                 "r"(x[7])
                 : "memory");
#else
    *(uint4*)p = make_uint4(x[0], x[1], x[2], x[3]);
    *(uint4*)(p + 4) = make_uint4(x[4], x[5], x[6], x[7]);
#endif
}
__device__ __forceinline__ void ld8(const u32* p, u32* x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7])
                 : "l"(p));
#else
    const uint4 u = *(const uint4*)p, v = *(const uint4*)(p + 4);
    x[0] = u.x, x[1] = u.y, x[2] = u.z, x[3] = u.w, x[4] = v.x, x[5] = v.y, x[6] = v.z, x[7] = v.w;
#endif
}
// shared memory to global by the bulk copy engine, then wait until it has read shared memory (the block may then leave)
__device__ __forceinline__ void bulk_store(void* g, const void* s, u32 n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(g), "r"((u32)__cvta_generic_to_shared(s)), "r"(n) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void fence_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
__device__ __forceinline__ u32 xor_warp(u32 v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v ^= __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
// word j (0..7) of lane l in form F
template <int F>
__device__ __forceinline__ u32 rix(u32 l, int j) {
    if constexpr (F == S4) return l + 32 * j;
    else if constexpr (F == H16 || F == V8) return 8 * l + j;
    else return 4 * l + 128 * (j >> 2) + (j & 3);
}
template <int F>
__device__ __forceinline__ void rload(const u32* r, u32 l, u32 (&v)[8]) {
    if constexpr (F == S4) {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __ldg(r + l + 32 * j);
    } else if constexpr (F == V8) {
        ld8(r + 8 * l, v);
    } else {
        const u32 o0 = F == H16 ? 8 * l : 4 * l, o1 = F == H16 ? 8 * l + 4 : 4 * l + 128;
        const uint4 a = __ldg((const uint4*)(r + o0)), b = __ldg((const uint4*)(r + o1));
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
}
template <int F>
__device__ __forceinline__ void rstore(u32* r, u32 l, const u32 (&v)[8]) {
    if constexpr (F == S4) {
#pragma unroll
        for (int j = 0; j < 8; ++j) r[l + 32 * j] = v[j];
    } else if constexpr (F == V8) {
        st8(r + 8 * l, v);
    } else {
        const u32 o0 = F == H16 ? 8 * l : 4 * l, o1 = F == H16 ? 8 * l + 4 : 4 * l + 128;
        *(uint4*)(r + o0) = make_uint4(v[0], v[1], v[2], v[3]);
        *(uint4*)(r + o1) = make_uint4(v[4], v[5], v[6], v[7]);
    }
}
// row forms: grid (256 / R, limbs), 32 R threads; warp w: row blockIdx.x R + w. sink: a word a row (RD)
template <int OP, int F, int R>
__global__ void __launch_bounds__(32 * R) mrow(const u32* __restrict__ a, const u32* __restrict__ x, u32* __restrict__ o, u32* __restrict__ sink) {
    constexpr bool BULK = F == BK || F == BKS;
    constexpr int G = BULK ? C16 : FB<F>;  // the lanes' words (after the transpose of a mixed form)
    __shared__ __align__(128) u32 sa[BULK ? R * 256 : 1];
    __shared__ __align__(128) u32 sx[BULK && LDX<OP> ? R * 256 : 1];
    constexpr bool MIX = F >= M_SH;
    __shared__ __align__(128) u32 so[!BULK && (OP == R2L || MIX) ? R * 264 : 1];
    __shared__ __align__(8) uint64_t mb;
    const u32 l = threadIdx.x & 31, w = threadIdx.x >> 5, row = blockIdx.x * R + w;
    const u32 b0 = blockIdx.y * MW + row * 256;
    u32 v[8], y[8];
    if constexpr (BULK && LDA<OP>) {
        const u32 sb = (u32)__cvta_generic_to_shared(&mb);
        if (threadIdx.x == 0) bulk::mb_init(sb);
        __syncthreads();
        const size_t g0 = (size_t)blockIdx.y * MW + blockIdx.x * R * 256;
        if (threadIdx.x == 0) {
            bulk::mb_expect(sb, (LDX<OP> ? 2 : 1) * R * 1024);
            bulk::bulk_n((u32)__cvta_generic_to_shared(sa), a + g0, R * 1024, sb);
            if constexpr (LDX<OP>) bulk::bulk_n((u32)__cvta_generic_to_shared(sx), x + g0, R * 1024, sb);
        }
        bulk::mb_wait(sb, 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = sa[w * 256 + rix<G>(l, j)];
            if constexpr (LDX<OP>) y[j] = sx[w * 256 + rix<G>(l, j)];
        }
    } else if constexpr (LDA<OP>) {
        constexpr int A_ = FA<F>, B_ = FB<F>;
        rload<A_>(a + b0, l, v);
        if constexpr (OP == R2) rload<B_>(x + b0, l, y);
        if constexpr (OP == R2L || MIX) {  // through shared memory (word e at e + e / 32), then x if late
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const u32 e = rix<A_>(l, j);
                so[w * 264 + e + (e >> 5)] = v[j];
            }
            __syncwarp();
            asm volatile("" ::: "memory");
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const u32 e = rix<B_>(l, j);
                v[j] = so[w * 264 + e + (e >> 5)];
            }
            if constexpr (OP == R2L) rload<B_>(x + b0, l, y);
        }
    }
    if constexpr (OP == RD) {
        u32 acc = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc ^= v[j] + (b0 + rix<G>(l, j)) * HK;
        acc = xor_warp(acc);
        if (l == 0) sink[blockIdx.y * 256 + row] = acc;
    } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = fo<OP>(v[j], y[j], b0 + rix<G>(l, j));
    if constexpr (F == BKS) {
        u32* const so2 = sa;  // WR has no copy in: its own words go there
#pragma unroll
        for (int j = 0; j < 8; ++j) so2[w * 256 + rix<G>(l, j)] = v[j];
        fence_async();
        __syncthreads();
        if (threadIdx.x == 0) bulk_store(o + (size_t)blockIdx.y * MW + blockIdx.x * R * 256, so2, R * 1024);
    } else rstore<G>(o + b0, l, v);
    }
}
// BK with WR: the stores alone as C16 (nothing to copy in); BKS with WR: through shared memory and a bulk store
// persistent: chunks of 8 rows (8 KB), 256 threads, S stages of a (and x) by bulk copies; chunk c = blockIdx.x + k gridDim.x
constexpr int PS = 4;
template <int OP>
__global__ void __launch_bounds__(256) mpers(const u32* __restrict__ a, const u32* __restrict__ x, u32* __restrict__ o, u32* __restrict__ sink, u32 nch) {
    extern __shared__ __align__(128) u32 dsm[];
    u32* const sa = dsm;                    // PS x 2048
    u32* const sx = dsm + PS * 2048;        // PS x 2048 (R2)
    uint64_t* const mb = (uint64_t*)(dsm + (LDX<OP> ? 2 : 1) * PS * 2048);
    const u32 l = threadIdx.x & 31, w = threadIdx.x >> 5;
    const u32 sb = (u32)__cvta_generic_to_shared(mb);
    auto ask = [&](u32 c, int s) {
        bulk::mb_expect(sb + 8 * s, (LDX<OP> ? 2 : 1) * 8192);
        bulk::bulk_n((u32)__cvta_generic_to_shared(sa + s * 2048), a + (size_t)c * 2048, 8192, sb + 8 * s);
        if constexpr (LDX<OP>) bulk::bulk_n((u32)__cvta_generic_to_shared(sx + s * 2048), x + (size_t)c * 2048, 8192, sb + 8 * s);
    };
    if constexpr (LDA<OP>) {
        if (threadIdx.x == 0) {
            for (int s = 0; s < PS; ++s) bulk::mb_init(sb + 8 * s);
            for (int s = 0; s < PS; ++s)
                if (blockIdx.x + s * gridDim.x < nch) ask(blockIdx.x + s * gridDim.x, s);
        }
        __syncthreads();
    }
    for (u32 k = 0;; ++k) {
        const u32 c = blockIdx.x + k * gridDim.x;
        if (c >= nch) break;
        const int s = k % PS;
        const u32 b0 = c * 2048 + w * 256;
        u32 v[8], y[8];
        if constexpr (LDA<OP>) {
            bulk::mb_wait(sb + 8 * s, (k / PS) & 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = sa[s * 2048 + w * 256 + rix<C16>(l, j)];
                if constexpr (LDX<OP>) y[j] = sx[s * 2048 + w * 256 + rix<C16>(l, j)];
            }
            __syncthreads();  // stage s read by all: ask for its next chunk
            if (threadIdx.x == 0 && c + PS * gridDim.x < nch) ask(c + PS * gridDim.x, s);
        }
        if constexpr (OP == RD) {
            u32 t = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) t ^= v[j] + (b0 + rix<C16>(l, j)) * HK;
            t = xor_warp(t);
            if (l == 0) sink[c * 8 + w] = t;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = fo<OP>(v[j], y[j], b0 + rix<C16>(l, j));
            rstore<C16>(o + b0, l, v);
        }
    }
}
// column forms: grid (256 / CB, limbs), 256 threads; sink: a word a warp at blockIdx.y 256 + blockIdx.x 8 + warp (RD)
template <int F>
struct ColF {
    static constexpr int CB = F == C16S || F == C16V ? 16 : 32;
    static constexpr bool VEC = F == C16V || F == C32V;
    static constexpr int LPR = VEC ? CB / 4 : CB;      // lanes a row run
    static constexpr int RPS = 256 / LPR;              // rows a sweep of the block
    static constexpr int NJ = 256 / RPS;               // sweeps
    static constexpr int NW = NJ * (VEC ? 4 : 1);      // words a thread
};
template <int OP, int F>
__global__ void __launch_bounds__(256) mcol(const u32* __restrict__ a, const u32* __restrict__ x, u32* __restrict__ o, u32* __restrict__ sink) {
    using C = ColF<F>;
    constexpr int NJ = C::NJ, VW = C::VEC ? 4 : 1;
    __shared__ u32 so[OP == R2L ? 256 * C::NW + 1 : 1];
    const u32 t = threadIdx.x, c0 = blockIdx.x * C::CB + (t % C::LPR) * VW, r0 = t / C::LPR;
    const u32 base = blockIdx.y * MW + c0;
    u32 v[C::NW], y[C::NW];
    auto at = [&](int j) { return base + (r0 + C::RPS * j) * 256; };
    auto ld = [&](const u32* p, u32* d) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if constexpr (C::VEC) {
                const uint4 q = __ldg((const uint4*)(p + at(j)));
                d[4 * j] = q.x, d[4 * j + 1] = q.y, d[4 * j + 2] = q.z, d[4 * j + 3] = q.w;
            } else d[j] = __ldg(p + at(j));
        }
    };
    if constexpr (LDA<OP>) {
        ld(a, v);
        if constexpr (OP == R2) ld(x, y);
        if constexpr (OP == R2L) {
#pragma unroll
            for (int j = 0; j < C::NW; ++j) so[j * 256 + t] = v[j];
            __syncthreads();
            asm volatile("" ::: "memory");
#pragma unroll
            for (int j = 0; j < C::NW; ++j) v[j] = so[j * 256 + t];
            ld(x, y);
        }
    }
    if constexpr (OP == RD) {
        u32 acc = 0;
#pragma unroll
        for (int j = 0; j < C::NW; ++j) acc ^= v[j] + (at(j / VW) + j % VW) * HK;
        acc = xor_warp(acc);
        if ((t & 31) == 0) sink[blockIdx.y * 256 + blockIdx.x * 8 + (t >> 5)] = acc;
    } else {
#pragma unroll
        for (int j = 0; j < C::NW; ++j) v[j] = fo<OP>(v[j], y[j], at(j / VW) + j % VW);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if constexpr (C::VEC) *(uint4*)(o + at(j)) = make_uint4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
            else o[at(j)] = v[j];
        }
    }
}
// references (not timed)
__global__ void mfill(u32* p, size_t n, u32 seed) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull ^ seed;
        z = (z ^ (z >> 29)) * 0xBF58476D1CE4E5B9ull;
        p[i] = (u32)(z ^ (z >> 32));
    }
}
__global__ void mref_rd(const u32* a, u32 n, u32* out) {
    u32 acc = 0;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) acc ^= a[i] + i * HK;
    acc = xor_warp(acc);
    if ((threadIdx.x & 31) == 0) atomicXor(out, acc);
}
__global__ void mxor(const u32* s, u32 n, u32* out) {
    u32 acc = 0;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) acc ^= s[i];
    acc = xor_warp(acc);
    if ((threadIdx.x & 31) == 0) atomicXor(out, acc);
}
template <int OP>
__global__ void mchk(const u32* a, const u32* x, const u32* o, u32 n, unsigned long long* bad) {
    unsigned long long b = 0;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b += o[i] != fo<OP>(LDA<OP> ? a[i] : 0u, LDX<OP> ? x[i] : 0u, i);
    if (b) atomicAdd(bad, b);
}
}  // namespace mem
}  // namespace pc
