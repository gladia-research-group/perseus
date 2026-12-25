// Arithmetic and transforms shared by the faster PCMM / CCMM kernels (pcmmfast.cuh, ccmmfast.cuh): u32 residues over up to
// five primes, all below 2^31. Constant operands (twiddles, per-prime scalars) are Shoup products, sums of products stay in
// 64 bits with a guard on the high word, and the transforms merge their stages: the words are those of the per-op kernels.
#pragma once
#include "ntt.cuh"

namespace pc {
namespace mmf {
using u32 = uint32_t;
using u64 = uint64_t;

// Per-prime constants of a launch, from its argument struct (host side, `consts`).
struct Consts {
    u32 p[5], m[5];    // m = floor(2^32 / p)
    u64 mu[5];         // floor(2^64 / p)
    u32 c[5], cs[5];   // the op's scalar c[i] mod p[i] with its companion
    u32 d[5][5];       // d[j][i] = p[j] mod p[i]
};
inline u32 companion(u32 w, u32 p) { return (u32)(((u64)w << 32) / p); }
// false: a prime outside [2^26, 2^31) or a scalar that is not a residue
inline bool consts(Consts& k, const u32* p, const u64* mu, const u32* c, int n) {
    k = {};
    for (int i = 0; i < n; ++i) {
        if (p[i] < (1u << 26) || p[i] >= (1u << 31)) return false;
        k.p[i] = p[i], k.mu[i] = mu[i], k.m[i] = (u32)((1ull << 32) / p[i]);
        for (int j = 0; j < n; ++j) k.d[j][i] = p[j] % p[i];
    }
    for (int i = 0; c && i < n; ++i) {
        if (c[i] >= p[i]) return false;
        k.c[i] = c[i], k.cs[i] = companion(c[i], p[i]);
    }
    return true;
}

// x mod p for any 64-bit x (the quotient is short by at most 1)
__device__ __forceinline__ u32 red64(u64 x, u32 p, u64 mu) {
    const u32 r = (u32)x - (u32)__umul64hi(x, mu) * p;
    return r >= p ? r - p : r;
}
// x mod p for any 32-bit x
__device__ __forceinline__ u32 red32(u32 x, u32 p, u32 m) {
    const u32 r = x - __umulhi(x, m) * p;
    return r >= p ? r - p : r;
}
// (x centred in (-q/2, q/2]) mod p for x in [0, q); d = q mod p
__device__ __forceinline__ u32 centred_mod(u32 x, u32 q, u32 d, u32 p, u32 m) {
    return sub<u32>(red32(x, p, m), x > q / 2 ? d : 0u, p);
}
// a sum of products below p 2^31 each: with a < p 2^32 on entry two more fit the double word, and this brings it back
__device__ __forceinline__ u64 guard(u64 a, u32 p) {
    const u32 h = (u32)(a >> 32);
    return (u64)(h >= p ? h - p : h) << 32 | (u32)a;
}

// ── transforms ──────────────────────────────────────────────────────────────────────────────────────────────────
// count polynomials of n words in place, prime of poly k = (k / i0) % np; tw, tws = [prime][n] twiddles and companions in
// the NttTab order. Inverse: c = n^-1, and tws[prime][0] = the companion of tw[prime][1] n^-1 (entry 0 belongs to no stage).
struct NttF {
    u32* x;
    const u32* tw;
    const u32* tws;
    int n, i0, np;
    Consts k;
};
template <int R>
__device__ __forceinline__ void load_tw(const u32* w, const u32* ws, u32 i, u32 (&t)[1 << R], u32 (&ts)[1 << R]) {
    if constexpr (R < 3) {
        ntt::ldtw<u32, 1 << R>(w + i, t);
        ntt::ldtw<u32, 1 << R>(ws + i, ts);
    } else {
#pragma unroll
        for (int e = 0; e < (1 << R); e += 4) {
            const V4<u32> a = ldg4<u32>(w + i + e), b = ldg4<u32>(ws + i + e);
#pragma unroll
            for (int u = 0; u < 4; ++u) t[e + u] = a.v[u], ts[e + u] = b.v[u];
        }
    }
}
struct Scale {
    u32 c, cs, w, ws;
};
__device__ __forceinline__ Scale scale_of(const NttF& A, const u32* w, const u32* ws, int pi) {
    Scale z;
    z.c = A.k.c[pi], z.cs = A.k.cs[pi];
    z.w = mul_shoup<u32>(__ldg(w + 1), z.c, z.cs, A.k.p[pi]), z.ws = __ldg(ws);
    return z;
}
// stage S of the R stages on x[o .. o + 2^R): 2^S twiddles from table entry (m0 << S) + (g << S)
template <int R, int S, int WT>
__device__ __forceinline__ void ct_stage(u32 (&x)[WT], int o, const u32* w, const u32* ws, u32 at, u32 p) {
    constexpr int h = 1 << (R - 1 - S);
    u32 t[1 << S], ts[1 << S];
    load_tw<S>(w, ws, at << S, t, ts);
#pragma unroll
    for (int j = 0; j < (1 << R); ++j)
        if ((j & h) == 0) {
            const u32 u = x[o + j], v = mul_shoup<u32>(x[o + j + h], t[j >> (R - S)], ts[j >> (R - S)], p);
            x[o + j] = add<u32>(u, v, p);
            x[o + j + h] = sub<u32>(u, v, p);
        }
}
// the same with words left below their bound + 2p (p < 2^28: 16p fits a word); R <= 4
template <int R, int S, int WT>
__device__ __forceinline__ void ct_stage_lazy(u32 (&x)[WT], int o, const u32* w, const u32* ws, u32 at, u32 p) {
    constexpr int h = 1 << (R - 1 - S);
    u32 t[1 << S], ts[1 << S];
    load_tw<S>(w, ws, at << S, t, ts);
#pragma unroll
    for (int j = 0; j < (1 << R); ++j)
        if ((j & h) == 0) {
            const u32 u = x[o + j], b = x[o + j + h], v = b * t[j >> (R - S)] - __umulhi(b, ts[j >> (R - S)]) * p;
            x[o + j] = u + v;
            x[o + j + h] = u - v + 2 * p;
        }
}
template <int R, int S, int WT>
__device__ __forceinline__ void gs_stage(u32 (&x)[WT], int o, const u32* w, const u32* ws, u32 at, u32 p, const Scale* z) {
    constexpr int h = 1 << (R - 1 - S);
    u32 t[1 << S], ts[1 << S];
    if (S > 0 || !z) load_tw<S>(w, ws, at << S, t, ts);
#pragma unroll
    for (int j = 0; j < (1 << R); ++j)
        if ((j & h) == 0) {
            const u32 u = x[o + j], v = x[o + j + h];
            const u32 a = add<u32>(u, v, p), d = u - v + p;  // d below 2p: any word is a Shoup operand
            if (S == 0 && z) {
                x[o + j] = mul_shoup<u32>(a, z->c, z->cs, p);
                x[o + j + h] = mul_shoup<u32>(d, z->w, z->ws, p);
            } else {
                x[o + j] = a;
                x[o + j + h] = mul_shoup<u32>(d, t[j >> (R - S)], ts[j >> (R - S)], p);
            }
        }
}
template <int R, int WT>
__device__ __forceinline__ void stages_lazy(u32 (&x)[WT], int o, const u32* w, const u32* ws, u32 at, u32 p) {
    static_assert(R == 4);
    ct_stage_lazy<R, 0>(x, o, w, ws, at, p);
    ct_stage_lazy<R, 1>(x, o, w, ws, at, p);
    ct_stage_lazy<R, 2>(x, o, w, ws, at, p);
    ct_stage_lazy<R, 3>(x, o, w, ws, at, p);
}
// R stages whose first one has its twiddle at table entry `at` for this group of 2^R words
template <int R, bool INV, int WT>
__device__ __forceinline__ void stages(u32 (&x)[WT], int o, const u32* w, const u32* ws, u32 at, u32 p, const Scale* z) {
    if constexpr (!INV) {
        if constexpr (R > 0) ct_stage<R, 0>(x, o, w, ws, at, p);
        if constexpr (R > 1) ct_stage<R, 1>(x, o, w, ws, at, p);
        if constexpr (R > 2) ct_stage<R, 2>(x, o, w, ws, at, p);
        if constexpr (R > 3) ct_stage<R, 3>(x, o, w, ws, at, p);
        if constexpr (R > 4) ct_stage<R, 4>(x, o, w, ws, at, p);
        if constexpr (R > 5) ct_stage<R, 5>(x, o, w, ws, at, p);
    } else {
        if constexpr (R > 5) gs_stage<R, 5>(x, o, w, ws, at, p, z);
        if constexpr (R > 4) gs_stage<R, 4>(x, o, w, ws, at, p, z);
        if constexpr (R > 3) gs_stage<R, 3>(x, o, w, ws, at, p, z);
        if constexpr (R > 2) gs_stage<R, 2>(x, o, w, ws, at, p, z);
        if constexpr (R > 1) gs_stage<R, 1>(x, o, w, ws, at, p, z);
        if constexpr (R > 0) gs_stage<R, 0>(x, o, w, ws, at, p, z);
    }
}

// the R first (inverse: last) stages, stride n >> R, in registers: grid (n >> R >> 8, count)
template <int R, bool INV>
__global__ void __launch_bounds__(256, 3) top_k(NttF A) {
    const int pi = (blockIdx.y / A.i0) % A.np;
    const u32 p = A.k.p[pi];
    const u32* const w = A.tw + (size_t)pi * A.n;
    const u32* const ws = A.tws + (size_t)pi * A.n;
    const int step = A.n >> R;
    u32* const g = A.x + (size_t)blockIdx.y * A.n + blockIdx.x * 256 + threadIdx.x;
    u32 x[1 << R];
#pragma unroll
    for (int j = 0; j < (1 << R); ++j) x[j] = g[j * step];
    Scale z{};
    if constexpr (INV) z = scale_of(A, w, ws, pi);
    stages<R, INV>(x, 0, w, ws, 1, p, INV ? &z : nullptr);
#pragma unroll
    for (int j = 0; j < (1 << R); ++j) g[j * step] = x[j];
}

__host__ __device__ constexpr int pad(int e) { return e + (e >> 5); }
// word j of thread q's group g in the stage group [HI - R, HI) of a block
template <int HI, int R>
__device__ __forceinline__ int at_of(int q, int g, int j) {
    const int id = q + 256 * g, lo = id & ((1 << (HI - R)) - 1), hi = id >> (HI - R);
    return hi << HI | j << (HI - R) | lo;
}
template <int LB, int HI, int R, bool INV, int WT>
__device__ __forceinline__ void group(u32 (&x)[WT], int q, u32 top, const u32* w, const u32* ws, u32 p, const Scale* z) {
#pragma unroll
    for (int g = 0; g < (WT >> R); ++g) stages<R, INV>(x, g << R, w, ws, (top << (LB - HI)) + (u32)((q + 256 * g) >> (HI - R)), p, z);
}
template <int HI, int R, bool PUT, int WT>
__device__ __forceinline__ void swap_sm(u32 (&x)[WT], u32* s, int q) {
#pragma unroll
    for (int g = 0; g < (WT >> R); ++g)
#pragma unroll
        for (int j = 0; j < (1 << R); ++j) {
            const int e = pad(at_of<HI, R>(q, g, j));
            if constexpr (PUT) s[e] = x[(g << R) + j];
            else x[(g << R) + j] = s[e];
        }
}
// the inverse stages of a piece, words x = 16 consecutive of every 4096 in, stride 256 out
template <int LB, int WT>
__device__ __forceinline__ void inv_piece(const NttF& A, u32 (&x)[WT], u32* s, int q, int S, u32 top, int pi, const u32* w, const u32* ws) {
    constexpr int R0 = LB - 8;
    const u32 p = A.k.p[pi];
    group<LB, 4, 4, true>(x, q, top, w, ws, p, nullptr);
    swap_sm<4, 4, true>(x, s, q);
    __syncthreads();
    swap_sm<8, 4, false>(x, s, q);
    group<LB, 8, 4, true>(x, q, top, w, ws, p, nullptr);
    __syncthreads();
    swap_sm<8, 4, true>(x, s, q);
    __syncthreads();
    swap_sm<LB, R0, false>(x, s, q);
    if (S == 1) {
        const Scale z = scale_of(A, w, ws, pi);
        stages<R0, true>(x, 0, w, ws, 1, p, &z);
    } else {
        group<LB, LB, R0, true>(x, q, top, w, ws, p, nullptr);
    }
}
// The stages inside 2^LB consecutive words (LB 12: 4 + 4 + 4 stages, 16 words a thread; 13: 5 + 4 + 4, 32 words):
// block = (poly, piece) of n >> LB pieces a poly. Inverse of a whole poly (one piece): with the scaling.
template <int LB, bool INV>
__global__ void __launch_bounds__(256) piece_k(NttF A) {
    constexpr int WT = 1 << (LB - 8), R0 = LB - 8;
    __shared__ u32 s[pad(1 << LB)];
    const int S = A.n >> LB, poly = blockIdx.x / S, sb = blockIdx.x % S;
    const int pi = (poly / A.i0) % A.np, q = threadIdx.x;
    const u32 p = A.k.p[pi], top = S + sb;
    const u32* const w = A.tw + (size_t)pi * A.n;
    const u32* const ws = A.tws + (size_t)pi * A.n;
    u32* const g = A.x + ((size_t)blockIdx.x << LB);
    u32 x[WT];
    if constexpr (!INV) {
#pragma unroll
        for (int j = 0; j < WT; ++j) x[j] = g[q + 256 * j];
        group<LB, LB, R0, false>(x, q, top, w, ws, p, nullptr);
        swap_sm<LB, R0, true>(x, s, q);
        __syncthreads();
        swap_sm<8, 4, false>(x, s, q);
        group<LB, 8, 4, false>(x, q, top, w, ws, p, nullptr);
        __syncthreads();
        swap_sm<8, 4, true>(x, s, q);
        __syncthreads();
        swap_sm<4, 4, false>(x, s, q);
        group<LB, 4, 4, false>(x, q, top, w, ws, p, nullptr);
#pragma unroll
        for (int e = 0; e < WT; e += 4) store4<u32>(g + 16 * (q + 256 * (e >> 4)) + (e & 15), x[e], x[e + 1], x[e + 2], x[e + 3]);
    } else {
#pragma unroll
        for (int e = 0; e < WT; e += 4) {
            const V4<u32> v = load4<u32>(g + 16 * (q + 256 * (e >> 4)) + (e & 15));
#pragma unroll
            for (int u = 0; u < 4; ++u) x[e + u] = v.v[u];
        }
        inv_piece<LB>(A, x, s, q, S, top, pi, w, ws);
#pragma unroll
        for (int j = 0; j < WT; ++j) g[q + 256 * j] = x[j];
    }
}
// polys of 64 words, one a thread
template <bool INV>
__global__ void __launch_bounds__(256) small_k(NttF A, u32 count) {
    const u32 poly = blockIdx.x * 256 + threadIdx.x;
    if (poly >= count) return;
    const int pi = (poly / A.i0) % A.np;
    const u32 p = A.k.p[pi];
    const u32* const w = A.tw + pi * 64;
    const u32* const ws = A.tws + pi * 64;
    u32* const g = A.x + (size_t)poly * 64;
    u32 x[64];
#pragma unroll
    for (int e = 0; e < 64; e += 4) {
        const V4<u32> v = load4<u32>(g + e);
#pragma unroll
        for (int u = 0; u < 4; ++u) x[e + u] = v.v[u];
    }
    Scale z{};
    if constexpr (INV) z = scale_of(A, w, ws, pi);
    stages<6, INV>(x, 0, w, ws, 1, p, INV ? &z : nullptr);
#pragma unroll
    for (int e = 0; e < 64; e += 4) store4<u32>(g + e, x[e], x[e + 1], x[e + 2], x[e + 3]);
}

// the launches
template <int LB, int R, bool INV>
void launch_pieces(const NttF& A, int count, cudaStream_t s) {
    const dim3 pieces((unsigned)(((size_t)count * A.n) >> LB));
    if constexpr (R == 0) {
        piece_k<LB, INV><<<pieces, 256, 0, s>>>(A);
    } else {
        const dim3 g(A.n >> R >> 8, count);
        if constexpr (INV) {
            piece_k<LB, true><<<pieces, 256, 0, s>>>(A);
            top_k<R, true><<<g, 256, 0, s>>>(A);
        } else {
            top_k<R, false><<<g, 256, 0, s>>>(A);
            piece_k<LB, false><<<pieces, 256, 0, s>>>(A);
        }
    }
}
// false: a size these kernels do not take
template <bool INV>
bool launch_ntt(const NttF& A, int count, cudaStream_t s) {
    if (count < 1 || count > 65535 * (A.n == 64 ? 1024 : 1)) return false;
    switch (A.n) {
        case 64: small_k<INV><<<(count + 255) / 256, 256, 0, s>>>(A, (u32)count); return true;
        case 4096: launch_pieces<12, 0, INV>(A, count, s); return true;
        case 8192: launch_pieces<13, 0, INV>(A, count, s); return true;
        case 65536: launch_pieces<12, 4, INV>(A, count, s); return true;
        default: return false;
    }
}
}  // namespace mmf
}  // namespace pc
