// PC_TUNE_PCMM: the PCMM ops that carry its arithmetic (pcmm.cuh) with merged transform stages, 32-bit residues, lazy sums
// and 16-byte accesses (mmfast.cuh). Same buffers, same words; an op or a shape not taken here runs the kernel of pcmm.cuh.
// The transforms need the companion tables (PcmmArgs::z of NTT / INTT; null: not taken).
#pragma once
#include "mmfast.cuh"
#include "pcmm.cuh"
#include "tune.cuh"

namespace pc {
namespace pcmmf {
using mmf::Consts;
using mmf::u32;
using mmf::u64;

struct Rescale {
    u32 p[4], m[4];
    u32 c[5], cs[5];  // PcmmArgs::c with companions
    u32 d3[3], d2[2];  // p[3], p[2] mod p[i]
};
template <class W>
__global__ void __launch_bounds__(256) in_rescale_k(PcmmArgs A, Rescale K, int ns) {
    const size_t k = 4 * (blockIdx.x * (size_t)256 + threadIdx.x);
    const W* const y = (const W*)A.y + (size_t)blockIdx.y * 4 * N + k;
    u32* const x = (u32*)A.x + (size_t)blockIdx.y * 2 * N + k;
    u32 v[4][4];
    for (int i = 0; i < ns; ++i) {
        const V4<W> a = load4<W>(y + (size_t)i * N);
#pragma unroll
        for (int u = 0; u < 4; ++u) v[i][u] = (u32)a.v[u];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (ns == 4) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const u32 t = mmf::centred_mod(v[3][u], K.p[3], K.d3[i], K.p[i], K.m[i]);
                v[i][u] = mul_shoup<u32>(v[i][u] - t + K.p[i], K.c[i], K.cs[i], K.p[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 t = mmf::centred_mod(v[2][u], K.p[2], K.d2[i], K.p[i], K.m[i]);
            v[i][u] = mul_shoup<u32>(v[i][u] - t + K.p[i], K.c[3 + i], K.cs[3 + i], K.p[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) store4<u32>(x + (size_t)i * N, v[i][0], v[i][1], v[i][2], v[i][3]);
}

__global__ void __launch_bounds__(256) ks_digits_k(PcmmArgs A, Consts K) {
    const size_t polys = A.count, n = A.n, k = blockIdx.y * n + 4 * (blockIdx.x * (size_t)256 + threadIdx.x);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        V4<u32> x = load4<u32>((const u32*)A.y + j * polys * n + k);
#pragma unroll
        for (int u = 0; u < 4; ++u) x.v[u] = mul_shoup<u32>(x.v[u], K.c[j], K.cs[j], K.p[j]);
#pragma unroll
        for (int pi = 0; pi < 3; ++pi) {
            u32 y[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) y[u] = pi == j ? x.v[u] : mmf::centred_mod(x.v[u], K.p[j], K.d[j][pi], K.p[pi], K.m[pi]);
            store4<u32>((u32*)A.x + (j * 3 + pi) * polys * n + k, y[0], y[1], y[2], y[3]);
        }
    }
}

__global__ void __launch_bounds__(256) ks_mac_k(PcmmArgs A) {
    const int o = blockIdx.y, pi = blockIdx.z, outs = A.i0, nl = A.i1;
    const size_t n = A.n, k = 4 * (blockIdx.x * (size_t)256 + threadIdx.x), polys = (size_t)outs * nl;
    const u32 p = A.p[pi];
    const u64 mu = A.mu[pi];
    const u32* const D0 = (const u32*)A.y + (pi * polys + (size_t)o * nl) * n + k;
    const u32* const D1 = D0 + 3 * polys * n;
    const u32* const key = (const u32*)A.z + 2 * pi * n + k;
    u64 a[4], b[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) a[u] = b[u] = 0;
    for (int l = 0; l < nl; ++l) {
        const V4<u32> d0 = ldg4<u32>(D0 + l * n), d1 = ldg4<u32>(D1 + l * n);
        const u32* const k0 = key + (size_t)l * 12 * n;  // [l][j][prime][ab][n]
        const u32* const k1 = k0 + 6 * n;
        const V4<u32> a0 = ldg4<u32>(k0), b0 = ldg4<u32>(k0 + n), a1 = ldg4<u32>(k1), b1 = ldg4<u32>(k1 + n);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            a[u] = mmf::guard(a[u] + (u64)d0.v[u] * a0.v[u] + (u64)d1.v[u] * a1.v[u], p);
            b[u] = mmf::guard(b[u] + (u64)d0.v[u] * b0.v[u] + (u64)d1.v[u] * b1.v[u], p);
        }
    }
    u32 y[4], z[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) y[u] = mmf::red64(a[u], p, mu), z[u] = mmf::red64(b[u], p, mu);
    u32* const acc = (u32*)A.x + ((size_t)pi * outs + o) * n + k;
    store4<u32>(acc, y[0], y[1], y[2], y[3]);
    store4<u32>(acc + (size_t)3 * outs * n, z[0], z[1], z[2], z[3]);
}

__global__ void __launch_bounds__(256) mod_down_k(PcmmArgs A, Consts K) {
    const size_t outs = A.i0, n = A.n, ab = blockIdx.z, k = blockIdx.y * n + 4 * (blockIdx.x * (size_t)256 + threadIdx.x);
    const u32* const acc = (const u32*)A.y + ab * 3 * outs * n + k;
    u32* const out = (u32*)A.x + ab * 2 * outs * n + k;
    const V4<u32> c = load4<u32>(acc + 2 * outs * n);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        V4<u32> v = load4<u32>(acc + i * outs * n);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const u32 t = mmf::centred_mod(c.v[u], K.p[2], K.d[2][i], K.p[i], K.m[i]);
            v.v[u] = mul_shoup<u32>(v.v[u] - t + K.p[i], K.c[i], K.cs[i], K.p[i]);
        }
        store4<u32>(out + i * outs * n, v.v[0], v.v[1], v.v[2], v.v[3]);
    }
}

// The key switch of nl pieces per output at n = 4096 without its digit buffer: one block takes `g` pieces of an output at one
// prime, brings both digits of each to evaluation form in shared memory and sums their products with the key. Partial sums
// x = [ceil(nl / g)][2][3][outs][n], below p; y, z, c as KS_DIGITS / KS_MAC. Below 2^28 the transform's words stay lazy (below
// 9p, then 16p, the products below 2^60).
template <bool LZ>
__device__ __forceinline__ void ks_piece(const PcmmArgs& A, const Consts& K, u32* s, int o, int pi, int part, int g) {
    constexpr int n = 4096;
    const int outs = A.i0, nl = A.i1, q = threadIdx.x, l0 = part * g, l1 = min(l0 + g, nl);
    const size_t polys = (size_t)outs * nl;
    const u32 p = K.p[pi];
    const u32* const w = (const u32*)A.tw + pi * n;
    const u32* const ws = w + 3 * n;
    u64 a[16], b[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) a[e] = b[e] = 0;
    for (int t = 2 * l0; t < 2 * l1; ++t) {
        const int l = t >> 1, j = t & 1;
        const u32* const src = (const u32*)A.y + (j * polys + (size_t)o * nl + l) * n + q;
        u32 x[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const u32 v = mul_shoup<u32>(src[256 * e], K.c[j], K.cs[j], K.p[j]);
            x[e] = pi == j ? v : mmf::centred_mod(v, K.p[j], K.d[j][pi], p, K.m[pi]);
        }
        if constexpr (LZ) mmf::stages_lazy<4>(x, 0, w, ws, 1, p);
        else mmf::stages<4, false>(x, 0, w, ws, 1, p, nullptr);
        __syncthreads();  // the words of the piece before are read
        mmf::swap_sm<12, 4, true>(x, s, q);
        __syncthreads();
        mmf::swap_sm<8, 4, false>(x, s, q);
        if constexpr (LZ) {
#pragma unroll
            for (int e = 0; e < 16; ++e) x[e] = min(x[e], x[e] - 8 * p);
            mmf::stages_lazy<4>(x, 0, w, ws, 16 + (q >> 4), p);
        } else {
            mmf::stages<4, false>(x, 0, w, ws, 16 + (q >> 4), p, nullptr);
        }
        __syncthreads();
        mmf::swap_sm<8, 4, true>(x, s, q);
        __syncthreads();
        mmf::swap_sm<4, 4, false>(x, s, q);
        if constexpr (LZ) {
#pragma unroll
            for (int e = 0; e < 16; ++e) x[e] = min(x[e], x[e] - 8 * p);
            mmf::stages_lazy<4>(x, 0, w, ws, 256 + q, p);
        } else {
            mmf::stages<4, false>(x, 0, w, ws, 256 + q, p, nullptr);
        }
        const u32* const key = (const u32*)A.z + ((size_t)(t * 3 + pi) * 2) * n + 16 * q;
#pragma unroll
        for (int e = 0; e < 16; e += 4) {
            const V4<u32> ka = ldg4<u32>(key + e), kb = ldg4<u32>(key + n + e);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                a[e + u] = mmf::guard(a[e + u] + (u64)x[e + u] * ka.v[u], p);
                b[e + u] = mmf::guard(b[e + u] + (u64)x[e + u] * kb.v[u], p);
            }
        }
    }
    u32* const acc = (u32*)A.x + (((size_t)part * 6 + pi) * outs + o) * n + 16 * q;
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
        u32 y[4], z[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) y[u] = mmf::red64(a[e + u], p, K.mu[pi]), z[u] = mmf::red64(b[e + u], p, K.mu[pi]);
        store4<u32>(acc + e, y[0], y[1], y[2], y[3]);
        store4<u32>(acc + (size_t)3 * outs * n + e, z[0], z[1], z[2], z[3]);
    }
}
__global__ void __launch_bounds__(256) ks_fwd_k(PcmmArgs A, Consts K) {
    __shared__ u32 s[mmf::pad(4096)];
    const int pi = blockIdx.x % 3, o = blockIdx.x / 3 % A.i0, part = blockIdx.x / 3 / A.i0;
    if (K.p[pi] < (1u << 28)) ks_piece<true>(A, K, s, o, pi, part, A.i2);
    else ks_piece<false>(A, K, s, o, pi, part, A.i2);
}
// the inverse transforms (n = 4096) of the sums over y = [np][count][n] partial sums, below p
__global__ void __launch_bounds__(256) ks_inv_k(mmf::NttF F, const u32* y, int np, int count) {
    __shared__ u32 s[mmf::pad(4096)];
    const int poly = blockIdx.x, q = threadIdx.x, pi = (poly / F.i0) % 3;
    const u32 p = F.k.p[pi];
    const u32* const w = F.tw + pi * 4096;
    const u32* const ws = F.tws + pi * 4096;
    u32 x[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
        const u32* const g = y + (size_t)poly * 4096 + 16 * q + e;
        V4<u32> v = load4<u32>(g);
        for (int k = 1; k < np; ++k) {
            const V4<u32> t = load4<u32>(g + (size_t)k * count * 4096);
#pragma unroll
            for (int u = 0; u < 4; ++u) v.v[u] = add<u32>(v.v[u], t.v[u], p);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) x[e + u] = v.v[u];
    }
    mmf::inv_piece<12>(F, x, s, q, 1, 1, pi, w, ws);
    u32* const out = F.x + (size_t)poly * 4096 + q;
#pragma unroll
    for (int e = 0; e < 16; ++e) out[256 * e] = x[e];
}

// R = 2^lr, NP = 2^lnp. A thread moves whole 32-byte sectors: the 16 rows i, i + R, .. of one column lie side by side in ka.
__global__ void __launch_bounds__(256) mlwe_a_k(PcmmArgs A, int lr, int lnp) {
    const u32 col = blockIdx.x * 256 + threadIdx.x, i = blockIdx.y;
    const int pi = blockIdx.z, NP = 1 << lnp;
    const u32 l = col >> lnp, w = col & (NP - 1), p = A.p[pi];
    const u32 d = l > i ? 1u : 0u;  // the row above, X^NP = -1 around
    const u32* const a = (const u32*)A.y + (size_t)pi * N + (((((w - d) & (NP - 1)) << lr) + i - l + (d << lr)) << 4);
    u32* const x = (u32*)A.x + ((size_t)pi * A.i0 + A.i1 + i) * (N / 16) + col;
    const size_t step = (size_t)(N / 16) << lr;
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
        const V4<u32> v = ldg4<u32>(a + e);
#pragma unroll
        for (int u = 0; u < 4; ++u) x[(e + u) * step] = d && w == 0 ? sub<u32>(0, v.v[u], p) : v.v[u];
    }
}
// a block = one row of C: 4 x 4 words a thread, transposed; R >= 4
__global__ void __launch_bounds__(256) pack_c_k(PcmmArgs A, int lr, int lnp) {
    const u32 sl = blockIdx.x, R = 1u << lr, i = 4 * (threadIdx.x & (R / 4 - 1)), w = 4 * (threadIdx.x >> (lr - 2));
    const int pi = blockIdx.y;
    const u32 l = sl & (R - 1);
    const u32* const y = (const u32*)A.y + ((size_t)pi * A.i0 + A.i1 + (sl - l) + i) * (N / 16) + (l << lnp) + w;
    u32* const x = (u32*)A.x + ((size_t)pi * A.count + sl) * (N / 16) + (w << lr) + i;
    V4<u32> v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = load4<u32>(y + (size_t)u * (N / 16));
#pragma unroll
    for (int u = 0; u < 4; ++u) store4<u32>(x + ((size_t)u << lr), v[0].v[u], v[1].v[u], v[2].v[u], v[3].v[u]);
}

// Digit planes: a block = 64 x 64 (rows a multiple of 64, columns of 4), a thread 4 x 4, transposed in registers: a warp reads
// and writes whole 32-byte sectors. The four balanced base-256 digits of a centred v are the bytes of v + 0x80808080 less 128.
// byte t of the words x[0..4) as word t
__device__ __forceinline__ void bytes4(const u32 (&x)[4], u32 (&o)[4]) {
    const u32 a = (x[0] & 0x00ff00ffu) | ((x[1] & 0x00ff00ffu) << 8), b = ((x[0] >> 8) & 0x00ff00ffu) | (x[1] & 0xff00ff00u);
    const u32 c = (x[2] & 0x00ff00ffu) | ((x[3] & 0x00ff00ffu) << 8), d = ((x[2] >> 8) & 0x00ff00ffu) | (x[3] & 0xff00ff00u);
    o[0] = (a & 0xffffu) | (c << 16), o[1] = (b & 0xffffu) | (d << 16);
    o[2] = (a >> 16) | (c & 0xffff0000u), o[3] = (b >> 16) | (d & 0xffff0000u);
}
__global__ void __launch_bounds__(256) digits_k(PcmmArgs A) {
    const size_t rows = A.i0, cols = A.i1, count = 2 * cols * rows;
    const u32 pi = blockIdx.z, p = A.p[pi];
    const size_t r = blockIdx.y * (size_t)64 + 4 * (threadIdx.x & 15), c = blockIdx.x * (size_t)64 + 4 * (threadIdx.x >> 4);
    if (c >= cols) return;
    V4<u32> v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = load4<u32>((const u32*)A.y + (pi * rows + r + i) * cols + c);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        u32 x[4], o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = ((v[i].v[u] > p / 2 ? v[i].v[u] - p : v[i].v[u]) + 0x80808080u) ^ 0x80808080u;
        bytes4(x, o);
#pragma unroll
        for (int t = 0; t < 4; ++t) *(u32*)((char*)A.x + t * count + (pi * cols + c + u) * rows + r) = o[t];
    }
}
// The seven balanced digits of the integer v = x mod q0 q1 <= 2^56 instead of four for each prime: v + 128 (256^7 - 1) / 255
// less q0 q1 where that passes 2^56, so every byte less 128 is a digit and the sum is v or v - q0 q1.
struct Joint {
    u32 p0, p1, up;    // up = a multiple of p1, at least p0
    u32 inv, invs;     // p0^-1 mod p1
    u64 q;             // p0 p1
};
__global__ void __launch_bounds__(256) digits7_k(PcmmArgs A, Joint J) {
    const size_t rows = A.i0, cols = A.i1, count = cols * rows;
    const size_t r = blockIdx.y * (size_t)64 + 4 * (threadIdx.x & 15), c = blockIdx.x * (size_t)64 + 4 * (threadIdx.x >> 4);
    if (c >= cols) return;
    V4<u32> v[2][4];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) v[k][i] = load4<u32>((const u32*)A.y + (k * rows + r + i) * cols + c);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        u32 lo[4], hi[4], a[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 x0 = v[0][i].v[u], x1 = v[1][i].v[u];
            u64 y = x0 + (u64)J.p0 * mul_shoup<u32>(x1 + J.up - x0, J.inv, J.invs, J.p1) + 0x80808080808080ull;
            if (y >> 56) y -= J.q;
            lo[i] = (u32)y ^ 0x80808080u, hi[i] = (u32)(y >> 32) ^ 0x808080u;
        }
        bytes4(lo, a), bytes4(hi, b);
        char* const o = (char*)A.x + (c + u) * rows + r;
#pragma unroll
        for (int t = 0; t < 4; ++t) *(u32*)(o + t * count) = a[t];
#pragma unroll
        for (int t = 0; t < 3; ++t) *(u32*)(o + (4 + t) * count) = b[t];
    }
}

// sum_e G_e 256^e mod p, |G_e| < 2^31, E <= 7: the planes from 2^32 on and the four below as 64-bit sums, a multiple of p
// above 2^56 making each nonnegative
__device__ __forceinline__ u32 horner(const int32_t (&g)[7], u32 p, u64 mu) {
    const int64_t off = (int64_t)p << 30;
    const int64_t lo = (int64_t)g[0] + ((int64_t)g[1] << 8) + ((int64_t)g[2] << 16) + ((int64_t)g[3] << 24);
    const int64_t hi = (int64_t)g[4] + ((int64_t)g[5] << 8) + ((int64_t)g[6] << 16);
    const u32 r32 = 0u - (u32)(mu >> 32) * p;  // 2^32 mod p
    return mmf::red64((u64)mmf::red64((u64)(hi + off), p, mu) * r32 + (u64)(lo + off), p, mu);
}
template <int E>
__global__ void __launch_bounds__(256) recombine_k(PcmmArgs A) {
    const u32 c2 = 2 * (u32)A.i3, count = (u32)A.i0 * c2;
    const u32 k = 4 * (blockIdx.x * 256 + threadIdx.x);
    if (k >= count) return;
    const u32 r = k / c2, cc = k % c2, pi = cc >= (u32)A.i3 ? 1 : 0;
    const u32 p = A.p[pi];
    const u64 mu = A.mu[pi];
    int32_t g[4][7] = {};
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const V4<u32> v = load4<u32>((const u32*)A.y + (size_t)e * count + k);
#pragma unroll
        for (int u = 0; u < 4; ++u) g[u][e] = (int32_t)v.v[u];
    }
    u32 y[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) y[u] = horner(g[u], p, mu);
    store4<u32>((u32*)A.x + ((size_t)pi * A.i2 + A.i1 + r) * A.i3 + (cc - pi * A.i3), y[0], y[1], y[2], y[3]);
}

// Y[pi][i1 + r][c] of both primes from y = G [i0 rows][E = i4 <= 10][i3 cols], the exponents of the seven-digit form
template <int E>
__global__ void __launch_bounds__(256) recombine7_k(PcmmArgs A) {
    const u32 cols = A.i3, count = (u32)A.i0 * cols, k = 4 * (blockIdx.x * 256 + threadIdx.x);
    if (k >= count) return;
    const u32 r = k / cols, c = k % cols;
    int64_t s[4][3] = {};
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const V4<u32> v = load4<u32>((const u32*)A.y + ((size_t)r * E + e) * cols + c);
#pragma unroll
        for (int u = 0; u < 4; ++u) s[u][e >> 2] += (int64_t)(int32_t)v.v[u] << (8 * (e & 3));
    }
#pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
        const u32 p = A.p[pi];
        const u64 mu = A.mu[pi], off = (u64)p << 30;  // a multiple of p above 2^56: nonnegative sums
        const u32 r32 = 0u - (u32)(mu >> 32) * p;     // 2^32 mod p
        u32 y[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const u32 h = mmf::red64((u64)s[u][2] + off, p, mu);
            const u32 m = mmf::red64((u64)h * r32 + (u64)s[u][1] + off, p, mu);
            y[u] = mmf::red64((u64)m * r32 + (u64)s[u][0] + off, p, mu);
        }
        store4<u32>((u32*)A.x + ((size_t)pi * A.i2 + A.i1 + r) * cols + c, y[0], y[1], y[2], y[3]);
    }
}

// the launches
inline int log2_of(int x) {
    int l = 0;
    while ((1 << l) < x) ++l;
    return (1 << l) == x ? l : -1;
}
// false: not taken (the kernel of pcmm.cuh runs)
template <class W>
bool launch(const PcmmArgs& A, cudaStream_t s) {
    const int n = A.n;
    Consts K;
    auto wide = [](size_t m) { return (unsigned)(m / 1024); };  // blocks of 256 threads x 4 words
    switch (A.op) {
        case PCMM_IN_RESCALE: {
            const int ns = A.i4 ? A.i4 : 4;
            if (ns != 3 && ns != 4) return false;
            Rescale R{};
            for (int i = 0; i < ns; ++i) {
                if (A.p[i] < 2 || A.p[i] >= (1u << 31)) return false;
                R.p[i] = A.p[i], R.m[i] = (u32)((1ull << 32) / A.p[i]);
            }
            for (int i = 0; i < 5; ++i) {
                const u32 p = A.p[i < 3 ? i : i - 3];
                if (i < 3 && ns == 3) continue;
                if (A.c[i] >= p) return false;
                R.c[i] = A.c[i], R.cs[i] = mmf::companion(A.c[i], p);
            }
            for (int i = 0; i < 3 && ns == 4; ++i) R.d3[i] = A.p[3] % A.p[i];
            for (int i = 0; i < 2; ++i) R.d2[i] = A.p[2] % A.p[i];
            in_rescale_k<W><<<dim3(wide(N), 2), 256, 0, s>>>(A, R, ns);
            return true;
        }
        case PCMM_KS_DIGITS:
            if (n % 1024 || A.count < 1 || A.count > 65535) return false;
            {
                u32 c[3] = {A.c[0], A.c[1], 0};
                if (!mmf::consts(K, A.p, A.mu, c, 3)) return false;
            }
            ks_digits_k<<<dim3(wide(n), A.count), 256, 0, s>>>(A, K);
            return true;
        case PCMM_KS_MAC:
            if (n % 1024 || A.i0 < 1 || A.i0 > 65535 || !mmf::consts(K, A.p, A.mu, nullptr, 3)) return false;
            ks_mac_k<<<dim3(wide(n), A.i0, 3), 256, 0, s>>>(A);
            return true;
        case PCMM_MOD_DOWN: {
            u32 c[3] = {A.c[0], A.c[1], 0};
            if (n % 1024 || !mmf::consts(K, A.p, A.mu, c, 3)) return false;
            mod_down_k<<<dim3(wide(n), A.i0, 2), 256, 0, s>>>(A, K);
            return true;
        }
        case PCMM_NTT:
        case PCMM_INTT: {
            const bool inv = A.op == PCMM_INTT;
            if (!A.z || !mmf::consts(K, A.p, A.mu, inv ? A.c : nullptr, 3)) return false;
            const mmf::NttF F{(u32*)A.x, (const u32*)A.tw, (const u32*)A.z, n, A.i0, 3, K};
            return inv ? mmf::launch_ntt<true>(F, A.count, s) : mmf::launch_ntt<false>(F, A.count, s);
        }
        case PCMM_MLWE_A:
        case PCMM_PACK_C: {
            const int lr = log2_of(A.i2), lnp = log2_of(A.i3);
            if (lr < 0 || lnp < 0 || lr + lnp != PC_LOGN - 4) return false;
            if (lr < 2 || lnp < 2 || (A.op == PCMM_MLWE_A ? A.count != 16 << lr : A.count % (1 << lr) != 0)) return false;
            if (A.op == PCMM_MLWE_A) mlwe_a_k<<<dim3(N / 16 / 256, 1u << lr, 2), 256, 0, s>>>(A, lr, lnp);
            else pack_c_k<<<dim3(A.count, 2), 256, 0, s>>>(A, lr, lnp);
            return true;
        }
        case PCMM_DIGITS:
            if (A.i0 % 64 || A.i1 % 4 || A.i0 / 64 > 65535) return false;
            digits_k<<<dim3((A.i1 + 63) / 64, A.i0 / 64, 2), 256, 0, s>>>(A);
            return true;
        case PCMM_RECOMBINE: {
            const size_t count = (size_t)A.i0 * 2 * A.i3;
            if (A.i4 < 4 || A.i4 > 7 || A.i3 % 4 || count >= (1ull << 32) - 1024 || !mmf::consts(K, A.p, A.mu, nullptr, 2)) return false;
            const unsigned g = (unsigned)((count + 1023) / 1024);
            if (A.i4 == 4) recombine_k<4><<<g, 256, 0, s>>>(A);
            else if (A.i4 == 5) recombine_k<5><<<g, 256, 0, s>>>(A);
            else if (A.i4 == 6) recombine_k<6><<<g, 256, 0, s>>>(A);
            else recombine_k<7><<<g, 256, 0, s>>>(A);
            return true;
        }
        default: return false;
    }
}
// The ops only this file has (asked for by the driver: PC_TUNE_PCMM_KS, PC_TUNE_PCMM_JOINT). false: arguments out of range
inline bool launch_own(const PcmmArgs& A, cudaStream_t s) {
    Consts K;
    switch (A.op) {
        case PCMM_KS_FWD: {
            const u32 c[3] = {A.c[0], A.c[1], 0};
            if (A.n != 4096 || A.i0 < 1 || A.i1 < 1 || A.i2 < 1 || !mmf::consts(K, A.p, A.mu, c, 3)) return false;
            ks_fwd_k<<<(unsigned)((A.i1 + A.i2 - 1) / A.i2 * 3 * A.i0), 256, 0, s>>>(A, K);
            return true;
        }
        case PCMM_KS_INV: {
            if (A.n != 4096 || A.i0 < 1 || A.i1 < 1 || A.count < 1 || !A.z || !mmf::consts(K, A.p, A.mu, A.c, 3)) return false;
            const mmf::NttF F{(u32*)A.x, (const u32*)A.tw, (const u32*)A.z, 4096, A.i0, 3, K};
            ks_inv_k<<<(unsigned)A.count, 256, 0, s>>>(F, (const u32*)A.y, A.i1, A.count);
            return true;
        }
        case PCMM_DIGITS7: {
            Joint J{A.p[0], A.p[1], 0, A.c[0], 0, (u64)A.p[0] * A.p[1]};
            if (A.i0 % 64 || A.i1 % 4 || A.i0 / 64 > 65535 || J.q > (1ull << 56) || !mmf::consts(K, A.p, A.mu, nullptr, 2)) return false;
            J.up = (J.p0 + J.p1 - 1) / J.p1 * J.p1, J.invs = mmf::companion(J.inv, J.p1);
            if ((u64)J.up + J.p1 > 0xffffffffull || (u64)J.inv * (J.p0 % J.p1) % J.p1 != 1) return false;
            digits7_k<<<dim3((A.i1 + 63) / 64, A.i0 / 64), 256, 0, s>>>(A, J);
            return true;
        }
        case PCMM_RECOMBINE7: {
            const size_t count = (size_t)A.i0 * A.i3;
            if (A.i4 < 7 || A.i4 > 10 || A.i3 % 4 || count >= (1ull << 32) - 1024 || !mmf::consts(K, A.p, A.mu, nullptr, 2)) return false;
            const unsigned g = (unsigned)((count + 1023) / 1024);
            if (A.i4 == 7) recombine7_k<7><<<g, 256, 0, s>>>(A);
            else if (A.i4 == 8) recombine7_k<8><<<g, 256, 0, s>>>(A);
            else if (A.i4 == 9) recombine7_k<9><<<g, 256, 0, s>>>(A);
            else recombine7_k<10><<<g, 256, 0, s>>>(A);
            return true;
        }
        default: return false;
    }
}
// the table's launcher
template <class W>
int launch_any(const PcmmArgs* a, cudaStream_t s) {
    if (a->op >= PCMM_KS_FWD) return launch_own(*a, s) ? (int)cudaGetLastError() : (int)cudaErrorInvalidValue;
    if (tune().pcmm && launch<W>(*a, s)) return (int)cudaGetLastError();
    return pcmm::launch<W>(a, s);
}
}  // namespace pcmmf
}  // namespace pc
