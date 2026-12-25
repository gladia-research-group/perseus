// PC_TUNE_CCMM: the CCMM ops that carry its arithmetic (ccmm.cuh), as pcmmfast.cuh does for the PCMM. Same buffers, same
// words; an op or a shape not taken here runs the kernel of ccmm.cuh. The transforms need the companion tables
// (CcmmArgs::z of NTT / INTT; null: not taken).
#pragma once
#include "ccmm.cuh"
#include "pcmmfast.cuh"

namespace pc {
namespace ccmmf {
using ccmm::D;
using ccmm::KY;
using ccmm::NP;
using ccmm::NQ;
using mmf::Consts;
using mmf::u32;
using mmf::u64;

template <class T>
__global__ void __launch_bounds__(256) ks_digits_k(CcmmArgs A, Consts K) {
    const size_t n = A.n, polys = A.count, k = 4 * (blockIdx.x * (size_t)256 + threadIdx.x), at = blockIdx.y * n + k;
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const V4<T> v = load4<T>((const T*)A.y + (size_t)j * A.s[0] + (size_t)blockIdx.y * A.s[1] + k);
        u32 x[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) x[u] = mul_shoup<u32>((u32)v.v[u], K.c[j], K.cs[j], K.p[j]);
#pragma unroll
        for (int pi = 0; pi < NP; ++pi) {
            u32 y[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) y[u] = pi == j ? x[u] : mmf::centred_mod(x[u], K.p[j], K.d[j][pi], K.p[pi], K.m[pi]);
            store4<u32>((u32*)A.x + ((size_t)j * NP + pi) * polys * n + at, y[0], y[1], y[2], y[3]);
        }
    }
}
__global__ void __launch_bounds__(256) ks_mac_k(CcmmArgs A) {
    const int q = blockIdx.y, pi = blockIdx.z;
    const size_t n = A.n, polys = A.count, k = 4 * (blockIdx.x * (size_t)256 + threadIdx.x);
    const u32 p = A.p[pi];
    const u64 mu = A.mu[pi];
    const u32* const Dg = (const u32*)A.y + (pi * polys + q) * n + k;
    const u32* const key = (const u32*)A.z + (size_t)q * A.s[0] + 2 * pi * n + k;
    u64 a[4], b[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) a[u] = b[u] = 0;
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const V4<u32> d = ldg4<u32>(Dg + j * NP * polys * n), ka = ldg4<u32>(key + (size_t)j * 2 * NP * n), kb = ldg4<u32>(key + ((size_t)j * 2 * NP + 1) * n);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            a[u] += (u64)d.v[u] * ka.v[u], b[u] += (u64)d.v[u] * kb.v[u];
            if (j == 1) a[u] = mmf::guard(a[u], p), b[u] = mmf::guard(b[u], p);
        }
    }
    u32 y[4], z[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) y[u] = mmf::red64(a[u], p, mu), z[u] = mmf::red64(b[u], p, mu);
    u32* const acc = (u32*)A.x + (pi * polys + q) * n + k;
    store4<u32>(acc, y[0], y[1], y[2], y[3]);
    store4<u32>(acc + NP * polys * n, z[0], z[1], z[2], z[3]);
}
__global__ void __launch_bounds__(256) mod_down_k(CcmmArgs A, Consts K) {
    const size_t n = A.n, polys = A.count, ab = blockIdx.z, k = blockIdx.y * n + 4 * (blockIdx.x * (size_t)256 + threadIdx.x);
    const u32* const acc = (const u32*)A.y + ab * NP * polys * n + k;
    u32* const out = (u32*)A.x + ab * NQ * polys * n + k;
    const V4<u32> c = load4<u32>(acc + NQ * polys * n);
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        V4<u32> v = load4<u32>(acc + i * polys * n);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const u32 t = mmf::centred_mod(c.v[u], K.p[NQ], K.d[NQ][i], K.p[i], K.m[i]);
            v.v[u] = mul_shoup<u32>(v.v[u] - t + K.p[i], K.c[i], K.cs[i], K.p[i]);
        }
        store4<u32>(out + i * polys * n, v.v[0], v.v[1], v.v[2], v.v[3]);
    }
}
// block = row r (grid y) x 8 values of u (grid x) x every t: a thread takes t .. t + 3 of one u, four digits per store
__global__ void __launch_bounds__(256) digits_k(CcmmArgs A) {
    const int r = blockIdx.y, part = r / D, i = r % D, u = blockIdx.x * 8 + (threadIdx.x >> 5), t = (threadIdx.x & 31) * 4;
    const u32 p = A.p[A.i0];
    const u32* const e = (const u32*)A.y + ((((size_t)part * NQ + A.i0) * D + t) * D + i) * KY + u;
    u32 x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 v = e[(size_t)j * D * KY];
        x[j] = ((v > p / 2 ? v - p : v) + 0x80808080u) ^ 0x80808080u;
    }
    const size_t per = (size_t)2 * D * D * KY;
    char* const o = (char*)A.x + ((size_t)u * 2 * D + r) * D + t;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int b = 8 * d;
        *(u32*)(o + d * per) = ((x[0] >> b) & 255u) | ((x[1] >> b) & 255u) << 8 | ((x[2] >> b) & 255u) << 16 | (x[3] >> b) << 24;
    }
}
// block = row r (grid y, from i1) x 16 columns c x every u: read along c, written along u
__global__ void __launch_bounds__(256) recombine_k(CcmmArgs A) {
    __shared__ u32 s[16][KY + 1];
    const int r = A.i1 + blockIdx.y, c0 = blockIdx.x * 16, t = threadIdx.x;
    const u32 p = A.p[A.i0];
    const u64 mu = A.mu[A.i0];
    {
        const int u = t & (KY - 1), c = (t / KY) * 4;
        const size_t gper = (size_t)KY * 2 * D * 2 * D;
        const u32* const G = (const u32*)A.y + ((size_t)u * 2 * D + r) * 2 * D + c0 + c;
        int32_t g[4][7];
#pragma unroll
        for (int e = 0; e < 7; ++e) {
            const V4<u32> v = load4<u32>(G + e * gper);
#pragma unroll
            for (int j = 0; j < 4; ++j) g[j][e] = (int32_t)v.v[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) s[c + j][u] = pcmmf::horner(g[j], p, mu);
    }
    __syncthreads();
    const int c = t & 15, u = (t >> 4) * 4;
    store4<u32>((u32*)A.x + (((size_t)A.i0 * 2 * D + r) * 2 * D + c0 + c) * KY + u, s[c][u], s[c][u + 1], s[c][u + 2], s[c][u + 3]);
}

// the launches
// false: not taken (the kernel of ccmm.cuh runs)
template <class W>
bool launch(const CcmmArgs& A, cudaStream_t s) {
    const int n = A.n;
    Consts K;
    switch (A.op) {
        case CCMM_KS_DIGITS:
            if (n % 1024 || A.s[0] % 4 || A.s[1] % 4 || A.count < 1 || A.count > 65535) return false;
            {
                u32 c[NP] = {A.c[0], A.c[1], A.c[2], A.c[3], 0};
                if (!mmf::consts(K, A.p, A.mu, c, NP)) return false;
            }
            if (A.i4) ks_digits_k<W><<<dim3(n / 1024, A.count), 256, 0, s>>>(A, K);
            else ks_digits_k<u32><<<dim3(n / 1024, A.count), 256, 0, s>>>(A, K);
            return true;
        case CCMM_KS_MAC:
            if (n % 1024 || A.s[0] % 4 || A.count < 1 || A.count > 65535 || !mmf::consts(K, A.p, A.mu, nullptr, NP)) return false;
            ks_mac_k<<<dim3(n / 1024, A.count, NP), 256, 0, s>>>(A);
            return true;
        case CCMM_MOD_DOWN: {
            u32 c[NP] = {A.c[0], A.c[1], A.c[2], A.c[3], 0};
            if (n % 1024 || A.count < 1 || A.count > 65535 || !mmf::consts(K, A.p, A.mu, c, NP)) return false;
            mod_down_k<<<dim3(n / 1024, A.count, 2), 256, 0, s>>>(A, K);
            return true;
        }
        case CCMM_NTT:
        case CCMM_INTT: {
            const bool inv = A.op == CCMM_INTT;
            if (!A.z || A.i0 < 1 || A.i1 < 1 || A.i1 > NP || !mmf::consts(K, A.p, A.mu, inv ? A.c : nullptr, A.i1)) return false;
            const mmf::NttF F{(u32*)A.x, (const u32*)A.tw, (const u32*)A.z, n, A.i0, A.i1, K};
            return inv ? mmf::launch_ntt<true>(F, A.count, s) : mmf::launch_ntt<false>(F, A.count, s);
        }
        case CCMM_DIGITS:
            if (A.i0 < 0 || A.i0 >= NQ) return false;
            digits_k<<<dim3(KY / 8, 2 * D), 256, 0, s>>>(A);
            return true;
        case CCMM_RECOMBINE: {
            const int nr = A.i2 > 0 ? A.i2 : 2 * D;
            if (A.i0 < 0 || A.i0 >= NQ || A.i1 < 0 || A.i2 < 0 || A.i1 + nr > 2 * D || A.p[A.i0] < (1u << 26) || A.p[A.i0] >= (1u << 31)) return false;
            recombine_k<<<dim3(2 * D / 16, nr), 256, 0, s>>>(A);
            return true;
        }
        default: return false;
    }
}
// the table's launcher
template <class W>
int launch_any(const CcmmArgs* a, cudaStream_t s) {
    if (tune().ccmm && launch<W>(*a, s)) return (int)cudaGetLastError();
    return ccmm::launch<W>(a, s);
}
}  // namespace ccmmf
}  // namespace pc
