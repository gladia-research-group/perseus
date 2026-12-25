// The column side of a small key switch in one launch, for ks_mid.cuh (PC_TUNE_KS_COL): the sources' inverse column pass, the
// base conversion and the targets' forward column pass. Five launches a key switch: inverse rows, this, the middle, this,
// forward rows. The steps are ntt_slab.cuh's KIND_CONV; what differs is what bounded it (measured on sm_100: 2 to 10 times its
// arithmetic):
//   - a warp owns a whole limb of the block's two columns (or 32 of its coefficients), so the transforms wait for their own
//     warp only, and the block meets three times: coefficients, targets' coefficients, done;
//   - no bank conflicts: a limb's 512 words lie as word lane + 32 j, limbs 520 words apart (the tensor cores' operands: lane
//     4 g + t reads point g of limb t), the transpose inside a warp on a diagonal;
//   - two blocks per SM (128 registers), or one of twice the warps when the launch has no block for every SM.
//   K.nrows > 0: the key rows the middle launch will read go into L2 meanwhile (PC_TUNE_KS_KPF & 2): this launch computes, and
//   leaves the memory idle.
//   Words of the passes on either side: row r, column X at r 256 + X, or (TILE, PC_TUNE_KS_COL=2) four rows interleaved,
//   (r / 4) 1024 + 4 X + r % 4. A block's two columns by four rows are then one 32-byte sector, moved by two lanes, where
//   the plain order moves eight bytes of each sector; the row kernels (4 rows a block) turn the order in shared memory.
#pragma once
#include "arith.cuh"
#include "bconv.cuh"
#include "ks.cuh"
#include "ntt.cuh"
#include "ntt_slab.cuh"
#include "tune.cuh"

namespace pc {
namespace kscol {
using W = uint32_t;
using namespace ntt;
constexpr int SRC_MAX = 15, LIMB = 512 + 8;

#ifdef PC_HOST_EMU
__align__(16) static char kc_sm[1 << 20];
#else
extern __shared__ __align__(16) char kc_sm[];
#endif
struct Mem {
    uint2* sc;     // [ns][2] the last inverse stage's (w s, companion) and the row scalar s
    uint64_t* rc;  // [16] floor(2^59 / b_i), and
    double* rb;    // [16] 1 / b_i: the exact jobs' estimate
    uint32_t* fr;  // [g / 4][32][8] the conversion constants' bytes (bconv_tc.cuh)
    uint4* sk;     // [g] p, floor(2^48 / p), 0, -p; g a multiple of 4
    W* y;          // [ns + 1][LIMB] the sources' coefficients and u
    W* b;          // [g][LIMB] the targets
};
__host__ __device__ __forceinline__ size_t mem_at(char* p, int ns, int nt, Mem* M) {
    const int g = (nt + 3) & ~3;
    const size_t n[7] = {sizeof(uint2) * 2 * ns, 8 * 16, 8 * 16, sizeof(W) * 64 * g, sizeof(uint4) * g, sizeof(W) * LIMB * (ns + 1), sizeof(W) * LIMB * g};
    size_t o[8] = {};
    for (int i = 0; i < 7; ++i) o[i + 1] = o[i] + ((n[i] + 15) & ~(size_t)15);
    if (M) *M = {(uint2*)(p + o[0]), (uint64_t*)(p + o[1]), (double*)(p + o[2]), (uint32_t*)(p + o[3]), (uint4*)(p + o[4]), (W*)(p + o[5]), (W*)(p + o[6])};
    return o[7];
}
// a warp's transpose, in the limb's own 512 words: element (a, b) of column c. Lanes that differ in a, or in b, meet no bank twice
__device__ __forceinline__ int diag(int a, int b, int c) { return 32 * a + 2 * ((a + b) & 15) + c; }

// the 15 twiddle pairs of the four stages of 16 rows, stage s (1 << s of them) from 1 << s on: `g` < 0 the stages m = 1..8 (the same
// for all), else m = 16..128 of the rows 16 g .. 16 g + 15
struct Tw16 {
    W w[16], s[16];
};
__device__ __forceinline__ void tw16(Tw16& t, const W* w, const W* ws, int g) {
    auto one = [&](W* o, const W* p) {
        if (g < 0) {
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const uint4 v = __ldg((const uint4*)(p + i));
                o[i] = v.x, o[i + 1] = v.y, o[i + 2] = v.z, o[i + 3] = v.w;
            }
        } else {
            o[1] = __ldg(p + 16 + g);
            const uint2 a = __ldg((const uint2*)(p + 32 + 2 * g));
            o[2] = a.x, o[3] = a.y;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const uint4 v = __ldg((const uint4*)(p + (i ? 128 + 8 * g + 4 * (i - 1) : 64 + 4 * g)));
                o[4 + 4 * i] = v.x, o[5 + 4 * i] = v.y, o[6 + 4 * i] = v.z, o[7 + 4 * i] = v.w;
            }
        }
    };
    one(t.w, w), one(t.s, ws);
}
// column X of rows 16 q .. 16 q + 15 of a limb
template <bool TILE>
__device__ __forceinline__ void rd16(W (&x)[16], const W* a, int q, int X) {
#pragma unroll
    for (int u = 0; u < 16; u += TILE ? 4 : 1) {
        if constexpr (TILE) {
            const uint4 v = *(const uint4*)boff(a, ((4 * q + u / 4) * 1024 + 4 * X) << 2);
            x[u] = v.x, x[u + 1] = v.y, x[u + 2] = v.z, x[u + 3] = v.w;
        } else {
            x[u] = *boff(a, ((16 * q + u) * 256 + X) << 2);
        }
    }
}
template <bool TILE>
__device__ __forceinline__ void wr16(const W (&x)[16], W* a, int q, int X) {
#pragma unroll
    for (int u = 0; u < 16; u += TILE ? 4 : 1) {
        if constexpr (TILE) *(uint4*)boff(a, ((4 * q + u / 4) * 1024 + 4 * X) << 2) = make_uint4(x[u], x[u + 1], x[u + 2], x[u + 3]);
        else *boff(a, ((16 * q + u) * 256 + X) << 2) = x[u];
    }
}

template <class MM, int L, int TH, bool TILE>
__global__ void __launch_bounds__(TH, 512 / TH) ks_cols(ConvNttArgs A, KsArgs K, int sh) {
    constexpr int WP = TH / 32;
    pdl_trigger();
    if (K.nrows > 0) {  // 1 KB a thread: digit, part, row, run
        const uint32_t all = (uint32_t)(K.ndig * 2 * K.nrows) << 8, step = gridDim.x * gridDim.y * TH;
        for (uint32_t i = (blockIdx.y * gridDim.x + blockIdx.x) * TH + threadIdx.x; i < all; i += step) {
            const int e = i >> 8, h = e & 1, d = (e >> 1) / K.nrows, r = (e >> 1) % K.nrows;
            prefetch_l2_run((const W*)(h ? K.ka[0] : K.kb[0]) + ks::key_row((int)K.rows[r], K.nq, sh) + d * K.key_digit_stride + (i & 255) * 256, 1024);
        }
    }
    const int job = blockIdx.y;
    int ns = A.ns, nt = A.nt, s0 = job * ns, d0 = job * nt;
    if (ns == 0) {  // jobs of different shapes, one after the other in both row lists
        s0 = d0 = 0;
        for (int j = 0; j < job; ++j) s0 += A.jobs[j].nsrc, d0 += A.jobs[j].ntgt;
        ns = A.jobs[job].nsrc, nt = A.jobs[job].ntgt;
    }
    Mem M;
    mem_at(kc_sm, ns, nt, &M);
    const NttArgs& S = A.inv;
    const NttArgs& T = A.fwd;
    const PrimeConst* const pr = T.pr;
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, q = lane >> 1, c = lane & 1, X = blockIdx.x * 2 + c;

    // ---- constants, read before the wait
    const BconvJob& J = A.jobs[job];
    const int exact = J.exact;
    const W* const pool = (const W*)A.pool + J.pool_off;  // args.cuh, BConv: the pool's layout
    const W* const mat = pool + 3 * ns + 2 * nt;
    {
        const W *rb = mat, *bm = mat, *rc = mat;
        if (exact) {
            rb = mat + ns * nt;
            while ((uintptr_t)rb & 7) ++rb;
            bm = rb + 2 * ns, rc = bm + nt;
            while ((uintptr_t)rc & 7) ++rc;
            if (t < ns) M.rb[t] = ((const double*)rb)[t], M.rc[t] = ((const uint64_t*)rc)[t];
        }
        if (t < ((nt + 3) & ~3)) {
            const uint32_t p = t < nt ? (uint32_t)pr[T.rprime[d0 + t]].p : 1u;
            M.sk[t] = make_uint4(p, t < nt ? (uint32_t)((1ull << 48) / p) : 0u, 0u, 0u - p);
        }
        for (int x = t; x < 16 * ((nt + 3) & ~3); x += TH) {  // the constants' bytes, as bconv_body_tc
            const int i = x & 15, k = x >> 4;
            uint32_t v[4] = {0u, 0u, 0u, 0u};
            if (k < nt && i <= ns) {
                const uint32_t p = (uint32_t)pr[T.rprime[d0 + k]].p, m8 = (uint32_t)((1ull << 40) / p);
                v[0] = i < ns ? mat[i * nt + k] : exact ? p - bm[k] : 0u;
#pragma unroll
                for (int a = 1; a < 4; ++a) {
                    const uint32_t r = (v[a - 1] << 8) - __umulhi(v[a - 1], m8) * p;  // 2^8 v mod p, in [0, 2p)
                    v[a] = min(r, r - p);
                }
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t o = 0;
#pragma unroll
                for (int a = 0; a < 4; ++a) o |= ((v[a] >> (8 * b)) & 255u) << (8 * a);
                M.fr[((k >> 2) * 32 + 4 * (2 * (k & 3) + (b & 1)) + (i & 3)) * 8 + (i >> 3) * 4 + (b >> 1) * 2 + ((i >> 2) & 1)] = o;
            }
        }
        if (t < ns) {
            const int pid = S.rprime[s0 + t];
            const PrimeConst& z = pr[pid];
            W ni = S.es ? ((const W*)S.es)[s0 + t] : ((const W*)S.ninv)[pid], nis = S.es ? ((const W*)S.ess)[s0 + t] : ((const W*)S.ninvs)[pid];
            if (!J.prescaled) ni = MM::mul(ni, pool[2 * ns + t], z), nis = (W)(((uint64_t)ni << 32) / z.p);
            M.sc[2 * t] = fold_scalar(((const W*)S.iw)[(size_t)pid * N + 1], ni, nis, (W)z.p, z.mu_lo);
            M.sc[2 * t + 1] = make_uint2(ni, nis);
        }
    }
    W x[16];
    Tw16 z;
    __syncthreads();

    // ---- the sources in coefficient form, a limb a warp
    bool waited = false;
    for (int i = wp; i < ns; i += WP) {
        const int pid = S.rprime[s0 + i];
        const W p = (W)pr[pid].p, p2 = kp<W>(p, 2);
        const W *const w = (const W*)S.iw + (size_t)pid * N, *const ws = (const W*)S.iws + (size_t)pid * N;
        W* const y = M.y + i * LIMB;
        tw16(z, w, ws, q);
        if (!waited) pdl_wait(), waited = true;
        rd16<TILE>(x, (const W*)S.base + (size_t)S.roff[s0 + i] * N, q, X);
#pragma unroll
        for (int s = 3; s >= 0; --s) {  // m = 128..16
            const int h = 8 >> s;
#pragma unroll
            for (int u = 0; u < 16; ++u)
                if ((u & h) == 0) {
                    const int k = (1 << s) + u / (2 * h);
                    gs_lz<W, L>(x[u], x[u + h], z.w[k], z.s[k], p, p2);
                }
        }
        tw16(z, w, ws, -1);
#pragma unroll
        for (int u = 0; u < 16; ++u) y[diag(u, q, c)] = x[u];
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = y[diag(q, j, c)];
        __syncwarp();
#pragma unroll
        for (int s = 3; s >= 1; --s) {  // m = 8..2
            const int h = 8 >> s;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if ((j & h) == 0) {
                    const int k = (1 << s) + j / (2 * h);
                    gs_lz<W, L>(x[j], x[j + h], z.w[k], z.s[k], p, p2);
                }
        }
        const uint2 wn = M.sc[2 * i], ni = M.sc[2 * i + 1];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const W u = x[j], v = x[j + 8];
            x[j] = mul_shoup<W>(gs_sum<W, L>(u, v, p, p2), ni.x, ni.y, p);
            x[j + 8] = mul_shoup<W>(gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) y[lane + 32 * j] = x[j];
        __syncwarp();
    }
    if (!waited) pdl_wait();
    __syncthreads();

    // ---- the exact conversion's u as one more source
    if (exact) {
        for (int e = t; e < 512; e += TH) {
            const W* const y = M.y + e;
            uint32_t u;
            if (exact == 2) {
                u = (uint32_t)bconv::centre_u(ns, (((e >> 1) & 15) + 16 * (e >> 5)) * 256 + X);
            } else {  // bconv::int_round: the same estimate, the same fallback
                uint64_t f = 1ull << 58, g = 1;
                for (int i = 0; i < ns; ++i) {
                    const W v = y[i * LIMB];
                    f += (uint64_t)v * M.rc[i];
                    g += v;
                }
                const uint64_t r = f & ((1ull << 59) - 1);
                u = (uint32_t)(f >> 59);
                if (!(r >= (1ull << 19) && r + g + (1ull << 19) < (1ull << 59))) {
                    double v = 0.0;
                    for (int i = 0; i < ns; ++i) v = __fma_rn((double)y[i * LIMB], M.rb[i], v);
                    u = (uint32_t)floor(v + 0.5);
                }
            }
            M.y[ns * LIMB + e] = u;
        }
        __syncthreads();
    }

    // ---- the conversion: a warp takes 32 coefficients at a time (two products of 16) into every target. Lane 4 g + l: rows g and
    // g + 8 of a product, target l of four
    {
        const int g = lane >> 2, l = lane & 3, nk = ns + (exact ? 1 : 0);
        const bool two = nk > 8;
        for (int e = wp; e < 16; e += WP) {
            uint32_t a[2][2][4];  // [product][k-step]
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = 4 * j + l;
                const bool in = i < nk;
                const W* const y = M.y + (in ? i : 0) * LIMB + 32 * e + g;
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    a[d][j >> 1][2 * (j & 1)] = in ? y[16 * d] : 0u;
                    a[d][j >> 1][2 * (j & 1) + 1] = in ? y[16 * d + 8] : 0u;
                }
            }
            for (int k = 0; k < nt; k += 4) {
                const uint4* const fr = (const uint4*)(M.fr + ((k >> 2) * 32 + lane) * 8);
                const uint4 b0 = fr[0];
                int m[2][2][4] = {};
#pragma unroll
                for (int d = 0; d < 2; ++d) bconv::mma_u8(m[d][0], a[d][0], b0.x, b0.y), bconv::mma_u8(m[d][1], a[d][0], b0.z, b0.w);
                if (two) {
                    const uint4 b1 = fr[1];
#pragma unroll
                    for (int d = 0; d < 2; ++d) bconv::mma_u8(m[d][0], a[d][1], b1.x, b1.y), bconv::mma_u8(m[d][1], a[d][1], b1.z, b1.w);
                }
                const uint4 sk = M.sk[k + l];
                W* const o = M.b + (k + l) * LIMB + 32 * e + g;
#pragma unroll
                for (int d = 0; d < 2; ++d)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint32_t lo = (uint32_t)m[d][0][2 * r] + ((uint32_t)m[d][0][2 * r + 1] << 8);
                        const uint32_t hi = (uint32_t)m[d][1][2 * r] + ((uint32_t)m[d][1][2 * r + 1] << 8);
                        const uint32_t v = lo + (hi << 16) + __umulhi(hi + (lo >> 16), sk.y) * sk.w;  // in [0, 1.27 p)
                        o[16 * d + 8 * r] = min(v, v - sk.x);
                    }
            }
        }
    }
    __syncthreads();

    // ---- the targets, a limb a warp
    for (int k = wp; k < nt; k += WP) {
        const int row = d0 + k, pid = T.rprime[row];
        const W p = (W)pr[pid].p, p2 = kp<W>(p, 2), p8 = L == 2 ? kp<W>(p, 8) : (W)0;
        const W *const w = (const W*)T.fw + (size_t)pid * N, *const ws = (const W*)T.fws + (size_t)pid * N;
        W* const b = M.b + k * LIMB;
        tw16(z, w, ws, -1);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = b[lane + 32 * j];
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 4; ++s) {  // m = 1..8
            const int h = 8 >> s;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if ((j & h) == 0) {
                    const int i = (1 << s) + j / (2 * h);
                    ct_lz<W, L>(x[j], x[j + h], z.w[i], z.s[i], p, p2, p8, 1 + s);
                }
        }
        tw16(z, w, ws, q);
#pragma unroll
        for (int j = 0; j < 16; ++j) b[diag(j, q, c)] = x[j];
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = b[diag(q, u, c)];
#pragma unroll
        for (int s = 0; s < 4; ++s) {  // m = 16..128
            const int h = 8 >> s;
#pragma unroll
            for (int u = 0; u < 16; ++u)
                if ((u & h) == 0) {
                    const int i = (1 << s) + u / (2 * h);
                    ct_lz<W, L>(x[u], x[u + h], z.w[i], z.s[i], p, p2, p8, 5 + s);
                }
        }
        wr16<TILE>(x, (W*)T.base + (size_t)T.roff[row] * N, q, X);
    }
}
}  // namespace kscol
}  // namespace pc
