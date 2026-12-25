// Streamed-weight inner sums from coefficient rows (FIDESlib CoeffRows.cu multCoeffRowsSum):
//   out (+)= sum_r ct_r * pt_r,  pt_r[k] = round(rows_r[k] * scale) mod p_l, in the NTT domain,
// for n <= PC_COEFF_MAXT terms whose ciphertexts share one level (limbs 0..L-1). A plaintext never exists as an
// object: its float32 coefficient row (the weight as streamed from the host) is expanded on the fly.
//   cols_f32: per (term, limb) the NTT column pass with the expansion on its load (scale, round half to even like
//             FIDESlib's llrint, |m| reduced exactly, sign applied) -> scratch [term][limb][N];
//   rows_mac: per limb the NTT row pass of every term's scratch row, multiplied by the term's ciphertext parts and
//             summed in registers; one write of the output (or an add onto it: `accumulate`, chunks of a long sum).
// The column pass keeps the 32-column geometry of ntt.cuh's earlier column pass (32 rows per thread, ntt::PH transpose
// phases); the row pass is ntt.cuh's; both with another load / store. Semantics in args.cuh CoeffArgs.
// With L >= 3 limbs the rounding runs once per coefficient instead of once per (coefficient, limb): round_f32 writes
// m = round(f * scale) (the same double expression, clamp and count) as int64 after the scratch rows, and
// cols_f32<W, true> reduces it per limb (word for word the residues of `residue`; the overflow counter still counts L
// per clamped coefficient). rows_mac splits each 256-coefficient segment's terms over S = 1, 2 or 4 warps
// (CoeffArgs::pad bits 1-2 = 1 + log2 S, 0 = by the term count), the partial sums added mod p in shared memory: the
// residues are canonical (reduce_dw), so the sum is the same words in any term order. CoeffArgs::pad bit 0 forces the
// one-pass rounding; pad 3 (one-pass, one warp) is the kernel before both changes.
// CoeffArgs::m >= 2 (ABI 31): m sums over the same terms; the rounding and column passes take the n m rows as one
// launch, and rows_mac loads each term's ciphertext words once for the m sums (M accumulators a thread). Pad bits 3-4
// (two-pass path): the column passes of 2, 3 or 6 limbs in one block (cols_i64: each rounded coefficient read once).
// ABI 32, pad bit 6 (PC_COEFF_STORE): no sum; the expanded rows (the words rows_mac multiplies) stored to ct[q], W
// [L][N] each (rows_store). Pad bit 5 (PC_COEFF_NTT): rows[q] are such stored rows (16-byte aligned), read in place of
// the expansion (no rounding, column or row pass): rows_mac<.., 1>, the same words as the expanding launch. Pad bit 7
// (PC_COEFF_PACKED, u32 words, every prime of the limbs below 2^28): the stored rows packed, 28 bits a word
// (PC_PACK_BITS: one little-endian bit stream per limb, limb l at l * PC_PACK_ROW_WORDS words): rows_mac<.., 2>.
#pragma once
#include "arith.cuh"
#include "ntt.cuh"
#include "coeff_fp.cuh"

namespace pc {
namespace coeffrows {

// round(f * scale) half to even (clamped to +-2^62 past the int64 range; `inc` added to the counter per clamp)
__device__ __forceinline__ long long round_coeff(float f, double scale, unsigned long long* ovf, unsigned long long inc) {
    const double x = (double)f * scale;
    long long m;
    if (fabs(x) < 9.2e18) {
        m = __double2ll_rn(x);
    } else {
        m = x < 0 ? -(1ll << 62) : (1ll << 62);
        if (ovf) atomicAdd(ovf, inc);
    }
    return m;
}

// m mod p for a rounded coefficient (|m| < 2^63)
template <class W>
__device__ __forceinline__ W reduce_coeff(long long m, const PrimeConst& c) {
    const unsigned long long a = (unsigned long long)(m < 0 ? -m : m);
    W v;
    if constexpr (sizeof(W) == 2) v = (W)(a % c.p);
    else v = reduce_dw<W>((WideOf<W>)a, c);
    return (m < 0 && v != 0) ? (W)((W)c.p - v) : v;
}

// round(f * scale) mod p for a float32 coefficient (clamped to +-2^62 past the int64 range; counted)
template <class W>
__device__ __forceinline__ W residue(float f, double scale, const PrimeConst& c, unsigned long long* ovf) {
    return reduce_coeff<W>(round_coeff(f, scale, ovf, 1ull), c);
}

// rows of the launch: n terms of each of the m sums
__host__ __device__ __forceinline__ int nrows(const CoeffArgs& A) {
    return A.m > 1 ? A.n * A.m : A.n;
}

// the rounded coefficients (two-pass path): nrows x N int64 right after the nrows x L x N scratch words
template <class W>
__device__ __forceinline__ long long* rounded(const CoeffArgs& A) {
    return (long long*)((W*)A.scratch + (size_t)nrows(A) * A.L * N);
}

// pass 1 of the two-pass path: m = round(rows[r][k] * scale) once per coefficient; a clamp counts L (one per limb,
// as the one-pass path counts it). Grid (N / 1024, n), 4 coefficients a thread.
template <class W>
__global__ void __launch_bounds__(256) round_f32(CoeffArgs A) {
    const int r = blockIdx.y;
    const size_t k = ((size_t)blockIdx.x * 256 + threadIdx.x) * 4;
    const float4 f = *(const float4*)(A.rows[r] + k);
    const unsigned long long inc = (unsigned long long)A.L;
    longlong2* m = (longlong2*)(rounded<W>(A) + (size_t)r * N + k);
    m[0] = make_longlong2(round_coeff(f.x, A.scale, A.overflow, inc), round_coeff(f.y, A.scale, A.overflow, inc));
    m[1] = make_longlong2(round_coeff(f.z, A.scale, A.overflow, inc), round_coeff(f.w, A.scale, A.overflow, inc));
}

// the column pass on a 32-column block (x[j]: row wp + 8 j of column lane), stored to `a` (the block's first column of
// a scratch row); `s`: the block's transpose buffer (the caller syncs before reusing it)
template <class W>
__device__ __forceinline__ void col_pass(W (&x)[32], W* s, const W* w, const W* ws, W p, W* a, int lane, int wp) {
#pragma unroll
    for (int st = 0; st < 5; ++st) {
        const int h = 16 >> st;
        const int m = 1 << st;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if ((j & h) == 0) {
                const int i = j / (2 * h);
                ntt::ct_bf<W>(x[j], x[j + h], __ldg(w + m + i), __ldg(ws + m + i), p);
            }
        }
    }
#pragma unroll
    for (int ph = 0; ph < ntt::PH<W>; ++ph) {
        if (ph) __syncthreads();
#pragma unroll
        for (int j = ph * 32 / ntt::PH<W>; j < (ph + 1) * 32 / ntt::PH<W>; ++j) s[(wp + 8 * j - ph * 256 / ntt::PH<W>) * 32 + lane] = x[j];
        __syncthreads();
#pragma unroll
        for (int q = ph * 4 / ntt::PH<W>; q < (ph + 1) * 4 / ntt::PH<W>; ++q)
#pragma unroll
            for (int u = 0; u < 8; ++u) x[8 * q + u] = s[(8 * (wp + 8 * q) + u - ph * 256 / ntt::PH<W>) * 32 + lane];
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int g = wp + 8 * q;
        W* y = x + 8 * q;
        {
            const W tw = __ldg(w + 32 + g), tws = __ldg(ws + 32 + g);
#pragma unroll
            for (int u = 0; u < 4; ++u) ntt::ct_bf<W>(y[u], y[u + 4], tw, tws, p);
        }
        {
#pragma unroll
            for (int hb = 0; hb < 2; ++hb) {
                const W tw = __ldg(w + 64 + 2 * g + hb), tws = __ldg(ws + 64 + 2 * g + hb);
                ntt::ct_bf<W>(y[4 * hb], y[4 * hb + 2], tw, tws, p);
                ntt::ct_bf<W>(y[4 * hb + 1], y[4 * hb + 3], tw, tws, p);
            }
        }
        {
#pragma unroll
            for (int qb = 0; qb < 4; ++qb) {
                const W tw = __ldg(w + 128 + 4 * g + qb), tws = __ldg(ws + 128 + 4 * g + qb);
                ntt::ct_bf<W>(y[2 * qb], y[2 * qb + 1], tw, tws, p);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int u = 0; u < 8; ++u) a[(8 * (wp + 8 * q) + u) * 256 + lane] = x[8 * q + u];
}

// PRE: the coefficients come rounded (round_f32's int64), else from the float rows (one rounding per limb)
template <class W, bool PRE>
__global__ void __launch_bounds__(256) cols_f32(CoeffArgs A) {
    __shared__ W s[256 * 32 / ntt::PH<W>];
    const int r = blockIdx.y / A.L, l = blockIdx.y - r * A.L;
    W* a = (W*)A.scratch + ((size_t)r * A.L + l) * N + blockIdx.x * 32;
    const PrimeConst& pk = A.pr[l];
    const W p = (W)pk.p;
    const W* w = (const W*)A.fw + (size_t)l * N;
    const W* ws = (const W*)A.fws + (size_t)l * N;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    W x[32];
    if constexpr (PRE) {
        const long long* src = rounded<W>(A) + (size_t)r * N + blockIdx.x * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = reduce_coeff<W>(src[(wp + 8 * j) * 256 + lane], pk);
    } else {
        const float* src = A.rows[r] + blockIdx.x * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = residue<W>(src[(wp + 8 * j) * 256 + lane], A.scale, pk, A.overflow);
    }
    col_pass<W>(x, s, w, ws, p, a, lane, wp);
}

// the two-pass path's column passes with `lp` limbs a block: each rounded coefficient read once for the lp limbs
// (grid (8, nrows ceil(L / lp))); the words of cols_f32<W, true>
template <class W>
__global__ void __launch_bounds__(256) cols_i64(CoeffArgs A, int lp) {
    __shared__ W s[256 * 32 / ntt::PH<W>];
    const int ng = (A.L + lp - 1) / lp;
    const int r = blockIdx.y / ng, l0 = (blockIdx.y - r * ng) * lp, l1 = min(A.L, l0 + lp);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const long long* src = rounded<W>(A) + (size_t)r * N + blockIdx.x * 32;
    long long mv[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) mv[j] = src[(wp + 8 * j) * 256 + lane];
    for (int l = l0; l < l1; ++l) {
        if (l > l0) __syncthreads();
        const PrimeConst& pk = A.pr[l];
        W x[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = reduce_coeff<W>(mv[j], pk);
        col_pass<W>(x, s, (const W*)A.fw + (size_t)l * N, (const W*)A.fws + (size_t)l * N, (W)pk.p,
                    (W*)A.scratch + ((size_t)r * A.L + l) * N + blockIdx.x * 32, lane, wp);
    }
}

// ntt_fwd_rows on one 256-element segment R held by a warp: x in layout A (x[j] = element lane + 32 j) on entry,
// layout B (x[u] = element 8 lane + u) on exit
template <class W>
__device__ __forceinline__ void row_pass(W (&x)[8], W* sw, const W* w, const W* ws, W p, int R, int lane) {
    {
        const W tw = __ldg(w + 256 + R), tws = __ldg(ws + 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) ntt::ct_bf<W>(x[j], x[j + 4], tw, tws, p);
    }
    {
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int ti = 512 + 2 * R + hb;
            const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
            ntt::ct_bf<W>(x[4 * hb], x[4 * hb + 2], tw, tws, p);
            ntt::ct_bf<W>(x[4 * hb + 1], x[4 * hb + 3], tw, tws, p);
        }
    }
    {
#pragma unroll
        for (int qb = 0; qb < 4; ++qb) {
            const int ti = 1024 + 4 * R + qb;
            const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
            ntt::ct_bf<W>(x[2 * qb], x[2 * qb + 1], tw, tws, p);
        }
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) sw[lane + 32 * j + ((lane + 32 * j) >> 5)] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int e = 8 * lane + u;
        x[u] = sw[e + (e >> 5)];
    }
    {
        const int ti = 2048 + 8 * R + (lane >> 2);
        const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
        const bool lo = (lane & 2) == 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const W o = shfl_xor<W>(0xffffffffu, x[u], 2);
            const W U = lo ? x[u] : o, V = lo ? o : x[u];
            const W v = mul_shoup<W>(V, tw, tws, p);
            x[u] = lo ? add<W>(U, v, p) : sub<W>(U, v, p);
        }
    }
    {
        const int ti = 4096 + 16 * R + (lane >> 1);
        const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
        const bool lo = (lane & 1) == 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const W o = shfl_xor<W>(0xffffffffu, x[u], 1);
            const W U = lo ? x[u] : o, V = lo ? o : x[u];
            const W v = mul_shoup<W>(V, tw, tws, p);
            x[u] = lo ? add<W>(U, v, p) : sub<W>(U, v, p);
        }
    }
    {
        const int ti = 8192 + 32 * R + lane;
        const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
#pragma unroll
        for (int u = 0; u < 4; ++u) ntt::ct_bf<W>(x[u], x[u + 4], tw, tws, p);
    }
    {
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int ti = 16384 + 64 * R + 2 * lane + hb;
            const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
            ntt::ct_bf<W>(x[4 * hb], x[4 * hb + 2], tw, tws, p);
            ntt::ct_bf<W>(x[4 * hb + 1], x[4 * hb + 3], tw, tws, p);
        }
    }
    {
#pragma unroll
        for (int qb = 0; qb < 4; ++qb) {
            const int ti = 32768 + 128 * R + 4 * lane + qb;
            const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
            ntt::ct_bf<W>(x[2 * qb], x[2 * qb + 1], tw, tws, p);
        }
    }
}

// S warps per 256-coefficient segment: warp wp takes the terms r = wp % S (mod S); the partial sums meet in shared
// memory (canonical residues: the same words as one warp's sum)
// M: accumulators a thread (sums of the launch, A.m <= M; 1 = the one sum onto A.out)
// The 8 words a lane holds (coefficients 8 j .. 8 j + 7 of a packed limb row) as 7 words of 28-bit fields and back.
__device__ __forceinline__ void unpack8(const uint32_t* q, uint32_t (&c)[8]) {
    const uint32_t w0 = __ldg(q), w1 = __ldg(q + 1), w2 = __ldg(q + 2), w3 = __ldg(q + 3), w4 = __ldg(q + 4),
                   w5 = __ldg(q + 5), w6 = __ldg(q + 6);
    constexpr uint32_t K = (1u << PC_PACK_BITS) - 1;
    c[0] = w0 & K;
    c[1] = __funnelshift_r(w0, w1, 28) & K;
    c[2] = __funnelshift_r(w1, w2, 24) & K;
    c[3] = __funnelshift_r(w2, w3, 20) & K;
    c[4] = __funnelshift_r(w3, w4, 16) & K;
    c[5] = __funnelshift_r(w4, w5, 12) & K;
    c[6] = __funnelshift_r(w5, w6, 8) & K;
    c[7] = w6 >> 4;
}
__device__ __forceinline__ void pack8(uint32_t* q, const uint32_t (&c)[8]) {
    q[0] = c[0] | c[1] << 28;
    q[1] = c[1] >> 4 | c[2] << 24;
    q[2] = c[2] >> 8 | c[3] << 20;
    q[3] = c[3] >> 12 | c[4] << 16;
    q[4] = c[4] >> 16 | c[5] << 12;
    q[5] = c[5] >> 20 | c[6] << 8;
    q[6] = c[6] >> 24 | c[7] << 4;
}
static_assert(PC_PACK_BITS == 28 && PC_PACK_ROW_WORDS * 32 == PC_N * 28, "unpack8 / pack8: 8 x 28 bits in 7 words");

// NT: 0 = the rows expanded (scratch), 1 = stored NTT rows (PC_COEFF_NTT), read at the lane's 8 words of the segment,
// 2 = stored packed (PC_COEFF_PACKED: the lane's 7 words)
template <class W, class MM, int S, int M, int NT>
__global__ void __launch_bounds__(256) rows_mac(CoeffArgs A) {
    __shared__ W s[8][256 + 8];
    const int l = blockIdx.y;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int R = blockIdx.x * (8 / S) + wp / S, part = wp % S;
    const int m = M > 1 ? A.m : 1;
    const PrimeConst& pk = A.pr[l];
    const W p = (W)pk.p;
    const W* w = (const W*)A.fw + (size_t)l * N;
    const W* ws = (const W*)A.fws + (size_t)l * N;
    const size_t seg = (size_t)l * N + (size_t)R * 256 + 8 * lane;   // this lane's 8 outputs in a row-l polynomial
    W acc0[M][8], acc1[M][8];
#pragma unroll
    for (int k = 0; k < M; ++k) {
        if (k < m && A.accumulate && part == 0) {
            const W* o = (const W*)(M > 1 ? A.outs[k] : A.out);
            const V4<W> a0 = load4<W>(o + seg), a1 = load4<W>(o + seg + 4);
            const V4<W> b0 = load4<W>(o + A.part_stride + seg), b1 = load4<W>(o + A.part_stride + seg + 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc0[k][u] = a0.v[u]; acc0[k][4 + u] = a1.v[u];
                acc1[k][u] = b0.v[u]; acc1[k][4 + u] = b1.v[u];
            }
        } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) acc0[k][u] = acc1[k][u] = 0;
        }
    }
    for (int r = part; r < A.n; r += S) {
        const W* c0 = (const W*)A.ct[r] + seg;
        const W* c1 = c0 + A.part_stride;
        const V4<W> u0 = ldg4<W>(c0), u1 = ldg4<W>(c0 + 4), v0 = ldg4<W>(c1), v1 = ldg4<W>(c1 + 4);
#pragma unroll
        for (int k = 0; k < M; ++k) {
            if (k >= m) break;
            W x[8];
            if constexpr (NT == 2) {
                uint32_t c[8];
                unpack8((const uint32_t*)A.rows[k * A.n + r] + (size_t)l * PC_PACK_ROW_WORDS + 7 * (R * 32 + lane), c);
#pragma unroll
                for (int u = 0; u < 8; ++u) x[u] = (W)c[u];
            } else if constexpr (NT == 1) {
                const W* pt = (const W*)A.rows[k * A.n + r] + seg;
                const V4<W> p0 = ldg4<W>(pt), p1 = ldg4<W>(pt + 4);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    x[u] = p0.v[u];
                    x[4 + u] = p1.v[u];
                }
            } else {
                const W* sc = (const W*)A.scratch + ((size_t)(k * A.n + r) * A.L + l) * N + (size_t)R * 256;
#pragma unroll
                for (int j = 0; j < 8; ++j) x[j] = sc[lane + 32 * j];
                row_pass<W>(x, s[wp], w, ws, p, R, lane);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc0[k][u] = MM::reduce(wmul<W>(x[u], u0.v[u]) + acc0[k][u], pk);
                acc0[k][4 + u] = MM::reduce(wmul<W>(x[4 + u], u1.v[u]) + acc0[k][4 + u], pk);
                acc1[k][u] = MM::reduce(wmul<W>(x[u], v0.v[u]) + acc1[k][u], pk);
                acc1[k][4 + u] = MM::reduce(wmul<W>(x[4 + u], v1.v[u]) + acc1[k][4 + u], pk);
            }
        }
    }
    if constexpr (S > 1) {
        // the S partial sums of each segment onto its part-0 warp, one sum and ciphertext part at a time (s[wp] is
        // the warp's own row-pass buffer; the loop is over)
#pragma unroll
        for (int k = 0; k < M; ++k) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                W* acc = c ? acc1[k] : acc0[k];
                __syncthreads();
                if (part) {
#pragma unroll
                    for (int u = 0; u < 8; ++u) s[wp][8 * lane + u] = acc[u];
                }
                __syncthreads();
                if (!part) {
#pragma unroll
                    for (int q = 1; q < S; ++q)
#pragma unroll
                        for (int u = 0; u < 8; ++u) acc[u] = add<W>(acc[u], s[wp + q][8 * lane + u], p);
                }
            }
        }
        if (part) return;
    }
#pragma unroll
    for (int k = 0; k < M; ++k) {
        if (k >= m) break;
        W* o0 = (W*)(M > 1 ? A.outs[k] : A.out) + seg;
        W* o1 = o0 + A.part_stride;
        store4<W>(o0, acc0[k][0], acc0[k][1], acc0[k][2], acc0[k][3]);
        store4<W>(o0 + 4, acc0[k][4], acc0[k][5], acc0[k][6], acc0[k][7]);
        store4<W>(o1, acc1[k][0], acc1[k][1], acc1[k][2], acc1[k][3]);
        store4<W>(o1 + 4, acc1[k][4], acc1[k][5], acc1[k][6], acc1[k][7]);
    }
}

// PC_COEFF_STORE: the row pass of every row of the launch (scratch row q, the column pass's output) stored to ct[q]
// (W [L][N]; PK: packed, PC_PACK_ROW_WORDS a limb): x of rows_mac's product, word for word. Grid (32, L), a warp per
// 256-coefficient segment.
template <class W, bool PK>
__global__ void __launch_bounds__(256) rows_store(CoeffArgs A) {
    __shared__ W s[8][256 + 8];
    const int l = blockIdx.y;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int R = blockIdx.x * 8 + wp;
    const W p = (W)A.pr[l].p;
    const W* w = (const W*)A.fw + (size_t)l * N;
    const W* ws = (const W*)A.fws + (size_t)l * N;
    const size_t seg = (size_t)l * N + (size_t)R * 256 + 8 * lane;
    const int nr = nrows(A);
    for (int q = 0; q < nr; ++q) {
        const W* sc = (const W*)A.scratch + ((size_t)q * A.L + l) * N + (size_t)R * 256;
        W x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = sc[lane + 32 * j];
        row_pass<W>(x, s[wp], w, ws, p, R, lane);
        if constexpr (PK) {
            uint32_t c[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) c[u] = (uint32_t)x[u];
            pack8((uint32_t*)A.ct[q] + (size_t)l * PC_PACK_ROW_WORDS + 7 * (R * 32 + lane), c);
        } else {
            W* d = (W*)A.ct[q] + seg;
            store4<W>(d, x[0], x[1], x[2], x[3]);
            store4<W>(d + 4, x[4], x[5], x[6], x[7]);
        }
    }
}

template <class W, class MM, int M, int NT>
void launch_mac(const CoeffArgs* a, int split, cudaStream_t s) {
    switch (split) {
        case 1: rows_mac<W, MM, 1, M, NT><<<dim3(32, a->L), 256, 0, s>>>(*a); break;
        case 2: rows_mac<W, MM, 2, M, NT><<<dim3(64, a->L), 256, 0, s>>>(*a); break;
        default: rows_mac<W, MM, 4, M, NT><<<dim3(128, a->L), 256, 0, s>>>(*a); break;
    }
}

template <class W, class MM, int NT>
void launch_macs(const CoeffArgs* a, int m, int split, cudaStream_t s) {
    if (m == 1) launch_mac<W, MM, 1, NT>(a, split, s);
    else if (m == 2) launch_mac<W, MM, 2, NT>(a, split, s);
    else launch_mac<W, MM, 4, NT>(a, split, s);
}

// The two passes on ntt.cuh's lazy butterflies (L = CoeffArgs::lazy): 16-column blocks, words below 12p in the scratch;
// blocks of RB rows, each row's terms dealt over TS warps (more threads with shorter chains on a launch short of a wave;
// their partial sums meet in shared memory), canonical words before the products, sums reduced every 8. Same words.
template <int L>
__global__ void __launch_bounds__(256) cols_f32_lz(CoeffArgs A) {
    using W = uint32_t;
    __shared__ W s[256 * 16];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int r = blockIdx.y / A.L, l = blockIdx.y - r * A.L;
    const uint32_t c = threadIdx.x & 15, q = threadIdx.x >> 4;
    st[threadIdx.x] = ntt::tw2((const W*)A.fw + (size_t)l * N, (const W*)A.fws + (size_t)l * N, threadIdx.x);
    const float* const src = A.rows[r] + blockIdx.x * 16 + c;
    W* const a = (W*)A.scratch + ((size_t)r * A.L + l) * N + blockIdx.x * 16 + c;
    const PrimeConst& pk = A.pr[l];
    const W p = (W)pk.p;
    const W p2 = ntt::kp<W>(p, 2);
    const W p8 = L == 2 ? ntt::kp<W>(p, 8) : (W)0;
    W x[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = residue<W>(src[(q + 16 * j) * 256], A.scale, pk, A.overflow);
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {  // m = 1..8
        const int h = 8 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                ntt::ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, sg + 1);
            }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) s[(q + 16 * j) * 16 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = s[(16 * q + u) * 16 + c];
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {  // m = 16..128
        const int h = 8 >> sg, m = 16 << sg;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 4) * q + u / (2 * h)];
                ntt::ct_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2, p8, sg + 5);
            }
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) *ntt::boff(a, ((16 * q + u) * 256) << 2) = x[u];
}

// ntt_fwd_rows_d's stages on one segment (layouts as row_pass), canonical words on exit
template <int L>
__device__ __forceinline__ void row_pass_lz(uint32_t (&x)[8], uint32_t* tb, const uint32_t* w, const uint32_t* ws, uint32_t p, uint32_t p2,
                                            uint32_t p4, uint32_t p8, uint32_t R, uint32_t lane) {
    using W = uint32_t;
    {  // t = 128
        const uint2 t = ntt::tw2(w, ws, 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) ntt::ct_lz<W, L>(x[j], x[j + 4], t.x, t.y, p, p2, p8, 9);
    }
    {  // t = 64
        const uint4 t = ntt::tw4(w, ws, 512 + 2 * R);
        ntt::ct_lz<W, L>(x[0], x[2], t.x, t.y, p, p2, p8, 10);
        ntt::ct_lz<W, L>(x[1], x[3], t.x, t.y, p, p2, p8, 10);
        ntt::ct_lz<W, L>(x[4], x[6], t.z, t.w, p, p2, p8, 10);
        ntt::ct_lz<W, L>(x[5], x[7], t.z, t.w, p, p2, p8, 10);
    }
    {  // t = 32
        const uint4 t0 = ntt::tw4(w, ws, 1024 + 4 * R), t1 = ntt::tw4(w, ws, 1026 + 4 * R);
        ntt::ct_lz<W, L>(x[0], x[1], t0.x, t0.y, p, p2, p8, 11);
        ntt::ct_lz<W, L>(x[2], x[3], t0.z, t0.w, p, p2, p8, 11);
        ntt::ct_lz<W, L>(x[4], x[5], t1.x, t1.y, p, p2, p8, 11);
        ntt::ct_lz<W, L>(x[6], x[7], t1.z, t1.w, p, p2, p8, 11);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) tb[lane + 32 * j + ((lane + 32 * j) >> 5)] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint32_t e = 8 * lane + u;
        x[u] = tb[e + (e >> 5)];
    }
    {  // t = 16
        const uint2 t = ntt::tw2(w, ws, 2048 + 8 * R + (lane >> 2));
        ntt::ct_pair<W, L>(x, 2, (lane & 2) == 0, t.x, t.y, p, p2, p8, 12);
    }
    {  // t = 8
        const uint2 t = ntt::tw2(w, ws, 4096 + 16 * R + (lane >> 1));
        ntt::ct_pair<W, L>(x, 1, (lane & 1) == 0, t.x, t.y, p, p2, p8, 13);
    }
    auto ct_uv = [&](W& a_, W& b_, uint2 u, W v, W vs, int S) { ntt::ct_t<W, L>(a_, b_, ntt::mul_uv<W, L>(b_, u.x, u.y, v, vs, p), p, p2, p8, S); };
    {  // t = 4: U V
        const uint2 u = ntt::tw2(w, ws, 8192 + 32 * R), v = ntt::tw2(w, ws, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) ct_uv(x[k], x[k + 4], u, v.x, v.y, 14);
    }
    {  // t = 2
        const uint2 u = ntt::tw2(w, ws, 16384 + 64 * R);
        const uint4 v = ntt::tw4(w, ws, 2 * lane);
        ct_uv(x[0], x[2], u, v.x, v.y, 15);
        ct_uv(x[1], x[3], u, v.x, v.y, 15);
        ct_uv(x[4], x[6], u, v.z, v.w, 15);
        ct_uv(x[5], x[7], u, v.z, v.w, 15);
    }
    {  // t = 1
        const uint2 u = ntt::tw2(w, ws, 32768 + 128 * R);
        const uint4 va = ntt::tw4(w, ws, 4 * lane), vb = ntt::tw4(w, ws, 4 * lane + 2);
        ct_uv(x[0], x[1], u, va.x, va.y, 16);
        ct_uv(x[2], x[3], u, va.z, va.w, 16);
        ct_uv(x[4], x[5], u, vb.x, vb.y, 16);
        ct_uv(x[6], x[7], u, vb.z, vb.w, 16);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] = ntt::canon_sub<L>(x[u], p, p2, p4, p8);
}

template <class MM, int L, int RB, int TS, int OCC>
__global__ void __launch_bounds__(32 * RB * TS, OCC) rows_mac_lz(CoeffArgs A) {
    using W = uint32_t;
    __shared__ W s[RB * TS][256 + 8];
    __shared__ W part[TS > 1 ? RB * (TS - 1) : 1][16][32];
    const int l = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t rb = wp % RB, tg = wp / RB, R = blockIdx.x * RB + rb;  // row and term group of the warp
    const PrimeConst& pk = A.pr[l];
    const W p = (W)pk.p;
    const W p2 = ntt::kp<W>(p, 2);
    const W p4 = L == 2 ? ntt::kp<W>(p, 4) : (W)0, p8 = L == 2 ? ntt::kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)A.fw + (size_t)l * N;
    const W* const ws = (const W*)A.fws + (size_t)l * N;
    const size_t seg = (size_t)l * N + (size_t)R * 256 + 8 * lane;
    uint64_t acc0[8], acc1[8];
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 8; ++u) acc0[u] = acc1[u] = 0;
    if (A.accumulate && tg == 0) {
        const V4<W> a0 = load4<W>((const W*)A.out + seg), a1 = load4<W>((const W*)A.out + seg + 4);
        const V4<W> b0 = load4<W>((const W*)A.out + A.part_stride + seg), b1 = load4<W>((const W*)A.out + A.part_stride + seg + 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc0[u] = a0.v[u]; acc0[4 + u] = a1.v[u];
            acc1[u] = b0.v[u]; acc1[4 + u] = b1.v[u];
        }
    }
    for (int r = tg, k = 1; r < A.n; r += TS, ++k) {
        const W* sc = (const W*)A.scratch + ((size_t)r * A.L + l) * N + (size_t)R * 256 + lane;
        W x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = sc[32 * j];
        __syncwarp();
        row_pass_lz<L>(x, s[wp], w, ws, p, p2, p4, p8, R, lane);
        const W* c0 = (const W*)A.ct[r] + seg;
        const W* c1 = c0 + A.part_stride;
        const V4<W> u0 = ldg4<W>(c0), u1 = ldg4<W>(c0 + 4), v0 = ldg4<W>(c1), v1 = ldg4<W>(c1 + 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc0[u] += (uint64_t)x[u] * u0.v[u];
            acc0[4 + u] += (uint64_t)x[4 + u] * u1.v[u];
            acc1[u] += (uint64_t)x[u] * v0.v[u];
            acc1[4 + u] += (uint64_t)x[4 + u] * v1.v[u];
        }
        if ((k & 7) == 0) {  // products below 2^60: 8 of them and a residue fit the double word
#pragma unroll
            for (int u = 0; u < 8; ++u) acc0[u] = MM::reduce(acc0[u], pk), acc1[u] = MM::reduce(acc1[u], pk);
        }
    }
    W y0[8], y1[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) y0[u] = MM::reduce(acc0[u], pk), y1[u] = MM::reduce(acc1[u], pk);
    if constexpr (TS > 1) {
        if (tg > 0) {
#pragma unroll
            for (int u = 0; u < 8; ++u) part[wp - RB][u][lane] = y0[u], part[wp - RB][8 + u][lane] = y1[u];
        }
        __syncthreads();
        if (tg > 0) return;
#pragma unroll
        for (int j = 0; j < TS - 1; ++j)
#pragma unroll
            for (int u = 0; u < 8; ++u) y0[u] = add<W>(y0[u], part[j * RB + rb][u][lane], p), y1[u] = add<W>(y1[u], part[j * RB + rb][8 + u][lane], p);
    }
    W* o0 = (W*)A.out + seg;
    W* o1 = o0 + A.part_stride;
    store4<W>(o0, y0[0], y0[1], y0[2], y0[3]);
    store4<W>(o0 + 4, y0[4], y0[5], y0[6], y0[7]);
    store4<W>(o1, y1[0], y1[1], y1[2], y1[3]);
    store4<W>(o1 + 4, y1[4], y1[5], y1[6], y1[7]);
}
template <class MM, int L>
void launch_lz(const CoeffArgs& a, cudaStream_t s) {
    cols_f32_lz<L><<<dim3(16, a.n * a.L), 256, 0, s>>>(a);
    if (tune().coeff_lz >= 2) ntt::launch_pdl_t(rows_mac_lz<MM, L, 2, 2, 6>, dim3(128, a.L), 128, s, a);
    else ntt::launch_pdl_t(rows_mac_lz<MM, L, 4, 1, 4>, dim3(64, a.L), 128, s, a);
}

template <class W, class MM>
int launch(const CoeffArgs* a, cudaStream_t s) {
    const int m = a->m > 1 ? a->m : 1, nr = nrows(*a);
    const bool ntt = (a->pad & PC_COEFF_NTT) != 0, store = (a->pad & PC_COEFF_STORE) != 0;
    const bool packed = (a->pad & PC_COEFF_PACKED) != 0;
    if (a->n < 1 || m > PC_COEFF_MAXM || nr > PC_COEFF_MAXT || a->L < 1 || a->L > PC_COEFF_MAXL || (ntt && store)) return -1;
    if (packed && (!(ntt || store) || sizeof(W) != 4)) return -1;
    if ((!ntt && !a->scratch) || !a->fw || !a->fws || !a->pr) return -2;
    if (!store && (m == 1 ? !a->out : false)) return -2;
    for (int k = 0; k < m && m > 1 && !store; ++k)
        if (!a->outs[k]) return -2;
    // warps per segment of the products' pass: as asked, else by the shape (one warp from 24 terms at <= 8 limbs, else
    // four: the faster at 32 x 6 / 32 x 12 / 16 x 6 / 8 x 6 / 4 x 6 terms x limbs, sm_120; the terms of every sum)
    int split = (a->pad >> 1) & 3;
    if (!split) split = nr >= 24 && a->L <= 8 ? 1 : 3;
    if (ntt) {
        for (int r = 0; r < nr; ++r)
            if (!a->rows[r] || ((uintptr_t)a->rows[r] & (packed ? 3 : 15))) return -2;
        if (packed) launch_macs<W, MM, 2>(a, m, split, s);
        else launch_macs<W, MM, 1>(a, m, split, s);
        return (int)cudaGetLastError();
    }
    // the lazy butterflies' passes: one plain sum, no pad asked for
    if constexpr (sizeof(W) == 4) if (a->pad == 0 && m == 1) {
        if (coeffmany::launch_fp_one(*a, s)) return (int)cudaGetLastError();
        if (a->lazy > 0 && tune().coeff_lz) {
            if (a->lazy >= 2) launch_lz<MM, 2>(*a, s);
            else launch_lz<MM, 1>(*a, s);
            return (int)cudaGetLastError();
        }
    }
    if (store)
        for (int q = 0; q < nr; ++q)
            if (!a->ct[q] || ((uintptr_t)a->ct[q] & (packed ? 3 : 15))) return -2;
    bool two = a->L >= 3 && !(a->pad & 1);
    for (int r = 0; r < nr && two; ++r) two = ((uintptr_t)a->rows[r] & 15) == 0;   // round_f32 loads float4
    if (two) {
        round_f32<W><<<dim3(N / 1024, nr), 256, 0, s>>>(*a);
        // limbs per column-pass block: pad bits 3-4 (1, 2, 3 = 2, 3, 6 limbs; 0 = one)
        const int lc = (a->pad >> 3) & 3, lp = lc == 0 ? 1 : lc == 1 ? 2 : lc == 2 ? 3 : 6;
        if (lp == 1) cols_f32<W, true><<<dim3(8, nr * a->L), 256, 0, s>>>(*a);
        else cols_i64<W><<<dim3(8, nr * ((a->L + lp - 1) / lp)), 256, 0, s>>>(*a, lp);
    } else {
        cols_f32<W, false><<<dim3(8, nr * a->L), 256, 0, s>>>(*a);
    }
    if (store && packed) rows_store<W, true><<<dim3(32, a->L), 256, 0, s>>>(*a);
    else if (store) rows_store<W, false><<<dim3(32, a->L), 256, 0, s>>>(*a);
    else launch_macs<W, MM, 0>(a, m, split, s);
    return (int)cudaGetLastError();
}
}  // namespace coeffrows
}  // namespace pc
