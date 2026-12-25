// The grouped weight sums of coeffmany.cuh with less arithmetic per word (PC_TUNE_COEFF_BULK; same words, same scratch):
//   cols_bulk: one block takes 16 columns of a row through several limbs. The coefficient is scaled and rounded once
//              (m = round(f S), its low 32 bits kept); limb l needs one product, m - q p with q = round(f S / p) from FP32.
//              Exact while |f| S / p < 2^20 (QMAX: the quotient is then within 3/4 of m / p); a thread with a larger
//              coefficient (or a NaN) takes coeffrows::residue for all its words, overflow count included;
//   rows_bulk: the row pass as 16 x 16 with full twiddles (ntt.cuh ntt_fwd_rows_q), its words multiplied as the lazy
//              transform leaves them: below 12 p < 2^31.6 at lazy 2, so 16 products below 2^59.6 fit the double word and
//              sums of up to 16 terms are reduced once. A thread keeps its
//              15 twiddle pairs of the last four stages over the terms; OCC blocks per SM bound the registers.
// PIPE (args.cuh, op PIPE): the column pass of a launch runs beside the row pass before it, which reads another scratch and
// lets the next grid be placed once it may read its own. The column pass shares no word with that grid and does not wait for
// it; its last block alone does, at the end, so that its own row pass, which waits for this grid, waits for both (arith.cuh
// DepScope's `ride`).
#pragma once
#include "coeffround.cuh"
#include "coeffrows.cuh"

namespace pc {
namespace coeffbulk {
constexpr float QMAX = 1048576.0f;  // 2^20

// q = round(f sp) as the low mantissa bits of f sp + 1.5 2^23; m - q p + p in (0, 2p), sp = S / p within 4 ulps
__device__ __forceinline__ uint32_t bulk_residue(uint32_t lo, float f, float sp, uint32_t p, uint32_t p1) {
    const uint32_t b = __float_as_uint(__fmaf_rn(f, sp, 12582912.0f));
    return lo + p1 - b * p;  // p1 = p + 0x4b400000 p
}

template <int L, bool INT, bool PIPE = false>
__global__ void __launch_bounds__(256, 3) cols_bulk(CoeffManyArgs A, coeffrows::ScaleBits sb, float sf, int per) {
    using W = uint32_t;
    __shared__ W s[256 * 16];
    __shared__ uint2 st2[2][256];
    pdl_trigger();
    const int r = blockIdx.y, l0 = blockIdx.z * per, l1 = min(l0 + per, A.L);
    const uint32_t c = threadIdx.x & 15, q = threadIdx.x >> 4;
    const float* const src = (const float*)A.rows[r] + blockIdx.x * 16 + c;
    float f[16];
    uint32_t lo[16];
    uint32_t top = 0;  // 2 x the bits of the largest |f| (inf and NaN: 0xff000000 and more)
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        f[j] = src[(q + 16 * j) * 256];
        if constexpr (INT) {
            const uint32_t b = __float_as_uint(f[j]);
            int clamped;
            const uint32_t m = (uint32_t)coeffrows::round_mag(b, sb.m, sb.e, &clamped);
            lo[j] = (b >> 31) ? 0u - m : m;
        } else {
            // (the product rounded before the sum, as residue() does: no contraction)
            lo[j] = (uint32_t)__double2loint(__dadd_rn(__dmul_rn((double)f[j], A.scale), 6755399441055744.0));
        }
        top = max(top, __float_as_uint(f[j]) << 1);
    }
    for (int l = l0; l < l1; ++l) {
        uint2* const st = st2[l & 1];  // the other half may still be read for limb l - 1
        st[threadIdx.x] = ntt::tw2((const W*)A.fw + (size_t)l * N, (const W*)A.fws + (size_t)l * N, threadIdx.x);
        const PrimeConst& pk = A.pr[l];
        const W p = (W)pk.p;
        const W p2 = ntt::kp<W>(p, 2);
        const W p8 = L == 2 ? ntt::kp<W>(p, 8) : (W)0;
        const float sp = sf * (1.0f / (float)p);
        W x[16];
        const bool fits = top < 0xff000000u && __uint_as_float(top >> 1) * sp < QMAX;
        const uint32_t p1 = p + 0x4b400000u * p;
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = bulk_residue(lo[j], f[j], sp, p, p1);
        __syncthreads();
        if (!fits) {
            // rare, so one word at a time and through the block's memory (no registers of the ordinary path); after the
            // barrier no thread reads s for limb l - 1, and these words are this thread's own until the next one
            for (int j = 0; j < 16; ++j) s[(q + 16 * j) * 16 + c] = coeffrows::residue<W>(src[(q + 16 * j) * 256], A.scale, pk, A.overflow);
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = s[(q + 16 * j) * 16 + c];
        }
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
        W* const a = (W*)A.scratch + ((size_t)r * A.L + l) * N + blockIdx.x * 16 + c;
#pragma unroll
        for (int u = 0; u < 16; ++u) *ntt::boff(a, ((16 * q + u) * 256) << 2) = x[u];
    }
    if constexpr (PIPE) {
        if (blockIdx.x + 1 == gridDim.x && blockIdx.y + 1 == gridDim.y && blockIdx.z + 1 == gridDim.z) pdl_wait();
    }
}

// the 15 twiddle pairs of thread q in the stages m = 4096 << G of row R
struct Tw15 {
    uint32_t t0[1], s0[1], t1[2], s1[2], t2[4], s2[4], t3[8], s3[8];
};
__device__ __forceinline__ void tw15(Tw15& t, const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q) {
    uint2 u{};
    ntt::load_tw16<0, true>(w, ws, R, q, t.t0, t.s0, u);
    ntt::load_tw16<1, true>(w, ws, R, q, t.t1, t.s1, u);
    ntt::load_tw16<2, true>(w, ws, R, q, t.t2, t.s2, u);
    ntt::load_tw16<3, true>(w, ws, R, q, t.t3, t.s3, u);
}
template <int L, int G>
__device__ __forceinline__ void stage15(uint32_t (&x)[16], const uint32_t (&t)[1 << G], const uint32_t (&ts)[1 << G], uint32_t p, uint32_t p2, uint32_t p8) {
    constexpr int h = 8 >> G;
#pragma unroll
    for (int e = 0; e < 16; ++e)
        if ((e & h) == 0) ntt::ct_lz<uint32_t, L>(x[e], x[e + h], t[e / (2 * h)], ts[e / (2 * h)], p, p2, p8, 13 + G);
}

// grid ((N / 2048) m, L): block x = sum x % m over the segments 8 (x / m) .. + 8
template <class MM, int L, int OCC, bool PIPE = false>
__global__ void __launch_bounds__(16 * ntt::ROWS_Q, OCC) rows_bulk(CoeffManyArgs A) {
    using W = uint32_t;
    __shared__ W s[ntt::ROWS_Q * ntt::QPAD];
    __shared__ uint2 st[ntt::ROWS_Q * 16];
    const int l = blockIdx.y, k = blockIdx.x % A.m;
    const uint32_t q = threadIdx.x & 15, r8 = threadIdx.x >> 4, R = (blockIdx.x / A.m) * ntt::ROWS_Q + r8;
    const PrimeConst& pk = A.pr[l];
    const W p = (W)pk.p;
    const W p2 = ntt::kp<W>(p, 2);
    const W p4 = L == 2 ? ntt::kp<W>(p, 4) : (W)0, p8 = L == 2 ? ntt::kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)A.fw + (size_t)l * N;
    const W* const ws = (const W*)A.fws + (size_t)l * N;
    uint2* const stw = st + 16 * r8;
    ntt::stage_tw16(stw, w, ws, R, q);
    Tw15 t;
    tw15(t, w, ws, R, q);
    W* const tb = s + ntt::QPAD * r8;
    const size_t at = (size_t)l * N + (size_t)R * 256 + 16 * q;
    uint64_t a0[16], a1[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) a0[u] = a1[u] = 0;
    pdl_wait();
    if constexpr (PIPE) pdl_trigger();  // (not before the wait: the grid after next writes the scratch the last row pass reads)
    if (A.accumulate) {
        const W* o = (const W*)A.outs[k] + at;
#pragma unroll
        for (int e = 0; e < 16; e += 4) {
            const V4<W> y0 = load4<W>(o + e), y1 = load4<W>(o + A.part_stride + e);
#pragma unroll
            for (int u = 0; u < 4; ++u) a0[e + u] = y0.v[u], a1[e + u] = y1.v[u];
        }
    }
    // lazy 2: 16 products below 12 p^2 and a residue stay below 2^64; lazy 1 (primes below 2^30): 8 canonical ones
    const int every = L == 2 ? 15 : 7;
    for (int r = 0; r < A.n; ++r) {
        const W* const sc = (const W*)A.scratch + ((size_t)(k * A.n + r) * A.L + l) * N + (size_t)R * 256 + q;
        W x[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = sc[16 * j];
        __syncwarp();  // the row's previous term has left the transpose (and the twiddles are staged)
#pragma unroll
        for (int g = 0; g < 4; ++g) {  // m = 256 << g
            const int h = 8 >> g;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if ((j & h) == 0) {
                    const uint2 z = stw[(1 << g) + j / (2 * h)];
                    ntt::ct_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2, p8, 9 + g);
                }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
        stage15<L, 0>(x, t.t0, t.s0, p, p2, p8);
        stage15<L, 1>(x, t.t1, t.s1, p, p2, p8);
        stage15<L, 2>(x, t.t2, t.s2, p, p2, p8);
        stage15<L, 3>(x, t.t3, t.s3, p, p2, p8);
        if constexpr (L != 2) {
#pragma unroll
            for (int u = 0; u < 16; ++u) x[u] = ntt::canon_sub<L>(x[u], p, p2, p4, p8);
        }
        const W* const c0 = (const W*)A.ct[r] + at;
        const W* const c1 = c0 + A.part_stride;
#pragma unroll
        for (int e = 0; e < 16; e += 4) {
            const V4<W> u0 = ldg4<W>(c0 + e), u1 = ldg4<W>(c1 + e);
#pragma unroll
            for (int u = 0; u < 4; ++u) a0[e + u] += (uint64_t)x[e + u] * u0.v[u], a1[e + u] += (uint64_t)x[e + u] * u1.v[u];
        }
        if ((r & every) == every && r + 1 < A.n) {
#pragma unroll
            for (int u = 0; u < 16; ++u) a0[u] = MM::reduce(a0[u], pk), a1[u] = MM::reduce(a1[u], pk);
        }
    }
    W* const o = (W*)A.outs[k] + at;
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
        W y[4], z[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) y[u] = MM::reduce(a0[e + u], pk), z[u] = MM::reduce(a1[e + u], pk);
        store4<W>(o + e, y[0], y[1], y[2], y[3]);
        store4<W>(o + A.part_stride + e, z[0], z[1], z[2], z[3]);
    }
}

// PC_TUNE_COEFF_BULK limbs per block of the column pass
template <int L>
void launch_cols(const CoeffManyArgs& a, int nr, bool fp32, const coeffrows::ScaleBits& sb, cudaStream_t s) {
    const int per = tune().coeff_bulk > 0 ? min(tune().coeff_bulk, a.L) : a.L;
    const dim3 g(16, nr, (a.L + per - 1) / per);
    if (a.op == PC_COEFF_PIPE) {
        if (fp32) ntt::launch_pdl_t(cols_bulk<L, true, true>, g, 256, s, a, sb, (float)a.scale, per);
        else ntt::launch_pdl_t(cols_bulk<L, false, true>, g, 256, s, a, sb, (float)a.scale, per);
        return;
    }
    if (fp32) cols_bulk<L, true><<<g, 256, 0, s>>>(a, sb, (float)a.scale, per);
    else cols_bulk<L, false><<<g, 256, 0, s>>>(a, sb, (float)a.scale, per);
}
template <class MM, int L>
void launch_rows(const CoeffManyArgs& a, cudaStream_t s) {
    const dim3 g(N / 256 / ntt::ROWS_Q * a.m, a.L);
    if (a.op == PC_COEFF_PIPE) {
        if (tune().coeff_bulk_rows > 1) ntt::launch_pdl_t(rows_bulk<MM, L, 3, true>, g, 16 * ntt::ROWS_Q, s, a);
        else ntt::launch_pdl_t(rows_bulk<MM, L, 4, true>, g, 16 * ntt::ROWS_Q, s, a);
        return;
    }
    if (tune().coeff_bulk_rows > 1) ntt::launch_pdl_t(rows_bulk<MM, L, 3>, g, 16 * ntt::ROWS_Q, s, a);
    else ntt::launch_pdl_t(rows_bulk<MM, L, 4>, g, 16 * ntt::ROWS_Q, s, a);
}
}  // namespace coeffbulk
}  // namespace pc
