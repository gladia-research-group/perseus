// The weight sums of coeffmany.cuh on ntt_fp.cuh's passes (PC_TUNE_NTT_FP with 16 in PC_TUNE_NTT_FP_AT; sm_100, primes
// below 2^28), one or several sums a launch, the same words:
//   cols_fp: a coefficient's residue by one remainder in doubles instead of a 64-bit integer and its Barrett reduction:
//            y = rint(f scale), |y| < 2^63, is an integer; q = rint(y / p) and y - q p is exact in one fused multiply-add
//            (|q| < 2^37: its error is in the rounding to the nearest integer only, so the remainder is within p / 2 + 1);
//   rows_fp: 16 x 16 rows; the products take the transform's words as they leave it, below 16 p < 2^32: eight products
//            below 2^60 and a residue fit the double word, as with canonical ones. Sums end in one reduction in doubles.
#pragma once
#include <type_traits>
#include "ntt.cuh"

namespace pc {
namespace coeffmany {
template <int F>
__global__ void __launch_bounds__(256) cols_fp(CoeffManyArgs A) {
    using W = uint32_t;
    __shared__ W s[256 * 16];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int r = blockIdx.y / A.L, l = blockIdx.y - r * A.L;
    const uint32_t c = threadIdx.x & 15, q = threadIdx.x >> 4;
    st[threadIdx.x] = ntt::tw2((const W*)A.fw + (size_t)l * N, (const W*)A.fws + (size_t)l * N, threadIdx.x);
    const float* const src = (const float*)A.rows[r] + blockIdx.x * 16 + c;
    W* const a = (W*)A.scratch + ((size_t)r * A.L + l) * N + blockIdx.x * 16 + c;
    const ntt::FpPrime P(A.pr[l]);
    const double pd = __dadd_rn(ntt::fp_word(P.p), -ntt::FP_2_52);
    const double off = __dadd_rn(1.5 * ntt::FP_2_52, 8 * pd);  // low word of off + v: v + 8 p
    static_assert(ntt::fp_fwd_fits(F, 512 - 33, 512 + 33, 512 - 33, 512 + 33));
    W x[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        double y = (double)src[(q + 16 * j) * 256] * A.scale;
        if (!(fabs(y) < 9.2e18)) {  // coeffrows.cuh's clamp
            y = y < 0 ? -0x1p62 : 0x1p62;
            if (A.overflow) atomicAdd(A.overflow, 1ull);
        }
        y = rint(y);
        const double k = __dadd_rn(__fma_rn(y, P.fine, 1.5 * ntt::FP_2_52), -1.5 * ntt::FP_2_52);  // rint(y / p): no conversion
        x[j] = (W)__double2loint(__dadd_rn(__fma_rn(-k, pd, y), off));
    }
    __syncthreads();
    {
        uint2 w0[1], w1[2], w2[4], w3[8];
        ntt::staged_w<0>(st, 1, w0), ntt::staged_w<1>(st, 2, w1), ntt::staged_w<2>(st, 4, w2), ntt::staged_w<3>(st, 8, w3);
        ntt::ct_stages_fp<F>(x, w0, w1, w2, w3, P);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) s[(q + 16 * j) * 16 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = s[(16 * q + u) * 16 + c];
    {
        uint2 w0[1], w1[2], w2[4], w3[8];
        ntt::staged_w<0>(st, 16 + q, w0), ntt::staged_w<1>(st, 32 + 2 * q, w1), ntt::staged_w<2>(st, 64 + 4 * q, w2), ntt::staged_w<3>(st, 128 + 8 * q, w3);
        ntt::ct_stages_fp<F>(x, w0, w1, w2, w3, P);
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) *ntt::boff(a, ((16 * q + u) * 256) << 2) = x[u];
}

// grid ((N / 2048) m, L), block x = sum x % m at rows 8 (x / m) ..; STORE: grid (N / 2048, n L), canonical rows onto outs
template <int F, bool STORE, int OCC = 3>
__global__ void __launch_bounds__(128, OCC) rows_fp(CoeffManyArgs A) {
    using W = uint32_t;
    constexpr int RB = 8;
    __shared__ W s[RB * ntt::QPAD];
    __shared__ uint2 st[RB * 16];
    const int row = STORE ? blockIdx.y / A.L : 0, l = STORE ? blockIdx.y % A.L : blockIdx.y;
    const int k = STORE ? 0 : blockIdx.x % A.m;
    const uint32_t q = threadIdx.x & 15, rb = threadIdx.x >> 4, R = (STORE ? blockIdx.x : blockIdx.x / A.m) * RB + rb;
    const ntt::FpPrime P(A.pr[l]);
    const W* const w = (const W*)A.fw + (size_t)l * N;
    const W* const ws = (const W*)A.fws + (size_t)l * N;
    uint2* const stw = st + 16 * rb;
    ntt::stage_tw16(stw, w, ws, R, q);
    const double c8 = ntt::fp_red_c<8>(P);
    const size_t seg = (size_t)l * N + (size_t)R * 256 + 16 * q;
    pdl_wait();
    auto expand = [&](int i, W(&x)[16]) {
        const W* sc = (const W*)A.scratch + ((size_t)i * A.L + l) * N + (size_t)R * 256 + q;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            x[j] = sc[16 * j];
            if (j < 8) x[j] = ntt::fp_red<8>(x[j], P, c8);
        }
        __syncwarp();
        static_assert(ntt::fp_fwd_fits(F, 512 - 33, 512 + 33, 0, 1024));
        {
            uint2 w0[1], w1[2], w2[4], w3[8];
            ntt::staged_w<0>(stw, 1, w0), ntt::staged_w<1>(stw, 2, w1), ntt::staged_w<2>(stw, 4, w2), ntt::staged_w<3>(stw, 8, w3);
            ntt::ct_stages_fp<F>(x, w0, w1, w2, w3, P);
        }
        W* const tb = s + ntt::QPAD * rb;
#pragma unroll
        for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
        {
            uint2 w0[1], w1[2], w2[4], w3[8];
            ntt::load_w16<F, 0>(w, ws, R, q, w0), ntt::load_w16<F, 1>(w, ws, R, q, w1), ntt::load_w16<F, 2>(w, ws, R, q, w2), ntt::load_w16<F, 3>(w, ws, R, q, w3);
            ntt::ct_stages_fp<F>(x, w0, w1, w2, w3, P);
        }
    };
    if constexpr (STORE) {
        W x[16];
        expand(row, x);
        const double cr = ntt::fp_red_c<0>(P);
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = ntt::fp_canon(ntt::fp_red<0>(x[u], P, cr), P.p);
        W* o = (W*)A.outs[row] + seg;
#pragma unroll
        for (int u = 0; u < 16; u += 4) store4<W>(o + u, x[u], x[u + 1], x[u + 2], x[u + 3]);
    } else {
        const uint32_t e32 = ntt::fp_canon(ntt::fp_red<0>(0u - P.p, P, ntt::fp_red_c<0>(P)), P.p);  // 2^32 mod p
        uint64_t acc[2][16];
        W* const out = (W*)A.outs[k] + seg;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int u = 0; u < 16; ++u) acc[h][u] = 0;
        if (A.accumulate) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int u = 0; u < 16; u += 4) {
                    const V4<W> v = load4<W>(out + h * A.part_stride + u);
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[h][u + i] = v.v[i];
                }
        }
        for (int r = 0; r < A.n; ++r) {
            W x[16];
            expand(k * A.n + r, x);
            const W* const ct = (const W*)A.ct[r] + seg;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int u = 0; u < 16; u += 4) {
                    const V4<W> v = ldg4<W>(ct + h * A.part_stride + u);
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[h][u + i] += (uint64_t)x[u + i] * v.v[i];
                }
            if ((r & 7) == 7) {
#pragma unroll
                for (int u = 0; u < 16; ++u)  // hi 2^32 + lo -> hi (2^32 mod p) + lo, below 2^60 + 2^32: eight more products fit
                    acc[0][u] = (acc[0][u] >> 32) * e32 + (uint32_t)acc[0][u], acc[1][u] = (acc[1][u] >> 32) * e32 + (uint32_t)acc[1][u];
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int u = 0; u < 16; u += 4)
                store4<W>(out + h * A.part_stride + u, ntt::fp_red64(acc[h][u], P), ntt::fp_red64(acc[h][u + 1], P), ntt::fp_red64(acc[h][u + 2], P), ntt::fp_red64(acc[h][u + 3], P));
    }
}

// false: the switch is off, or a prime may be 2^28 or more (lazy < 2)
inline bool launch_fp(const CoeffManyArgs& a, cudaStream_t s) {
    const Tune& t = tune();
    if (t.ntt_fp < 2 || !fp64_full() || !(t.ntt_fp_at & 16) || a.lazy < 2 || a.op == PC_COEFF_DOT || a.op == PC_COEFF_PIPE) return false;
    const bool store = a.op == PC_COEFF_EXPAND;
    const int nr = store ? a.n : a.n * a.m;
    for (int i = 0; store && i < nr; ++i)
        if ((uintptr_t)a.outs[i] & PC_COEFF_HALF) return false;
    auto go = [&](auto f) {
        constexpr int F = decltype(f)::value;
        cols_fp<F><<<dim3(16, nr * a.L), 256, 0, s>>>(a);
        if (store) ntt::launch_pdl_t(rows_fp<F, true>, dim3(N / 2048, nr * a.L), 128, s, a);
        else if (t.ntt_fp_occ) ntt::launch_pdl_t(rows_fp<F, false, 4>, dim3(N / 2048 * a.m, a.L), 128, s, a);
        else ntt::launch_pdl_t(rows_fp<F, false>, dim3(N / 2048 * a.m, a.L), 128, s, a);
    };
    if (t.ntt_fp == 2) go(std::integral_constant<int, 2>());
    else go(std::integral_constant<int, 3>());
    return true;
}
inline bool launch_fp_one(const CoeffArgs& a, cudaStream_t s) {
    CoeffManyArgs c{};
    c.scratch = a.scratch, c.fw = a.fw, c.fws = a.fws, c.pr = a.pr, c.overflow = a.overflow, c.part_stride = a.part_stride, c.scale = a.scale;
    c.n = a.n, c.m = 1, c.L = a.L, c.accumulate = a.accumulate, c.lazy = a.lazy, c.op = PC_COEFF_SUM, c.outs[0] = a.out;
    for (int r = 0; r < a.n; ++r) c.rows[r] = a.rows[r], c.ct[r] = a.ct[r];
    return launch_fp(c, s);
}
}  // namespace coeffmany
}  // namespace pc
