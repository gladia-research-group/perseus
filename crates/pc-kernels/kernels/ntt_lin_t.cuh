// PC_TUNE_LIN_T: the forward row pass with epilogue 5 (ntt_fwd_rows_d's LIN: the ModDown fused with a rescale) as ntt_rows_t.cuh's,
// 16 x 16 with a second transpose, all its rows moved by 4-byte accesses, a row's 16 lanes on 64 consecutive bytes. 1: stages
// 13-16 from one twiddle table (shoup_of), 2: U V factors. Off by default. The two halves of such a pass, either direction, for ks_mid_t.cuh.
#pragma once
#include "ntt_fp.cuh"
#include "ntt_rows_t.cuh"

namespace pc {
namespace ntt {
// stages 13-16 of a forward (inverse) row pass on x = words 16 q + u; TW 0: both tables, 1: w alone, 2: U V
template <int L, int TW>
__device__ __forceinline__ void fwd_low(uint32_t (&x)[16], const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q, const PrimeConst& P, uint32_t p, uint32_t p2, uint32_t p8) {
    if constexpr (TW == 1) {
        const uint32_t mh = (uint32_t)(P.mu_lo >> 32), ml = (uint32_t)P.mu_lo;
        ct_stage16_w<L, 0>(x, w, R, q, mh, ml, p, p2, p8);
        ct_stage16_w<L, 1>(x, w, R, q, mh, ml, p, p2, p8);
        ct_stage16_w<L, 2>(x, w, R, q, mh, ml, p, p2, p8);
        ct_stage16_w<L, 3>(x, w, R, q, mh, ml, p, p2, p8);
    } else {
        ct_stage16<L, 0, true>(x, w, ws, R, q, p, p2, p8);
        ct_stage16<L, 1, TW == 0>(x, w, ws, R, q, p, p2, p8);
        ct_stage16<L, 2, TW == 0>(x, w, ws, R, q, p, p2, p8);
        ct_stage16<L, 3, TW == 0>(x, w, ws, R, q, p, p2, p8);
    }
}
template <int L, int TW>
__device__ __forceinline__ void inv_low(uint32_t (&x)[16], const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q, const PrimeConst& P, uint32_t p, uint32_t p2) {
    if constexpr (TW == 1) {
        const uint32_t mh = (uint32_t)(P.mu_lo >> 32), ml = (uint32_t)P.mu_lo;
        gs_stage16_w<L, 3>(x, w, R, q, mh, ml, p, p2);
        gs_stage16_w<L, 2>(x, w, R, q, mh, ml, p, p2);
        gs_stage16_w<L, 1>(x, w, R, q, mh, ml, p, p2);
        gs_stage16_w<L, 0>(x, w, R, q, mh, ml, p, p2);
    } else {
        gs_stage16<L, 3, TW == 0>(x, w, ws, R, q, p, p2);
        gs_stage16<L, 2, TW == 0>(x, w, ws, R, q, p, p2);
        gs_stage16<L, 1, TW == 0>(x, w, ws, R, q, p, p2);
        gs_stage16<L, 0, true>(x, w, ws, R, q, p, p2);
    }
}
template <int L>
__device__ __forceinline__ void fwd_high(uint32_t (&x)[16], const uint2* stw, uint32_t p, uint32_t p2, uint32_t p8) {  // stages 9-12, x = words q + 16 j
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int h = 8 >> g;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = stw[(1 << g) + j / (2 * h)];
                ct_lz<uint32_t, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, 9 + g);
            }
    }
}
// ntt_fwd_rows_d's pass with epilogue 5, lin4 on words q + 16 j: y = d w + (x - v) s [doubled] [+ k]
template <int L, int TW>
__global__ void __launch_bounds__(16 * ROWS_Q) fwd_rows_lin_t(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[ROWS_Q * QPAD];
    __shared__ uint2 st[ROWS_Q * 16];
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R = blockIdx.x * ROWS_Q + r;
    const size_t at = (size_t)T.roff[row] * N + R * 256;
    const W* const a = (const W*)T.base + at;
    const int pid = T.rprime[row];
    const PrimeConst& P = T.pr[pid];
    const W p = (W)P.p;
    const W p2 = kp<W>(p, 2), p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W *const w = (const W*)T.fw + (size_t)pid * N, *const ws = (const W*)T.fws + (size_t)pid * N;
    uint2* const stw = st + 16 * r;
    W* const tb = s + QPAD * r;
    stage_tw16(stw, w, ws, R, q);
    if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP: the launch after it may be none of a key switch's
    W x[16];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *boff(a, (q + 16 * j) << 2);
    __syncwarp();
    fwd_high<L>(x, stw, p, p2, p8);
#pragma unroll
    for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
    fwd_low<L, TW>(x, w, ws, R, q, P, p, p2, p8);
    W* const o = (W*)T.eout + at + q;
    const W *const xe = (const W*)T.ex + at + q, *const de = T.ed ? (const W*)T.ed + at + q : o;
    W e[16], d[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) e[j] = xe[16 * j], d[j] = de[16 * j];  // in flight across the transpose
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) tb[17 * q + u] = canon_sub<L>(x[u], p, p2, p4, p8);
    __syncwarp();
    const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
    const W *const wt = (const W*)T.eouts[0], *const wts = (const W*)T.eouts[1], *const kt = (const W*)T.eouts[2];
    const W wv = wt ? wt[pid] : (W)0, wvs = wt ? wts[pid] : (W)0;
    W kv = kt && T.erow0 + row < (int)T.xstride ? kt[pid] : (W)0;
    if (kv >= p) kv -= p;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        W y = add<W>(wt ? mul_shoup<W>(d[j], wv, wvs, p) : d[j], mul_shoup<W>(sub<W>(e[j], tb[q + 17 * j], p), sc, scs, p), p);
        if (T.xnum == 2) y = add<W>(y, y, p);
        o[16 * j] = add<W>(y, kv, p);
    }
}

#ifndef PC_HOST_EMU
template <int L>
bool launch_lin_t(const NttArgs& b, int m, cudaStream_t s) {
    const int v = tune().lin_t;
    if (L < 1 || v < 1 || v > 2) return false;
    launch_pdl_t(v == 1 ? &fwd_rows_lin_t<L, 1> : &fwd_rows_lin_t<L, 2>, dim3(256 / ROWS_Q, m), 16 * ROWS_Q, s, b);
    return true;
}
#endif
}  // namespace ntt
}  // namespace pc
