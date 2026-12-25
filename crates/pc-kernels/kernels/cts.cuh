// Fused CtS stage core generic over (W, MM): hoisted baby-step rotations + BSGS plaintext dot in
// the extended basis, K ciphertexts per launch, rotations never materialized. For output position o of row t (gather
// form; the automorphism maps aligned 32-slot blocks to aligned 32-slot blocks in the bit-reversed evaluation order):
//   rot_0[o] = (P c0[o], P c1[o])  (0 on special rows)
//   rot_i[o] = (P c0[s] + sum_d D_d[s] b_{i,d}[s],  sum_d D_d[s] a_{i,d}[s]),  s = sigma_i^{-1}(o)
//   res_j[o] = sum_i rot_i[o] * pt_{B j + i}[o]          (j < G; diagonals past npts skipped)
// Accumulators are reduced every 8 baby steps (headroom of the double word).
// REGEN (cts_fused_regen): the baby keys are read through KeyTab, `a` regenerated in-kernel. A warp's 32
// outputs gather from one aligned 32-slot source block per baby step, so the warp regenerates that block (2 ChaCha
// blocks per digit; 4 digits per round, 8 lanes each, cooperative over 4-lane groups at u32) into shared memory and
// every lane reads its slot from there: the key traffic of a stage drops to `b` alone.
#pragma once
#include "arith.cuh"
#include "ks.cuh"

namespace pc {
namespace cts {
constexpr int BX = 128;
// Hybrid digits a stage reads (registers / shared `a` blocks): 6 at u32 (n32: dnum 6), 8 at other words (n64:
// dnum 7). The launchers refuse more.
template <class W>
constexpr int DMAX = sizeof(W) == 4 ? 6 : 8;

template <class W, class MM, int KMAX, int GMAX, bool REGEN, bool X0 = false>
__global__ void __launch_bounds__(BX) cts_fused(CtsRegenArgs R) {
    using Wd = WideOf<W>;
    const CtsArgs& A = R.cts;
    __shared__ W sha[REGEN ? BX / 32 : 1][DMAX<W>][32];
    const int cg = blockIdx.x % A.ngrp;
    const int c0 = cg * KMAX;
    const int Kg = min(KMAX, A.K - c0);
    const W* X = (const W*)A.x + c0 * A.ct_stride;
    const W* MU = (const W*)A.modup + c0 * A.mu_ct_stride;
    W* RES = (W*)A.res + (size_t)c0 * A.G * A.ct_stride;
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const bool isq = (int)t < A.nq;
    const int prow = isq ? (int)t : A.pt_prow + ((int)t - A.nq);
    const int o = (blockIdx.x / A.ngrp) * BX + threadIdx.x;
    const int po = ptidx(o, A.enc);
    const int dt = isq ? A.digit_of[t] : -1;
    const size_t rowoff = (size_t)t * N;
    const W pm = ((const W*)A.pmod)[t], pms = ((const W*)A.pmods)[t];
    Wd acc0[KMAX][GMAX], acc1[KMAX][GMAX];
#pragma unroll
    for (int c = 0; c < KMAX; ++c)
#pragma unroll
        for (int j = 0; j < GMAX; ++j) acc0[c][j] = acc1[c][j] = 0;

    for (int i = 0; i < A.B; ++i) {
        W v0[KMAX], v1[KMAX];
        if (i == 0) {
#pragma unroll
            for (int c = 0; c < KMAX; ++c) {
                if constexpr (X0) {  // a key-switched identity, extended (every row as stored)
                    if (c < Kg) {
                        const W* xc = (const W*)A.x0 + (c0 + c) * A.ct_stride + rowoff;
                        v0[c] = xc[o];
                        v1[c] = xc[A.part_stride + o];
                    } else {
                        v0[c] = v1[c] = 0;
                    }
                } else if (c < Kg && isq) {
                    const W* xc = X + c * A.ct_stride + rowoff;
                    v0[c] = mul_shoup<W>(xc[o], pm, pms, p);
                    v1[c] = mul_shoup<W>(xc[A.part_stride + o], pm, pms, p);
                } else {
                    v0[c] = v1[c] = 0;
                }
            }
        } else {
            const uint32_t s = automorph_slot(A.kinv[i - 1], o);
            Wd s0[KMAX], s1[KMAX];
#pragma unroll
            for (int c = 0; c < KMAX; ++c) s0[c] = s1[c] = 0;
            const W* kb = nullptr;
            const W* ka = nullptr;
            if constexpr (!REGEN) {
                const size_t koff = (size_t)kskey::slot_of(R.key, (int)t, A.nq) * N + s;
                kb = (const W*)A.kb[i - 1] + koff;
                ka = (const W*)A.ka[i - 1] + koff;
            }
            const uint32_t* seed = nullptr;
            size_t krow = 0;
            const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
            if constexpr (REGEN) {
                seed = R.key.seed[i - 1];
                krow = (size_t)kskey::slot_of(R.key, (int)t, A.nq);
                if constexpr (sizeof(W) == 4) {
                    const uint32_t sb = s & ~31u;  // the warp's source block (uniform)
                    const uint32_t g = lane >> 3, j = lane & 7u;
                    const int nreg = min(A.ndig, R.key.nregen);
                    for (int d0 = 0; d0 < nreg; d0 += 4) {
                        const int d = d0 + (int)g;
                        if (d < nreg) {  // whole 4-lane groups agree
                            uint32_t a4[4];
                            chacha::regen4(seed, lane, (sb + 4 * j) >> 4, (uint32_t)d, (uint32_t)p, N >> 4, chacha::TAG_KSKA, a4);
#pragma unroll
                            for (int w = 0; w < 4; ++w) sha[warp][d][4 * j + w] = (W)a4[w];
                        }
                    }
                    __syncwarp();
                }
            }
#pragma unroll
            for (int d = 0; d < DMAX<W>; ++d) {
                if (d >= A.ndig) break;
                W b, a;
                if constexpr (REGEN) {
                    b = kskey::b_at<W>(R.key, R.key.kb[i - 1], (size_t)d * R.key.srows + krow, s);
                    if (d >= R.key.nregen) a = __ldg((const W*)A.ka[i - 1] + rowoff + s + d * A.key_digit_stride);
                    else if constexpr (sizeof(W) == 4) a = sha[warp][d][s & 31u];
                    else a = chacha::expand_slot<W, MM>(seed, s, (uint32_t)d, q, chacha::TAG_KSKA);
                } else {
                    b = __ldg(kb + d * A.key_digit_stride);
                    a = __ldg(ka + d * A.key_digit_stride);
                }
#pragma unroll
                for (int c = 0; c < KMAX; ++c) {
                    if (c < Kg) {
                        const W xv = (d == dt) ? X[c * A.ct_stride + A.part_stride + rowoff + s]
                                               : MU[c * A.mu_ct_stride + d * A.mu_digit_stride + rowoff + s];
                        s0[c] += (Wd)xv * b;
                        s1[c] += (Wd)xv * a;
                    }
                }
            }
#pragma unroll
            if constexpr (REGEN && sizeof(W) == 4) __syncwarp();  // the shared `a` block is rewritten next baby step
            for (int c = 0; c < KMAX; ++c) {
                if (c < Kg) {
                    W r0 = MM::reduce(s0[c], q);
                    if (isq) r0 = add<W>(r0, mul_shoup<W>(X[c * A.ct_stride + rowoff + s], pm, pms, p), p);
                    v0[c] = r0;
                    v1[c] = MM::reduce(s1[c], q);
                } else {
                    v0[c] = v1[c] = 0;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < GMAX; ++j) {
            const int dg = A.B * j + i;
            if (j < A.G && dg < A.npts) {
                const W w = __ldg((const W*)A.pts[dg] + (size_t)prow * A.ptw + po);
#pragma unroll
                for (int c = 0; c < KMAX; ++c) {
                    acc0[c][j] += (Wd)v0[c] * w;
                    acc1[c][j] += (Wd)v1[c] * w;
                }
            }
        }
        if ((i & 7) == 7) {  // 8 products of < 2^56 -> reduce to keep headroom for the next 8
#pragma unroll
            for (int c = 0; c < KMAX; ++c)
#pragma unroll
                for (int j = 0; j < GMAX; ++j) {
                    acc0[c][j] = MM::reduce(acc0[c][j], q);
                    acc1[c][j] = MM::reduce(acc1[c][j], q);
                }
        }
    }
#pragma unroll
    for (int c = 0; c < KMAX; ++c) {
        if (c >= Kg) break;
#pragma unroll
        for (int j = 0; j < GMAX; ++j) {
            if (j < A.G) {
                W* r = RES + (c * A.G + j) * A.ct_stride + rowoff;
                r[o] = MM::reduce(acc0[c][j], q);
                r[A.part_stride + o] = MM::reduce(acc1[c][j], q);
            }
        }
    }
}

// cts_fused_regen at u32: the products of cts_fused, with the warp's `a` blocks regenerated as a stream of 16-word
// ChaCha items. A baby step needs 2 items (block halves h) per regenerated digit; a rejected word is retried at block
// counter + t N/16 (the KSKA rule: t < 16, the 16th try kept as is). Each pass gives every 2-lane group one item,
// pending retries first, then fresh items of the next baby steps that fit the warp's 12 digit buffers, so no group
// idles on a partial round or on another group's retry. A baby step's products run once all its items are done;
// accepted words go from the ChaCha column layout straight to shared memory. Same results, same summation order.
namespace rq {
// ChaCha12 block over a 2-lane group (lane k holds columns 2k, 2k+1: words 2k, 2k+1, 4+2k, 5+2k, 8+2k, 9+2k,
// 12+2k, 13+2k in that order in o[]); the diagonal rounds rotate rows b, c, d across the pair (4 shuffles each way)
__device__ __forceinline__ void qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    a += b; d ^= a; d = __funnelshift_l(d, d, 16);
    c += d; b ^= c; b = __funnelshift_l(b, b, 12);
    a += b; d ^= a; d = __funnelshift_l(d, d, 8);
    c += d; b ^= c; b = __funnelshift_l(b, b, 7);
}
__device__ __forceinline__ void chacha_coop2(uint32_t gmask, uint32_t k, const uint32_t* key, uint32_t ctr, uint32_t w13,
                                             uint32_t w14, uint32_t tag, uint32_t o[8]) {
    const uint32_t a0i = k ? 0x79622d32u : 0x61707865u, a1i = k ? 0x6b206574u : 0x3320646eu;
    const uint32_t b0i = key[2 * k], b1i = key[2 * k + 1], c0i = key[4 + 2 * k], c1i = key[5 + 2 * k];
    const uint32_t d0i = k ? w14 : ctr, d1i = k ? tag : w13;
    uint32_t a0 = a0i, a1 = a1i, b0 = b0i, b1 = b1i, c0 = c0i, c1 = c1i, d0 = d0i, d1 = d1i;
#pragma unroll
    for (int r = 0; r < 12; r += 2) {
        qr(a0, b0, c0, d0);
        qr(a1, b1, c1, d1);
        // diagonal: column i takes b_{i+1}, c_{i+2}, d_{i+3}
        {
            const uint32_t ob0 = __shfl_xor_sync(gmask, b0, 1, 2);
            const uint32_t oc0 = __shfl_xor_sync(gmask, c0, 1, 2), oc1 = __shfl_xor_sync(gmask, c1, 1, 2);
            const uint32_t od1 = __shfl_xor_sync(gmask, d1, 1, 2);
            b0 = b1; b1 = ob0;
            c0 = oc0; c1 = oc1;
            d1 = d0; d0 = od1;
        }
        qr(a0, b0, c0, d0);
        qr(a1, b1, c1, d1);
        {
            const uint32_t ob1 = __shfl_xor_sync(gmask, b1, 1, 2);
            const uint32_t oc0 = __shfl_xor_sync(gmask, c0, 1, 2), oc1 = __shfl_xor_sync(gmask, c1, 1, 2);
            const uint32_t od0 = __shfl_xor_sync(gmask, d0, 1, 2);
            b1 = b0; b0 = ob1;
            c0 = oc0; c1 = oc1;
            d0 = d1; d1 = od0;
        }
    }
    o[0] = a0 + a0i; o[1] = a1 + a1i; o[2] = b0 + b0i; o[3] = b1 + b1i;
    o[4] = c0 + c0i; o[5] = c1 + c1i; o[6] = d0 + d0i; o[7] = d1 + d1i;
}
// queue entry: baby i (bits 0-5), digit (6-8), half (9), try t (10-13), words still needed (16-31)
__device__ __forceinline__ uint32_t mk(uint32_t i, uint32_t d, uint32_t h, uint32_t t, uint32_t need) {
    return i | d << 6 | h << 9 | t << 10 | need << 16;
}
}  // namespace rq

// Blocks per SM the launch bound asks for: the K = 1 four-giant-step variant (the StC stages) at 7 (70 registers;
// unbounded it takes 96, 5 blocks: its loads wait with too few warps), the others unbounded (0: no bound).
template <int KMAX, int GMAX, bool X0 = false>
constexpr int rq_blocks() {
    // X0 (a sparse-input stage 0, K = 1): the plain kernel's 9 blocks per SM (its 56 registers)
    return KMAX == 1 && GMAX == 4 ? 7 : (X0 && KMAX == 1 ? 9 : 0);
}

template <class MM, int KMAX, int GMAX, bool X0 = false>
__global__ void __launch_bounds__(BX, rq_blocks<KMAX, GMAX, X0>()) cts_fused_rq(CtsRegenArgs R) {
    constexpr bool BK = false;
#include "cts_rq.inc"
}
// The same body for batches (PC_TUNE_RQ_K) with what the K = 1 kernel does (lazy sums, the L2 requests ahead, up to 4 giant
// steps on one regeneration) for KMAX ciphertexts, the diagonals and c0 rows of the next baby step requested too; same words
template <class MM, int KMAX, int GMAX, bool X0, int OCC>
__global__ void __launch_bounds__(BX, OCC) cts_fused_rqk(CtsRegenArgs R) {
    constexpr bool BK = true;
#include "cts_rq.inc"
}

// cts_fused at K = 1 (u32, resident `a`) for cards with much memory bandwidth and a long way to it: a thread owns 4
// consecutive outputs (an automorphism maps aligned 4-slot blocks onto aligned 4-slot blocks, permuted inside), reads 16
// bytes per load and has the loads of PD digits in flight before their products. Same sums and reductions, same words.
// PACK (Tune::key_pack, kbench): both key words packed at key.bits bits in rows of key.row_words words, slot = prime id
template <class MM, int GMAX, bool X0, int PD, bool PACK = false>
__device__ __forceinline__ void cts_fused_w_body(CtsRegenArgs R) {
    using W = uint32_t;
    using Wd = WideOf<W>;
    constexpr int DM = DMAX<W>;
    const CtsArgs& A = R.cts;
    const W* X = (const W*)A.x;
    const W* MU = (const W*)A.modup;
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const bool isq = (int)t < A.nq;
    const int prow = isq ? (int)t : A.pt_prow + ((int)t - A.nq);
    const int o = (blockIdx.x * BX + threadIdx.x) * 4;
    const int dt = isq ? A.digit_of[t] : -1;
    const size_t rowoff = (size_t)t * N;
    const size_t koff = (size_t)kskey::slot_of(R.key, (int)t, A.nq) * N;  // the key row (q_top < 0: rowoff)
    const W pm = ((const W*)A.pmod)[t], pms = ((const W*)A.pmods)[t];
    const bool full = A.enc == 0xFFFFFFFFu;
    Wd acc0[GMAX][4], acc1[GMAX][4];
#pragma unroll
    for (int j = 0; j < GMAX; ++j)
#pragma unroll
        for (int u = 0; u < 4; ++u) acc0[j][u] = acc1[j][u] = 0;
    for (int i = 0; i < A.B; ++i) {
        V4<W> w[GMAX] = {};
#pragma unroll
        for (int j = 0; j < GMAX; ++j) {
            const int dg = A.B * j + i;
            if (j < A.G && dg < A.npts) {
                const W* pt = (const W*)A.pts[dg] + (size_t)prow * A.ptw;
                if (full) w[j] = ldg4<W>(pt + o);
                else
#pragma unroll
                    for (int u = 0; u < 4; ++u) w[j].v[u] = __ldg(pt + ptidx(o + u, A.enc));
            }
        }
        W v0[4] = {}, v1[4] = {};
        if (i == 0) {
            if (X0) {
                const W* xc = (const W*)A.x0 + rowoff + o;
                const V4<W> a = load4<W>(xc), b = load4<W>(xc + A.part_stride);
#pragma unroll
                for (int u = 0; u < 4; ++u) v0[u] = a.v[u], v1[u] = b.v[u];
            } else if (isq) {
                const W* xc = X + rowoff + o;
                const V4<W> a = load4<W>(xc), b = load4<W>(xc + A.part_stride);
#pragma unroll
                for (int u = 0; u < 4; ++u) v0[u] = mul_shoup<W>(a.v[u], pm, pms, p), v1[u] = mul_shoup<W>(b.v[u], pm, pms, p);
            }
        } else {
            const uint32_t kv = A.kinv[i - 1];
            uint32_t s[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) s[u] = automorph_slot(kv, o + u);
            const size_t at = rowoff + (s[0] & ~3u);
            const size_t kat = koff + (s[0] & ~3u);
            const W* kb = (const W*)A.kb[i - 1] + kat;
            const W* ka = (const W*)A.ka[i - 1] + kat;
            V4<W> c = {};
            if (isq) c = load4<W>(X + at);
            Wd s0[4], s1[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) s0[u] = s1[u] = 0;
#pragma unroll
            for (int d0 = 0; d0 < DM; d0 += PD) {
                V4<W> x[PD], b[PD], a[PD];
#pragma unroll
                for (int e = 0; e < PD; ++e) {
                    const int d = d0 + e;
                    if (d < DM && d < A.ndig) {
                        if constexpr (PACK) {
                            const size_t kr = (size_t)d * R.key.srows + t;
                            b[e] = kskey::b_at4<W, true>(R.key, A.kb[i - 1], kr, s[0] & ~3u);
                            a[e] = kskey::b_at4<W, true>(R.key, A.ka[i - 1], kr, s[0] & ~3u);
                        } else {
                            b[e] = ldg4<W>(kb + d * A.key_digit_stride);
                            a[e] = ldg4<W>(ka + d * A.key_digit_stride);
                        }
                        x[e] = load4<W>(d == dt ? X + A.part_stride + at : MU + d * A.mu_digit_stride + at);
                    } else {
                        x[e] = b[e] = a[e] = V4<W>{};
                    }
                }
#pragma unroll
                for (int e = 0; e < PD; ++e)
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        s0[u] += (Wd)x[e].v[u] * b[e].v[u];
                        s1[u] += (Wd)x[e].v[u] * a[e].v[u];
                    }
            }
            W r0[4], r1[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                r0[u] = MM::reduce(s0[u], q);
                if (isq) r0[u] = add<W>(r0[u], mul_shoup<W>(c.v[u], pm, pms, p), p);
                r1[u] = MM::reduce(s1[u], q);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t f = s[u] & 3u;
                v0[u] = f < 2 ? (f ? r0[1] : r0[0]) : (f == 3 ? r0[3] : r0[2]);
                v1[u] = f < 2 ? (f ? r1[1] : r1[0]) : (f == 3 ? r1[3] : r1[2]);
            }
        }
#pragma unroll
        for (int j = 0; j < GMAX; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc0[j][u] += (Wd)v0[u] * w[j].v[u];
                acc1[j][u] += (Wd)v1[u] * w[j].v[u];
                if ((i & 7) == 7) acc0[j][u] = MM::reduce(acc0[j][u], q), acc1[j][u] = MM::reduce(acc1[j][u], q);
            }
    }
#pragma unroll
    for (int j = 0; j < GMAX; ++j)
        if (j < A.G) {
            W* r = (W*)A.res + j * A.ct_stride + rowoff + o;
            store4<W>(r, MM::reduce(acc0[j][0], q), MM::reduce(acc0[j][1], q), MM::reduce(acc0[j][2], q), MM::reduce(acc0[j][3], q));
            r += A.part_stride;
            store4<W>(r, MM::reduce(acc1[j][0], q), MM::reduce(acc1[j][1], q), MM::reduce(acc1[j][2], q), MM::reduce(acc1[j][3], q));
        }
}
template <class MM, int GMAX, bool X0, int PD, bool PACK = false>
__global__ void __launch_bounds__(BX) cts_fused_w(CtsRegenArgs A_) { cts_fused_w_body<MM, GMAX, X0, PD, PACK>(A_); }
template <class MM, int GMAX, bool X0, int PD, bool PACK = false>
__global__ void __launch_bounds__(BX, 6) cts_fused_w_occ(CtsRegenArgs A_) { cts_fused_w_body<MM, GMAX, X0, PD, PACK>(A_); }
}  // namespace cts
}  // namespace pc
#include "ctsbulk.cuh"
#include "ctsbulk_k.cuh"
namespace pc {
namespace cts {
template <class MM, bool X0>
void launch_w(const CtsRegenArgs& b, cudaStream_t s) {
    const dim3 grid(N / (4 * BX), b.cts.nrows);
    const Tune& t = tune();
    if (t.stage > 0 && !t.key_pack && (b.cts.G == 1 ? launch_stage<MM, 1, X0>(b, t.stage, s) : launch_stage<MM, 2, X0>(b, t.stage, s))) return;
    if (t.key_pack) cts_fused_w<MM, 2, X0, 1, true><<<grid, BX, 0, s>>>(b);
    else if (t.stage_g1 && b.cts.G == 1) cts_fused_w<MM, 1, X0, 1><<<grid, BX, 0, s>>>(b);
    else if (t.dense_occ) cts_fused_w_occ<MM, 2, X0, 1><<<grid, BX, 0, s>>>(b);
    else switch (t.dense) {
        case 1: cts_fused_w<MM, 2, X0, 1><<<grid, BX, 0, s>>>(b); break;
        case 2: cts_fused_w<MM, 2, X0, 2><<<grid, BX, 0, s>>>(b); break;
        case 3: cts_fused_w<MM, 2, X0, 3><<<grid, BX, 0, s>>>(b); break;
        default: cts_fused_w<MM, 2, X0, 6><<<grid, BX, 0, s>>>(b);
    }
}

// Batches over regenerated keys (PC_TUNE_RQ_K): groups of up to rq_k ciphertexts, up to 4 giant steps
template <class MM>
void launch_rqk(CtsRegenArgs b, cudaStream_t s) {
    const Tune& t = tune();
    const int km = t.rq_k >= 4 && b.cts.K > 2 ? 4 : 2, G = b.cts.G;
    b.cts.ngrp = (b.cts.K + km - 1) / km;
    const dim3 grid((N / BX) * b.cts.ngrp, b.cts.nrows);
    const bool alt = t.rq_occ != 0;
    if (b.cts.x0) {
        if (km == 2) cts_fused_rqk<MM, 2, 2, true, 0><<<grid, BX, 0, s>>>(b);
        else cts_fused_rqk<MM, 4, 2, true, 0><<<grid, BX, 0, s>>>(b);
    } else if (km == 2) {
        if (G <= 2) cts_fused_rqk<MM, 2, 2, false, 0><<<grid, BX, 0, s>>>(b);
        else if (alt) cts_fused_rqk<MM, 2, 4, false, 0><<<grid, BX, 0, s>>>(b);
        else cts_fused_rqk<MM, 2, 4, false, 5><<<grid, BX, 0, s>>>(b);
    } else if (G <= 2) {
        if (alt) cts_fused_rqk<MM, 4, 2, false, 5><<<grid, BX, 0, s>>>(b);
        else cts_fused_rqk<MM, 4, 2, false, 0><<<grid, BX, 0, s>>>(b);
    } else if (alt) cts_fused_rqk<MM, 4, 4, false, 4><<<grid, BX, 0, s>>>(b);
    else cts_fused_rqk<MM, 4, 4, false, 3><<<grid, BX, 0, s>>>(b);
}

template <class W, class MM, bool REGEN>
int launch_any(const CtsRegenArgs* a, cudaStream_t s) {
    if constexpr (REGEN && sizeof(W) == 4) {
        const CtsArgs& c = a->cts;
        if (c.K > 1 && c.G <= (c.pair_cts > 0 && !c.x0 ? 4 : 2) && c.ndig <= DMAX<W> && c.B <= 64) {
            if constexpr (MM::KIND == 0) {
                if (tune().rq_k > 1 && c.G >= tune().rq_g) {
                    launch_rqk<MM>(*a, s);
                    return (int)cudaGetLastError();
                }
            }
            if (c.pair_cts > 0) {  // the batch's pair layout without that kernel: one ciphertext a launch
                for (int i = 0; i < c.K; ++i) {
                    CtsRegenArgs o = *a;
                    o.cts.K = o.cts.kmax = 1;
                    o.cts.x = (const W*)c.x + i * c.ct_stride, o.cts.modup = (const W*)c.modup + i * c.mu_ct_stride;
                    if (c.x0) o.cts.x0 = (const W*)c.x0 + i * c.ct_stride;
                    o.cts.res = (W*)c.res + (size_t)i * min(2, c.G) * c.ct_stride;
                    o.cts.pair_cts = c.G > 2 ? c.pair_cts + i * (c.G - 2) - i * 2 : 0;
                    if (const int rc = launch_any<W, MM, REGEN>(&o, s)) return rc;
                }
                return 0;
            }
        }
    }
    const int km = a->cts.kmax <= 1 ? 1 : a->cts.kmax <= 2 ? 2 : a->cts.kmax <= 4 ? 4 : 8;
    // G 3..4: the queued K=1 kernel only (pair_cts names the second pair's region)
    const bool g4 = REGEN && sizeof(W) == 4 && km == 1 && a->cts.K == 1 && a->cts.pair_cts > 0;
    if (a->cts.G > (g4 ? 4 : 2) || a->cts.ndig > DMAX<W>) return -1;
    if (a->cts.pair_cts > 0 && !g4) return -1;
    CtsRegenArgs b = *a;
    b.cts.ngrp = (a->cts.K + km - 1) / km;
    dim3 grid((N / BX) * b.cts.ngrp, a->cts.nrows);
    if constexpr (!REGEN && sizeof(W) == 4) {
        if (km == 1 && a->cts.K == 1 && tune().dense > 0) {
            if (a->cts.x0) launch_w<MM, true>(b, s);
            else launch_w<MM, false>(b, s);
            return (int)cudaGetLastError();
        }
        if (a->cts.K > 1 && tune().stage_k > 0 && (a->cts.x0 ? launch_stage_k<MM, true>(*a, tune().stage_k, s) : launch_stage_k<MM, false>(*a, tune().stage_k, s)))
            return (int)cudaGetLastError();
    }
    if constexpr (REGEN && sizeof(W) == 4) {
        if (a->cts.B > 64) return -1;  // queue entries hold the baby index in 6 bits
        if (a->cts.x0) {  // ABI 19: a sparse-input stage (one giant step)
            if (g4) return -1;
            if (km == 1) cts_fused_rq<MM, 1, 2, true><<<grid, BX, 0, s>>>(b);
            else if (km == 2) cts_fused_rq<MM, 2, 2, true><<<grid, BX, 0, s>>>(b);
            else if (km == 4) cts_fused_rq<MM, 4, 2, true><<<grid, BX, 0, s>>>(b);
            else cts_fused_rq<MM, 8, 2, true><<<grid, BX, 0, s>>>(b);
        } else if (g4) cts_fused_rq<MM, 1, 4><<<grid, BX, 0, s>>>(b);
        else if (km == 1) cts_fused_rq<MM, 1, 2><<<grid, BX, 0, s>>>(b);
        else if (km == 2) cts_fused_rq<MM, 2, 2><<<grid, BX, 0, s>>>(b);
        else if (km == 4) cts_fused_rq<MM, 4, 2><<<grid, BX, 0, s>>>(b);
        else cts_fused_rq<MM, 8, 2><<<grid, BX, 0, s>>>(b);
    } else if (a->cts.x0) {
        if (km != 1) return -1;  // sparse-input stages run one ciphertext per group off the u32 regen path
        cts_fused<W, MM, 1, 2, REGEN, true><<<grid, BX, 0, s>>>(b);
    } else {
        if (km == 1) cts_fused<W, MM, 1, 2, REGEN><<<grid, BX, 0, s>>>(b);
        else if (km == 2) cts_fused<W, MM, 2, 2, REGEN><<<grid, BX, 0, s>>>(b);
        else if (km == 4) cts_fused<W, MM, 4, 2, REGEN><<<grid, BX, 0, s>>>(b);
        else cts_fused<W, MM, 8, 2, REGEN><<<grid, BX, 0, s>>>(b);
    }
    return (int)cudaGetLastError();
}
template <class W, class MM>
int launch(const CtsArgs* a, cudaStream_t s) {
    CtsRegenArgs r{};
    r.cts = *a;
    r.key.q_top = -1;  // full layout: key rows by prime id
    return launch_any<W, MM, false>(&r, s);
}
template <class W, class MM>
int launch_regen(const CtsRegenArgs* a, cudaStream_t s) {
    if (a->key.nregen == KEY_STORED) {  // dense keys in slot order: the stored-key kernels
        if (a->key.bits != 0 || (a->cts.B > 1 && (!a->cts.kb || !a->cts.ka))) return -1;
        return launch_any<W, MM, false>(a, s);
    }
    if (a->key.bits < 0 || a->key.bits > 32 || (a->key.bits > 0 && sizeof(W) != 4) || a->cts.ndig > DMAX<W>) return -1;
    return launch_any<W, MM, true>(a, s);
}
}  // namespace cts
}  // namespace pc
