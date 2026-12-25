// Key switches of n different one-digit polynomials, each under its own key and automorphism, summed into one extended
// ciphertext in one launch (args.cuh KsPairsArgs): the giant steps of a BSGS product, whose n ks_dot launches of 10 to 20
// rows each leave most of a card idle. A thread owns 4 consecutive OUTPUT slots O of row t; pair r's words come from the 4
// input slots sigma_r^-1 maps onto them (one aligned block, permuted in registers: ks_dot_key_sum), and the products add up
// in 64 bits, reduced every `every` pairs. Same words as ks_dot per pair with KS_ACC.
// MODE 0: `b` and `a` stored dense in the key's slot order; 1 / 2: `a` regenerated, `b` dense / packed.
#pragma once
#include "ks.cuh"

namespace pc {
namespace kspairs {
constexpr int BX = 128;

template <class MM, int MODE>
__global__ void __launch_bounds__(BX) ks_dot_pairs(KsPairsArgs A) {
    using W = uint32_t;
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const uint32_t O = (blockIdx.x * BX + threadIdx.x) * 4, O16 = O & ~15u;
    const uint32_t lane = threadIdx.x & 31u;
    const bool isq = (int)t < A.nq;
    const size_t row0 = (size_t)t * N;
    uint64_t s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0}, sc[4] = {0, 0, 0, 0};
    int left = A.every;
    for (int r = 0; r < A.n; ++r) {
        const uint32_t k = A.pair[r].autok;
        const int qt = A.pair[r].q_top;
        const int slot = (isq || qt < 0) ? (int)t : qt + 1 + ((int)t - A.nq);  // kskey::slot_of
        uint32_t I = O, jsel = 0xE4u, wsel = 0xE4u;
        if (k != 1) {
            const uint32_t ki = ks::galois_inv(k);
            I = automorph_slot(ki, O) & ~3u;
            jsel = 0;
            wsel = 0;
#pragma unroll
            for (uint32_t m = 0; m < 4; ++m) {
                if (MODE != 0) jsel |= ((automorph_slot(ki, O16 + 4 * m) >> 2) & 3u) << (2 * m);
                wsel |= (automorph_slot(ki, O + m) & 3u) << (2 * m);
            }
        }
        const V4<W> x = load4<W>((isq ? (const W*)A.pair[r].c1 : (const W*)A.modup + r * A.mu_stride) + row0 + I);
        V4<W> a, b;
        if constexpr (MODE == 0) {
            const size_t at = (size_t)slot * N + I;
            b = ldg4<W>((const W*)A.pair[r].kb + at);
            a = ldg4<W>((const W*)A.pair[r].ka + at);
        } else {
            chacha::regen4q(A.pair[r].seed, lane, I >> 4, 0u, (uint32_t)p, N >> 4, chacha::TAG_KSKA, jsel, a.v);
            b = kskey::b_at4<W, MODE == 2>(A.key, A.pair[r].kb, (size_t)slot, I);
        }
        V4<W> c = {};
        if (isq) c = load4<W>((const W*)A.pair[r].c0 + row0 + I);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint32_t iv = (wsel >> (2 * v)) & 3u;
            const W xv = chacha::sel4(iv, x.v[0], x.v[1], x.v[2], x.v[3]);
            s0[v] += (uint64_t)xv * chacha::sel4(iv, b.v[0], b.v[1], b.v[2], b.v[3]);
            s1[v] += (uint64_t)xv * chacha::sel4(iv, a.v[0], a.v[1], a.v[2], a.v[3]);
            sc[v] += chacha::sel4(iv, c.v[0], c.v[1], c.v[2], c.v[3]);
        }
        if (--left == 0) {
            left = A.every;
#pragma unroll
            for (int v = 0; v < 4; ++v) s0[v] = MM::reduce(s0[v], q), s1[v] = MM::reduce(s1[v], q);
        }
    }
    W r0[4], r1[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        r0[v] = MM::reduce(s0[v], q);
        r1[v] = MM::reduce(s1[v], q);
        if (isq) r0[v] = add<W>(r0[v], mul_shoup<W>(MM::reduce(sc[v], q), ((const W*)A.pmod)[t], ((const W*)A.pmods)[t], p), p);
    }
    W *g0 = (W*)A.out0 + row0 + O, *g1 = (W*)A.out1 + row0 + O;
    if (A.acc) {
        const V4<W> y0 = load4<W>(g0), y1 = load4<W>(g1);
#pragma unroll
        for (int v = 0; v < 4; ++v) r0[v] = add<W>(r0[v], y0.v[v], p), r1[v] = add<W>(r1[v], y1.v[v], p);
    }
    store4<W>(g0, r0[0], r0[1], r0[2], r0[3]);
    store4<W>(g1, r1[0], r1[1], r1[2], r1[3]);
}

template <class W, class MM>
int launch(const KsPairsArgs* a, cudaStream_t s) {
    if (a->n < 1 || a->n > PC_PAIRS_MAX || a->every < 1 || a->nrows < 1) return -1;
    if constexpr (sizeof(W) == 4) {
        const dim3 grid(N / (4 * BX), a->nrows);
        if (a->key.nregen == KEY_STORED) {
            if (a->key.bits != 0) return -1;
            ks_dot_pairs<MM, 0><<<grid, BX, 0, s>>>(*a);
        } else if (a->key.bits == 0) {
            ks_dot_pairs<MM, 1><<<grid, BX, 0, s>>>(*a);
        } else {
            if (a->key.bits < 0 || a->key.bits > 32) return -1;
            ks_dot_pairs<MM, 2><<<grid, BX, 0, s>>>(*a);
        }
        return (int)cudaGetLastError();
    }
    return -3;
}
}  // namespace kspairs
}  // namespace pc
