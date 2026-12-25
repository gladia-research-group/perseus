// PC_TUNE_KS_MID_T: ks_mid.cuh's middle launch (the digits' last forward pass, the key product, sigma_k, P c0 and the special
// rows' first inverse pass) as 16 x 16 rows, 16 threads a row, ROWS_Q rows a block, where every global access is 4 bytes wide
// and a row's 16 lanes cover 64 consecutive bytes: digits, both key halves, c1, c0, the accumulated outputs and the stores.
// ks_mid reads keys, c1 and c0 and stores the Q rows in 16-byte vectors 32 bytes apart. The row passes are ntt_rows_t.cuh's:
//   a digit's words lie in shared memory after its second transpose, so the key product reads both in slot order and a part's sum
//     is made and reduced in one go: no 64-bit sums wait anywhere (ks_mid keeps 16 KB of them a block);
//   sigma_k's scatter is at the same time the first transpose of the inverse pass;
//   the twiddles of stages 9-12, either direction, are staged before the wait.
// 1.1 KB a row and digit, and 1.1 KB more: 26 KB a block of 8 rows with two digits, where ks_mid takes 29 KB for 4 rows.
//   1: stages 13-16 from w, companions computed (ntt_rows_t.cuh: shoup_of); 2: as ks_mid, U V factors from 1 KB of both tables
//   (a second product, next to no table read); 3: as 1, both parts' keys asked for at once (up to two digits)
// Same words as ks_mid. Up to four digits, plain row order on both sides; elsewhere ks_mid runs. Off by default.
#pragma once
#include "arith.cuh"
#include "ks.cuh"
#include "ntt.cuh"
#include "ntt_lin_t.cuh"
#include "tune.cuh"

namespace pc {
namespace ksmid {
using namespace ntt;
// blocks an SM the registers must leave room for: 5 (96 registers, no spill) or 6 where that much shared memory fits as well; elsewhere three fit
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
#define PC_MT_OCC(ND) ((ND) == 1 ? 6 : 5)
#else
#define PC_MT_OCC(ND) 3
#endif
// what an ablated kernel leaves out or changes (bench "midt"; the words are wrong with any of the first five)
enum : int {
    MT_DATA = 1,     // no butterflies, products or reductions: exclusive or's of everything read
    MT_NOTW1 = 2,    // no twiddles of stages 9-12
    MT_NOTW2 = 4,    // ... of stages 13-16
    MT_NOKEY = 8,    // no key read
    MT_NOINV = 16,   // the special rows leave as the Q rows do
    MT_WIDE = 32,    // keys, c1, c0 in and the Q rows out in 16-byte vectors 64 bytes apart (words 16 q + i), no second transpose of the digits
    MT_WS = 64,      // both twiddle tables at stages 13-16
};
// the reads of the last four stages alone (MT_DATA): every twiddle goes into a word
template <int TW, bool WS>
__device__ __forceinline__ void low_reads(uint32_t (&x)[16], const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q) {
    auto one = [&](auto g) {
        constexpr int G = decltype(g)::value;
        uint32_t t[1 << G], ts[1 << G];
        uint2 u{};
        load_tw16<G, G == 0 || TW != 2>(w, ws, R, q, t, ts, u);
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] ^= WS || TW == 2 ? t[k >> (4 - G)] ^ ts[k >> (4 - G)] ^ u.x ^ u.y : t[k >> (4 - G)];
    };
    one(std::integral_constant<int, 0>()), one(std::integral_constant<int, 1>()), one(std::integral_constant<int, 2>()), one(std::integral_constant<int, 3>());
}

// arguments as ks_mid's. ND digits; BOTH: both parts' key words in flight together; AB: MT_*, 0 in every launch of the library
template <class MM, int L, int ND, int TW, bool BOTH = false, int AB = 0>
__global__ void __launch_bounds__(16 * ROWS_Q, PC_MT_OCC(ND)) ks_mid_t(NttArgs F, KsArgs A, int sh, int inv, int tops, const uint32_t* kt) {
    using W = uint32_t;
    using Wd = WideOf<W>;
    constexpr bool DATA = (AB & MT_DATA) != 0, WIDE = (AB & MT_WIDE) != 0;
    __shared__ W dg[ND][ROWS_Q * QPAD];               // a digit's row: its transposes, then its words (e at e + e / 16)
    __shared__ W ys[BOTH ? 2 : 1][ROWS_Q * QPAD];     // a part's around sigma, then the inverse pass's second transpose
    __shared__ uint2 sf[ROWS_Q * 16], si[ROWS_Q * 16];
    pdl_trigger();
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& P = A.pr[t];
    const W p = (W)P.p;
    const W p2 = kp<W>(p, 2), p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R = blockIdx.x * ROWS_Q + r;
    const bool isq = (int)t < A.nq, istop = tops > 0 && isq && (int)t >= tops - 1;
    const int dt = isq ? A.digit_of[t] : -1, m = A.c0_mode & 3;
    const size_t row = (size_t)t * N, run = row + R * 256, krun = ks::key_row((int)t, A.nq, sh) + R * 256;
    const uint32_t k = A.autok[0];
    const W *const fw = (const W*)F.fw + row, *const fws = (const W*)F.fws + row;
    const W *const iw = (const W*)F.iw + row, *const iws = (const W*)F.iws + row;
    // sigma_k: the row's run of 256 slots R goes to the run Ro, slot by slot within the row
    auto to = [&](uint32_t slot) { return k == 1 ? slot : automorph_slot(k, slot); };
    const uint32_t Ro = to(R * 256) >> 8;
    const bool back = !(AB & MT_NOINV) && (inv & 1) && (!isq || istop);
    uint2 *const stf = sf + 16 * r, *const sti = si + 16 * r;
    if constexpr (!(AB & MT_NOTW1)) {
        stage_tw16(stf, fw, fws, R, q);
        if (back) stage_tw16(sti, iw, iws, Ro, q);
    }
    // word j of the lane: slot q + 16 j of the run, at q + 17 j of its padded row; WIDE: slot 16 q + j, at 17 q + j
    auto slot = [&](int j) { return WIDE ? 16 * q + j : q + 16 * j; };
    auto pos = [&](int j) { return WIDE ? 17 * q + j : q + 17 * j; };
    auto rd = [&](const W* a, W (&v)[16]) {
        if constexpr (WIDE) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const V4<W> g = load4<W>(a + 16 * q + 4 * c);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[4 * c + i] = g.v[i];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = *boff(a, (q + 16 * j) << 2);
        }
    };
    auto rdk = [&](const W* a, W (&v)[16]) {  // a constant row (the key)
        if constexpr ((AB & MT_NOKEY) != 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = p + j;
        } else if constexpr (WIDE) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const V4<W> g = ldg4<W>(a + 16 * q + 4 * c);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[4 * c + i] = g.v[i];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = __ldg(boff(a, (q + 16 * j) << 2));
        }
    };
    W x[16];
    pdl_wait();
#pragma unroll 1
    for (int d = 0; d < ND; ++d) {
        W* const tb = dg[d] + QPAD * r;
        if (d == dt) {
            rd((const W*)A.c1 + run, x);
#pragma unroll
            for (int j = 0; j < 16; ++j) tb[pos(j)] = x[j];
            continue;
        }
        const W* const c = (const W*)A.modup + d * A.mu_digit_stride + run;
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = *boff(c, (q + 16 * j) << 2);
        __syncwarp();  // the staged twiddles stand
        if constexpr (!DATA) fwd_high<L>(x, stf, p, p2, p8);
        else if constexpr (!(AB & MT_NOTW1)) {
#pragma unroll
            for (int j = 1; j < 16; ++j) x[j] ^= stf[j].x ^ stf[j].y;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
        if constexpr (!DATA) {
            fwd_low<L, TW>(x, fw, fws, R, q, P, p, p2, p8);
#pragma unroll
            for (int u = 0; u < 16; ++u) x[u] = canon_sub<L>(x[u], p, p2, p4, p8);
        } else if constexpr (!(AB & MT_NOTW2)) low_reads<TW, (AB & MT_WS) != 0>(x, fw, fws, R, q);
        __syncwarp();  // every lane of the row has read the first transpose
#pragma unroll
        for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
    }
    __syncwarp();
    // part h of the product, with P c0: into ys, sigma_k applied
    auto part = [&](int h, const W (&key)[ND][16], W* yt) {
        const bool add0 = istop || (h == 0 && (m == 2 || (m == 1 && isq)));
        W c[16];
        if (add0) rd((const W*)A.c0 + (h ? (const W*)A.out1 - (const W*)A.out0 : 0) + run, c);
        const bool pc = istop || m == 1;
        const W f = pc ? ((const W*)A.pmod)[t] : (W)0, fs = pc ? ((const W*)A.pmods)[t] : (W)0;
        W kv = istop && h == 0 && kt ? kt[t - (tops - 1)] : (W)0;
        if (kv >= p) kv -= p;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            W y;
            if constexpr (DATA) {
                y = 0;
#pragma unroll
                for (int d = 0; d < ND; ++d) y ^= dg[d][QPAD * r + pos(j)] ^ key[d][j];
                if (add0) y ^= c[j];
            } else {
                Wd z = 0;
#pragma unroll
                for (int d = 0; d < ND; ++d) z += (Wd)dg[d][QPAD * r + pos(j)] * key[d][j];
                y = MM::reduce(z, P);
                if (add0) y = add<W>(add<W>(y, pc ? mul_shoup<W>(c[j], f, fs, p) : c[j], p), kv, p);
            }
            const uint32_t e = to(R * 256 + slot(j)) & 255;
            yt[QPAD * r + e + (e >> 4)] = y;
        }
        __syncwarp();
    };
    auto keyof = [&](int h, W (&key)[ND][16]) {
#pragma unroll
        for (int d = 0; d < ND; ++d) rdk((const W*)(h ? A.ka[0] : A.kb[0]) + krun + d * A.key_digit_stride, key[d]);
    };
    if constexpr (BOTH) {
        W k0[ND][16], k1[ND][16];
        keyof(0, k0), keyof(1, k1);
        part(0, k0, ys[0]), part(1, k1, ys[1]);
    }
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        W* const yt = ys[BOTH ? h : 0] + QPAD * r;
        if constexpr (!BOTH) {
            W key[ND][16];
            keyof(h, key);
            if (h) __syncwarp();  // the row of the other part is read
            part(h, key, ys[0]);
        }
        W* const out = (W*)(h ? A.out1 : A.out0) + row + Ro * 256;
        if (A.c0_mode & KS_ACC) {
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = *boff(out, (q + 16 * j) << 2);
#pragma unroll
            for (int j = 0; j < 16; ++j) yt[q + 17 * j] = add<W>(yt[q + 17 * j], x[j], p);
            __syncwarp();
        }
        if (back) {
#pragma unroll
            for (int u = 0; u < 16; ++u) x[u] = yt[17 * q + u];
            if constexpr (!DATA) inv_low<1, TW>(x, iw, iws, Ro, q, P, p, p2);
            else if constexpr (!(AB & MT_NOTW2)) low_reads<TW, (AB & MT_WS) != 0>(x, iw, iws, Ro, q);
            __syncwarp();
#pragma unroll
            for (int u = 0; u < 16; ++u) yt[17 * q + u] = x[u];
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = yt[q + 17 * j];
            if constexpr (DATA) {
                if constexpr (!(AB & MT_NOTW1)) {
#pragma unroll
                    for (int j = 1; j < 16; ++j) x[j] ^= sti[j].x ^ sti[j].y;
                }
            } else {
#pragma unroll
                for (int g = 3; g >= 0; --g) {  // m = 256 << g
                    const int hh = 8 >> g;
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        if ((j & hh) == 0) {
                            const uint2 w = sti[(1 << g) + j / (2 * hh)];
                            gs_lz<W, 1>(x[j], x[j + hh], w.x, w.y, p, p2);
                        }
                }
            }
        } else if constexpr (WIDE) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const W* const g = yt + 17 * q + 4 * c;
                store4<W>(out + 16 * q + 4 * c, g[0], g[1], g[2], g[3]);
            }
            continue;
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = yt[q + 17 * j];
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) *boff(out, (q + 16 * j) << 2) = x[j];
    }
}

#ifndef PC_HOST_EMU
template <class MM, int L, int ND>
bool go_mid_t(const KsStepsArgs& a, int sh, int inv, cudaStream_t s) {
    void (*f)(NttArgs, KsArgs, int, int, int, const uint32_t*) = nullptr;
    const int v = tune().ks_mid_t;
    if (v == 2) f = &ks_mid_t<MM, L, ND, 2>;
    else if constexpr (ND <= 2) f = v == 3 ? &ks_mid_t<MM, L, ND, 1, true> : &ks_mid_t<MM, L, ND, 1>;
    else f = &ks_mid_t<MM, L, ND, 1>;
    launch_pdl_t(f, dim3(256 / ROWS_Q, a.ks.ks.nrows), 16 * ROWS_Q, s, a.c.fwd, a.ks.ks, sh, inv & 1, a.tops, (const uint32_t*)a.md.ex);
    return true;
}
// PC_TUNE_KS_MID_T; false: ks_mid.cuh's kernel runs
template <class MM>
bool launch_mid_t(const KsStepsArgs& a, int sh, int inv, cudaStream_t s) {
    if (tune().ks_mid_t < 1 || tune().ks_mid_t > 3) return false;
    if (a.ks.ks.nrows < tune().ks_mid_t_min) return false;  // fewer rows: ks_mid
    const bool l2 = a.c.fwd.lazy >= 2;
    switch (a.ks.ks.ndig) {
        case 1: return l2 ? go_mid_t<MM, 2, 1>(a, sh, inv, s) : go_mid_t<MM, 1, 1>(a, sh, inv, s);
        case 2: return l2 ? go_mid_t<MM, 2, 2>(a, sh, inv, s) : go_mid_t<MM, 1, 2>(a, sh, inv, s);
        case 3: return l2 ? go_mid_t<MM, 2, 3>(a, sh, inv, s) : go_mid_t<MM, 1, 3>(a, sh, inv, s);
        case 4: return l2 ? go_mid_t<MM, 2, 4>(a, sh, inv, s) : go_mid_t<MM, 1, 4>(a, sh, inv, s);
    }
    return false;
}
#endif
}  // namespace ksmid
}  // namespace pc
