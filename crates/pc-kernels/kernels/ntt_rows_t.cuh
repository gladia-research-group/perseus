// PC_TUNE_ROWS_TAB t, u: the forward row pass as 16 x 16 (ntt_fwd_rows_q: 16 threads a row, ROWS_Q rows a block) with a
// second transpose after the butterflies, so that the words, the output step's x and its output all move as 4-byte
// accesses, a row's 16 lanes on 64 consecutive bytes, and one twiddle table past stage 12 (stages 9-12 take theirs, 15 KB
// a prime, staged as in ntt_fwd_rows_q; they stay in L1). The ablation on the RTX ("abl", 128 rows, two limbs a prime):
// v and the output in 16-byte accesses cost 55 ns a limb, the second table (ws) of stages 13-16 89.
//   TF 0: both tables, as ntt_fwd_rows_q (the bench's reference)
//   TF 1: w only past stage 12, its Shoup companion computed (shoup_of: two products and one correction)
//   TF 2: quotients in doubles (ntt_fp.cuh, F = 4): w only, no companion read at all; full-rate FP64 and lazy 2 only
// Same words as every other forward row pass. Off by default (t: TF 2 where it runs, else TF 1; u: TF 1; s: TF 0). The inverse
// (ntt_inv_rows_t) the same way: its words in by 4-byte accesses through a first transpose, TF 0 or 1.
#pragma once

namespace pc {
namespace ntt {

// floor(2^32 w / p) for w < p, from floor(2^64 / p) = mh 2^32 + ml: w mh + floor(w ml / 2^32) is that or one less, and
// 2^32 w - s p (in [0, 2p) < 2^32, so its low word) says which
__device__ __forceinline__ uint32_t shoup_of(uint32_t w, uint32_t mh, uint32_t ml, uint32_t p) {
    const uint32_t s = w * mh + __umulhi(w, ml);
    return 0u - s * p >= p ? s + 1 : s;
}
// stage m = 4096 << G of row R with w only (the companions computed)
template <int L, int G>
__device__ __forceinline__ void ct_stage16_w(uint32_t (&x)[16], const uint32_t* w, uint32_t R, uint32_t q, uint32_t mh, uint32_t ml, uint32_t p, uint32_t p2,
                                             uint32_t p8) {
    constexpr int h = 8 >> G;
    const uint32_t i = (q << G) + (4096u << G) + (R << (4 + G));
    uint32_t t[1 << G];
    if constexpr (G == 3) {
        const V4<uint32_t> a = ldg4<uint32_t>(boff(w, i << 2)), b = ldg4<uint32_t>(boff(w, (i + 4) << 2));
#pragma unroll
        for (int k = 0; k < 4; ++k) t[k] = a.v[k], t[k + 4] = b.v[k];
    } else {
        ldtw<uint32_t, 1 << G>(boff(w, i << 2), t);
    }
#pragma unroll
    for (int k = 0; k < (1 << G); ++k) {
        const uint32_t ts = shoup_of(t[k], mh, ml, p);
#pragma unroll
        for (int e = 2 * h * k; e < 2 * h * k + h; ++e) ct_t<uint32_t, L>(x[e], x[e + h], mul_lz<uint32_t, L>(x[e + h], t[k], ts, p), p, p2, p8, 13 + G);
    }
}

// MODE & 1: the next launch may start while this pass runs (PC_TUNE_PDL_MORE); MODE & ROWS_EXT: the grouped outputs (eouts)
template <int L, int TF, int MODE = 0>
__global__ void __launch_bounds__(16 * ROWS_Q) ntt_fwd_rows_t(NttArgs T) {
    static_assert(TF != 2 || L == 2, "the float pass takes lazy 2 words");
    using W = uint32_t;
    __shared__ W s[ROWS_Q * QPAD];
    __shared__ uint2 st[ROWS_Q * 16];
    if constexpr ((MODE & 1) != 0) pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R = blockIdx.x * ROWS_Q + r;
    const size_t at = (size_t)T.roff[row] * N + R * 256;
    W* const a = (W*)T.base + at;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    uint2* const stw = st + 16 * r;
    if constexpr (TF == 2) {
        if (q) stw[q] = make_uint2(w[((255 + R) << (31 - __clz((int)q))) + q], 0u);  // stage_tw16 without the companion
    } else {
        stage_tw16(stw, w, ws, R, q);
    }
    W x[16];
    if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *boff(a, (q + 16 * j) << 2);
    __syncwarp();
    W* const tb = s + QPAD * r;
    if constexpr (TF == 2) {
        const FpPrime P(T.pr[pid]);
        static_assert(fp_fwd_fits(4, 512 - 33, 512 + 33, 0, 1024));
        const double c8 = fp_red_c<8>(P), cr = fp_red_c<0>(P);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fp_red<8>(x[j], P, c8);  // as ntt_fwd_rows_fp
        {
            uint2 w0[1], w1[2], w2[4], w3[8];
            staged_w<0>(stw, 1, w0), staged_w<1>(stw, 2, w1), staged_w<2>(stw, 4, w2), staged_w<3>(stw, 8, w3);
            ct_stages_fp<4>(x, w0, w1, w2, w3, P);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
        {
            uint2 w0[1], w1[2], w2[4], w3[8];
            load_w16<4, 0>(w, ws, R, q, w0), load_w16<4, 1>(w, ws, R, q, w1), load_w16<4, 2>(w, ws, R, q, w2), load_w16<4, 3>(w, ws, R, q, w3);
            ct_stages_fp<4>(x, w0, w1, w2, w3, P);
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = fp_canon(fp_red<0>(x[u], P, cr), P.p);
    } else {
#pragma unroll
        for (int g = 0; g < 4; ++g) {  // m = 256 << g
            const int h = 8 >> g;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if ((j & h) == 0) {
                    const uint2 t = stw[(1 << g) + j / (2 * h)];
                    ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, 9 + g);
                }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
        if constexpr (TF == 0) {
            ct_stage16<L, 0, true>(x, w, ws, R, q, p, p2, p8);
            ct_stage16<L, 1, true>(x, w, ws, R, q, p, p2, p8);
            ct_stage16<L, 2, true>(x, w, ws, R, q, p, p2, p8);
            ct_stage16<L, 3, true>(x, w, ws, R, q, p, p2, p8);
        } else {
            const uint64_t mu = T.pr[pid].mu_lo;
            const W mh = (W)(mu >> 32), ml = (W)mu;
            ct_stage16_w<L, 0>(x, w, R, q, mh, ml, p, p2, p8);
            ct_stage16_w<L, 1>(x, w, R, q, mh, ml, p, p2, p8);
            ct_stage16_w<L, 2>(x, w, R, q, mh, ml, p, p2, p8);
            ct_stage16_w<L, 3>(x, w, R, q, mh, ml, p, p2, p8);
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = canon_sub<L>(x[u], p, p2, p4, p8);
    }
    // the second transpose: lane q gets words q + 16 j back
    if (T.epi) {
        const W* const ex = (const W*)T.ex + at + q;
        W xe[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) xe[j] = ex[16 * j];  // in flight across the transpose
        __syncwarp();  // every lane of the row has read the first transpose
#pragma unroll
        for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = tb[q + 17 * j];
        for (int k = 1; k < T.xnum; ++k)
#pragma unroll
            for (int j = 0; j < 16; ++j) xe[j] = add<W>(xe[j], ex[k * T.xstride + 16 * j], p);
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        W* eo = (W*)T.eout;
        if constexpr ((MODE & ROWS_EXT) != 0) eo = epi_out<W>(T, row);
        W* const o = eo + at + q;
        const W* const d = T.ed ? (const W*)T.ed + at + q : o;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            W y;
            if (T.epi == 3) {
                y = add<W>(mul_shoup<W>(xe[j], sc, scs, p), x[j], p);
            } else {
                y = mul_shoup<W>(sub<W>(xe[j], x[j], p), sc, scs, p);
                if (T.epi == 2) y = add<W>(d[16 * j], y, p);
            }
            o[16 * j] = y;
        }
        return;
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 16; ++j) *boff(a, (q + 16 * j) << 2) = tb[q + 17 * j];
}

// stage m = 4096 << G of the inverse, row R, with w only (the companions computed)
template <int L, int G>
__device__ __forceinline__ void gs_stage16_w(uint32_t (&x)[16], const uint32_t* w, uint32_t R, uint32_t q, uint32_t mh, uint32_t ml, uint32_t p, uint32_t p2) {
    constexpr int h = 8 >> G;
    const uint32_t i = (q << G) + (4096u << G) + (R << (4 + G));
    uint32_t t[1 << G];
    if constexpr (G == 3) {
        const V4<uint32_t> a = ldg4<uint32_t>(boff(w, i << 2)), b = ldg4<uint32_t>(boff(w, (i + 4) << 2));
#pragma unroll
        for (int k = 0; k < 4; ++k) t[k] = a.v[k], t[k + 4] = b.v[k];
    } else {
        ldtw<uint32_t, 1 << G>(boff(w, i << 2), t);
    }
#pragma unroll
    for (int k = 0; k < (1 << G); ++k) {
        const uint32_t ts = shoup_of(t[k], mh, ml, p);
#pragma unroll
        for (int e = 2 * h * k; e < 2 * h * k + h; ++e) {
            const uint32_t a = x[e], b = x[e + h], d = gs_dif<uint32_t, L>(a, b, p, p2);
            x[e] = gs_sum<uint32_t, L>(a, b, p, p2);
            x[e + h] = mul_lz<uint32_t, L>(d, t[k], ts, p);
        }
    }
}

// The inverse the same way (ntt_inv_rows_q with a transpose first): its words (the sum of snum source rows) come in as
// 4-byte accesses, 64 bytes a row, where ntt_inv_rows_q reads 16-byte vectors; TF 0 both tables, 1 the companions of stages
// 16-13 computed (no float form: integers on every card)
template <int L, int TF>
__global__ void __launch_bounds__(16 * ROWS_Q) ntt_inv_rows_t(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[ROWS_Q * QPAD];
    __shared__ uint2 st[ROWS_Q * 16];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R = blockIdx.x * ROWS_Q + r;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const W* const in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + R * 256 : a;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    uint2* const stw = st + 16 * r;
    stage_tw16(stw, w, ws, R, q);
    pdl_wait();  // launched dependent with PC_TUNE_DEP only
    W x[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *boff(in, (q + 16 * j) << 2);
    for (int k = 1; k < T.snum; ++k)
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = add<W>(x[j], in[k * T.sstride + q + 16 * j], p);
    W* const tb = s + QPAD * r;
#pragma unroll
    for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
    if constexpr (TF == 0) {
        gs_stage16<L, 3, true>(x, w, ws, R, q, p, p2);
        gs_stage16<L, 2, true>(x, w, ws, R, q, p, p2);
        gs_stage16<L, 1, true>(x, w, ws, R, q, p, p2);
        gs_stage16<L, 0, true>(x, w, ws, R, q, p, p2);
    } else {
        const uint64_t mu = T.pr[pid].mu_lo;
        const W mh = (W)(mu >> 32), ml = (W)mu;
        gs_stage16_w<L, 3>(x, w, R, q, mh, ml, p, p2);
        gs_stage16_w<L, 2>(x, w, R, q, mh, ml, p, p2);
        gs_stage16_w<L, 1>(x, w, R, q, mh, ml, p, p2);
        gs_stage16_w<L, 0>(x, w, R, q, mh, ml, p, p2);
    }
    __syncwarp();  // every lane of the row has read the first transpose
#pragma unroll
    for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = tb[q + 17 * j];
#pragma unroll
    for (int g = 3; g >= 0; --g) {  // m = 256 << g
        const int h = 8 >> g;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = stw[(1 << g) + j / (2 * h)];
                gs_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2);
            }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) *boff(a, (q + 16 * j) << 2) = x[j];
}

// ---------------------------------------------------------------- launch
// PC_TUNE_ROWS_TAB code k: 11 (t) forward TF 2 where it runs (full-rate FP64, lazy 2), else TF 1, inverse TF 1; 12 (u) TF 1;
// 13 (s) TF 0 (both tables), either direction. False: another kernel runs
template <int L, bool INV>
bool launch_rows_t(const NttArgs& b, int m, cudaStream_t s, int k) {
    if (k < 11 || k > 13) return false;
    const dim3 g(256 / ROWS_Q, m);
    const Tune& t = tune();
    if constexpr (INV) {
        void (*const f)(NttArgs) = k == 13 ? ntt_inv_rows_t<L, 0> : ntt_inv_rows_t<L, 1>;
        if (t.pdl_more & 1) launch_pdl_t(f, g, 16 * ROWS_Q, s, b);
        else f<<<g, 16 * ROWS_Q, 0, s>>>(b);
        return true;
    }
    const bool ext = b.erows > 0 || (b.chunk & NTT_TRIG), more = (t.pdl_more & 2) != 0;
    auto pick = [&](auto tf) -> void (*)(NttArgs) {
        constexpr int TF = decltype(tf)::value;
        if (ext) return more ? ntt_fwd_rows_t<L, TF, ROWS_EXT | 1> : ntt_fwd_rows_t<L, TF, ROWS_EXT>;
        return more ? ntt_fwd_rows_t<L, TF, 1> : ntt_fwd_rows_t<L, TF, 0>;
    };
    void (*f)(NttArgs) = k == 13 ? pick(std::integral_constant<int, 0>()) : pick(std::integral_constant<int, 1>());
    if constexpr (L == 2)
        if (k == 11 && fp64_full()) f = pick(std::integral_constant<int, 2>());
    launch_pdl_t(f, g, 16 * ROWS_Q, s, b);
    return true;
}
}  // namespace ntt
}  // namespace pc
