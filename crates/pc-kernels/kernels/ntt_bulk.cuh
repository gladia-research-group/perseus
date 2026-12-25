// u32 row passes as 16 x 16 whose twiddles (and the forward pass's words) come by bulk copies, for sm_100 (PC_TUNE_ROWS_BULK; 0 = off).
// Same words as ntt_fwd_rows_d / ntt_inv_rows_d.
//
// Why: ntt_fwd_rows_q spends 36 % fewer instructions than ntt_fwd_rows_d and gains 1-2 % on the B200: its threads own 16
// consecutive words each, so every load and store of a warp touches 8 lines a row for 256 bytes. Here
//   the last four stages' full twiddles of a block's 8 rows (4 runs a table, 15 KB in all) are asked for before the wait of the
//   dependent launch and are read from shared memory, one round trip in place of four;
//   the forward pass's rows come the same way;
//   the side of a pass where a thread owns 16 consecutive words goes through a second transpose (LINES), after which lane q owns
//   words 4 q + 64 k: 8 whole lines a row in place of 32 parts, for the epilogues' other operands too.
#pragma once
#include "bulk.cuh"
#include "ntt.cuh"

namespace pc {
namespace ntt {
constexpr int RB_HEAD = 16;                             // two mbarriers: twiddles, words
constexpr int RB_ROW = QPAD * 4;                        // bytes between two rows
constexpr int RB_TW = RB_HEAD + ROWS_Q * RB_ROW;        // the twiddles
template <int TW>
constexpr int RB_TAB = TW > 3 ? 1920 : 1024;  // words of one table: 128 (1 + 2 + 4 + 8), or the last stage's 128 factors V
template <int TW>
constexpr int RB_SMEM = RB_TW + 2 * 4 * RB_TAB<TW>;

// thread 0: the copies of the block's twiddles, rows R0 to R0 + 7
template <int TW>
__device__ __forceinline__ void rb_ask_tw(uint32_t sb, const uint32_t* w, const uint32_t* ws, uint32_t R0) {
    bulk::mb_expect(sb, 2 * 4 * RB_TAB<TW>);
#pragma unroll
    for (int G = 0; G < 4; ++G) {
        const bool full = G < TW;
        const uint32_t from = full ? (4096u << G) + (R0 << (4 + G)) : 0u, n = full ? 512u << G : 512u, to = sb + RB_TW + 512 * ((1 << G) - 1);
        bulk::bulk_n(to, w + from, n, sb);
        bulk::bulk_n(to + 4 * RB_TAB<TW>, ws + from, n, sb);
    }
}
// the 2^G pairs of thread q of row r in the stage m = 4096 << G, from shared memory (TW <= G: the factors V, the same for every row)
template <int G, int TW>
__device__ __forceinline__ void rb_tw(const uint32_t* tw, uint32_t r, uint32_t q, uint32_t (&t)[1 << G], uint32_t (&ts)[1 << G]) {
    const uint32_t* a = tw + 128 * ((1 << G) - 1) + (((G < TW ? 16 * r : 0u) + q) << G);
    const uint32_t* b = a + RB_TAB<TW>;
    if constexpr (G == 0) t[0] = a[0], ts[0] = b[0];
    else if constexpr (G == 1) {
        const uint2 x = *(const uint2*)a, y = *(const uint2*)b;
        t[0] = x.x, t[1] = x.y, ts[0] = y.x, ts[1] = y.y;
    } else {
#pragma unroll
        for (int k = 0; k < (1 << G); k += 4) {
            const uint4 x = *(const uint4*)(a + k), y = *(const uint4*)(b + k);
            t[k] = x.x, t[k + 1] = x.y, t[k + 2] = x.z, t[k + 3] = x.w;
            ts[k] = y.x, ts[k + 1] = y.y, ts[k + 2] = y.z, ts[k + 3] = y.w;
        }
    }
}
template <int L, int G, int TW, bool INV>
__device__ __forceinline__ void rb_stage(uint32_t (&x)[16], const uint32_t* tw, uint2 U, uint32_t r, uint32_t q, uint32_t p, uint32_t p2, uint32_t p8) {
    constexpr int h = 8 >> G;
    uint32_t t[1 << G], ts[1 << G];
    rb_tw<G, TW>(tw, r, q, t, ts);
    auto mul = [&](uint32_t v, int k) { return G < TW ? mul_lz<uint32_t, L>(v, t[k], ts[k], p) : mul_uv<uint32_t, L>(v, U.x, U.y, t[k], ts[k], p); };
#pragma unroll
    for (int e = 0; e < 16; ++e)
        if ((e & h) == 0) {
            const int k = e / (2 * h);
            if constexpr (INV) {
                const uint32_t a = x[e], b = x[e + h];
                x[e] = gs_sum<uint32_t, L>(a, b, p, p2);
                x[e + h] = mul(gs_dif<uint32_t, L>(a, b, p, p2), k);
            } else {
                ct_t<uint32_t, L>(x[e], x[e + h], mul(x[e + h], k), p, p2, p8, 13 + G);
            }
        }
}

template <int L, int TW, bool LINES>
__global__ void __launch_bounds__(16 * ROWS_Q, 8) ntt_fwd_rows_b(NttArgs T) {
    using W = uint32_t;
    __shared__ __align__(16) char rb_smem_[RB_SMEM<TW>];
    __shared__ uint2 st[ROWS_Q * 16];
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R0 = blockIdx.x * ROWS_Q, R = R0 + r;
    W* const a0 = (W*)T.base + (size_t)T.roff[row] * N + R0 * 256;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(rb_smem_);
    uint2* const stw = st + 16 * r;
    W* const tb = (W*)(rb_smem_ + RB_HEAD) + QPAD * r;
    const W* const tw = (const W*)(rb_smem_ + RB_TW);
    if (threadIdx.x == 0) {
        bulk::mb_init(sb);
        bulk::mb_init(sb + 8);
        rb_ask_tw<TW>(sb, w, ws, R0);
    }
    stage_tw16(stw, w, ws, R, q);
    uint2 U{};
    if (TW < 4) U = tw2(w, ws, 32768u + (R << 7));
    if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP
    pdl_wait();
    __syncthreads();  // the barriers are set, the row pairs staged
    if (threadIdx.x == 0) {
        bulk::mb_expect(sb + 8, ROWS_Q * 1024);
#pragma unroll 1
        for (int i = 0; i < ROWS_Q; ++i) bulk::bulk_n(sb + RB_HEAD + i * RB_ROW, a0 + 256 * i, 1024, sb + 8);
    }
    bulk::mb_wait(sb + 8, 0);
    W x[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = tb[q + 16 * j];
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
    __syncwarp();  // the row is read: its place takes the transpose
#pragma unroll
    for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
    bulk::mb_wait(sb, 0);
    rb_stage<L, 0, TW, false>(x, tw, U, r, q, p, p2, p8);
    rb_stage<L, 1, TW, false>(x, tw, U, r, q, p, p2, p8);
    rb_stage<L, 2, TW, false>(x, tw, U, r, q, p, p2, p8);
    rb_stage<L, 3, TW, false>(x, tw, U, r, q, p, p2, p8);
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = canon_sub<L>(x[u], p, p2, p4, p8);
    if (LINES) {
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
        __syncwarp();
        // word e = 4 q + 64 k + i lies at e + (e >> 4)
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[4 * k + i] = tb[4 * q + (q >> 2) + 68 * k + i];
    }
    const uint32_t e0 = LINES ? 4 * q : 16 * q, es = LINES ? 64 : 4;
    if (T.epi) {
        const size_t at = (size_t)T.roff[row] * N + R * 256 + e0;
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        W* const eo = epi_out<W>(T, row);
#pragma unroll
        for (int k = 0; k < 4; ++k) epi4<W>(T, eo, at + es * k, x + 4 * k, sc, scs, p);
        return;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) store4<W>(boff(a0, (256 * r + e0 + es * k) << 2), x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
}

template <int L, int TW, bool LINES>
__global__ void __launch_bounds__(16 * ROWS_Q, 8) ntt_inv_rows_b(NttArgs T) {
    using W = uint32_t;
    __shared__ __align__(16) char rb_smem_[RB_SMEM<TW>];
    __shared__ uint2 st[ROWS_Q * 16];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R0 = blockIdx.x * ROWS_Q, R = R0 + r;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const W* const in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + R * 256 : a;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(rb_smem_);
    uint2* const stw = st + 16 * r;
    W* const tb = (W*)(rb_smem_ + RB_HEAD) + QPAD * r;
    const W* const tw = (const W*)(rb_smem_ + RB_TW);
    if (threadIdx.x == 0) {
        bulk::mb_init(sb);
        rb_ask_tw<TW>(sb, w, ws, R0);
    }
    stage_tw16(stw, w, ws, R, q);
    uint2 U{};
    if (TW < 4) U = tw2(w, ws, 32768u + (R << 7));
    pdl_wait();  // launched dependent with PC_TUNE_DEP only
    W x[16];
    const uint32_t e0 = LINES ? 4 * q : 16 * q, es = LINES ? 64 : 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const V4<W> v = load4_sum<W>(in + e0 + es * k, T.snum, T.sstride, p);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[4 * k + i] = v.v[i];
    }
    if (LINES) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) tb[4 * q + (q >> 2) + 68 * k + i] = x[4 * k + i];
    }
    __syncthreads();  // the barrier is set, the row pairs staged
    if (LINES) {
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
    }
    bulk::mb_wait(sb, 0);
    rb_stage<L, 3, TW, true>(x, tw, U, r, q, p, p2, 0);
    rb_stage<L, 2, TW, true>(x, tw, U, r, q, p, p2, 0);
    rb_stage<L, 1, TW, true>(x, tw, U, r, q, p, p2, 0);
    rb_stage<L, 0, TW, true>(x, tw, U, r, q, p, p2, 0);
    __syncwarp();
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
// the row pass of a chunk of m rows when the card's choice says so (false: the caller's kernel runs)
template <int L, bool INV>
bool launch_rows_b(const NttArgs& b, int m, cudaStream_t s) {
    const Tune& t = tune();
    if (t.rows_bulk <= 0 || !(t.rows_bulk_at & (INV ? 2 : 1)) || m < t.rows_bulk_min || (t.rows_bulk_max && m > t.rows_bulk_max) || card_arch() < 90) return false;
    const dim3 g(256 / ROWS_Q, m);
    auto go = [&](void (*k)(NttArgs)) {
        if constexpr (INV) k<<<g, 16 * ROWS_Q, 0, s>>>(b);
        else launch_pdl_t(k, g, 16 * ROWS_Q, s, b);
    };
    if constexpr (INV) go(t.rows_bulk == 1 ? ntt_inv_rows_b<L, 4, false> : t.rows_bulk == 3 ? ntt_inv_rows_b<L, 3, true> : ntt_inv_rows_b<L, 4, true>);
    else go(t.rows_bulk == 1 ? ntt_fwd_rows_b<L, 4, false> : t.rows_bulk == 3 ? ntt_fwd_rows_b<L, 3, true> : ntt_fwd_rows_b<L, 4, true>);
    return true;
}
template <int L, bool INV>
bool launch_rows_k(const NttArgs& b, int m, cudaStream_t s, int k) {
    if (k < 2 || k > 7 || (k <= 4 && card_arch() < 90)) return false;
    const dim3 g(256 / ROWS_Q, m);
    auto go = [&](void (*f)(NttArgs)) {
        if constexpr (INV) f<<<g, 16 * ROWS_Q, 0, s>>>(b);
        else launch_pdl_t(f, g, 16 * ROWS_Q, s, b);
    };
    if constexpr (INV) {
        void (*const f[6])(NttArgs) = {ntt_inv_rows_b<L, 4, false>, ntt_inv_rows_b<L, 4, true>, ntt_inv_rows_b<L, 3, true>,
                                       ntt_inv_rows_q<L, 2>, ntt_inv_rows_q<L, 3>, ntt_inv_rows_q<L, 4>};
        go(f[k - 2]);
    } else {
        void (*const f[6])(NttArgs) = {ntt_fwd_rows_b<L, 4, false>, ntt_fwd_rows_b<L, 4, true>, ntt_fwd_rows_b<L, 3, true>,
                                       ntt_fwd_rows_q<L, 2>, ntt_fwd_rows_q<L, 3>, ntt_fwd_rows_q<L, 4>};
        go(f[k - 2]);
    }
    return true;
}
}  // namespace ntt
}  // namespace pc
