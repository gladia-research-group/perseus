// The middle of a small key switch in one launch (ks_steps; u32, lazy transforms, one ciphertext, one stored dense key;
// PC_TUNE_KS_STEPS = 1, 0 = off): the last (row) pass of the ModUp digits' forward transforms, the inner product with the key
// and, on the special rows, the first (row) pass of the ModDown's inverse transforms. The three share their unit: a warp
// owns 256 consecutive slots of a row, sigma_k maps such a run onto another whole run, so nothing leaves the warp's shared
// memory between the first read and the last write. One launch for three, and the digits' and the special rows' words are
// not written and read back in between.
//   Around it: ntt_slab.cuh's launch on both sides (PC_TUNE_KS_STEPS: five launches for eleven), or the column passes and
//   conversions as launches of their own (PC_TUNE_KS_MID: nine), or ks_cols.cuh's (with PC_TUNE_KS_COL: five).
#pragma once
#include "arith.cuh"
#include "bulk.cuh"
#include "ks.cuh"
#include "ks_cols.cuh"
#include "ks_mid_t.cuh"
#include "ntt.cuh"
#include "ntt_slab.cuh"
#include "tune.cuh"

namespace pc {
namespace ksmid {
using W = uint32_t;
using namespace ntt;
constexpr int DIG_MAX = 8;  // digits of lazily summed products: 8 (2^30)^2 < 2^64

// ntt_fwd_rows_d's stages: x[j] = word lane + 32 j of row R in, word 8 lane + j (canonical) out
template <int L>
__device__ __forceinline__ void fwd_row(W (&x)[8], W* tb, const W* w, const W* ws, uint32_t R, uint32_t lane, W p) {
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    {  // t = 128
        const uint2 t = tw2(w, ws, 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) ct_lz<W, L>(x[j], x[j + 4], t.x, t.y, p, p2, p8, 9);
    }
    {  // t = 64
        const uint4 t = tw4(w, ws, 512 + 2 * R);
        ct_lz<W, L>(x[0], x[2], t.x, t.y, p, p2, p8, 10);
        ct_lz<W, L>(x[1], x[3], t.x, t.y, p, p2, p8, 10);
        ct_lz<W, L>(x[4], x[6], t.z, t.w, p, p2, p8, 10);
        ct_lz<W, L>(x[5], x[7], t.z, t.w, p, p2, p8, 10);
    }
    {  // t = 32
        const uint4 t0 = tw4(w, ws, 1024 + 4 * R), t1 = tw4(w, ws, 1026 + 4 * R);
        ct_lz<W, L>(x[0], x[1], t0.x, t0.y, p, p2, p8, 11);
        ct_lz<W, L>(x[2], x[3], t0.z, t0.w, p, p2, p8, 11);
        ct_lz<W, L>(x[4], x[5], t1.x, t1.y, p, p2, p8, 11);
        ct_lz<W, L>(x[6], x[7], t1.z, t1.w, p, p2, p8, 11);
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
        const uint2 t = tw2(w, ws, 2048 + 8 * R + (lane >> 2));
        ct_pair<W, L>(x, 2, (lane & 2) == 0, t.x, t.y, p, p2, p8, 12);
    }
    {  // t = 8
        const uint2 t = tw2(w, ws, 4096 + 16 * R + (lane >> 1));
        ct_pair<W, L>(x, 1, (lane & 1) == 0, t.x, t.y, p, p2, p8, 13);
    }
    auto ct_uv = [&](W& a_, W& b_, uint2 u, W v, W vs, int S) { ct_t<W, L>(a_, b_, mul_uv<W, L>(b_, u.x, u.y, v, vs, p), p, p2, p8, S); };
    {  // t = 4: U V
        const uint2 u = tw2(w, ws, 8192 + 32 * R), v = tw2(w, ws, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) ct_uv(x[k], x[k + 4], u, v.x, v.y, 14);
    }
    {  // t = 2
        const uint2 u = tw2(w, ws, 16384 + 64 * R);
        const uint4 v = tw4(w, ws, 2 * lane);
        ct_uv(x[0], x[2], u, v.x, v.y, 15);
        ct_uv(x[1], x[3], u, v.x, v.y, 15);
        ct_uv(x[4], x[6], u, v.z, v.w, 15);
        ct_uv(x[5], x[7], u, v.z, v.w, 15);
    }
    {  // t = 1
        const uint2 u = tw2(w, ws, 32768 + 128 * R);
        const uint4 va = tw4(w, ws, 4 * lane), vb = tw4(w, ws, 4 * lane + 2);
        ct_uv(x[0], x[1], u, va.x, va.y, 16);
        ct_uv(x[2], x[3], u, va.z, va.w, 16);
        ct_uv(x[4], x[5], u, vb.x, vb.y, 16);
        ct_uv(x[6], x[7], u, vb.z, vb.w, 16);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] = canon_sub<L>(x[u], p, p2, p4, p8);
}
// ntt_inv_rows_d's stages: x[u] = word 8 lane + u of row R in, word lane + 32 u (lazy) out
template <int L>
__device__ __forceinline__ void inv_row(W (&x)[8], W* tb, const W* w, const W* ws, uint32_t R, uint32_t lane, W p) {
    const W p2 = kp<W>(p, 2);
    auto gs_uv = [&](W& a_, W& b_, uint2 u, W v, W vs) {
        const W x0 = a_, x1 = b_;
        a_ = gs_sum<W, L>(x0, x1, p, p2);
        b_ = mul_uv<W, L>(gs_dif<W, L>(x0, x1, p, p2), u.x, u.y, v, vs, p);
    };
    {  // t = 1
        const uint2 u = tw2(w, ws, 32768 + 128 * R);
        const uint4 va = tw4(w, ws, 4 * lane), vb = tw4(w, ws, 4 * lane + 2);
        gs_uv(x[0], x[1], u, va.x, va.y);
        gs_uv(x[2], x[3], u, va.z, va.w);
        gs_uv(x[4], x[5], u, vb.x, vb.y);
        gs_uv(x[6], x[7], u, vb.z, vb.w);
    }
    {  // t = 2
        const uint2 u = tw2(w, ws, 16384 + 64 * R);
        const uint4 v = tw4(w, ws, 2 * lane);
        gs_uv(x[0], x[2], u, v.x, v.y);
        gs_uv(x[1], x[3], u, v.x, v.y);
        gs_uv(x[4], x[6], u, v.z, v.w);
        gs_uv(x[5], x[7], u, v.z, v.w);
    }
    {  // t = 4
        const uint2 u = tw2(w, ws, 8192 + 32 * R), v = tw2(w, ws, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) gs_uv(x[k], x[k + 4], u, v.x, v.y);
    }
    {  // t = 8
        const uint2 t = tw2(w, ws, 4096 + 16 * R + (lane >> 1));
        gs_pair<W, L>(x, 1, (lane & 1) == 0, t.x, t.y, p, p2);
    }
    {  // t = 16
        const uint2 t = tw2(w, ws, 2048 + 8 * R + (lane >> 2));
        gs_pair<W, L>(x, 2, (lane & 2) == 0, t.x, t.y, p, p2);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint32_t e = 8 * lane + u;
        tb[e + (e >> 5)] = x[u];
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = tb[lane + 32 * j + ((lane + 32 * j) >> 5)];
    {  // t = 32
        const uint4 t0 = tw4(w, ws, 1024 + 4 * R), t1 = tw4(w, ws, 1026 + 4 * R);
        gs_lz<W, L>(x[0], x[1], t0.x, t0.y, p, p2);
        gs_lz<W, L>(x[2], x[3], t0.z, t0.w, p, p2);
        gs_lz<W, L>(x[4], x[5], t1.x, t1.y, p, p2);
        gs_lz<W, L>(x[6], x[7], t1.z, t1.w, p, p2);
    }
    {  // t = 64
        const uint4 t = tw4(w, ws, 512 + 2 * R);
        gs_lz<W, L>(x[0], x[2], t.x, t.y, p, p2);
        gs_lz<W, L>(x[1], x[3], t.x, t.y, p, p2);
        gs_lz<W, L>(x[4], x[6], t.z, t.w, p, p2);
        gs_lz<W, L>(x[5], x[7], t.z, t.w, p, p2);
    }
    {  // t = 128
        const uint2 t = tw2(w, ws, 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) gs_lz<W, L>(x[j], x[j + 4], t.x, t.y, p, p2);
    }
}

// The four rows of a block between their order in memory for ks_cols.cuh (TILE: word 4 X + r) and the warps' shared memory: a
// thread moves two columns X of all four, sixteen bytes each. rows4: s[r] = row r; wrows4: row r = s[of[r]]
__device__ __forceinline__ uint32_t pad5(uint32_t e) { return e + (e >> 5); }
__device__ __forceinline__ void rows4(W (*s)[256 + 8], const W* a) {
    const uint32_t t = threadIdx.x;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t X = t + 128 * k, e = pad5(X);
        const uint4 v = *(const uint4*)boff(a, (4 * X) << 2);
        s[0][e] = v.x, s[1][e] = v.y, s[2][e] = v.z, s[3][e] = v.w;
    }
}
__device__ __forceinline__ void wrows4(const W (*s)[256 + 8], const int* of, W* a) {
    const uint32_t t = threadIdx.x;
    const int o0 = of[0], o1 = of[1], o2 = of[2], o3 = of[3];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t X = t + 128 * k, e = pad5(X);
        *(uint4*)boff(a, (4 * X) << 2) = make_uint4(s[o0][e], s[o1][e], s[o2][e], s[o3][e]);
    }
}
// the first pass of an inverse transform out to TILE order, and the last of a forward one from it (epilogues 0 to 3, 5)
template <int OCC>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) inv_rows_tile(NttArgs T) {
    __shared__ W s[ROWS_D][256 + 8];
    pdl_trigger();
    const int row = blockIdx.y, pid = T.rprime[row];
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5, R = blockIdx.x * ROWS_D + wp;
    const W p = (W)T.pr[pid].p;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + (size_t)blockIdx.x * ROWS_D * 256;
    const W* const in = (T.soff ? (const W*)T.src + (size_t)T.soff[row] * N : (const W*)T.base + (size_t)T.roff[row] * N) + R * 256 + 8 * lane;
    W x[8];
    pdl_wait();
    const V4<W> v0 = load4_sum<W>(in, T.snum, T.sstride, p), v1 = load4_sum<W>(in + 4, T.snum, T.sstride, p);
#pragma unroll
    for (int u = 0; u < 4; ++u) x[u] = v0.v[u], x[4 + u] = v1.v[u];
    inv_row<1>(x, s[wp], (const W*)T.iw + (size_t)pid * N, (const W*)T.iws + (size_t)pid * N, R, lane, p);
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) s[wp][pad5(lane + 32 * j)] = x[j];
    __syncthreads();
    const int of[4] = {0, 1, 2, 3};
    wrows4(s, of, a);
}
template <int L, bool LIN, int OCC>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) fwd_rows_tile(NttArgs T) {
    __shared__ W s[ROWS_D][256 + 8];
    if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP: the launch after it may be none of a key switch's
    const int row = blockIdx.y, pid = T.rprime[row];
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5, R = blockIdx.x * ROWS_D + wp;
    const W p = (W)T.pr[pid].p;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N;
    const W *const w = (const W*)T.fw + (size_t)pid * N, *const ws = (const W*)T.fws + (size_t)pid * N;
    W x[8];
    pdl_wait();
    rows4(s, a + (size_t)blockIdx.x * ROWS_D * 256);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[wp][pad5(lane + 32 * j)];
    __syncwarp();
    fwd_row<L>(x, s[wp], w, ws, R, lane, p);
    const size_t r = (size_t)T.roff[row] * N + R * 256 + 8 * lane;
    if (T.epi) {
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        if constexpr (LIN) {
            lin4<W>(T, row, pid, r, x, sc, scs, p);
            lin4<W>(T, row, pid, r + 4, x + 4, sc, scs, p);
        } else {
            epi4<W>(T, (W*)T.eout, r, x, sc, scs, p);
            epi4<W>(T, (W*)T.eout, r + 4, x + 4, sc, scs, p);
        }
        return;
    }
    __syncthreads();  // the block's four rows are read
    store4<W>((W*)T.base + r, x[0], x[1], x[2], x[3]);
    store4<W>((W*)T.base + r + 4, x[4], x[5], x[6], x[7]);
}

// F: the digits' transforms (tables, lazy); inv & 2: the block's key rows into L2 before the wait; inv & 1: the special rows leave as ntt_inv_rows_d leaves them, else as the dot
// writes them. ONE: one digit, no sum to keep across transforms.
// tops > 0 (c0_mode 0, one key switch, no automorphism): the Q rows from tops - 1 on, which the ModDown fused with a rescale
// drops too: P c is added to both parts (c at A.c0, its parts as far apart as the outputs'), to part 0 also kt[t - tops + 1],
// and they leave as the special rows do
// TILE: the digits' rows come, and the rows that leave after an inverse pass go, in ks_cols.cuh's order
// OCC: blocks per SM the registers must leave room for (8: 64 registers and a spill of some 50 bytes; 6: 80 and none)
template <class MM, int L, bool ONE, int OCC = 8, bool TILE = false>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ks_mid(NttArgs F, KsArgs A, int sh, int inv, int tops, const W* kt) {
    using Wd = WideOf<W>;
    __shared__ W s[ROWS_D][256 + 8];
    // the sums between digits and both parts' words around sigma wait in shared memory: held in registers they cost the kernel
    // 128 of them, two and a half times as many as a row pass has
    __shared__ Wd sums[ONE ? 1 : ROWS_D][2][ONE ? 1 : 256];
    __shared__ W ys[ROWS_D][2][256 + 8];
    __shared__ int at[4];
    pdl_trigger();
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5, R = blockIdx.x * ROWS_D + wp;
    const bool isq = (int)t < A.nq, istop = tops > 0 && isq && (int)t >= tops - 1;
    const int dt = isq ? A.digit_of[t] : -1, m = A.c0_mode & 3;
    const size_t row = (size_t)t * N, own = R * 256 + 8 * lane, koff = ks::key_row((int)t, A.nq, sh) + own;
    const uint32_t k = A.autok[0];
    const W *const fw = (const W*)F.fw + row, *const fws = (const W*)F.fws + row;
    W* const tb = s[wp];
    auto pad = [](uint32_t e) { return e + (e >> 5); };
    // x times the words of digit d's key for part h
    auto times = [&](const W (&x)[8], int d, int h, auto put) {
        const W* const key = (const W*)(h ? A.ka[0] : A.kb[0]) + koff + d * A.key_digit_stride;
        const V4<W> v0 = ldg4<W>(key), v1 = ldg4<W>(key + 4);
#pragma unroll
        for (int u = 0; u < 8; ++u) put(u, (Wd)x[u] * (u < 4 ? v0.v[u & 3] : v1.v[u & 3]));
    };
    if ((inv & 2) && lane < 2 * (ONE ? 1 : A.ndig)) prefetch_l2_run((const W*)(lane & 1 ? A.ka[0] : A.kb[0]) + koff - 8 * lane + (lane >> 1) * A.key_digit_stride, 1024);
    W x[8];
    pdl_wait();
    for (int d = 0; d < (ONE ? 1 : A.ndig); ++d) {
        if (d == dt) {
            const W* const c = (const W*)A.c1 + row + own;
            const V4<W> v0 = load4<W>(c), v1 = load4<W>(c + 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) x[u] = v0.v[u], x[4 + u] = v1.v[u];
        } else {
            const W* const c = (const W*)A.modup + d * A.mu_digit_stride + row;
            if constexpr (TILE) {
                if (!ONE) __syncthreads();  // the last digit's rows are free
                rows4(s, c + (size_t)blockIdx.x * ROWS_D * 256);
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 8; ++j) x[j] = tb[pad(lane + 32 * j)];
                __syncwarp();
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) x[j] = *boff(c, (R * 256 + lane + 32 * j) << 2);
            }
            fwd_row<L>(x, tb, fw, fws, R, lane, p);
            if (!ONE) __syncwarp();  // tb is free for the next digit
        }
        if constexpr (!ONE) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                Wd* const sum = sums[wp][h];
                times(x, d, h, [&](int u, Wd z) { sum[lane + 32 * u] = d ? sum[lane + 32 * u] + z : z; });
            }
        }
    }
    // sigma_k: the row's run of 256 slots R goes to the run Ro, slot by slot within the warp
    auto to = [&](int u) { return k == 1 ? (uint32_t)own + u : automorph_slot(k, (uint32_t)own + u); };
    const uint32_t Ro = to(0) >> 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        W y[8];
        if constexpr (ONE) times(x, 0, h, [&](int u, Wd z) { y[u] = MM::reduce(z, q); });
        else {
#pragma unroll
            for (int u = 0; u < 8; ++u) y[u] = MM::reduce(sums[wp][h][lane + 32 * u], q);
        }
        if (istop || (h == 0 && (m == 2 || (m == 1 && isq)))) {
            const W* const c = (const W*)A.c0 + (h ? (const W*)A.out1 - (const W*)A.out0 : 0) + row + own;
            const V4<W> v0 = load4<W>(c), v1 = load4<W>(c + 4);
            const bool pc = istop || m == 1;
            const W f = pc ? ((const W*)A.pmod)[t] : (W)0, fs = pc ? ((const W*)A.pmods)[t] : (W)0;
            W kv = istop && h == 0 && kt ? kt[t - (tops - 1)] : (W)0;
            if (kv >= p) kv -= p;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const W v = u < 4 ? v0.v[u & 3] : v1.v[u & 3];
                y[u] = add<W>(add<W>(y[u], pc ? mul_shoup<W>(v, f, fs, p) : v, p), kv, p);
            }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) ys[wp][h][pad(to(u) & 255)] = y[u];
    }
    __syncwarp();
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        W* const out = (W*)(h ? A.out1 : A.out0) + row + Ro * 256;
        if (h) __syncwarp();  // tb is free for the other part
#pragma unroll
        for (int u = 0; u < 8; ++u) x[u] = ys[wp][h][pad(8 * lane + u)];
        if (A.c0_mode & KS_ACC) {
            const V4<W> v0 = load4<W>(out + 8 * lane), v1 = load4<W>(out + 8 * lane + 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) x[u] = add<W>(x[u], v0.v[u], p), x[4 + u] = add<W>(x[4 + u], v1.v[u], p);
        }
        if ((inv & 1) && (!isq || istop)) {
            // (a barrier inside: every lane has read its part of the run at `out` before any writes)
            if constexpr (TILE) __syncthreads();  // ... of the block's rows; and the rows gathered below are out
            inv_row<1>(x, tb, (const W*)F.iw + row, (const W*)F.iws + row, Ro, lane, p);
            if constexpr (TILE) {
                // sigma_k maps a run of 1024 slots onto another as well: the block's rows leave as four rows of a block
                __syncwarp();
#pragma unroll
                for (int j = 0; j < 8; ++j) tb[pad(lane + 32 * j)] = x[j];
                if (lane == 0) at[Ro & 3] = (int)wp;
                __syncthreads();
                wrows4(s, at, (W*)(h ? A.out1 : A.out0) + row + (Ro & ~3u) * 256);
                continue;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) *boff(out, (lane + 32 * j) << 2) = x[j];
        } else {
            store4<W>(out + 8 * lane, x[0], x[1], x[2], x[3]);
            store4<W>(out + 8 * lane + 4, x[4], x[5], x[6], x[7]);
        }
    }
}

// The same launch with its reads by bulk copies (PC_TUNE_KS_MID_BULK; sm_90 on). Its bytes in flight bound ks_mid (measured on
// sm_100: 2.3 TB/s at every size): a warp waits for its digit, computes, waits for its key, never more than 1 KB under way. Here
// a block asks for all of its digits, key runs and c0 at once, 24 KB with two digits, and computes as they land; the keys do not
// wait for the launch before. The digits' words of the lower digits stay in shared memory, the sums in registers.
struct BulkMem {
    enum { HEAD = 96 };  // mbarriers: the keys, c0, a digit each
    static __host__ __device__ constexpr int bytes(int nd, int c0) { return HEAD + 4096 * (2 * nd + nd + (nd - 1) + c0); }
};
template <class MM, int L, int OCC, bool TILE>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ks_mid_bulk(NttArgs F, KsArgs A, int sh, int inv, int tops, const W* kt) {
    using Wd = WideOf<W>;
    __shared__ W s[ROWS_D][256 + 8];
    __shared__ int at[4];
#ifndef PC_HOST_EMU
    extern __shared__ __align__(16) char run_smem[];
#endif
    pdl_trigger();
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5, R = blockIdx.x * ROWS_D + wp;
    const bool isq = (int)t < A.nq, istop = tops > 0 && isq && (int)t >= tops - 1;
    const int dt = isq ? A.digit_of[t] : -1, m = A.c0_mode & 3, nd = A.ndig;
    const size_t row = (size_t)t * N, own = R * 256 + 8 * lane, grp = row + (size_t)blockIdx.x * 1024;
    const uint32_t k = A.autok[0];
    const W *const fw = (const W*)F.fw + row, *const fws = (const W*)F.fws + row;
    W* const tb = s[wp];
    auto pad = [](uint32_t e) { return e + (e >> 5); };
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(run_smem);
    const W* const keys = (const W*)(run_smem + BulkMem::HEAD);  // [digit][part][4][256]
    const W* const raw = keys + 2048 * nd;                       // [digit][1024] as they lie in memory
    W* const res = (W*)raw + 1024 * nd;                          // [digit][4][lane + 32 u]
    const W* const cz = res + 1024 * (nd - 1);                   // [part][4][256]
    const bool want0 = istop || m == 2 || (m == 1 && isq);
    auto off = [&](const W* a) { return sb + (uint32_t)((const char*)a - run_smem); };
    if (threadIdx.x == 0) {
#pragma unroll 1
        for (int i = 0; i < nd + 2; ++i) bulk::mb_init(sb + 8 * i);
        bulk::mb_expect(sb, 8192 * nd);
        const size_t kr = ks::key_row((int)t, A.nq, sh) + (size_t)blockIdx.x * 1024;
#pragma unroll 1
        for (int d = 0; d < nd; ++d) {
            bulk::bulk_n(off(keys + 2048 * d), (const W*)A.kb[0] + kr + d * A.key_digit_stride, 4096, sb);
            bulk::bulk_n(off(keys + 2048 * d + 1024), (const W*)A.ka[0] + kr + d * A.key_digit_stride, 4096, sb);
        }
    }
    __syncthreads();  // the barriers stand
    pdl_wait();
    if (threadIdx.x == 0) {
#pragma unroll 1
        for (int d = 0; d < nd; ++d) {
            bulk::mb_expect(sb + 16 + 8 * d, 4096);
            bulk::bulk_n(off(raw + 1024 * d), d == dt ? (const W*)A.c1 + grp : (const W*)A.modup + d * A.mu_digit_stride + grp, 4096, sb + 16 + 8 * d);
        }
        if (want0) {
            bulk::mb_expect(sb + 8, istop ? 8192 : 4096);
            bulk::bulk_n(off(cz), (const W*)A.c0 + grp, 4096, sb + 8);
            if (istop) bulk::bulk_n(off(cz + 1024), (const W*)A.c0 + ((const W*)A.out1 - (const W*)A.out0) + grp, 4096, sb + 8);
        }
    }
    W x[8];
#pragma unroll 1
    for (int d = 0; d < nd; ++d) {
        const W* const c = raw + 1024 * d;
        bulk::mb_wait(sb + 16 + 8 * d, 0);
        if (d == dt) {
            const V4<W> v0 = load4<W>(c + 256 * wp + 8 * lane), v1 = load4<W>(c + 256 * wp + 8 * lane + 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) x[u] = v0.v[u], x[4 + u] = v1.v[u];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = TILE ? c[4 * (lane + 32 * j) + wp] : c[256 * wp + lane + 32 * j];
            if (d) __syncwarp();  // tb is free of the digit before
            fwd_row<L>(x, tb, fw, fws, R, lane, p);
        }
        if (d + 1 < nd) {
#pragma unroll
            for (int u = 0; u < 8; ++u) res[1024 * d + 256 * wp + lane + 32 * u] = x[u];
        }
    }
    __syncwarp();
    Wd sum[2][8];
    bulk::mb_wait(sb, 0);
#pragma unroll 1
    for (int e = 0; e < nd; ++e) {  // the last digit first: it is in registers
        const int d = nd - 1 - e;
        if (e) {
#pragma unroll
            for (int u = 0; u < 8; ++u) x[u] = res[1024 * d + 256 * wp + lane + 32 * u];
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const W* const key = keys + 2048 * d + 1024 * h + 256 * wp + 8 * lane;
            const V4<W> v0 = load4<W>(key), v1 = load4<W>(key + 4);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const Wd z = (Wd)x[u] * (u < 4 ? v0.v[u & 3] : v1.v[u & 3]);
                sum[h][u] = e ? sum[h][u] + z : z;
            }
        }
    }
    __syncthreads();  // the keys and digits are read: both parts' words around sigma take their place
    W(*const ys)[2][256 + 8] = (W(*)[2][256 + 8])(run_smem + BulkMem::HEAD);
    if (want0) bulk::mb_wait(sb + 8, 0);
    // sigma_k: the row's run of 256 slots R goes to the run Ro, slot by slot within the warp
    auto to = [&](int u) { return k == 1 ? (uint32_t)own + u : automorph_slot(k, (uint32_t)own + u); };
    const uint32_t Ro = to(0) >> 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        W y[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) y[u] = MM::reduce(sum[h][u], q);
        if (istop || (h == 0 && (m == 2 || (m == 1 && isq)))) {
            const W* const c = cz + 1024 * h + 256 * wp + 8 * lane;
            const V4<W> v0 = load4<W>(c), v1 = load4<W>(c + 4);
            const bool pc = istop || m == 1;
            const W f = pc ? ((const W*)A.pmod)[t] : (W)0, fs = pc ? ((const W*)A.pmods)[t] : (W)0;
            W kv = istop && h == 0 && kt ? kt[t - (tops - 1)] : (W)0;
            if (kv >= p) kv -= p;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const W v = u < 4 ? v0.v[u & 3] : v1.v[u & 3];
                y[u] = add<W>(add<W>(y[u], pc ? mul_shoup<W>(v, f, fs, p) : v, p), kv, p);
            }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) ys[wp][h][pad(to(u) & 255)] = y[u];
    }
    __syncwarp();
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        W* const out = (W*)(h ? A.out1 : A.out0) + row + Ro * 256;
        if (h) __syncwarp();  // tb is free for the other part
#pragma unroll
        for (int u = 0; u < 8; ++u) x[u] = ys[wp][h][pad(8 * lane + u)];
        if (A.c0_mode & KS_ACC) {
            const V4<W> v0 = load4<W>(out + 8 * lane), v1 = load4<W>(out + 8 * lane + 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) x[u] = add<W>(x[u], v0.v[u], p), x[4 + u] = add<W>(x[4 + u], v1.v[u], p);
        }
        if ((inv & 1) && (!isq || istop)) {
            // (a barrier inside: every lane has read its part of the run at `out` before any writes)
            if constexpr (TILE) __syncthreads();  // ... of the block's rows; and the rows gathered below are out
            inv_row<1>(x, tb, (const W*)F.iw + row, (const W*)F.iws + row, Ro, lane, p);
            if constexpr (TILE) {
                // sigma_k maps a run of 1024 slots onto another as well: the block's rows leave as four rows of a block
                __syncwarp();
#pragma unroll
                for (int j = 0; j < 8; ++j) tb[pad(lane + 32 * j)] = x[j];
                if (lane == 0) at[Ro & 3] = (int)wp;
                __syncthreads();
                wrows4(s, at, (W*)(h ? A.out1 : A.out0) + row + (Ro & ~3u) * 256);
                continue;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) *boff(out, (lane + 32 * j) << 2) = x[j];
        } else {
            store4<W>(out + 8 * lane, x[0], x[1], x[2], x[3]);
            store4<W>(out + 8 * lane + 4, x[4], x[5], x[6], x[7]);
        }
    }
}

inline bool mid_ok(const KsStepsArgs& a) {
    const KsArgs& k = a.ks.ks;
    const KeyTab& t = a.ks.key;
    return a.c.fwd.lazy >= 1 && k.K == 1 && k.R == 1 && k.ndig >= 1 && k.ndig <= DIG_MAX && !(k.c0_mode & KS_SUM) && t.bits == 0 && t.nregen == KEY_STORED && k.kb && k.ka;
}
#ifndef PC_HOST_EMU
// a dependent launch with shared memory of `bytes` and the card's largest split of it (as PC_TUNE_SPREAD's launches ask: a launch
// with another split could not start beside this one's end)
template <class... P, class... X>
void launch_split(void (*k)(P...), dim3 g, int threads, size_t bytes, cudaStream_t s, X... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g, cfg.blockDim = dim3(threads), cfg.dynamicSmemBytes = bytes, cfg.stream = s;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = 1;
    if (tune().carveout <= 0) {
        at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
        at[1].val.sharedMemCarveout = 100;
        cfg.numAttrs = 2;
    }
    cudaLaunchKernelEx(&cfg, k, a...);
}
template <class MM, int L, bool TILE>
bool go_bulk(const KsStepsArgs& a, int sh, int inv, cudaStream_t s) {
    void (*const k)(NttArgs, KsArgs, int, int, int, const W*) = &ks_mid_bulk<MM, L, 6, TILE>;
    // the limit is on the block's shared memory in all: s[][] and at[] of the kernel come off it (asked for in full the call fails)
    static const int most = (int)slab::card().most - 8192;
    static const bool ok = most > 0 && cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, most) == cudaSuccess;
    const KsArgs& g = a.ks.ks;
    const int bytes = BulkMem::bytes(g.ndig, a.tops > 0 ? 2 : (g.c0_mode & 3) ? 1 : 0);
    if (!ok || card_arch() < 90 || bytes > most) return false;
    launch_split(k, dim3(256 / ROWS_D, g.nrows), 32 * ROWS_D, bytes, s, a.c.fwd, g, sh, inv & 1, a.tops, (const W*)a.md.ex);
    return true;
}
template <class MM, int L, int OCC, bool TILE>
void go(const KsStepsArgs& a, int sh, int inv, cudaStream_t s) {
    launch_pdl_t(a.ks.ks.ndig == 1 ? &ks_mid<MM, L, true, OCC, TILE> : &ks_mid<MM, L, false, OCC, TILE>, dim3(256 / ROWS_D, a.ks.ks.nrows), 32 * ROWS_D, s, a.c.fwd, a.ks.ks, sh, inv, a.tops, (const W*)a.md.ex);
}
// FIRST, SLAB, LAST around ks_cols.cuh (KS_STEP_COL; TILE: its row order on both sides, with row kernels to match)
struct Col {
    int th;  // threads a block; 0: not taken
    size_t bytes;
};
inline Col col_plan(const ConvNttArgs& c) {
    const int ns = c.ns ? c.ns : c.rs.ndrop, nt = c.ns ? c.nt : c.rs.nrows;  // ns = 0: the largest of the jobs' shapes
    const slab::Card k = slab::card();
    if (c.kind != slab::KIND_CONV || c.njobs < 1 || ns < 1 || ns > kscol::SRC_MAX || nt < 1 || k.sms <= 0) return {0, 0};
    if (c.fwd.lazy < 1 || c.inv.lazy < 1 || c.fwd.soff || c.fwd.nrows > ntt_chunk(c.fwd.chunk, c.fwd.nrows)) return {0, 0};
    const size_t b = kscol::mem_at(nullptr, ns, nt, nullptr) + 1024;  // (what bconv.cuh keeps there itself)
    const int blocks = 128 * c.njobs;
    if (blocks > 2 * k.sms) return {0, 0};  // more than a wave: the separate launches fill the card
    if (blocks > k.sms && 2 * b <= (size_t)k.most) return {256, b};  // two a SM, else one of all its registers
    return b <= (size_t)k.most ? Col{512, b} : Col{0, 0};
}
template <class MM, int L, int TH, bool TILE>
bool go_col(const ConvNttArgs& c, const KsArgs& key, int sh, size_t bytes, cudaStream_t s, bool dry) {
    void (*const k)(ConvNttArgs, KsArgs, int) = &kscol::ks_cols<MM, L, TH, TILE>;
    static const bool ok = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, slab::card().most) == cudaSuccess;
    if (!ok || dry) return ok;
    launch_split(k, dim3(128, c.njobs), TH, bytes, s, c, key, sh);
    return true;
}
template <class MM, int L, bool TILE>
bool go_col(const ConvNttArgs& c, const KsArgs& key, int sh, const Col& p, cudaStream_t s, bool dry) {
    return p.th == 256 ? go_col<MM, L, 256, TILE>(c, key, sh, p.bytes, s, dry) : go_col<MM, L, 512, TILE>(c, key, sh, p.bytes, s, dry);
}
template <class MM>
int col_steps(const ConvNttArgs& c, KsArgs key, int sh, int which, cudaStream_t s) {
    if (!(which & KS_STEP_FIRST)) key.nrows = 0;  // a ModDown: no key product after it
    const bool tile = (which & KS_STEP_TILE) != 0, l2 = c.fwd.lazy >= 2;
    const NttArgs& T = c.fwd;
    if (T.erows > 0 || T.epi < 0 || T.epi > 5 || T.epi == 4) return -1;
    if (T.epi == 5 ? !epi_lin_ok(T) : T.epi && (!T.eout || !T.ex || !T.es || !T.ess)) return -1;
    auto slab = [&](bool dry) {
        const Col p = col_plan(c);
        if (!p.th) return false;
        if (l2) return tile ? go_col<MM, 2, true>(c, key, sh, p, s, dry) : go_col<MM, 2, false>(c, key, sh, p, s, dry);
        return tile ? go_col<MM, 1, true>(c, key, sh, p, s, dry) : go_col<MM, 1, false>(c, key, sh, p, s, dry);
    };
    if (!slab(true)) return cudaGetLastError(), -2;
    if (which & KS_STEP_ASK) return 0;
    if (which & KS_STEP_FIRST) {
        NttArgs b = c.inv;
        b.snum = b.soff ? max(b.snum, 1) : 1;
        if (tile) launch_split(&inv_rows_tile<8>, dim3(256 / ROWS_D, b.nrows), 32 * ROWS_D, 0, s, b);
        else slab::rows_inv(c.inv, s);
    }
    if (which & KS_STEP_SLAB) slab(false);
    if (which & KS_STEP_LAST) {
        NttArgs b = T;
        b.snum = 1, b.xnum = max(T.xnum, 1), b.chunk = trig();
        const dim3 g(256 / ROWS_D, b.nrows);
        if (tile) {
            auto* const k = T.epi == 5 ? (l2 ? &fwd_rows_tile<2, true, 8> : &fwd_rows_tile<1, true, 8>) : (l2 ? &fwd_rows_tile<2, false, 8> : &fwd_rows_tile<1, false, 8>);
            launch_split(k, g, 32 * ROWS_D, 0, s, b);
        } else if (T.epi == 5) l2 ? fwd_rows_lin<2>(b, b.nrows, s) : fwd_rows_lin<1>(b, b.nrows, s);
        else slab::rows_fwd(T, s);
    }
    return (int)cudaGetLastError();
}
template <class V, class MM>
int launch(const KsStepsArgs* a, cudaStream_t s) {
    if constexpr (sizeof(V) != 4) return -2;
    else {
        const ConvNttArgs& c = a->c;
        const int sh = a->ks.key.q_top < 0 ? 0 : a->ks.ks.nq - 1 - a->ks.key.q_top;
        if (!tune().ks_steps && !tune().ks_mid) return -2;
        if (a->steps & (KS_STEP_COLS | KS_STEP_ICOLS)) {
            if (a->steps != KS_STEP_COLS && a->steps != KS_STEP_ICOLS) return -1;
            const bool inverse = a->steps == KS_STEP_ICOLS;
            const NttArgs& T = inverse ? c.inv : c.fwd;
            return T.lazy < 1 ? -2 : ntt::cols_only(T, inverse, s);
        }
        if (a->steps & KS_STEP_MIDDLE) {
            if (a->steps & ~(KS_STEP_MIDDLE | KS_STEP_MD | KS_STEP_ASK | KS_STEP_TILE)) return -1;
            if (!mid_ok(*a)) return -2;
            if (a->steps & KS_STEP_ASK) return 0;
            const KsArgs& k = a->ks.ks;
            const int inv = ((a->steps & KS_STEP_MD) != 0) | (tune().ks_kpf & 1) << 1;
            if (a->tops > 0 && (k.c0_mode || !k.c0)) return -1;
            const bool wide = tune().ks_mid_occ == 6, tile = (a->steps & KS_STEP_TILE) != 0;
            if (!tile && launch_mid_t<MM>(*a, sh, inv, s)) return (int)cudaGetLastError();
            if (tune().ks_mid_bulk) {
                const bool done = c.fwd.lazy >= 2 ? (tile ? go_bulk<MM, 2, true>(*a, sh, inv, s) : go_bulk<MM, 2, false>(*a, sh, inv, s))
                                                  : (tile ? go_bulk<MM, 1, true>(*a, sh, inv, s) : go_bulk<MM, 1, false>(*a, sh, inv, s));
                if (done) return (int)cudaGetLastError();
            }
            if (a->steps & KS_STEP_TILE) c.fwd.lazy >= 2 ? go<MM, 2, 6, true>(*a, sh, inv, s) : go<MM, 1, 6, true>(*a, sh, inv, s);
            else if (c.fwd.lazy >= 2) wide ? go<MM, 2, 6, false>(*a, sh, inv, s) : go<MM, 2, 8, false>(*a, sh, inv, s);
            else wide ? go<MM, 1, 6, false>(*a, sh, inv, s) : go<MM, 1, 8, false>(*a, sh, inv, s);
            return (int)cudaGetLastError();
        }
        KsArgs key = a->ks.ks;
        if (!(tune().ks_kpf & 2)) key.nrows = 0;
        if (a->steps & KS_STEP_COL) return a->steps & (KS_STEP_MD | KS_STEP_MIDDLE) ? -1 : col_steps<MM>(c, key, sh, a->steps, s);
        return tune().ks_steps ? slab::steps<MM>(c, a->steps, s) : -2;
    }
}
#endif
}  // namespace ksmid
}  // namespace pc
