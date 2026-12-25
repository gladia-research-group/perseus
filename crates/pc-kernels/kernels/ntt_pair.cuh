// Row passes of a chunk whose second half of rows has the primes of its first half, in order (the two polynomials of a
// ciphertext: NttArgs.lazy | NTT_HALVES): a thread takes its 8 words of row y and of row y + half together
// (PC_TUNE_NTT_PAIR; 0 = off). Same butterflies and words as ntt_fwd_rows_d / ntt_inv_rows_d.
//
// Why: on the B200 the row passes are bound by instructions issued, and about half of a pass's are not butterflies but
// addresses, twiddle loads and set-up, the same for both rows. One thread computes and loads them once. (The step is
// Celeritas', arXiv 2612.06132, 5.1.) On the RTX PRO 6000 memory is the limit and more registers a thread cost blocks: off.
#pragma once

namespace pc {
namespace ntt {
template <int L, bool TRIG, int OCC = 8>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ntt_fwd_rows_p(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[ROWS_D][2][256 + 8];
    if constexpr (TRIG) pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R = blockIdx.x * ROWS_D + wp;
    const int pid = T.rprime[row];
    const size_t at[2] = {(size_t)T.roff[row] * N + R * 256, (size_t)T.roff[row + gridDim.y] * N + R * 256};
    W* const a[2] = {(W*)T.base + at[0], (W*)T.base + at[1]};
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    W x[2][8];
    pdl_wait();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) x[h][j] = *boff(a[h], (lane + 32 * j) << 2);
    auto ct = [&](int i, int j, W tw, W tws, int S) {
#pragma unroll
        for (int h = 0; h < 2; ++h) ct_lz<W, L>(x[h][i], x[h][j], tw, tws, p, p2, p8, S);
    };
    {  // t = 128
        const uint2 t = tw2(w, ws, 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) ct(j, j + 4, t.x, t.y, 9);
    }
    {  // t = 64
        const uint4 t = tw4(w, ws, 512 + 2 * R);
        ct(0, 2, t.x, t.y, 10), ct(1, 3, t.x, t.y, 10), ct(4, 6, t.z, t.w, 10), ct(5, 7, t.z, t.w, 10);
    }
    {  // t = 32
        const uint4 t0 = tw4(w, ws, 1024 + 4 * R), t1 = tw4(w, ws, 1026 + 4 * R);
        ct(0, 1, t0.x, t0.y, 11), ct(2, 3, t0.z, t0.w, 11), ct(4, 5, t1.x, t1.y, 11), ct(6, 7, t1.z, t1.w, 11);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t e = lane + 32 * j + ((lane + 32 * j) >> 5);
        s[wp][0][e] = x[0][j], s[wp][1][e] = x[1][j];
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint32_t e = 8 * lane + u + ((8 * lane + u) >> 5);
        x[0][u] = s[wp][0][e], x[1][u] = s[wp][1][e];
    }
    {  // t = 16
        const uint2 t = tw2(w, ws, 2048 + 8 * R + (lane >> 2));
#pragma unroll
        for (int h = 0; h < 2; ++h) ct_pair<W, L>(x[h], 2, (lane & 2) == 0, t.x, t.y, p, p2, p8, 12);
    }
    {  // t = 8
        const uint2 t = tw2(w, ws, 4096 + 16 * R + (lane >> 1));
#pragma unroll
        for (int h = 0; h < 2; ++h) ct_pair<W, L>(x[h], 1, (lane & 1) == 0, t.x, t.y, p, p2, p8, 13);
    }
    auto ct_uv = [&](int i, int j, uint2 u, W v, W vs, int S) {
#pragma unroll
        for (int h = 0; h < 2; ++h) ct_t<W, L>(x[h][i], x[h][j], mul_uv<W, L>(x[h][j], u.x, u.y, v, vs, p), p, p2, p8, S);
    };
    {  // t = 4: U V
        const uint2 u = tw2(w, ws, 8192 + 32 * R), v = tw2(w, ws, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) ct_uv(k, k + 4, u, v.x, v.y, 14);
    }
    {  // t = 2
        const uint2 u = tw2(w, ws, 16384 + 64 * R);
        const uint4 v = tw4(w, ws, 2 * lane);
        ct_uv(0, 2, u, v.x, v.y, 15), ct_uv(1, 3, u, v.x, v.y, 15), ct_uv(4, 6, u, v.z, v.w, 15), ct_uv(5, 7, u, v.z, v.w, 15);
    }
    {  // t = 1
        const uint2 u = tw2(w, ws, 32768 + 128 * R);
        const uint4 va = tw4(w, ws, 4 * lane), vb = tw4(w, ws, 4 * lane + 2);
        ct_uv(0, 1, u, va.x, va.y, 16), ct_uv(2, 3, u, va.z, va.w, 16), ct_uv(4, 5, u, vb.x, vb.y, 16), ct_uv(6, 7, u, vb.z, vb.w, 16);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int u = 0; u < 8; ++u) x[h][u] = canon_sub<L>(x[h][u], p, p2, p4, p8);
    if (T.epi) {
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const size_t r = at[h] + 8 * lane;
            W* const eo = epi_out<W>(T, row + h * (int)gridDim.y);
            epi4<W>(T, eo, r, x[h], sc, scs, p);
            epi4<W>(T, eo, r + 4, x[h] + 4, sc, scs, p);
        }
        return;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        store4<W>(boff(a[h], (8 * lane) << 2), x[h][0], x[h][1], x[h][2], x[h][3]);
        store4<W>(boff(a[h], (8 * lane + 4) << 2), x[h][4], x[h][5], x[h][6], x[h][7]);
    }
}

template <int L, bool DEP, int OCC = 8>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ntt_inv_rows_p(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[ROWS_D][2][256 + 8];
    pdl_trigger();
    const int row = blockIdx.y, row1 = row + gridDim.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R = blockIdx.x * ROWS_D + wp;
    W* const a[2] = {(W*)T.base + (size_t)T.roff[row] * N + R * 256, (W*)T.base + (size_t)T.roff[row1] * N + R * 256};
    const W* const in[2] = {T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + R * 256 : a[0], T.soff ? (const W*)T.src + (size_t)T.soff[row1] * N + R * 256 : a[1]};
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    W x[2][8];
    pdl_wait();  // whatever DEP: PC_TUNE_DEP & 2 launches either instance dependent (inv_rows_pass); a no-op in a plain launch
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const V4<W> v0 = load4_sum<W>(in[h] + 8 * lane, T.snum, T.sstride, p), v1 = load4_sum<W>(in[h] + 8 * lane + 4, T.snum, T.sstride, p);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[h][u] = v0.v[u];
            x[h][4 + u] = v1.v[u];
        }
    }
    auto gs_uv = [&](int i, int j, uint2 u, W v, W vs) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const W x0 = x[h][i], x1 = x[h][j];
            x[h][i] = gs_sum<W, L>(x0, x1, p, p2);
            x[h][j] = mul_uv<W, L>(gs_dif<W, L>(x0, x1, p, p2), u.x, u.y, v, vs, p);
        }
    };
    auto gs = [&](int i, int j, W tw, W tws) {
#pragma unroll
        for (int h = 0; h < 2; ++h) gs_lz<W, L>(x[h][i], x[h][j], tw, tws, p, p2);
    };
    {  // t = 1
        const uint2 u = tw2(w, ws, 32768 + 128 * R);
        const uint4 va = tw4(w, ws, 4 * lane), vb = tw4(w, ws, 4 * lane + 2);
        gs_uv(0, 1, u, va.x, va.y), gs_uv(2, 3, u, va.z, va.w), gs_uv(4, 5, u, vb.x, vb.y), gs_uv(6, 7, u, vb.z, vb.w);
    }
    {  // t = 2
        const uint2 u = tw2(w, ws, 16384 + 64 * R);
        const uint4 v = tw4(w, ws, 2 * lane);
        gs_uv(0, 2, u, v.x, v.y), gs_uv(1, 3, u, v.x, v.y), gs_uv(4, 6, u, v.z, v.w), gs_uv(5, 7, u, v.z, v.w);
    }
    {  // t = 4
        const uint2 u = tw2(w, ws, 8192 + 32 * R), v = tw2(w, ws, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) gs_uv(k, k + 4, u, v.x, v.y);
    }
    {  // t = 8
        const uint2 t = tw2(w, ws, 4096 + 16 * R + (lane >> 1));
#pragma unroll
        for (int h = 0; h < 2; ++h) gs_pair<W, L>(x[h], 1, (lane & 1) == 0, t.x, t.y, p, p2);
    }
    {  // t = 16
        const uint2 t = tw2(w, ws, 2048 + 8 * R + (lane >> 2));
#pragma unroll
        for (int h = 0; h < 2; ++h) gs_pair<W, L>(x[h], 2, (lane & 2) == 0, t.x, t.y, p, p2);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint32_t e = 8 * lane + u + ((8 * lane + u) >> 5);
        s[wp][0][e] = x[0][u], s[wp][1][e] = x[1][u];
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t e = lane + 32 * j + ((lane + 32 * j) >> 5);
        x[0][j] = s[wp][0][e], x[1][j] = s[wp][1][e];
    }
    {  // t = 32
        const uint4 t0 = tw4(w, ws, 1024 + 4 * R), t1 = tw4(w, ws, 1026 + 4 * R);
        gs(0, 1, t0.x, t0.y), gs(2, 3, t0.z, t0.w), gs(4, 5, t1.x, t1.y), gs(6, 7, t1.z, t1.w);
    }
    {  // t = 64
        const uint4 t = tw4(w, ws, 512 + 2 * R);
        gs(0, 2, t.x, t.y), gs(1, 3, t.x, t.y), gs(4, 6, t.z, t.w), gs(5, 7, t.z, t.w);
    }
    {  // t = 128
        const uint2 t = tw2(w, ws, 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) gs(j, j + 4, t.x, t.y);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) *boff(a[h], (lane + 32 * j) << 2) = x[h][j];
}

// ---------------------------------------------------------------- launch
template <int L, bool INV>
bool launch_pair(const NttArgs& b, int m, cudaStream_t s) {
    const int on = tune().ntt_pair, more = tune().pdl_more;
    if (!(on == 1 || on == (INV ? 3 : 2)) || !(b.lazy & NTT_HALVES) || (m & 1)) return false;
    const dim3 g(256 / ROWS_D, m / 2);
    if constexpr (INV) {
        if (more & 1) launch_pdl_t(ntt_inv_rows_p<L, true>, g, 32 * ROWS_D, s, b);
        else ntt_inv_rows_p<L, false><<<g, 32 * ROWS_D, 0, s>>>(b);
    } else {
        if (more & 2) launch_pdl_t(ntt_fwd_rows_p<L, true>, g, 32 * ROWS_D, s, b);
        else launch_pdl_t(ntt_fwd_rows_p<L, false>, g, 32 * ROWS_D, s, b);
    }
    return true;
}
}  // namespace ntt
}  // namespace pc
