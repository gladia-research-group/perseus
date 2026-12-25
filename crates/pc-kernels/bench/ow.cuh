// One-wave ablation ("ow", kbench): the B200 token's four transform passes at 8-48 rows (ntt_fwd_cols_d, ntt_fwd_rows_d,
// ntt_inv_rows_d, ntt_inv_cols_d at lazy 2), each copied with a cut after step STEP, in the passes' own order:
//   forward columns:  0 launch and dependent wait, 1 + row list and prime constants, 2 + twiddles staged in shared memory,
//                     3 + words, 4 + stages 1-4, 5 + transpose, 6 + stages 5-8, 7 + stores (the pass)
//   forward rows:     0, 1 as above, 2 + words, 3 + stage 9, 4 + stages 10-11, 5 + transpose, 6 + stages 12-13, 7 + stages
//                     14-16, 8 + canonical words and stores (the pass)
//   inverse rows:     0, 1, 2 + words, 3 + stages 16-14, 4 + stages 13-12, 5 + transpose, 6 + stages 11-9, 7 + stores
//   inverse columns:  0, 1, 2 + twiddles staged and the last stage's folded twiddle, 3 + words, 4 + stages 8-5, 5 + transpose,
//                     6 + stages 4-1 with N^-1, 7 + stores
// Values a cut leaves are folded into one word stored where it cannot be (never), so that nothing is dropped. ARG: the row
// list and the primes come in by value (OwRows, the kernel's argument) instead of three dependent loads. TW0: twiddles not
// loaded (constants: words wrong; the arithmetic and the data stay). RB: rows (warps) a block of the row passes (the library's
// 4; blocks a multiprocessor 40 / RB, as its 10). Same words as the library at the last step (checked).
#pragma once
namespace pc {
namespace ow {
using W = uint32_t;

struct OwRows {  // up to 64 rows: word offset / N, prime id, prime
    uint32_t roff[64], pid[64], p[64];
};
__device__ __forceinline__ void sink(W* d, W v) {
    if (v == 0x9E3779B9u) *d = v;
}
template <int n>
__device__ __forceinline__ W fold(const W (&x)[n]) {
    W v = 0;
#pragma unroll
    for (int i = 0; i < n; ++i) v ^= x[i] + (W)i;
    return v;
}
// a twiddle pair that is no load (TW0)
__device__ __forceinline__ uint2 tw2c(uint32_t i, W p) { return make_uint2((i * 2654435761u) % p, i * 40503u); }
__device__ __forceinline__ uint4 tw4c(uint32_t i, W p) {
    const uint2 a = tw2c(i, p), b = tw2c(i + 1, p);
    return make_uint4(a.x, a.y, b.x, b.y);
}

template <int STEP, bool ARG = false, bool TW0 = false>
__global__ void __launch_bounds__(256) fcols(NttArgs T, OwRows A) {
    constexpr int L = 2;
    __shared__ W s[256 * 16];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x % 16, q = threadIdx.x / 16;
    W* const sk = (W*)T.base;
    if constexpr (STEP == 0) {
        pdl_wait();
        return sink(sk, c);
    }
    const int pid = ARG ? (int)A.pid[row] : T.rprime[row];
    if constexpr (STEP >= 2)
        st[threadIdx.x] = TW0 ? tw2c(threadIdx.x, 998244353u) : ntt::tw2((const W*)T.fw + (size_t)pid * N, (const W*)T.fws + (size_t)pid * N, threadIdx.x);
    W* const a = (W*)T.base + (size_t)(ARG ? A.roff[row] : T.roff[row]) * N + blockIdx.x * 16 + c;
    const W p = ARG ? A.p[pid & 63] : (W)T.pr[pid].p;
    const W p2 = ntt::kp<W>(p, 2), p8 = ntt::kp<W>(p, 8);
    W x[16];
    pdl_wait();
    if constexpr (STEP == 1) return sink(sk, p ^ (W)(uintptr_t)a);
    if constexpr (STEP == 2) {
        __syncthreads();
        return sink(sk, p ^ (W)(uintptr_t)a ^ st[threadIdx.x ^ 1].x);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *ntt::boff(a, ((q + 16 * j) * 256) << 2);
    __syncthreads();
    if constexpr (STEP == 3) return sink(sk, fold(x) ^ st[threadIdx.x ^ 1].x);
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {
        const int h = 8 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                ntt::ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, sg + 1);
            }
    }
    if constexpr (STEP == 4) return sink(sk, fold(x));
#pragma unroll
    for (int j = 0; j < 16; ++j) s[(q + 16 * j) * 16 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = s[(16 * q + u) * 16 + c];
    if constexpr (STEP == 5) return sink(sk, fold(x));
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {
        const int h = 8 >> sg, m = 16 << sg;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 4) * q + u / (2 * h)];
                ntt::ct_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2, p8, sg + 5);
            }
    }
    if constexpr (STEP == 6) return sink(sk, fold(x));
#pragma unroll
    for (int u = 0; u < 16; ++u) *ntt::boff(a, ((16 * q + u) * 256) << 2) = x[u];
}

template <int STEP, bool ARG = false, bool TW0 = false, int RB = 4>
__global__ void __launch_bounds__(32 * RB, (40 / RB > 32 ? 32 : 40 / RB)) frows(NttArgs T, OwRows A) {
    constexpr int L = 2;
    __shared__ W s[RB][256 + 8];
    const int row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R = blockIdx.x * RB + wp;
    W* const sk = (W*)T.base;
    if constexpr (STEP == 0) {
        pdl_wait();
        return sink(sk, lane);
    }
    W* const a = (W*)T.base + (size_t)(ARG ? A.roff[row] : T.roff[row]) * N + R * 256;
    const int pid = ARG ? (int)A.pid[row] : T.rprime[row];
    const W p = ARG ? A.p[pid & 63] : (W)T.pr[pid].p;
    const W p2 = ntt::kp<W>(p, 2);
    const W p4 = ntt::kp<W>(p, 4), p8 = ntt::kp<W>(p, 8);
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    auto t2 = [&](uint32_t i) { return TW0 ? tw2c(i, p) : ntt::tw2(w, ws, i); };
    auto t4 = [&](uint32_t i) { return TW0 ? tw4c(i, p) : ntt::tw4(w, ws, i); };
    W x[8];
    pdl_wait();
    if constexpr (STEP == 1) return sink(sk, p ^ (W)(uintptr_t)a);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = *ntt::boff(a, (lane + 32 * j) << 2);
    if constexpr (STEP == 2) return sink(sk, fold(x) ^ p);
    {
        const uint2 t = t2(256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) ntt::ct_lz<W, L>(x[j], x[j + 4], t.x, t.y, p, p2, p8, 9);
    }
    if constexpr (STEP == 3) return sink(sk, fold(x));
    {
        const uint4 t = t4(512 + 2 * R);
        ntt::ct_lz<W, L>(x[0], x[2], t.x, t.y, p, p2, p8, 10);
        ntt::ct_lz<W, L>(x[1], x[3], t.x, t.y, p, p2, p8, 10);
        ntt::ct_lz<W, L>(x[4], x[6], t.z, t.w, p, p2, p8, 10);
        ntt::ct_lz<W, L>(x[5], x[7], t.z, t.w, p, p2, p8, 10);
    }
    {
        const uint4 t0 = t4(1024 + 4 * R), t1 = t4(1026 + 4 * R);
        ntt::ct_lz<W, L>(x[0], x[1], t0.x, t0.y, p, p2, p8, 11);
        ntt::ct_lz<W, L>(x[2], x[3], t0.z, t0.w, p, p2, p8, 11);
        ntt::ct_lz<W, L>(x[4], x[5], t1.x, t1.y, p, p2, p8, 11);
        ntt::ct_lz<W, L>(x[6], x[7], t1.z, t1.w, p, p2, p8, 11);
    }
    if constexpr (STEP == 4) return sink(sk, fold(x));
    W* const tb = s[wp];
#pragma unroll
    for (int j = 0; j < 8; ++j) tb[lane + 32 * j + ((lane + 32 * j) >> 5)] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint32_t e = 8 * lane + u;
        x[u] = tb[e + (e >> 5)];
    }
    if constexpr (STEP == 5) return sink(sk, fold(x));
    {
        const uint2 t = t2(2048 + 8 * R + (lane >> 2));
        ntt::ct_pair<W, L>(x, 2, (lane & 2) == 0, t.x, t.y, p, p2, p8, 12);
    }
    {
        const uint2 t = t2(4096 + 16 * R + (lane >> 1));
        ntt::ct_pair<W, L>(x, 1, (lane & 1) == 0, t.x, t.y, p, p2, p8, 13);
    }
    if constexpr (STEP == 6) return sink(sk, fold(x));
    auto ct_uv = [&](W& a_, W& b_, uint2 u, W v, W vs, int S) { ntt::ct_t<W, L>(a_, b_, ntt::mul_uv<W, L>(b_, u.x, u.y, v, vs, p), p, p2, p8, S); };
    {
        const uint2 u = t2(8192 + 32 * R), v = t2(lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) ct_uv(x[k], x[k + 4], u, v.x, v.y, 14);
    }
    {
        const uint2 u = t2(16384 + 64 * R);
        const uint4 v = t4(2 * lane);
        ct_uv(x[0], x[2], u, v.x, v.y, 15);
        ct_uv(x[1], x[3], u, v.x, v.y, 15);
        ct_uv(x[4], x[6], u, v.z, v.w, 15);
        ct_uv(x[5], x[7], u, v.z, v.w, 15);
    }
    {
        const uint2 u = t2(32768 + 128 * R);
        const uint4 va = t4(4 * lane), vb = t4(4 * lane + 2);
        ct_uv(x[0], x[1], u, va.x, va.y, 16);
        ct_uv(x[2], x[3], u, va.z, va.w, 16);
        ct_uv(x[4], x[5], u, vb.x, vb.y, 16);
        ct_uv(x[6], x[7], u, vb.z, vb.w, 16);
    }
    if constexpr (STEP == 7) return sink(sk, fold(x));
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] = ntt::canon_sub<L>(x[u], p, p2, p4, p8);
    store4<W>(ntt::boff(a, (8 * lane) << 2), x[0], x[1], x[2], x[3]);
    store4<W>(ntt::boff(a, (8 * lane + 4) << 2), x[4], x[5], x[6], x[7]);
}

template <int STEP, bool ARG = false, bool TW0 = false, int RB = 4>
__global__ void __launch_bounds__(32 * RB, (40 / RB > 32 ? 32 : 40 / RB)) irows(NttArgs T, OwRows A) {
    constexpr int L = 2;
    __shared__ W s[RB][256 + 8];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R = blockIdx.x * RB + wp;
    W* const sk = (W*)T.base;
    if constexpr (STEP == 0) return sink(sk, lane);
    W* const a = (W*)T.base + (size_t)(ARG ? A.roff[row] : T.roff[row]) * N + R * 256;
    const int pid = ARG ? (int)A.pid[row] : T.rprime[row];
    const W p = ARG ? A.p[pid & 63] : (W)T.pr[pid].p;
    const W p2 = ntt::kp<W>(p, 2);
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    auto t2 = [&](uint32_t i) { return TW0 ? tw2c(i, p) : ntt::tw2(w, ws, i); };
    auto t4 = [&](uint32_t i) { return TW0 ? tw4c(i, p) : ntt::tw4(w, ws, i); };
    if constexpr (STEP == 1) return sink(sk, p ^ (W)(uintptr_t)a);
    W x[8];
    {
        const V4<W> v0 = load4<W>(a + 8 * lane), v1 = load4<W>(a + 8 * lane + 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) x[u] = v0.v[u], x[4 + u] = v1.v[u];
    }
    if constexpr (STEP == 2) return sink(sk, fold(x) ^ p);
    auto gs_uv = [&](W& a_, W& b_, uint2 u, W v, W vs) {
        const W x0 = a_, x1 = b_;
        a_ = ntt::gs_sum<W, L>(x0, x1, p, p2);
        b_ = ntt::mul_uv<W, L>(ntt::gs_dif<W, L>(x0, x1, p, p2), u.x, u.y, v, vs, p);
    };
    {
        const uint2 u = t2(32768 + 128 * R);
        const uint4 va = t4(4 * lane), vb = t4(4 * lane + 2);
        gs_uv(x[0], x[1], u, va.x, va.y);
        gs_uv(x[2], x[3], u, va.z, va.w);
        gs_uv(x[4], x[5], u, vb.x, vb.y);
        gs_uv(x[6], x[7], u, vb.z, vb.w);
    }
    {
        const uint2 u = t2(16384 + 64 * R);
        const uint4 v = t4(2 * lane);
        gs_uv(x[0], x[2], u, v.x, v.y);
        gs_uv(x[1], x[3], u, v.x, v.y);
        gs_uv(x[4], x[6], u, v.z, v.w);
        gs_uv(x[5], x[7], u, v.z, v.w);
    }
    {
        const uint2 u = t2(8192 + 32 * R), v = t2(lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) gs_uv(x[k], x[k + 4], u, v.x, v.y);
    }
    if constexpr (STEP == 3) return sink(sk, fold(x));
    {
        const uint2 t = t2(4096 + 16 * R + (lane >> 1));
        ntt::gs_pair<W, L>(x, 1, (lane & 1) == 0, t.x, t.y, p, p2);
    }
    {
        const uint2 t = t2(2048 + 8 * R + (lane >> 2));
        ntt::gs_pair<W, L>(x, 2, (lane & 2) == 0, t.x, t.y, p, p2);
    }
    if constexpr (STEP == 4) return sink(sk, fold(x));
    W* const tb = s[wp];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint32_t e = 8 * lane + u;
        tb[e + (e >> 5)] = x[u];
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = tb[lane + 32 * j + ((lane + 32 * j) >> 5)];
    if constexpr (STEP == 5) return sink(sk, fold(x));
    {
        const uint4 t0 = t4(1024 + 4 * R), t1 = t4(1026 + 4 * R);
        ntt::gs_lz<W, L>(x[0], x[1], t0.x, t0.y, p, p2);
        ntt::gs_lz<W, L>(x[2], x[3], t0.z, t0.w, p, p2);
        ntt::gs_lz<W, L>(x[4], x[5], t1.x, t1.y, p, p2);
        ntt::gs_lz<W, L>(x[6], x[7], t1.z, t1.w, p, p2);
    }
    {
        const uint4 t = t4(512 + 2 * R);
        ntt::gs_lz<W, L>(x[0], x[2], t.x, t.y, p, p2);
        ntt::gs_lz<W, L>(x[1], x[3], t.x, t.y, p, p2);
        ntt::gs_lz<W, L>(x[4], x[6], t.z, t.w, p, p2);
        ntt::gs_lz<W, L>(x[5], x[7], t.z, t.w, p, p2);
    }
    {
        const uint2 t = t2(256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) ntt::gs_lz<W, L>(x[j], x[j + 4], t.x, t.y, p, p2);
    }
    if constexpr (STEP == 6) return sink(sk, fold(x));
#pragma unroll
    for (int j = 0; j < 8; ++j) *ntt::boff(a, (lane + 32 * j) << 2) = x[j];
}

template <int STEP, bool ARG = false, bool TW0 = false>
__global__ void __launch_bounds__(256) icols(NttArgs T, OwRows A) {
    constexpr int L = 2;
    __shared__ W s[256 * 16];
    __shared__ uint2 st[256];
    __shared__ uint2 swn;
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x % 16, q = threadIdx.x / 16;
    W* const sk = (W*)T.base;
    if constexpr (STEP == 0) {
        pdl_wait();
        return sink(sk, c);
    }
    const int pid = ARG ? (int)A.pid[row] : T.rprime[row];
    W* const a = (W*)T.base + (size_t)(ARG ? A.roff[row] : T.roff[row]) * N + blockIdx.x * 16 + c;
    const W p = ARG ? A.p[pid & 63] : (W)T.pr[pid].p;
    const W p2 = ntt::kp<W>(p, 2);
    W ni = 0, nis = 0;
    if constexpr (STEP >= 2) {
        st[threadIdx.x] = TW0 ? tw2c(threadIdx.x, p) : ntt::tw2((const W*)T.iw + (size_t)pid * N, (const W*)T.iws + (size_t)pid * N, threadIdx.x);
        ni = ((const W*)T.ninv)[pid], nis = ((const W*)T.ninvs)[pid];
        if (threadIdx.x == 0) swn = ntt::fold_scalar(((const W*)T.iw)[(size_t)pid * N + 1], ni, nis, p, T.pr[pid].mu_lo);
    }
    W x[16];
    pdl_wait();
    if constexpr (STEP == 1) return sink(sk, p ^ (W)(uintptr_t)a);
    if constexpr (STEP == 2) {
        __syncthreads();
        return sink(sk, p ^ st[threadIdx.x ^ 1].x ^ swn.x);
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = *ntt::boff(a, ((16 * q + u) * 256) << 2);
    __syncthreads();
    if constexpr (STEP == 3) return sink(sk, fold(x) ^ st[threadIdx.x ^ 1].x ^ swn.x);
#pragma unroll
    for (int sg = 3; sg >= 0; --sg) {
        const int h = 8 >> sg, m = 16 << sg;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 4) * q + u / (2 * h)];
                ntt::gs_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2);
            }
    }
    if constexpr (STEP == 4) return sink(sk, fold(x) ^ swn.x);
#pragma unroll
    for (int u = 0; u < 16; ++u) s[(16 * q + u) * 16 + c] = x[u];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = s[(q + 16 * j) * 16 + c];
    if constexpr (STEP == 5) return sink(sk, fold(x) ^ swn.x);
#pragma unroll
    for (int sg = 3; sg >= 1; --sg) {
        const int h = 8 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                ntt::gs_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2);
            }
    }
    {
        const uint2 wn = swn;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const W u = x[j], v = x[j + 8];
            x[j] = mul_shoup<W>(ntt::gs_sum<W, L>(u, v, p, p2), ni, nis, p);
            x[j + 8] = mul_shoup<W>(ntt::gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
        }
    }
    if constexpr (STEP == 6) return sink(sk, fold(x));
#pragma unroll
    for (int j = 0; j < 16; ++j) *ntt::boff(a, ((q + 16 * j) * 256) << 2) = x[j];
}

// the butterflies' rate where nothing waits: forward row pass stages (constant twiddles) K times on registers, full grid
template <int K>
__global__ void __launch_bounds__(128, 10) rate(W* o, W p) {
    constexpr int L = 2;
    const W p2 = ntt::kp<W>(p, 2), p8 = ntt::kp<W>(p, 8);
    const uint32_t lane = threadIdx.x & 31;
    W x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = (lane * 8 + j + blockIdx.x) % p;
    for (int k = 0; k < K; ++k) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int h = 4 >> g;
            const uint2 t = tw2c(lane + 7 * g + k, p);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if ((j & h) == 0) ntt::ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, 9 + g);
        }
    }
    sink(o, fold(x));
}
}  // namespace ow
}  // namespace pc
