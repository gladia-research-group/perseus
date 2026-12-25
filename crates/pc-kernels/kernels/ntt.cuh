// NTT (register passes) generic over the word W: N = 2^16 as 256 x 256.
//  column pass: 256 threads = 16 columns x 16 threads; a thread holds 16 rows of its column, 4 butterfly stages in
//               registers, one shared-memory transpose, 4 more stages in registers. Chunks of at most COLS8_MAX rows,
//               whose passes are latency-bound, run on 8-column blocks: 32 threads per column, 8 rows each, 3 + 3 + 2
//               stages around two transposes (twice the blocks at half the work per thread).
//  row pass:    one warp per 256-element row, 8 elements per lane: 3 stages in registers, a warp-local transpose,
//               2 stages across lane pairs (shuffles), 3 stages in registers (no block barrier).
// Only Shoup products (twiddles are constants), so the kernels do not depend on the ModMul strategy. NttArgs.lazy (u32,
// every prime < 2^30): lazy (Harvey) butterflies, forward words in [0, 4p) (below 16p at lazy 2, every prime < 2^28)
// and inverse words in [0, 2p) between stages; either way a transform returns canonical words. Out-of-place first pass (`soff`) and the forward epilogues (`epi`): NttArgs.
#pragma once
#include "arith.cuh"
#include "tune.cuh"

namespace pc {
namespace ntt {
template <class W>
constexpr int PH = sizeof(W) == 8 ? 2 : 1;  // transpose phases of a 32-column pass (coeffrows.cuh; shared memory <= 32 KB)

template <class W>
__device__ __forceinline__ void ct_bf(W& a, W& b, W w, W ws, W p) {
    const W v = mul_shoup<W>(b, w, ws, p);
    const W u = a;
    a = add<W>(u, v, p);
    b = sub<W>(u, v, p);
}
template <class W>
__device__ __forceinline__ void gs_bf(W& a, W& b, W w, W ws, W p) {
    const W u = a, v = b;
    a = add<W>(u, v, p);
    b = mul_shoup<W>(sub<W>(u, v, p), w, ws, p);
}

// Butterflies of the 2^16 transforms, lazy when L > 0 at u32 (other words keep the reduced ones): the Shoup product
// without its last correction is in [0, 2p) for any operand; gs_lz takes and gives [0, 2p); ct_lz (stage S = 1..16
// of the forward transform, m = 2^(S-1)) at L = 1 takes and gives [0, 4p). L = 2 (every prime < 2^28, so 16p < 2^32)
// lets forward words grow by 2p a stage from [0, 4p) and takes the upper operand back below 8p at stages 7, 11 and 15
// only: words stay below 16p, a column pass returns words below 12p, the row pass takes them and canonicalizes.
template <class W, int L>
constexpr bool LAZY = L > 0 && sizeof(W) == 4;
template <class W>
__device__ __forceinline__ W shoup_lz(W a, W w, W ws, W p) {
    return (W)(wlo(a, w) - wlo(Word<W>::mulhi(a, ws), p));
}
// k p as a register the compiler cannot fold back into a multiple of p (it would turn every lazy "x - 2p" and
// "2p - t + u" into an IMAD on the FMA pipe, which the row passes saturate, instead of an ALU add)
// It is lane 0's word: only where a whole warp works on one prime, and called by all its lanes.
template <class W>
__device__ __forceinline__ W kp(W p, int k) {
    if constexpr (sizeof(W) == 4) return __shfl_sync(0xffffffffu, k * p, 0);
    else return (W)(k * p);
}
// a >= 2p ? a - 2p : a (p2 = 2p)
template <class W>
__device__ __forceinline__ W red2p(W a, W p2) {
    return a >= p2 ? (W)(a - p2) : a;
}
// a forward lazy word (below 4p at L = 1, 12p at L = 2) as its residue in [0, p)
template <class W, int L>
__device__ __forceinline__ W canon(W a, W p, W p2, W p4, W p8) {
    if constexpr (LAZY<W, L>) {
        if constexpr (L == 2) {
            a = red2p<W>(a, p8);
            a = red2p<W>(a, p4);
        }
        a = red2p<W>(a, p2);
        return a >= p ? (W)(a - p) : a;
    }
    return a;
}
// the upper operand of forward stage S (see LAZY)
template <class W, int L>
__device__ __forceinline__ W ct_u(W a, int S, W p2, W p8) {
    if constexpr (L == 2) return (S == 7 || S == 11 || S == 15) ? red2p<W>(a, p8) : a;
    else return red2p<W>(a, p2);
}
// CT with the second operand's product t already taken (t in [0, 2p) when lazy, [0, p) otherwise)
template <class W, int L>
__device__ __forceinline__ void ct_t(W& a, W& b, W t, W p, W p2, W p8, int S) {
    if constexpr (LAZY<W, L>) {
        const W u = ct_u<W, L>(a, S, p2, p8);
        a = u + t;
        b = (W)(u - t + p2);
    } else {
        const W u = a;
        a = add<W>(u, t, p);
        b = sub<W>(u, t, p);
    }
}
template <class W, int L>
__device__ __forceinline__ W mul_lz(W b, W w, W ws, W p) {
    if constexpr (LAZY<W, L>) return shoup_lz<W>(b, w, ws, p);
    return mul_shoup<W>(b, w, ws, p);
}
template <class W, int L>
__device__ __forceinline__ void ct_lz(W& a, W& b, W w, W ws, W p, W p2, W p8, int S) {
    ct_t<W, L>(a, b, mul_lz<W, L>(b, w, ws, p), p, p2, p8, S);
}
// GS: (a + b, (a - b) w)
template <class W, int L>
__device__ __forceinline__ W gs_sum(W a, W b, W p, W p2) {
    if constexpr (LAZY<W, L>) return red2p<W>(a + b, p2);
    return add<W>(a, b, p);
}
template <class W, int L>
__device__ __forceinline__ W gs_dif(W a, W b, W p, W p2) {
    if constexpr (LAZY<W, L>) return (W)(a - b + p2);
    return sub<W>(a, b, p);
}
template <class W, int L>
__device__ __forceinline__ void gs_lz(W& a, W& b, W w, W ws, W p, W p2) {
    const W u = a, v = b;
    a = gs_sum<W, L>(u, v, p, p2);
    b = mul_lz<W, L>(gs_dif<W, L>(u, v, p, p2), w, ws, p);
}

// A row-pass stage across lane pairs (l, l ^ d) on 8 slots per lane (`lo`: the lane holding the pair's upper words):
// each lane takes the butterflies of half the slots, the low lane slots k < 4 and the high lane slots k + 4 (one
// exchange in, one out per slot pair), so every product is taken once instead of on both lanes.
template <class W, int L>
__device__ __forceinline__ void ct_pair(W (&x)[8], int d, bool lo, W tw, W tws, W p, W p2, W p8, int S) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const W r = shfl_xor<W>(0xffffffffu, lo ? x[k + 4] : x[k], d);
        W U = lo ? x[k] : r, V = lo ? r : x[k + 4];  // slot k on the low lane, k + 4 on the high one
        ct_t<W, L>(U, V, mul_lz<W, L>(V, tw, tws, p), p, p2, p8, S);
        const W b = shfl_xor<W>(0xffffffffu, lo ? V : U, d);
        x[k] = lo ? U : b;
        x[k + 4] = lo ? b : V;
    }
}
// ct_pair's GS counterpart: the low lane keeps the sums, the high lane the products
template <class W, int L>
__device__ __forceinline__ void gs_pair(W (&x)[8], int d, bool lo, W tw, W tws, W p, W p2) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const W r = shfl_xor<W>(0xffffffffu, lo ? x[k + 4] : x[k], d);
        const W U = lo ? x[k] : r, V = lo ? r : x[k + 4];
        const W sum = gs_sum<W, L>(U, V, p, p2), prod = mul_lz<W, L>(gs_dif<W, L>(U, V, p, p2), tw, tws, p);
        const W b = shfl_xor<W>(0xffffffffu, lo ? prod : sum, d);
        x[k] = lo ? sum : b;
        x[k + 4] = lo ? b : prod;
    }
}

// Row-pass twiddles of the last three stages (m = 2^s, s = 13..15) from two factors in the table: it holds
// psi^brev16(k), so entries of disjoint index bits multiply, and for i = R 2^(s-8) + c (c < 2^(s-8)) w[m + i] = U V
// with U = w[m + (R << (s-8))] (uniform per warp) and V = w[c] (the table's first 128 entries, L1-resident). The two
// Shoup products give the same residue as one product by the full twiddle, while the row pass reads ~1/8 of the
// twiddle bytes.
template <class W, int L>
__device__ __forceinline__ W mul_uv(W x, W u, W us, W v, W vs, W p) {
    return mul_lz<W, L>(mul_lz<W, L>(x, u, us, p), v, vs, p);
}
// n consecutive table entries at w (16-byte aligned for n = 4, 8-byte for n = 2: the tables are 256-byte aligned
// and every run starts at a multiple of n)
template <class W, int n>
__device__ __forceinline__ void ldtw(const W* w, W (&v)[n]) {
    if constexpr (n == 4) {
        const V4<W> a = ldg4<W>(w);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = a.v[k];
    } else if constexpr (n == 2 && sizeof(W) == 4) {
        const uint2 a = __ldg((const uint2*)w);
        v[0] = a.x;
        v[1] = a.y;
    } else {
#pragma unroll
        for (int k = 0; k < n; ++k) v[k] = __ldg(w + k);
    }
}

// 4 consecutive words of the sum mod p of n rows `stride` words apart (n >= 1)
template <class W>
__device__ __forceinline__ V4<W> load4_sum(const W* a, int n, uint64_t stride, W p) {
    V4<W> x = load4<W>(a);
    for (int j = 1; j < n; ++j) {
        const V4<W> y = load4<W>(a + j * stride);
#pragma unroll
        for (int u = 0; u < 4; ++u) x.v[u] = add<W>(x.v[u], y.v[u], p);
    }
    return x;
}

// Programmatic dependent launch of a transform's second pass: the first pass lets it launch at once (its blocks fill
// the slots the first pass frees and set up), the second pass waits for the first grid's completion (and its memory)
// before its first data access (pc::pdl_trigger / pc::pdl_wait).
template <class... P, class... A>
void launch_pdl_t(void (*k)(P...), dim3 g, int threads, cudaStream_t s, A... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g;
    cfg.blockDim = dim3(threads);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, a...);
}
template <class... P, class... A>
void launch_pdl(void (*k)(P...), dim3 g, cudaStream_t s, A... a) {
    launch_pdl_t(k, g, 256, s, a...);
}

// NttArgs.chunk of the kernels' own copy (the kernels read no other use of it): the forward row pass lets the next grid be placed
constexpr int32_t NTT_TRIG = 1 << 30;
inline int32_t trig() { return tune().dep ? NTT_TRIG : 0; }
// ... and the diet row passes prefetch their twiddles (PC_TUNE_ROWS_PF), for a chunk of m rows
constexpr int32_t NTT_PF = 1 << 29;
inline int32_t trig(int m) { return trig() | (tune().rows_pf > 0 && m <= tune().rows_pf ? NTT_PF : 0); }
// the lines of the twiddles (w, ws) a diet row pass reads for its row R: lanes 0-7 the eight of R (indices (256 + R) 2^k, all
// in one 128-byte line each), lanes 8-11 those of indices 0-127 that every row reads; into L1, no registers held
__device__ __forceinline__ void tw_prefetch(const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t lane) {
    if (lane >= 12) return;
    const uint32_t i = lane < 8 ? (256u + R) << lane : 32u * (lane - 8);
#ifdef __CUDA_ARCH__
    asm volatile("prefetch.global.L1 [%0];" ::"l"(w + i));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(ws + i));
#endif
}

// Where row `row` of the launch stores its epilogue (NttArgs.eouts: one buffer per ciphertext of the launch)
template <class W>
__device__ __forceinline__ W* epi_out(const NttArgs& T, int row) {
    return (W*)(T.erows > 0 ? T.eouts[(T.erow0 + row) / T.erows] : T.eout);
}

// NttArgs.epi on 4 consecutive transform values v of word r, stored in eo (prime p, scalar s with Shoup companion ss)
template <class W>
__device__ __forceinline__ void epi4(const NttArgs& T, W* eo, size_t r, const W* v, W s, W ss, W p) {
    W* o = eo + r;
    const V4<W> x = load4_sum<W>((const W*)T.ex + r, T.xnum, T.xstride, p);
    V4<W> d{};
    if (T.epi == 2) d = load4<W>(T.ed ? (const W*)T.ed + r : o);
    W y[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (T.epi == 3) {
            y[u] = add<W>(mul_shoup<W>(x.v[u], s, ss, p), v[u], p);
        } else {
            y[u] = mul_shoup<W>(sub<W>(x.v[u], v[u], p), s, ss, p);
            if (T.epi == 2) y[u] = add<W>(d.v[u], y[u], p);
        }
    }
    store4<W>(o, y[0], y[1], y[2], y[3]);
}

// NttArgs.epi 4 on 4 consecutive transform values v: ex s + v at o
template <class W>
__device__ __forceinline__ void muladd4(W* o, const W* ex, const W* v, W s, W ss, W p) {
    const V4<W> x = load4<W>(ex);
    W y[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) y[u] = add<W>(mul_shoup<W>(x.v[u], s, ss, p), v[u], p);
    store4<W>(o, y[0], y[1], y[2], y[3]);
}

// 8 consecutive words (32-byte aligned) as one 256-bit access: a whole 32-byte sector a lane, where two 16-byte accesses
// at a 32-byte lane stride fill half of 32 sectors twice (PC_TUNE_ROWS_TAB v, w; sm_100 and sm_120 have it, older cards
// take the two halves). Coherent loads: the output step's x may be the pass's own output.
__device__ __forceinline__ void ld8w(const uint32_t* p, uint32_t (&x)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7])
                 : "l"(p)
                 : "memory");
#else
    const uint4 u = *(const uint4*)p, v = *(const uint4*)(p + 4);
    x[0] = u.x, x[1] = u.y, x[2] = u.z, x[3] = u.w, x[4] = v.x, x[5] = v.y, x[6] = v.z, x[7] = v.w;
#endif
}
__device__ __forceinline__ void st8w(uint32_t* p, const uint32_t (&x)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(p), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5]), "r"(x[6]),
                 "r"(x[7])
                 : "memory");
#else
    *(uint4*)p = make_uint4(x[0], x[1], x[2], x[3]);
    *(uint4*)(p + 4) = make_uint4(x[4], x[5], x[6], x[7]);
#endif
}
// the 128-byte line at p into L1 (no register held)
__device__ __forceinline__ void pf_l1(const void* p) {
#ifdef __CUDA_ARCH__
    asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
#endif
}

// NttArgs.epi 5 on 4 consecutive transform values v of word r, row `row` of the launch: y = d w + (x - v) s [doubled] [+ k]
template <class W>
__device__ __forceinline__ void lin4(const NttArgs& T, int row, int pid, size_t r, const W* v, W s, W ss, W p) {
    W* const o = (W*)T.eout + r;
    const V4<W> x = load4<W>((const W*)T.ex + r), d = load4<W>(T.ed ? (const W*)T.ed + r : o);
    const W *const wt = (const W*)T.eouts[0], *const wts = (const W*)T.eouts[1], *const kt = (const W*)T.eouts[2];
    const W w = wt ? wt[pid] : (W)0, ws = wt ? wts[pid] : (W)0;
    W k = kt && T.erow0 + row < (int)T.xstride ? kt[pid] : (W)0;
    if (k >= p) k -= p;
    W y[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        y[u] = add<W>(wt ? mul_shoup<W>(d.v[u], w, ws, p) : d.v[u], mul_shoup<W>(sub<W>(x.v[u], v[u], p), s, ss, p), p);
        if (T.xnum == 2) y[u] = add<W>(y[u], y[u], p);
        y[u] = add<W>(y[u], k, p);
    }
    store4<W>(o, y[0], y[1], y[2], y[3]);
}

// ---------------------------------------------------------------- forward column passes
// The column pass of one 16-column block of a row (prime p, twiddles w / ws) on x = the block's words held as
// x[j] = word (q + 16 j) * 256 + c (canonical), stored at a (the block's first word); s: the transpose buffer.
template <class W, int L>
__device__ __forceinline__ void fwd_cols_core(W (&x)[16], W* a, W* s, const W* w, const W* ws, W p, int c, int q) {
    const W p2 = kp<W>(p, 2);
    const W p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    // stages tr = 128..16 (m = 1..8): pairs (j, j + tr/16), group i = j / (2 tr/16)
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int h = 8 >> st;  // tr / 16
        const int m = 1 << st;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((j & h) == 0) {
                const int i = j / (2 * h);
                ct_lz<W, L>(x[j], x[j + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2, p8, st + 1);
            }
        }
    }
    // now the 16 consecutive rows of group q: x[u] = row 16 q + u
#pragma unroll
    for (int j = 0; j < 16; ++j) s[(q + 16 * j) * 16 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = s[(16 * q + u) * 16 + c];
    // stages tr = 8..1 (m = 16..128): pairs (u, u + tr), group i = (16 q + u) / (2 tr)
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int h = 8 >> st;  // tr
        const int m = 16 << st;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            if ((u & h) == 0) {
                const int i = (m >> 4) * q + u / (2 * h);
                ct_lz<W, L>(x[u], x[u + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2, p8, st + 5);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) a[(16 * q + u) * 256 + c] = x[u];
}

template <class W, int L>
__global__ void __launch_bounds__(256) ntt_fwd_cols(NttArgs T) {
    __shared__ W s[256 * 16];
    pdl_trigger();
    const int row = blockIdx.y;
    W* a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * 16;
    const W* in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + blockIdx.x * 16 : a;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const int c = threadIdx.x & 15, q = threadIdx.x >> 4;
    W x[16];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = in[(q + 16 * j) * 256 + c];
    for (int m = 1; m < T.snum; ++m) {
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = add<W>(x[j], in[m * T.sstride + (q + 16 * j) * 256 + c], p);
    }
    fwd_cols_core<W, L>(x, a, s, (const W*)T.fw + (size_t)pid * N, (const W*)T.fws + (size_t)pid * N, p, c, q);
}

// The column pass of a short chunk on 8-column blocks, x[j] in three layouts: rows q + 32 j (tr = 128..32), rows
// lo + 4 j + 32 hi with q = 4 hi + lo (tr = 16..4), rows 8 q + u (tr = 2, 1).
template <class W, int L>
__global__ void __launch_bounds__(256) ntt_fwd_cols8(NttArgs T) {
    __shared__ W s[256 * 8];
    pdl_trigger();
    const int row = blockIdx.y;
    W* a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * 8;
    const W* in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + blockIdx.x * 8 : a;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* w = (const W*)T.fw + (size_t)pid * N;
    const W* ws = (const W*)T.fws + (size_t)pid * N;
    const int c = threadIdx.x & 7, q = threadIdx.x >> 3, lo = q & 3, hi = q >> 2;
    W x[8];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = in[(q + 32 * j) * 256 + c];
    for (int m = 1; m < T.snum; ++m) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = add<W>(x[j], in[m * T.sstride + (q + 32 * j) * 256 + c], p);
    }
#pragma unroll
    for (int st = 0; st < 3; ++st) {  // m = 1, 2, 4
        const int h = 4 >> st, m = 1 << st;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) ct_lz<W, L>(x[j], x[j + h], __ldg(w + m + j / (2 * h)), __ldg(ws + m + j / (2 * h)), p, p2, p8, st + 1);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) s[(q + 32 * j) * 8 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[(lo + 4 * j + 32 * hi) * 8 + c];
#pragma unroll
    for (int st = 0; st < 3; ++st) {  // m = 8, 16, 32: group (lo + 4 j + 32 hi) / (2 tr)
        const int h = 4 >> st, m = 8 << st;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) {
                const int i = (m >> 3) * hi + j / (2 * h);
                ct_lz<W, L>(x[j], x[j + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2, p8, st + 4);
            }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) s[(lo + 4 * j + 32 * hi) * 8 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] = s[(8 * q + u) * 8 + c];
#pragma unroll
    for (int st = 0; st < 2; ++st) {  // m = 64, 128: group (8 q + u) / (2 tr)
        const int h = 2 >> st, m = 64 << st;
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if ((u & h) == 0) {
                const int i = (m >> 5) * q + u / (2 * h);
                ct_lz<W, L>(x[u], x[u + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2, p8, st + 7);
            }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) a[(8 * q + u) * 256 + c] = x[u];
}

// ---------------------------------------------------------------- forward row pass (warp per row, 8 rows per block)
// Both row passes at 48 registers: 5 blocks per SM (their loads wait on L2; more warps hide it).
template <class W, int L>
__global__ void __launch_bounds__(256, 5) ntt_fwd_rows(NttArgs T) {
    __shared__ W s[8][256 + 8];
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int R = blockIdx.x * 8 + wp;  // 256-element row inside the limb
    W* a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* w = (const W*)T.fw + (size_t)pid * N;
    const W* ws = (const W*)T.fws + (size_t)pid * N;
    W x[8];
    if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP
    pdl_wait();
    // layout A: x[j] = e = lane + 32 j
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = a[lane + 32 * j];
    {  // t = 128, m = 256: i = 0 -> index 256 + R
        const W tw = __ldg(w + 256 + R), tws = __ldg(ws + 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) ct_lz<W, L>(x[j], x[j + 4], tw, tws, p, p2, p8, 9);
    }
    {  // t = 64, m = 512: i = j / 4 (j<4 -> 0); pairs (j, j+2) for j in {0,1,4,5}
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int ti = 512 + 2 * R + hb;
            const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
            ct_lz<W, L>(x[4 * hb], x[4 * hb + 2], tw, tws, p, p2, p8, 10);
            ct_lz<W, L>(x[4 * hb + 1], x[4 * hb + 3], tw, tws, p, p2, p8, 10);
        }
    }
    {  // t = 32, m = 1024: i = j / 2; pairs (j, j+1) for even j
#pragma unroll
        for (int qb = 0; qb < 4; ++qb) {
            const int ti = 1024 + 4 * R + qb;
            const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
            ct_lz<W, L>(x[2 * qb], x[2 * qb + 1], tw, tws, p, p2, p8, 11);
        }
    }
    // warp-local transpose to layout B: x[u] = e = 8 lane + u
#pragma unroll
    for (int j = 0; j < 8; ++j) s[wp][lane + 32 * j + ((lane + 32 * j) >> 5)] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int e = 8 * lane + u;
        x[u] = s[wp][e + (e >> 5)];
    }
    // t = 16, m = 2048: pair (e, e+16) = lanes (l, l^2); i_local = e / 32 = lane / 4
    {
        const int ti = 2048 + 8 * R + (lane >> 2);
        const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
        ct_pair<W, L>(x, 2, (lane & 2) == 0, tw, tws, p, p2, p8, 12);
    }
    // t = 8, m = 4096: pair (e, e+8) = lanes (l, l^1); i_local = e / 16 = lane / 2
    {
        const int ti = 4096 + 16 * R + (lane >> 1);
        const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
        ct_pair<W, L>(x, 1, (lane & 1) == 0, tw, tws, p, p2, p8, 13);
    }
    // CT butterfly with the factored twiddle U V
    auto ct_uv = [&](W& a, W& b, W u, W us, W v, W vs, int S) { ct_t<W, L>(a, b, mul_uv<W, L>(b, u, us, v, vs, p), p, p2, p8, S); };
    {  // t = 4, m = 8192: i_local = e / 8 = lane
        const W u = __ldg(w + 8192 + 32 * R), us = __ldg(ws + 8192 + 32 * R), v = __ldg(w + lane), vs = __ldg(ws + lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) ct_uv(x[k], x[k + 4], u, us, v, vs, 14);
    }
    {  // t = 2, m = 16384: i_local = e / 4 = 2 lane + u/4
        const W u = __ldg(w + 16384 + 64 * R), us = __ldg(ws + 16384 + 64 * R);
        W v[2], vs[2];
        ldtw<W, 2>(w + 2 * lane, v);
        ldtw<W, 2>(ws + 2 * lane, vs);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            ct_uv(x[4 * hb], x[4 * hb + 2], u, us, v[hb], vs[hb], 15);
            ct_uv(x[4 * hb + 1], x[4 * hb + 3], u, us, v[hb], vs[hb], 15);
        }
    }
    {  // t = 1, m = 32768: i_local = e / 2 = 4 lane + u/2
        const W u = __ldg(w + 32768 + 128 * R), us = __ldg(ws + 32768 + 128 * R);
        W v[4], vs[4];
        ldtw<W, 4>(w + 4 * lane, v);
        ldtw<W, 4>(ws + 4 * lane, vs);
#pragma unroll
        for (int qb = 0; qb < 4; ++qb) ct_uv(x[2 * qb], x[2 * qb + 1], u, us, v[qb], vs[qb], 16);
    }
    // store: layout B is 8 consecutive elements per lane -> vectorized, canonical words (at L = 2 a word below 16p by
    // one quotient estimate q = floor(x floor(2^32 / p) / 2^32), x - q p in [0, 2p), and one conditional subtraction)
    if constexpr (L == 2 && sizeof(W) == 4) {
        const uint32_t m = (uint32_t)(T.pr[pid].mu_lo >> 32);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const W r = x[u] - __umulhi(x[u], m) * p;
            x[u] = r >= p ? r - p : r;
        }
    } else {
#pragma unroll
        for (int u = 0; u < 8; ++u) x[u] = canon<W, L>(x[u], p, p2, p4, p8);
    }
    if (T.epi) {
        const size_t r = (size_t)T.roff[row] * N + R * 256 + 8 * lane;
        const W s = ((const W*)T.es)[pid], ss = ((const W*)T.ess)[pid];
        W* const eo = epi_out<W>(T, row);
        epi4<W>(T, eo, r, x, s, ss, p);
        epi4<W>(T, eo, r + 4, x + 4, s, ss, p);
        return;
    }
    store4<W>(a + 8 * lane, x[0], x[1], x[2], x[3]);
    store4<W>(a + 8 * lane + 4, x[4], x[5], x[6], x[7]);
}

// ---------------------------------------------------------------- inverse row pass (GS, t = 1 .. 128)
template <class W, int L>
__global__ void __launch_bounds__(256, 5) ntt_inv_rows(NttArgs T) {
    __shared__ W s[8][256 + 8];
    pdl_trigger();
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int R = blockIdx.x * 8 + wp;
    W* a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const W* in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + R * 256 : a;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* w = (const W*)T.iw + (size_t)pid * N;
    const W* ws = (const W*)T.iws + (size_t)pid * N;
    pdl_wait();  // launched dependent with PC_TUNE_DEP only
    W x[8];
    {
        const V4<W> v0 = load4_sum<W>(in + 8 * lane, T.snum, T.sstride, p), v1 = load4_sum<W>(in + 8 * lane + 4, T.snum, T.sstride, p);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[u] = v0.v[u];
            x[4 + u] = v1.v[u];
        }
    }
    // GS butterfly with the factored twiddle U V (inverse table)
    auto gs_uv = [&](W& a, W& b, W u, W us, W v, W vs) {
        const W x0 = a, x1 = b;
        a = gs_sum<W, L>(x0, x1, p, p2);
        b = mul_uv<W, L>(gs_dif<W, L>(x0, x1, p, p2), u, us, v, vs, p);
    };
    {  // t = 1, m = 32768: i_local = 4 lane + qb
        const W u = __ldg(w + 32768 + 128 * R), us = __ldg(ws + 32768 + 128 * R);
        W v[4], vs[4];
        ldtw<W, 4>(w + 4 * lane, v);
        ldtw<W, 4>(ws + 4 * lane, vs);
#pragma unroll
        for (int qb = 0; qb < 4; ++qb) gs_uv(x[2 * qb], x[2 * qb + 1], u, us, v[qb], vs[qb]);
    }
    {  // t = 2, m = 16384: i_local = 2 lane + hb
        const W u = __ldg(w + 16384 + 64 * R), us = __ldg(ws + 16384 + 64 * R);
        W v[2], vs[2];
        ldtw<W, 2>(w + 2 * lane, v);
        ldtw<W, 2>(ws + 2 * lane, vs);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            gs_uv(x[4 * hb], x[4 * hb + 2], u, us, v[hb], vs[hb]);
            gs_uv(x[4 * hb + 1], x[4 * hb + 3], u, us, v[hb], vs[hb]);
        }
    }
    {  // t = 4, m = 8192: i_local = lane
        const W u = __ldg(w + 8192 + 32 * R), us = __ldg(ws + 8192 + 32 * R), v = __ldg(w + lane), vs = __ldg(ws + lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) gs_uv(x[k], x[k + 4], u, us, v, vs);
    }
    {  // t = 8, m = 4096: lanes (l, l^1)
        const int ti = 4096 + 16 * R + (lane >> 1);
        const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
        gs_pair<W, L>(x, 1, (lane & 1) == 0, tw, tws, p, p2);
    }
    {  // t = 16, m = 2048: lanes (l, l^2)
        const int ti = 2048 + 8 * R + (lane >> 2);
        const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
        gs_pair<W, L>(x, 2, (lane & 2) == 0, tw, tws, p, p2);
    }
    // transpose B -> A
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int e = 8 * lane + u;
        s[wp][e + (e >> 5)] = x[u];
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[wp][lane + 32 * j + ((lane + 32 * j) >> 5)];
    {  // t = 32, m = 1024
#pragma unroll
        for (int qb = 0; qb < 4; ++qb) {
            const int ti = 1024 + 4 * R + qb;
            gs_lz<W, L>(x[2 * qb], x[2 * qb + 1], __ldg(w + ti), __ldg(ws + ti), p, p2);
        }
    }
    {  // t = 64, m = 512
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int ti = 512 + 2 * R + hb;
            const W tw = __ldg(w + ti), tws = __ldg(ws + ti);
            gs_lz<W, L>(x[4 * hb], x[4 * hb + 2], tw, tws, p, p2);
            gs_lz<W, L>(x[4 * hb + 1], x[4 * hb + 3], tw, tws, p, p2);
        }
    }
    {  // t = 128, m = 256
        const W tw = __ldg(w + 256 + R), tws = __ldg(ws + 256 + R);
#pragma unroll
        for (int j = 0; j < 4; ++j) gs_lz<W, L>(x[j], x[j + 4], tw, tws, p, p2);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) a[lane + 32 * j] = x[j];
}

// ---------------------------------------------------------------- inverse column passes (GS tr = 1..128), N^-1
// ntt_fwd_cols' layouts in reverse order: rows 16 q + u (tr = 1..8), one transpose, rows q + 16 j (tr = 16..128)
template <class W, int L>
__global__ void __launch_bounds__(256) ntt_inv_cols(NttArgs T) {
    __shared__ W s[256 * 16];
    pdl_trigger();
    const int row = blockIdx.y;
    W* a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * 16;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* w = (const W*)T.iw + (size_t)pid * N;
    const W* ws = (const W*)T.iws + (size_t)pid * N;
    const int c = threadIdx.x & 15, q = threadIdx.x >> 4;
    W x[16];
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = a[(16 * q + u) * 256 + c];
#pragma unroll
    for (int st = 3; st >= 0; --st) {  // m = 128..16
        const int h = 8 >> st, m = 16 << st;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            if ((u & h) == 0) {
                const int i = (m >> 4) * q + u / (2 * h);
                gs_lz<W, L>(x[u], x[u + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) s[(16 * q + u) * 16 + c] = x[u];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = s[(q + 16 * j) * 16 + c];
#pragma unroll
    for (int st = 3; st >= 0; --st) {  // m = 8..1
        const int h = 8 >> st, m = 1 << st;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((j & h) == 0) {
                const int i = j / (2 * h);
                gs_lz<W, L>(x[j], x[j + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2);
            }
        }
    }
    const W ni = T.es ? ((const W*)T.es)[row] : ((const W*)T.ninv)[pid], nis = T.es ? ((const W*)T.ess)[row] : ((const W*)T.ninvs)[pid];
#pragma unroll
    for (int j = 0; j < 16; ++j) a[(q + 16 * j) * 256 + c] = mul_shoup<W>(x[j], ni, nis, p);
}

// ntt_fwd_cols8's layouts in reverse order
template <class W, int L>
__global__ void __launch_bounds__(256) ntt_inv_cols8(NttArgs T) {
    __shared__ W s[256 * 8];
    pdl_trigger();
    const int row = blockIdx.y;
    W* a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * 8;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* w = (const W*)T.iw + (size_t)pid * N;
    const W* ws = (const W*)T.iws + (size_t)pid * N;
    const int c = threadIdx.x & 7, q = threadIdx.x >> 3, lo = q & 3, hi = q >> 2;
    W x[8];
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] = a[(8 * q + u) * 256 + c];
#pragma unroll
    for (int st = 1; st >= 0; --st) {  // m = 128, 64
        const int h = 2 >> st, m = 64 << st;
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if ((u & h) == 0) {
                const int i = (m >> 5) * q + u / (2 * h);
                gs_lz<W, L>(x[u], x[u + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2);
            }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) s[(8 * q + u) * 8 + c] = x[u];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[(lo + 4 * j + 32 * hi) * 8 + c];
#pragma unroll
    for (int st = 2; st >= 0; --st) {  // m = 32, 16, 8
        const int h = 4 >> st, m = 8 << st;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) {
                const int i = (m >> 3) * hi + j / (2 * h);
                gs_lz<W, L>(x[j], x[j + h], __ldg(w + m + i), __ldg(ws + m + i), p, p2);
            }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) s[(lo + 4 * j + 32 * hi) * 8 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[(q + 32 * j) * 8 + c];
#pragma unroll
    for (int st = 2; st >= 0; --st) {  // m = 4, 2, 1
        const int h = 4 >> st, m = 1 << st;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) gs_lz<W, L>(x[j], x[j + h], __ldg(w + m + j / (2 * h)), __ldg(ws + m + j / (2 * h)), p, p2);
    }
    const W ni = T.es ? ((const W*)T.es)[row] : ((const W*)T.ninv)[pid], nis = T.es ? ((const W*)T.ess)[row] : ((const W*)T.ninvs)[pid];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[(q + 32 * j) * 256 + c] = mul_shoup<W>(x[j], ni, nis, p);
}

// ---------------------------------------------------------------- u32 passes, multiply-pipe diet (sm_120)
// On sm_120 IMAD.HI and IMAD.WIDE issue at a quarter of the FMA rate and IMAD at half, so the passes above spend a
// large share of their multiply pipe on address arithmetic (pointer + int index = IMAD.WIDE) and on the final
// quotient-estimate reduction. The u32 passes below take the same butterflies on the same stages (bit-exact):
//  - addresses: a 64-bit row base once, then 32-bit byte offsets added on the ALU (`boff`);
//  - the forward row pass's final reduction (words below 16p at lazy 2, 4p at lazy 1) by conditional subtractions;
//  - column passes (16- and 8-column): the block stages its prime's twiddle pairs 1..255 in shared memory before
//    waiting on its predecessor, so no butterfly stage waits on an L1 / L2 twiddle load;
//  - inverse column passes: N^-1 (or the row scalar) folded into the last GS stage, whose one twiddle w is the
//    block's: (u + v) ni and (u - v) (w ni), one product per output instead of two;
//  - row passes on 4-row (4-warp) blocks: a shorter last wave than 8.
// CB = 32 (PC_TUNE_COLS32): 512 threads, a warp's 32 words are one whole 128-byte line where 16 columns touch two halves. The
// B200 pays by the line: the same pass on 8 columns costs it +4.4 us at 128 rows. 8 blocks a row: uneven for few rows.
// The u32 transforms (fwd / inv) and the rescale's NTT (cols_rs_d) run these passes.
template <class T>
__device__ __forceinline__ T* boff(T* p, uint32_t bytes) {
    return (T*)((uint64_t)p + (uint64_t)bytes);
}
// (w[i], ws[i]) on the ALU-addressed path
__device__ __forceinline__ uint2 tw2(const uint32_t* w, const uint32_t* ws, uint32_t i) {
    uint2 r;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(r.x) : "l"(boff(w, i << 2)));
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(r.y) : "l"(boff(ws, i << 2)));
    return r;
}
// (w[i], ws[i]) and (w[i + 1], ws[i + 1]) as (x, y) and (z, w), i even
__device__ __forceinline__ uint4 tw4(const uint32_t* w, const uint32_t* ws, uint32_t i) {
    uint4 r;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.z) : "l"(boff(w, i << 2)));
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(r.y), "=r"(r.w) : "l"(boff(ws, i << 2)));
    return r;
}
// a forward word below 16p (L = 2) / 4p (L = 1) as its residue, conditional subtractions only
template <int L>
__device__ __forceinline__ uint32_t canon_sub(uint32_t x, uint32_t p, uint32_t p2, uint32_t p4, uint32_t p8) {
    if constexpr (L == 2) {
        x = min(x, x - p8);
        x = min(x, x - p4);
    }
    x = min(x, x - p2);
    return min(x, x - p);
}

template <int L, int CB = 16>
__global__ void __launch_bounds__(16 * CB) ntt_fwd_cols_d(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[256 * CB];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x % CB, q = threadIdx.x / CB;
    const int pid = T.rprime[row];
#pragma unroll
    for (int k = 0; k < 256; k += 16 * CB)
        if (16 * CB <= 256 || threadIdx.x < 256)
            st[k + threadIdx.x] = tw2((const W*)T.fw + (size_t)pid * N, (const W*)T.fws + (size_t)pid * N, k + threadIdx.x);
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * CB + c;
    const W* const in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + blockIdx.x * CB + c : a;
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    W x[16];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *boff(in, ((q + 16 * j) * 256) << 2);
    for (int m = 1; m < T.snum; ++m) {
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = add<W>(x[j], in[m * T.sstride + (q + 16 * j) * 256], p);
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {  // m = 1..8
        const int h = 8 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, sg + 1);
            }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) s[(q + 16 * j) * CB + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = s[(16 * q + u) * CB + c];
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {  // m = 16..128
        const int h = 8 >> sg, m = 16 << sg;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 4) * q + u / (2 * h)];
                ct_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2, p8, sg + 5);
            }
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) *boff(a, ((16 * q + u) * 256) << 2) = x[u];
}

// (w x mod p, its Shoup companion floor(wx 2^32 / p)) for a canonical twiddle w and a scalar x with companion xs:
// the companion from mu = floor(2^64 / p) (an estimate that is exact or one short) and one correction, no division
__device__ __forceinline__ uint2 fold_scalar(uint32_t w, uint32_t x, uint32_t xs, uint32_t p, uint64_t mu) {
    const uint32_t wn = mul_shoup<uint32_t>(w, x, xs, p);
    uint32_t est = (uint32_t)__umul64hi((uint64_t)wn << 32, mu);
    const uint32_t r = 0u - est * p;  // wn 2^32 - est p, exactly (it is below 2p < 2^32)
    if (r >= p) ++est;
    return make_uint2(wn, est);
}

// the diet row passes run 4 rows (warps) per block: finer blocks, a shorter last wave (-3..-15 % on the pass)
constexpr int ROWS_D = 4;
// MODE & 1: the next launch may start while this pass runs (PC_TUNE_PDL_MORE); MODE & ROWS_EXT: a kernel of its own reads NTT_TRIG and
// the grouped outputs (NttArgs.eouts), so that the pass every transform runs does not carry them (they cost it registers, some
// variants a spill, and the token 0.9 %); EACH: NttArgs.epi 4; LIN: NttArgs.epi 5
// VEC (PC_TUNE_ROWS_TAB v, w; same words): a lane's 8 output words, and the output step's x (epi 1 and 3, one x row), as one
// 256-bit access, whole sectors (ld8w); VEC 1: the x row asked into L1 at the start (lanes 0-7, a line each), read after the
// butterflies; VEC 2: x read into registers at the start, with the words. x: ntt_fwd_rows_d2 below
constexpr int ROWS_EXT = 2;
template <int L, int OCC = 10, int MODE = 0, bool EACH = false, bool LIN = false, int VEC = 0>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ntt_fwd_rows_d(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[ROWS_D][256 + 8];
    if constexpr ((MODE & 1) != 0) pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R = blockIdx.x * ROWS_D + wp;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    W x[8];
    if constexpr ((MODE & ROWS_EXT) != 0)
        if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP
    if (T.chunk & NTT_PF) tw_prefetch(w, ws, R, lane);
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = *boff(a, (lane + 32 * j) << 2);
    constexpr bool VX = VEC != 0 && !EACH && !LIN;
    const bool vx = VX && (T.epi == 1 || T.epi == 3) && T.xnum == 1;  // the output step VEC takes
    const W* const xr = VX ? (const W*)T.ex + (size_t)T.roff[row] * N + R * 256 : nullptr;
    W xe[8];
    if constexpr (VX) {
        if constexpr (VEC == 1) {
            if (vx && lane < 8) pf_l1(xr + 32 * lane);
        } else if (vx) ld8w(xr + 8 * lane, xe);
    }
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
    W* const tb = s[wp];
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
    if (T.epi) {
        const size_t r = (size_t)T.roff[row] * N + R * 256 + 8 * lane;
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        if constexpr (EACH) {
            // (T itself stays as it is: a parameter written to is copied to the stack, and every field read from there)
            const int c = (T.erow0 + row) / T.erows;
            W* const o = (W*)T.eouts[c] + r;
            const W* const ex = (const W*)T.eouts[4 + c] + r;
            muladd4<W>(o, ex, x, sc, scs, p);
            muladd4<W>(o + 4, ex + 4, x + 4, sc, scs, p);
            return;
        }
        if constexpr (LIN) {
            lin4<W>(T, row, pid, r, x, sc, scs, p);
            lin4<W>(T, row, pid, r + 4, x + 4, sc, scs, p);
            return;
        }
        W* eo = (W*)T.eout;
        if constexpr ((MODE & ROWS_EXT) != 0) eo = epi_out<W>(T, row);
        if constexpr (VX) {
            if (vx) {
                if constexpr (VEC == 1) ld8w(xr + 8 * lane, xe);
                W y[8];
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    y[u] = T.epi == 3 ? add<W>(mul_shoup<W>(xe[u], sc, scs, p), x[u], p) : mul_shoup<W>(sub<W>(xe[u], x[u], p), sc, scs, p);
                st8w(eo + r, y);
                return;
            }
        }
        epi4<W>(T, eo, r, x, sc, scs, p);
        epi4<W>(T, eo, r + 4, x + 4, sc, scs, p);
        return;
    }
    if constexpr (VEC != 0) {
        st8w(a + 8 * lane, x);
        return;
    }
    store4<W>(boff(a, (8 * lane) << 2), x[0], x[1], x[2], x[3]);
    store4<W>(boff(a, (8 * lane + 4) << 2), x[4], x[5], x[6], x[7]);
}

// PC_TUNE_ROWS_TAB x: ntt_fwd_rows_d with two rows a warp (R and R + 128, half the blocks), the second's words and x asked into L1
// before the first's work (twice the bytes on their way a warp, no register more); a copy, so that the pass above stays as it was
template <int L, int OCC = 10, int MODE = 0, bool EACH = false, bool LIN = false, int VEC = 1>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ntt_fwd_rows_d2(NttArgs T) {
    constexpr int TWO = 2;
    using W = uint32_t;
    __shared__ W s[ROWS_D][256 + 8];
    if constexpr ((MODE & 1) != 0) pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R0 = blockIdx.x * ROWS_D + wp;
    const size_t rb = (size_t)T.roff[row] * N;  // before the wait, as the row's address always was
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    if constexpr ((MODE & ROWS_EXT) != 0)
        if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP
    if (T.chunk & NTT_PF) tw_prefetch(w, ws, R0, lane);
    pdl_wait();
    constexpr bool VX = VEC != 0 && !EACH && !LIN;
    const bool vx = VX && (T.epi == 1 || T.epi == 3) && T.xnum == 1;  // the output step VEC takes
    if constexpr (TWO == 2) {  // the second row's words (and x) into L1 now: their round trip under the first row's work
        const size_t r1 = rb + (R0 + 128) * 256;
        if (lane < 8) pf_l1((const W*)T.base + r1 + 32 * lane);
        else if (vx && lane < 16) pf_l1((const W*)T.ex + r1 + 32 * (lane - 8));
    }
#pragma unroll 1
    for (int h = 0; h < TWO; ++h) {
    if (h) __syncwarp();  // the first row's transpose is read: its place takes the second's
    const uint32_t R = R0 + 128 * h;
    W* const a = (W*)T.base + rb + R * 256;
    W x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = *boff(a, (lane + 32 * j) << 2);
    const W* const xr = VX ? (const W*)T.ex + rb + R * 256 : nullptr;
    W xe[8];
    if constexpr (VX) {
        if constexpr (VEC == 1) {
            if (vx && lane < 8) pf_l1(xr + 32 * lane);
        } else if (vx) ld8w(xr + 8 * lane, xe);
    }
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
    W* const tb = s[wp];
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
    if (T.epi) {
        const size_t r = (size_t)T.roff[row] * N + R * 256 + 8 * lane;
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        if constexpr (EACH) {
            // (T itself stays as it is: a parameter written to is copied to the stack, and every field read from there)
            const int c = (T.erow0 + row) / T.erows;
            W* const o = (W*)T.eouts[c] + r;
            const W* const ex = (const W*)T.eouts[4 + c] + r;
            muladd4<W>(o, ex, x, sc, scs, p);
            muladd4<W>(o + 4, ex + 4, x + 4, sc, scs, p);
            continue;
        }
        if constexpr (LIN) {
            lin4<W>(T, row, pid, r, x, sc, scs, p);
            lin4<W>(T, row, pid, r + 4, x + 4, sc, scs, p);
            continue;
        }
        W* eo = (W*)T.eout;
        if constexpr ((MODE & ROWS_EXT) != 0) eo = epi_out<W>(T, row);
        if constexpr (VX) {
            if (vx) {
                if constexpr (VEC == 1) ld8w(xr + 8 * lane, xe);
                W y[8];
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    y[u] = T.epi == 3 ? add<W>(mul_shoup<W>(xe[u], sc, scs, p), x[u], p) : mul_shoup<W>(sub<W>(xe[u], x[u], p), sc, scs, p);
                st8w(eo + r, y);
                continue;
            }
        }
        epi4<W>(T, eo, r, x, sc, scs, p);
        epi4<W>(T, eo, r + 4, x + 4, sc, scs, p);
        continue;
    }
    if constexpr (VEC != 0) {
        st8w(a + 8 * lane, x);
        continue;
    }
    store4<W>(boff(a, (8 * lane) << 2), x[0], x[1], x[2], x[3]);
    store4<W>(boff(a, (8 * lane + 4) << 2), x[4], x[5], x[6], x[7]);
    }
}

// DEP: a dependent launch itself (PC_TUNE_PDL_MORE, PC_TUNE_DEP); VEC: a lane's 8 input words (of each summed row) as one 256-bit
// load, whole sectors (PC_TUNE_ROWS_TAB v, w; same words)
template <int L, int OCC = 10, bool DEP = false, int VEC = 0>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ntt_inv_rows_d(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[ROWS_D][256 + 8];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R = blockIdx.x * ROWS_D + wp;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const W* const in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + R * 256 : a;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    W x[8];
    if (T.chunk & NTT_PF) tw_prefetch(w, ws, R, lane);
    if constexpr (DEP) pdl_wait();
    if constexpr (VEC != 0) {
        ld8w(in + 8 * lane, x);
        for (int j = 1; j < T.snum; ++j) {
            W y[8];
            ld8w(in + 8 * lane + j * T.sstride, y);
#pragma unroll
            for (int u = 0; u < 8; ++u) x[u] = add<W>(x[u], y[u], p);
        }
    } else {
        const V4<W> v0 = load4_sum<W>(in + 8 * lane, T.snum, T.sstride, p), v1 = load4_sum<W>(in + 8 * lane + 4, T.snum, T.sstride, p);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[u] = v0.v[u];
            x[4 + u] = v1.v[u];
        }
    }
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
    W* const tb = s[wp];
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
#pragma unroll
    for (int j = 0; j < 8; ++j) *boff(a, (lane + 32 * j) << 2) = x[j];
}

// PC_TUNE_ROWS_TAB x: ntt_inv_rows_d with two rows a warp (R and R + 128, half the blocks), the second's asked into L1 first; a copy
template <int L, int OCC = 10, bool DEP = false, int VEC = 1>
__global__ void __launch_bounds__(32 * ROWS_D, OCC) ntt_inv_rows_d2(NttArgs T) {
    constexpr int TWO = 2;
    using W = uint32_t;
    __shared__ W s[ROWS_D][256 + 8];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint32_t R0 = blockIdx.x * ROWS_D + wp;
    W* const a0 = (W*)T.base + (size_t)T.roff[row] * N;  // before the wait, as the row's address always was
    const W* const in0 = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N : a0;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    if (T.chunk & NTT_PF) tw_prefetch(w, ws, R0, lane);
    if constexpr (DEP) pdl_wait();
    if constexpr (TWO == 2)  // the second row's words into L1 now (the first source row)
        if (lane < 8) pf_l1(in0 + (R0 + 128) * 256 + 32 * lane);
#pragma unroll 1
    for (int h = 0; h < TWO; ++h) {
    if (h) __syncwarp();  // the first row's transpose is read: its place takes the second's
    const uint32_t R = R0 + 128 * h;
    W* const a = a0 + R * 256;
    const W* const in = in0 + R * 256;
    W x[8];
    if constexpr (VEC != 0) {
        ld8w(in + 8 * lane, x);
        for (int j = 1; j < T.snum; ++j) {
            W y[8];
            ld8w(in + 8 * lane + j * T.sstride, y);
#pragma unroll
            for (int u = 0; u < 8; ++u) x[u] = add<W>(x[u], y[u], p);
        }
    } else {
        const V4<W> v0 = load4_sum<W>(in + 8 * lane, T.snum, T.sstride, p), v1 = load4_sum<W>(in + 8 * lane + 4, T.snum, T.sstride, p);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[u] = v0.v[u];
            x[4 + u] = v1.v[u];
        }
    }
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
    W* const tb = s[wp];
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
#pragma unroll
    for (int j = 0; j < 8; ++j) *boff(a, (lane + 32 * j) << 2) = x[j];
    }
}

template <int L, int CB = 16>
__global__ void __launch_bounds__(16 * CB) ntt_inv_cols_d(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[256 * CB];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x % CB, q = threadIdx.x / CB;
    const int pid = T.rprime[row];
#pragma unroll
    for (int k = 0; k < 256; k += 16 * CB)
        if (16 * CB <= 256 || threadIdx.x < 256)
            st[k + threadIdx.x] = tw2((const W*)T.iw + (size_t)pid * N, (const W*)T.iws + (size_t)pid * N, k + threadIdx.x);
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * CB + c;
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W ni = T.es ? ((const W*)T.es)[row] : ((const W*)T.ninv)[pid], nis = T.es ? ((const W*)T.ess)[row] : ((const W*)T.ninvs)[pid];
    __shared__ uint2 swn;  // (w ni, companion) of the last stage's twiddle w = iw[1]
    if (threadIdx.x == 0) swn = fold_scalar(((const W*)T.iw)[(size_t)pid * N + 1], ni, nis, p, T.pr[pid].mu_lo);
    W x[16];
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = *boff(a, ((16 * q + u) * 256) << 2);
    __syncthreads();
#pragma unroll
    for (int sg = 3; sg >= 0; --sg) {  // m = 128..16
        const int h = 8 >> sg, m = 16 << sg;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 4) * q + u / (2 * h)];
                gs_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2);
            }
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) s[(16 * q + u) * CB + c] = x[u];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = s[(q + 16 * j) * CB + c];
#pragma unroll
    for (int sg = 3; sg >= 1; --sg) {  // m = 8..2
        const int h = 8 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                gs_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2);
            }
    }
    {  // m = 1 (one twiddle w for the block) with N^-1 (or the row scalar) folded: (u + v) ni, (u - v) (w ni)
        const uint2 wn = swn;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const W u = x[j], v = x[j + 8];
            x[j] = mul_shoup<W>(gs_sum<W, L>(u, v, p, p2), ni, nis, p);
            x[j + 8] = mul_shoup<W>(gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) *boff(a, ((q + 16 * j) * 256) << 2) = x[j];
}

// ntt_fwd_cols8 / ntt_inv_cols8 at u32 with staged twiddles (pairs 1..255 in shared memory before the wait) and ALU
// addressing: the short chunks' column passes, the same layouts and stages
template <int L>
__global__ void __launch_bounds__(256) ntt_fwd_cols8_d(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[256 * 8];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x & 7, q = threadIdx.x >> 3, lo = q & 3, hi = q >> 2;
    const int pid = T.rprime[row];
    st[threadIdx.x] = tw2((const W*)T.fw + (size_t)pid * N, (const W*)T.fws + (size_t)pid * N, threadIdx.x);
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * 8 + c;
    const W* const in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + blockIdx.x * 8 + c : a;
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    W x[8];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = *boff(in, ((q + 32 * j) * 256) << 2);
    for (int m = 1; m < T.snum; ++m) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = add<W>(x[j], in[m * T.sstride + (q + 32 * j) * 256], p);
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < 3; ++sg) {  // m = 1, 2, 4
        const int h = 4 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, sg + 1);
            }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) s[(q + 32 * j) * 8 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[(lo + 4 * j + 32 * hi) * 8 + c];
#pragma unroll
    for (int sg = 0; sg < 3; ++sg) {  // m = 8, 16, 32
        const int h = 4 >> sg, m = 8 << sg;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + (m >> 3) * hi + j / (2 * h)];
                ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, sg + 4);
            }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) s[(lo + 4 * j + 32 * hi) * 8 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] = s[(8 * q + u) * 8 + c];
#pragma unroll
    for (int sg = 0; sg < 2; ++sg) {  // m = 64, 128
        const int h = 2 >> sg, m = 64 << sg;
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 5) * q + u / (2 * h)];
                ct_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2, p8, sg + 7);
            }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) *boff(a, ((8 * q + u) * 256) << 2) = x[u];
}

template <int L>
__global__ void __launch_bounds__(256) ntt_inv_cols8_d(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[256 * 8];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x & 7, q = threadIdx.x >> 3, lo = q & 3, hi = q >> 2;
    const int pid = T.rprime[row];
    st[threadIdx.x] = tw2((const W*)T.iw + (size_t)pid * N, (const W*)T.iws + (size_t)pid * N, threadIdx.x);
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * 8 + c;
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W ni = T.es ? ((const W*)T.es)[row] : ((const W*)T.ninv)[pid], nis = T.es ? ((const W*)T.ess)[row] : ((const W*)T.ninvs)[pid];
    __shared__ uint2 swn;
    if (threadIdx.x == 0) swn = fold_scalar(((const W*)T.iw)[(size_t)pid * N + 1], ni, nis, p, T.pr[pid].mu_lo);
    W x[8];
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] = *boff(a, ((8 * q + u) * 256) << 2);
    __syncthreads();
#pragma unroll
    for (int sg = 1; sg >= 0; --sg) {  // m = 128, 64
        const int h = 2 >> sg, m = 64 << sg;
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 5) * q + u / (2 * h)];
                gs_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2);
            }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) s[(8 * q + u) * 8 + c] = x[u];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[(lo + 4 * j + 32 * hi) * 8 + c];
#pragma unroll
    for (int sg = 2; sg >= 0; --sg) {  // m = 32, 16, 8
        const int h = 4 >> sg, m = 8 << sg;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + (m >> 3) * hi + j / (2 * h)];
                gs_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2);
            }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) s[(lo + 4 * j + 32 * hi) * 8 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = s[(q + 32 * j) * 8 + c];
#pragma unroll
    for (int sg = 2; sg >= 1; --sg) {  // m = 4, 2
        const int h = 4 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                gs_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2);
            }
    }
    {  // m = 1 with N^-1 (or the row scalar) folded
        const uint2 wn = swn;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const W u = x[j], v = x[j + 4];
            x[j] = mul_shoup<W>(gs_sum<W, L>(u, v, p, p2), ni, nis, p);
            x[j + 4] = mul_shoup<W>(gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) *boff(a, ((q + 32 * j) * 256) << 2) = x[j];
}

// ---------------------------------------------------------------- u32 row passes as 16 x 16 (PC_TUNE_ROWS16, for sm_100)
// The row passes above spend 5.5 products and most of their instructions per word on what saves reads or shared memory:
// two factors per twiddle in the last three stages, lane-pair shuffles and their selects. Where reads are cheap the row
// runs as the column pass does: 16 threads a row, 4 stages in registers, one transpose, 4 stages in registers: 4
// products per word and no shuffle. The first four stages' 15 twiddle pairs of a row are staged in shared memory before
// the wait; of the last four stages (m = 4096 << g) those with g < TW read their full twiddles, the others take the two
// factors U V (TW = 4: all read, 480 KB a row of a prime; 3: 224 KB; 2: 96 KB).
// A row's 16 threads share a warp (two rows a warp), so no block barrier; the transpose keeps element e at e + (e >> 4),
// rows 272 words apart: both sides touch 32 different banks.
constexpr int ROWS_Q = 8;                 // rows per block
constexpr int QPAD = 256 + 16;            // words between two rows' transposes
__device__ __forceinline__ void stage_tw16(uint2* st, const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q) {
    // pair k = 2^g + i (1 <= k < 16) is stage m = 256 << g, group i of row R: table index (256 + R) 2^g + i
    if (q) st[q] = tw2(w, ws, ((255 + R) << (31 - __clz((int)q))) + q);
}
// the 2^G pairs of thread q in the stage m = 4096 << G of row R (t, or its factor V with U in u)
template <int G, bool FULL>
__device__ __forceinline__ void load_tw16(const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q, uint32_t (&t)[1 << G], uint32_t (&ts)[1 << G], uint2& u) {
    const uint32_t m = (4096u << G) + (R << (4 + G)), i = (q << G) + (FULL ? m : 0u);
    if constexpr (!FULL) u = tw2(w, ws, m);
    if constexpr (G == 3) {
        const V4<uint32_t> a = ldg4<uint32_t>(boff(w, i << 2)), b = ldg4<uint32_t>(boff(w, (i + 4) << 2));
        const V4<uint32_t> c = ldg4<uint32_t>(boff(ws, i << 2)), d = ldg4<uint32_t>(boff(ws, (i + 4) << 2));
#pragma unroll
        for (int k = 0; k < 4; ++k) t[k] = a.v[k], t[k + 4] = b.v[k], ts[k] = c.v[k], ts[k + 4] = d.v[k];
    } else {
        ldtw<uint32_t, 1 << G>(boff(w, i << 2), t);
        ldtw<uint32_t, 1 << G>(boff(ws, i << 2), ts);
    }
}
template <int L, int G, bool FULL>
__device__ __forceinline__ void ct_stage16(uint32_t (&x)[16], const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q, uint32_t p, uint32_t p2, uint32_t p8) {
    constexpr int h = 8 >> G;
    uint32_t t[1 << G], ts[1 << G];
    uint2 u{};
    load_tw16<G, FULL>(w, ws, R, q, t, ts, u);
#pragma unroll
    for (int e = 0; e < 16; ++e)
        if ((e & h) == 0) {
            const int k = e / (2 * h);
            const uint32_t y = FULL ? mul_lz<uint32_t, L>(x[e + h], t[k], ts[k], p) : mul_uv<uint32_t, L>(x[e + h], u.x, u.y, t[k], ts[k], p);
            ct_t<uint32_t, L>(x[e], x[e + h], y, p, p2, p8, 13 + G);
        }
}
template <int L, int G, bool FULL>
__device__ __forceinline__ void gs_stage16(uint32_t (&x)[16], const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q, uint32_t p, uint32_t p2) {
    constexpr int h = 8 >> G;
    uint32_t t[1 << G], ts[1 << G];
    uint2 u{};
    load_tw16<G, FULL>(w, ws, R, q, t, ts, u);
#pragma unroll
    for (int e = 0; e < 16; ++e)
        if ((e & h) == 0) {
            const int k = e / (2 * h);
            const uint32_t a = x[e], b = x[e + h], d = gs_dif<uint32_t, L>(a, b, p, p2);
            x[e] = gs_sum<uint32_t, L>(a, b, p, p2);
            x[e + h] = FULL ? mul_lz<uint32_t, L>(d, t[k], ts[k], p) : mul_uv<uint32_t, L>(d, u.x, u.y, t[k], ts[k], p);
        }
}

template <int L, int TW>
__global__ void __launch_bounds__(16 * ROWS_Q) ntt_fwd_rows_q(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[ROWS_Q * QPAD];
    __shared__ uint2 st[ROWS_Q * 16];
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R = blockIdx.x * ROWS_Q + r;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const int pid = T.rprime[row];
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    uint2* const stw = st + 16 * r;
    stage_tw16(stw, w, ws, R, q);
    W x[16];
    if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *boff(a, (q + 16 * j) << 2);
    __syncwarp();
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
    W* const tb = s + QPAD * r;
#pragma unroll
    for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
    ct_stage16<L, 0, (TW > 0)>(x, w, ws, R, q, p, p2, p8);
    ct_stage16<L, 1, (TW > 1)>(x, w, ws, R, q, p, p2, p8);
    ct_stage16<L, 2, (TW > 2)>(x, w, ws, R, q, p, p2, p8);
    ct_stage16<L, 3, (TW > 3)>(x, w, ws, R, q, p, p2, p8);
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = canon_sub<L>(x[u], p, p2, p4, p8);
    if (T.epi) {
        const size_t at = (size_t)T.roff[row] * N + R * 256 + 16 * q;
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        W* const eo = epi_out<W>(T, row);
#pragma unroll
        for (int u = 0; u < 16; u += 4) epi4<W>(T, eo, at + u, x + u, sc, scs, p);
        return;
    }
#pragma unroll
    for (int u = 0; u < 16; u += 4) store4<W>(boff(a, (16 * q + u) << 2), x[u], x[u + 1], x[u + 2], x[u + 3]);
}

template <int L, int TW>
__global__ void __launch_bounds__(16 * ROWS_Q) ntt_inv_rows_q(NttArgs T) {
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
    for (int u = 0; u < 16; u += 4) {
        const V4<W> v = load4_sum<W>(in + 16 * q + u, T.snum, T.sstride, p);
#pragma unroll
        for (int k = 0; k < 4; ++k) x[u + k] = v.v[k];
    }
    gs_stage16<L, 3, (TW > 3)>(x, w, ws, R, q, p, p2);
    gs_stage16<L, 2, (TW > 2)>(x, w, ws, R, q, p, p2);
    gs_stage16<L, 1, (TW > 1)>(x, w, ws, R, q, p, p2);
    gs_stage16<L, 0, (TW > 0)>(x, w, ws, R, q, p, p2);
    W* const tb = s + QPAD * r;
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
// the row pass of a chunk of m rows as 16 x 16 when the card's choice says so (false: the caller's kernel runs)
template <int L, bool INV>
bool launch_rows_q(const NttArgs& b, int m, cudaStream_t s) {
    const Tune& t = tune();
    if (t.rows16 < 2 || m < t.rows16_min) return false;
    const dim3 g(256 / ROWS_Q, m);
    auto go = [&](void (*k)(NttArgs)) {
        if constexpr (INV) k<<<g, 16 * ROWS_Q, 0, s>>>(b);
        else launch_pdl_t(k, g, 16 * ROWS_Q, s, b);
    };
    if constexpr (INV) go(t.rows16 == 2 ? ntt_inv_rows_q<L, 2> : t.rows16 == 3 ? ntt_inv_rows_q<L, 3> : ntt_inv_rows_q<L, 4>);
    else go(t.rows16 == 2 ? ntt_fwd_rows_q<L, 2> : t.rows16 == 3 ? ntt_fwd_rows_q<L, 3> : ntt_fwd_rows_q<L, 4>);
    return true;
}

// the whole transform of a small chunk in one launch (ntt_cluster.cuh, included below)
template <int L, bool INV>
bool launch_cluster(const NttArgs& b, int m, cudaStream_t s);
// one pass with quotients in doubles (ntt_fp.cuh, included below); PASS as PC_TUNE_NTT_FP_AT; false: the caller's kernel runs
template <int PASS>
bool launch_fp(const NttArgs& b, int m, cudaStream_t s);
// the row pass of two halves with the same primes (ntt_pair.cuh, included below); false: the caller's kernel runs
template <int L, bool INV>
bool launch_pair(const NttArgs& b, int m, cudaStream_t s);
// the row pass as 16 x 16 with bulk copies (ntt_bulk.cuh, included below); false: the caller's kernel runs
template <int L, bool INV>
bool launch_rows_b(const NttArgs& b, int m, cudaStream_t s);
// the row pass PC_TUNE_ROWS_TAB names (kernel k > 1: bulk or 16 x 16; ntt_bulk.cuh); false: the caller's kernel runs
template <int L, bool INV>
bool launch_rows_k(const NttArgs& b, int m, cudaStream_t s, int k);

// Chunks of at most this many rows run their column passes on 8-column blocks.
constexpr int COLS8_MAX = 9;

// the row passes of a chunk of m rows alone (u32)
template <int L, int MODE>
void fwd_rows_d(const NttArgs& b, dim3 g, cudaStream_t s, int vec = 0) {
    const Tune& t = tune();
    if (vec == 1) return launch_pdl_t(t.pdl_more & 2 ? ntt_fwd_rows_d<L, 10, MODE | 1, false, false, 1> : ntt_fwd_rows_d<L, 10, MODE, false, false, 1>, g, 32 * ROWS_D, s, b);
    if (vec == 2) return launch_pdl_t(t.pdl_more & 2 ? ntt_fwd_rows_d<L, 10, MODE | 1, false, false, 2> : ntt_fwd_rows_d<L, 10, MODE, false, false, 2>, g, 32 * ROWS_D, s, b);
    if (vec == 3)  // two rows a warp: half the blocks
        return launch_pdl_t(t.pdl_more & 2 ? ntt_fwd_rows_d2<L, 10, MODE | 1> : ntt_fwd_rows_d2<L, 10, MODE>, dim3(g.x / 2, g.y), 32 * ROWS_D, s, b);
    if (t.rows_occ == 12) launch_pdl_t(ntt_fwd_rows_d<L, 12, MODE>, g, 32 * ROWS_D, s, b);
    else if (t.rows_occ == 14) launch_pdl_t(ntt_fwd_rows_d<L, 14, MODE>, g, 32 * ROWS_D, s, b);
    else if (t.pdl_more & 2) launch_pdl_t(ntt_fwd_rows_d<L, 10, MODE | 1>, g, 32 * ROWS_D, s, b);
    else launch_pdl_t(ntt_fwd_rows_d<L, 10, MODE>, g, 32 * ROWS_D, s, b);
}
// the 256-bit accesses of PC_TUNE_ROWS_TAB v, w need every row they touch 32-byte aligned (else the pass without them)
inline bool rows_vec_ok(const NttArgs& b) {
    auto al = [](const void* q) { return ((uintptr_t)q & 31) == 0; };
    if (!al(b.base) || !al(b.src) || !al(b.ex) || !al(b.eout) || (b.sstride & 7) || (b.xstride & 7)) return false;
    for (int i = 0; i < 8; ++i)
        if (!al(b.eouts[i])) return false;
    return true;
}
// the same pass for a caller that takes no PC_TUNE_ROWS_OCC (rescale.cuh)
template <int L>
void fwd_rows_x(const NttArgs& b, int m, cudaStream_t s) {
    launch_pdl_t(b.chunk & NTT_TRIG ? ntt_fwd_rows_d<L, 10, ROWS_EXT> : ntt_fwd_rows_d<L>, dim3(256 / ROWS_D, m), 32 * ROWS_D, s, b);
}
// the 16 x 16 passes with 4-byte accesses through two transposes and one twiddle table (ntt_rows_t.cuh, included below); false:
// another kernel runs
template <int L, bool INV>
bool launch_rows_t(const NttArgs& b, int m, cudaStream_t s, int k);
template <int L>
void fwd_rows_pass(const NttArgs& b, int m, cudaStream_t s) {
    const dim3 g(256 / ROWS_D, m);
    if (L == 2 && launch_fp<2>(b, m, s)) return;
    const int k = rows_tab_pick(tune(), b.epi ? 2 : 0, m);
    if (k >= 11 && launch_rows_t<L, false>(b, m, s, k)) return;  // t, u, s
    if (k >= 8 && rows_vec_ok(b)) {  // v, w, x: the diet pass with 256-bit accesses
        if (b.erows > 0 || (b.chunk & NTT_TRIG)) fwd_rows_d<L, ROWS_EXT>(b, g, s, k - 7);
        else fwd_rows_d<L, 0>(b, g, s, k - 7);
        return;
    }
    if (k > 1 ? launch_rows_k<L, false>(b, m, s, k)
              : !k && (launch_rows_b<L, false>(b, m, s) || launch_rows_q<L, false>(b, m, s) || launch_pair<L, false>(b, m, s))) return;
    if (b.erows > 0 || (b.chunk & NTT_TRIG)) fwd_rows_d<L, ROWS_EXT>(b, g, s);
    else fwd_rows_d<L, 0>(b, g, s);
}
template <int L>
void inv_rows_pass(const NttArgs& b, int m, cudaStream_t s) {
    const Tune& t = tune();
    const dim3 g(256 / ROWS_D, m);
    const DepLaunch dep(t.dep & 2);
    auto go = [&](void (*k)(NttArgs)) { k<<<g, 32 * ROWS_D, 0, s>>>(b); };
    const int k = rows_tab_pick(t, 1, m);
    if (launch_fp<4>(b, m, s)) {}
    else if (k == 10 && rows_vec_ok(b)) {  // x: two rows a warp, half the blocks
        const dim3 g2(g.x / 2, m);
        if (t.pdl_more & 1) launch_pdl_t(ntt_inv_rows_d2<L, 10, true>, g2, 32 * ROWS_D, s, b);
        else if (t.dep & 2) ntt_inv_rows_d2<L, 10, true><<<g2, 32 * ROWS_D, 0, s>>>(b);
        else ntt_inv_rows_d2<L, 10, false><<<g2, 32 * ROWS_D, 0, s>>>(b);
    }
    else if ((k == 8 || k == 9) && rows_vec_ok(b)) {  // v, w: the diet pass with 256-bit loads (the same kernel for both)
        if (t.pdl_more & 1) launch_pdl_t(ntt_inv_rows_d<L, 10, true, 1>, g, 32 * ROWS_D, s, b);
        else go(t.dep & 2 ? ntt_inv_rows_d<L, 10, true, 1> : ntt_inv_rows_d<L, 10, false, 1>);
    }
    else if (k >= 11 && launch_rows_t<L, true>(b, m, s, k)) {}  // t, u, s
    else if (k > 1 ? launch_rows_k<L, true>(b, m, s, k)
                   : !k && (launch_rows_b<L, true>(b, m, s) || launch_rows_q<L, true>(b, m, s) || launch_pair<L, true>(b, m, s))) {}
    else if (t.rows_occ == 12) go(t.dep & 2 ? ntt_inv_rows_d<L, 12, true> : ntt_inv_rows_d<L, 12>);
    else if (t.rows_occ == 14) go(t.dep & 2 ? ntt_inv_rows_d<L, 14, true> : ntt_inv_rows_d<L, 14>);
    else if (t.pdl_more & 1) launch_pdl_t(ntt_inv_rows_d<L, 10, true>, g, 32 * ROWS_D, s, b);
    else go(t.dep & 2 ? ntt_inv_rows_d<L, 10, true> : ntt_inv_rows_d<L>);
}

// NttArgs.epi 4 (at most 4 ciphertexts, each with its own output and x; u32) has one row pass, of its own, so that the others
// stay as they are without it
inline bool epi_each_ok(const NttArgs& T) {
    if (T.erows <= 0 || T.erow0 < 0 || (T.erow0 + T.nrows - 1) / T.erows >= 4 || !T.es || !T.ess || T.xnum > 1) return false;
    for (int c = T.erow0 / T.erows; c <= (T.erow0 + T.nrows - 1) / T.erows; ++c)
        if (!T.eouts[c] || !T.eouts[4 + c]) return false;
    return true;
}
template <int L>
void fwd_rows_each(const NttArgs& b, int m, cudaStream_t s) {
    launch_pdl_t(ntt_fwd_rows_d<L, 10, 0, true>, dim3(256 / ROWS_D, m), 32 * ROWS_D, s, b);
}
// NttArgs.epi 5 (one output, x and d; u32) likewise
inline bool epi_lin_ok(const NttArgs& T) {
    return T.erows <= 0 && T.eout && T.ex && T.es && T.ess && !T.eouts[0] == !T.eouts[1] && T.erow0 >= 0 && T.xnum <= 2;
}
template <int L>
bool launch_lin_t(const NttArgs& b, int m, cudaStream_t s);  // ntt_lin_t.cuh, included below; false: the kernel here runs
template <int L>
void fwd_rows_lin(const NttArgs& b, int m, cudaStream_t s) {
    if (launch_lin_t<L>(b, m, s)) return;
    launch_pdl_t(ntt_fwd_rows_d<L, 10, 0, false, true>, dim3(256 / ROWS_D, m), 32 * ROWS_D, s, b);
}
// the forward column pass alone, integer butterflies
template <int L>
void fwd_cols_int(const NttArgs& b, int m, cudaStream_t s) {
    if (m <= tune().cols8_max) launch_pdl(ntt_fwd_cols8_d<L>, dim3(32, m), s, b);
    else if (cols32(m, 1)) launch_pdl_t(ntt_fwd_cols_d<L, 32>, dim3(8, m), 512, s, b);
    else launch_pdl(ntt_fwd_cols_d<L>, dim3(16, m), s, b);
}
// the inverse column pass alone (u32), after `inv_rows_pass` or a kernel that leaves the rows as it does
template <int L>
void inv_cols_pass(const NttArgs& b, int m, cudaStream_t s) {
    const Tune& t = tune();
    if (cols32(m, 2)) launch_pdl_t(ntt_inv_cols_d<L, 32>, dim3(8, m), 512, s, b);
    else if (launch_fp<8>(b, m, s)) {}
    else if (m <= (t.cols8_inv < 0 ? t.cols8_max : t.cols8_inv)) launch_pdl(ntt_inv_cols8_d<L>, dim3(32, m), s, b);
    else if (t.cols_w == 8) launch_pdl_t(ntt_inv_cols_d<L, 8>, dim3(32, m), 128, s, b);
    else if (t.cols_w == 4) launch_pdl_t(ntt_inv_cols_d<L, 4>, dim3(64, m), 64, s, b);
    else launch_pdl(ntt_inv_cols_d<L>, dim3(16, m), s, b);
}
template <class W, int L>
void fwd_chunk(const NttArgs& b, int m, cudaStream_t s) {
    if constexpr (sizeof(W) == 4) {
        if (b.epi >= 4) {
            fwd_cols_int<L>(b, m, s);
            return b.epi == 4 ? fwd_rows_each<L>(b, m, s) : fwd_rows_lin<L>(b, m, s);
        }
        if (launch_cluster<L, false>(b, m, s)) return;
        const Tune& t = tune();
        if (cols32(m, 1)) launch_pdl_t(ntt_fwd_cols_d<L, 32>, dim3(8, m), 512, s, b);
        else if (L == 2 && launch_fp<1>(b, m, s)) {}
        else if (m <= t.cols8_max) launch_pdl(ntt_fwd_cols8_d<L>, dim3(32, m), s, b);
        else if (t.cols_w == 8) launch_pdl_t(ntt_fwd_cols_d<L, 8>, dim3(32, m), 128, s, b);
        else if (t.cols_w == 4) launch_pdl_t(ntt_fwd_cols_d<L, 4>, dim3(64, m), 64, s, b);
        else launch_pdl(ntt_fwd_cols_d<L>, dim3(16, m), s, b);
        fwd_rows_pass<L>(b, m, s);
    } else {
        if (m <= COLS8_MAX) launch_pdl(ntt_fwd_cols8<W, L>, dim3(32, m), s, b);
        else launch_pdl(ntt_fwd_cols<W, L>, dim3(16, m), s, b);
        launch_pdl(ntt_fwd_rows<W, L>, dim3(32, m), s, b);
    }
}
template <class W, int L>
void inv_chunk(const NttArgs& b, int m, cudaStream_t s) {
    if constexpr (sizeof(W) == 4) {
        if (launch_cluster<L, true>(b, m, s)) return;
        inv_rows_pass<L>(b, m, s);
        inv_cols_pass<L>(b, m, s);
    } else {
        ntt_inv_rows<W, L><<<dim3(32, m), 256, 0, s>>>(b);
        if (m <= COLS8_MAX) launch_pdl(ntt_inv_cols8<W, L>, dim3(32, m), s, b);
        else launch_pdl(ntt_inv_cols<W, L>, dim3(16, m), s, b);
    }
}

template <class W>
int fwd(const NttArgs* a, cudaStream_t s) {
    if (a->epi >= 4 ? sizeof(W) != 4 || a->epi > 5 || !(a->epi == 4 ? epi_each_ok(*a) : epi_lin_ok(*a)) : a->epi < 0 || a->epi > 3 || (a->epi && ((!a->eout && a->erows <= 0) || !a->ex || !a->es || !a->ess))) return -1;
    if (a->erows > 0 && (a->erow0 < 0 || (a->erow0 + a->nrows - 1) / a->erows >= 8)) return -1;
    NttArgs b = *a;
    b.snum = a->soff ? max(a->snum, 1) : 1;
    b.xnum = max(a->xnum, 1);
    const int lz = LAZY<W, 1> ? a->lazy : 0;
    const int ch = ntt_chunk(a->chunk, a->nrows);
    if (a->nrows > ch) b.lazy &= ~NTT_HALVES;  // the halves lie in different chunks
    for (int i = 0; i < a->nrows; i += ch) {
        const int m = min(ch, a->nrows - i);
        b.roff = a->roff + i;
        b.chunk = trig(m);
        b.rprime = a->rprime + i;
        b.erow0 = a->erow0 + i;
        b.soff = a->soff ? a->soff + i : nullptr;
        if (lz >= 2) fwd_chunk<W, 2>(b, m, s);
        else if (lz) fwd_chunk<W, 1>(b, m, s);
        else fwd_chunk<W, 0>(b, m, s);
    }
    return (int)cudaGetLastError();
}
template <class W>
int inv(const NttArgs* a, cudaStream_t s) {
    if (a->epi) return -1;  // the epilogues are forward-only
    NttArgs b = *a;
    b.snum = a->soff ? max(a->snum, 1) : 1;
    const int lz = LAZY<W, 1> ? a->lazy : 0;
    const int ch = ntt_chunk(a->chunk, a->nrows);
    if (a->nrows > ch) b.lazy &= ~NTT_HALVES;  // the halves lie in different chunks
    for (int i = 0; i < a->nrows; i += ch) {
        const int m = min(ch, a->nrows - i);
        b.roff = a->roff + i;
        b.chunk = trig(m);
        b.rprime = a->rprime + i;
        b.soff = a->soff ? a->soff + i : nullptr;
        b.es = a->es ? (const W*)a->es + i : nullptr;
        b.ess = a->es ? (const W*)a->ess + i : nullptr;
        if (lz) inv_chunk<W, 1>(b, m, s);  // the inverse is the same at L = 2
        else inv_chunk<W, 0>(b, m, s);
    }
    return (int)cudaGetLastError();
}
// one column pass of every row, in place, for a kernel that holds the row pass beside it (ks_mid.cuh; u32, lazy)
inline int cols_only(const NttArgs& a, bool inverse, cudaStream_t s) {
    using W = uint32_t;
    NttArgs b = a;
    b.snum = 1, b.soff = nullptr;
    const int ch = ntt_chunk(a.chunk, a.nrows);
    if (a.nrows > ch) b.lazy &= ~NTT_HALVES;
    for (int i = 0; i < a.nrows; i += ch) {
        const int m = min(ch, a.nrows - i);
        b.roff = a.roff + i, b.rprime = a.rprime + i, b.chunk = trig();
        if (inverse) {
            b.es = a.es ? (const W*)a.es + i : nullptr, b.ess = a.es ? (const W*)a.ess + i : nullptr;
            inv_cols_pass<1>(b, m, s);
        } else if (a.lazy >= 2) fwd_cols_int<2>(b, m, s);
        else fwd_cols_int<1>(b, m, s);
    }
    return (int)cudaGetLastError();
}
}  // namespace ntt
}  // namespace pc
#include "ntt_cluster.cuh"
#include "ntt_fp.cuh"
#include "ntt_rows_t.cuh"
#include "ntt_lin_t.cuh"
#include "ntt_pair.cuh"
#include "ntt_bulk.cuh"
