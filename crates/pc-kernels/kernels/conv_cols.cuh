// A base conversion and the forward column pass of its targets in one launch (ConvNttArgs of kind 0; u32 words, lazy
// transforms; PC_TUNE_CCOLS = the most target rows of a launch that takes this path, 0 = off). The inverse transform before it
// and the forward row pass after it stay launches of their own: the targets' coefficients no longer go out to L2 and back,
// and one launch goes. Against ntt_slab.cuh: 16 columns a block as in the ordinary passes (64-byte pieces of a line, not 8 to
// 32), four targets a block, and no source is held: a warp reads its 32 coefficients of every source, makes the four
// targets' words from them (bconv_tcl.cuh's product and reduction) and leaves them in shared memory for ntt_fwd_cols_d's
// stages. The price: a job's sources are read once for each four of its targets, from L2. 74 KB a block: two on an SM of
// sm_100, one on sm_120.
#pragma once
#include "arith.cuh"
#include "bconv.cuh"
#include "ntt.cuh"
#include "tune.cuh"

namespace pc {
namespace ccols {
using W = uint32_t;
constexpr int TH = 512, CB = 16, GT = 4;  // threads, columns, targets of a block
struct Mem {
    W B[GT * 256 * CB];
    uint2 st[GT * 256];
    uint4 fr[32 * 2];        // the four targets' constants (bconv_tc.cuh)
    uint4 sk4[GT], sq[16];   // p, floor(2^48 / p), row, prime id; of each source: row, pre, companion, b
    unsigned long long rc[16];
};
#ifdef PC_HOST_EMU
__align__(16) static char cc_sm[sizeof(Mem)];
#else
extern __shared__ __align__(16) char cc_sm[];
#endif

template <class MM, int L, int EXM>
__device__ __forceinline__ void body(const BconvJob& J, const W* __restrict__ src, W* __restrict__ dst, const W* __restrict__ pool, const PrimeConst* __restrict__ pr,
                                     const W* __restrict__ fw, const W* __restrict__ fws) {
    using namespace ntt;
    using bconv::bperm;
    using bconv::mma_u8;
    Mem* const Sm = (Mem*)cc_sm;
    W* const B = Sm->B;
    uint2* const st = Sm->st;
    uint32_t* const fr = (uint32_t*)Sm->fr;
    uint4 *const sk4 = Sm->sk4, *const sq = Sm->sq;
    unsigned long long* const sh_rc = Sm->rc;
    const int t0 = blockIdx.y * GT, nt = min(GT, (int)J.ntgt - t0);
    if (nt <= 0) return;
    const int ns = (int)J.nsrc;
    const W* const P = pool + J.pool_off;
    const W* const trow = P + 3 * ns;
    const W* const tprime = trow + J.ntgt;
    const W* const M = tprime + J.ntgt;
    const W* rbw = M + ns * J.ntgt;
    while ((uintptr_t)rbw & 7) ++rbw;
    const double* const rb = (const double*)rbw;
    const W* const bmod = (const W*)(rb + ns);
    const int tid = threadIdx.x, X0 = blockIdx.x * CB;

    // ---- tables: setup constants, read before the wait
    for (int x = tid; x < 256 * nt; x += TH) {
        const size_t o = (size_t)tprime[t0 + (x >> 8)] * N;
        st[x] = tw2(fw + o, fws + o, x & 255);
    }
    if (tid < 16 * GT) {
        const int k = tid & 3, i = tid >> 2;
        const uint32_t id = k < nt ? tprime[t0 + k] : 0u, p = k < nt ? (uint32_t)pr[id].p : 1u, mu = k < nt ? (uint32_t)((1ull << 48) / p) : 0u, m8 = mu >> 8;
        if (i == 0) sk4[k] = make_uint4(p, mu, k < nt ? (uint32_t)trow[t0 + k] + J.dst_off : 0u, id);
        uint32_t w[4] = {k >= nt ? 0u : i < ns ? M[i * J.ntgt + t0 + k] : EXM && i == ns ? p - bmod[t0 + k] : 0u, 0u, 0u, 0u};
#pragma unroll
        for (int a = 1; a < 4; ++a) {
            const uint32_t r = (w[a - 1] << 8) - __umulhi(w[a - 1], m8) * p;
            w[a] = min(r, r - p);
        }
        const uint32_t l0 = bperm(w[0], w[1], 0x5140), l1 = bperm(w[2], w[3], 0x5140), h0 = bperm(w[0], w[1], 0x7362), h1 = bperm(w[2], w[3], 0x7362);
        const uint32_t o[4] = {bperm(l0, l1, 0x5410), bperm(l0, l1, 0x7632), bperm(h0, h1, 0x5410), bperm(h0, h1, 0x7632)};
#pragma unroll
        for (int b = 0; b < 4; ++b) fr[(4 * (2 * k + (b & 1)) + (i & 3)) * 8 + (i >> 3) * 4 + (b >> 1) * 2 + ((i >> 2) & 1)] = o[b];
    }
    if (tid < ns) {
        const uint32_t f = P[2 * ns + tid], b = (uint32_t)pr[P[ns + tid]].p;
        sq[tid] = make_uint4(P[tid] + J.src_off, f, J.prescaled ? 0u : (uint32_t)(((uint64_t)f << 32) / b), b);
        if (EXM) {
            const W* rcw = bmod + J.ntgt;
            while ((uintptr_t)rcw & 7) ++rcw;
            sh_rc[tid] = ((const unsigned long long*)rcw)[tid];
        }
    }
    __syncthreads();
    pdl_wait();

    // ---- the conversion: a warp takes rows 2 e and 2 e + 1 of the columns, the operand rows of two products
    {
        const int lane = tid & 31, g = lane >> 2, t = lane & 3;
        const bool two = ns + EXM > 8;
        const uint4 b0 = Sm->fr[lane * 2], b1 = Sm->fr[lane * 2 + 1];
        const uint4 s = sk4[t];
        for (int e = tid >> 5; e < 128; e += TH / 32) {
            const int at = 2 * e * 256 + X0 + 2 * g;  // the lane's first coefficient; the other product's: 256 on
            uint32_t y[2][2][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = 4 * j + t;
                uint2 v[2] = {make_uint2(0, 0), make_uint2(0, 0)};
                if (i < ns) {
                    const uint4 q = sq[i];
                    const W* const row = src + (size_t)q.x * N + at;
                    v[0] = *(const uint2*)row, v[1] = *(const uint2*)(row + 256);
                    if (!J.prescaled) {
                        auto mul = [&](uint32_t x) {
                            const uint32_t r = x * q.y - __umulhi(x, q.z) * q.w;  // below 2 b
                            return min(r, r - q.w);
                        };
#pragma unroll
                        for (int d = 0; d < 2; ++d) v[d].x = mul(v[d].x), v[d].y = mul(v[d].y);
                    }
                }
#pragma unroll
                for (int d = 0; d < 2; ++d) y[d][j >> 1][2 * (j & 1)] = v[d].x, y[d][j >> 1][2 * (j & 1) + 1] = v[d].y;
            }
            if constexpr (EXM != 0) {  // u, the last source (bconv_tc.cuh)
#pragma unroll
                for (int d = 0; d < 2; ++d)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int ix = at + 256 * d + h;
                        uint32_t u;
                        if (J.exact == 2) {
                            u = (uint32_t)bconv::centre_u(ns, ix);
                        } else {
                            unsigned long long f = 0;
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (4 * j + t < ns) f += (unsigned long long)y[d][j >> 1][2 * (j & 1) + h] * sh_rc[4 * j + t];
                            f += __shfl_xor_sync(0xFFFFFFFFu, f, 1);
                            f += __shfl_xor_sync(0xFFFFFFFFu, f, 2);
                            f += 1ull << 58;
                            const unsigned long long r = f & ((1ull << 59) - 1);
                            u = (uint32_t)(f >> 59);
                            if (r < (1ull << 19) || r + ((unsigned long long)ns << 32) + 1 + (1ull << 19) >= (1ull << 59)) {
                                double v = 0.0;
                                for (int i = 0; i < ns; ++i) {
                                    const uint4 q = sq[i];
                                    uint32_t x = src[(size_t)q.x * N + ix];
                                    if (!J.prescaled) x = x * q.y - __umulhi(x, q.z) * q.w, x = min(x, x - q.w);
                                    v = __fma_rn((double)x, rb[i], v);
                                }
                                u = (uint32_t)floor(v + 0.5);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (4 * j + t == ns) y[d][j >> 1][2 * (j & 1) + h] = u;
                    }
            }
            int c[2][2][4] = {};
#pragma unroll
            for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][0], b0.x, b0.y), mma_u8(c[d][1], y[d][0], b0.z, b0.w);
            if (two) {
#pragma unroll
                for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][1], b1.x, b1.y), mma_u8(c[d][1], y[d][1], b1.z, b1.w);
            }
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                uint32_t r[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t lo = (uint32_t)c[d][0][2 * h] + ((uint32_t)c[d][0][2 * h + 1] << 8);
                    const uint32_t hi = (uint32_t)c[d][1][2 * h] + ((uint32_t)c[d][1][2 * h + 1] << 8);
                    const uint32_t v = lo + (hi << 16) - __umulhi(hi + (lo >> 16), s.y) * s.x;  // in [0, 1.27 p)
                    r[h] = min(v, v - s.x);
                }
                *(uint2*)(B + t * 256 * CB + (2 * e + d) * CB + 2 * g) = make_uint2(r[0], r[1]);
            }
        }
    }
    __syncthreads();

    // ---- the forward column pass (ntt_fwd_cols_d's stages), two targets of the block at a time
    W x[16];
    const int c = tid & 15, q = (tid >> 4) & 15;
#pragma unroll 1
    for (int k = tid >> 8; k < nt; k += TH / 256) {
        const W p = sk4[k].x, p2 = 2 * p, p8 = L == 2 ? 8 * p : (W)0;
        const uint2* const tw = st + 256 * k;
        W* const b = B + k * 256 * CB;
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = b[(q + 16 * j) * CB + c];
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {  // m = 1..8
            const int h = 8 >> sg, m = 1 << sg;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if ((j & h) == 0) {
                    const uint2 z = tw[m + j / (2 * h)];
                    ct_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2, p8, sg + 1);
                }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) b[(q + 16 * j) * CB + c] = x[j];
    }
    __syncthreads();
#pragma unroll 1
    for (int k = tid >> 8; k < nt; k += TH / 256) {
        const W p = sk4[k].x, p2 = 2 * p, p8 = L == 2 ? 8 * p : (W)0;
        const uint2* const tw = st + 256 * k;
        const W* const b = B + k * 256 * CB;
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = b[(16 * q + u) * CB + c];
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {  // m = 16..128
            const int h = 8 >> sg, m = 16 << sg;
#pragma unroll
            for (int u = 0; u < 16; ++u)
                if ((u & h) == 0) {
                    const uint2 z = tw[m + (m >> 4) * q + u / (2 * h)];
                    ct_lz<W, L>(x[u], x[u + h], z.x, z.y, p, p2, p8, sg + 5);
                }
        }
        W* const o = dst + (size_t)sk4[k].z * N + X0 + c;
#pragma unroll
        for (int u = 0; u < 16; ++u) *boff(o, ((16 * q + u) * 256) << 2) = x[u];
    }
}

template <class MM, int L>
__global__ void __launch_bounds__(TH, 2) conv_cols(const W* __restrict__ src, W* __restrict__ dst, const BconvJob* __restrict__ jobs, const W* __restrict__ pool,
                                                   const PrimeConst* __restrict__ pr, const W* __restrict__ fw, const W* __restrict__ fws) {
    pdl_trigger();
    const BconvJob J = jobs[blockIdx.z];
    if (J.exact) body<MM, L, 1>(J, src, dst, pool, pr, fw, fws);
    else body<MM, L, 0>(J, src, dst, pool, pr, fw, fws);
}

// ---------------------------------------------------------------- launch
#ifndef PC_HOST_EMU
template <class MM, int L>
bool fits() {  // whether a block of this card may hold it
    static const bool ok = cudaFuncSetAttribute(&conv_cols<MM, L>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Mem)) == cudaSuccess;
    if (!ok) cudaGetLastError();
    return ok;
}
// Inverse transform, this kernel, forward row pass. -2: not taken, nothing launched
template <class MM>
int launch(const ConvNttArgs& a, cudaStream_t s) {
    const NttArgs& T = a.fwd;
    const int nt = a.ns ? a.nt : a.rs.nrows, ns = a.ns ? a.ns : a.rs.ndrop;  // ns = 0: the largest of the jobs' shapes
    if (a.kind != 0 || a.njobs < 1 || T.nrows > tune().ccols || ns < 1 || ns > 15 || nt < 1) return -2;
    if (T.lazy < 1 || ((a.inv.lazy ^ T.lazy) & ~NTT_HALVES) || T.soff || T.erows > 0 || T.epi < 0 || T.epi > 3) return -2;
    if (T.epi && (!T.eout || !T.ex || !T.es || !T.ess)) return -1;
    if (a.ns && (a.inv.nrows != a.njobs * a.ns || T.nrows != a.njobs * a.nt)) return -1;
    if (!(T.lazy >= 2 ? fits<MM, 2>() : fits<MM, 1>())) return -2;
    if (const int rc = ntt::inv<W>(&a.inv, s)) return rc;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(256 / CB, (nt + GT - 1) / GT, a.njobs), cfg.blockDim = dim3(TH), cfg.dynamicSmemBytes = sizeof(Mem), cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = 1;
    const W *const src = (const W*)a.inv.base, *const pool = (const W*)a.pool, *const fw = (const W*)T.fw, *const fws = (const W*)T.fws;
    W* const dst = (W*)T.base;
    const bool two = T.lazy >= 2;
    cudaLaunchKernelEx(&cfg, two ? conv_cols<MM, 2> : conv_cols<MM, 1>, src, dst, a.jobs, pool, T.pr, fw, fws);
    // the row pass by chunks, as ntt::fwd
    NttArgs b = T;
    b.snum = 1, b.xnum = max(T.xnum, 1);
    const int ch = T.chunk > 0 ? T.chunk : T.nrows;
    if (T.nrows > ch) b.lazy &= ~NTT_HALVES;
    for (int i = 0; i < T.nrows; i += ch) {
        const int m = min(ch, T.nrows - i);
        b.roff = T.roff + i, b.rprime = T.rprime + i, b.erow0 = T.erow0 + i, b.chunk = ntt::trig();
        if (two) ntt::fwd_rows_pass<2>(b, m, s);
        else ntt::fwd_rows_pass<1>(b, m, s);
    }
    return (int)cudaGetLastError();
}
#endif
}  // namespace ccols
}  // namespace pc
