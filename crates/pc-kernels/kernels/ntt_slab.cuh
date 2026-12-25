// The middle of a small conversion in one launch: the sources' inverse column pass, the base conversion (or a rescale's
// correction) and the targets' forward column pass (ConvNttArgs; u32 words, lazy transforms; PC_TUNE_SLAB, PC_TUNE_SLAB_RS =
// the most target rows of a launch that takes this path, 0 = off). The row passes stay launches of their own: three launches
// for five. No cluster: these three steps work on the same C columns, so a block owns C columns of a job, 256 C coefficients
// of every source, and nothing leaves its shared memory between the first read and the last write.
//   sources: 512 / (16 C) rows at a time, rows 16 q + u, one transpose, rows q + 16 j (ntt_inv_cols_d's stages);
//   conversion: on the int8 tensor cores, bconv_tc.cuh's product and its reduction: a warp makes 4 targets of 8 column pairs
//   (q, c), 16 coefficients q + 16 j each, which are the first 4 forward stages' words of its own 32 threads;
//   targets: 512 / (16 C) rows at a time (ntt_fwd_cols_d's stages).
// C is picked so that a launch has about one block per SM (`plan`). The targets' words after the row pass are those of the
// launches it replaces; the sources' rows at inv.base are left between their two passes.
#pragma once
#include "arith.cuh"
#include "bconv.cuh"
#include "ntt.cuh"
#include "rescale.cuh"
#include "tune.cuh"

namespace pc {
namespace slab {
using W = uint32_t;
constexpr int TH = 512, SRC_MAX = 15;
constexpr int KIND_CONV = 0, KIND_RESCALE = 1;

#ifdef PC_HOST_EMU
__align__(16) static char slab_sm[512 * 1024];
#else
extern __shared__ __align__(16) char slab_sm[];
#endif
struct Mem {
    uint2* st;     // [ns + g][256] column-pass twiddle pairs, sources then targets (ST)
    uint2* sc;     // [ns][2] the last inverse stage's (w s, companion) and the row scalar s
    uint64_t* rc;  // [16] floor(2^59 / b_i), and
    double* rb;    // [16] 1 / b_i: the exact jobs' estimate
    uint32_t* fr;  // [g / 4][32][8] the conversion constants' bytes (bconv_tc.cuh)
    uint4* sk;     // [g] p, floor(2^48 / p), 0, -p
    W* y;          // [256 C][sw] the sources by coefficient
    W* b;          // [512 / (16 C)][256][C] the targets in flight
};
__host__ __device__ __forceinline__ size_t mem_at(char* p, int ns, int g, int sw, int C, bool st, Mem* M) {
    const size_t n[8] = {st ? sizeof(uint2) * 256 * (ns + g) : 0, sizeof(uint2) * 2 * ns, 8 * 16, 8 * 16, sizeof(W) * 256 * ((g + 3) / 4),
                         sizeof(uint4) * g, sizeof(W) * 256 * C * sw, sizeof(W) * 16 * TH};
    size_t o[9] = {};
    for (int i = 0; i < 8; ++i) o[i + 1] = o[i] + ((n[i] + 15) & ~(size_t)15);
    if (M) *M = {(uint2*)(p + o[0]), (uint2*)(p + o[1]), (uint64_t*)(p + o[2]), (double*)(p + o[3]), (uint32_t*)(p + o[4]), (uint4*)(p + o[5]), (W*)(p + o[6]), (W*)(p + o[7])};
    return o[8];
}
// words a coefficient takes: the sources and the exact jobs' u, by eights for the tensor cores' operands
__host__ __device__ __forceinline__ int src_width(int kind, int ns) { return kind == KIND_RESCALE ? 2 : ns < 8 ? 8 : 16; }
// where source i lies among a coefficient's words: sources t and t + 4 of an eight side by side (one operand pair of a lane)
__host__ __device__ __forceinline__ int src_at(int kind, int i) { return kind == KIND_RESCALE ? i : (i & 8) | ((i & 3) << 1) | ((i >> 2) & 1); }

// C: columns of a block (2, 4, 8); ST: the twiddles staged in shared memory before the wait, else read through L1
template <class MM, int L, int KIND, int C, bool ST>
__global__ void __launch_bounds__(TH, 1) slab_k(ConvNttArgs A, int per) {
    using namespace ntt;
    constexpr int P = TH / (16 * C);  // rows in flight
    pdl_trigger();
    const int job = blockIdx.y / per, part = blockIdx.y % per;
    int ns = A.ns, nt = A.nt, s0 = job * ns, d0 = job * nt;
    if (ns == 0) {  // jobs of different shapes, one after the other in both row lists
        s0 = d0 = 0;
        for (int j = 0; j < job; ++j) s0 += A.jobs[j].nsrc, d0 += A.jobs[j].ntgt;
        ns = A.jobs[job].nsrc, nt = A.jobs[job].ntgt;
    }
    const int t0 = part * nt / per, G = (part + 1) * nt / per - t0;
    const int sw = src_width(KIND, ns);
    Mem M;
    mem_at(slab_sm, ns, G, sw, C, ST, &M);
    const NttArgs& S = A.inv;
    const NttArgs& T = A.fwd;
    const PrimeConst* const pr = T.pr;
    const uint32_t t = threadIdx.x, X0 = blockIdx.x * C;

    // ---- tables: setup constants, read before the wait
    if constexpr (ST) {
        for (int x = t; x < 256 * (ns + G); x += TH) {
            const int e = x >> 8, k = x & 255;
            const bool src = e < ns;
            const size_t o = (size_t)(src ? S.rprime[s0 + e] : T.rprime[d0 + t0 + e - ns]) * N;
            M.st[x] = tw2((const W*)(src ? S.iw : T.fw) + o, (const W*)(src ? S.iws : T.fws) + o, k);
        }
    }
    int exact = 0;
    const W* pre = nullptr;  // the conversion's factors of the sources when the inverse's scalars do not hold them
    if constexpr (KIND == KIND_CONV) {
        const BconvJob& J = A.jobs[job];
        exact = J.exact;
        const W* const pool = (const W*)A.pool + J.pool_off;  // args.cuh, BConv: the pool's layout
        if (!J.prescaled) pre = pool + 2 * ns;
        const W* const mat = pool + 3 * ns + 2 * nt;
        const W *rb = mat, *bm = mat, *rc = mat;
        if (exact) {
            rb = mat + ns * nt;
            while ((uintptr_t)rb & 7) ++rb;
            bm = rb + 2 * ns, rc = bm + nt;
            while ((uintptr_t)rc & 7) ++rc;
            if ((int)t < ns) M.rb[t] = ((const double*)rb)[t], M.rc[t] = ((const uint64_t*)rc)[t];
        }
        if ((int)t < G) {
            const uint32_t p = (uint32_t)pr[T.rprime[d0 + t0 + t]].p;
            M.sk[t] = make_uint4(p, (uint32_t)((1ull << 48) / p), 0u, 0u - p);
        }
        for (int x = t; x < 16 * G; x += TH) {  // the constants' bytes, as bconv_body_tc
            const int i = x & 15, k = x >> 4;
            const uint32_t p = (uint32_t)pr[T.rprime[d0 + t0 + k]].p, m8 = (uint32_t)((1ull << 40) / p);
            uint32_t v[4] = {i < ns ? mat[i * nt + t0 + k] : exact && i == ns ? p - bm[t0 + k] : 0u, 0u, 0u, 0u};
#pragma unroll
            for (int a = 1; a < 4; ++a) {
                const uint32_t r = (v[a - 1] << 8) - __umulhi(v[a - 1], m8) * p;  // 2^8 v mod p, in [0, 2p)
                v[a] = min(r, r - p);
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t o = 0;
#pragma unroll
                for (int a = 0; a < 4; ++a) o |= ((v[a] >> (8 * b)) & 255u) << (8 * a);
                M.fr[((k >> 2) * 32 + 4 * (2 * (k & 3) + (b & 1)) + (i & 3)) * 8 + (i >> 3) * 4 + (b >> 1) * 2 + ((i >> 2) & 1)] = o;
            }
        }
    }
    if ((int)t < ns) {
        const int pid = S.rprime[s0 + t];
        const PrimeConst& q = pr[pid];
        W ni = S.es ? ((const W*)S.es)[s0 + t] : ((const W*)S.ninv)[pid], nis = S.es ? ((const W*)S.ess)[s0 + t] : ((const W*)S.ninvs)[pid];
        if (pre) ni = MM::mul(ni, pre[t], q), nis = (W)(((uint64_t)ni << 32) / q.p);
        M.sc[2 * t] = fold_scalar(((const W*)S.iw)[(size_t)pid * N + 1], ni, nis, (W)q.p, q.mu_lo);
        M.sc[2 * t + 1] = make_uint2(ni, nis);
    }
    // pair k of the column pass's twiddles of row e (sources, then the block's targets)
    auto tws = [&](int e, const W* w, const W* ws, int k) { return ST ? M.st[e * 256 + k] : tw2(w, ws, k); };
    W x[16];
    __syncthreads();
    pdl_wait();

    // ---- the sources in coefficient form
    {
        const int r = t / (16 * C), q = t % (16 * C) / C, c = t % C;
        for (int i = r; i < ns; i += P) {
            const int pid = S.rprime[s0 + i];
            const W p = (W)pr[pid].p, p2 = kp<W>(p, 2);
            const W *const w = (const W*)S.iw + (size_t)pid * N, *const ws = (const W*)S.iws + (size_t)pid * N;
            const W* const in = (const W*)S.base + (size_t)S.roff[s0 + i] * N + X0 + c;
#pragma unroll
            for (int u = 0; u < 16; ++u) x[u] = *boff(in, ((16 * q + u) * 256) << 2);
#pragma unroll
            for (int s = 3; s >= 0; --s) {  // m = 128..16
                const int h = 8 >> s, m = 16 << s;
#pragma unroll
                for (int u = 0; u < 16; ++u)
                    if ((u & h) == 0) {
                        const uint2 z = tws(i, w, ws, m + (m >> 4) * q + u / (2 * h));
                        gs_lz<W, L>(x[u], x[u + h], z.x, z.y, p, p2);
                    }
            }
            W* const y = M.y + (16 * q * C + c) * sw + src_at(KIND, i);
#pragma unroll
            for (int u = 0; u < 16; ++u) y[u * C * sw] = x[u];
        }
        __syncthreads();
        for (int i = r; i < ns; i += P) {
            const int pid = S.rprime[s0 + i];
            const W p = (W)pr[pid].p, p2 = kp<W>(p, 2);
            const W *const w = (const W*)S.iw + (size_t)pid * N, *const ws = (const W*)S.iws + (size_t)pid * N;
            W* const y = M.y + (q * C + c) * sw + src_at(KIND, i);
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = y[16 * j * C * sw];
#pragma unroll
            for (int s = 3; s >= 1; --s) {  // m = 8..2
                const int h = 8 >> s;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if ((j & h) == 0) {
                        const uint2 z = tws(i, w, ws, (1 << s) + j / (2 * h));
                        gs_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2);
                    }
            }
            const uint2 wn = M.sc[2 * i], ni = M.sc[2 * i + 1];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const W u = x[j], v = x[j + 8];
                x[j] = mul_shoup<W>(gs_sum<W, L>(u, v, p, p2), ni.x, ni.y, p);
                x[j + 8] = mul_shoup<W>(gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) y[16 * j * C * sw] = x[j];
        }
        __syncthreads();
    }

    // ---- what every target shares: the exact conversion's u as one more source, the rescale's two sources
    int ia = 0;
    if constexpr (KIND == KIND_CONV) {
        if (exact) {
            for (int e = t; e < 256 * C; e += TH) {
                W* const y = M.y + e * sw;
                uint32_t u;
                if (exact == 2) {
                    u = (uint32_t)bconv::centre_u(ns, (int)(e / C * 256 + X0 + e % C));
                } else {  // bconv::int_round: the same estimate, the same fallback
                    uint64_t f = 1ull << 58, g = 1;
                    for (int i = 0; i < ns; ++i) {
                        const W v = y[src_at(KIND, i)];
                        f += (uint64_t)v * M.rc[i];
                        g += v;
                    }
                    const uint64_t z = f & ((1ull << 59) - 1);
                    u = (uint32_t)(f >> 59);
                    if (!(z >= (1ull << 19) && z + g + (1ull << 19) < (1ull << 59))) {
                        double v = 0.0;
                        for (int i = 0; i < ns; ++i) v = __fma_rn((double)y[src_at(KIND, i)], M.rb[i], v);
                        u = (uint32_t)floor(v + 0.5);
                    }
                }
                y[src_at(KIND, ns)] = u;
            }
            __syncthreads();
        }
    } else {
        const RescaleArgs& Q = A.rs;
        const PrimeConst &pa = pr[Q.top], &pb = pr[Q.top - 1];
        ia = S.rprime[s0] == Q.top ? 0 : 1;
        for (int e = t; e < 256 * C; e += TH) {
            W* const y = M.y + e * sw;
            W ya = y[ia];
            if (Q.ca != 1) y[ia] = ya = MM::mul(ya, (W)Q.ca, pa);
            if (ns == 2) {
                W yb = y[1 - ia];
                if (Q.ca != 1) yb = MM::mul(yb, (W)Q.cb, pb);
                y[1 - ia] = add<W>(MM::mul((W)Q.qinv_ab, yb, pb), MM::mul((W)Q.C_ab, rescale::lift<W, MM>(ya, (W)pa.p, pb), pb), (W)pb.p);
            }
        }
        __syncthreads();
    }

    // ---- the targets, P at a time: lane 4 g + l of a warp has target l of the warp's four and pair g of its eight (q, c)
    const int lane = t & 31, g = lane >> 2, l = lane & 3, eight = 8 * ((t >> 5) % (2 * C)), four = 4 * ((t >> 5) / (2 * C));
    const int q = (eight + g) / C, c = (eight + g) % C;
    W* const B = M.b + (four + l) * 256 * C;
    for (int k0 = 0; k0 < G; k0 += P) {
        const int k = k0 + four + l;
        if constexpr (KIND == KIND_CONV) {
            if (k0 + four < G) {  // the whole warp: its lanes make one product
                const uint4* const fr = (const uint4*)(M.fr + (((k0 + four) >> 2) * 32 + lane) * 8);
                const uint4 b0 = fr[0], b1 = fr[1];
                const uint4 z = k < G ? M.sk[k] : make_uint4(1u, 0u, 0u, 0u);
                const bool two = sw > 8;
#pragma unroll 1
                for (int e = 0; e < 8; ++e) {
                    const int at = ((eight + e) / C + 16 * g) * C + (eight + e) % C;  // word g of the pair's 16; g + 8: 128 rows on
                    const W* const y = M.y + at * sw + 2 * l;
                    int m[2][4] = {};
                    {
                        const uint2 v = *(const uint2*)y, w = *(const uint2*)(y + 128 * C * sw);
                        const uint32_t a[4] = {v.x, w.x, v.y, w.y};
                        bconv::mma_u8(m[0], a, b0.x, b0.y);
                        bconv::mma_u8(m[1], a, b0.z, b0.w);
                    }
                    if (two) {
                        const uint2 v = *(const uint2*)(y + 8), w = *(const uint2*)(y + 8 + 128 * C * sw);
                        const uint32_t a[4] = {v.x, w.x, v.y, w.y};
                        bconv::mma_u8(m[0], a, b1.x, b1.y);
                        bconv::mma_u8(m[1], a, b1.z, b1.w);
                    }
#pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        const uint32_t lo = (uint32_t)m[0][2 * d] + ((uint32_t)m[0][2 * d + 1] << 8);
                        const uint32_t hi = (uint32_t)m[1][2 * d] + ((uint32_t)m[1][2 * d + 1] << 8);
                        const uint32_t v = lo + (hi << 16) + __umulhi(hi + (lo >> 16), z.y) * z.w;  // in [0, 1.27 p)
                        B[at + d * 128 * C] = min(v, v - z.x);
                    }
                }
                __syncwarp();
            }
        }
        const int row = d0 + t0 + k;
        const int pid = k < G ? T.rprime[row] : 0;
        const PrimeConst& pt = pr[pid];
        const W p = (W)pt.p, p2 = 2 * p;  // not kp: that is lane 0's prime for the whole warp, and here every lane of a quad has its own
        const W p8 = L == 2 ? 8 * p : (W)0;
        const W *const w = (const W*)T.fw + (size_t)pid * N, *const ws = (const W*)T.fws + (size_t)pid * N;
        if (k < G) {
            if constexpr (KIND == KIND_CONV) {
#pragma unroll
                for (int j = 0; j < 16; ++j) x[j] = B[(q + 16 * j) * C + c];
            } else {
                const RescaleArgs& Q = A.rs;
                const W ha = (W)pr[Q.top].p >> 1, av = ((const W*)Q.A)[pid], as = ((const W*)Q.As)[pid], qam = ((const W*)Q.qam)[pid];
                const W hb = ns == 2 ? (W)pr[Q.top - 1].p >> 1 : (W)0, bv = ns == 2 ? ((const W*)Q.B)[pid] : (W)0, bs = ns == 2 ? ((const W*)Q.Bs)[pid] : (W)0;
                const W qbm = ns == 2 ? ((const W*)Q.qbm)[pid] : (W)0;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const W* const y = M.y + ((q + 16 * j) * C + c) * sw;
                    const W u = y[ia];
                    W la = reduce_small<W, MM>(u, pt);
                    if (u > ha) la = sub<W>(la, qam, p);
                    x[j] = mul_shoup<W>(la, av, as, p);
                    if (ns == 2) {
                        const W v = y[1 - ia];
                        W lb = reduce_small<W, MM>(v, pt);
                        if (v > hb) lb = sub<W>(lb, qbm, p);
                        x[j] = add<W>(x[j], mul_shoup<W>(lb, bv, bs, p), p);
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {  // m = 1..8
                const int h = 8 >> s;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if ((j & h) == 0) {
                        const uint2 z = tws(ns + k, w, ws, (1 << s) + j / (2 * h));
                        ct_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2, p8, 1 + s);
                    }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) B[(q + 16 * j) * C + c] = x[j];
        }
        __syncthreads();
        if (k < G) {
#pragma unroll
            for (int u = 0; u < 16; ++u) x[u] = B[(16 * q + u) * C + c];
#pragma unroll
            for (int s = 0; s < 4; ++s) {  // m = 16..128
                const int h = 8 >> s, m = 16 << s;
#pragma unroll
                for (int u = 0; u < 16; ++u)
                    if ((u & h) == 0) {
                        const uint2 z = tws(ns + k, w, ws, m + (m >> 4) * q + u / (2 * h));
                        ct_lz<W, L>(x[u], x[u + h], z.x, z.y, p, p2, p8, 5 + s);
                    }
            }
            W* const o = (W*)T.base + (size_t)T.roff[row] * N + X0 + c;
#pragma unroll
            for (int u = 0; u < 16; ++u) *boff(o, ((16 * q + u) * 256) << 2) = x[u];
        }
        if (k0 + P < G) __syncthreads();  // B is free for the next targets
    }
}

// ---------------------------------------------------------------- launch
// one launch's shape: columns a block (0: does not run), groups of targets a job, twiddles staged or not, shared memory
struct Plan {
    int c, per, st;
    size_t bytes;
};
struct Card {
    int sms, most;
};
inline Card card() {
    static const Card k = [] {
        Card v{0, 0};
        int d = 0;
        if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&v.sms, cudaDevAttrMultiProcessorCount, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&v.most, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess)
            return Card{0, 0};
        return v;
    }();
    return k;
}
// The widest blocks that still give about one per SM. An SM holds one block: 512 threads of 70 to 123 registers.
inline Plan plan(const Card& k, int kind, int ns, int nt, int jobs, int c, int per) {
    if (k.sms <= 0 || jobs < 1) return {0, 0, 0, 0};
    per = per < 1 ? 1 : per > nt ? nt : per;
    int want = 2;
    for (int e : {4, 8})
        if (jobs * per * 256 / e * 5 >= k.sms * 3) want = e;
    if (c == 2 || c == 4 || c == 8) want = c;
    for (int e = want; e >= 2; e /= 2)
        for (int st = 1; st >= 0; --st) {
            const size_t b = mem_at(nullptr, ns, (nt + per - 1) / per, src_width(kind, ns), e, st, nullptr);
            if (b > (size_t)k.most) continue;
            const int blocks = jobs * per * 256 / e;
            if (blocks > 2 * k.sms) return {0, 0, 0, 0};  // wide work: the separate launches fill the card
            return {e, per, st, b};
        }
    return {0, 0, 0, 0};
}
// whether this path takes the launch, and how
inline Plan plan_of(const ConvNttArgs& a, int most) {
    const int ns = a.ns ? a.ns : a.rs.ndrop, nt = a.ns ? a.nt : a.rs.nrows;  // ns = 0: the largest of the jobs' shapes
    const Plan no{0, 0, 0, 0};
    if (a.kind < 0 || a.kind > 1 || a.njobs < 1 || a.fwd.nrows > most || ns < 1 || nt < 1) return no;
    if (ns > (a.kind == KIND_RESCALE ? 2 : SRC_MAX) || (a.kind == KIND_RESCALE && a.rs.ndrop != ns)) return no;
    if (a.fwd.lazy < 1 || ((a.inv.lazy ^ a.fwd.lazy) & ~NTT_HALVES) || a.fwd.soff) return no;
    return plan(card(), a.kind, ns, nt, a.njobs, tune().slab_c, tune().slab_g);
}
#ifndef PC_HOST_EMU
// s null: only whether the kernel may take the memory. False: it may not, nothing launched
template <class MM, int L, int KIND, int C, bool ST>
bool go_k(const ConvNttArgs& a, const Plan& p, cudaStream_t s, bool dry) {
    void (*const k)(ConvNttArgs, int) = &slab_k<MM, L, KIND, C, ST>;
    static const bool ok = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, card().most) == cudaSuccess;
    if (!ok || dry) return ok;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(256 / C, a.njobs * p.per), cfg.blockDim = dim3(TH), cfg.dynamicSmemBytes = p.bytes, cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, a, p.per);
    return true;
}
template <class MM, int L, int KIND>
bool go_c(const ConvNttArgs& a, const Plan& p, cudaStream_t s, bool dry) {
    if (p.c == 2) return p.st ? go_k<MM, L, KIND, 2, true>(a, p, s, dry) : go_k<MM, L, KIND, 2, false>(a, p, s, dry);
    if (p.c == 4) return p.st ? go_k<MM, L, KIND, 4, true>(a, p, s, dry) : go_k<MM, L, KIND, 4, false>(a, p, s, dry);
    return p.st ? go_k<MM, L, KIND, 8, true>(a, p, s, dry) : go_k<MM, L, KIND, 8, false>(a, p, s, dry);
}
template <class MM>
bool go(const ConvNttArgs& a, const Plan& p, cudaStream_t s, bool dry) {
    if (a.kind == KIND_RESCALE) return a.fwd.lazy >= 2 ? go_c<MM, 2, KIND_RESCALE>(a, p, s, dry) : go_c<MM, 1, KIND_RESCALE>(a, p, s, dry);
    return a.fwd.lazy >= 2 ? go_c<MM, 2, KIND_CONV>(a, p, s, dry) : go_c<MM, 1, KIND_CONV>(a, p, s, dry);
}
// the row passes around it: the first of an inverse transform, the last of a forward one
inline void rows_inv(const NttArgs& a, cudaStream_t s) {
    NttArgs b = a;
    b.snum = a.soff ? max(a.snum, 1) : 1, b.chunk = ntt::trig();  // one launch of every row: NTT_HALVES holds
    ntt::inv_rows_pass<1>(b, a.nrows, s);
}
inline void rows_fwd(const NttArgs& a, cudaStream_t s) {
    NttArgs b = a;
    b.snum = 1, b.xnum = max(a.xnum, 1), b.chunk = ntt::trig();
    if (a.lazy >= 2) ntt::fwd_rows_pass<2>(b, a.nrows, s);
    else ntt::fwd_rows_pass<1>(b, a.nrows, s);
}
// the launches `which` asks for (KS_STEP_*), in this order; -2: not taken, nothing launched
template <class MM>
int run(const ConvNttArgs& a, int which, int most, cudaStream_t s) {
    const Plan p = plan_of(a, most);
    if (!p.c) return -2;
    const NttArgs& T = a.fwd;
    if (T.erows > 0 || T.epi < 0 || T.epi > 3 || (T.epi && (!T.eout || !T.ex || !T.es || !T.ess))) return -1;
    if (a.ns && (a.inv.nrows != a.njobs * a.ns || T.nrows != a.njobs * a.nt)) return -1;
    if (!go<MM>(a, p, s, true)) return cudaGetLastError(), -2;
    if (which & KS_STEP_ASK) return 0;
    if (which & KS_STEP_FIRST) rows_inv(a.inv, s);
    if (which & KS_STEP_SLAB) go<MM>(a, p, s, false);
    if (which & KS_STEP_LAST) rows_fwd(T, s);
    return (int)cudaGetLastError();
}
template <class MM>
int launch(const ConvNttArgs& a, cudaStream_t s) {
    return run<MM>(a, KS_STEP_FIRST | KS_STEP_SLAB | KS_STEP_LAST, a.kind == KIND_RESCALE ? tune().slab_rs : tune().slab, s);
}
// a key switch's pieces (ks_mid.cuh): any row count `plan` takes
template <class MM>
int steps(const ConvNttArgs& a, int which, cudaStream_t s) { return run<MM>(a, which, 1 << 30, s); }
#endif
}  // namespace slab
}  // namespace pc
