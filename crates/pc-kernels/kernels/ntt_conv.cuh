// Inverse transforms, a base conversion (or a rescale's correction) and the forward transforms of its targets in ONE
// launch: a cluster of 16 blocks makes a few target rows of one job from that job's sources (ConvNttArgs; u32 words,
// lazy transforms; PC_TUNE_CNTT, PC_TUNE_RS1 = the most target rows of a launch that takes this path, 0 = off). The
// words written are those of the three or four launches it replaces.
//
// Why: a small key switch or rescale moves 4 to 9 sources to 5 to 50 targets, and on sm_100 each of its launches costs
// more in start, drain and idle SMs than in products (ntt_cluster.cuh). After the inverse column pass a cluster holds
// whole columns of coefficients, which is what the conversion and the forward column pass need: no word goes out to
// global memory between the first read and the last write. The price: every cluster of a job repeats the inverse of
// the job's sources, so a cluster makes G > 1 targets where the launch would otherwise repeat too much (`plan`).
//
// A block: 16 columns, then 16 rows, 256 threads of 16 words (ntt_cluster.cuh at CB = 16). INV false: the sources are in
// coefficient form already (the ordinary inverse ran before) and are read by columns.
#pragma once
#include "arith.cuh"
#include "bconv.cuh"
#include "conv_cols.cuh"
#include "ntt.cuh"
#include "ntt_slab.cuh"
#include "rescale.cuh"
#include "tune.cuh"

namespace pc {
namespace convntt {
using W = uint32_t;
constexpr int CB = 16, CS = 16, COL = 256 * CB, SRC_MAX = 9;
constexpr int KIND_CONV = 0, KIND_RESCALE = 1;

extern __shared__ __align__(16) char conv_sm[];
struct SrcConst {
    uint2 wn, ni;  // the last inverse stage's (w s, companion) and the row scalar s
};
// shared memory of ns sources and g targets, in this order; bytes() is the launch's dynamic size
struct Mem {
    uint2* st;      // [ns + g][256] column-pass twiddle pairs: sources, then targets
    uint2* rt;      // [16 CB] the first four row stages' pairs of the row in flight
    SrcConst* sc;   // [ns]
    double* rb;     // [ns] 1 / b_i, and
    uint64_t* rc;   // [ns] floor(2^59 / b_i): the exact jobs' estimate
    W* m;           // [ns + 1][g] conversion matrix; row ns: p - B mod p
    W* b;           // [2][QPAD CB] rows of two targets in turn: the next one's words arrive while this one's row pass runs
    W* a;           // [COL] the target's columns
    W* y;           // [ns][COL] the sources' columns
};
__host__ __device__ __forceinline__ size_t mem_at(char* p, int ns, int g, Mem* M) {
    size_t o = 0;
    auto take = [&](size_t n) {
        const size_t at = o;
        o += (n + 15) & ~(size_t)15;
        return p + at;
    };
    char* const q[9] = {take(sizeof(uint2) * 256 * (ns + g)), take(sizeof(uint2) * 16 * CB), take(sizeof(SrcConst) * ns), take(8 * ns), take(8 * ns),
                        take(sizeof(W) * (ns + 1) * g), take(sizeof(W) * 2 * ntt::QPAD * CB), take(sizeof(W) * COL), take(sizeof(W) * COL * ns)};
    if (M) *M = {(uint2*)q[0], (uint2*)q[1], (SrcConst*)q[2], (double*)q[3], (uint64_t*)q[4], (W*)q[5], (W*)q[6], (W*)q[7], (W*)q[8]};
    return o;
}

// u of the exact conversion at one coefficient (bconv::int_round: the same estimate, the same fallback)
__device__ __forceinline__ uint32_t exact_u(const W* y, int ns, const uint64_t* rc, const double* rb) {
    uint64_t f = 1ull << 58, e = 1;
    for (int i = 0; i < ns; ++i) {
        const W v = y[i * COL];
        f += (uint64_t)v * rc[i];
        e += v;
    }
    const uint64_t r = f & ((1ull << 59) - 1);
    if (r >= (1ull << 19) && r + e + (1ull << 19) < (1ull << 59)) return (uint32_t)(f >> 59);
    double v = 0.0;
    for (int i = 0; i < ns; ++i) v = __fma_rn((double)y[i * COL], rb[i], v);
    return (uint32_t)floor(v + 0.5);
}

template <class MM, int L, int KIND, bool INV>
__global__ void __launch_bounds__(16 * CB) conv_ntt(ConvNttArgs A, int per) {
    using namespace ntt;
    pdl_trigger();
    const int ns = A.ns, job = blockIdx.y / per, cl = blockIdx.y % per;
    const int t0 = cl * A.nt / per, G = (cl + 1) * A.nt / per - t0;
    const int s0 = job * ns, d0 = job * A.nt + t0;  // first source row, first target row
    Mem M;
    mem_at(conv_sm, ns, G, &M);
    const uint32_t rank = blockIdx.x, t = threadIdx.x;
    const uint32_t c = t % CB, g = t / CB, C = rank * CB + c;  // column passes: column, 16-row group
    const uint32_t q = t & 15, r = t >> 4, R = rank * CB + r;  // row passes: 16-element group, row
    const NttArgs& S = A.inv;
    const NttArgs& T = A.fwd;
    const PrimeConst* const pr = T.pr;
    uint2* const rt = M.rt + 16 * r;

    // tables: setup constants, read before the wait
    for (int k = 0; k < G; ++k) {
        const size_t o = (size_t)T.rprime[d0 + k] * N;
        M.st[(ns + k) * 256 + t] = tw2((const W*)T.fw + o, (const W*)T.fws + o, t);
    }
    if constexpr (INV) {
        for (int i = 0; i < ns; ++i) {
            const size_t o = (size_t)S.rprime[s0 + i] * N;
            M.st[i * 256 + t] = tw2((const W*)S.iw + o, (const W*)S.iws + o, t);
        }
        if ((int)t < ns) {
            const int pid = S.rprime[s0 + t];
            const W ni = S.es ? ((const W*)S.es)[s0 + t] : ((const W*)S.ninv)[pid], nis = S.es ? ((const W*)S.ess)[s0 + t] : ((const W*)S.ninvs)[pid];
            M.sc[t].ni = make_uint2(ni, nis);
            M.sc[t].wn = fold_scalar(((const W*)S.iw)[(size_t)pid * N + 1], ni, nis, (W)pr[pid].p, pr[pid].mu_lo);
        }
    }
    uint32_t exact = 0;
    if constexpr (KIND == KIND_CONV) {
        const BconvJob& J = A.jobs[job];
        exact = J.exact;
        const W* const mat = (const W*)A.pool + J.pool_off + 3 * ns + 2 * A.nt;  // args.cuh, BConv: the pool's layout
        const W* w = mat + ns * A.nt;
        const W *rb = w, *bm = w, *rc = w;
        if (exact) {
            while ((uintptr_t)w & 7) ++w;
            rb = w, bm = w = rb + 2 * ns, w += A.nt;
            while ((uintptr_t)w & 7) ++w;
            rc = w;
            if ((int)t < ns) M.rb[t] = ((const double*)rb)[t], M.rc[t] = ((const uint64_t*)rc)[t];
        }
        for (int x = t; x < (ns + 1) * G; x += 16 * CB) {
            const int i = x / G, k = x % G;
            M.m[x] = i < ns ? mat[i * A.nt + t0 + k] : exact ? (W)pr[T.rprime[d0 + k]].p - bm[t0 + k] : (W)0;
        }
    }
    W x[16];
    pdl_wait();

    // ---- the sources in coefficient form: word (g + 16 j) of column c of source i at y[i][slot(g + 16 j) CB + c]
    if constexpr (INV) {
        W* const tb = M.b + QPAD * r;
        for (int i = 0; i < ns; ++i) {
            const int pid = S.rprime[s0 + i];
            const W* const w = (const W*)S.iw + (size_t)pid * N;
            const W* const ws = (const W*)S.iws + (size_t)pid * N;
            const W p = (W)pr[pid].p, p2 = kp<W>(p, 2);
            const W* const in = (S.soff ? (const W*)S.src + (size_t)S.soff[s0 + i] * N : (const W*)S.base + (size_t)S.roff[s0 + i] * N) + R * 256 + 16 * q;
            stage_tw16(rt, w, ws, R, q);
#pragma unroll
            for (int u = 0; u < 16; u += 4) {
                const V4<W> v = load4_sum<W>(in + u, S.snum, S.sstride, p);
#pragma unroll
                for (int k = 0; k < 4; ++k) x[u + k] = v.v[k];
            }
            gs_stage16<L, 3, false>(x, w, ws, R, q, p, p2);
            gs_stage16<L, 2, true>(x, w, ws, R, q, p, p2);
            gs_stage16<L, 1, true>(x, w, ws, R, q, p, p2);
            gs_stage16<L, 0, true>(x, w, ws, R, q, p, p2);
#pragma unroll
            for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = tb[q + 17 * j];
#pragma unroll
            for (int s = 3; s >= 0; --s) {  // m = 256 << s
                const int h = 8 >> s;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if ((j & h) == 0) {
                        const uint2 z = rt[(1 << s) + j / (2 * h)];
                        gs_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2);
                    }
            }
            W* const to = M.y + (size_t)i * COL + slot<CB>(R) * CB + q;
#pragma unroll
            for (int j = 0; j < 16; ++j) cluster_store(cluster_addr(to, j), x[j]);
            __syncwarp();  // rt and tb are free for the next source
        }
        cluster_sync();  // the columns, and st / sc / m
        for (int i = 0; i < ns; ++i) {
            const W p = (W)pr[S.rprime[s0 + i]].p, p2 = kp<W>(p, 2);
            W* const y = M.y + (size_t)i * COL;
            const uint2* const st = M.st + i * 256;
#pragma unroll
            for (int u = 0; u < 16; ++u) x[u] = y[slot<CB>(16 * g + u) * CB + c];
#pragma unroll
            for (int s = 3; s >= 0; --s) {  // m = 128..16
                const int h = 8 >> s, m = 16 << s;
#pragma unroll
                for (int u = 0; u < 16; ++u)
                    if ((u & h) == 0) {
                        const uint2 z = st[m + (m >> 4) * g + u / (2 * h)];
                        gs_lz<W, L>(x[u], x[u + h], z.x, z.y, p, p2);
                    }
            }
#pragma unroll
            for (int u = 0; u < 16; ++u) y[slot<CB>(16 * g + u) * CB + c] = x[u];
        }
        __syncthreads();
        for (int i = 0; i < ns; ++i) {
            const W p = (W)pr[S.rprime[s0 + i]].p, p2 = kp<W>(p, 2);
            W* const y = M.y + (size_t)i * COL;
            const uint2* const st = M.st + i * 256;
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = y[slot<CB>(g + 16 * j) * CB + c];
#pragma unroll
            for (int s = 3; s >= 1; --s) {  // m = 8..2
                const int h = 8 >> s;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if ((j & h) == 0) {
                        const uint2 z = st[(1 << s) + j / (2 * h)];
                        gs_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2);
                    }
            }
            const uint2 wn = M.sc[i].wn, ni = M.sc[i].ni;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const W u = x[j], v = x[j + 8];
                x[j] = mul_shoup<W>(gs_sum<W, L>(u, v, p, p2), ni.x, ni.y, p);
                x[j + 8] = mul_shoup<W>(gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
            }
            // from here on a thread reads only the 16 words of a source it wrote itself
#pragma unroll
            for (int j = 0; j < 16; ++j) y[slot<CB>(g + 16 * j) * CB + c] = x[j];
        }
    } else {
        for (int i = 0; i < ns; ++i) {
            const W* const in = (const W*)S.base + (size_t)S.roff[s0 + i] * N + C;
            W* const y = M.y + (size_t)i * COL;
#pragma unroll
            for (int j = 0; j < 16; ++j) y[slot<CB>(g + 16 * j) * CB + c] = *boff(in, ((g + 16 * j) * 256) << 2);
        }
        __syncthreads();  // st / m
    }

    // ---- what every target shares: the exact conversion's u (at most ns <= 9: 4 bits a coefficient), the rescale's y'
    uint64_t us = 0;
    int ia = 0;
    if constexpr (KIND == KIND_CONV) {
        if (exact) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t i = g + 16 * j;
                const uint32_t u = exact == 2 ? (uint32_t)bconv::centre_u(ns, (int)(i * 256 + C)) : exact_u(M.y + slot<CB>(i) * CB + c, ns, M.rc, M.rb);
                us |= (uint64_t)u << (4 * j);
            }
        }
    } else {
        const RescaleArgs& Q = A.rs;
        const PrimeConst &pa = pr[Q.top], &pb = pr[Q.top - 1];
        ia = S.rprime[s0] == Q.top ? 0 : 1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t k = slot<CB>(g + 16 * j) * CB + c;
            W ya = M.y[ia * COL + k];
            if (Q.ca != 1) M.y[ia * COL + k] = ya = MM::mul(ya, (W)Q.ca, pa);
            if (ns == 2) {
                W yb = M.y[(1 - ia) * COL + k];
                if (Q.ca != 1) yb = MM::mul(yb, (W)Q.cb, pb);
                M.y[(1 - ia) * COL + k] =
                    add<W>(MM::mul((W)Q.qinv_ab, yb, pb), MM::mul((W)Q.C_ab, rescale::lift<W, MM>(ya, (W)pa.p, pb), pb), (W)pb.p);
            }
        }
    }

    // ---- the targets, one after the other
    for (int k = 0; k < G; ++k) {
        const int row = d0 + k, pid = T.rprime[row];
        const PrimeConst& pt = pr[pid];
        const W p = (W)pt.p, p2 = kp<W>(p, 2);
        const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
        const W* const w = (const W*)T.fw + (size_t)pid * N;
        const W* const ws = (const W*)T.fws + (size_t)pid * N;
        const uint2* const st = M.st + (ns + k) * 256;
        stage_tw16(rt, w, ws, R, q);
        if constexpr (KIND == KIND_CONV) {
            uint64_t acc[16];
            const W nb = M.m[ns * G + k];
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] = (uint64_t)((uint32_t)(us >> (4 * j)) & 15u) * nb;
            for (int i = 0; i < ns; ++i) {
                const W mi = M.m[i * G + k];
                const W* const y = M.y + (size_t)i * COL;
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[j] += (uint64_t)y[slot<CB>(g + 16 * j) * CB + c] * mi;
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = MM::reduce(acc[j], pt);
        } else {
            const RescaleArgs& Q = A.rs;
            const W ha = (W)pr[Q.top].p >> 1, av = ((const W*)Q.A)[pid], as = ((const W*)Q.As)[pid], qam = ((const W*)Q.qam)[pid];
            const W hb = ns == 2 ? (W)pr[Q.top - 1].p >> 1 : (W)0, bv = ns == 2 ? ((const W*)Q.B)[pid] : (W)0, bs = ns == 2 ? ((const W*)Q.Bs)[pid] : (W)0;
            const W qbm = ns == 2 ? ((const W*)Q.qbm)[pid] : (W)0;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t e = slot<CB>(g + 16 * j) * CB + c;
                const W u = M.y[ia * COL + e];
                W la = reduce_small<W, MM>(u, pt);
                if (u > ha) la = sub<W>(la, qam, p);
                x[j] = mul_shoup<W>(la, av, as, p);
                if (ns == 2) {
                    const W v = M.y[(1 - ia) * COL + e];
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
                    const uint2 z = st[(1 << s) + j / (2 * h)];
                    ct_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2, p8, 1 + s);
                }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) M.a[slot<CB>(g + 16 * j) * CB + c] = x[j];
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = M.a[slot<CB>(16 * g + u) * CB + c];
#pragma unroll
        for (int s = 0; s < 4; ++s) {  // m = 16..128
            const int h = 8 >> s, m = 16 << s;
#pragma unroll
            for (int u = 0; u < 16; ++u)
                if ((u & h) == 0) {
                    const uint2 z = st[m + (m >> 4) * g + u / (2 * h)];
                    ct_lz<W, L>(x[u], x[u + h], z.x, z.y, p, p2, p8, 5 + s);
                }
        }
        // rows 16 g .. 16 g + 15 belong to block g. Its buffer k & 1 is free: every block read target k - 2 out of it before
        // the last cluster barrier
        W* const bk = M.b + (k & 1) * QPAD * CB;
        const uint32_t to = cluster_addr(bk + C, g);
#pragma unroll
        for (int u = 0; u < 16; ++u) cluster_store(to + 4 * QPAD * u, x[u]);
        cluster_sync();
        W* const tb = bk + QPAD * r;
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = tb[q + 16 * j];
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 4; ++s) {  // m = 256 << s
            const int h = 8 >> s;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if ((j & h) == 0) {
                    const uint2 z = rt[(1 << s) + j / (2 * h)];
                    ct_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2, p8, 9 + s);
                }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
        __syncwarp();  // rt is free for the next target
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
        ct_stage16<L, 0, true>(x, w, ws, R, q, p, p2, p8);
        ct_stage16<L, 1, true>(x, w, ws, R, q, p, p2, p8);
        ct_stage16<L, 2, true>(x, w, ws, R, q, p, p2, p8);
        ct_stage16<L, 3, false>(x, w, ws, R, q, p, p2, p8);
#pragma unroll
        for (int u = 0; u < 16; ++u) x[u] = canon_sub<L>(x[u], p, p2, p4, p8);
        const size_t at = (size_t)T.roff[row] * N + R * 256 + 16 * q;
        if (T.epi) {
            const W es = ((const W*)T.es)[pid], ess = ((const W*)T.ess)[pid];
            W* const eo = epi_out<W>(T, row);
#pragma unroll
            for (int u = 0; u < 16; u += 4) epi4<W>(T, eo, at + u, x + u, es, ess, p);
        } else {
            W* const o = (W*)T.base + at;
#pragma unroll
            for (int u = 0; u < 16; u += 4) store4<W>(o + u, x[u], x[u + 1], x[u + 2], x[u + 3]);
        }
    }
}

// ---------------------------------------------------------------- launch
using Kern = void (*)(ConvNttArgs, int);
inline cudaLaunchConfig_t config(int clusters, size_t bytes, cudaStream_t s, cudaLaunchAttribute (&at)[2]) {
    cudaLaunchConfig_t cfg = ntt::cluster_config(CS, clusters, s, at);
    cfg.dynamicSmemBytes = bytes;
    return cfg;
}
// clusters of this much shared memory a block the current device holds at once (0: they cannot run here)
inline int room(Kern k, size_t bytes) {
    static int most = [] {
        int d = 0, v = 0;
        return cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) == cudaSuccess ? v : 0;
    }();
    if (bytes > (size_t)most || cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, most) != cudaSuccess) return 0;
    cudaLaunchAttribute at[2];
    const cudaLaunchConfig_t cfg = config(1, bytes, nullptr, at);
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}
// Clusters per job (0: none fits), by an estimate to be checked on each card (PC_TUNE_CNTT_G overrides it). In units of one
// row's transform on a block alone on its SM, a launch takes waves x blocks per SM x (sources + G) / e, e = the share of the SM's
// issue slots its warps fill: 0.6, 0.8, 0.9 at one, two, three or more blocks of 8 warps
inline int plan(Kern k, const ConvNttArgs& a, bool inv, int fixed) {
    static const int sms = [] {
        int d = 0, v = 0;
        return cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d) == cudaSuccess ? v : 1;
    }();
    int best = 0;
    double cost = 1e30;
    for (int per = 1; per <= a.nt; ++per) {
        const int g = (a.nt + per - 1) / per, n = a.njobs * per;
        if (fixed > 0 && per != (a.nt + fixed - 1) / fixed) continue;
        const int h = room(k, mem_at(nullptr, a.ns, g, nullptr));
        if (h <= 0) continue;
        const int waves = (n + h - 1) / h;
        const double occ = max((double)min(n, h) * CS / sms, 1.0), e = occ <= 1.0 ? 0.6 : occ <= 2.0 ? 0.8 : 0.9;
        const double c = waves * (a.ns * (inv ? 1.0 : 0.15) + g) * occ / e;
        if (c < cost) cost = c, best = per;
    }
    return best;
}
template <class MM, int L, int KIND, bool INV>
bool go(const ConvNttArgs& a, cudaStream_t s) {
    const Kern k = &conv_ntt<MM, L, KIND, INV>;
    // the plan of a shape is asked for once (a handful of shapes a level; one launching thread or several)
    struct Key {
        int ns, nt, jobs, fixed, per;
    };
    static thread_local Key seen[64];
    static thread_local unsigned nseen = 0;
    const int fixed = tune().cntt_g;
    int per = -1;
    for (unsigned i = 0; i < nseen && i < 64 && per < 0; ++i) {
        const Key& e = seen[i];
        if (e.ns == a.ns && e.nt == a.nt && e.jobs == a.njobs && e.fixed == fixed) per = e.per;
    }
    if (per < 0) {
        per = plan(k, a, INV, fixed);
        seen[nseen++ % 64] = {a.ns, a.nt, a.njobs, fixed, per};
    }
    if (per <= 0) return false;
    if constexpr (!INV) {
        if (ntt::inv<W>(&a.inv, s)) return false;
    }
    cudaLaunchAttribute at[2];
    const cudaLaunchConfig_t cfg = config(a.njobs * per, mem_at(nullptr, a.ns, (a.nt + per - 1) / per, nullptr), s, at);
    cudaLaunchKernelEx(&cfg, k, a, per);
    return true;
}
template <class MM, int L>
bool pick(const ConvNttArgs& a, cudaStream_t s) {
    if (a.kind == KIND_RESCALE) return go<MM, L, KIND_RESCALE, true>(a, s);
    return a.ns <= tune().cntt_ns ? go<MM, L, KIND_CONV, true>(a, s) : go<MM, L, KIND_CONV, false>(a, s);
}
// -2: not taken (the card's choice, the words, the shape): the caller issues the separate launches
template <class V, class MM>
int launch(const ConvNttArgs* a, cudaStream_t s) {
    if constexpr (sizeof(V) != 4) return -2;
    else {
        const NttArgs &I = a->inv, &T = a->fwd;
        if (tune().ccols > 0)
            if (const int rc = ccols::launch<MM>(*a, s); rc != -2) return rc;
        if (const int rc = slab::launch<MM>(*a, s); rc != -2) return rc;
        const int most = a->kind == KIND_RESCALE ? tune().rs1 : tune().cntt;
        if (a->njobs * a->nt > most) return -2;
        if (a->ns < 1 || a->ns > SRC_MAX || a->nt < 1 || T.lazy < 1 || ((I.lazy ^ T.lazy) & ~NTT_HALVES) || T.soff || (a->kind == KIND_RESCALE && a->rs.ndrop != a->ns)) return -2;
        if (a->kind < 0 || a->kind > 1 || I.nrows != a->njobs * a->ns || T.nrows != a->njobs * a->nt) return -1;
        if (T.erows > 0 || T.epi < 0 || T.epi > 3 || (T.epi && (!T.eout || !T.ex || !T.es || !T.ess))) return -1;
        ConvNttArgs b = *a;
        b.inv.snum = max(I.snum, 1);
        b.fwd.snum = 1, b.fwd.xnum = max(T.xnum, 1);
        const bool ok = T.lazy >= 2 ? pick<MM, 2>(b, s) : pick<MM, 1>(b, s);
        const int rc = (int)cudaGetLastError();
        return rc ? rc : ok ? 0 : -2;
    }
}
}  // namespace convntt
}  // namespace pc
