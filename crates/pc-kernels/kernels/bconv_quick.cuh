// The short launches' conversion with its loads in one round (PC_TUNE_BCONV_QUICK; u32 words, the same words). The machine code
// of bconv_tcl.cuh and bconv_line.cuh waits for each of a lane's four source words before it asks for the next (the Shoup
// product after each load waits for it even where `prescaled` predicates it off), and a block set up after its predecessor
// ended first waits for its job, then its table. Here the jobs come in the kernel's arguments, every source is one row
// after the first, and the sources are asked for before the table's words are waited for: one wait on the L2 cache in place
// of four (blocks set up early) or six to seven. Only launches whose jobs are all prescaled, with their sources in
// consecutive rows and with a table (bconv_table.cuh): BconvArgs::hjobs is null for the others.
// The exact jobs' u: G = sum_i sum_a y_ia floor(2^(8a + s + 8) / b_i) / 2^8 from one more tensor-core product (all four
// coefficients of a lane at once, one shuffle), 2^s V - 4 ns - 1 < G <= 2^s V for V = sum_i y_i / b_i; or (FP & 1) from double
// multiply-adds rounded to 2^-27, within 2.01 units. Where the bracket holds a rounding boundary the source-order double
// estimate itself decides, as in bconv.cuh.
// FP & 2: the last reduction's quotient from one double multiply-add in place of a high product.
// QuickJobs::fill (PC_TUNE_BCONV_QUICK_FILL): one block a job, part and SM where 256 did not divide by the SMs (148: some got
// four of 512 blocks, others three); the lines are shared evenly and most warps make two turns, the second's words on their
// way during the first's products.
// FP & 4 (bench/smallconv.cu only): arithmetic alone, the source words made up in registers and no word stored.
#pragma once
#include "bconv.cuh"
#include "bconv_table.cuh"

namespace pc {
namespace bconv {
constexpr int QJ = 16;  // most jobs of a launch
struct QuickJobs {
    int per[QJ];        // targets a block, of each job
    int fill;           // 1: the warps of a block are gridDim.x lines apart, so any count of blocks shares the lines evenly
    BconvJob jobs[QJ];  // BconvArgs::hjobs: src_off = the first source's row, prescaled = the shift s of the exact jobs
};
#ifdef PC_HOST_EMU
static long near_n = 0;
#endif
__shared__ uint4 sh_u[32];       // of each lane: the bytes of the scaled 1 / b_i, two k-steps
__shared__ double2 sh_fr[TG];    // of each target: 2^16 / p rounded down to a multiple of 2^-52, 1.5 2^52 - 2^52 times it
__shared__ double sh_rb[16];     // 1 / b_i

template <int EXM, int FP>
__device__ __forceinline__ void bconv_body_quick(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const uint32_t* __restrict__ pool,
                                                 const int per, const uint32_t src_off, const uint32_t dst_off, const int ns, const int ntgt,
                                                 const uint32_t pool_off, const uint32_t exact, const uint32_t shift, const uint32_t place, const int fill) {
    const int t0 = blockIdx.y * per;
    if (t0 >= ntgt) return;
    const int nt = min(per, ntgt - t0), nt4 = (ntgt + 3) & ~3, tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint4* const tab = (const uint4*)pool + place;
    const uint32_t* rbw = pool + pool_off + 3 * ns + 2 * ntgt + ns * ntgt;  // 1 / b_i, 8-byte aligned (args.cuh)
    if ((uintptr_t)rbw & 7) ++rbw;
    const double* const rb = (const double*)rbw;
    const int nf = ((nt + 3) >> 2) * 64;
    const bool two = ns + EXM > 8;
    static_assert(TG / 4 * 64 <= 2 * TCX, "two reads a thread hold a block's constants");
    // every load of the setup is asked for before any of them is used
    uint4 f0, f1, s, uf;
    double2 fr;
    double r1;
    if (tid < nf) f0 = tab[TAB_SK + nt4 + (t0 >> 2) * 64 + tid];
    if (tid + TCX < nf) f1 = tab[TAB_SK + nt4 + (t0 >> 2) * 64 + tid + TCX];
    if (tid < nt) {
        s = tab[TAB_SK + t0 + tid];
        if constexpr ((FP & 2) != 0) fr = ((const double2*)tab)[TAB_SK + 17 * nt4 + 32 + t0 + tid];
    }
    if constexpr (EXM != 0) {
        if constexpr ((FP & 1) != 0) {
            if (tid < ns) r1 = rb[tid];
        } else if (tid < 32)
            uf = tab[TAB_SK + 17 * nt4 + tid];
    }
    pdl_wait();
    int w = fill ? blockIdx.x + gridDim.x * (tid >> 5) : blockIdx.x * (TCX / 32) + (tid >> 5);
    uint2 v[4][2];
    auto load = [&] {
        const uint32_t* const row = src + (size_t)(src_off + t) * N + w * 32 + 2 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j][0] = v[j][1] = make_uint2(0, 0);
            if constexpr ((FP & 4) != 0) {
                const uint32_t z = (uint32_t)(w * 32 + 2 * g + 64 * j + t) * 0x9E3779B1u;
                if (4 * j + t < ns) v[j][0] = make_uint2(z >> 5, (z ^ 0x5bd1e995u) >> 5), v[j][1] = make_uint2((z ^ 0x2545F491u) >> 5, (z ^ 0x71374491u) >> 5);
            } else if (4 * j + t < ns)
                v[j][0] = *(const uint2*)(row + (size_t)(4 * j) * N), v[j][1] = *(const uint2*)(row + (size_t)(4 * j) * N + 16);
        }
    };
    if (w < N / 32) load();
    if (tid < nf) ((uint4*)frag)[tid] = f0;
    if (tid + TCX < nf) ((uint4*)frag)[tid + TCX] = f1;
    if (tid < nt) {
        s.z += dst_off;
        sk[tid] = s;
        if constexpr ((FP & 2) != 0) sh_fr[tid] = fr;
    }
    if constexpr (EXM != 0) {
        if constexpr ((FP & 1) != 0) {
            if (tid < ns) sh_rb[tid] = r1;
        } else if (tid < 32)
            sh_u[tid] = uf;
    }
    __syncthreads();
    while (w < N / 32) {
        const int idx = w * 32 + 2 * g;
        uint32_t y[2][2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int d = 0; d < 2; ++d) y[d][j >> 1][2 * (j & 1)] = v[j][d].x, y[d][j >> 1][2 * (j & 1) + 1] = v[j][d].y;
        if constexpr (EXM != 0) {
            uint32_t u[4];
            if (exact == 2) {
#pragma unroll
                for (int e = 0; e < 4; ++e) u[e] = (uint32_t)centre_u(ns, idx + 16 * (e >> 1) + (e & 1));
            } else {
                uint32_t h[4], sh, lo, hi;  // h: V + 1/2 in units of 2^-sh; lo, hi: its distance from a whole number at which u is sure
                if constexpr ((FP & 1) != 0) {
                    double q[4] = {0.0, 0.0, 0.0, 0.0};
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (4 * j + t < ns) {
                            const double b = sh_rb[4 * j + t];
#pragma unroll
                            for (int e = 0; e < 4; ++e) q[e] = __fma_rn(__hiloint2double(0x43300000, (int)y[e >> 1][j >> 1][2 * (j & 1) + (e & 1)]) - 4503599627370496.0, b, q[e]);
                        }
#pragma unroll
                    for (int e = 0; e < 4; ++e) h[e] = (uint32_t)__double2loint(__dadd_rn(q[e], 50331648.0));  // 1.5 2^25: units of 2^-27
#pragma unroll
                    for (int e = 0; e < 4; ++e) h[e] += (uint32_t)__shfl_xor_sync(0xFFFFFFFFu, h[e], 1);
#pragma unroll
                    for (int e = 0; e < 4; ++e) h[e] += (uint32_t)__shfl_xor_sync(0xFFFFFFFFu, h[e], 2);
                    sh = 27, lo = 3, hi = 3;
                } else {
                    const uint4 b = sh_u[lane];
                    int c[2][4] = {};
#pragma unroll
                    for (int d = 0; d < 2; ++d) mma_u8(c[d], y[d][0], b.x, b.y);
                    if (ns > 8) {
#pragma unroll
                        for (int d = 0; d < 2; ++d) mma_u8(c[d], y[d][1], b.z, b.w);
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t c0 = (uint32_t)c[e >> 1][2 * (e & 1)], c1 = (uint32_t)c[e >> 1][2 * (e & 1) + 1];
                        h[e] = t & 1 ? (c0 << 8) + (c1 << 16) : (c0 >> 8) + c1;
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) h[e] += (uint32_t)__shfl_xor_sync(0xFFFFFFFFu, h[e], 1);
                    sh = shift, lo = 1, hi = 4 * (uint32_t)ns + 2;
                }
                const uint32_t one = 1u << sh, room = one - lo - hi;
                bool near = false;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    h[e] += one >> 1;
                    near |= (h[e] & (one - 1)) - lo > room;
                    u[e] = h[e] >> sh;
                }
                if (near) {
#ifdef PC_HOST_EMU
                    ++near_n;
#endif
                    double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
#pragma unroll 1
                    for (int i = 0; i < ns; ++i) {
                        const uint32_t* const row = src + (size_t)(src_off + i) * N + idx;
                        const uint2 x0 = *(const uint2*)row, x1 = *(const uint2*)(row + 16);
                        const double b = rb[i];
                        q0 = __fma_rn((double)x0.x, b, q0), q1 = __fma_rn((double)x0.y, b, q1), q2 = __fma_rn((double)x1.x, b, q2), q3 = __fma_rn((double)x1.y, b, q3);
                    }
                    u[0] = (uint32_t)floor(q0 + 0.5), u[1] = (uint32_t)floor(q1 + 0.5), u[2] = (uint32_t)floor(q2 + 0.5), u[3] = (uint32_t)floor(q3 + 0.5);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (4 * j + t == ns)
#pragma unroll
                    for (int e = 0; e < 4; ++e) y[e >> 1][j >> 1][2 * (j & 1) + (e & 1)] = u[e];
        }
        w += gridDim.x * (TCX / 32);
        if (w < N / 32) load();  // the next turn's words arrive during this one's products
        for (int k = 0; k < nt; k += 4) {
            const uint4* const fg = (const uint4*)(frag + ((k >> 2) * 32 + lane) * 8);
            int c[2][2][4] = {};
            const uint4 b = fg[0];
#pragma unroll
            for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][0], b.x, b.y), mma_u8(c[d][1], y[d][0], b.z, b.w);
            if (two) {
                const uint4 b2 = fg[1];
#pragma unroll
                for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][1], b2.x, b2.y), mma_u8(c[d][1], y[d][1], b2.z, b2.w);
            }
            if (k + t < nt) {
                const uint4 z = sk[k + t];  // p, floor(2^48 / p), row of dst, -p
                double2 q;
                if constexpr ((FP & 2) != 0) q = sh_fr[k + t];
                uint32_t* const out = dst + (size_t)z.z * N + idx;
                uint32_t r[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int d = e >> 1, m = 2 * (e & 1);
                    const uint32_t lo = (uint32_t)c[d][0][m] + ((uint32_t)c[d][0][m + 1] << 8), hi = (uint32_t)c[d][1][m] + ((uint32_t)c[d][1][m + 1] << 8);
                    const uint32_t top = hi + (lo >> 16);  // the sum's floor / 2^16, below 2^31
                    if constexpr ((FP & 2) != 0) {
                        // the nearest whole number to top 2^16 / p: the rest lies in (-0.51 p, 0.51 p)
                        const uint32_t x = lo + (hi << 16) + (uint32_t)__double2loint(__fma_rn(__hiloint2double(0x43300000, (int)top), q.x, q.y)) * z.w;
                        r[e] = min(x, x + z.x);
                    } else {
                        const uint32_t x = lo + (hi << 16) + __umulhi(top, z.y) * z.w;  // in [0, 1.27 p)
                        r[e] = min(x, x - z.x);
                    }
                }
                if ((FP & 4) == 0 || (r[0] & r[1] & r[2] & r[3]) == 0xFFFFFFFFu)  // never: reduced words
                    *(uint2*)out = make_uint2(r[0], r[1]), *(uint2*)(out + 16) = make_uint2(r[2], r[3]);
            }
        }
    }
}

template <int FP>
__global__ void __launch_bounds__(TCX, 4) bconv_quick_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const uint32_t* __restrict__ pool, const QuickJobs a) {
    pdl_trigger();
    const int z = blockIdx.z, per = a.per[z];
    const uint32_t so = a.jobs[z].src_off, to = a.jobs[z].dst_off, ns = a.jobs[z].nsrc, nt = a.jobs[z].ntgt, po = a.jobs[z].pool_off, ex = a.jobs[z].exact, sh = a.jobs[z].prescaled, pl = a.jobs[z].split >> 1;
    if (ex) bconv_body_quick<1, FP>(src, dst, pool, per, so, to, (int)ns, (int)nt, po, ex, sh, pl, a.fill);
    else bconv_body_quick<0, FP>(src, dst, pool, per, so, to, (int)ns, (int)nt, po, ex, sh, pl, a.fill);
}
}  // namespace bconv
}  // namespace pc
