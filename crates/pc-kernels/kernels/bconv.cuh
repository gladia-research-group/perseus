// Batched fast base conversion, generic over (W, MM); layout and formula in args.cuh BconvArgs.
// The exact (HPS-corrected) jobs keep FIDESlib's FMA double estimate in source order; on u32 words its rounding u is
// taken from an integer estimate where that estimate is clear of the rounding boundary, else from the double one (the
// same u either way, `int_round`). A launch whose jobs are all exact with 1 to 4 or 13 to 15 sources (BconvArgs::kind,
// u32 words) runs a kernel of that body alone.
#pragma once
#include "arith.cuh"
#include "tune.cuh"

namespace pc {
namespace bconv {
constexpr int BX = 128;  // coefficients per block
constexpr int TG = 32;   // targets per block (blockIdx.y)

// The block's shared tables, one set for every body: M (TG wide, zero past the block's targets), the targets' prime
// ids and rows, and (p, R, Rs, m) of each target (the split reduction's constants)
__shared__ __align__(32) unsigned char sh_m[16 * TG * 8];
__shared__ uint32_t stp[TG], str[TG];
__shared__ uint4 sk[TG];
// the exact jobs (u32 words): c_i = floor(2^59 / b_i) of each source (the job's pool)
__shared__ unsigned long long sh_rc[16];

// u = floor(v + 0.5), v = the source-order FMA estimate sum_i y_i rb_i in doubles, from 64-bit integers where that is
// safe (u32 words, y_i < b_i): F = 2^58 + sum_i y_i c_i <= 2^59 (sum_i y_i / b_i + 1/2) < F + E, E = 1 + sum_i y_i,
// and v + 0.5 (rounded) is within 17 2^-50 < 2^-45 of that real number (each FMA rounds once, v < 16; rb_i once; the
// + 0.5 once more), so floor(F 2^-59) is the estimate's u whenever F mod 2^59 is at least 2^19 and below
// 2^59 - E - 2^19; otherwise (a chance of about ns 2^-31 per coefficient) the estimate itself runs
template <class W, int NY>
__device__ __forceinline__ uint64_t int_round(const W (&y)[NY], int ns, const double* __restrict__ rb) {
    uint64_t f = 1ull << 58, e = 1;
#pragma unroll
    for (int i = 0; i < NY; ++i) {
        if (i < ns) {
            f += (uint64_t)y[i] * sh_rc[i];
            e += (uint64_t)y[i];
        }
    }
    const uint64_t r = f & ((1ull << 59) - 1);
    if (r >= (1ull << 19) && r + e + (1ull << 19) < (1ull << 59)) return f >> 59;
    double v = 0.0;
#pragma unroll
    for (int i = 0; i < NY; ++i)
        if (i < ns) v = __fma_rn((double)y[i], rb[i], v);
    return (uint64_t)floor(v + 0.5);
}

// A centred job (J.exact == 2, JobSpec::centre): the fast lift x + u B has u = round(sum_i y_i / b_i), whose mean over
// uniform y_i is ns / 2; taking that mean for u (odd ns: (ns - 1) / 2 or (ns + 1) / 2 by a multiplicative hash of the
// coefficient index) leaves no bias, only the lift's zero-mean spread. The same u on every target and part of a
// coefficient (a function of its index alone).
__host__ __device__ __forceinline__ uint64_t centre_u(int ns, int idx) {
    return (uint64_t)(ns >> 1) + (uint64_t)((ns & 1) & (((uint32_t)idx * 0x9E3779B1u) >> 31));
}

// NS > 0: every job of the launch path has exactly NS sources (a compile-time count: no predicated source steps)
// EXM: 0 plain jobs, 1 exact jobs, 2 either (J.exact at run time)
// BT: threads (coefficients) of the block
template <class W, class MM, int NS, int EXM, int BT = BX>
__device__ __forceinline__ void bconv_body(const BconvJob& J, const W* __restrict__ src, W* __restrict__ dst,
                                           const W* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    W* const sm = (W*)sh_m;
    using Wd = WideOf<W>;
    constexpr int NY = NS > 0 ? NS : 16;
    // the job's targets split evenly over the gridDim.y blocks (a multiple of 4 each, at most TG): no light last block
    const int per = (((int)J.ntgt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3;
    const int t0 = blockIdx.y * per;
    if (t0 >= (int)J.ntgt) return;
    const int nt = min(per, (int)J.ntgt - t0);
    const int ns = NS > 0 ? NS : (int)J.nsrc;
    const W* P = pool + J.pool_off;
    const W* srow = P;
    const W* sprime = P + ns;
    const W* pre = P + 2 * ns;
    const W* trow = P + 3 * ns;
    const W* tprime = trow + J.ntgt;
    const W* M = tprime + J.ntgt;
    // exact jobs on u32 words: u by `int_round`
    const bool ir = sizeof(W) == 4 && (EXM == 1 || (EXM == 2 && J.exact));
    // J.split (u32 words, every target below 2^30): the sums are reduced as hi 2^32 + lo with 32-bit Shoup products
    // (R = 2^32 mod p, Rs = floor(R 2^32 / p), m = floor(2^32 / p)) from shared memory: the same canonical residue
    // (not the dispatch kernels' exact jobs: measured slower there)
    const bool fast = sizeof(W) == 4 && J.split && (EXM != 2 || !J.exact);
    for (int x = threadIdx.x; x < ns * TG; x += BT) {
        const int i = x / TG, k = x % TG;
        sm[x] = k < nt ? M[i * J.ntgt + t0 + k] : (W)0;
    }
    if (threadIdx.x < TG) {
        const int k = threadIdx.x < nt ? threadIdx.x : 0;
        stp[threadIdx.x] = (uint32_t)tprime[t0 + k];
        str[threadIdx.x] = (uint32_t)trow[t0 + k];
        if (fast) {
            const uint32_t p = (uint32_t)pr[stp[threadIdx.x]].p;
            const uint32_t m = 0xFFFFFFFFu / p;  // floor(2^32 / p): p odd
            const uint32_t R = 0u - m * p;       // 2^32 mod p
            sk[threadIdx.x] = make_uint4(p, R, (uint32_t)(((uint64_t)R << 32) / p), m);
        }
    }
    if (ir && threadIdx.x < ns) {
        // c_i after bmod (args.cuh), 8-byte aligned
        const W* rcw = M + ns * J.ntgt;
        while ((uintptr_t)rcw & 7) ++rcw;
        rcw += (8 / sizeof(W)) * ns + J.ntgt;
        while ((uintptr_t)rcw & 7) ++rcw;
        sh_rc[threadIdx.x] = ((const unsigned long long*)rcw)[threadIdx.x];
    }
    __syncthreads();
    // the predecessor's rows (the INTT's) are read from here on; the job tables above are setup constants
    pdl_wait();
    const int idx = blockIdx.x * BT + threadIdx.x;
    W y[NY];
    double v = 0.0;
#pragma unroll
    for (int i = 0; i < NY; ++i) {
        if (NS > 0 || i < ns) {
            const PrimeConst& q = pr[sprime[i]];
            const W x = src[(size_t)(J.src_off + srow[i]) * N + idx];
            y[i] = J.prescaled ? x : MM::mul(x, pre[i], q);
        } else
            y[i] = 0;
    }
    uint64_t u = 0;
    const W* bmod = nullptr;
    const bool ex = EXM == 1 || (EXM == 2 && J.exact);
    if (EXM != 0 && ex) {
        const W* rbw = M + ns * J.ntgt;
        while ((uintptr_t)rbw & 7) ++rbw;  // 8-byte aligned doubles
        const double* rb = (const double*)rbw;
        if (J.exact == 2) {
            u = centre_u(ns, idx);
        } else if (ir) {
            u = int_round<W, NY>(y, ns, rb);
        } else {
#pragma unroll
            for (int i = 0; i < NY; ++i)
                if (NS > 0 || i < ns) v = __fma_rn((double)y[i], rb[i], v);
            u = (uint64_t)floor(v + 0.5);
        }
        bmod = (const W*)(rb + ns);
    }
    // 4 targets per step: one vector shared load per source (matrix rows are TG wide, zero past nt)
    for (int k = 0; k < nt; k += 4) {
        Wd a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            if (NS > 0 || i < ns) {
                const V4<W> m = load4<W>(sm + i * TG + k);
                const Wd yi = y[i];
                a0 += yi * m.v[0];
                a1 += yi * m.v[1];
                a2 += yi * m.v[2];
                a3 += yi * m.v[3];
            }
        }
        const Wd acc[4] = {a0, a1, a2, a3};
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            if (k + q4 < nt) {
                if constexpr (sizeof(W) == 4) {
                    if (fast) {
                        const uint4 c = sk[k + q4];  // p, R, Rs, m
                        const uint32_t p = c.x;
                        // x mod p for a 64-bit x as hi 2^32 + lo: [0, 4p) before the two min-subtracts (p < 2^30)
                        auto red = [&](uint64_t x) {
                            const uint32_t hi = (uint32_t)(x >> 32), lo = (uint32_t)x;
                            const uint32_t a = hi * c.y - __umulhi(hi, c.z) * p;  // hi R mod p, in [0, 2p)
                            const uint32_t b = lo - __umulhi(lo, c.w) * p;         // lo mod p, in [0, 2p)
                            uint32_t r = a + b;
                            r = min(r, r - 2 * p);
                            return min(r, r - p);
                        };
                        // exact: + u (p - B mod p) in the lazy sum (J.split bounds it, bconv.rs)
                        const uint32_t r = red(EXM != 0 && ex ? acc[q4] + u * (uint64_t)(p - (uint32_t)bmod[t0 + k + q4]) : acc[q4]);
                        dst[(size_t)(J.dst_off + str[k + q4]) * N + idx] = (W)r;
                        continue;
                    }
                }
                const PrimeConst& q = pr[stp[k + q4]];
                const W p = (W)q.p;
                W r = MM::reduce(acc[q4], q);
                if (EXM != 0 && ex) {
                    const W sv = MM::reduce((Wd)u * bmod[t0 + k + q4], q);
                    r = sub<W>(r, sv, p);
                }
                dst[(size_t)(J.dst_off + str[k + q4]) * N + idx] = r;
            }
        }
    }
}

// the body by job kind: exact (HPS) jobs, plain jobs of 13 sources (a full digit of the lean chain, the special set P,
// unrolled at compile time), other plain jobs
template <class W, class MM>
__device__ __forceinline__ void bconv_dispatch(const W* __restrict__ src, W* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                               const W* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    pdl_trigger();
    const BconvJob J = jobs[blockIdx.z];
    if (J.exact && J.nsrc == 15) bconv_body<W, MM, 15, 1>(J, src, dst, pool, pr);  // P and the two tops of the lean chain
    else if (!J.exact && J.nsrc == 13) bconv_body<W, MM, 13, 0>(J, src, dst, pool, pr);
    else bconv_body<W, MM, 0, 2>(J, src, dst, pool, pr);
}

// Two occupancies of one body: up to 48 registers (10 blocks per SM, the shorter per-thread chains) for a launch that
// fits in one wave there, 40 registers (12 blocks per SM) for a larger one, which then runs in fewer waves.
template <class W, class MM>
__global__ void __launch_bounds__(BX, 10) bconv_kernel(const W* __restrict__ src, W* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                   const W* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    bconv_dispatch<W, MM>(src, dst, jobs, pool, pr);
}
template <class W, class MM>
__global__ void __launch_bounds__(BX, 12) bconv_kernel12(const W* __restrict__ src, W* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                         const W* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    bconv_dispatch<W, MM>(src, dst, jobs, pool, pr);
}

// A launch of exact jobs of NS sources only (BconvArgs::kind = NS; u32 words): that body alone (a low-P key switch's
// ModUp of its live digit or ModDown from P': 1 to 4; an alternating user region's ModDown from P: 13; a fused
// relinearization-rescale's from P and its one or two dropped tops: 14, 15), at the two occupancies of the dispatch
// kernels
template <class W, class MM, int NS>
__global__ void __launch_bounds__(BX) bconv_exact_kernel(const W* __restrict__ src, W* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                         const W* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    pdl_trigger();
    bconv_body<W, MM, NS, 1>(jobs[blockIdx.z], src, dst, pool, pr);
}
template <class W, class MM, int NS>
__global__ void __launch_bounds__(BX, 12) bconv_exact_kernel12(const W* __restrict__ src, W* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                               const W* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    pdl_trigger();
    bconv_body<W, MM, NS, 1>(jobs[blockIdx.z], src, dst, pool, pr);
}

// The conversion with its quotients in doubles (u32 words, split jobs; PC_TUNE_BCONV_FP = 2). A target's sum
// S = sum_i y_i m_i is needed mod p only: r = S - Q p with Q = round(S / p) fits in 32 bits, so S and Q p are taken mod
// 2^32 (one low product each) and Q = round(sum_i y_i (m_i / p)) from doubles. The estimate is within 2^-14 of S / p
// (below 2^34, at most 18 roundings and the stored quotients' own), so r lies in (-0.51 p, 0.51 p) and one conditional
// addition gives the canonical residue: the words of `bconv_body`. Per source and target one 32 x 32 -> 64 product
// becomes a low product and a double multiply-add, which sm_100 issues on another pipe at the full double rate; the
// reduction's two high products go. The exact jobs' u is the source-order double estimate itself, and u (p - B mod p)
// joins the sum as one more source.
template <class MM, int NS, int EXM>
__device__ __forceinline__ void bconv_body_f(const BconvJob& J, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                             const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    using W = uint32_t;
    constexpr int NT = NS + (EXM ? 1 : 0);  // terms of a target's sum
    __shared__ __align__(16) double sd[NT * TG];
    __shared__ __align__(16) double srb[NS];
    W* const sm = (W*)sh_m;  // room for 32 rows of u32 words
    const int per = (((int)J.ntgt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3;
    const int t0 = blockIdx.y * per;
    if (t0 >= (int)J.ntgt) return;
    const int nt = min(per, (int)J.ntgt - t0);
    const W* P = pool + J.pool_off;
    const W* srow = P;
    const W* sprime = P + NS;
    const W* pre = P + 2 * NS;
    const W* trow = P + 3 * NS;
    const W* tprime = trow + J.ntgt;
    const W* M = tprime + J.ntgt;
    const W* rbw = M + NS * J.ntgt;
    while ((uintptr_t)rbw & 7) ++rbw;
    const double* rb = (const double*)rbw;
    const W* bmod = (const W*)(rb + NS);
    {
        const int k = threadIdx.x % TG;
        const bool in = k < nt;
        const W p = (W)pr[tprime[t0 + (in ? k : 0)]].p;
        const double pinv = 1.0 / (double)p;
        for (int x = threadIdx.x; x < NT * TG; x += BX) {
            const int i = x / TG;
            const W m = !in ? (W)0 : i < NS ? M[i * J.ntgt + t0 + k] : (W)(p - bmod[t0 + k]);
            sm[x] = m;
            sd[x] = (double)m * pinv;
        }
        if (threadIdx.x < TG) sk[k] = make_uint4(p, in ? (uint32_t)trow[t0 + k] : 0u, 0u, 0u);
        if (EXM && threadIdx.x < NS) srb[threadIdx.x] = rb[threadIdx.x];
    }
    __syncthreads();
    pdl_wait();
    const int idx = blockIdx.x * BX + threadIdx.x;
    constexpr double TWO52 = 4503599627370496.0;
    W y[NT];
    double yd[NT];
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        const W x = src[(size_t)(J.src_off + srow[i]) * N + idx];
        y[i] = J.prescaled ? x : MM::mul(x, pre[i], pr[sprime[i]]);
        yd[i] = __hiloint2double(0x43300000, (int)y[i]) - TWO52;
    }
    if constexpr (EXM != 0) {
        W u;
        if (J.exact == 2) {
            u = (W)centre_u(NS, idx);
        } else {
            double v = 0.0;
#pragma unroll
            for (int i = 0; i < NS; ++i) v = __fma_rn(yd[i], srb[i], v);
            u = (W)floor(v + 0.5);
        }
        y[NS] = u;
        yd[NS] = (double)u;
    }
    for (int k = 0; k < nt; k += 4) {
        W a[4] = {0, 0, 0, 0};
        double Q[4] = {0.0, 0.0, 0.0, 0.0};
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            const V4<W> m = load4<W>(sm + i * TG + k);
            const double2 d0 = *(const double2*)(sd + i * TG + k), d1 = *(const double2*)(sd + i * TG + k + 2);
            const double d[4] = {d0.x, d0.y, d1.x, d1.y};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                a[e] += y[i] * m.v[e];
                Q[e] = __fma_rn(yd[i], d[e], Q[e]);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (k + e < nt) {
                const uint4 c = sk[k + e];  // p, row
                const W r = a[e] - (W)__double2loint(__dadd_rn(Q[e], 1.5 * TWO52)) * c.x;  // in (-0.51 p, 0.51 p) mod 2^32
                dst[(size_t)(J.dst_off + c.y) * N + idx] = min(r, r + c.x);
            }
        }
    }
}
// a job's body by its number of sources: the loop above runs 16 predicated steps for any count but 13
template <class MM, bool FP, int NS>
__device__ __forceinline__ void bconv_plain_ns(const BconvJob& J, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                               const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    if constexpr (FP) bconv_body_f<MM, NS, 0>(J, src, dst, pool, pr);
    else bconv_body<uint32_t, MM, NS, 0>(J, src, dst, pool, pr);
}
template <class MM, bool FP>
__global__ void __launch_bounds__(BX, FP ? 8 : 10) bconv_ns_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                      const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    pdl_trigger();
    const BconvJob J = jobs[blockIdx.z];
    if (!J.exact && J.split) {
        switch (J.nsrc) {
            case 4: return bconv_plain_ns<MM, FP, 4>(J, src, dst, pool, pr);
            case 5: return bconv_plain_ns<MM, FP, 5>(J, src, dst, pool, pr);
            case 6: return bconv_plain_ns<MM, FP, 6>(J, src, dst, pool, pr);
            case 7: return bconv_plain_ns<MM, FP, 7>(J, src, dst, pool, pr);
            case 8: return bconv_plain_ns<MM, FP, 8>(J, src, dst, pool, pr);
            case 9: return bconv_plain_ns<MM, FP, 9>(J, src, dst, pool, pr);
            case 10: return bconv_plain_ns<MM, FP, 10>(J, src, dst, pool, pr);
            case 11: return bconv_plain_ns<MM, FP, 11>(J, src, dst, pool, pr);
            case 12: return bconv_plain_ns<MM, FP, 12>(J, src, dst, pool, pr);
            case 13: return bconv_plain_ns<MM, FP, 13>(J, src, dst, pool, pr);
            default: break;
        }
    }
    bconv_body<uint32_t, MM, 0, 2>(J, src, dst, pool, pr);
}
// jobs all exact with NS sources (BconvArgs::kind) in doubles; a job past the split bound runs the integer body
template <class MM, int NS>
__global__ void __launch_bounds__(BX) bconv_exact_f_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                           const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    pdl_trigger();
    const BconvJob J = jobs[blockIdx.z];
    if (J.split) bconv_body_f<MM, NS, 1>(J, src, dst, pool, pr);
    else bconv_body<uint32_t, MM, NS, 1>(J, src, dst, pool, pr);
}

// Wide jobs (ABI 20): up to MW sources (u32 words: 48; u64: 16): each thread's first 16 y_i in registers, the rest
// in shared memory; otherwise the body above (same sums, same reductions, the exact estimate in source order).
template <class W>
__host__ __device__ constexpr int wide_max() { return sizeof(W) == 4 ? 48 : 16; }

template <class W, class MM>
__global__ void __launch_bounds__(BX) bconv_wide_kernel(const W* __restrict__ src, W* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                        const W* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    using Wd = WideOf<W>;
    constexpr int MW = wide_max<W>();
    const BconvJob J = jobs[blockIdx.z];
    const int per = (((int)J.ntgt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3;
    const int t0 = blockIdx.y * per;
    if (t0 >= (int)J.ntgt) return;
    const int nt = min(per, (int)J.ntgt - t0);
    const int ns = min((int)J.nsrc, MW);
    const W* P = pool + J.pool_off;
    const W* srow = P;
    const W* sprime = P + J.nsrc;
    const W* pre = P + 2 * J.nsrc;
    const W* trow = P + 3 * J.nsrc;
    const W* tprime = trow + J.ntgt;
    const W* M = tprime + J.ntgt;
    __shared__ __align__(32) W sm[MW * TG];
    __shared__ W ys[(MW > 16 ? MW - 16 : 1) * BX];
    __shared__ uint32_t stp[TG], str[TG];
    __shared__ uint32_t sp_[TG], sR[TG], sRs[TG], sm32[TG];
    const bool fast = sizeof(W) == 4 && J.split && !J.exact;
    for (int x = threadIdx.x; x < ns * TG; x += BX) {
        const int i = x / TG, k = x % TG;
        sm[x] = k < nt ? M[i * J.ntgt + t0 + k] : (W)0;
    }
    if (threadIdx.x < TG) {
        const int k = threadIdx.x < nt ? threadIdx.x : 0;
        stp[threadIdx.x] = (uint32_t)tprime[t0 + k];
        str[threadIdx.x] = (uint32_t)trow[t0 + k];
        if (fast) {
            const uint32_t p = (uint32_t)pr[stp[threadIdx.x]].p;
            const uint32_t m = 0xFFFFFFFFu / p;
            const uint32_t R = 0u - m * p;
            sp_[threadIdx.x] = p;
            sm32[threadIdx.x] = m;
            sR[threadIdx.x] = R;
            sRs[threadIdx.x] = (uint32_t)(((uint64_t)R << 32) / p);
        }
    }
    const int idx = blockIdx.x * BX + threadIdx.x;
    const double* rb = nullptr;
    const W* bmod = nullptr;
    if (J.exact) {
        const W* rbw = M + J.nsrc * J.ntgt;
        while ((uintptr_t)rbw & 7) ++rbw;
        rb = (const double*)rbw;
        bmod = (const W*)(rb + J.nsrc);
    }
    double v = 0.0;
    W yr[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < ns) {
            const PrimeConst& q = pr[sprime[i]];
            const W x = src[(size_t)(J.src_off + srow[i]) * N + idx];
            yr[i] = J.prescaled ? x : MM::mul(x, pre[i], q);
            if (J.exact) v = __fma_rn((double)yr[i], rb[i], v);
        } else
            yr[i] = 0;
    }
    for (int i = 16; i < ns; ++i) {
        const PrimeConst& q = pr[sprime[i]];
        const W x = src[(size_t)(J.src_off + srow[i]) * N + idx];
        const W y = J.prescaled ? x : MM::mul(x, pre[i], q);
        ys[(i - 16) * BX + threadIdx.x] = y;
        if (J.exact) v = __fma_rn((double)y, rb[i], v);
    }
    const uint64_t u = J.exact == 2 ? centre_u(ns, idx) : J.exact ? (uint64_t)floor(v + 0.5) : 0;
    __syncthreads();
    for (int k = 0; k < nt; k += 4) {
        Wd a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < ns) {
                const V4<W> m = load4<W>(sm + i * TG + k);
                const Wd yi = yr[i];
                a0 += yi * m.v[0];
                a1 += yi * m.v[1];
                a2 += yi * m.v[2];
                a3 += yi * m.v[3];
            }
        }
#pragma unroll 4
        for (int i = 16; i < ns; ++i) {
            const V4<W> m = load4<W>(sm + i * TG + k);
            const Wd yi = ys[(i - 16) * BX + threadIdx.x];
            a0 += yi * m.v[0];
            a1 += yi * m.v[1];
            a2 += yi * m.v[2];
            a3 += yi * m.v[3];
        }
        const Wd acc[4] = {a0, a1, a2, a3};
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            if (k + q4 < nt) {
                if constexpr (sizeof(W) == 4) {
                    if (fast) {
                        const uint32_t p = sp_[k + q4];
                        const uint32_t hi = (uint32_t)(acc[q4] >> 32), lo = (uint32_t)acc[q4];
                        uint32_t a = hi * sR[k + q4] - __umulhi(hi, sRs[k + q4]) * p;
                        a = a >= p ? a - p : a;
                        uint32_t b = lo - __umulhi(lo, sm32[k + q4]) * p;
                        b = b >= p ? b - p : b;
                        a += b;
                        dst[(size_t)(J.dst_off + str[k + q4]) * N + idx] = (W)(a >= p ? a - p : a);
                        continue;
                    }
                }
                const PrimeConst& q = pr[stp[k + q4]];
                const W p = (W)q.p;
                W r = MM::reduce(acc[q4], q);
                if (J.exact) {
                    const W sv = MM::reduce((Wd)u * bmod[t0 + k + q4], q);
                    r = sub<W>(r, sv, p);
                }
                dst[(size_t)(J.dst_off + str[k + q4]) * N + idx] = r;
            }
        }
    }
}

template <class W, class MM>
int launch_wide(const BconvArgs* a, cudaStream_t s) {
    if (a->njobs == 0) return 0;
    dim3 grid(N / BX, (a->max_tgt + TG - 1) / TG, a->njobs);
    bconv_wide_kernel<W, MM><<<grid, BX, 0, s>>>((const W*)a->src, (W*)a->dst, a->jobs, (const W*)a->pool, a->pr);
    return (int)cudaGetLastError();
}

// SMs of the current device (cached; a failed query selects the one-wave kernel everywhere)
inline int num_sms() {
    static int n = 0;
    if (!n) {
        int d = 0, v = 0;
        n = cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d) == cudaSuccess && v > 0 ? v : 1 << 20;
    }
    return n;
}

}  // namespace bconv
}  // namespace pc
#include "bconv_tc.cuh"
#include "bconv_tcl.cuh"
namespace pc {
namespace bconv {
template <class W, class MM>
int launch(const BconvArgs* a, cudaStream_t s) {
    if (a->njobs == 0) return 0;
    dim3 grid(N / BX, (a->max_tgt + TG - 1) / TG, a->njobs);
    // a launch short of one wave at 12 blocks per SM: each job's targets over more blocks (down to 8 each), so the
    // wave fills and every thread's chain is shorter (the sources are read once more per extra block, from L2)
    const Tune& tn = tune();
    if constexpr (sizeof(W) == 4) {
        if (tn.bconv_tc05 > 0 && a->njobs >= tn.bconv_tc05_min && (a->pad & 1)) {
            const int rc = pc_bconv_tc05(a, tn.bconv_tc05, s);
            if (rc != -2) return rc;
        }
        if (tn.bconv_tc > 0 && a->max_tgt >= tn.bconv_tc_min) {
            dim3 g(N / TCX, grid.y, grid.z);
            const long wv = (long)tn.bconv_tc * num_sms(), py = (long)g.x * g.z;
            const int m = (a->max_tgt + tn.bconv_min - 1) / tn.bconv_min;
            if ((long)g.y * py < wv && (int)g.y < m) g.y = (unsigned)max((long)g.y, min((long)m, wv / py));
            cudaLaunchAttribute pa[1];
            pa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            pa[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t c = {};
            c.gridDim = g, c.blockDim = dim3(TCX), c.stream = s, c.attrs = pa, c.numAttrs = 1;
            if (tn.bconv_loop > 0 && (a->pad & 1)) {
                c.gridDim.x = tcl_blocks((long)g.y * g.z, 4l * num_sms());
                const int rows = (int)(g.y * g.z);
                if (rows <= tn.bconv_quick && a->hjobs) {
                    const int rc = pc_bconv_quick(a, (tn.bconv_quick_fp & 3) | (tn.bconv_quick_fill > 0 && (int)c.gridDim.x > num_sms() ? 8 : 0), tn.bconv_quick_fill > 0 ? min((int)c.gridDim.x, num_sms()) : (int)c.gridDim.x, (int)g.y, s);
                    if (rc != -2) return rc;
                }
                const bool line = rows <= tn.bconv_line, tab = rows <= tn.bconv_tab && (a->pad & 2);
                if (line || tab) {
                    const int rc = pc_bconv_line(a, line, tab, (int)c.gridDim.x, (int)g.y, s);
                    if (rc != -2) return rc;
                }
                cudaLaunchKernelEx(&c, bconv_tcl_kernel<MM>, (const uint32_t*)a->src, (uint32_t*)a->dst, a->jobs, (const uint32_t*)a->pool, a->pr);
                return (int)cudaGetLastError();
            }
            cudaLaunchKernelEx(&c, bconv_tc_kernel<MM, 1>, (const uint32_t*)a->src, (uint32_t*)a->dst, a->jobs, (const uint32_t*)a->pool, a->pr);
            return (int)cudaGetLastError();
        }
    }
    const long wave = (long)tn.bconv_wave * num_sms(), per_y = (long)grid.x * grid.z;
    const int most = (a->max_tgt + tn.bconv_min - 1) / tn.bconv_min;
    if ((long)grid.y * per_y < wave && (int)grid.y < most) grid.y = (unsigned)max((long)grid.y, min((long)most, wave / per_y));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(BX);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const bool big = (long)grid.x * grid.y * grid.z > (long)tn.bconv_big * num_sms();
    const W* sp = (const W*)a->src;
    W* dp = (W*)a->dst;
    const W* pp = (const W*)a->pool;
    if constexpr (sizeof(W) == 4) {
        if (tn.bconv_fp >= 2 && a->kind) {
            void (*k)(const W*, W*, const BconvJob*, const W*, const PrimeConst*) = nullptr;
            switch (a->kind) {
                case 1: k = bconv_exact_f_kernel<MM, 1>; break;
                case 2: k = bconv_exact_f_kernel<MM, 2>; break;
                case 3: k = bconv_exact_f_kernel<MM, 3>; break;
                case 4: k = bconv_exact_f_kernel<MM, 4>; break;
                case 13: k = bconv_exact_f_kernel<MM, 13>; break;
                case 14: k = bconv_exact_f_kernel<MM, 14>; break;
                case 15: k = bconv_exact_f_kernel<MM, 15>; break;
                default: break;
            }
            if (k) {
                cudaLaunchKernelEx(&cfg, k, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            }
        }
        if (tn.bconv_fp && !a->kind) {
            if (tn.bconv_fp >= 2) cudaLaunchKernelEx(&cfg, bconv_ns_kernel<MM, true>, sp, dp, a->jobs, pp, a->pr);
            else cudaLaunchKernelEx(&cfg, bconv_ns_kernel<MM, false>, sp, dp, a->jobs, pp, a->pr);
            return (int)cudaGetLastError();
        }
        switch (a->kind) {
            case 13:
                if (big) cudaLaunchKernelEx(&cfg, bconv_exact_kernel12<W, MM, 13>, sp, dp, a->jobs, pp, a->pr);
                else cudaLaunchKernelEx(&cfg, bconv_exact_kernel<W, MM, 13>, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            case 14:
                if (big) cudaLaunchKernelEx(&cfg, bconv_exact_kernel12<W, MM, 14>, sp, dp, a->jobs, pp, a->pr);
                else cudaLaunchKernelEx(&cfg, bconv_exact_kernel<W, MM, 14>, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            case 15:
                if (big) cudaLaunchKernelEx(&cfg, bconv_exact_kernel12<W, MM, 15>, sp, dp, a->jobs, pp, a->pr);
                else cudaLaunchKernelEx(&cfg, bconv_exact_kernel<W, MM, 15>, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            case 1:
                if (big) cudaLaunchKernelEx(&cfg, bconv_exact_kernel12<W, MM, 1>, sp, dp, a->jobs, pp, a->pr);
                else cudaLaunchKernelEx(&cfg, bconv_exact_kernel<W, MM, 1>, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            case 2:
                if (big) cudaLaunchKernelEx(&cfg, bconv_exact_kernel12<W, MM, 2>, sp, dp, a->jobs, pp, a->pr);
                else cudaLaunchKernelEx(&cfg, bconv_exact_kernel<W, MM, 2>, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            case 3:
                if (big) cudaLaunchKernelEx(&cfg, bconv_exact_kernel12<W, MM, 3>, sp, dp, a->jobs, pp, a->pr);
                else cudaLaunchKernelEx(&cfg, bconv_exact_kernel<W, MM, 3>, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            case 4:
                if (big) cudaLaunchKernelEx(&cfg, bconv_exact_kernel12<W, MM, 4>, sp, dp, a->jobs, pp, a->pr);
                else cudaLaunchKernelEx(&cfg, bconv_exact_kernel<W, MM, 4>, sp, dp, a->jobs, pp, a->pr);
                return (int)cudaGetLastError();
            default:
                break;
        }
    }
    if (big)
        cudaLaunchKernelEx(&cfg, bconv_kernel12<W, MM>, sp, dp, a->jobs, pp, a->pr);
    else
        cudaLaunchKernelEx(&cfg, bconv_kernel<W, MM>, sp, dp, a->jobs, pp, a->pr);
    return (int)cudaGetLastError();
}
}  // namespace bconv
}  // namespace pc
