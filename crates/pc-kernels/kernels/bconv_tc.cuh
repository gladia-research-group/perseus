// Base conversion with its matrix product on the int8 tensor cores (u32 words; PC_TUNE_BCONV_TC). Included by bconv.cuh.
// A target's sum S = sum_i y_i m_i is needed mod p only. With y_i = sum_a y_ia 2^(8a) and w_ia = m_i 2^(8a) mod p, written in
// bytes w_ia = sum_b w_iab 2^(8b):  S = c0 + c1 2^8 + c2 2^16 + c3 2^24 (mod p),  c_b = sum_i sum_a y_ia w_iab  (< 2^22 for 16
// sources). Four int32 sums a word, not the 16 byte products: one mma.m16n8k32 takes 8 sources (32 bytes) of 16 coefficients
// into 8 of those sums, and the words y_i are its operand as they are. The sum is below 2^46.1, so one high product gives its
// quotient within 0.27 and one conditional subtraction the canonical residue: the words of `bconv_body`.
// Exact jobs: u (p - B mod p) is one more source. A job of more than 16 of them, or with a target past 2^30, runs `bconv_body`.
#pragma once

namespace pc {
namespace bconv {
constexpr int TCX = 256;  // coefficients per block: 8 warps of 32
// the constants' bytes, b's fragments: [targets / 4][lane][k-step][pair of b's rows][b0, b1]
__shared__ __align__(16) uint32_t frag[TG / 4 * 32 * 8];

#ifndef PC_HOST_EMU
// c += a b^T: a = 16 rows x 32 bytes, b = 8 rows x 32 bytes, c = 16 x 8. Lane 4 g + t holds bytes 4 t .. 4 t + 3 of rows g, g + 8
// (a[0], a[1]) and 16 further on (a[2], a[3]); the same bytes of b's row g; and c(g, 2t), c(g, 2t + 1), c(g + 8, 2t), c(g + 8, 2t + 1)
__device__ __forceinline__ void mma_u8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bperm(uint32_t a, uint32_t b, uint32_t s) { return __byte_perm(a, b, s); }
#endif

// EXM: 0 plain jobs, 1 exact jobs
template <class MM, int EXM>
__device__ __forceinline__ void bconv_body_tc(const BconvJob& J, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                              const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    using W = uint32_t;
    const int per = (((int)J.ntgt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3;
    const int t0 = blockIdx.y * per;
    if (t0 >= (int)J.ntgt) return;
    const int nt = min(per, (int)J.ntgt - t0);
    const int ns = (int)J.nsrc, nk = ns + EXM;  // sources of the product: the job's and u
    const W* P = pool + J.pool_off;
    const W* srow = P;
    const W* sprime = P + ns;
    const W* pre = P + 2 * ns;
    const W* trow = P + 3 * ns;
    const W* tprime = trow + J.ntgt;
    const W* M = tprime + J.ntgt;
    const W* rbw = M + ns * J.ntgt;
    while ((uintptr_t)rbw & 7) ++rbw;  // the exact jobs' tables (args.cuh): 1 / b_i, B mod t, floor(2^59 / b_i)
    const double* rb = (const double*)rbw;
    const W* bmod = (const W*)(rb + ns);
    const int k0 = threadIdx.x % TG;  // the thread's target: TCX is a multiple of TG
    if (k0 < nt) {
        const int k = k0;
        const uint32_t p = (uint32_t)pr[tprime[t0 + k]].p, mu = (uint32_t)((1ull << 48) / p), m8 = mu >> 8;  // floor(2^40 / p)
        if (threadIdx.x < TG) sk[k] = make_uint4(p, mu, (uint32_t)trow[t0 + k], 0u - p);
#pragma unroll 1
        for (int i = threadIdx.x / TG; i < 16; i += TCX / TG) {
            uint32_t w[4] = {i < ns ? M[i * J.ntgt + t0 + k] : EXM && i == ns ? p - bmod[t0 + k] : 0u, 0u, 0u, 0u};
#pragma unroll
            for (int a = 1; a < 4; ++a) {
                const uint32_t r = (w[a - 1] << 8) - __umulhi(w[a - 1], m8) * p;  // 2^8 w mod p, in [0, 2p)
                w[a] = min(r, r - p);
            }
            // the 4 x 4 bytes transposed: o[b] = byte b of w[0 .. 3]
            const uint32_t l0 = bperm(w[0], w[1], 0x5140), l1 = bperm(w[2], w[3], 0x5140), h0 = bperm(w[0], w[1], 0x7362), h1 = bperm(w[2], w[3], 0x7362);
            const uint32_t o[4] = {bperm(l0, l1, 0x5410), bperm(l0, l1, 0x7632), bperm(h0, h1, 0x5410), bperm(h0, h1, 0x7632)};
#pragma unroll
            for (int b = 0; b < 4; ++b)  // b's row 2 (k mod 4) + (b mod 2) of the pair b / 2, bytes of source i
                frag[((k >> 2) * 32 + 4 * (2 * (k & 3) + (b & 1)) + (i & 3)) * 8 + (i >> 3) * 4 + (b >> 1) * 2 + ((i >> 2) & 1)] = o[b];
        }
    }
    if (EXM && threadIdx.x < ns) {
        const W* rcw = bmod + J.ntgt;
        while ((uintptr_t)rcw & 7) ++rcw;
        sh_rc[threadIdx.x] = ((const unsigned long long*)rcw)[threadIdx.x];
    }
    __syncthreads();
    pdl_wait();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    // the warp's 32 coefficients: a product's rows g and g + 8 are the neighbours 2 g and 2 g + 1, two products
    const int idx = blockIdx.x * TCX + (threadIdx.x & ~31) + 2 * g;
    const bool two = nk > 8;
    uint32_t y[2][2][4];  // [product][k-step][a]
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = 4 * j + t;
        uint2 v[2] = {make_uint2(0, 0), make_uint2(0, 0)};
        if (i < ns) {
            const W* row = src + (size_t)(J.src_off + srow[i]) * N + idx;
            v[0] = *(const uint2*)row, v[1] = *(const uint2*)(row + 16);
            if (!J.prescaled) {
                const PrimeConst& q = pr[sprime[i]];
                const W f = pre[i];
#pragma unroll
                for (int d = 0; d < 2; ++d) v[d].x = MM::mul(v[d].x, f, q), v[d].y = MM::mul(v[d].y, f, q);
            }
        }
#pragma unroll
        for (int d = 0; d < 2; ++d) y[d][j >> 1][2 * (j & 1)] = v[d].x, y[d][j >> 1][2 * (j & 1) + 1] = v[d].y;
    }
    if constexpr (EXM != 0) {
        // u by `int_round`'s integers, the sum over the sources spread on the four lanes t; its error term taken at its
        // bound ns 2^32 (the estimate in doubles runs a little more often, and gives the same u)
#pragma unroll
        for (int d = 0; d < 2; ++d)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int ix = idx + 16 * d + e;
                uint32_t u;
                if (J.exact == 2) {
                    u = (uint32_t)centre_u(ns, ix);
                } else {
                    unsigned long long f = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (4 * j + t < ns) f += (unsigned long long)y[d][j >> 1][2 * (j & 1) + e] * sh_rc[4 * j + t];
                    f += __shfl_xor_sync(0xFFFFFFFFu, f, 1);
                    f += __shfl_xor_sync(0xFFFFFFFFu, f, 2);
                    f += 1ull << 58;
                    const unsigned long long r = f & ((1ull << 59) - 1);
                    u = (uint32_t)(f >> 59);
                    if (r < (1ull << 19) || r + ((unsigned long long)ns << 32) + 1 + (1ull << 19) >= (1ull << 59)) {
                        double v = 0.0;
                        for (int i = 0; i < ns; ++i) {
                            const W x = src[(size_t)(J.src_off + srow[i]) * N + ix];
                            v = __fma_rn((double)(J.prescaled ? x : MM::mul(x, pre[i], pr[sprime[i]])), rb[i], v);
                        }
                        u = (uint32_t)floor(v + 0.5);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (4 * j + t == ns) y[d][j >> 1][2 * (j & 1) + e] = u;
            }
    }
    for (int k = 0; k < nt; k += 4) {
        const uint4* fr = (const uint4*)(frag + ((k >> 2) * 32 + lane) * 8);
        int c[2][2][4] = {};  // [product][pair of b's rows]
        const uint4 b = fr[0];
#pragma unroll
        for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][0], b.x, b.y), mma_u8(c[d][1], y[d][0], b.z, b.w);
        if (two) {
            const uint4 b2 = fr[1];
#pragma unroll
            for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][1], b2.x, b2.y), mma_u8(c[d][1], y[d][1], b2.z, b2.w);
        }
        if (k + t < nt) {
            const uint4 s = sk[k + t];  // p, floor(2^48 / p), row, -p
            W* const out = dst + (size_t)(J.dst_off + s.z) * N + idx;
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                uint32_t r[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint32_t lo = (uint32_t)c[d][0][2 * e] + ((uint32_t)c[d][0][2 * e + 1] << 8);
                    const uint32_t hi = (uint32_t)c[d][1][2 * e] + ((uint32_t)c[d][1][2 * e + 1] << 8);
                    const uint32_t v = lo + (hi << 16) + __umulhi(hi + (lo >> 16), s.y) * s.w;  // in [0, 1.27 p)
                    r[e] = min(v, v - s.x);
                }
                *(uint2*)(out + 16 * d) = make_uint2(r[0], r[1]);
            }
        }
    }
}

template <class MM, int EXM>
__global__ void __launch_bounds__(TCX, 4) bconv_tc_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                          const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    pdl_trigger();
    const BconvJob J = jobs[blockIdx.z];
    const bool ok = J.split && J.nsrc + (J.exact ? 1 : 0) <= 16;
    if constexpr (EXM != 0) {
        if (ok && J.exact) return bconv_body_tc<MM, 1>(J, src, dst, pool, pr);
    }
    if (ok && !J.exact) return bconv_body_tc<MM, 0>(J, src, dst, pool, pr);
    bconv_body<uint32_t, MM, 0, 2, TCX>(J, src, dst, pool, pr);
}
}  // namespace bconv
}  // namespace pc
