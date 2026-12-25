// The tensor-core conversion (bconv_tc.cuh) in one wave (PC_TUNE_BCONV_LOOP; u32 words). There a launch of 5 rows (jobs x
// target parts) or more is several waves of 256-coefficient blocks, and every block of every wave starts by reading its job's
// tables, four loads each waiting for the one before, then three more after the wait. Here a launch has as many blocks as the
// card holds at once: a block keeps one job's constants and its warps go through the coefficients, 32 at a time, gridDim.x
// blocks apart. All tables, the sources' rows and factors too, are read before the wait. The products, sums and reductions are
// bconv_tc.cuh's: the same words. Only for launches whose jobs all qualify (BconvArgs::pad & 1: split, at most 16 sources with
// u, source primes below 2^31).
#pragma once

namespace pc {
namespace bconv {
__shared__ uint4 ssrc[16];  // of each source: row, pre, floor(pre 2^32 / b), b

template <class MM, int EXM>
__device__ __forceinline__ void bconv_body_tcl(const BconvJob& J, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                               const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    using W = uint32_t;
    const int per = (((int)J.ntgt + (int)gridDim.y - 1) / (int)gridDim.y + 3) & ~3;
    const int t0 = blockIdx.y * per;
    if (t0 >= (int)J.ntgt) return;
    const int nt = min(per, (int)J.ntgt - t0);
    const int ns = (int)J.nsrc, nk = ns + EXM;
    const W* P = pool + J.pool_off;
    const W* trow = P + 3 * ns;
    const W* tprime = trow + J.ntgt;
    const W* M = tprime + J.ntgt;
    const W* rbw = M + ns * J.ntgt;
    while ((uintptr_t)rbw & 7) ++rbw;
    const double* rb = (const double*)rbw;
    const W* bmod = (const W*)(rb + ns);
    const int tid = threadIdx.x, k = tid % TG;
    if (k < nt) {
        const uint32_t p = (uint32_t)pr[tprime[t0 + k]].p, mu = (uint32_t)((1ull << 48) / p), m8 = mu >> 8;
        if (tid < TG) sk[k] = make_uint4(p, mu, ((uint32_t)trow[t0 + k] + J.dst_off), 0u - p);
#pragma unroll 1
        for (int i = tid / TG; i < 16; i += TCX / TG) {
            uint32_t w[4] = {i < ns ? M[i * J.ntgt + t0 + k] : EXM && i == ns ? p - bmod[t0 + k] : 0u, 0u, 0u, 0u};
#pragma unroll
            for (int a = 1; a < 4; ++a) {
                const uint32_t r = (w[a - 1] << 8) - __umulhi(w[a - 1], m8) * p;
                w[a] = min(r, r - p);
            }
            const uint32_t l0 = bperm(w[0], w[1], 0x5140), l1 = bperm(w[2], w[3], 0x5140), h0 = bperm(w[0], w[1], 0x7362), h1 = bperm(w[2], w[3], 0x7362);
            const uint32_t o[4] = {bperm(l0, l1, 0x5410), bperm(l0, l1, 0x7632), bperm(h0, h1, 0x5410), bperm(h0, h1, 0x7632)};
#pragma unroll
            for (int b = 0; b < 4; ++b)
                frag[((k >> 2) * 32 + 4 * (2 * (k & 3) + (b & 1)) + (i & 3)) * 8 + (i >> 3) * 4 + (b >> 1) * 2 + ((i >> 2) & 1)] = o[b];
        }
    }
    if (tid < ns) {
        const uint32_t f = P[2 * ns + tid], b = (uint32_t)pr[P[ns + tid]].p;
        ssrc[tid] = make_uint4(P[tid] + J.src_off, f, J.prescaled ? 0u : (uint32_t)(((uint64_t)f << 32) / b), b);
        if (EXM) {
            const W* rcw = bmod + J.ntgt;
            while ((uintptr_t)rcw & 7) ++rcw;
            sh_rc[tid] = ((const unsigned long long*)rcw)[tid];
        }
    }
    __syncthreads();
    pdl_wait();
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool two = nk > 8;
    for (int w = blockIdx.x * (TCX / 32) + (tid >> 5); w < N / 32; w += gridDim.x * (TCX / 32)) {
        const int idx = w * 32 + 2 * g;
        uint32_t y[2][2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = 4 * j + t;
            uint2 v[2] = {make_uint2(0, 0), make_uint2(0, 0)};
            if (i < ns) {
                const uint4 q = ssrc[i];
                const W* row = src + (size_t)q.x * N + idx;
                v[0] = *(const uint2*)row, v[1] = *(const uint2*)(row + 16);
                if (!J.prescaled) {
                    // x f mod b: Shoup's product is below 2 b for any 32-bit x
                    auto mul = [&](uint32_t x) {
                        const uint32_t r = x * q.y - __umulhi(x, q.z) * q.w;
                        return min(r, r - q.w);
                    };
#pragma unroll
                    for (int d = 0; d < 2; ++d) v[d].x = mul(v[d].x), v[d].y = mul(v[d].y);
                }
            }
#pragma unroll
            for (int d = 0; d < 2; ++d) y[d][j >> 1][2 * (j & 1)] = v[d].x, y[d][j >> 1][2 * (j & 1) + 1] = v[d].y;
        }
        if constexpr (EXM != 0) {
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
                                const uint4 q = ssrc[i];
                                uint32_t x = src[(size_t)q.x * N + ix];
                                if (!J.prescaled) x = x * q.y - __umulhi(x, q.z) * q.w, x = min(x, x - q.w);
                                v = __fma_rn((double)x, rb[i], v);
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
            int c[2][2][4] = {};
            const uint4 b = fr[0];
#pragma unroll
            for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][0], b.x, b.y), mma_u8(c[d][1], y[d][0], b.z, b.w);
            if (two) {
                const uint4 b2 = fr[1];
#pragma unroll
                for (int d = 0; d < 2; ++d) mma_u8(c[d][0], y[d][1], b2.x, b2.y), mma_u8(c[d][1], y[d][1], b2.z, b2.w);
            }
            if (k + t < nt) {
                const uint4 s = sk[k + t];  // p, floor(2^48 / p), row of dst, -p
                W* const out = dst + (size_t)s.z * N + idx;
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
}

template <class MM>
__global__ void __launch_bounds__(TCX, 4) bconv_tcl_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const BconvJob* __restrict__ jobs,
                                                           const uint32_t* __restrict__ pool, const PrimeConst* __restrict__ pr) {
    pdl_trigger();
    const BconvJob J = jobs[blockIdx.z];
    if (J.exact) bconv_body_tcl<MM, 1>(J, src, dst, pool, pr);
    else bconv_body_tcl<MM, 0>(J, src, dst, pool, pr);
}
// blocks along the coefficients so that at most `room` blocks share a launch of `rows` jobs x parts
__host__ __device__ __forceinline__ int tcl_blocks(long rows, long room) {
    constexpr long all = N / TCX;
    const long turns = min(all, max(1l, (all * rows + room - 1) / max(room, 1l)));
    return (int)((all + turns - 1) / turns);
}
}  // namespace bconv
}  // namespace pc
