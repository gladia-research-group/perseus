// cts_fused at K = 1 (u32, resident `a`) with fewer instructions per term, and with the stage's reads sent straight to
// shared memory. Same sums as cts_fused_w and the same words (PC_TUNE_STAGE picks the kernel; 0 keeps cts_fused_w).
//
// Why: cts_fused_w holds every word in flight in registers (126 of them: 4 blocks per SM, 3 loads of 16 bytes per
// thread), so an SM has 24 KB of reads outstanding and waits for memory long before its bandwidth ends.
//
// Lazy inner sums: s = sum_d x_d k_d < 6 p^2 is brought to r = s mod p + {0, 1, 2} p with one high and one low product
// (Barrett on the word s >> (bits - 1)); with the (P c0) term below 2p, r < 5p, eight products r w and a residue stay
// below 2^62 for p < 2^28. Rows of larger primes keep the exact reduction. Only the outputs are canonical.
//
// BULK (sm_90+): an automorphism maps aligned 512-slot blocks onto aligned 512-slot blocks, so all a block reads for a
// baby step is one run of 2 KB per polynomial: (c0, and x, b, a per digit). One thread asks for the runs of baby steps
// i .. i + depth - 1 by asynchronous bulk copies, an mbarrier per step counts the bytes, and the words never occupy a
// register before their product.
#pragma once
#include "bulk.cuh"

namespace pc {
namespace cts {
constexpr int CHUNK = BX * 4;                                   // outputs of a block
constexpr int CHUNK_BYTES = CHUNK * 4;
constexpr int BULK_MAX = 4;                                     // baby steps in flight
constexpr int BULK_HEAD = 64;                                   // the mbarriers, in front of the runs
inline int bulk_bytes(int ndig, int depth) { return BULK_HEAD + depth * (1 + 3 * ndig) * CHUNK_BYTES; }

using bulk::mb_expect;
using bulk::mb_init;
using bulk::mb_wait;
__device__ __forceinline__ void bulk_get(uint32_t dst, const void* src, uint32_t mb) { bulk::bulk_n(dst, src, CHUNK_BYTES, mb); }

template <class MM, int GMAX, bool X0, bool BULK, int PD>
__device__ __forceinline__ void cts_fused_z_body(const CtsRegenArgs& R, int depth) {
    using W = uint32_t;
    using Wd = uint64_t;
    constexpr int DM = DMAX<W>;
    const CtsArgs& A = R.cts;
    const W* X = (const W*)A.x;
    const W* MU = (const W*)A.modup;
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const bool isq = (int)t < A.nq;
    const int prow = isq ? (int)t : A.pt_prow + ((int)t - A.nq);
    const int o0 = blockIdx.x * CHUNK, o = o0 + threadIdx.x * 4;
    const int dt = isq ? A.digit_of[t] : -1;
    const size_t rowoff = (size_t)t * N;
    const size_t koff = (size_t)kskey::slot_of(R.key, (int)t, A.nq) * N;
    const W pm = ((const W*)A.pmod)[t], pms = ((const W*)A.pmods)[t];
    const int sh = (int)q.bits - 1;
    const bool small = q.bits <= 28;
    const W mu = small ? (W)(q.mu_lo >> (33 - q.bits)) : 0;  // floor(2^(bits + 31) / p)
    // plaintext words o .. o + 3 of a row: one aligned load, one repeated word, or word by word (ptidx)
    const uint32_t enc = A.enc;
    const bool shifted = (enc >> 24) == 0x7Fu;
    const int pform = shifted ? ((enc & 0xFFu) >= 2 ? 1 : 2) : ((enc & 3u) == 3u ? 0 : 2);
    const int pidx = ptidx(o, enc);

    extern __shared__ __align__(16) char smem[];
    const uint32_t sb = BULK ? (uint32_t)__cvta_generic_to_shared(smem) : 0;
    const int slot_bytes = (1 + 3 * A.ndig) * CHUNK_BYTES;
    auto ask = [&](int i) {
        const int e = (i - 1) % depth;
        const uint32_t mb = sb + 8 * e;
        uint32_t dst = sb + BULK_HEAD + e * slot_bytes;
        const uint32_t s0 = automorph_slot(A.kinv[i - 1], o0) & ~(uint32_t)(CHUNK - 1);
        const W* kb = (const W*)A.kb[i - 1] + koff + s0;
        const W* ka = (const W*)A.ka[i - 1] + koff + s0;
        mb_expect(mb, (3 * A.ndig + (isq ? 1 : 0)) * CHUNK_BYTES);
        if (isq) bulk_get(dst, X + rowoff + s0, mb);
        dst += CHUNK_BYTES;
        for (int d = 0; d < A.ndig; ++d) {
            bulk_get(dst, d == dt ? X + A.part_stride + rowoff + s0 : MU + d * A.mu_digit_stride + rowoff + s0, mb);
            bulk_get(dst + CHUNK_BYTES, kb + d * A.key_digit_stride, mb);
            bulk_get(dst + 2 * CHUNK_BYTES, ka + d * A.key_digit_stride, mb);
            dst += 3 * CHUNK_BYTES;
        }
    };
    if constexpr (BULK) {
        if (threadIdx.x == 0)
            for (int e = 0; e < depth; ++e) mb_init(sb + 8 * e);
        __syncthreads();
        if (threadIdx.x == 0)
            for (int i = 1; i <= depth && i < A.B; ++i) ask(i);
    }

    Wd acc0[GMAX][4], acc1[GMAX][4];
#pragma unroll
    for (int j = 0; j < GMAX; ++j)
#pragma unroll
        for (int u = 0; u < 4; ++u) acc0[j][u] = acc1[j][u] = 0;
    for (int i = 0; i < A.B; ++i) {
        V4<W> w[GMAX] = {};
#pragma unroll
        for (int j = 0; j < GMAX; ++j) {
            const int dg = A.B * j + i;
            if (j < A.G && dg < A.npts) {
                const W* pt = (const W*)A.pts[dg] + (size_t)prow * A.ptw;
                if (pform == 0) w[j] = ldg4<W>(pt + pidx);
                else if (pform == 1) w[j].v[0] = w[j].v[1] = w[j].v[2] = w[j].v[3] = __ldg(pt + pidx);
                else
#pragma unroll
                    for (int u = 0; u < 4; ++u) w[j].v[u] = __ldg(pt + ptidx(o + u, enc));
            }
        }
        W v0[4] = {}, v1[4] = {};
        if (i == 0) {
            if (X0 || isq) {
                const W* xc = (X0 ? (const W*)A.x0 : X) + rowoff + o;
                const V4<W> a = load4<W>(xc), b = load4<W>(xc + A.part_stride);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    v0[u] = X0 ? a.v[u] : mul_shoup<W>(a.v[u], pm, pms, p);
                    v1[u] = X0 ? b.v[u] : mul_shoup<W>(b.v[u], pm, pms, p);
                }
            }
        } else {
            const uint32_t kv = A.kinv[i - 1];
            const uint32_t s = automorph_slot(kv, o), so = s & ~3u;
            const W *c_ = nullptr, *k_ = nullptr;
            const W *kb = nullptr, *ka = nullptr;
            if constexpr (BULK) {
                const int e = (i - 1) % depth;
                mb_wait(sb + 8 * e, ((i - 1) / depth) & 1);
                c_ = (const W*)(smem + BULK_HEAD + e * slot_bytes) + (so & (CHUNK - 1));
                k_ = c_ + CHUNK;
            } else {
                kb = (const W*)A.kb[i - 1] + koff + so;
                ka = (const W*)A.ka[i - 1] + koff + so;
            }
            V4<W> c = {};
            if (isq) c = load4<W>(BULK ? c_ : X + rowoff + so);
            Wd s0[4], s1[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) s0[u] = s1[u] = 0;
#pragma unroll
            for (int d0 = 0; d0 < DM; d0 += PD) {
                V4<W> x[PD], b[PD], a[PD];
#pragma unroll
                for (int e = 0; e < PD; ++e) {
                    const int d = d0 + e;
                    if (d < DM && d < A.ndig) {
                        if constexpr (BULK) {
                            x[e] = load4<W>(k_ + 3 * d * CHUNK);
                            b[e] = load4<W>(k_ + (3 * d + 1) * CHUNK);
                            a[e] = load4<W>(k_ + (3 * d + 2) * CHUNK);
                        } else {
                            b[e] = ldg4<W>(kb + d * A.key_digit_stride);
                            a[e] = ldg4<W>(ka + d * A.key_digit_stride);
                            x[e] = load4<W>((d == dt ? X + A.part_stride : MU + d * A.mu_digit_stride) + rowoff + so);
                        }
                    } else {
                        x[e] = b[e] = a[e] = V4<W>{};
                    }
                }
                if (d0 < A.ndig)
#pragma unroll
                    for (int e = 0; e < PD; ++e)
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            s0[u] += (Wd)x[e].v[u] * b[e].v[u];
                            s1[u] += (Wd)x[e].v[u] * a[e].v[u];
                        }
            }
            if constexpr (BULK) {
                if (i + depth < A.B) {
                    __syncthreads();  // the step's words are read: its slot takes step i + depth
                    if (threadIdx.x == 0) ask(i + depth);
                }
            }
            W r0[4], r1[4];
            if (small) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    r0[u] = (W)s0[u] - __umulhi((W)(s0[u] >> sh), mu) * p;
                    r1[u] = (W)s1[u] - __umulhi((W)(s1[u] >> sh), mu) * p;
                }
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) r0[u] = MM::reduce(s0[u], q), r1[u] = MM::reduce(s1[u], q);
            }
            if (isq)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (small) r0[u] += c.v[u] * pm - __umulhi(c.v[u], pms) * p;
                    else r0[u] = add<W>(r0[u], mul_shoup<W>(c.v[u], pm, pms, p), p);
                }
            // output u reads word rev2(t0 + k rev2(u) mod 4) of the block (k odd): a rotation in the order 0, 2, 1, 3,
            // its words 1 and 3 swapped when k = 3 mod 4
            const uint32_t t0 = (s >> 1 & 1u) | (s & 1u) << 1;
            const bool t1 = t0 & 1u, t2 = t0 & 2u, neg = kv & 2u;
            auto turn = [&](const W* r, W* v) {
                const W y0 = r[0], y1 = r[2], y2 = r[1], y3 = r[3];
                const W z0 = t1 ? y1 : y0, z1 = t1 ? y2 : y1, z2 = t1 ? y3 : y2, z3 = t1 ? y0 : y3;
                const W u0 = t2 ? z2 : z0, u1 = t2 ? z3 : z1, u2 = t2 ? z0 : z2, u3 = t2 ? z1 : z3;
                v[0] = u0, v[2] = neg ? u3 : u1, v[1] = u2, v[3] = neg ? u1 : u3;
            };
            turn(r0, v0);
            turn(r1, v1);
        }
#pragma unroll
        for (int j = 0; j < GMAX; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc0[j][u] += (Wd)v0[u] * w[j].v[u];
                acc1[j][u] += (Wd)v1[u] * w[j].v[u];
            }
        if ((i & 7) == 7)
#pragma unroll
            for (int j = 0; j < GMAX; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u) acc0[j][u] = MM::reduce(acc0[j][u], q), acc1[j][u] = MM::reduce(acc1[j][u], q);
    }
#pragma unroll
    for (int j = 0; j < GMAX; ++j)
        if (j < A.G) {
            W* r = (W*)A.res + j * A.ct_stride + rowoff + o;
            store4<W>(r, MM::reduce(acc0[j][0], q), MM::reduce(acc0[j][1], q), MM::reduce(acc0[j][2], q), MM::reduce(acc0[j][3], q));
            r += A.part_stride;
            store4<W>(r, MM::reduce(acc1[j][0], q), MM::reduce(acc1[j][1], q), MM::reduce(acc1[j][2], q), MM::reduce(acc1[j][3], q));
        }
}
template <class MM, int GMAX, bool X0, int PD>
__global__ void __launch_bounds__(BX) cts_fused_z(CtsRegenArgs A_) { cts_fused_z_body<MM, GMAX, X0, false, PD>(A_, 1); }
template <class MM, int GMAX, bool X0>
__global__ void __launch_bounds__(BX) cts_fused_b(CtsRegenArgs A_, int depth) { cts_fused_z_body<MM, GMAX, X0, true, 1>(A_, depth); }

// false: this card or this stage does not take the asked variant (the caller runs cts_fused_w)
template <class MM, int GMAX, bool X0>
bool launch_stage(const CtsRegenArgs& b, int stage, cudaStream_t s) {
    const dim3 grid(N / CHUNK, b.cts.nrows);
    if (stage == 1) cts_fused_z<MM, GMAX, X0, 1><<<grid, BX, 0, s>>>(b);
    else if (stage == 2) cts_fused_z<MM, GMAX, X0, 2><<<grid, BX, 0, s>>>(b);
    else {
        static const int most = [] {
            int d = 0, m = 0;
            if (card_arch() < 90 || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess) return 0;
            return cudaFuncSetAttribute(cts_fused_b<MM, GMAX, X0>, cudaFuncAttributeMaxDynamicSharedMemorySize, m) == cudaSuccess ? m : 0;
        }();
        int depth = stage - 10;
        if (depth > BULK_MAX) depth = BULK_MAX;
        while (depth > 0 && bulk_bytes(b.cts.ndig, depth) > most) --depth;
        if (depth < 1) return false;
        cts_fused_b<MM, GMAX, X0><<<grid, BX, (size_t)bulk_bytes(b.cts.ndig, depth), s>>>(b, depth);
    }
    return true;
}
}  // namespace cts
}  // namespace pc
