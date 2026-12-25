// cts_fused_b for K > 1 (u32, resident `a`; PC_TUNE_STAGE_K): KG ciphertexts per block, the key runs of a baby step read
// once for all of them. Runs of 2 KB per step: KG of c0, then per digit b, a and KG of x, so (KG + (KG + 2) ndig) / KG a
// ciphertext instead of 1 + 3 ndig. A thread owns 4 outputs of TC ciphertexts (128 KG / TC threads a block). Same lazy
// sums as cts_fused_z_body, same words as cts_fused. Works for sparse-input stages (`x0`) too.
#pragma once

namespace pc {
namespace cts {
__host__ __device__ constexpr int bulk_k_runs(int KG, int ndig) { return KG + (KG + 2) * ndig; }
inline int bulk_k_bytes(int KG, int ndig, int depth) { return BULK_HEAD + depth * bulk_k_runs(KG, ndig) * CHUNK_BYTES; }

template <class MM, int KG, int TC, int GMAX, bool X0>
__global__ void __launch_bounds__(BX * (KG / TC)) cts_fused_bk(CtsRegenArgs R, int depth) {
    using W = uint32_t;
    using Wd = uint64_t;
    constexpr int DM = DMAX<W>;
    const CtsArgs& A = R.cts;
    const int c0 = (blockIdx.x % A.ngrp) * KG;            // the block's first ciphertext
    const int Kg = min(KG, A.K - c0);
    const int tc = (int)(threadIdx.x / BX) * TC;          // the thread's first ciphertext in the block
    const W* X = (const W*)A.x + c0 * A.ct_stride;
    const W* X00 = X0 ? (const W*)A.x0 + c0 * A.ct_stride : nullptr;
    const W* MU = (const W*)A.modup + c0 * A.mu_ct_stride;
    W* RES = (W*)A.res + (size_t)c0 * A.G * A.ct_stride;
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const bool isq = (int)t < A.nq;
    const int prow = isq ? (int)t : A.pt_prow + ((int)t - A.nq);
    const int o0 = (blockIdx.x / A.ngrp) * CHUNK, o = o0 + (threadIdx.x % BX) * 4;
    const int dt = isq ? A.digit_of[t] : -1;
    const size_t rowoff = (size_t)t * N;
    const size_t koff = (size_t)kskey::slot_of(R.key, (int)t, A.nq) * N;
    const W pm = ((const W*)A.pmod)[t], pms = ((const W*)A.pmods)[t];
    const int sh = (int)q.bits - 1;
    const bool small = q.bits <= 28;
    const W mu = small ? (W)(q.mu_lo >> (33 - q.bits)) : 0;  // floor(2^(bits + 31) / p)
    const uint32_t enc = A.enc;
    const bool shifted = (enc >> 24) == 0x7Fu;
    const int pform = shifted ? ((enc & 0xFFu) >= 2 ? 1 : 2) : ((enc & 3u) == 3u ? 0 : 2);
    const int pidx = ptidx(o, enc);

    extern __shared__ __align__(16) char smem[];
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
    const int slot_bytes = bulk_k_runs(KG, A.ndig) * CHUNK_BYTES;
    auto ask = [&](int i) {
        const int e = (i - 1) % depth;
        const uint32_t mb = sb + 8 * e;
        uint32_t dst = sb + BULK_HEAD + e * slot_bytes;
        const uint32_t s0 = automorph_slot(A.kinv[i - 1], o0) & ~(uint32_t)(CHUNK - 1);
        const W* kb = (const W*)A.kb[i - 1] + koff + s0;
        const W* ka = (const W*)A.ka[i - 1] + koff + s0;
        mb_expect(mb, ((Kg + 2) * A.ndig + (isq ? Kg : 0)) * CHUNK_BYTES);
        if (isq)
            for (int c = 0; c < Kg; ++c) bulk_get(dst + c * CHUNK_BYTES, X + c * A.ct_stride + rowoff + s0, mb);
        dst += KG * CHUNK_BYTES;
        for (int d = 0; d < A.ndig; ++d) {
            bulk_get(dst, kb + d * A.key_digit_stride, mb);
            bulk_get(dst + CHUNK_BYTES, ka + d * A.key_digit_stride, mb);
            for (int c = 0; c < Kg; ++c)
                bulk_get(dst + (2 + c) * CHUNK_BYTES,
                         (d == dt ? X + c * A.ct_stride + A.part_stride : MU + c * A.mu_ct_stride + d * A.mu_digit_stride) + rowoff + s0, mb);
            dst += (KG + 2) * CHUNK_BYTES;
        }
    };
    if (threadIdx.x == 0)
        for (int e = 0; e < depth; ++e) mb_init(sb + 8 * e);
    __syncthreads();
    if (threadIdx.x == 0)
        for (int i = 1; i <= depth && i < A.B; ++i) ask(i);

    Wd acc0[TC][GMAX][4], acc1[TC][GMAX][4];
#pragma unroll
    for (int c = 0; c < TC; ++c)
#pragma unroll
        for (int j = 0; j < GMAX; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) acc0[c][j][u] = acc1[c][j][u] = 0;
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
        auto add_terms = [&](int c, const W* v0, const W* v1) {
#pragma unroll
            for (int j = 0; j < GMAX; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    acc0[c][j][u] += (Wd)v0[u] * w[j].v[u];
                    acc1[c][j][u] += (Wd)v1[u] * w[j].v[u];
                }
        };
        if (i == 0) {
            if (X0 || isq)
#pragma unroll
                for (int c = 0; c < TC; ++c) {
                    if (tc + c >= Kg) break;
                    const W* xc = (X0 ? X00 : X) + (tc + c) * A.ct_stride + rowoff + o;
                    const V4<W> a = load4<W>(xc), b = load4<W>(xc + A.part_stride);
                    W v0[4], v1[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        v0[u] = X0 ? a.v[u] : mul_shoup<W>(a.v[u], pm, pms, p);
                        v1[u] = X0 ? b.v[u] : mul_shoup<W>(b.v[u], pm, pms, p);
                    }
                    add_terms(c, v0, v1);
                }
        } else {
            const uint32_t kv = A.kinv[i - 1];
            const uint32_t s = automorph_slot(kv, o), so = s & ~3u;
            const int e = (i - 1) % depth;
            mb_wait(sb + 8 * e, ((i - 1) / depth) & 1);
            const W* c_ = (const W*)(smem + BULK_HEAD + e * slot_bytes) + (so & (CHUNK - 1));
            const W* k_ = c_ + KG * CHUNK;
            Wd s0[TC][4], s1[TC][4];
#pragma unroll
            for (int c = 0; c < TC; ++c)
#pragma unroll
                for (int u = 0; u < 4; ++u) s0[c][u] = s1[c][u] = 0;
#pragma unroll
            for (int d = 0; d < DM; ++d) {
                if (d >= A.ndig) break;
                const W* r = k_ + d * (KG + 2) * CHUNK;
                const V4<W> b = load4<W>(r), a = load4<W>(r + CHUNK);
#pragma unroll
                for (int c = 0; c < TC; ++c) {
                    if (tc + c >= Kg) break;
                    const V4<W> x = load4<W>(r + (2 + tc + c) * CHUNK);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        s0[c][u] += (Wd)x.v[u] * b.v[u];
                        s1[c][u] += (Wd)x.v[u] * a.v[u];
                    }
                }
            }
            // output u reads word rev2(t0 + k rev2(u) mod 4) of the block (cts_fused_z_body)
            const uint32_t t0 = (s >> 1 & 1u) | (s & 1u) << 1;
            const bool t1 = t0 & 1u, t2 = t0 & 2u, neg = kv & 2u;
            auto turn = [&](const W* r, W* v) {
                const W y0 = r[0], y1 = r[2], y2 = r[1], y3 = r[3];
                const W z0 = t1 ? y1 : y0, z1 = t1 ? y2 : y1, z2 = t1 ? y3 : y2, z3 = t1 ? y0 : y3;
                const W u0 = t2 ? z2 : z0, u1 = t2 ? z3 : z1, u2 = t2 ? z0 : z2, u3 = t2 ? z1 : z3;
                v[0] = u0, v[2] = neg ? u3 : u1, v[1] = u2, v[3] = neg ? u1 : u3;
            };
#pragma unroll
            for (int c = 0; c < TC; ++c) {
                if (tc + c >= Kg) break;
                V4<W> x = {};
                if (isq) x = load4<W>(c_ + (tc + c) * CHUNK);
                W r0[4], r1[4], v0[4], v1[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (small) {
                        r0[u] = (W)s0[c][u] - __umulhi((W)(s0[c][u] >> sh), mu) * p;
                        r1[u] = (W)s1[c][u] - __umulhi((W)(s1[c][u] >> sh), mu) * p;
                        if (isq) r0[u] += x.v[u] * pm - __umulhi(x.v[u], pms) * p;
                    } else {
                        r0[u] = MM::reduce(s0[c][u], q), r1[u] = MM::reduce(s1[c][u], q);
                        if (isq) r0[u] = add<W>(r0[u], mul_shoup<W>(x.v[u], pm, pms, p), p);
                    }
                }
                turn(r0, v0);
                turn(r1, v1);
                add_terms(c, v0, v1);
            }
            if (i + depth < A.B) {
                __syncthreads();  // the step's words are read: its slot takes step i + depth
                if (threadIdx.x == 0) ask(i + depth);
            }
        }
        if ((i & 7) == 7)
#pragma unroll
            for (int c = 0; c < TC; ++c)
#pragma unroll
                for (int j = 0; j < GMAX; ++j)
#pragma unroll
                    for (int u = 0; u < 4; ++u) acc0[c][j][u] = MM::reduce(acc0[c][j][u], q), acc1[c][j][u] = MM::reduce(acc1[c][j][u], q);
    }
#pragma unroll
    for (int c = 0; c < TC; ++c) {
        if (tc + c >= Kg) break;
#pragma unroll
        for (int j = 0; j < GMAX; ++j)
            if (j < A.G) {
                W* r = RES + ((tc + c) * A.G + j) * A.ct_stride + rowoff + o;
                const Wd* z = acc0[c][j];
                store4<W>(r, MM::reduce(z[0], q), MM::reduce(z[1], q), MM::reduce(z[2], q), MM::reduce(z[3], q));
                z = acc1[c][j];
                store4<W>(r + A.part_stride, MM::reduce(z[0], q), MM::reduce(z[1], q), MM::reduce(z[2], q), MM::reduce(z[3], q));
            }
    }
}

template <class MM, int KG, int TC, int GMAX, bool X0>
bool launch_bulk_k(const CtsRegenArgs& a, int depth, cudaStream_t s) {
    static const int most = [] {
        int d = 0, m = 0;
        if (card_arch() < 90 || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess) return 0;
        return cudaFuncSetAttribute(cts_fused_bk<MM, KG, TC, GMAX, X0>, cudaFuncAttributeMaxDynamicSharedMemorySize, m) == cudaSuccess ? m : 0;
    }();
    if (depth > BULK_MAX) depth = BULK_MAX;
    while (depth > 0 && bulk_k_bytes(KG, a.cts.ndig, depth) > most) --depth;
    if (depth < 1) return false;
    CtsRegenArgs b = a;
    b.cts.ngrp = (a.cts.K + KG - 1) / KG;
    cts_fused_bk<MM, KG, TC, GMAX, X0><<<dim3((N / CHUNK) * b.cts.ngrp, b.cts.nrows), BX * (KG / TC), (size_t)bulk_k_bytes(KG, a.cts.ndig, depth), s>>>(b, depth);
    return true;
}
// PC_TUNE_STAGE_K = 10 k + d: at most k ciphertexts per block (1, 2, 4), d baby steps in flight. A stage takes the smallest
// group that holds its K. false: not on this card (the caller runs cts_fused)
template <class MM, bool X0>
bool launch_stage_k(const CtsRegenArgs& a, int mode, cudaStream_t s) {
    const int k = min(mode / 10, a.cts.K), d = max(mode % 10, 1);
    const bool one = a.cts.G == 1;
    if (k >= 3) return one ? launch_bulk_k<MM, 4, 2, 1, X0>(a, d, s) : launch_bulk_k<MM, 4, 2, 2, X0>(a, d, s);
    if (k == 2) return one ? launch_bulk_k<MM, 2, 2, 1, X0>(a, d, s) : launch_bulk_k<MM, 2, 2, 2, X0>(a, d, s);
    return one ? launch_bulk_k<MM, 1, 1, 1, X0>(a, d, s) : launch_bulk_k<MM, 1, 1, 2, X0>(a, d, s);
}
}  // namespace cts
}  // namespace pc
