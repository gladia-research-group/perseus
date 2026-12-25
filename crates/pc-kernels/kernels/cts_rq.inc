// the body of cts_fused_rq and cts_fused_rqk (cts.cuh); BK, KMAX, GMAX, X0, MM, R from the kernel around it
    using W = uint32_t;
    using Wd = WideOf<W>;
    const CtsArgs& A = R.cts;
    constexpr int NW = BX / 32;
    constexpr int NBUF = BK ? 18 : KMAX == 1 ? 16 : 12;  // digit buffers per warp (K = 1: 16, fewer part-filled passes; BK: three baby steps of 6 digits)
    __shared__ W sha[NW][NBUF][32];
    __shared__ uint32_t rqs[NW][16];
    const int cg = blockIdx.x % A.ngrp;
    const int c0 = cg * KMAX;
    const int Kg = min(KMAX, A.K - c0);
    const W* X = (const W*)A.x + c0 * A.ct_stride;
    const W* MU = (const W*)A.modup + c0 * A.mu_ct_stride;
    W* RES = (W*)A.res + (BK ? (size_t)0 : (size_t)c0 * A.G * A.ct_stride);
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const bool isq = (int)t < A.nq;
    const int prow = isq ? (int)t : A.pt_prow + ((int)t - A.nq);
    const int o = (blockIdx.x / A.ngrp) * BX + threadIdx.x;
    const int po = ptidx(o, A.enc);
    const int dt = isq ? A.digit_of[t] : -1;
    const size_t rowoff = (size_t)t * N;
    const W pm = ((const W*)A.pmod)[t], pms = ((const W*)A.pmods)[t];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 1, kq = lane & 1u;
    const uint32_t gmask = 3u << (lane & ~1u);
    const uint32_t m_p = (0xFFFFFFFFu / p) * p, mu32 = 0xFFFFFFFFu / p;
    const size_t krow = (size_t)kskey::slot_of(R.key, (int)t, A.nq);
    const int nreg = min(A.ndig, R.key.nregen);
    const int nbaby = nreg > 0 ? NBUF / nreg : NBUF;  // baby steps in flight
    // lazy (Barrett64 split, p < 2^29): a baby step's sums reduced only to [0, 4p) and its c0 term to [0, 2p): 6p < 2^32
    // and 8 giant-step products below 6p p < 2^61 keep the accumulators' headroom; same residues
    const bool lazy = (KMAX == 1 || BK) && MM::KIND == 0 && q.split != 0 && p < (1u << 29);
    Wd acc0[KMAX][GMAX], acc1[KMAX][GMAX];
#pragma unroll
    for (int c = 0; c < KMAX; ++c)
#pragma unroll
        for (int j = 0; j < GMAX; ++j) acc0[c][j] = acc1[c][j] = 0;

    auto l2 = [](const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); };
    // K = 1: a baby step's products first ask L2 for the next baby step's lines, so its loads (serialized digit by
    // digit) hit L2 instead of DRAM. Baby step i's lines (1 <= i < B), one per lane: lanes 2d, 2d+1 the packed `b`
    // words of digit d (two lines at most), 16 + d the ModUp digit d (c1 at d = dt), 24 + d the resident `a` of
    // d >= nreg, 30 + j the diagonal of giant step j (j < 2)
    auto pf = [&](int i) {
        if (i >= A.B) return;
        const uint32_t sb = automorph_slot(A.kinv[i - 1], o) & ~31u;
        const int nd = A.ndig;
        if constexpr (BK) {  // lanes 12 + j: the diagonal of giant step j; 22, 23, 30, 31: the c0 row of a ciphertext
            const int j = (int)lane - 12, c = lane >= 30 ? (int)lane - 28 : (int)lane - 22;
            if (j >= 0 && j < 4) {
                const int dg = A.B * j + i;
                if (j < A.G && dg < A.npts) l2((const W*)A.pts[dg] + (size_t)prow * A.ptw + po);
                return;
            }
            if (lane == 22 || lane == 23 || lane >= 30) {
                if (isq && c < Kg) l2(X + c * A.ct_stride + rowoff + sb);
                return;
            }
        }
        if ((int)lane < 2 * nd) {
            const int d = lane >> 1;
            const uint32_t* r = (const uint32_t*)R.key.kb[i - 1] + ((size_t)d * R.key.srows + krow) * R.key.row_words;
            if (R.key.bits) {
                const uint64_t b0 = (uint64_t)sb * (uint32_t)R.key.bits;
                l2(r + ((lane & 1) ? (b0 + 32u * (uint32_t)R.key.bits) >> 5 : b0 >> 5));
            } else if ((lane & 1) == 0) {
                l2((const W*)r + sb);
            }
        } else if (lane >= 16 && (int)lane < 16 + nd) {
            const int d = lane - 16;
            for (int c = 0; c < Kg; ++c)
                l2(d == dt ? X + c * A.ct_stride + A.part_stride + rowoff + sb : MU + c * A.mu_ct_stride + d * A.mu_digit_stride + rowoff + sb);
        } else if (lane >= 24 && (int)lane < 24 + nd) {
            const int d = lane - 24;
            if (d >= nreg) l2((const W*)A.ka[i - 1] + rowoff + sb + d * A.key_digit_stride);
        } else if (lane >= 30) {
            const int dg = A.B * (lane - 30) + i;
            if ((int)(lane - 30) < A.G && dg < A.npts) l2((const W*)A.pts[dg] + (size_t)prow * A.ptw + po);
        }
    };
    // products of baby step i (its regenerated `a` digits in buffers (i % nbaby) * nreg ..) into the accumulators
    auto mac = [&](int i) {
        if constexpr (KMAX == 1 || BK) pf(i + 1);
        W v0[KMAX], v1[KMAX];
        if (i == 0) {
#pragma unroll
            for (int c = 0; c < KMAX; ++c) {
                if constexpr (X0) {  // a key-switched identity, extended (every row as stored)
                    if (c < Kg) {
                        const W* xc = (const W*)A.x0 + (c0 + c) * A.ct_stride + rowoff;
                        v0[c] = xc[o];
                        v1[c] = xc[A.part_stride + o];
                    } else {
                        v0[c] = v1[c] = 0;
                    }
                } else if (c < Kg && isq) {
                    const W* xc = X + c * A.ct_stride + rowoff;
                    v0[c] = mul_shoup<W>(xc[o], pm, pms, p);
                    v1[c] = mul_shoup<W>(xc[A.part_stride + o], pm, pms, p);
                } else {
                    v0[c] = v1[c] = 0;
                }
            }
        } else {
            const uint32_t s = automorph_slot(A.kinv[i - 1], o);
            Wd s0[KMAX], s1[KMAX];
#pragma unroll
            for (int c = 0; c < KMAX; ++c) s0[c] = s1[c] = 0;
            const W* sa = &sha[warp][(i % nbaby) * nreg][0];
#pragma unroll
            for (int d = 0; d < DMAX<W>; ++d) {
                if (d >= A.ndig) break;
                const W b = kskey::b_at<W>(R.key, R.key.kb[i - 1], (size_t)d * R.key.srows + krow, s);
                const W a = d < nreg ? sa[d * 32 + (s & 31u)] : __ldg((const W*)A.ka[i - 1] + rowoff + s + d * A.key_digit_stride);
#pragma unroll
                for (int c = 0; c < KMAX; ++c) {
                    if (c < Kg) {
                        const W xv = (d == dt) ? X[c * A.ct_stride + A.part_stride + rowoff + s]
                                               : MU[c * A.mu_ct_stride + d * A.mu_digit_stride + rowoff + s];
                        s0[c] += (Wd)xv * b;
                        s1[c] += (Wd)xv * a;
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < KMAX; ++c) {
                if (c < Kg && lazy) {
                    const uint32_t sp_lo = (uint32_t)q.split, sp_hi = (uint32_t)(q.split >> 32), m32 = (uint32_t)(q.mu_lo >> 32);
                    auto red4 = [&](uint64_t x) -> uint32_t {  // [0, 4p)
                        const uint32_t hi = (uint32_t)(x >> 32), lo = (uint32_t)x;
                        return (hi * sp_lo - __umulhi(hi, sp_hi) * p) + (lo - __umulhi(lo, m32) * p);
                    };
                    W r0 = red4(s0[c]);
                    if (isq) {
                        const W xa = X[c * A.ct_stride + rowoff + s];
                        r0 += xa * pm - __umulhi(xa, pms) * p;  // Shoup, [0, 2p)
                    }
                    v0[c] = r0;
                    v1[c] = red4(s1[c]);
                } else if (c < Kg) {
                    W r0 = MM::reduce(s0[c], q);
                    if (isq) r0 = add<W>(r0, mul_shoup<W>(X[c * A.ct_stride + rowoff + s], pm, pms, p), p);
                    v0[c] = r0;
                    v1[c] = MM::reduce(s1[c], q);
                } else {
                    v0[c] = v1[c] = 0;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < GMAX; ++j) {
            const int dg = A.B * j + i;
            if (j < A.G && dg < A.npts) {
                const W w = __ldg((const W*)A.pts[dg] + (size_t)prow * A.ptw + po);
#pragma unroll
                for (int c = 0; c < KMAX; ++c) {
                    acc0[c][j] += (Wd)v0[c] * w;
                    acc1[c][j] += (Wd)v1[c] * w;
                }
            }
        }
        if ((i & 7) == 7) {  // 8 products of < 2^56 -> reduce to keep headroom for the next 8
#pragma unroll
            for (int c = 0; c < KMAX; ++c)
#pragma unroll
                for (int j = 0; j < GMAX; ++j) {
                    acc0[c][j] = MM::reduce(acc0[c][j], q);
                    acc1[c][j] = MM::reduce(acc1[c][j], q);
                }
        }
    };

    mac(0);
    const int nit = 2 * nreg;  // items per baby step
    const int nb = A.B - 1;    // baby steps with a key
    const int total = nb * nit;
    // warp-uniform: next fresh item, queue length, next baby step to multiply
    int fi = 0, nq = 0, mb = 1;
    const uint32_t n16 = N >> 4;
    while (mb <= nb) {
        const bool mine = kq == 0 && (int)grp < nq;
        const uint32_t qe = mine ? rqs[warp][grp] : 0u;
        if (fi >= mb * nit && __ballot_sync(0xFFFFFFFFu, mine && (qe & 63u) == (uint32_t)mb) == 0) {
            __syncwarp();  // baby mb's words are in sha
            mac(mb);
            __syncwarp();  // its buffers are free for baby mb + nbaby
            ++mb;
            continue;
        }
        const int lim = min(total, (mb + nbaby - 1) * nit);
        const int nf = max(0, min(16 - nq, lim - fi));
        uint32_t ent = 0;
        bool act = false;
        if ((int)grp < nq) {
            ent = rqs[warp][grp];
            act = true;
        } else if ((int)grp < nq + nf) {
            const int f = fi + (int)grp - nq;
            const int r = f % nit;
            ent = rq::mk((uint32_t)(f / nit + 1), (uint32_t)(r >> 1), (uint32_t)(r & 1), 0, 0xFFFFu);
            act = true;
        }
        __syncwarp();  // the queue is read before it is rewritten
        uint32_t nn = 0;
        const uint32_t bi = ent & 63u, d = (ent >> 6) & 7u, h = (ent >> 9) & 1u, tt = (ent >> 10) & 15u, need = ent >> 16;
        if (act) {  // uniform over the 2-lane group
            const uint32_t* seed = R.key.seed[bi - 1];
            const uint32_t sb = automorph_slot(A.kinv[bi - 1], (uint32_t)o) & ~31u;
            uint32_t cw[8];
            rq::chacha_coop2(gmask, kq, seed, ((sb + 16u * h) >> 4) + tt * n16, d, (uint32_t)p, chacha::TAG_KSKA, cw);
            W* dst = &sha[warp][(bi % (uint32_t)nbaby) * nreg + d][16 * h];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const uint32_t w = 2u * kq + (m & 1) + 4u * (m >> 1), v = cw[m];
                if ((need >> w) & 1u) {
                    if (v < m_p || tt == 15u) {
                        // lazy: the word as drawn (< 2^32, the residue of the expander's value); the products'
                        // double-word sums hold ndig <= 6 of them times canonical words below 2^29
                        const uint32_t r = v - __umulhi(v, mu32) * p;
                        dst[w] = lazy ? v : r >= p ? r - p : r;
                    } else {
                        nn |= 1u << w;
                    }
                }
            }
            nn |= __shfl_xor_sync(gmask, nn, 1, 2);
        }
        const bool pub = act && kq == 0 && nn != 0;
        const uint32_t ball = __ballot_sync(0xFFFFFFFFu, pub);
        if (pub) rqs[warp][__popc(ball & ((1u << lane) - 1u))] = rq::mk(bi, d, h, tt + 1, nn);
        nq = __popc(ball);
        fi += nf;
        __syncwarp();
    }
#pragma unroll
    for (int c = 0; c < KMAX; ++c) {
        if (c >= Kg) break;
#pragma unroll
        for (int j = 0; j < GMAX; ++j) {
            if (j < A.G) {
                // pair_cts > 0 (K = 1 launches only): giant pair j / 2 at its own region, (c = 0, j % 2) inside it
                // BK: ciphertext c of the launch at c * (giant steps of the pair) inside the pair's region
                const size_t at = BK ? (size_t)(j >> 1) * A.pair_cts + (size_t)(c0 + c) * min(2, A.G - (j & ~1)) + (j & 1)
                                     : A.pair_cts > 0 ? (size_t)(j >> 1) * A.pair_cts + (j & 1) : (size_t)(c * A.G + j);
                W* r = RES + at * A.ct_stride + rowoff;
                r[o] = MM::reduce(acc0[c][j], q);
                r[A.part_stride + o] = MM::reduce(acc1[c][j], q);
            }
        }
    }
