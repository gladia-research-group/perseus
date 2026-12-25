// The key-switch dots of ks.cuh (u32 words) with a block's reads sent straight to shared memory by asynchronous bulk copies
// (PC_TUNE_DOT = 10 + d: d rotations in flight; 0 = off). Same words as ks_dot, ks_dot_key, ks_dot_seg, ks_dot_key_sum and
// ks_dot_regen.
//
// Why: those kernels hold every word in flight in registers and issue a digit's loads after the previous digit's products, so
// a block waits for memory once per digit; the B200 runs them under 12 % of its read and multiply rates. The matrix stages had
// the same fault, and ctsbulk.cuh cured it there.
//
// A block owns 512 consecutive slots of one row, 4 a thread. An automorphism maps aligned 512-slot blocks onto aligned 512-slot
// blocks, so everything it reads for a rotation is one run of 2 KB per polynomial. One thread asks for all of them at once:
//   c0 and the digits x of every ciphertext: once for all rotations, or per rotation when the rotations are summed (SUM: the
//   block then owns output slots, and each rotation reads its own input run);
//   the key's b and a: per rotation, `depth` rotations ahead. A packed b arrives packed. A regenerated `a` is expanded into its run by the
//   block's 128 threads, one ChaCha block of 16 slots each: 4 digits at once, no shuffles.
// The members run one after the other over the same runs, so a thread holds 16 words of sums whatever K is.
#pragma once
#include "bulk.cuh"
#include "chacha.cuh"
#include "tune.cuh"

namespace pc {
namespace ksbulk {
using bulk::mb_expect;
using bulk::mb_init;
using bulk::mb_wait;
constexpr int BX = 128;
constexpr int SLOTS = 4 * BX;
constexpr int RUN = 4 * SLOTS;  // bytes
constexpr int HEAD = 64;        // mbarriers: 0 the ciphertexts' runs, 1 + e rotation slot e
constexpr int DEPTH_MAX = 4;

struct Args {
    KsArgs ks;
    EpiArgs epi;
    const void* add;
    const void* const* kb;          // per rotation: b's storage
    const uint32_t* const* seed;    // per rotation, for digits below nregen
    const uint32_t* seed1;          // the one rotation's seed when `seed` is null
    uint64_t b_digit, b_row_words;  // words from digit to digit and from row to row of b
    int32_t bits;                   // 0: b dense
    int32_t q_top;                  // slot of row t in b: kskey::slot_of
    int32_t nregen;                 // digits [0, nregen) expand `a`, the others read ks.ka ...
    int32_t a_shift;                // ... whose special rows lie this many rows below their prime id
    int32_t depth;
};

// runs of a block: X of the ciphertexts, KEY per rotation in flight
__host__ __device__ constexpr int x_runs(int K, int ndig) { return K * (ndig + 1); }
inline int bytes(int K, int ndig, int depth, bool sum) {
    return HEAD + (sum ? depth * (x_runs(K, ndig) + 2 * ndig) : x_runs(K, ndig) + depth * 2 * ndig) * RUN;
}

__device__ __forceinline__ void bulk_get(uint32_t dst, const void* src, uint32_t mb) { bulk::bulk_n(dst, src, RUN, mb); }

// KS: 0 = every rotation its own output; 1, 2, 4 = the rotations summed (KS_SUM), at most KS ciphertexts
template <class MM, int KS, bool EPI, bool REGEN, bool PACKED>
__global__ void __launch_bounds__(BX, KS == 0 ? 6 : KS == 4 ? 4 : 5) ks_dot_b(Args G) {
    const DepScope dep(G.ks.c0_mode & KS_RIDE, G.ks.c0_mode & KS_QUIET);
    constexpr bool SUM = KS > 0;
    using W = uint32_t;
    using Wd = uint64_t;
    const KsArgs& A = G.ks;
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const int tid = threadIdx.x;
    const bool isq = (int)t < A.nq;
    const int dt = isq ? A.digit_of[t] : -1;
    const int m = A.c0_mode & 3;
    const bool want0 = !EPI && (m == 2 || (m == 1 && isq));  // c0 is read
    const uint32_t B0 = blockIdx.x * SLOTS, O = B0 + 4 * tid;
    const size_t row0 = (size_t)t * N;
    const int nd = A.ndig, K = A.K, depth = G.depth;
    const uint64_t bslot = (isq || G.q_top < 0) ? t : (uint64_t)(G.q_top + 1 + ((int)t - A.nq));
    const uint64_t brow = bslot * G.b_row_words;
    const size_t arow = (size_t)(isq ? (int)t : (int)t - G.a_shift) * N;
    const int nreg = REGEN ? min(nd, G.nregen) : 0;
    const W pm = want0 && m == 1 ? ((const W*)A.pmod)[t] : 0, pms = want0 && m == 1 ? ((const W*)A.pmods)[t] : 0;

    extern __shared__ __align__(16) char smem[];
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
    const int xr = x_runs(K, nd);
    // byte offsets of rotation slot e's x runs and key runs
    auto x_at = [&](int e) { return HEAD + (SUM ? e * (xr + 2 * nd) : 0) * RUN; };
    auto k_at = [&](int e) { return HEAD + (SUM ? e * (xr + 2 * nd) + xr : xr + e * 2 * nd) * RUN; };
    auto in_of = [&](int r) -> uint32_t {  // first input slot of rotation r's run
        if (!SUM || A.autok[r] == 1) return B0;
        return automorph_slot(ks::galois_inv(A.autok[r]), B0) & ~(uint32_t)(SLOTS - 1);
    };
    auto ask_x = [&](int e, uint32_t I0, uint32_t mb) {
        for (int c = 0; c < K; ++c) {
            uint32_t dst = sb + x_at(e) + c * (nd + 1) * RUN;
            if (want0) bulk_get(dst, (const W*)A.c0 + c * A.ct_stride + row0 + I0, mb);
            for (int d = 0; d < nd; ++d)
                bulk_get(dst + (d + 1) * RUN, d == dt ? (const W*)A.c1 + c * A.ct_stride + row0 + I0 : (const W*)A.modup + c * A.mu_ct_stride + d * A.mu_digit_stride + row0 + I0, mb);
        }
    };
    const uint32_t xbytes = K * (nd + (want0 ? 1 : 0)) * RUN;
    // the packed run of digit d: 512 values are 16 `bits` whole words; copied from the 16-byte line it starts in
    auto packed = [&](int r, int d, uint32_t I0) { return (const uint32_t*)G.kb[r] + d * G.b_digit + brow + (I0 >> 5) * (uint32_t)G.bits; };
    auto ask = [&](int r) {
        const int e = r % depth;
        const uint32_t mb = sb + 8 * (1 + e), I0 = in_of(r);
        uint32_t dst = sb + k_at(e), n = (SUM ? xbytes : 0) + (nd - nreg) * RUN;
        for (int d = 0; d < nd; ++d) n += PACKED ? (((uint32_t)(uintptr_t)packed(r, d, I0) & 15u) + 64u * G.bits + 15u) & ~15u : (uint32_t)RUN;
        mb_expect(mb, n);
        if constexpr (SUM) ask_x(e, I0, mb);
        for (int d = 0; d < nd; ++d, dst += 2 * RUN) {
            if constexpr (PACKED) {
                const uintptr_t at = (uintptr_t)packed(r, d, I0);
                bulk::bulk_n(dst, (const void*)(at & ~(uintptr_t)15), (((uint32_t)at & 15u) + 64u * G.bits + 15u) & ~15u, mb);
            } else {
                bulk_get(dst, (const W*)G.kb[r] + d * G.b_digit + brow + I0, mb);
            }
            if (d >= nreg) bulk_get(dst + RUN, (const W*)A.ka[r] + d * A.key_digit_stride + arow + I0, mb);
        }
    };
    if (tid == 0)
        for (int e = 0; e <= depth; ++e) mb_init(sb + 8 * e);
    dep.wait();
    __syncthreads();
    if (tid == 0) {
        if constexpr (!SUM) {
            mb_expect(sb, xbytes);
            ask_x(0, B0, sb);
        }
        for (int r = 0; r < depth && r < A.R; ++r) ask(r);
    }

    W acc[SUM ? KS : 1][2][4];
    if constexpr (SUM)
#pragma unroll
        for (int c = 0; c < KS; ++c)
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[c][0][u] = acc[c][1][u] = 0;
    for (int r = 0; r < A.R; ++r) {
        const int e = r % depth;
        const uint32_t k = A.autok ? A.autok[r] : 1u;
        const uint32_t I0 = in_of(r);
        W* const kr = (W*)(smem + k_at(e));
        if constexpr (REGEN) {
            uint32_t key[8];
            const uint32_t* seed = G.seed ? G.seed[r] : G.seed1;
#pragma unroll
            for (int i = 0; i < 8; ++i) key[i] = __ldg(seed + i);
            for (int d = tid >> 5; d < nreg; d += BX / 32) {
                uint32_t v[16];
                chacha::regen_block16(key, (I0 >> 4) + (tid & 31), (uint32_t)d, p, N >> 4, chacha::TAG_KSKA, v);
                W* to = kr + (2 * d + 1) * SLOTS + 16 * (tid & 31);
#pragma unroll
                for (int i = 0; i < 16; i += 4) store4<W>(to + i, v[i], v[i + 1], v[i + 2], v[i + 3]);
            }
            __syncthreads();
        }
        if (!SUM && r == 0) mb_wait(sb, 0);
        mb_wait(sb + 8 * (1 + e), (r / depth) & 1);
        // this thread's 4 input slots; SUM: where output slot O + v finds its word among them
        uint32_t I = O, wsel = 0xE4u, ki = 1;
        if (SUM && k != 1) {
            ki = ks::galois_inv(k);
            I = automorph_slot(ki, O) & ~3u;
            wsel = 0;
#pragma unroll
            for (uint32_t v = 0; v < 4; ++v) wsel |= (automorph_slot(ki, O + v) & 3u) << (2 * v);
        }
        const uint32_t at = I & (SLOTS - 1);
        const W* const xr0 = (const W*)(smem + x_at(e)) + at;
        for (int c = 0; c < K; ++c) {
            const W* const xc = xr0 + c * (nd + 1) * SLOTS;
            Wd s0[4], s1[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) s0[u] = s1[u] = 0;
            for (int d = 0; d < nd; ++d) {
                const V4<W> x = load4<W>(xc + (d + 1) * SLOTS), a = load4<W>(kr + (2 * d + 1) * SLOTS + at);
                V4<W> b;
                if constexpr (PACKED) {
                    const W* w = kr + 2 * d * SLOTS + (((uint32_t)(uintptr_t)packed(r, d, I0) & 15u) >> 2);
                    const uint32_t bits = (uint32_t)G.bits, mask = (uint32_t)((1ull << bits) - 1);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t bit = (at + u) * bits, i = bit >> 5, o = bit & 31;
                        b.v[u] = __funnelshift_r(w[i], o + bits > 32 ? w[i + 1] : 0u, o) & mask;
                    }
                } else {
                    b = load4<W>(kr + 2 * d * SLOTS + at);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    s0[u] += (Wd)x.v[u] * b.v[u];
                    s1[u] += (Wd)x.v[u] * a.v[u];
                }
            }
            V4<W> z = {};
            if (want0) z = load4<W>(xc);
            W y0[4], y1[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                y0[u] = MM::reduce(s0[u], q);
                y1[u] = MM::reduce(s1[u], q);
                if (want0) y0[u] = add<W>(y0[u], m == 1 ? mul_shoup<W>(z.v[u], pm, pms, p) : z.v[u], p);
            }
            if constexpr (SUM) {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const uint32_t iv = (wsel >> (2 * v)) & 3u;
                    const W v0 = chacha::sel4(iv, y0[0], y0[1], y0[2], y0[3]), v1 = chacha::sel4(iv, y1[0], y1[1], y1[2], y1[3]);
#pragma unroll
                    for (int j = 0; j < KS; ++j)
                        if (j == c) acc[j][0][v] = add<W>(acc[j][0][v], v0, p), acc[j][1][v] = add<W>(acc[j][1][v], v1, p);
                }
            } else if constexpr (EPI) {
                const EpiArgs& E = G.epi;
                const W bi = ((const W*)E.binv)[t], bis = ((const W*)E.binvs)[t];
                const W* kp = (const W*)E.k;
                const W kk = kp ? (kp[t] >= p ? (W)(kp[t] - p) : kp[t]) : (W)0;
                const W* al = (const W*)E.alpha;
                const W ai = al ? al[t] : (W)0, ais = al ? ((const W*)E.alphas)[t] : (W)0;
                const size_t ob = c * A.out_ct_stride + row0 + O;
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    W* dp = (W*)E.dst + ob + part * E.part_stride;
                    const V4<W> cv = load4<W>((const W*)E.conv + ob + part * E.part_stride);
                    V4<W> dv = load4<W>(dp), av{};
                    if (G.add) av = load4<W>((const W*)G.add + ob + part * E.part_stride);
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const W d = al ? mul_shoup<W>(dv.v[w], ai, ais, p) : dv.v[w];
                        W v = add<W>(d, mul_shoup<W>(sub<W>(part ? y1[w] : y0[w], cv.v[w], p), bi, bis, p), p);
                        if (E.dbl) v = add<W>(v, v, p);
                        if (part == 0) v = add<W>(v, kk, p);
                        if (G.add) v = add<W>(v, av.v[w], p);
                        dv.v[w] = v;
                    }
                    store4<W>(dp, dv.v[0], dv.v[1], dv.v[2], dv.v[3]);
                }
            } else {
                W r0[4] = {y0[0], y0[1], y0[2], y0[3]}, r1[4] = {y1[0], y1[1], y1[2], y1[3]};
                uint32_t o0 = O;
                if (k != 1) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t o = automorph_slot(k, O + u), f = o & 3u;
                        o0 = o & ~3u;
#pragma unroll
                        for (uint32_t g = 0; g < 4; ++g)
                            if (f == g) r0[g] = y0[u], r1[g] = y1[u];
                    }
                }
                const size_t ob = c * A.out_ct_stride + r * A.out_rot_stride + row0 + o0;
                W *g0 = (W*)A.out0 + ob, *g1 = (W*)A.out1 + ob;
                if (A.c0_mode & KS_ACC) {
                    const V4<W> z0 = load4<W>(g0), z1 = load4<W>(g1);
#pragma unroll
                    for (int u = 0; u < 4; ++u) r0[u] = add<W>(r0[u], z0.v[u], p), r1[u] = add<W>(r1[u], z1.v[u], p);
                }
                store4<W>(g0, r0[0], r0[1], r0[2], r0[3]);
                store4<W>(g1, r1[0], r1[1], r1[2], r1[3]);
            }
        }
        if (r + depth < A.R || (REGEN && r + 1 < A.R)) {
            __syncthreads();  // the rotation's runs are read: its slot takes rotation r + depth
            if (tid == 0 && r + depth < A.R) ask(r + depth);
        }
    }
    if constexpr (SUM)
#pragma unroll
        for (int c = 0; c < KS; ++c)
            if (c < K) {
                const size_t ob = c * A.out_ct_stride + row0 + O;
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    W* g = (W*)(part ? A.out1 : A.out0) + ob;
                    W* v = acc[c][part];
                    if (A.c0_mode & KS_ACC) {
                        const V4<W> z = load4<W>(g);
#pragma unroll
                        for (int u = 0; u < 4; ++u) v[u] = add<W>(v[u], z.v[u], p);
                    }
                    store4<W>(g, v[0], v[1], v[2], v[3]);
                }
            }
}

template <class MM, int KS, bool EPI, bool REGEN, bool PACKED>
bool go(Args& G, cudaStream_t s) {
    static const int most = [] {
        int d = 0, m = 0;
        if (card_arch() < 90 || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess) return 0;
        return cudaFuncSetAttribute(ks_dot_b<MM, KS, EPI, REGEN, PACKED>, cudaFuncAttributeMaxDynamicSharedMemorySize, m) == cudaSuccess ? m : 0;
    }();
    const int cap = min(most, tune().dot_kb << 10);
    int depth = min(tune().dot - 10, DEPTH_MAX);
    if (depth > G.ks.R) depth = G.ks.R;
    while (depth > 0 && bytes(G.ks.K, G.ks.ndig, depth, KS > 0) > cap) --depth;
    if (depth < 1) return false;
    G.depth = depth;
    ks_dot_b<MM, KS, EPI, REGEN, PACKED><<<dim3(N / SLOTS, G.ks.nrows), BX, (size_t)bytes(G.ks.K, G.ks.ndig, depth, KS > 0), s>>>(G);
    return true;
}
inline bool on(const KsArgs& a) { return tune().dot > 10 && a.K >= 1 && a.K <= 4 && a.R >= 1 && a.ndig >= 1 && a.nrows >= tune().dot_min; }

// stored keys: `b` and `a` dense, special rows `sh` rows below their prime id
template <class MM>
bool stored(const KsArgs& a, int sh, cudaStream_t s) {
    if (!on(a) || (a.c0_mode & KS_SUM)) return false;
    Args G{};
    G.ks = a, G.kb = a.kb, G.b_digit = a.key_digit_stride, G.b_row_words = N, G.q_top = a.nq - 1 - sh, G.a_shift = sh;
    return go<MM, 0, false, false, false>(G, s);
}
// a KeyTab with regenerated digits
template <class MM>
bool keytab(const KsArgs& a, const KeyTab& T, cudaStream_t s) {
    if (!on(a) || T.nregen < 0 || T.bits > 31) return false;
    Args G{};
    G.ks = a, G.kb = T.kb, G.seed = T.seed, G.b_digit = (uint64_t)T.srows * T.row_words, G.b_row_words = T.row_words;
    G.bits = T.bits, G.q_top = T.q_top, G.nregen = T.nregen;
    if (a.c0_mode & KS_SUM) {
        if (a.K == 1) return T.bits ? go<MM, 1, false, true, true>(G, s) : go<MM, 1, false, true, false>(G, s);
        if (a.K == 2) return T.bits ? go<MM, 2, false, true, true>(G, s) : go<MM, 2, false, true, false>(G, s);
        return T.bits ? go<MM, 4, false, true, true>(G, s) : go<MM, 4, false, true, false>(G, s);
    }
    return T.bits ? go<MM, 0, false, true, true>(G, s) : go<MM, 0, false, true, false>(G, s);
}
// ks_dot_regen: one rotation without automorphism, every digit's `a` expanded; with the ModDown epilogue if asked
template <class MM>
bool regen(const KsRegenArgs& a, cudaStream_t s) {
    const KeyTab& T = a.key;
    Args G{};
    G.ks = a.ks, G.ks.R = 1, G.ks.autok = nullptr, G.ks.c0_mode = 0;
    if (!on(G.ks) || (T.kb && T.bits > 31)) return false;
    G.epi = a.epi, G.add = a.add, G.seed1 = a.seed, G.nregen = a.ks.ndig;
    if (T.kb) G.kb = T.kb, G.b_digit = (uint64_t)T.srows * T.row_words, G.b_row_words = T.row_words, G.bits = T.bits, G.q_top = T.q_top;
    else G.kb = a.ks.kb, G.b_digit = a.ks.key_digit_stride, G.b_row_words = N, G.q_top = -1;
    if (a.use_epi) return G.bits ? go<MM, 0, true, true, true>(G, s) : go<MM, 0, true, true, false>(G, s);
    return G.bits ? go<MM, 0, false, true, true>(G, s) : go<MM, 0, false, true, false>(G, s);
}
}  // namespace ksbulk
}  // namespace pc
