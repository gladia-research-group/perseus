// The u32 transform passes with their quotients in doubles (PC_TUNE_NTT_FP, for sm_100: 64 FP64 lanes per SM; sm_120 has
// 2). Primes below 2^28 (lazy = 2). Same tables, stages and words as ntt.cuh; only w is read, never its companion.
//
// Why: on sm_100 the passes are bound by instructions issued, not by the multiplier alone. A butterfly here is five
// instructions with no conditional subtraction:
//   q = low word of fma(2^52 + v, w/p, 2^52 - 2^52 w/p)      the nearest integer to v w / p; v's double is its word under
//                                                            a constant high word, so nothing is converted
//   a = u + v w,  u' = a - q p,  v' = 2 u - u'               (mod 2^32)
// Bounds. 2^52 - 2^52 w/p rounds to a multiple of 1/2, so q is within 1/2 + 1/4 + 2^-16 of v w / p and the product
// t = v w - q p lies in (-RHO p, RHO p), RHO = 49/64. Where v w / p < 1/4 the sum can round to 2^52 - 1/2, whose low
// word reads -1: t is then v w + p < 5/4 p, the same residue; a v that may be below p / 4 has that wider bound.
// Words stay below 16 p < 2^32.
//
// What FP saves in the multiplier it pays in issue: a register pair's high word per double, and two more fused adds per
// twiddle. So stages choose: of each four, the first F (1, 2, 4, 8 twiddles for 8 butterflies each) take their quotients
// in doubles, the others in integers with the same centred butterfly, four instructions:
//   q = high word of v ws + KAPPA 2^32,  a = u + v w,  u' = a - q p,  v' = 2 u - u'
// ws = floor(2^32 w / p) is short by less than one, so t lies in (-KAPPA p, (1 - KAPPA + v / 2^32) p].
#pragma once
#include <utility>

namespace pc {
namespace ntt {
constexpr double FP_2_52 = 4503599627370496.0;
__device__ __forceinline__ double fp_word(uint32_t x) { return __hiloint2double(0x43300000, (int)x); }  // 2^52 + x

constexpr int FP_RHO = 49, FP_WIDE = 80, FP_LOW = 16, FP_KAPPA = 54;  // bounds in p / 64: RHO, 5/4, 1/4, KAPPA
struct FpPrime {
    uint32_t p, np;       // np = -p mod 2^32
    double inv, c0;       // 1/p to a multiple of 2^-52 (x inv: off by less than 2^-20), -2^52 inv
    __device__ __forceinline__ explicit FpPrime(const PrimeConst& c) {
        p = (uint32_t)c.p, np = kp<uint32_t>(0u - p, 1);  // opaque: a known negation comes back as an extra instruction
        const double pd = __dadd_rn(fp_word(p), -FP_2_52);
        double r = (double)c.mu_lo * 0x1p-64;
        r = __fma_rn(__fma_rn(-pd, r, 1.0), r, r);
        fine = r;
        const double k = __dadd_rn(__fma_rn(r, FP_2_52, 1.5 * FP_2_52), -1.5 * FP_2_52);  // rint(2^52 / p)
        inv = k * 0x1p-52, c0 = -k;
    }
    double fine;          // 1/p to 53 bits: the twiddles' quotients
};
struct FpTw {
    double q, c;          // w/p, 2^52 - 2^52 w/p
    uint32_t w;
};
__device__ __forceinline__ FpTw fp_tw(uint32_t w, const FpPrime& P) {
    FpTw t;
    t.w = w;
    t.q = __fma_rn(fp_word(w), P.fine, -FP_2_52 * P.fine);
    t.c = __fma_rn(t.q, -FP_2_52, FP_2_52);
    return t;
}
// v w + add - q p: add + a representative of v w in (-RHO p, RHO p)
__device__ __forceinline__ uint32_t fp_mul(uint32_t v, const FpTw& t, uint32_t add, const FpPrime& P) {
    const uint32_t q = (uint32_t)__double2loint(__fma_rn(fp_word(v), t.q, t.c));
    return v * t.w + add + q * P.np;
}
// the same with the integer quotient: t in (-KAPPA p, (1 - KAPPA + v / 2^32) p]
__device__ __forceinline__ uint32_t int_mul(uint32_t v, uint2 t, uint32_t add, const FpPrime& P) {
    const uint32_t q = (uint32_t)(((uint64_t)v * t.y + ((uint64_t)FP_KAPPA << 26)) >> 32);
    return v * t.x + add + q * P.np;
}
// any word x -> (x mod p nearest to 0, within p / 2 + 1) + OFF p
template <int OFF>
__device__ __forceinline__ uint32_t fp_red(uint32_t x, const FpPrime& P, double c) {
    return x + (uint32_t)__double2loint(__fma_rn(fp_word(x), P.inv, c)) * P.np;
}
template <int OFF>
__device__ __forceinline__ double fp_red_c(const FpPrime& P) { return __dadd_rn(P.c0, 1.5 * FP_2_52 - OFF); }
// a word in (-p, p) as its residue
__device__ __forceinline__ uint32_t fp_canon(uint32_t r, uint32_t p) { return min(r, r + p); }

// any double word mod p: its double (two adds, 2^-53 of it off) gives the nearest multiple of p to within 2^-14
__device__ __forceinline__ uint32_t fp_red64(uint64_t x, const FpPrime& P) {
    const uint32_t lo = (uint32_t)x;
    const double hi = __dadd_rn(__hiloint2double(0x45300000, (int)(uint32_t)(x >> 32)), -(0x1p84 + 0x1p52));
    const uint32_t q = (uint32_t)__double2loint(__fma_rn(__dadd_rn(hi, fp_word(lo)), P.fine, 1.5 * FP_2_52));
    return fp_canon(lo + q * P.np, P.p);
}
// a twiddle whose w/p is a multiple of 2^-53, so that 2^52 - 2^52 w/p is exact: v w - q p in (-0.51 p, 0.51 p) for every
// v, and one conditional addition makes the residue
__device__ __forceinline__ FpTw fp_tw_exact(uint32_t w, const FpPrime& P) {
    FpTw t = fp_tw(w, P);
    const double k = __dadd_rn(__fma_rn(t.q, 2 * FP_2_52, 1.5 * FP_2_52), -1.5 * FP_2_52);  // rint(2^53 w / p)
    t.q = k * 0x1p-53;
    t.c = __fma_rn(k, -0.5, FP_2_52);
    return t;
}
// ---- forward: words are residues + 7 p (columns, from canonical words) or + 8 p (rows)
// Do eight stages from u in [ulo, uhi], v in [vlo, vhi] (p / 64) keep every word in [0, 16 p)?
__host__ __device__ constexpr bool fp_fwd_fits(int f, int ulo, int uhi, int vlo, int vhi) {
    for (int s = 0; s < 8; ++s) {
        int r = 0;
        if (s % 4 < f) r = vlo < FP_LOW ? FP_WIDE : FP_RHO;
        else r = 64 - FP_KAPPA + (vhi + 15) / 16 > FP_KAPPA ? 64 - FP_KAPPA + (vhi + 15) / 16 : FP_KAPPA;
        ulo -= r, uhi += r;
        if (ulo < 0 || uhi > 1024) return false;
        vlo = ulo, vhi = uhi;
    }
    return true;
}
// stage g (h = 8 >> g) over the 16 words, its 2^g twiddles (w, companion) in w
template <int F, int G>
__device__ __forceinline__ void ct_stage_fp(uint32_t (&x)[16], const uint2 (&w)[1 << G], const FpPrime& P) {
    constexpr int h = 8 >> G;
#pragma unroll
    for (int k = 0; k < (1 << G); ++k) {
        FpTw t{};
        if constexpr (G < F) t = fp_tw(w[k].x, P);
#pragma unroll
        for (int i = 0; i < h; ++i) {
            uint32_t &a = x[2 * h * k + i], &b = x[2 * h * k + i + h];
            const uint32_t u = a;
            a = G < F ? fp_mul(b, t, u, P) : int_mul(b, w[k], u, P);
            b = 2 * u - a;
        }
    }
}
template <int F>
__device__ __forceinline__ void ct_stages_fp(uint32_t (&x)[16], const uint2 (&w0)[1], const uint2 (&w1)[2], const uint2 (&w2)[4], const uint2 (&w3)[8], const FpPrime& P) {
    ct_stage_fp<F, 0>(x, w0, P);
    ct_stage_fp<F, 1>(x, w1, P);
    ct_stage_fp<F, 2>(x, w2, P);
    ct_stage_fp<F, 3>(x, w3, P);
}

// ---- inverse: the range of every word is known when compiling (p / 64, a signed value mod 2^32). A sum grows; where a
// difference would not fit in 16 p one of its words is folded: x -> min(x, x + k p) or min(x, x - k p), one instruction.
struct FpRange {
    int lo[16], hi[16];
};
struct FpFold {
    int k;                // x -> min(x, x + k p) (k < 0: x + k p lowers it); 0: none
    int lo, hi;           // the range after it
};
__host__ __device__ constexpr FpFold fp_fold(int lo, int hi) {
    int k = 1;
    if (lo < 0) {
        while (64 * k < -lo) k *= 2;
        if (hi + 64 * k > 1024) k = (63 - lo) / 64;
        return hi + 64 * k > 1024 ? FpFold{0, lo, hi} : FpFold{k, 0, hi > 64 * k ? hi : 64 * k};
    }
    while (128 * k < hi) k *= 2;
    return {-k, 0, hi - 64 * k > 64 * k ? hi - 64 * k : 64 * k};
}
// the multiple of p that makes a range starting at lo nonnegative: a power of two if the range then still fits
__host__ __device__ constexpr int fp_lift(int lo, int hi) {
    const int need = lo < 0 ? (63 - lo) / 64 : 0;
    int k = 1;
    while (k < need) k *= 2;
    return hi + 64 * k <= 1024 ? k : need;
}
struct FpStep {
    int fu[4], fv[4], k;  // folds of u, of v (0 ends them), then d = u - v + k p
    bool ok;
};
__host__ __device__ constexpr FpStep fp_step(FpRange& r, int a, int b, bool fp) {
    FpStep s{};
    int nu = 0, nv = 0;
    for (;;) {
        s.k = fp_lift(r.lo[a] - r.hi[b], r.hi[a] - r.lo[b]);
        if (r.hi[a] - r.lo[b] + 64 * s.k <= 1024) break;
        const FpFold u = fp_fold(r.lo[a], r.hi[a]), v = fp_fold(r.lo[b], r.hi[b]);
        if ((!u.k && !v.k) || nu == 4 || nv == 4) return s;
        if (!v.k || (u.k && r.hi[a] - r.lo[a] >= r.hi[b] - r.lo[b])) s.fu[nu++] = u.k, r.lo[a] = u.lo, r.hi[a] = u.hi;
        else s.fv[nv++] = v.k, r.lo[b] = v.lo, r.hi[b] = v.hi;
    }
    const int dl = r.lo[a] - r.hi[b] + 64 * s.k, dh = r.hi[a] - r.lo[b] + 64 * s.k;
    r.lo[a] += r.lo[b], r.hi[a] += r.hi[b];
    r.lo[b] = fp ? -FP_RHO : -FP_KAPPA, r.hi[b] = !fp ? 64 - FP_KAPPA + (dh + 15) / 16 : dl < FP_LOW ? FP_WIDE : FP_RHO;
    s.ok = true;
    return s;
}
// the four stages h = 1, 2, 4, 8 (g = 3..0) from words in [LO, HI]: butterfly k of stage g (words a < a + h)
__host__ __device__ constexpr int fp_word_of(int g, int k) { return ((k >> (3 - g)) << (4 - g)) | (k & ((8 >> g) - 1)); }
struct FpPlan {
    FpStep s[4][8];
    FpRange at[4];        // the words' ranges before stage g
    FpRange end;
    bool ok;
};
__host__ __device__ constexpr FpPlan fp_plan(int lo, int hi, int f) {
    FpPlan p{};
    p.ok = true;
    for (int i = 0; i < 16; ++i) p.end.lo[i] = lo, p.end.hi[i] = hi;
    for (int g = 3; g >= 0; --g) {
        p.at[g] = p.end;
        for (int k = 0; k < 8; ++k) {
            p.s[g][k] = fp_step(p.end, fp_word_of(g, k), fp_word_of(g, k) + (8 >> g), g < f);
            p.ok = p.ok && p.s[g][k].ok;
        }
    }
    return p;
}
// k p for the powers of two, opaque to the compiler (as ntt.cuh's kp), the others computed
struct FpMul {
    uint32_t m1, m2, m4, m8;
    __device__ __forceinline__ explicit FpMul(uint32_t p) : m1(p), m2(kp<uint32_t>(p, 2)), m4(kp<uint32_t>(p, 4)), m8(kp<uint32_t>(p, 8)) {}
    template <int K>
    __device__ __forceinline__ uint32_t get() const {
        return K == 0 ? 0u : K == 1 ? m1 : K == 2 ? m2 : K == 4 ? m4 : K == 8 ? m8 : K * m1;
    }
};
template <int K>
__device__ __forceinline__ uint32_t fp_do_fold(uint32_t x, const FpMul& M) {
    if constexpr (K == 0) return x;
    else if constexpr (K > 0) return min(x, x + M.get<K>());
    else return min(x, x - M.get<-K>());
}
// folds a word from [LO, HI] into [A, B]
template <int LO, int HI, int A, int B>
__device__ __forceinline__ uint32_t fp_into(uint32_t x, const FpMul& M) {
    if constexpr (LO >= A && HI <= B) return x;
    else {
        constexpr FpFold f = fp_fold(LO, HI);
        static_assert(f.k != 0 && (f.lo != LO || f.hi != HI), "no fold leads there");
        return fp_into<f.lo, f.hi, A, B>(fp_do_fold<f.k>(x, M), M);
    }
}
template <int F, int LO, int HI>
struct FpInv {
    static constexpr FpPlan plan = fp_plan(LO, HI, F);
    static_assert(plan.ok, "a difference does not fit");
    // u, v ready for butterfly k of stage g; returns d = u - v + K p >= 0
    template <int G, int K>
    __device__ static __forceinline__ uint32_t prep(uint32_t (&x)[16], const FpMul& M) {
        constexpr int a = fp_word_of(G, K), b = a + (8 >> G);
        constexpr FpStep s = plan.s[G][K];
        x[a] = fp_do_fold<s.fu[3]>(fp_do_fold<s.fu[2]>(fp_do_fold<s.fu[1]>(fp_do_fold<s.fu[0]>(x[a], M), M), M), M);
        x[b] = fp_do_fold<s.fv[3]>(fp_do_fold<s.fv[2]>(fp_do_fold<s.fv[1]>(fp_do_fold<s.fv[0]>(x[b], M), M), M), M);
        const uint32_t d = x[a] - x[b] + M.get<s.k>();
        x[a] += x[b];
        return d;
    }
    template <int G, int K>
    __device__ static __forceinline__ void bf(uint32_t (&x)[16], const uint2 (&w)[1 << G], const FpTw (&t)[1 << G], const FpPrime& P, const FpMul& M, uint32_t add) {
        const uint32_t d = prep<G, K>(x, M);
        x[fp_word_of(G, K) + (8 >> G)] = G < F ? fp_mul(d, t[K >> (3 - G)], add, P) : int_mul(d, w[K >> (3 - G)], add, P);
    }
    template <int G, int... K>
    __device__ static __forceinline__ void stage_(uint32_t (&x)[16], const uint2 (&w)[1 << G], const FpTw (&t)[1 << G], const FpPrime& P, const FpMul& M, uint32_t add, std::integer_sequence<int, K...>) {
        (bf<G, K>(x, w, t, P, M, add), ...);
    }
    // stage g; add: an offset of the products
    template <int G>
    __device__ static __forceinline__ void stage(uint32_t (&x)[16], const uint2 (&w)[1 << G], const FpPrime& P, const FpMul& M, uint32_t add = 0) {
        FpTw t[1 << G]{};
        if constexpr (G < F) {
#pragma unroll
            for (int k = 0; k < (1 << G); ++k) t[k] = fp_tw(w[k].x, P);
        }
        stage_<G>(x, w, t, P, M, add, std::make_integer_sequence<int, 8>());
    }
    // words J.. folded into [A, B] from their ranges after the four stages (OFF: after an offset was added)
    template <int A, int B, int OFF, int... J>
    __device__ static __forceinline__ void into(uint32_t (&x)[16], const FpMul& M, std::integer_sequence<int, J...>) {
        ((x[J] = fp_into<plan.end.lo[J] + OFF, plan.end.hi[J] + OFF, A, B>(x[J], M)), ...);
    }
};
// between the two halves of an inverse pass every word is in [-KAPPA p, 2 p]
constexpr int FP_MID_LO = -FP_KAPPA, FP_MID_HI = 128;

// the 2^G twiddles of thread q in the stage m = 4096 << G of row R (the companions only where they are used)
template <int F, int G>
__device__ __forceinline__ void load_w16(const uint32_t* w, const uint32_t* ws, uint32_t R, uint32_t q, uint2 (&t)[1 << G]) {
    const uint32_t at = ((4096u << G) + (R << (4 + G)) + (q << G)) << 2;
    auto get = [&](const uint32_t* p, uint32_t (&o)[1 << G]) {
        if constexpr (G == 3) {
            const V4<uint32_t> a = ldg4<uint32_t>(p), b = ldg4<uint32_t>(p + 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = a.v[k], o[k + 4] = b.v[k];
        } else {
            ldtw<uint32_t, 1 << G>(p, o);
        }
    };
    uint32_t a[1 << G], b[1 << G]{};
    get(boff(w, at), a);
    if constexpr (G >= F) get(boff(ws, at), b);
#pragma unroll
    for (int k = 0; k < (1 << G); ++k) t[k] = make_uint2(a[k], b[k]);
}
// the 2^G staged twiddles from st[at]
template <int G>
__device__ __forceinline__ void staged_w(const uint2* st, uint32_t at, uint2 (&t)[1 << G]) {
#pragma unroll
    for (int k = 0; k < (1 << G); ++k) t[k] = st[at + k];
}

template <int F, int CB>
__global__ void __launch_bounds__(16 * CB) ntt_fwd_cols_fp(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[256 * CB];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x % CB, q = threadIdx.x / CB;
    const int pid = T.rprime[row];
#pragma unroll
    for (int k = 0; k < 256; k += 16 * CB) st[k + threadIdx.x] = tw2((const W*)T.fw + (size_t)pid * N, (const W*)T.fws + (size_t)pid * N, k + threadIdx.x);
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * CB + c;
    const W* const in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + blockIdx.x * CB + c : a;
    const FpPrime P(T.pr[pid]);
    static_assert(fp_fwd_fits(F, 448, 512, 448, 512));
    const W p7 = 7 * P.p;
    W x[16];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *boff(in, ((q + 16 * j) * 256) << 2);
    for (int m = 1; m < T.snum; ++m) {
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = add<W>(x[j], in[m * T.sstride + (q + 16 * j) * 256], P.p);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] += p7;
    __syncthreads();
    {
        uint2 w0[1], w1[2], w2[4], w3[8];
        staged_w<0>(st, 1, w0), staged_w<1>(st, 2, w1), staged_w<2>(st, 4, w2), staged_w<3>(st, 8, w3);
        ct_stages_fp<F>(x, w0, w1, w2, w3, P);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) s[(q + 16 * j) * CB + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = s[(16 * q + u) * CB + c];
    {
        uint2 w0[1], w1[2], w2[4], w3[8];
        staged_w<0>(st, 16 + q, w0), staged_w<1>(st, 32 + 2 * q, w1), staged_w<2>(st, 64 + 4 * q, w2), staged_w<3>(st, 128 + 8 * q, w3);
        ct_stages_fp<F>(x, w0, w1, w2, w3, P);
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) *boff(a, ((16 * q + u) * 256) << 2) = x[u];
}

// rows as 16 x 16 (ntt_fwd_rows_q); any word < 2^32 comes in, so it follows every column pass
template <int F, int RB>
__global__ void __launch_bounds__(16 * RB) ntt_fwd_rows_fp(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[RB * QPAD];
    __shared__ uint2 st[RB * 16];
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R = blockIdx.x * RB + r;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const int pid = T.rprime[row];
    const FpPrime P(T.pr[pid]);
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    uint2* const stw = st + 16 * r;
    stage_tw16(stw, w, ws, R, q);
    static_assert(fp_fwd_fits(F, 512 - 33, 512 + 33, 0, 1024));
    const double c8 = fp_red_c<8>(P), cr = fp_red_c<0>(P);
    W x[16];
    if (T.chunk & NTT_TRIG) pdl_trigger();  // PC_TUNE_DEP
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        x[j] = *boff(a, (q + 16 * j) << 2);
        if (j < 8) x[j] = fp_red<8>(x[j], P, c8);  // the v of the first stage go into a product as they are
    }
    __syncwarp();
    {
        uint2 w0[1], w1[2], w2[4], w3[8];
        staged_w<0>(stw, 1, w0), staged_w<1>(stw, 2, w1), staged_w<2>(stw, 4, w2), staged_w<3>(stw, 8, w3);
        ct_stages_fp<F>(x, w0, w1, w2, w3, P);
    }
    W* const tb = s + QPAD * r;
#pragma unroll
    for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
    {
        uint2 w0[1], w1[2], w2[4], w3[8];
        load_w16<F, 0>(w, ws, R, q, w0), load_w16<F, 1>(w, ws, R, q, w1), load_w16<F, 2>(w, ws, R, q, w2), load_w16<F, 3>(w, ws, R, q, w3);
        ct_stages_fp<F>(x, w0, w1, w2, w3, P);
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = fp_canon(fp_red<0>(x[u], P, cr), P.p);
    if (T.epi) {
        const size_t at = (size_t)T.roff[row] * N + R * 256 + 16 * q;
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        W* const eo = epi_out<W>(T, row);
#pragma unroll
        for (int u = 0; u < 16; u += 4) epi4<W>(T, eo, at + u, x + u, sc, scs, P.p);
        return;
    }
#pragma unroll
    for (int u = 0; u < 16; u += 4) store4<W>(boff(a, (16 * q + u) << 2), x[u], x[u + 1], x[u + 2], x[u + 3]);
}

// words below 2p go out: every inverse column pass follows
template <int F, int RB>
__global__ void __launch_bounds__(16 * RB) ntt_inv_rows_fp(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[RB * QPAD];
    __shared__ uint2 st[RB * 16];
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t q = threadIdx.x & 15, r = threadIdx.x >> 4, R = blockIdx.x * RB + r;
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + R * 256;
    const W* const in = T.soff ? (const W*)T.src + (size_t)T.soff[row] * N + R * 256 : a;
    const int pid = T.rprime[row];
    const FpPrime P(T.pr[pid]);
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    uint2* const stw = st + 16 * r;
    stage_tw16(stw, w, ws, R, q);
    const FpMul M(P.p);
    pdl_wait();  // launched dependent with PC_TUNE_DEP only
    W x[16];
#pragma unroll
    for (int u = 0; u < 16; u += 4) {
        const V4<W> v = load4_sum<W>(in + 16 * q + u, T.snum, T.sstride, P.p);
#pragma unroll
        for (int k = 0; k < 4; ++k) x[u + k] = v.v[k];
    }
    {
        using I = FpInv<F, 0, 64>;
        uint2 w0[1], w1[2], w2[4], w3[8];
        load_w16<F, 0>(w, ws, R, q, w0), load_w16<F, 1>(w, ws, R, q, w1), load_w16<F, 2>(w, ws, R, q, w2), load_w16<F, 3>(w, ws, R, q, w3);
        I::template stage<3>(x, w3, P, M), I::template stage<2>(x, w2, P, M), I::template stage<1>(x, w1, P, M), I::template stage<0>(x, w0, P, M);
        I::template into<FP_MID_LO, FP_MID_HI, 0>(x, M, std::make_integer_sequence<int, 16>());
    }
    W* const tb = s + QPAD * r;
#pragma unroll
    for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = tb[q + 17 * j];
    {
        using I = FpInv<F, FP_MID_LO, FP_MID_HI>;
        uint2 w0[1], w1[2], w2[4], w3[8];
        staged_w<0>(stw, 1, w0), staged_w<1>(stw, 2, w1), staged_w<2>(stw, 4, w2), staged_w<3>(stw, 8, w3);
        I::template stage<3>(x, w3, P, M), I::template stage<2>(x, w2, P, M), I::template stage<1>(x, w1, P, M);
        // out: every word in [0, 2p]; the products take + p in the multiply-add where that fits, else a fold
        constexpr bool lift = I::plan.end.hi[8] + 64 <= 128;
        I::template stage<0>(x, w0, P, M, lift ? P.p : 0u);
        I::template into<0, 128, 0>(x, M, std::make_integer_sequence<int, 8>());
        if constexpr (!lift) I::template into<0, 128, 0>(x, M, std::integer_sequence<int, 8, 9, 10, 11, 12, 13, 14, 15>());
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) *boff(a, (q + 16 * j) << 2) = x[j];
}

// words below 2p come in (every inverse row pass)
template <int F, int CB>
__global__ void __launch_bounds__(16 * CB) ntt_inv_cols_fp(NttArgs T) {
    using W = uint32_t;
    __shared__ W s[256 * CB];
    __shared__ uint2 st[256];
    __shared__ uint2 swn;  // w ni of the last stage's twiddle w = iw[1] (ntt_inv_cols_d)
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x % CB, q = threadIdx.x / CB;
    const int pid = T.rprime[row];
#pragma unroll
    for (int k = 0; k < 256; k += 16 * CB) st[k + threadIdx.x] = tw2((const W*)T.iw + (size_t)pid * N, (const W*)T.iws + (size_t)pid * N, k + threadIdx.x);
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * CB + c;
    const FpPrime P(T.pr[pid]);
    const W ni = T.es ? ((const W*)T.es)[row] : ((const W*)T.ninv)[pid], nis = T.es ? ((const W*)T.ess)[row] : ((const W*)T.ninvs)[pid];
    if (threadIdx.x == 0) swn = fold_scalar(((const W*)T.iw)[(size_t)pid * N + 1], ni, nis, P.p, T.pr[pid].mu_lo);
    const FpMul M(P.p);
    W x[16];
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = *boff(a, ((16 * q + u) * 256) << 2);
    __syncthreads();
    {
        using I = FpInv<F, 0, 128>;
        uint2 w0[1], w1[2], w2[4], w3[8];
        staged_w<0>(st, 16 + q, w0), staged_w<1>(st, 32 + 2 * q, w1), staged_w<2>(st, 64 + 4 * q, w2), staged_w<3>(st, 128 + 8 * q, w3);
        I::template stage<3>(x, w3, P, M), I::template stage<2>(x, w2, P, M), I::template stage<1>(x, w1, P, M), I::template stage<0>(x, w0, P, M);
        I::template into<FP_MID_LO, FP_MID_HI, 0>(x, M, std::make_integer_sequence<int, 16>());
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) s[(16 * q + u) * CB + c] = x[u];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = s[(q + 16 * j) * CB + c];
    {
        using I = FpInv<F, FP_MID_LO, FP_MID_HI>;
        uint2 w1[2], w2[4], w3[8];
        staged_w<1>(st, 2, w1), staged_w<2>(st, 4, w2), staged_w<3>(st, 8, w3);
        I::template stage<3>(x, w3, P, M), I::template stage<2>(x, w2, P, M), I::template stage<1>(x, w1, P, M);
        // the last stage with N^-1 (or the row scalar) folded: (u + v) ni, (u - v) (w ni), as residues
        const FpTw tn = fp_tw_exact(ni, P), twn = fp_tw_exact(swn.x, P);
        auto last = [&](auto j) {
            constexpr int i = decltype(j)::value;
            const W d = I::template prep<0, i>(x, M);
            constexpr int k = I::plan.end.lo[i] < 0 ? fp_lift(I::plan.end.lo[i], I::plan.end.hi[i]) : 0;
            static_assert(I::plan.end.hi[i] + 64 * k <= 1024);
            x[i] = fp_canon(fp_mul(x[i] + M.get<k>(), tn, 0, P), P.p);
            x[i + 8] = fp_canon(fp_mul(d, twn, 0, P), P.p);
        };
        last(std::integral_constant<int, 0>()), last(std::integral_constant<int, 1>()), last(std::integral_constant<int, 2>()), last(std::integral_constant<int, 3>());
        last(std::integral_constant<int, 4>()), last(std::integral_constant<int, 5>()), last(std::integral_constant<int, 6>()), last(std::integral_constant<int, 7>());
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) *boff(a, ((q + 16 * j) * 256) << 2) = x[j];
}

// ---------------------------------------------------------------- launch
// lazy = 2 says every prime is below 2^28 (the inverse passes know no L = 2 of their own). Short chunks keep the 8-column pass.
template <int PASS>
bool launch_fp(const NttArgs& b, int m, cudaStream_t s) {
    const Tune& t = tune();
    if (t.ntt_fp < 2 || !fp64_full() || !(t.ntt_fp_at & PASS) || m < t.ntt_fp_min || b.lazy < 2) return false;
    // the forward columns leave words up to 14.72 p, and only the float row pass takes more than 12 p: never without it
    if (PASS == 1 && !(t.ntt_fp_at & 2)) return false;
    const int most = PASS <= 2 && t.ntt_fp_fmax ? t.ntt_fp_fmax : t.ntt_fp_max;
    if (most && m > most) return false;
    constexpr bool COLS = PASS == 1 || PASS == 8;
    if (COLS && m <= t.cols8_max) return false;
    const int cb = PASS == 8 && t.cols_w == 4 ? 4 : 16;  // the inverse columns take PC_TUNE_COLS_W=4 (8 keeps them on 16 as before)
    auto go = [&](void (*k)(NttArgs)) {
        const dim3 g(COLS ? 256 / cb : 256 / ROWS_Q, m);
        const int threads = COLS ? 16 * cb : 16 * ROWS_Q;
        if constexpr (PASS == 4) k<<<g, threads, 0, s>>>(b);
        else launch_pdl_t(k, g, threads, s, b);
    };
    auto pick = [&](auto f) -> void (*)(NttArgs) {
        constexpr int F = decltype(f)::value;
        if constexpr (PASS == 1) return &ntt_fwd_cols_fp<F, 16>;
        else if constexpr (PASS == 2) return &ntt_fwd_rows_fp<F, ROWS_Q>;
        else if constexpr (PASS == 4) return &ntt_inv_rows_fp<F, ROWS_Q>;
        else return cb == 4 ? &ntt_inv_cols_fp<F, 4> : &ntt_inv_cols_fp<F, 16>;
    };
    go(t.ntt_fp == 2 ? pick(std::integral_constant<int, 2>()) : t.ntt_fp == 3 ? pick(std::integral_constant<int, 3>()) : pick(std::integral_constant<int, 4>()));
    return true;
}
}  // namespace ntt
}  // namespace pc
