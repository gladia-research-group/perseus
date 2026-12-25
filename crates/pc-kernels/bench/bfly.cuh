// bfly.cuh: forward butterflies of the u32 transforms (primes below 2^28, p = 1 mod 2^17) side by side, for the kbench
// "bfly" probe on sm_100 and bench/emu/bfly.cpp (the same code on the CPU, every word checked). Not used by the library.
//
// One butterfly (u, v) -> (u + v w, u - v w) mod p. Designs (D):
//   0 lazy Shoup (ntt.cuh ct_lz, L = 2): q = high word of v ws, t = v w - q p in [0, 2p), conditional subtractions
//   1 centred Shoup (ntt_fp.cuh int_mul): q = high word of v ws + KAPPA 2^32, a = u + v w + q (-p), b = 2u - a
//   2 centred, quotient in a double (ntt_fp.cuh fp_mul, today's FP passes): the double 2^52 + v is v under the high word
//     0x43300000, which a pair of registers is given anew for every product
//   3 as 2, the word kept in its register pair (high word 0x43300000 set once): no move for the double
//   4 as 3, the twiddle's (w/p, c) read from a table, not computed from w (two fused adds and a move per twiddle in 2, 3)
//   5 quotient from the converted word: q = low word of fma(double(v), w/p, 1.5 2^52); (w/p, w) in one 16-byte record
//   6 Montgomery (the primes' form, p = 1 mod 2^17, gives -1/p mod 2^32 = k 2^17 - 1: still one product), lazy as 0
//   7 as 4, two rows of the same prime (c0, c1) a thread: each twiddle read once for both
//   9 as 2 written in place: b = v (-w) + u, b += q p, a = 2a - b (the same words as 2): each word stays in its register,
//     low half of a pair whose high half is 0x43300000 for good, so the float's input needs no move: 4 instructions
//   8 as 3, the high words opaque (one per word, 0x43300000 at run time) so that the compiler keeps them in place, and the
//     two outputs trading register pairs (u + v w where v was): no move rebuilds a pair; twiddles: w alone (fp_tw)
// Words: 0, 6 lazy in [0, 16p); 1-5, 7 a residue + 8p (centred products keep them in [0, 16p) for the 4 stages here).
#pragma once
#include <cstdint>
#include <cstring>

namespace pc {
namespace bfly {
using u32 = uint32_t;
using u64 = uint64_t;
constexpr int NDES = 10;
constexpr double M15 = 1.5 * 4503599627370496.0;  // 1.5 2^52

__host__ __device__ __forceinline__ double as_dbl(u64 x) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double((long long)x);
#else
    double d;
    memcpy(&d, &x, 8);
    return d;
#endif
}
__host__ __device__ __forceinline__ u32 lo_of(double d) {
#ifdef __CUDA_ARCH__
    return (u32)__double2loint(d);
#else
    u64 x;
    memcpy(&x, &d, 8);
    return (u32)x;
#endif
}
__host__ __device__ __forceinline__ double u2d(u32 v) {
#ifdef __CUDA_ARCH__
    return __uint2double_rn(v);
#else
    return (double)v;
#endif
}
// a word in the low half of a 64-bit register whose high half stays 0x43300000: its double is 2^52 + word
struct PW {
    u64 x;
};
constexpr u64 PW_HI = 0x4330000000000000ull;
__host__ __device__ __forceinline__ PW pw_make(u32 v) { return PW{PW_HI | v}; }
__host__ __device__ __forceinline__ u32 pw_lo(PW a) { return (u32)a.x; }
// the same high half, a new low word: written as a change of the low half only, so that the pair can stay where it is
__host__ __device__ __forceinline__ PW pw_set(PW a, u32 v) { return PW{(a.x & 0xFFFFFFFF00000000ull) | v}; }
// a pair with the given high word (design 8: 0x43300000 the compiler does not know)
__host__ __device__ __forceinline__ PW pw_make_h(u32 v, u32 h) { return PW{(u64)h << 32 | v}; }

// twiddle records
struct TwQ {     // design 4, 7: w/p and 2^52 - 2^52 w/p, as fp_tw makes them (ntt_fp.cuh), and w
    double q, c;
};
struct TwI {     // design 5: w/p, w
    double q;
    u32 w, pad;
};

// ---- the butterflies on registers (a = u, b = v in; a = u + v w, b = u - v w out)
// 2: today's
__device__ __forceinline__ void bf_fp(u32& a, u32& b, const ntt::FpTw& t, const ntt::FpPrime& P) {
    const u32 u = a;
    a = ntt::fp_mul(b, t, u, P);
    b = 2 * u - a;
}
// 3, 4: the pair kept
__device__ __forceinline__ void bf_pw(PW& a, PW& b, double q, double c, u32 w, u32 np) {
    const u32 u = pw_lo(a), v = pw_lo(b);
    const u32 qq = lo_of(__fma_rn(as_dbl(b.x), q, c));
    const u32 s = v * w + u + qq * np;
    a = pw_set(a, s);
    b = pw_set(b, 2 * u - s);
}
// 8: the pair kept, the outputs swapping pairs: a's new word goes where v was (dead once the double and v w are taken)
__device__ __forceinline__ void bf_pk(PW& a, PW& b, double q, double c, u32 w, u32 np) {
    const u32 u = pw_lo(a), v = pw_lo(b);
    const u32 qq = lo_of(__fma_rn(as_dbl(b.x), q, c));
    const u32 s = v * w + u + qq * np;
    const PW na = pw_set(b, s), nb = pw_set(a, 2 * u - s);
    a = na, b = nb;
}
// -w mod 2^32 through an identity shuffle (one per twiddle, not per butterfly), so that the compiler cannot turn v (-w) back
// into (-v) w, a negation per butterfly
__device__ __forceinline__ u32 neg_opq(u32 w) {
#ifdef __CUDA_ARCH__
    return __shfl_sync(0xffffffffu, 0u - w, threadIdx.x & 31);
#else
    return 0u - w;
#endif
}
// 9: in place, nw = -w mod 2^32: the words of 2
__device__ __forceinline__ void bf_ip(u32& a, u32& b, double q, double c, u32 nw, u32 p) {
    const u32 qq = lo_of(__fma_rn(ntt::fp_word(b), q, c));
    b = b * nw + a;  // u - v w
    b = qq * p + b;  // u - t
    a = 2 * a - b;   // u + t
}
// 5: the word converted
__device__ __forceinline__ void bf_cv(u32& a, u32& b, double q, u32 w, u32 np) {
    const u32 u = a;
    const u32 qq = lo_of(__fma_rn(u2d(b), q, M15));
    a = b * w + u + qq * np;
    b = 2 * u - a;
}
// 6: Montgomery, wm = w 2^32 mod p, pm = -1/p mod 2^32; r = v w mod p in [0, 2p)
__device__ __forceinline__ void bf_mont(u32& a, u32& b, u32 wm, u32 pm, u32 p, u32 p2) {
    const u64 t = (u64)b * wm;
    const u32 m = (u32)t * pm;
    const u32 r = (u32)(t >> 32) + (u32)(((u64)m * p) >> 32) + ((u32)t != 0);
    const u32 u = a;
    a = u + r;
    b = u - r + p2;
}

// ---- one 16-word step of four stages (the first four of a row pass: distances 128, 64, 32, 16 of a 256-word row R)
// twiddle k of stage g of row R: index (256 << g) + (R << g) + k
__host__ __device__ __forceinline__ u32 tw_at(u32 R, int g, int k) { return (256u << g) + (R << g) + (u32)k; }

// ---- one pass of the probe: the first four stages of the forward row pass (stages 9-12), 16 words a thread (word q + 16 j
// of a 256-word row), twiddles from global tables, canonical words out. Block: 8 rows (128 threads); grid (32, limbs), or
// (32, limbs / 2) for design 7 (limbs 2y, 2y + 1 of one prime).
struct P16 {
    u32* base;                 // limbs of N words, limb y at base + y N
    const int32_t* rprime;     // prime id of each limb
    const PrimeConst* pr;
    const u32 *fw, *fws, *fwm, *pm;  // twiddles, Shoup companions, Montgomery twiddles (w 2^32 mod p), -1/p mod 2^32 a prime
    const TwQ* twq;            // per prime, N records (design 4, 7)
    const TwI* twi;            // (design 5)
    u32 hz;                    // 0 (design 8: the high words 0x43300000 + hz (j + 1), opaque to the compiler)
};
__device__ __forceinline__ u32 ldt(const u32* p) {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
}
__device__ __forceinline__ TwQ ldt(const TwQ* p) {
#ifdef __CUDA_ARCH__
    const double2 d = __ldg((const double2*)p);
    return TwQ{d.x, d.y};
#else
    return *p;
#endif
}
__device__ __forceinline__ TwI ldt(const TwI* p) {
#ifdef __CUDA_ARCH__
    const uint4 d = __ldg((const uint4*)p);
    return TwI{as_dbl((u64)d.y << 32 | d.x), d.z, 0};
#else
    return *p;
#endif
}
template <int D>
__global__ void __launch_bounds__(128) pass16(P16 A) {
    constexpr int NR = D == 7 ? 2 : 1;  // rows (limbs) a thread
    const u32 q = threadIdx.x & 15, R = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int limb0 = NR * blockIdx.y;
    const int pid = A.rprime[limb0];
    const ntt::FpPrime P(A.pr[pid]);
    const u32 p = P.p, np = P.np;
    const u32 p2 = ntt::kp<u32>(p, 2), p4 = ntt::kp<u32>(p, 4), p8 = ntt::kp<u32>(p, 8);
    const size_t tb = (size_t)pid * N;
    u32* a[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) a[r] = A.base + (size_t)(limb0 + r) * N + R * 256 + q;
    if constexpr (D == 3 || D == 4 || D == 7 || D == 8) {
        PW x[NR][16];
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int j = 0; j < 16; ++j) x[r][j] = D == 8 ? pw_make_h(a[r][16 * j] + p8, 0x43300000u + A.hz * (j + 1)) : pw_make(a[r][16 * j] + p8);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int h = 8 >> g;
#pragma unroll
            for (int k = 0; k < (1 << g); ++k) {
                const u32 i = tw_at(R, g, k), w = ldt(A.fw + tb + i);
                double tq, tc;
                if constexpr (D == 3 || D == 8) {
                    const ntt::FpTw t = ntt::fp_tw(w, P);
                    tq = t.q, tc = t.c;
                } else {
                    const TwQ t = ldt(A.twq + tb + i);
                    tq = t.q, tc = t.c;
                }
#pragma unroll
                for (int r = 0; r < NR; ++r)
#pragma unroll
                    for (int e = 0; e < h; ++e) {
                        if constexpr (D == 8) bf_pk(x[r][2 * h * k + e], x[r][2 * h * k + e + h], tq, tc, w, np);
                        else bf_pw(x[r][2 * h * k + e], x[r][2 * h * k + e + h], tq, tc, w, np);
                    }
            }
        }
        const double cr = ntt::fp_red_c<0>(P);
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const u32 v = pw_lo(x[r][j]) + lo_of(__fma_rn(as_dbl(x[r][j].x), P.inv, cr)) * np;  // fp_red<0> on the pair
                a[r][16 * j] = ntt::fp_canon(v, p);
            }
        return;
    } else {
        u32 x[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = a[0][16 * j] + (D == 0 || D == 6 ? 0u : p8);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int h = 8 >> g;
#pragma unroll
            for (int k = 0; k < (1 << g); ++k) {
                const u32 i = tw_at(R, g, k);
                if constexpr (D == 0 || D == 1) {
                    const uint2 t = make_uint2(ldt(A.fw + tb + i), ldt(A.fws + tb + i));
#pragma unroll
                    for (int e = 0; e < h; ++e) {
                        u32 &u = x[2 * h * k + e], &v = x[2 * h * k + e + h];
                        if constexpr (D == 0) ntt::ct_lz<u32, 2>(u, v, t.x, t.y, p, p2, p8, 9 + g);
                        else {
                            const u32 o = u;
                            u = ntt::int_mul(v, t, o, P);
                            v = 2 * o - u;
                        }
                    }
                } else if constexpr (D == 2) {
                    const ntt::FpTw t = ntt::fp_tw(ldt(A.fw + tb + i), P);
#pragma unroll
                    for (int e = 0; e < h; ++e) bf_fp(x[2 * h * k + e], x[2 * h * k + e + h], t, P);
                } else if constexpr (D == 9) {
                    const ntt::FpTw t = ntt::fp_tw(ldt(A.fw + tb + i), P);
                    const u32 nw = neg_opq(t.w);
#pragma unroll
                    for (int e = 0; e < h; ++e) bf_ip(x[2 * h * k + e], x[2 * h * k + e + h], t.q, t.c, nw, p);
                } else if constexpr (D == 5) {
                    const TwI t = ldt(A.twi + tb + i);
#pragma unroll
                    for (int e = 0; e < h; ++e) bf_cv(x[2 * h * k + e], x[2 * h * k + e + h], t.q, t.w, np);
                } else {
                    const u32 wm = ldt(A.fwm + tb + i), pm = A.pm[pid];
#pragma unroll
                    for (int e = 0; e < h; ++e) bf_mont(x[2 * h * k + e], x[2 * h * k + e + h], wm, pm, p, p2);
                }
            }
        }
        if constexpr (D == 0 || D == 6) {
#pragma unroll
            for (int j = 0; j < 16; ++j) a[0][16 * j] = ntt::canon_sub<2>(x[j], p, p2, p4, p8);
        } else {
            const double cr = ntt::fp_red_c<0>(P);
#pragma unroll
            for (int j = 0; j < 16; ++j) a[0][16 * j] = ntt::fp_canon(ntt::fp_red<0>(x[j], P, cr), p);
        }
    }
}
// the four stages of design 7 need 8-byte twiddle records too: (w/p, c) of twiddle w as fp_tw makes them, and (w/p, w)
__global__ void __launch_bounds__(256) bfly_tables(const PrimeConst* pr, const u32* fw, TwQ* twq, TwI* twi, u32* fwm, u32* pm, int nprimes, double* twd) {
    const size_t n = (size_t)nprimes * N;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int pid = (int)(i / N);
        const ntt::FpPrime P(pr[pid]);
        const u32 w = fw[i];
        const ntt::FpTw t = ntt::fp_tw(w, P);
        twq[i] = TwQ{t.q, t.c};
        twi[i] = TwI{t.q, w, 0};
        twd[i] = t.q;
        fwm[i] = (u32)((((u64)w) << 32) % P.p);
        if (i % N == 0) {
            u32 inv = 1;  // 1/p mod 2^32 by Newton
            for (int k = 0; k < 5; ++k) inv *= 2 - P.p * inv;
            pm[pid] = 0u - inv;
        }
    }
}

// ---- butterflies in registers (as kbench peak_butterfly): NCH chains a thread, one twiddle at hand; design 4 and 7 are 3
// here. hz = 0 (design 8's high words). The words wander out of range (timing only: pass16 and row256 carry the checked words).
template <int D, int NCH = 8>
__global__ void __launch_bounds__(256) peakb(const PrimeConst* pr, uint2 t, TwQ tq, u32 wm, u32 pm, u32* sink, u32 hz) {
    const ntt::FpPrime P(pr[0]);
    const u32 p = P.p, np = P.np, p2 = ntt::kp<u32>(p, 2), p8 = ntt::kp<u32>(p, 8);
    constexpr int IT = 512 * 8 / NCH;  // 2^14 butterflies a chain... a thread: 512 x 4 x 8 in all
    u32 v = 0;
    if constexpr (D == 3 || D == 8) {
        PW a[NCH], b[NCH];
#pragma unroll
        for (int k = 0; k < NCH; ++k)
            a[k] = pw_make_h(threadIdx.x * (2 * k + 1), 0x43300000u + (D == 8 ? hz * (2 * k + 1) : 0u)),
            b[k] = pw_make_h(threadIdx.x + k, 0x43300000u + (D == 8 ? hz * (2 * k + 2) : 0u));
        for (int i = 0; i < IT; ++i)
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int k = 0; k < NCH; ++k) {
                    if constexpr (D == 8) bf_pk(a[k], b[(k + u) % NCH], tq.q, tq.c, t.x, np);
                    else bf_pw(a[k], b[(k + u) % NCH], tq.q, tq.c, t.x, np);
                }
#pragma unroll
        for (int k = 0; k < NCH; ++k) v ^= pw_lo(a[k]) + 3 * pw_lo(b[k]);
    } else {
        u32 a[NCH], b[NCH];
        const ntt::FpTw f{tq.q, tq.c, t.x};
        const u32 nw9 = neg_opq(t.x);
#pragma unroll
        for (int k = 0; k < NCH; ++k) a[k] = threadIdx.x * (2 * k + 1), b[k] = threadIdx.x + k;
        for (int i = 0; i < IT; ++i)
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int k = 0; k < NCH; ++k) {
                    u32 &x = a[k], &y = b[(k + u) % NCH];
                    if constexpr (D == 0) ntt::ct_lz<u32, 2>(x, y, t.x, t.y, p, p2, p8, u + 1);
                    else if constexpr (D == 1) {
                        const u32 o = x;
                        x = ntt::int_mul(y, t, o, P);
                        y = 2 * o - x;
                    } else if constexpr (D == 2) bf_fp(x, y, f, P);
                    else if constexpr (D == 5) bf_cv(x, y, tq.q, t.x, np);
                    else if constexpr (D == 9) bf_ip(x, y, tq.q, tq.c, nw9, p);
                    else bf_mont(x, y, wm, pm, p, p2);
                }
#pragma unroll
        for (int k = 0; k < NCH; ++k) v ^= a[k] + 3 * b[k];
    }
    if (v == 0x12345678u) sink[0] = v;
}
// ---- the butterfly's instructions one cause at a time, 8 chains, 512 x 4 x 8 units a thread (timing only, no words; each
// operation an inline PTX instruction, so that the compiler keeps them as written). A unit:
//   0 a low product + a float multiply-add of two register pairs and a constant (kbench's "together" line)
//   1 as 0, the constant a third register pair (the twiddle's c)
//   2 as 1, the multiplier a register pair of its own in every chain (no operand reuse)
//   3 the butterfly's mix, no dependency between the float and the products: two low products, a three-pair float
//     multiply-add, a shifted subtraction
//   4 as 3, the float's input a pair built from a word each time (a move of the word and of the high word); its addend
//     the last result (a chain of its own)
//   5 as 4, the second product taking the float's low word (the butterfly's quotient -> product dependency)
template <int M>
__global__ void __launch_bounds__(256) peakm(u32 seed, double d, double e, u32* sink) {
#ifdef __CUDA_ARCH__
    u32 s[8], z[8], y[8];
    double f[8], g[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        s[k] = seed + threadIdx.x * (2 * k + 1), z[k] = seed ^ (threadIdx.x + k), y[k] = 0, f[k] = d * (threadIdx.x + 1) + k, g[k] = d + k;
    const u32 m = seed | 1u, m2 = seed * 3u + 5u;
    for (int i = 0; i < 512; ++i)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(s[k]) : "r"(m), "r"(M >= 3 ? y[k] : seed));
                if constexpr (M == 0) asm volatile("fma.rn.f64 %0, %0, %1, 0d3FF4000000000000;" : "+d"(f[k]) : "d"(d));
                else if constexpr (M == 1) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(f[k]) : "d"(d), "d"(e));
                else if constexpr (M == 2) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(f[k]) : "d"(g[k]), "d"(e));
                else {
                    if constexpr (M == 3) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(f[k]) : "d"(d), "d"(e));
                    else asm volatile("{ .reg .f64 t; mov.b64 t, {%1, %2}; fma.rn.f64 %0, t, %3, %0; }" : "+d"(f[k]) : "r"(z[k]), "r"(0x43300000u), "d"(d));
                    u32 q = m2;
                    if constexpr (M == 5) asm volatile("mov.b64 {%0, _}, %1;" : "=r"(q) : "d"(f[k]));
                    asm volatile("mad.lo.u32 %0, %1, %2, %0;" : "+r"(z[k]) : "r"(q), "r"(m));
                    asm volatile("{ .reg .u32 t; shl.b32 t, %1, 1; sub.u32 %0, t, %2; }" : "=r"(y[k]) : "r"(s[k]), "r"(z[k]));
                }
            }
    u32 v = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) v ^= s[k] ^ z[k] ^ y[k] ^ lo_of(f[k]);
    if (v == 0x12345678u) sink[0] = v;
#endif
}
// ---- a whole forward row pass (stages 9-16 of a 256-word row) with the output step (v - x) s (NttArgs.epi 1), as a probe: 16 words a
// thread (word q + 16 j), four stages, a transpose through shared memory (words 16 q + i), four stages with the rows' full twiddles
// (no U V factors), canonical words x, then (v - x) s mod p (Shoup, v canonical) stored as four 16-byte runs. Block: 8 rows
// (128 threads); grid (32, limbs). Designs (twiddle words read a butterfly's twiddle): 0 lazy Shoup (w, ws: 2), 2 today's float
// (w: 1, (w/p, c) made from it), 5 converted word (w/p as a double: 2, w = rint(p w/p) from it), 8 pair kept, 9 in place (w: 1).
// MODE: 0 all; 1 arithmetic and twiddles only (words made from their index, nothing stored); 2 data only (words, twiddles,
// the output's v read, the transpose and the stores; no butterfly); 3 as 1 with every block on the twiddles of row 0 of
// prime 0 (they stay in L1): arithmetic alone; 4 as 0 with every twiddle one word known only at run time (designs 0 and 2;
// words wrong, timing only): what any way of getting the twiddles could win at most.
struct R256 {
    u32* base;                 // limb y at base + y N, rows of 256 words
    u32* out;                  // the output step's (v - x) s, same layout
    const u32* ex;             // v (canonical), same layout
    const int32_t* rprime;
    const PrimeConst* pr;
    const u32 *fw, *fws, *es, *ess;  // twiddles; per prime s and its Shoup companion floor(s 2^32 / p)
    const double* twd;         // per prime, N doubles w/p (design 5)
    u32 hz;                    // 0
};
template <int D>
struct R256W {
    using T = u32;
};
template <>
struct R256W<8> {
    using T = PW;
};
template <int D>
__device__ __forceinline__ u32 r_lo(u32 x) { return x; }
template <int D>
__device__ __forceinline__ u32 r_lo(PW x) { return pw_lo(x); }
// four stages G0..G0+3 on x[16]: pair (e, e + h), h = 8 >> (g - G0), twiddle k = kb << (g - G0) ... + e / 2h
template <int D, int MODE, int G0>
__device__ __forceinline__ void r_stages(typename R256W<D>::T (&x)[16], const R256& A, size_t tb, u32 R, u32 kb, const ntt::FpPrime& P, u32 p2, u32 p8,
                                         double pd) {
    const u32 p = P.p, np = P.np;
#pragma unroll
    for (int gg = 0; gg < 4; ++gg) {
        const int g = G0 + gg, h = 8 >> gg;
#pragma unroll
        for (int k = 0; k < (1 << gg); ++k) {
            const u32 i = tw_at(R, g, (kb << gg) + k);
            if constexpr (MODE == 2) {  // data only: the twiddle words into the words
                u32 t;
                if constexpr (D == 5) {
                    const double d = A.twd[tb + i];
                    t = lo_of(d) ^ lo_of(d * 0x1p-32);  // both halves, so the load stays 8 bytes
                } else {
                    t = ldt(A.fw + tb + i);
                    if constexpr (D == 0) t ^= ldt(A.fws + tb + i);
                }
#pragma unroll
                for (int e = 0; e < h; ++e) {
                    if constexpr (D == 8) x[2 * h * k + e].x ^= t;
                    else x[2 * h * k + e] ^= t;
                }
                continue;
            }
            if constexpr (D == 0) {
                const u32 w = MODE == 4 ? 0x0ABCDEF1u ^ A.hz : ldt(A.fw + tb + i), ws = MODE == 4 ? 0x01234567u ^ A.hz : ldt(A.fws + tb + i);
#pragma unroll
                for (int e = 0; e < h; ++e) ntt::ct_lz<u32, 2>(x[2 * h * k + e], x[2 * h * k + e + h], w, ws, p, p2, p8, 9 + g);
            } else if constexpr (D == 5) {
#ifdef __CUDA_ARCH__
                const double q = __ldg(A.twd + tb + i);
#else
                const double q = A.twd[tb + i];
#endif
                const u32 w = lo_of(__fma_rn(q, pd, M15));
#pragma unroll
                for (int e = 0; e < h; ++e) bf_cv(x[2 * h * k + e], x[2 * h * k + e + h], q, w, np);
            } else {
                const ntt::FpTw t = ntt::fp_tw(MODE == 4 ? (0x0ABCDEF1u ^ A.hz) & 0xFFFFu : ldt(A.fw + tb + i), P);
                const u32 nw = D == 9 ? neg_opq(t.w) : 0u;
#pragma unroll
                for (int e = 0; e < h; ++e) {
                    if constexpr (D == 8) bf_pk(x[2 * h * k + e], x[2 * h * k + e + h], t.q, t.c, t.w, np);
                    else if constexpr (D == 9) bf_ip(x[2 * h * k + e], x[2 * h * k + e + h], t.q, t.c, nw, p);
                    else bf_fp(x[2 * h * k + e], x[2 * h * k + e + h], t, P);
                }
            }
        }
    }
}
template <int D, int MODE>
__global__ void __launch_bounds__(128) row256(R256 A) {
    using X = typename R256W<D>::T;
    __shared__ u32 sm[8][256 + 16];
    const u32 q = threadIdx.x & 15, rr = threadIdx.x >> 4, R = blockIdx.x * 8 + rr;
    const int limb = blockIdx.y;
    const int pid = A.rprime[limb];
    const ntt::FpPrime P(A.pr[pid]);
    const u32 p = P.p;
    const u32 p2 = ntt::kp<u32>(p, 2), p4 = ntt::kp<u32>(p, 4), p8 = ntt::kp<u32>(p, 8);
    const double pd = (double)p;
    const size_t tb = MODE == 3 ? 0 : (size_t)pid * N;
    const u32 RT = MODE == 3 ? 0u : R;
    const size_t row = (size_t)limb * N + R * 256;
    const u32 off = D == 0 ? 0u : p8;
    X x[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const u32 v = MODE == 1 || MODE == 3 ? ((u32)row + q + 16 * j) * 0x9E3779B1u >> 5 : A.base[row + q + 16 * j];
        if constexpr (D == 8) x[j] = pw_make_h(v + off, 0x43300000u + A.hz * (j + 1));
        else x[j] = v + off;
    }
    r_stages<D, MODE, 0>(x, A, tb, RT, 0, P, p2, p8, pd);
    u32* const s = sm[rr];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const u32 e = q + 16 * j;
        s[e + (e >> 4)] = r_lo<D>(x[j]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u32 e = 16 * q + i, v = s[e + (e >> 4)];
        if constexpr (D == 8) x[i] = pw_make_h(v, 0x43300000u + A.hz * (i + 1));
        else x[i] = v;
    }
    r_stages<D, MODE, 4>(x, A, tb, RT, q, P, p2, p8, pd);
    u32 o[16];
    const u32 sc = A.es[pid], scs = A.ess[pid];
    if constexpr (MODE == 2) {
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = r_lo<D>(x[i]);
    } else {
        const double cr = ntt::fp_red_c<0>(P);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            u32 c;
            if constexpr (D == 0) c = ntt::canon_sub<2>(x[i], p, p2, p4, p8);
            else if constexpr (D == 8) c = ntt::fp_canon(pw_lo(x[i]) + lo_of(__fma_rn(as_dbl(x[i].x), P.inv, cr)) * P.np, p);
            else c = ntt::fp_canon(ntt::fp_red<0>(x[i], P, cr), p);
            o[i] = c;
        }
    }
    uint4* const ov = (uint4*)(A.out + row + 16 * q);
    if constexpr (MODE == 1 || MODE == 3) {
        u32 acc = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc ^= o[i];
        if (acc == 0xFFFFFFFFu) A.out[row] = acc;  // never: keeps the work
        return;
    }
    const uint4* const xv = (const uint4*)(A.ex + row + 16 * q);
#pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
#ifdef __CUDA_ARCH__
        const uint4 v4 = __ldg(xv + c4);
#else
        const uint4 v4 = xv[c4];
#endif
        const u32 v[4] = {v4.x, v4.y, v4.z, v4.w};
        u32 r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 d = v[k] + p - o[4 * c4 + k];  // in (0, 2p): (v - x) s, as the library's output step 1
            if constexpr (MODE == 2) r[k] = d ^ sc ^ scs;
            else {
                const u32 t = d * sc - __umulhi(d, scs) * p;  // in [0, 2p)
                r[k] = min(t, t - p);
            }
        }
        ov[c4] = make_uint4(r[0], r[1], r[2], r[3]);
    }
}
}  // namespace bfly
}  // namespace pc
